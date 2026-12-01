import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from shared.landmarks import FaceLandmarks, regions
from shared.preprocessing import PRE_VERSION, normalize, read_image, to_uint8_64


def apply_g2_approval(audit, metrics):
    approval_path = metrics / "thresholds_v1.json"
    if audit["status"] == "awaiting_threshold_confirmation" and all(audit["checks"].values()) and approval_path.is_file():
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
        if approval.get("approved") is True and approval.get("scope") == "single_dataset_exploratory":
            return dict(audit, status="passed_with_notes", threshold_approval=approval_path.name)
    return audit


def load_split(task, split, project=Path("."), *, raw=False):
    """Load cached crops. raw=True returns uint8 (N,64,64) for train-time augmentation before normalize()."""
    if task not in {"eye", "mouth"} or split not in {"train", "val", "test", "external"}:
        raise ValueError("Invalid task or split")
    if split in {"test", "external"} and os.environ.get("MSD_ALLOW_TEST") != "1":
        raise PermissionError("Holdout access is restricted to notebook 06")
    with np.load(project / "data/interim" / f"crops_{task}_{split}.npz", allow_pickle=False) as data:
        images = data["images"] if raw else normalize(data["images"])
        return dict(images=images, labels=data["labels"], image_ids=data["image_ids"])


def load_groups(image_ids, project=Path(".")):
    """Map image_id -> group_id from the G2 manifest; every id must be present and active."""
    manifest = pd.read_csv(project / "data/processed/manifest.csv", usecols=["image_id", "group_id", "exclude_reason"])
    lookup = manifest.loc[manifest.exclude_reason.isna()].set_index("image_id").group_id
    missing = [image_id for image_id in image_ids if image_id not in lookup.index]
    if missing:
        raise KeyError(f"{len(missing)} image_id tidak ada di manifest aktif, contoh: {missing[:3]}")
    return lookup.loc[list(image_ids)].astype(str).to_numpy()


def phash_cross_pairs(project, task, *, max_distance=4, splits=("val", "train")):
    """Nearest train neighbour by pHash Hamming distance for each val image (train/val only, no pixels read)."""
    manifest = pd.read_csv(project / "data/processed/manifest.csv", dtype={"phash": str})
    active = manifest[manifest.exclude_reason.isna() & manifest.task.eq(task)]
    query, pool = (active[active.split.eq(split)] for split in splits)
    pool_hash = np.array([int(value, 16) for value in pool.phash], dtype=np.uint64)
    rows = []
    for row in query.itertuples():
        xor = pool_hash ^ np.uint64(int(row.phash, 16))
        distances = np.array([bin(int(value)).count("1") for value in xor])
        nearest = int(distances.argmin())
        if distances[nearest] <= max_distance:
            match = pool.iloc[nearest]
            rows.append(dict(val_image_id=row.image_id, val_path=row.rel_path, val_label=int(row.label),
                             val_group=row.group_id, train_image_id=match.image_id, train_path=match.rel_path,
                             train_label=int(match.label), train_group=match.group_id,
                             distance=int(distances[nearest])))
    return pd.DataFrame(rows), len(query)


def save_pair_grids(project, pairs, out_dir, *, per_sheet=12):
    """Write side-by-side val|train sheets to an untracked folder for human review. Returns sheet paths."""
    import cv2

    raw = project / "data/raw"
    train_root = (raw / "kaggle/dataset_new/train").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sheets = []
    for start in range(0, len(pairs), per_sheet):
        tiles = []
        for row in pairs.iloc[start:start + per_sheet].itertuples():
            pair = []
            for rel in (row.val_path, row.train_path):
                path = (raw / rel).resolve()
                if not path.is_relative_to(train_root):
                    raise PermissionError(f"Path di luar pool train: {rel}")
                pair.append(cv2.resize(read_image(path), (240, 180)))
            tile = np.hstack(pair)
            text = f"d={row.distance} val:{row.val_label} train:{row.train_label}"
            cv2.putText(tile, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            tiles.append(tile)
        while len(tiles) % 3:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
        path = out_dir / f"pairs_{start // per_sheet:02d}.jpg"
        cv2.imwrite(str(path), sheet)
        sheets.append(path)
    return sheets


def train_diagnostics(active, seed=42):
    result = {}
    for task, part in active.loc[active.split.eq("train")].groupby("task"):
        features = part[["width", "height", "channels", "intensity_mean", "intensity_std"]]
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        estimator = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed))
        scores = cross_val_score(estimator, features, part.label, groups=part.group_id,
                                 cv=cv, scoring="roc_auc", error_score="raise")
        counts = part.label.value_counts()
        result[task] = dict(metadata_roc_auc_mean=float(scores.mean()), metadata_roc_auc_folds=scores.tolist(),
                            shortcut_risk=bool(scores.mean() > 0.7),
                            class_weights={str(label): len(part) / (2 * int(counts[label])) for label in (0, 1)})
    return result


def prepare_g2(project, *, seed=42):
    import cv2

    interim = project / "data/interim"
    processed = project / "data/processed"
    metrics = project / "reports/metrics"
    raw = project / "data/raw"
    train = (raw / "kaggle/dataset_new/train").resolve()
    eda = json.loads((metrics / "eda_summary.json").read_text(encoding="utf-8"))
    if eda["gate"]["status"] != "passed_with_notes":
        raise RuntimeError("G1 has not passed")
    manifest = pd.read_csv(interim / "manifest_raw.csv", dtype={"phash": str})
    if len(manifest) != eda["decoded_images"] or manifest.path.duplicated().any():
        raise ValueError("Interim manifest does not match G1 inventory")
    manifest["rel_path"] = "kaggle/" + manifest.path
    manifest["image_id"] = manifest.rel_path.map(lambda path: hashlib.sha256(path.encode()).hexdigest())
    manifest["source_dataset"] = "yawn_eye"
    manifest["domain"] = manifest.task.map({"eye": "rgb_eye", "mouth": "rgb_face"})
    manifest["subject_id"] = ""
    manifest["group_id"] = manifest.candidate_group
    manifest["group_source"] = "neardup_cluster"
    manifest["mode"] = manifest.channels.map({1: "L", 3: "BGR", 4: "BGRA"})
    manifest["attrs_json"] = "{}"
    manifest["exclude_reason"] = ""
    manifest["split"] = "unassigned"
    failed = {path for record in eda["facemesh_train"]["by_class"].values() for path in record["roi_failed_paths"]}
    mouth = manifest.task.eq("mouth")
    manifest["landmark_ok"] = pd.Series(pd.NA, index=manifest.index, dtype="boolean")
    manifest.loc[mouth, "landmark_ok"] = ~manifest.loc[mouth, "path"].isin(failed)
    manifest.loc[manifest.path.isin(failed), "exclude_reason"] = "landmark_fail"
    eligible = manifest[manifest.exclude_reason.eq("")]
    for _, same in eligible.groupby("md5"):
        if same[["label", "task"]].drop_duplicates().shape[0] > 1:
            manifest.loc[same.index, "exclude_reason"] = "exact_duplicate_conflicting_labels"
        else:
            manifest.loc[same.index[1:], "exclude_reason"] = "exact_duplicate"
    rng = np.random.default_rng(seed)
    eligible = manifest[manifest.exclude_reason.eq("")]
    for _, cluster in eligible.groupby("near_cluster"):
        if len(cluster) > 5:
            representatives = [int(rng.choice(part.index)) for _, part in cluster.groupby(["task", "label"])]
            remaining = cluster.index.difference(representatives)
            keep = representatives + rng.choice(remaining, size=5 - len(representatives), replace=False).tolist()
            manifest.loc[cluster.index.difference(keep), "exclude_reason"] = "near_duplicate_cluster_cap"
    eligible = manifest[manifest.exclude_reason.eq("")]
    if eligible.group_id.isna().any() or eligible.domain.isna().any() or not eligible.label.isin([0, 1]).all():
        raise ValueError("Invalid group, domain or label before split")
    strata = eligible.label.astype(str) + "_" + eligible.domain
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    for fold, (_, indices) in enumerate(splitter.split(eligible, strata, groups=eligible.group_id)):
        manifest.loc[eligible.iloc[indices].index, "split"] = {0: "test", 1: "val"}.get(fold, "train")
    active = manifest[manifest.exclude_reason.eq("")]
    checks = {
        "groups_present": bool(active.group_id.astype(str).str.strip().ne("").all()),
        "groups_do_not_cross": not bool(active.groupby("group_id").split.nunique().gt(1).any()),
        "clusters_do_not_cross": not bool(active.groupby("near_cluster").split.nunique().gt(1).any()),
        "exact_hash_unique": not bool(active.md5.duplicated().any()),
        "original_test_untouched": bool(active.rel_path.str.startswith("kaggle/dataset_new/train/").all()),
        "labels_binary": bool(active.label.isin([0, 1]).all()),
    }
    distribution = {}
    for task in ("eye", "mouth"):
        task_rows = active[active.task.eq(task)]
        overall = task_rows.label.mean()
        distribution[task] = {}
        for split in ("train", "val", "test"):
            part = task_rows[task_rows.split.eq(split)]
            groups = {str(label): part.loc[part.label.eq(label), "group_id"].nunique() for label in (0, 1)}
            shift = abs(part.label.mean() - overall) if len(part) else None
            distribution[task][split] = dict(images=len(part), positive=int(part.label.sum()), groups_per_class=groups,
                                             positive_share_delta=shift)
            checks[f"{task}_{split}_class_share"] = shift is not None and bool(shift <= 0.03)
            checks[f"{task}_{split}_enough_groups"] = min(groups.values()) >= 5
    audit = dict(gate="G2", status="awaiting_threshold_confirmation" if all(checks.values()) else "failed",
                 checks=checks, distribution=distribution, external="not_applicable_single_dataset",
                 excluded=manifest.loc[manifest.exclude_reason.ne(""), "exclude_reason"].value_counts().to_dict(),
                 scope="exploratory pseudo-groups; original test not used")
    split_info = dict(seed=seed, strategy="StratifiedGroupKFold(7): fold 0=test, fold 1=val", pre_version=PRE_VERSION,
                      splits={split: dict(images=len(part), sha256=hashlib.sha256(
                          "\n".join(sorted(part.image_id)).encode()).hexdigest())
                              for split, part in active.groupby("split")})
    audit_file = metrics / "leakage_audit.json"
    preliminary = dict(audit, status="preparing_caches") if all(checks.values()) else audit
    audit_file.write_text(json.dumps(preliminary, indent=2) + "\n", encoding="utf-8")
    if not all(checks.values()):
        return audit
    audit["train_diagnostics"] = train_diagnostics(active, seed)
    with FaceLandmarks(interim / "face_landmarker.task") as detector:
        for (task, split), part in active[active.split.isin(["train", "val"])].groupby(["task", "split"]):
            crops = []
            for row in part.itertuples():
                path = (raw / row.rel_path).resolve()
                if not path.is_relative_to(train) or hashlib.md5(path.read_bytes()).hexdigest() != row.md5:
                    raise ValueError(f"Path outside train or image changed since audit: {row.rel_path}")
                image = read_image(path)
                if task == "mouth":
                    detected = detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    roi = regions(image, detected[0], task) if detected else []
                    if not roi:
                        raise RuntimeError(f"FaceMesh result changed since audit: {row.rel_path}")
                    image = roi[0]
                crops.append(to_uint8_64(image))
            np.savez_compressed(interim / f"crops_{task}_{split}.npz", images=np.stack(crops),
                                labels=part.label.to_numpy(), image_ids=part.image_id.to_numpy(dtype=str))
    split_file = processed / "splits/split_v1.json"
    split_file.parent.mkdir(parents=True, exist_ok=True)
    columns = ["image_id", "source_dataset", "rel_path", "task", "label", "raw_label", "domain", "subject_id",
               "group_id", "group_source", "split", "md5", "phash", "width", "height", "mode", "landmark_ok",
               "attrs_json", "exclude_reason", "near_cluster"]
    manifest[columns].to_csv(processed / "manifest.csv", index=False)
    split_file.write_text(json.dumps(split_info, indent=2) + "\n", encoding="utf-8")
    audit = apply_g2_approval(audit, metrics)
    audit_file.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit
