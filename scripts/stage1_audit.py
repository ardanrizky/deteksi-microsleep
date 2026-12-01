"""Tahap 1 — Audit dataset (G1). Pengganti notebooks/01_audit_dataset.ipynb.

Jalankan dari folder proyek:
    .venv\\Scripts\\python.exe scripts\\stage1_audit.py

Yang dilakukan (hanya train pool; folder test bawaan tidak dibuka):
  1. Catat environment dan inventaris folder/jumlah file.
  2. Baca semua gambar train: ukuran, kanal, intensitas, MD5. Pemetaan label dibuat di sini.
  3. Diagnostik metadata-saja (regresi logistik, pseudo-grup = nama file).
  4. Buat grid contoh per kelas untuk ditinjau manusia di data/interim/label_review/.
  5. Hitung pHash 64-bit, klaster near-duplicate (Hamming <= 3), dan kandidat pseudo-grup.
     Hasil: data/interim/manifest_raw.csv (dibaca oleh tahap 2).
  6. Cakupan ROI FaceMesh untuk mulut (butuh face_landmarker.task).
  7. Evaluasi gate G1 dari hasil di atas.

Status "class mapping supported" HANYA ditulis jika manusia sudah meninjau grid dan menyimpan
data/interim/label_review/visual_review.json. Skrip tidak menyatakan label sudah diverifikasi sendiri.
"""
import hashlib
import importlib.util
import json
import os
import platform
import random
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from shared.audit_gate import evaluate_g1  # noqa: E402

SEED = 42
RAW = PROJECT / "data/raw/kaggle"
TRAIN = RAW / "dataset_new/train"
METRICS = PROJECT / "reports/metrics"
INTERIM = PROJECT / "data/interim"
REVIEW = INTERIM / "label_review"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".pgm"}
MAPPING = {"Closed": ("eye", 1), "Open": ("eye", 0), "no_yawn": ("mouth", 0), "yawn": ("mouth", 1)}
PHASH_MAX_HAMMING = 3


def save_json(name, payload):
    (METRICS / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def environment():
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "opencv-contrib-python", "mediapipe", "tensorflow", "imagehash")
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except Exception:
            versions[package] = None
    return dict(python=platform.python_version(), executable=sys.executable, os=platform.platform(),
                cpu=platform.processor(), packages=versions,
                dependencies={name: importlib.util.find_spec(name) is not None for name in
                              ("cv2", "PIL", "imagehash", "mediapipe", "tensorflow", "sklearn")})


def inventory():
    counts = Counter(path.parent.relative_to(RAW).as_posix() for path in RAW.rglob("*")
                     if path.is_file() and path.suffix.lower() in EXTENSIONS)
    observed = sorted(path.name for path in RAW.iterdir() if path.is_dir())
    return dict(observed_top_level_folders=observed, image_files_by_folder=dict(sorted(counts.items())),
                image_file_total=sum(counts.values()))


def read_train():
    """Decode every train image once; record geometry, intensity, MD5. Returns frame, unreadable list."""
    records, unreadable = [], []
    for raw_label, (task, label) in MAPPING.items():
        for path in sorted((TRAIN / raw_label).iterdir()):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            if not path.resolve().is_relative_to(TRAIN.resolve()):
                raise ValueError(f"Path di luar train: {path}")
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                unreadable.append(path.relative_to(RAW).as_posix())
                continue
            height, width = image.shape[:2]
            gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            records.append(dict(task=task, label=label, raw_label=raw_label, stem=path.stem,
                                md5=hashlib.md5(path.read_bytes()).hexdigest(), width=width, height=height,
                                channels=1 if image.ndim == 2 else image.shape[2],
                                intensity_mean=float(gray.mean()), intensity_std=float(gray.std()),
                                rel=path.relative_to(RAW).as_posix()))
    return pd.DataFrame(records), unreadable


def label_summary(frame):
    by_label = {}
    for label, part in frame.groupby("raw_label"):
        by_label[label] = dict(files=len(part), width=[int(part.width.min()), int(part.width.max())],
                               height=[int(part.height.min()), int(part.height.max())],
                               channels={str(k): int(v) for k, v in part.channels.value_counts().items()})
    return by_label


def metadata_diagnostic(frame):
    """Metadata-only logistic regression with stem as group proxy. Diagnostic only, not a subject test."""
    diagnostics = {}
    for task, part in frame.groupby("task"):
        part = part.drop_duplicates("md5", keep=False)
        features = part[["width", "height", "channels", "intensity_mean", "intensity_std"]]
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        model = make_pipeline(StandardScaler(), LogisticRegression(random_state=SEED))
        scores = cross_val_score(model, features, part.label, groups=part.stem, cv=cv, scoring="roc_auc",
                                 error_score="raise")
        diagnostics[task] = dict(roc_auc_mean=float(scores.mean()), roc_auc_folds=scores.tolist(), n=len(part),
                                 group_proxy="filename stem; subject identity not verified")
    return diagnostics


def write_label_grids(frame, seed=SEED):
    """Random 25 per class as a contact sheet for human label review. Writes review.csv once (no overwrite)."""
    REVIEW.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    sample_rows = []
    for raw_label, (task, label) in MAPPING.items():
        rows = frame[frame.raw_label.eq(raw_label)]
        chosen = sorted(rng.choice(len(rows), size=min(25, len(rows)), replace=False).tolist())
        sheet = np.full((5 * 116, 5 * 150, 3), 245, dtype=np.uint8)
        for tile, index in enumerate(chosen):
            path = RAW / rows.iloc[index].rel
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            top, left = (tile // 5) * 116, (tile % 5) * 150
            scale = min(140 / image.shape[1], 90 / image.shape[0])
            preview = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
                                 interpolation=cv2.INTER_AREA)
            height, width = preview.shape[:2]
            sheet[top:top + height, left:left + width] = preview
            cv2.putText(sheet, path.name, (left + 2, top + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (30, 30, 30), 1)
            sample_rows.append(dict(raw_label=raw_label, path=rows.iloc[index].rel, review_label="", uncertain_reason=""))
        if not cv2.imwrite(str(REVIEW / f"{raw_label}_grid.jpg"), sheet):
            raise OSError(f"Gagal menulis grid {raw_label}")
    review_csv = REVIEW / "review.csv"
    if not review_csv.exists():
        pd.DataFrame(sample_rows).to_csv(review_csv, index=False)
    return len(sample_rows)


def near_duplicates(frame):
    """pHash 64-bit on grayscale; union-find over Hamming <= 3 pairs; candidate groups = clusters merged by
    (task, stem). Returns frame with phash, near_cluster, candidate_group; and pair list."""
    hashes = [int(str(imagehash.phash(Image.fromarray(cv2.cvtColor(cv2.imread(str(RAW / rel), cv2.IMREAD_COLOR),
                                                                   cv2.COLOR_BGR2GRAY)))), 16)
              for rel in frame.rel]
    parents = list(range(len(hashes)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    pairs = []
    for left, reference in enumerate(hashes):
        for right in range(left + 1, len(hashes)):
            distance = (reference ^ hashes[right]).bit_count()
            if distance <= PHASH_MAX_HAMMING:
                parents[root(right)] = root(left)
                pairs.append((frame.rel.iloc[left], frame.rel.iloc[right], distance))
    frame = frame.copy()
    frame["phash"] = [f"{value:016x}" for value in hashes]
    # near_cluster is the pHash cluster only (before merging by file stem), as in notebook 01.
    frame["near_cluster"] = [root(i) for i in range(len(frame))]
    for _, part in frame.groupby(["task", "stem"]):
        first = int(part.index[0])
        for index in part.index[1:]:
            parents[root(int(index))] = root(first)
    frame["candidate_group"] = [f"proxy-{root(i):04d}" for i in range(len(frame))]
    return frame, pairs


def near_summary(frame, pairs):
    sizes = frame.near_cluster.value_counts()
    conflicts = frame.groupby(["task", "near_cluster"]).label.nunique()
    return dict(hamming_max=PHASH_MAX_HAMMING, pair_count=len(pairs),
                non_singleton_clusters=int(sizes.gt(1).sum()), largest_cluster=int(sizes.max()),
                conflicting_task_clusters=int(conflicts.gt(1).sum()), candidate_groups=int(frame.candidate_group.nunique()))


def facemesh_coverage(frame):
    model_file = INTERIM / "face_landmarker.task"
    if importlib.util.find_spec("mediapipe") is None or not model_file.is_file():
        return dict(status="blocked", reason="MediaPipe atau face_landmarker.task tidak tersedia")
    from shared.landmarks import FaceLandmarks, regions

    coverage = {}
    with FaceLandmarks(model_file) as detector:
        for raw_label, subset in frame[frame.task.eq("mouth")].groupby("raw_label"):
            landmark_ok, roi_ok, failed = 0, 0, []
            for rel in subset.rel:
                image = cv2.imread(str(RAW / rel), cv2.IMREAD_COLOR)
                detection = detector.detect_with_pose(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                landmark_ok += detection is not None
                if detection is not None and regions(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), detection[0], "mouth"):
                    roi_ok += 1
                else:
                    failed.append(rel)
            coverage[raw_label] = dict(images=len(subset), landmark_ok=landmark_ok, roi_ok=roi_ok,
                                       roi_fraction=roi_ok / len(subset), roi_failed_paths=failed)
    return dict(status="measured", by_class=coverage, eye="not_applicable_single_eye_roi")


def visual_review():
    path = REVIEW / "visual_review.json"
    if not path.is_file():
        return dict(status="awaiting review", location="data/interim/label_review",
                    note="Buka grid, lalu tulis visual_review.json setelah peninjauan manusia.")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    METRICS.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)

    env = environment()
    env["audit_versions"] = dict(opencv=cv2.__version__)
    save_json("environment.json", env)
    inv = inventory()
    print("Inventaris:", inv["image_file_total"], "berkas gambar")

    frame, unreadable = read_train()
    print("Train terbaca:", len(frame), "| tidak terbaca:", len(unreadable))
    diagnostics = metadata_diagnostic(frame)
    n_grid = write_label_grids(frame)
    print("Contoh untuk tinjauan label:", n_grid, "gambar di", REVIEW)

    frame, pairs = near_duplicates(frame)
    frame.drop(columns=["rel"]).assign(path=frame.rel).to_csv(INTERIM / "manifest_raw.csv", index=False)
    pd.DataFrame(pairs, columns=["path_a", "path_b", "hamming"]).to_csv(REVIEW / "near_pairs.csv", index=False)

    summary = dict(inv, stage="01_audit", seed=SEED, source_dataset="yawn_eye",
                   source_url="https://www.kaggle.com/datasets/serenaraju/yawn-eye-dataset-new",
                   dataset_role="sole development source; original test locked; no external dataset",
                   training_runs=0, holdout_images_read=0, decoded_holdout_images=0,
                   decoded_images=len(frame), unreadable_train=unreadable,
                   exact_duplicate_excess=int(frame.md5.duplicated().sum()),
                   train_by_label=label_summary(frame), metadata_only_cv=diagnostics,
                   near_duplicate_train=near_summary(frame, pairs), visual_review=visual_review(),
                   facemesh_train=facemesh_coverage(frame))
    summary["gate"] = evaluate_g1(summary)
    save_json("eda_summary.json", summary)

    print("\nG1:", summary["gate"]["status"])
    for reason in summary["gate"]["reasons"]:
        print("  -", reason)
    print("Near-duplicate:", summary["near_duplicate_train"])
    print("FaceMesh:", summary["facemesh_train"].get("status"))


if __name__ == "__main__":
    main()
