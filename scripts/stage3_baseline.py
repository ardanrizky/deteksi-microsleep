"""Tahap 3 — Baseline geometri mulut (G3). Pengganti notebooks/03_baseline_geometri.ipynb.

Jalankan dari folder proyek (setelah tahap 2 lulus):
    .venv\\Scripts\\python.exe scripts\\stage3_baseline.py

Yang dilakukan:
  1. Cek G2 lulus dan ambang Bab 3 disetujui.
  2. Ambil gambar mulut train+val (tanpa alasan eksklusi), ekstrak landmark dan fitur geometri.
  3. Latih baseline hanya pada train: MAR (skor mentah), regresi logistik, Random Forest, dan MLP kecil.
  4. Pilih ambang di validasi (recall tertinggi pada precision >= 0,90), hitung AP dan CI bootstrap per pseudo-grup.
  5. Tulis reports/metrics/baseline_val.json. Holdout tidak dibuka (holdout_images_read = 0).
"""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from shared.geometry import mouth_baseline_features  # noqa: E402
from shared.landmarks import FaceLandmarks, regions  # noqa: E402
from shared.metrics import select_threshold, summarize_validation  # noqa: E402
from shared.preprocessing import read_image  # noqa: E402

SEED = 42
RAW = PROJECT / "data/raw"
TRAIN_ROOT = (RAW / "kaggle/dataset_new/train").resolve()
METRICS = PROJECT / "reports/metrics"


def check_gates():
    g2 = json.loads((METRICS / "leakage_audit.json").read_text(encoding="utf-8"))
    if g2["status"] != "passed_with_notes" or not all(g2["checks"].values()):
        raise SystemExit("G2 belum lulus. Jalankan tahap 2 dulu.")
    targets = json.loads((METRICS / g2["threshold_approval"]).read_text(encoding="utf-8"))
    if targets.get("approved") is not True:
        raise SystemExit("Ambang Bab 3 belum disetujui.")
    return targets["mouth_validation"]["min_precision_yawn"]


def extract(pool):
    """Landmarks + geometry for every pool image. Images without a usable ROI are recorded as skipped."""
    records, skipped = [], []
    with FaceLandmarks(PROJECT / "data/interim/face_landmarker.task") as detector:
        for row in pool.itertuples(index=False):
            path = (RAW / row.rel_path).resolve()
            if not path.is_relative_to(TRAIN_ROOT) or hashlib.md5(path.read_bytes()).hexdigest() != row.md5:
                raise RuntimeError(f"Path tidak sah atau file berubah: {row.rel_path}")
            rgb = cv2.cvtColor(read_image(path), cv2.COLOR_BGR2RGB)
            detection = detector.detect_with_pose(rgb)
            if detection is None or not regions(rgb, detection[0], "mouth"):
                skipped.append(row.image_id)
                continue
            values = mouth_baseline_features(*detection)
            if not np.isfinite(values).all():
                skipped.append(row.image_id)
                continue
            records.append(dict(image_id=row.image_id, group_id=row.group_id, split=row.split,
                                label=row.label, values=values))
    return pd.DataFrame(records, columns=["image_id", "group_id", "split", "label", "values"]), skipped


def main():
    min_precision = check_gates()
    manifest = pd.read_csv(PROJECT / "data/processed/manifest.csv", dtype={"phash": str})
    mask = manifest.task.eq("mouth") & manifest.split.isin(["train", "val"]) & manifest.exclude_reason.isna()
    pool = manifest.loc[mask].sort_values("image_id").copy()
    if pool.groupby("group_id").split.nunique().gt(1).any():
        raise SystemExit("Pseudo-grup melintasi train dan validasi.")
    print("Pool mulut:\n", pool.groupby(["split", "label"]).size().unstack(fill_value=0))

    features, skipped = extract(pool)
    coverage = {}
    for split in ("train", "val"):
        eligible = int(pool.split.eq(split).sum())
        usable = int(features.split.eq(split).sum())
        coverage[split] = dict(eligible=eligible, usable=usable, fraction=usable / eligible if eligible else 0.0)
    print("Cakupan:", coverage)
    for split in ("train", "val"):
        if set(features.loc[features.split.eq(split), "label"]) != {0, 1}:
            raise SystemExit(f"Kedua label wajib tersedia di {split}.")

    train_rows = features.loc[features.split.eq("train")]
    val_rows = features.loc[features.split.eq("val")]
    train_x, val_x = np.stack(train_rows["values"]), np.stack(val_rows["values"])
    train_y, val_y = train_rows.label.to_numpy(), val_rows.label.to_numpy()
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", random_state=SEED)),
        "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32,), max_iter=2000,
                                                              random_state=SEED)),
    }
    scores = {"mar": val_x[:, 0]}
    for name, estimator in models.items():
        scores[name] = estimator.fit(train_x, train_y).predict_proba(val_x)[:, 1]

    results = {}
    for name, score in scores.items():
        threshold, rule = select_threshold(val_y, score, min_precision)
        results[name] = dict(threshold=threshold, threshold_rule=rule,
                             **summarize_validation(val_y, score, threshold, val_rows.group_id.to_numpy(), seed=SEED))

    artifact = dict(gate="G3", status="passed_with_notes", seed=SEED, split="val", task="mouth",
                    eye_landmark_baseline="not_applicable_single_eye_roi", min_precision=min_precision,
                    coverage=coverage, skipped_image_ids=skipped, holdout_images_read=0,
                    validation_image_ids=val_rows.image_id.tolist(), models=results,
                    metrics_note="AP and CI over exploratory pseudo-groups; thresholds selected on val")
    path = METRICS / "baseline_val.json"
    path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    print("\nBaseline (validasi):")
    table = pd.DataFrame({name: {"AP": r["average_precision"], "AP_CI_lo": r["average_precision_ci95"][0],
                                  "precision": r["precision"], "recall": r["recall"], "FP": r["confusion_matrix"][0][1],
                                  "FN": r["confusion_matrix"][1][0]} for name, r in results.items()}).T
    print(table.round(4).to_string())
    print("\nDitulis:", path)
    print("Holdout dibaca: 0")


if __name__ == "__main__":
    main()
