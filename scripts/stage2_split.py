"""Tahap 2 — Deduplikasi, pembagian per pseudo-grup, dan audit kebocoran (G2).

Jalankan dari folder proyek (setelah tahap 1 lulus):
    .venv\\Scripts\\python.exe scripts\\stage2_split.py

Yang dilakukan:
  1. Panggil shared.data_utils.prepare_g2: duplikat persis, batas 5 per klaster, ROI mulut, StratifiedGroupKFold(7),
     audit kebocoran, dan cache crop (data/interim/crops_*.npz). Fold 0 = holdout internal, fold 1 = validasi.
     Test bawaan tidak pernah dibaca.
  2. Baca hasil dari reports/metrics/leakage_audit.json dan tampilkan tabelnya.
  3. Hitung ulang sensitivitas pHash validasi mulut terhadap train (jarak <= 3, 4, ...).
  4. Buat lembar tinjauan pasangan pHash jarak <= 4 (train/val) untuk mulut. Keputusan manusia diisi di
     reports/metrics/phash4_review_mouth.json (human_verdict). Tahap 4 untuk mulut menolak jalan sebelum ini terisi.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from shared.data_utils import load_split, phash_cross_pairs, prepare_g2, save_pair_grids  # noqa: E402

METRICS = PROJECT / "reports/metrics"
REVIEW_JSON = METRICS / "phash4_review_mouth.json"


def print_audit(audit):
    rows = []
    for task, splits in audit["distribution"].items():
        for split, values in splits.items():
            rows.append(dict(task=task, split=split, images=values["images"], positive=values["positive"],
                             groups_0=values["groups_per_class"]["0"], groups_1=values["groups_per_class"]["1"]))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nPemeriksaan:")
    for name, ok in audit["checks"].items():
        print(f"  {'OK ' if ok else 'GAGAL'} {name}")
    print("\nDikecualikan:", audit["excluded"])
    print("Status G2:", audit["status"])


def verify_loads(audit):
    """Cache crop harus sesuai jumlah di audit, dan holdout harus tetap terkunci."""
    for task, splits in audit["distribution"].items():
        for split in ("train", "val"):
            data = load_split(task, split, PROJECT)
            expected = splits[split]["images"]
            assert data["images"].shape == (expected, 64, 64, 1), (task, split, data["images"].shape)
            assert int(data["labels"].sum()) == splits[split]["positive"], (task, split)
            print(f"  cache {task}/{split}: {data['images'].shape[0]} gambar, positif {int(data['labels'].sum())}")
    import os
    os.environ.pop("MSD_ALLOW_TEST", None)
    for split in ("test", "external"):
        try:
            load_split("eye", split, PROJECT)
        except PermissionError:
            print(f"  akses '{split}' ditolak (benar)")
        else:
            raise AssertionError(f"Holdout '{split}' tidak terkunci")


def sensitivity():
    manifest = pd.read_csv(PROJECT / "data/processed/manifest.csv", dtype={"phash": str})
    active = manifest[manifest.exclude_reason.isna()]
    rows = []
    for task, subset in active.groupby("task"):
        train_hashes = [int(value, 16) for value in subset.loc[subset.split.eq("train"), "phash"]]
        val = subset.loc[subset.split.eq("val")]
        nearest = [min((int(value, 16) ^ other).bit_count() for other in train_hashes) for value in val.phash]
        rows.append(dict(task=task, validation_images=len(val), validation_groups=val.group_id.nunique(),
                         largest_val_group=int(val.group_id.value_counts().max()),
                         **{f"<=_{limit}": sum(d <= limit for d in nearest) for limit in (3, 4, 5, 6, 8)}))
    return pd.DataFrame(rows)


def mouth_review():
    pairs, n_val = phash_cross_pairs(PROJECT, "mouth", max_distance=4)
    sheets = save_pair_grids(PROJECT, pairs, PROJECT / "data/interim/phash4_review") if len(pairs) else []
    previous = json.loads(REVIEW_JSON.read_text(encoding="utf-8")) if REVIEW_JSON.is_file() else {}
    review = dict(task="mouth", n_val=int(n_val), val_with_train_neighbor_le4=int(len(pairs)),
                  by_distance={str(k): int(v) for k, v in pairs.distance.value_counts().sort_index().items()}
                  if len(pairs) else {},
                  same_label_share=float((pairs.val_label == pairs.train_label).mean()) if len(pairs) else None,
                  sheets=[str(p.relative_to(PROJECT)) for p in sheets],
                  human_verdict=previous.get("human_verdict"), reviewer_note=previous.get("reviewer_note", ""))
    REVIEW_JSON.write_text(json.dumps(review, indent=2) + "\n", encoding="utf-8")
    return review


def main():
    print("Menjalankan pembagian G2 ...")
    audit = prepare_g2(PROJECT, seed=42)
    print_audit(audit)
    if not all(audit["checks"].values()):
        raise SystemExit("Audit kebocoran gagal. Perbaiki sebelum lanjut.")
    print("\nVerifikasi cache dan penjagaan holdout:")
    verify_loads(audit)
    print("\nSensitivitas pHash validasi terhadap train:")
    print(sensitivity().to_string(index=False))
    review = mouth_review()
    print("\nPasangan pHash jarak <= 4 (validasi mulut):", review["val_with_train_neighbor_le4"],
          "dari", review["n_val"])
    print("Lembar tinjauan:", review["sheets"][:3], "...")
    print("human_verdict saat ini:", review["human_verdict"])
    if review["human_verdict"] is None:
        print(f"\nLANGKAH MANUSIA: tinjau lembar, lalu isi human_verdict di {REVIEW_JSON.relative_to(PROJECT)}")
        print('  "no_session_crossing" jika tidak ada sesi yang melintasi split, atau "session_crossing" jika ada.')


if __name__ == "__main__":
    main()
