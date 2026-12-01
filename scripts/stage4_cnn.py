"""Tahap 4 — Training CNN mata atau mulut (G4). Pengganti notebooks/04 dan 05.

Jalankan dari folder proyek (setelah tahap 1-3 lulus):
    .venv\\Scripts\\python.exe scripts\\stage4_cnn.py --task eye
    .venv\\Scripts\\python.exe scripts\\stage4_cnn.py --task mouth

Urutan di dalam skrip sama dengan notebook:
  0. Cek gate G2/G3 dan ambang. Untuk mulut, tinjauan pHash jarak 4 harus sudah berisi human_verdict
     "no_session_crossing"; jika "session_crossing", skrip berhenti.
  1. Sanity check: kontrak input/label, overfit 64 sampel (inferensi >= 0,99), kontrol label teracak (3 seed) +
     kontrol positif. Gagal = berhenti sebelum eksperimen.
  2. Tangga eksperimen seed 42 (E1 lalu E2, E4, E5, E6, E7), satu faktor per tahap.
  3. Ulang dua konfigurasi teratas dengan seed 43 dan 44, lalu pilih dengan aturan bab 8.
  4. Promosi ke models/<task>_cnn_v1/ (menolak menimpa), kalibrasi, threshold dari validasi, uji paritas.
  5. Kurva pembelajaran 25/50/75% dan keputusan G4 -> reports/metrics/g4_<task>.json.

Holdout dan test bawaan tidak pernah dibuka. Setiap run disimpan di models/experiments/<run_id>/.
"""
import argparse
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
os.environ.pop("MSD_ALLOW_TEST", None)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from shared import cnn  # noqa: E402

METRICS = PROJECT / "reports/metrics"


def check_gates(task):
    g2 = json.loads((METRICS / "leakage_audit.json").read_text(encoding="utf-8"))
    g3 = json.loads((METRICS / "baseline_val.json").read_text(encoding="utf-8"))
    if g2["status"] != "passed_with_notes" or not all(g2["checks"].values()):
        raise SystemExit("G2 belum lulus.")
    if g3["status"] != "passed_with_notes" or g3["holdout_images_read"] != 0:
        raise SystemExit("G3 belum lulus atau holdout pernah dibaca.")
    targets = json.loads((METRICS / g2["threshold_approval"]).read_text(encoding="utf-8"))
    if targets.get("approved") is not True:
        raise SystemExit("Ambang Bab 3 belum disetujui.")
    if task == "mouth":
        review_path = METRICS / "phash4_review_mouth.json"
        verdict = json.loads(review_path.read_text(encoding="utf-8")).get("human_verdict") if review_path.is_file() else None
        if verdict == "session_crossing":
            raise SystemExit("Sesi melintasi split: buat split_v2 dan ulangi G3 sebelum training.")
        if verdict != "no_session_crossing":
            raise SystemExit(f"Isi human_verdict di {review_path.relative_to(PROJECT)} setelah meninjau lembar pHash.")
    return targets, g2, g3


def show(title, frame):
    print(f"\n{title}")
    print(frame.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=["eye", "mouth"], required=True)
    args = parser.parse_args()
    task = args.task

    targets, g2, g3 = check_gates(task)
    min_precision = targets[f"{task}_validation"]["min_precision_closed" if task == "eye" else "min_precision_yawn"]
    base = dict(cnn.BASE_CONFIG[task])
    print(f"Task {task} | E1 {base} | min precision {min_precision}")

    data = cnn.load_task_data(task, PROJECT)
    show("Data (train/val):", pd.DataFrame({s: dict(images=len(p["labels"]), positive=int(p["labels"].sum()),
                                                   groups=len(set(p["groups"]))) for s, p in data.items()}).T.reset_index()
         .rename(columns={"index": "split"}))

    print("\n[1/5] Sanity check")
    contract = cnn.check_contract(task, data)
    overfit = cnn.overfit_small(task, data, max_steps=200)
    shuffled = cnn.shuffled_label_control(task, data, epochs=10)
    sanity = dict(task=task, smoke=False, contract=contract, overfit=overfit, shuffled=shuffled,
                  metadata_only_roc_auc=g2["train_diagnostics"][task]["metadata_roc_auc_mean"], holdout_images_read=0)
    (METRICS / f"g4_sanity_{task}.json").write_text(json.dumps(sanity, indent=2) + "\n", encoding="utf-8")
    print("  kontrak:", "lulus" if all(contract.values()) else "GAGAL", "| overfit inferensi:",
          round(overfit["inference_acc"], 3), "langkah", overfit["steps"], "| label teracak:", shuffled["passed"],
          "| maks |selisih|:", round(shuffled["max_abs_gap"], 3), "| kontrol positif:", round(shuffled["positive_control"]["class_gap"], 3))
    failed = [name for name, ok in contract.items() if not ok]
    if failed or not overfit["passed"] or not shuffled["passed"]:
        raise SystemExit(f"Sanity check gagal, berhenti: {failed or 'overfit/label teracak'}")

    print("\n[2/5] Tangga eksperimen (seed 42)")
    rows, choices = cnn.run_ladder(task, data, PROJECT, min_precision=min_precision, base=base,
                                   log=lambda message: print("  " + message))
    ladder = pd.DataFrame(rows)[["run_id", "stage", "config_json", "val_pr_auc", "val_precision", "val_recall",
                                 "train_pr_auc", "train_val_gap", "n_params"]]
    show("Hasil tangga:", ladder)

    print("\n[3/5] Tiga seed untuk dua konfigurasi teratas")
    seed_stats = cnn.repeat_top(task, rows, data, PROJECT, min_precision=min_precision, log=lambda m: print("  " + m))
    chosen = cnn.select_config(seed_stats)
    show("Seed:", pd.DataFrame(seed_stats)[["config_json", "n_params", "seeds", "val_aps", "mean", "sd", "se"]])
    print("Terpilih:", chosen["config_json"], "| aturan:", chosen["rule"], "| margin:", round(chosen["margin"], 4))

    print("\n[4/5] Promosi, kalibrasi, dan uji paritas")
    trained_on = "yawn_eye_dataset_new train pool, split_v1, pseudo-grup eksploratif"
    metadata = cnn.promote(task, chosen, data, PROJECT, min_precision=min_precision, trained_on=trained_on)
    parity = cnn.parity_checks(task, data, PROJECT)
    print("  paritas:", parity)
    print(f"  dipromosikan ke models/{task}_cnn_v1/ | threshold {metadata['threshold']:.4f} | "
          f"AP val {metadata['val']['pr_auc']:.4f}")

    print("\n[5/5] Kurva pembelajaran dan keputusan G4")
    curve = []
    config = json.loads(chosen["config_json"])
    order = np.random.default_rng(42).permutation(np.unique(data["train"]["groups"]))
    for fraction in (0.25, 0.50, 0.75):
        keep = np.isin(data["train"]["groups"], order[:int(round(fraction * len(order)))])
        if len(np.unique(data["train"]["labels"][keep])) < 2:
            continue
        subset = dict(data, train={key: value[keep] for key, value in data["train"].items()})
        run = cnn.train_run(task, config, 42, subset, PROJECT, stage=f"learning_curve_{int(fraction * 100)}",
                            min_precision=min_precision)
        curve.append(dict(fraction=fraction, n_train=int(keep.sum()), val_pr_auc=run["val_pr_auc"], run_id=run["run_id"]))
    curve.append(dict(fraction=1.0, n_train=len(data["train"]["labels"]), val_pr_auc=chosen["val_aps"][0],
                      run_id=chosen["run_ids"][0]))
    show("Kurva pembelajaran:", pd.DataFrame(curve))

    review = json.loads((METRICS / "phash4_review_mouth.json").read_text(encoding="utf-8")) if task == "mouth" else None
    g4 = cnn.evaluate_g4(task, sanity=sanity, seed_stats=seed_stats, chosen=chosen, metadata=metadata, parity=parity,
                         targets=targets, baseline=None if task == "eye" else g3, review=review)
    g4.update(smoke=False, learning_curve=curve, promoted=f"models/{task}_cnn_v1",
              run_ids=[row["run_id"] for row in rows],
              environment=dict(python=platform.python_version(), os=platform.platform(), cpu=platform.processor()))
    (METRICS / f"g4_{task}.json").write_text(json.dumps(g4, indent=2) + "\n", encoding="utf-8")
    print("\nG4", task, ":", g4["status"])
    for name, ok in g4["checks"].items():
        print(f"  {'OK ' if ok else 'GAGAL'} {name}")
    for note in g4["notes"]:
        print("  catatan:", note)
    print("Holdout dibaca: 0. Angka di atas adalah VALIDASI, bukan estimasi holdout.")


if __name__ == "__main__":
    main()
