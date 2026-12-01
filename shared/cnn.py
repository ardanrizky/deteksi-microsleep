"""CNN training for the eye and mouth classifiers (G4, modelling-guide 6.4-6.5 and chapter 8).

Data enters through shared.data_utils.load_split (train/val only) and is normalised with
shared.preprocessing.normalize, the same function the runtime uses. Every run is written to
models/experiments/<run_id>/ and appended to reports/metrics/experiments.csv; nothing is overwritten.
"""
import csv
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from shared.augment import augment_batch
from shared.data_utils import load_groups, load_split
from shared.metrics import apply_temperature, ece, fit_temperature, select_threshold, summarize_validation
from shared.preprocessing import CLASSES, PRE_VERSION, normalize, preprocess_roi, to_uint8_64

SEEDS = (42, 43, 44)
BASE_CONFIG = {
    # E1 per task. Mouth starts smaller and more regularised (guide 6.5).
    "eye": dict(filters=[16, 32, 64], dropout=0.3, lr=1e-3, per_image_norm=True, augment="default",
                batch=64, epochs=60, patience=8),
    "mouth": dict(filters=[8, 16, 32], dropout=0.5, lr=1e-3, per_image_norm=True, augment="strong",
                  batch=64, epochs=60, patience=8),
}
# Greedy ladder: each stage varies one factor around the current best (seed 42).
# E3 (input 48/96) needs crop caches at other sizes and E8 (domain-label cells) needs >1 domain;
# both are recorded as not run in reports/decisions.md.
LADDER = [
    ("E2", [dict(per_image_norm=False)]),
    ("E4", [dict(augment=level) for level in ("off", "light", "default", "strong")]),
    ("E5", [dict(filters=f) for f in ([8, 16, 32], [16, 32, 64], [24, 48, 96])]),
    ("E6", [dict(dropout=d) for d in (0.2, 0.3, 0.5)]),
    ("E7", [dict(lr=lr) for lr in (1e-3, 3e-4)]),
]
# Shuffled-label control, fixed on synthetic data before any real-data run: every seed's val class gap
# |mean p(pos) - mean p(neg)| must stay < SHUFFLED_MARGIN, and the true-label control (same budget) must reach
# POWER_MIN. On synthetic data the null gap reached 0.10 (each class is one tight cluster, so the whole class
# shares one random offset; per-image or per-group SEs understate this), while a label-path bug gives ~0.99.
SHUFFLED_MARGIN = 0.25
POWER_MIN = 0.50
GAP_FLAG = 0.05         # train AP - val AP above this is flagged as overfitting


def set_seed(seed):
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.config.experimental.enable_op_determinism()


BN_MOMENTUM = 0.9  # Keras default 0.99 needs hundreds of steps; this data gives ~11-14 steps per epoch


def build_cnn(input_shape=(64, 64, 1), filters=(16, 32, 64), dropout=0.3):
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=input_shape)
    x = inputs
    for width in filters:
        x = layers.Conv2D(width, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=BN_MOMENTUM)(x)
        x = layers.ReLU()(x)
        x = layers.MaxPool2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    return keras.Model(inputs, layers.Dense(1, activation="sigmoid")(x))


def class_weights(labels):
    labels = np.asarray(labels)
    total, positive = len(labels), int(labels.sum())
    return {0: total / (2 * (total - positive)), 1: total / (2 * positive)}


def _compile(model, lr):
    from tensorflow import keras

    model.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(curve="PR", name="pr_auc"), keras.metrics.AUC(name="roc_auc"),
                           keras.metrics.BinaryAccuracy(name="accuracy")])
    return model


def make_train_dataset(images, labels, *, batch, augment, per_image_norm, seed):
    """Keras PyDataset that reshuffles and re-augments every epoch, deterministically from the seed."""
    from tensorflow import keras

    weights = class_weights(labels)

    class TrainBatches(keras.utils.PyDataset):
        def __init__(self):
            super().__init__()
            self.epoch = 0
            self.order = np.random.default_rng([seed, 0]).permutation(len(labels))

        def __len__(self):
            return int(np.ceil(len(labels) / batch))

        def __getitem__(self, index):
            chosen = self.order[index * batch:(index + 1) * batch]
            rng = np.random.default_rng([seed, self.epoch, index])
            x = normalize(augment_batch(images[chosen], rng, augment), per_image_norm)
            y = labels[chosen].astype(np.float32)
            return x, y, np.array([weights[int(v)] for v in y], dtype=np.float32)

        def on_epoch_end(self):
            self.epoch += 1
            self.order = np.random.default_rng([seed, self.epoch]).permutation(len(labels))

    return TrainBatches()


def load_task_data(task, project):
    """Train/val crops (uint8), labels, ids and pseudo-groups. Holdout is never loaded here."""
    data = {}
    for split in ("train", "val"):
        part = load_split(task, split, project, raw=True)
        part["groups"] = load_groups(part["image_ids"], project)
        data[split] = part
    return data


def split_hash(project):
    path = Path(project) / "data/processed/splits/split_v1.json"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.is_file() else ""


def check_contract(task, data):
    """Input/label contract before any training (G4 sanity step 0)."""
    checks = {}
    for split, part in data.items():
        images, labels = part["images"], part["labels"]
        x = normalize(images[:256])
        checks[f"{split}_uint8_64x64"] = images.dtype == np.uint8 and images.shape[1:] == (64, 64)
        checks[f"{split}_normalized_finite"] = bool(np.isfinite(x).all()) and x.shape[1:] == (64, 64, 1)
        checks[f"{split}_per_image_standardized"] = bool(np.allclose(x.mean(axis=(1, 2, 3)), 0, atol=1e-3))
        checks[f"{split}_labels_binary_both"] = set(np.unique(labels).tolist()) == {0, 1}
        checks[f"{split}_ids_unique"] = len(set(part["image_ids"])) == len(part["image_ids"])
        checks[f"{split}_lengths_match"] = len(images) == len(labels) == len(part["groups"])
    checks["train_val_ids_disjoint"] = not set(data["train"]["image_ids"]) & set(data["val"]["image_ids"])
    checks["train_val_groups_disjoint"] = not set(data["train"]["groups"]) & set(data["val"]["groups"])
    checks["classes_contract"] = CLASSES[task][1] in ("closed", "yawn")
    return {name: bool(value) for name, value in checks.items()}


def overfit_small(task, data, *, seed=42, n=64, max_steps=200):
    """64 balanced train samples, no augmentation: accuracy on those samples must reach >=0.99 within max_steps.

    Measured in inference mode (BatchNorm moving statistics), which is stricter than the per-batch training metric
    and also catches normalisation-statistics problems.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    labels = data["train"]["labels"]
    chosen = np.concatenate([rng.choice(np.flatnonzero(labels == c), n // 2, replace=False) for c in (0, 1)])
    x, y = normalize(data["train"]["images"][chosen]), labels[chosen].astype(np.float32)
    config = BASE_CONFIG[task]
    model = _compile(build_cnn(filters=config["filters"], dropout=config["dropout"]), config["lr"])
    history = []
    for step in range(1, max_steps + 1):
        logs = model.train_on_batch(x, y, return_dict=True)
        if step % 10 == 0 or step == max_steps:
            inference_acc = float(((model.predict(x, verbose=0).ravel() >= 0.5) == y).mean())
            history.append(dict(step=step, train_acc=float(logs["accuracy"]), inference_acc=inference_acc,
                                loss=float(logs["loss"])))
            if inference_acc >= 0.99:
                break
    last = history[-1]
    return dict(n=n, max_steps=max_steps, steps=last["step"], train_acc=last["train_acc"],
                inference_acc=last["inference_acc"], criterion="inference_acc >= 0.99",
                passed=last["inference_acc"] >= 0.99, history=history)


def balanced_shuffled_labels(labels, seed):
    """Random labels with exactly zero correlation to the true labels: each true class gets a 50/50 split.

    A plain permutation leaves a chance correlation (~1/sqrt(n)) that a CNN can exploit on easily separable
    data, and rank-based AP amplifies it, which would look like leakage when there is none.
    """
    rng = np.random.default_rng(seed)
    shuffled = np.empty_like(labels)
    for value in (0, 1):
        index = np.flatnonzero(labels == value)
        fake = np.arange(len(index)) % 2
        shuffled[index] = rng.permutation(fake)
    return shuffled


def _fit_fixed(task, data, labels, *, seed, epochs):
    """Fixed-epoch fit without augmentation or val-based early stopping; returns val probabilities."""
    set_seed(seed)
    config = BASE_CONFIG[task]
    model = _compile(build_cnn(filters=config["filters"], dropout=config["dropout"]), config["lr"])
    train = make_train_dataset(data["train"]["images"], labels, batch=config["batch"], augment="off",
                               per_image_norm=True, seed=seed)
    model.fit(train, epochs=epochs, verbose=0)
    return model.predict(normalize(data["val"]["images"]), verbose=0).ravel()


def _class_gap(labels, scores):
    """Mean predicted probability of val positives minus val negatives."""
    return float(scores[labels == 1].mean() - scores[labels == 0].mean())


def shuffled_label_control(task, data, *, seeds=SEEDS, epochs=10):
    """Train on class-balanced random labels and check the model is NOT confident about the true val labels.

    Every seed's val class gap must be < SHUFFLED_MARGIN and the true-label control (same budget) must reach
    POWER_MIN. A label-path bug makes the model confidently follow the true labels (gap near 1). Val AP is
    reported but not used: on easily separable data a random-label model ranks the two clusters by chance
    (AP ~0.3 or ~1.0 per seed). This control does not detect near-duplicate leakage (neighbours carry random
    labels too) or metadata shortcuts; those are covered by the pHash audit and the metadata-only comparator.
    """
    val = data["val"]
    runs = []
    for seed in seeds:
        scores = _fit_fixed(task, data, balanced_shuffled_labels(data["train"]["labels"], seed), seed=seed,
                            epochs=epochs)
        runs.append(dict(seed=seed, class_gap=_class_gap(val["labels"], scores),
                         val_ap=float(average_precision_score(val["labels"], scores))))
    scores = _fit_fixed(task, data, data["train"]["labels"], seed=seeds[0], epochs=epochs)
    control = dict(class_gap=_class_gap(val["labels"], scores),
                   val_ap=float(average_precision_score(val["labels"], scores)))
    null_ok = all(abs(run["class_gap"]) < SHUFFLED_MARGIN for run in runs)
    powered = control["class_gap"] >= POWER_MIN
    return dict(epochs=epochs, shuffle="balanced_within_true_class",
                criterion="all abs(shuffled gap) < margin; positive-control gap >= power_min",
                margin=SHUFFLED_MARGIN, power_min=POWER_MIN, prevalence=float(val["labels"].mean()), runs=runs,
                max_abs_gap=max(abs(run["class_gap"]) for run in runs), positive_control=control,
                null_ok=null_ok, powered=powered, passed=null_ok and powered)


def _config_hash(config, seed):
    payload = json.dumps(dict(config, seed=seed), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:8]


def _new_run_dir(project, task, config, seed):
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    base = f"{task}_{stamp}_{_config_hash(config, seed)}"
    root = Path(project) / "models/experiments"
    run_id, counter = base, 1
    while (root / run_id).exists():
        counter += 1
        run_id = f"{base}-{counter}"
    (root / run_id).mkdir(parents=True)
    return run_id, root / run_id


EXPERIMENT_COLUMNS = ["run_id", "task", "stage", "config_json", "split_hash", "pre_version", "seed", "val_pr_auc",
                      "val_recall", "val_precision", "train_pr_auc", "train_val_gap", "threshold", "n_params",
                      "epochs_trained", "notes"]


def train_run(task, config, seed, data, project, *, stage="", min_precision=0.90, notes=""):
    """Train one configuration with one seed, save every artifact and log a row. Returns the row dict."""
    from tensorflow import keras

    set_seed(seed)
    model = _compile(build_cnn(filters=config["filters"], dropout=config["dropout"]), config["lr"])
    train, val = data["train"], data["val"]
    norm = config["per_image_norm"]
    x_val = normalize(val["images"], norm)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=config["patience"],
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5, patience=3, min_lr=1e-5),
    ]
    dataset = make_train_dataset(train["images"], train["labels"], batch=config["batch"],
                                 augment=config["augment"], per_image_norm=norm, seed=seed)
    history = model.fit(dataset, validation_data=(x_val, val["labels"].astype(np.float32)),
                        epochs=config["epochs"], callbacks=callbacks, verbose=0)
    val_scores = model.predict(x_val, verbose=0).ravel()
    train_scores = model.predict(normalize(train["images"], norm), verbose=0).ravel()
    threshold, rule = select_threshold(val["labels"], val_scores, min_precision)
    summary = summarize_validation(val["labels"], val_scores, threshold, val["groups"], seed=seed)
    train_ap = float(average_precision_score(train["labels"], train_scores))

    run_id, run_dir = _new_run_dir(project, task, config, seed)
    model.save(run_dir / "model.keras")
    (run_dir / "config.json").write_text(json.dumps(dict(config, seed=seed, stage=stage), indent=2), encoding="utf-8")
    (run_dir / "history.json").write_text(json.dumps({k: [float(v) for v in vs] for k, vs in history.history.items()},
                                                     indent=2), encoding="utf-8")
    with open(run_dir / "val_preds.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "p", "label", "group_id"])
        writer.writerows(zip(val["image_ids"], val_scores.tolist(), val["labels"].tolist(), val["groups"]))
    row = dict(run_id=run_id, task=task, stage=stage, config_json=json.dumps(config, sort_keys=True),
               split_hash=split_hash(project), pre_version=PRE_VERSION, seed=seed,
               val_pr_auc=summary["average_precision"], val_recall=summary["recall"],
               val_precision=summary["precision"], train_pr_auc=train_ap,
               train_val_gap=train_ap - summary["average_precision"], threshold=threshold,
               n_params=int(model.count_params()), epochs_trained=len(history.history["loss"]), notes=notes)
    (run_dir / "metrics.json").write_text(json.dumps(dict(row, threshold_rule=rule, val=summary), indent=2),
                                          encoding="utf-8")
    log = Path(project) / "reports/metrics/experiments.csv"
    new_file = not log.is_file()
    with open(log, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPERIMENT_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return row


def _pick(rows, current_key):
    """Highest val AP; ties (within 1e-6) keep the current config, else the one with fewest parameters."""
    best = max(row["val_pr_auc"] for row in rows)
    tied = [row for row in rows if row["val_pr_auc"] >= best - 1e-6]
    for row in tied:
        if row["config_json"] == current_key:
            return row
    return min(tied, key=lambda row: row["n_params"])


def run_ladder(task, data, project, *, min_precision, base=None, ladder=LADDER, seed=42, log=print):
    """Greedy one-factor ladder with seed 42. Returns all rows and the per-stage choices."""
    current = dict(base or BASE_CONFIG[task])
    rows = [train_run(task, current, seed, data, project, stage="E1", min_precision=min_precision)]
    tried = {rows[0]["config_json"]: rows[0]}
    log(f"E1 AP={rows[0]['val_pr_auc']:.4f}")
    choices = [dict(stage="E1", run_id=rows[0]["run_id"], config=current)]
    for stage, variants in ladder:
        stage_rows = [tried[json.dumps(current, sort_keys=True)]]
        for change in variants:
            config = dict(current, **change)
            key = json.dumps(config, sort_keys=True)
            if key not in tried:
                tried[key] = train_run(task, config, seed, data, project, stage=stage, min_precision=min_precision)
                rows.append(tried[key])
            stage_rows.append(tried[key])
        chosen = _pick(stage_rows, json.dumps(current, sort_keys=True))
        current = json.loads(chosen["config_json"])
        choices.append(dict(stage=stage, run_id=chosen["run_id"], config=current))
        log(f"{stage}: {len(stage_rows)} kandidat, pilih AP={chosen['val_pr_auc']:.4f} {chosen['config_json']}")
    return rows, choices


def repeat_top(task, rows, data, project, *, min_precision, top=2, seeds=SEEDS, log=print):
    """Re-run the top configs (by seed-42 val AP, then fewer params) with the remaining seeds."""
    unique = {}
    for row in sorted(rows, key=lambda r: (-r["val_pr_auc"], r["n_params"])):
        unique.setdefault(row["config_json"], row)
    candidates = list(unique.values())[:top]
    results = []
    for first in candidates:
        config = json.loads(first["config_json"])
        seed_rows = [first] + [train_run(task, config, seed, data, project, stage="seeds",
                                         min_precision=min_precision) for seed in seeds if seed != first["seed"]]
        aps = np.array([row["val_pr_auc"] for row in seed_rows])
        results.append(dict(config_json=first["config_json"], n_params=first["n_params"], run_ids=[r["run_id"] for r in seed_rows],
                            seeds=[r["seed"] for r in seed_rows], val_aps=aps.tolist(), mean=float(aps.mean()),
                            sd=float(aps.std(ddof=1)), se=float(aps.std(ddof=1) / np.sqrt(len(aps)))))
        log(f"{first['config_json']}: AP {aps.mean():.4f} ± {aps.std(ddof=1):.4f}")
    return results


def select_config(candidates):
    """Chapter 8: fewest parameters whose mean AP >= best mean - 1 SE (0.01 when SE is zero)."""
    best = max(candidates, key=lambda c: c["mean"])
    margin = best["se"] if best["se"] > 0 else 0.01
    eligible = [c for c in candidates if c["mean"] >= best["mean"] - margin]
    chosen = min(eligible, key=lambda c: (c["n_params"], -c["mean"]))
    return dict(chosen, rule="fewest_params_within_1se", margin=margin, best_mean=best["mean"])


def promote(task, chosen, data, project, *, min_precision, trained_on):
    """Calibrate (if ECE improves), pick the val threshold and copy the seed-42 run to models/<task>_cnn_v1/."""
    import shutil

    import tensorflow as tf
    from tensorflow import keras

    project = Path(project)
    run_id = chosen["run_ids"][chosen["seeds"].index(42)] if 42 in chosen["seeds"] else chosen["run_ids"][0]
    run_dir = project / "models/experiments" / run_id
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    model = keras.models.load_model(run_dir / "model.keras")
    val = data["val"]
    raw = model.predict(normalize(val["images"], config["per_image_norm"]), verbose=0).ravel()
    temperature = fit_temperature(val["labels"], raw)
    ece_before, ece_after = ece(val["labels"], raw), ece(val["labels"], apply_temperature(raw, temperature))
    if ece_after >= ece_before:
        temperature = 1.0
    scores = apply_temperature(raw, temperature)
    threshold, rule = select_threshold(val["labels"], scores, min_precision)
    summary = summarize_validation(val["labels"], scores, threshold, val["groups"], seed=42)
    target = project / f"models/{task}_cnn_v1"
    if (target / "model.keras").exists():
        raise FileExistsError(f"{target} sudah berisi model; buat versi baru, jangan menimpa")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "model.keras", target / "model.keras")
    metadata = {
        "version": f"{task}_cnn_v1", "task": task, "input_shape": [64, 64, 1], "classes": CLASSES[task],
        "positive_class": CLASSES[task][1], "pre_version": PRE_VERSION, "per_image_norm": config["per_image_norm"],
        "threshold": threshold,
        "threshold_rule": f"recall_at_precision>={min_precision:.2f}" if rule == "recall_at_precision" else rule,
        "threshold_applies_to": "temperature_scaled_probability", "threshold_realtime": None,
        "temperature": temperature, "ece_val": {"before": ece_before, "after": ece(val["labels"], scores)},
        "seed": int(config["seed"]), "n_params": int(model.count_params()), "framework": f"tensorflow-{tf.__version__}",
        "split_hash": split_hash(project), "run_id": run_id, "config": {k: v for k, v in config.items() if k != "stage"},
        "trained_on": trained_on,
        "val": {"pr_auc": summary["average_precision"], "pr_auc_ci95": summary["average_precision_ci95"],
                "precision": summary["precision"], "recall": summary["recall"], "f1": summary["f1"],
                "confusion_matrix": summary["confusion_matrix"], "n": int(len(val["labels"]))},
        "test": None, "external": None, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def parity_checks(task, data, project):
    """T1 (preprocessing) and T2 (saved model vs in-memory) on promoted artifacts."""
    from tensorflow import keras

    project = Path(project)
    metadata = json.loads((project / f"models/{task}_cnn_v1/metadata.json").read_text(encoding="utf-8"))
    norm = metadata["per_image_norm"]
    images = data["val"]["images"][:20]
    t1 = all(np.allclose(normalize(to_uint8_64(img), norm), preprocess_roi(img, per_image_norm=norm)) for img in images)
    on_disk = keras.models.load_model(project / f"models/{task}_cnn_v1/model.keras")
    source = keras.models.load_model(project / "models/experiments" / metadata["run_id"] / "model.keras")
    x = normalize(data["val"]["images"], norm)
    t2 = bool(np.allclose(on_disk.predict(x, verbose=0), source.predict(x, verbose=0), atol=1e-5))
    required = ["version", "task", "input_shape", "classes", "positive_class", "pre_version", "threshold",
                "threshold_rule", "temperature", "seed", "n_params", "framework", "split_hash", "run_id", "val"]
    t4 = all(metadata.get(key) not in (None, "") for key in required)
    t5 = metadata["classes"] == CLASSES[task] and metadata["positive_class"] in ("closed", "yawn")
    return dict(T1_preprocessing=bool(t1), T2_model=t2, T4_metadata=bool(t4), T5_labels=bool(t5))


def evaluate_g4(task, *, sanity, seed_stats, chosen, metadata, parity, targets, baseline=None, review=None):
    """Assemble the G4 decision. Baseline ceiling is a note, not a failure (guide 6.4)."""
    val = metadata["val"]
    if task == "eye":
        goal = targets["eye_validation"]
        meets = (val["recall"] >= goal["min_recall_closed"] and val["precision"] >= goal["min_precision_closed"]
                 and val["pr_auc"] >= goal["min_pr_auc"])
    else:
        goal = targets["mouth_validation"]
        meets = val["precision"] >= goal["min_precision_yawn"] and val["recall"] >= goal["min_recall_yawn"]
    chosen_sd = next(c["sd"] for c in seed_stats if c["config_json"] == chosen["config_json"])
    checks = dict(sanity_contract=all(sanity["contract"].values()), sanity_overfit=sanity["overfit"]["passed"],
                  sanity_shuffled_labels=sanity["shuffled"]["passed"],
                  seed_sd_ok=chosen_sd <= targets["max_pr_auc_seed_sd"], validation_targets=bool(meets),
                  **{f"parity_{k}": v for k, v in parity.items()})
    notes = []
    comparison = None
    if baseline is not None:
        best_name, best = max(baseline["models"].items(), key=lambda item: item[1]["average_precision"])
        beats = val["pr_auc"] > best["average_precision"]
        comparison = dict(cnn_ap=val["pr_auc"], best_baseline=best_name, best_baseline_ap=best["average_precision"],
                          cnn_beats_baseline=bool(beats), same_subset=baseline["coverage"]["val"]["fraction"] == 1.0)
        if not beats:
            notes.append(f"CNN tidak melampaui baseline {best_name} (AP {best['average_precision']:.3f}); baseline sudah "
                         "di plafon validasi sehingga perbandingan tidak membedakan model. Uji berpasangan di G5.")
    else:
        notes.append("Baseline landmark mata tidak berlaku (crop satu mata); tidak ada pembanding pada irisan yang sama.")
    if review is not None:
        checks["phash4_review_no_session_crossing"] = review.get("human_verdict") == "no_session_crossing"
    status = "passed_with_notes" if all(checks.values()) else "failed"
    return dict(gate="G4", task=task, status=status, checks=checks, notes=notes, baseline_comparison=comparison,
                chosen=dict(config=json.loads(chosen["config_json"]), mean_ap=chosen["mean"], sd=chosen_sd,
                            rule=chosen["rule"], margin=chosen["margin"]), holdout_images_read=0)
