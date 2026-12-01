import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from shared.data_utils import load_split
from shared.metrics import select_threshold

ROOT = Path(__file__).resolve().parent
SEED = 42
EPOCHS = 20
BATCH = 64

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def build_model():
    inputs = tf.keras.Input((64, 64, 1))
    x = inputs
    for filters in (16, 32, 64):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
    return model


def main():
    split_path = ROOT / "data/processed/splits/split_v1.json"
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    results = {}
    for task in ("eye", "mouth"):
        train = load_split(task, "train", ROOT)
        val = load_split(task, "val", ROOT)
        x_train, y_train = train["images"].astype("float32"), train["labels"].astype("int32")
        x_val, y_val = val["images"].astype("float32"), val["labels"].astype("int32")
        if x_train.shape[1:] != (64, 64, 1) or x_val.shape[1:] != (64, 64, 1):
            raise ValueError(f"Unexpected input shape for {task}")
        if not np.isfinite(x_train).all() or not np.isfinite(x_val).all():
            raise ValueError(f"Non-finite inputs for {task}")
        if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_val)) != {0, 1}:
            raise ValueError(f"Both labels must occur for {task}")

        model = build_model()
        class_counts = np.bincount(y_train, minlength=2)
        class_weight = {i: len(y_train) / (2 * int(class_counts[i])) for i in (0, 1)}
        augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal", seed=SEED),
            tf.keras.layers.RandomRotation(0.055, seed=SEED),
            tf.keras.layers.RandomTranslation(0.08, 0.08, seed=SEED),
            tf.keras.layers.RandomContrast(0.25, seed=SEED),
        ])
        inputs = model.input
        augmented_model = tf.keras.Model(inputs, model(augmentation(inputs)))
        augmented_model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                                loss="binary_crossentropy",
                                metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=5,
                                             restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_pr_auc", mode="max", factor=0.5,
                                                  patience=2, min_lr=1e-5),
        ]
        history = augmented_model.fit(x_train, y_train, validation_data=(x_val, y_val),
                                      epochs=EPOCHS, batch_size=BATCH, class_weight=class_weight,
                                      callbacks=callbacks, verbose=2)
        scores = augmented_model.predict(x_val, batch_size=BATCH, verbose=0).ravel()
        threshold, rule = select_threshold(y_val, scores, min_precision=0.90)
        pred = scores >= threshold
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_val, pred, average="binary", zero_division=0)
        ap = average_precision_score(y_val, scores)

        model_dir = ROOT / "models/experiments" / f"{task}_cnn_seed{SEED}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        model_dir.mkdir(parents=True, exist_ok=False)
        augmented_model.save(model_dir / "model.keras")
        record = {
            "task": task, "seed": SEED, "epochs_ran": len(history.history["loss"]),
            "best_val_pr_auc_during_fit": float(max(history.history["val_pr_auc"])),
            "val_average_precision": float(ap), "val_precision": float(precision),
            "val_recall": float(recall), "val_f1": float(f1),
            "threshold": float(threshold), "threshold_rule": rule,
            "confusion_matrix": tf.math.confusion_matrix(y_val, pred, num_classes=2).numpy().tolist(),
            "train_count": len(y_train), "val_count": len(y_val),
            "train_label_counts": class_counts.tolist(),
            "val_label_counts": np.bincount(y_val, minlength=2).tolist(),
            "input_shape": [64, 64, 1], "split_sha256": split_hash,
            "pre_version": "pre_v1", "framework": f"tensorflow-{tf.__version__}",
            "n_params": int(augmented_model.count_params()),
            "holdout_accessed": False,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (model_dir / "metadata.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        results[task] = record
        print(json.dumps(record, indent=2))

    report_path = ROOT / "reports/metrics/cnn_trainval_seed42.json"
    report_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
