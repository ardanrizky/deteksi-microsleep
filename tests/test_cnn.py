import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.augment import LEVELS, augment_batch  # noqa: E402
from shared.metrics import apply_temperature, ece, fit_temperature  # noqa: E402
from shared.preprocessing import CLASSES, normalize, preprocess_roi, to_uint8_64  # noqa: E402


def _crops(n=8, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(n, 64, 64), dtype=np.uint8)


def _write_cache(root, task, split, n=6):
    (root / "data/interim").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / f"data/interim/crops_{task}_{split}.npz", images=_crops(n),
                        labels=np.array([0, 1] * (n // 2)), image_ids=np.array([f"{split}{i}" for i in range(n)]))


def test_load_split_blocks_holdout(tmp_path, monkeypatch):
    from shared.data_utils import load_split

    monkeypatch.delenv("MSD_ALLOW_TEST", raising=False)
    _write_cache(tmp_path, "eye", "test")
    with pytest.raises(PermissionError):
        load_split("eye", "test", tmp_path)
    with pytest.raises(PermissionError):
        load_split("eye", "test", tmp_path, raw=True)


def test_load_split_raw_matches_normalized(tmp_path):
    from shared.data_utils import load_split

    _write_cache(tmp_path, "mouth", "train")
    raw = load_split("mouth", "train", tmp_path, raw=True)
    norm = load_split("mouth", "train", tmp_path)
    assert raw["images"].dtype == np.uint8 and raw["images"].shape == (6, 64, 64)
    assert np.allclose(normalize(raw["images"]), norm["images"])


def test_augment_shape_dtype_and_determinism():
    images = _crops()
    for level in LEVELS:
        a = augment_batch(images, np.random.default_rng(1), level)
        b = augment_batch(images, np.random.default_rng(1), level)
        assert a.shape == images.shape and a.dtype == np.uint8
        assert np.array_equal(a, b)
    assert augment_batch(images, np.random.default_rng(1), "off") is images
    assert not np.array_equal(augment_batch(images, np.random.default_rng(1), "default"), images)
    with pytest.raises(ValueError):
        augment_batch(images, np.random.default_rng(1), "extreme")


def test_t1_preprocessing_parity():
    rng = np.random.default_rng(3)
    for _ in range(20):
        h, w = rng.integers(20, 200, size=2)
        bgr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        for per_image in (True, False):
            assert np.allclose(normalize(to_uint8_64(bgr), per_image), preprocess_roi(bgr, per_image_norm=per_image))


def test_t2_model_save_load_parity(tmp_path):
    from tensorflow import keras

    from shared.cnn import build_cnn, set_seed

    set_seed(42)
    model = build_cnn(filters=(8, 16, 32))
    x = normalize(_crops(4))
    model.save(tmp_path / "model.keras")
    loaded = keras.models.load_model(tmp_path / "model.keras")
    assert np.allclose(model.predict(x, verbose=0), loaded.predict(x, verbose=0), atol=1e-5)


def test_t5_label_contract():
    assert CLASSES["eye"] == ["open", "closed"]
    assert CLASSES["mouth"] == ["no_yawn", "yawn"]


def test_balanced_shuffled_labels_have_zero_correlation():
    from shared.cnn import balanced_shuffled_labels

    labels = np.array([0] * 300 + [1] * 290)
    shuffled = balanced_shuffled_labels(labels, 42)
    for value in (0, 1):
        assert abs(shuffled[labels == value].mean() - 0.5) <= 0.5 / (labels == value).sum()
    assert not np.array_equal(shuffled, labels)


def test_class_weights_balance():
    from shared.cnn import class_weights

    weights = class_weights(np.array([0, 0, 0, 1]))
    assert weights[1] > weights[0] and np.isclose(3 * weights[0] + weights[1], 4)


def test_select_config_prefers_simpler_within_one_se():
    from shared.cnn import select_config

    big = dict(config_json="big", n_params=40000, mean=0.990, se=0.004, run_ids=["a"], seeds=[42])
    small = dict(config_json="small", n_params=9000, mean=0.988, se=0.002, run_ids=["b"], seeds=[42])
    far = dict(config_json="far", n_params=3000, mean=0.950, se=0.001, run_ids=["c"], seeds=[42])
    assert select_config([big, small, far])["config_json"] == "small"
    saturated = [dict(big, se=0.0, mean=1.0), dict(small, se=0.0, mean=0.995)]
    assert select_config(saturated)["config_json"] == "small"  # margin 0.01 when SE is zero


def test_temperature_and_ece():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 2000)
    overconfident = np.clip(np.where(labels == 1, 0.9, 0.1) + rng.normal(0, 0.05, 2000), 0.01, 0.99)
    flipped = rng.random(2000) < 0.2
    overconfident[flipped] = 1 - overconfident[flipped]
    temperature = fit_temperature(labels, overconfident)
    assert temperature > 1.0
    assert ece(labels, apply_temperature(overconfident, temperature)) < ece(labels, overconfident)


def test_shared_cnn_never_requests_holdout():
    import re

    source = (Path(__file__).resolve().parents[1] / "shared/cnn.py").read_text(encoding="utf-8")
    assert not re.search(r'load_split\([^)]*"(test|external)"', source) and "MSD_ALLOW_TEST" not in source
    assert re.search(r'for split in \("train", "val"\)', source)
    assert os.environ.get("MSD_ALLOW_TEST") != "1"


def test_notebooks_are_valid_and_do_not_open_holdout():
    import nbformat

    root = Path(__file__).resolve().parents[1] / "notebooks"
    for name in ("04_training_cnn_mata.ipynb", "05_training_cnn_mulut.ipynb"):
        notebook = nbformat.read(root / name, as_version=4)
        nbformat.validate(notebook)
        code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
        assert 'os.environ.pop("MSD_ALLOW_TEST", None)' in code
        assert "MSD_ALLOW_TEST\"] =" not in code and "load_split(TASK, \"test\"" not in code
        assert json.dumps(notebook.metadata["kernelspec"])
