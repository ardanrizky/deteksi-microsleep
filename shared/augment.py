"""Train-only augmentation on uint8 grayscale crops (modelling-guide 6.4 step 2).

Operates before shared.preprocessing.normalize so photometric changes act on pixel values,
the same way the camera would change them. Never apply to val/test.
"""
import cv2
import numpy as np

# Default spec from modelling-guide 6.4; other levels scale geometric/photometric ranges.
_DEFAULT = dict(flip=0.5, rotate=10.0, scale=0.10, translate=0.08, brightness=0.25, contrast=0.30,
                gamma=(0.7, 1.5), blur_p=0.3, blur_sigma=1.5, noise_p=0.3, noise_sigma=0.03,
                erase_p=0.2, jpeg_p=0.2, jpeg_quality=(40, 95))
LEVELS = {
    "off": None,
    "light": dict(_DEFAULT, rotate=5.0, scale=0.05, translate=0.04, brightness=0.12, contrast=0.15,
                  gamma=(0.85, 1.2), blur_p=0.15, noise_p=0.15, erase_p=0.0, jpeg_p=0.1),
    "default": _DEFAULT,
    "strong": dict(_DEFAULT, rotate=15.0, scale=0.15, translate=0.12, brightness=0.35, contrast=0.40,
                   gamma=(0.6, 1.7), blur_p=0.4, noise_p=0.4, erase_p=0.3, jpeg_p=0.3),
}


def augment_image(image, rng, spec):
    """Augment one uint8 (H,W) crop. Rotation stays <=20 deg; no vertical flip or elastic warp."""
    height, width = image.shape
    out = image
    if rng.random() < spec["flip"]:
        out = out[:, ::-1]
    angle = rng.uniform(-spec["rotate"], spec["rotate"])
    scale = 1.0 + rng.uniform(-spec["scale"], spec["scale"])
    shift = rng.uniform(-spec["translate"], spec["translate"], size=2) * (width, height)
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    matrix[:, 2] += shift
    out = cv2.warpAffine(np.ascontiguousarray(out), matrix, (width, height), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    values = out.astype(np.float32) / 255.0
    values = values * (1.0 + rng.uniform(-spec["brightness"], spec["brightness"]))
    mean = values.mean()
    values = (values - mean) * (1.0 + rng.uniform(-spec["contrast"], spec["contrast"])) + mean
    values = np.clip(values, 0.0, 1.0) ** rng.uniform(*spec["gamma"])
    if rng.random() < spec["blur_p"]:
        sigma = rng.uniform(0.0, spec["blur_sigma"])
        if sigma > 0.05:
            values = cv2.GaussianBlur(values, (0, 0), sigma)
    if rng.random() < spec["noise_p"]:
        values = values + rng.normal(0.0, rng.uniform(0.0, spec["noise_sigma"]), values.shape)
    if rng.random() < spec["erase_p"]:  # small bright patch: glasses glare
        size = int(rng.integers(max(2, width // 10), max(3, width // 5)))
        top, left = int(rng.integers(0, height - size)), int(rng.integers(0, width - size))
        values[top:top + size, left:left + size] = rng.uniform(0.8, 1.0)
    out = (np.clip(values, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if rng.random() < spec["jpeg_p"]:
        quality = int(rng.integers(spec["jpeg_quality"][0], spec["jpeg_quality"][1] + 1))
        ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            out = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return out


def augment_batch(images, rng, level="default"):
    """Augment a uint8 (N,H,W) batch with the named level; 'off' returns the input unchanged."""
    if level not in LEVELS:
        raise ValueError(f"Unknown augmentation level: {level}")
    spec = LEVELS[level]
    if spec is None:
        return images
    return np.stack([augment_image(image, rng, spec) for image in images])
