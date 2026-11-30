import numpy as np
from PIL import Image, ImageOps


CLASSES = {"eye": ["open", "closed"], "mouth": ["no_yawn", "yawn"]}
PRE_VERSION = "pre_v1"


def read_image(path):
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def pad_to_square(image):
    import cv2

    height, width = image.shape[:2]
    size = max(height, width)
    top, left = (size - height) // 2, (size - width) // 2
    return cv2.copyMakeBorder(image, top, size - height - top, left, size - width - left, cv2.BORDER_REPLICATE)


def to_uint8_64(image, size=64):
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.resize(pad_to_square(gray), (size, size), interpolation=cv2.INTER_AREA)


def normalize(gray, per_image_norm=True):
    values = gray.astype(np.float32) / 255.0
    if per_image_norm:
        values = (values - values.mean(axis=(-2, -1), keepdims=True)) / (
            values.std(axis=(-2, -1), keepdims=True) + 1e-6
        )
    return values[..., None]


def preprocess_roi(image, size=64, per_image_norm=True):
    return normalize(to_uint8_64(image, size), per_image_norm)


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def preprocess(rgb):
    image = Image.fromarray(rgb).convert("L")
    return np.asarray(ImageOps.pad(image, (64, 64), Image.Resampling.BILINEAR))[..., None]
