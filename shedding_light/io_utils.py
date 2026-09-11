"""Image I/O and data persistence utilities."""

import json
import os

import numpy as np
from PIL import Image

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

from .converter import inverse_tonemap


def load_image(image_path, apply_gamma=False):
    """Load an image as float32 [0, 1] via PIL."""
    img = np.array(Image.open(image_path).convert("RGB")) / 255.0
    if apply_gamma:
        img = inverse_tonemap(img)
    return img.astype(np.float32)


def load_exr(image_path):
    """Load an HDR EXR image in linear RGB space."""
    import cv2
    image = cv2.imread(str(image_path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_json(json_path):
    with open(json_path) as f:
        return json.load(f)


def save_json(data, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=_json_safe_default)


def _json_safe_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def compute_angular_error(vec1, vec2):
    """Compute angular error in degrees between two direction vectors (or arrays).

    Returns a float when both inputs are single vectors, otherwise an array
    with one entry per row.
    """
    vec1 = np.asarray(vec1, dtype=np.float64)
    vec2 = np.asarray(vec2, dtype=np.float64)
    single = vec1.ndim == 1 and vec2.ndim == 1
    if vec1.ndim == 1:
        vec1 = vec1[np.newaxis, :]
    if vec2.ndim == 1:
        vec2 = vec2[np.newaxis, :]
    dot = np.sum(vec1 * vec2, axis=1) / (
        np.linalg.norm(vec1, axis=1) * np.linalg.norm(vec2, axis=1)
    )
    dot = np.clip(dot, -1, 1)
    err = np.degrees(np.arccos(dot))
    return float(err[0]) if single else err
