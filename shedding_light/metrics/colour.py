"""Colour accuracy metrics: Delta E (CIE76/94/2000), angular colour error, hue error.

Requires the `colour-science` package: pip install colour-science
"""

import numpy as np
from PIL import Image
from skimage.color import rgb2lab
from skimage.metrics import structural_similarity as ssim

from ..ldo import create_sphere_mask, PROBE_MASK_RADIUS, PROBE_SIZE

_MASK_CACHE = None


def get_probe_mask():
    global _MASK_CACHE
    if _MASK_CACHE is None:
        raw = create_sphere_mask(size_pixels=PROBE_SIZE, radius=PROBE_MASK_RADIUS)
        _MASK_CACHE = raw[..., 0] > 0
    return _MASK_CACHE


def _to_lab(image):
    """Convert sRGB [0,1] image to CIE-Lab via colour-science."""
    import colour as colour_lib
    return colour_lib.XYZ_to_Lab(colour_lib.sRGB_to_XYZ(image))


def delta_E_76(original, generated, mask):
    """CIE76 Delta E via skimage: Euclidean distance in Lab space, mean over mask."""
    if np.sum(mask) == 0:
        return np.nan
    lab1 = rgb2lab(original)
    lab2 = rgb2lab(generated)
    per_pixel = np.sqrt(np.sum((lab1 - lab2) ** 2, axis=-1))
    return np.mean(per_pixel[mask])


def _ssim_masked(img1, img2, mask, data_range, channel_axis=None):
    """SSIM restricted to the bounding box of the mask."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    r0, r1 = np.argmax(rows), len(rows) - np.argmax(rows[::-1])
    c0, c1 = np.argmax(cols), len(cols) - np.argmax(cols[::-1])
    return float(ssim(img1[r0:r1, c0:c1], img2[r0:r1, c0:c1],
                      data_range=data_range, channel_axis=channel_axis))


def _angular_error_2d(vec1, vec2):
    """Angular error between two 2D vectors in degrees."""
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    n1 = np.linalg.norm(vec1)
    n2 = np.linalg.norm(vec2)
    if n1 == 0 or n2 == 0:
        return np.nan
    cos_theta = np.clip(np.dot(vec1, vec2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def compute_colour_metrics(original, generated, mask):
    """Compute a comprehensive set of colour accuracy metrics.

    Both inputs should be float32 [0, 1] RGB images.
    Uses colour-science for Lab conversion (CIE XYZ intermediate) to match
    the original pipeline exactly.

    Returns a dict of metric values.
    """
    import colour as colour_lib

    nan_result = {
        "delta_E_94": np.nan, "delta_E_2000": np.nan, "delta_E_ab": np.nan,
        "delta_E_ab_mean": np.nan, "delta_E_2000_mean": np.nan,
        "lightness_error": np.nan, "chroma_error": np.nan,
        "ssim_L": np.nan, "ssim_ab": np.nan,
        "angular_error_ab": np.nan, "hue_error_ab": np.nan,
    }
    if np.sum(mask) == 0:
        return nan_result

    lab1 = _to_lab(original)
    lab2 = _to_lab(generated)

    de94 = colour_lib.delta_E(lab1, lab2, method="CIE 1994")
    de2000 = colour_lib.delta_E(lab1, lab2, method="CIE 2000")
    de_ab = np.sqrt((lab1[..., 1] - lab2[..., 1]) ** 2 + (lab1[..., 2] - lab2[..., 2]) ** 2)
    l_err = np.abs(lab1[..., 0] - lab2[..., 0])
    c1 = np.sqrt(lab1[..., 1] ** 2 + lab1[..., 2] ** 2)
    c2 = np.sqrt(lab2[..., 1] ** 2 + lab2[..., 2] ** 2)

    ssim_L = _ssim_masked(lab1[..., 0], lab2[..., 0], mask, data_range=100.0)
    ssim_ab = _ssim_masked(lab1[..., 1:3], lab2[..., 1:3], mask, data_range=256.0, channel_axis=-1)

    avg_ab_1 = np.mean(lab1[mask, 1:3], axis=0)
    avg_ab_2 = np.mean(lab2[mask, 1:3], axis=0)
    delta_E_ab_mean = np.sqrt((avg_ab_1[0] - avg_ab_2[0]) ** 2 + (avg_ab_1[1] - avg_ab_2[1]) ** 2)
    angular_error_ab = _angular_error_2d(avg_ab_1, avg_ab_2)

    avg_lab_1 = np.mean(lab1[mask, :3], axis=0)
    avg_lab_2 = np.mean(lab2[mask, :3], axis=0)
    de2000_mean = colour_lib.delta_E(avg_lab_1, avg_lab_2, method="CIE 2000")

    h1 = np.degrees(np.arctan2(avg_ab_1[1], avg_ab_1[0]))
    h2 = np.degrees(np.arctan2(avg_ab_2[1], avg_ab_2[0]))
    hue_err = abs(h1 - h2)
    if hue_err > 180:
        hue_err = 360 - hue_err

    return {
        "delta_E_94": float(np.mean(de94[mask])),
        "delta_E_2000": float(np.mean(de2000[mask])),
        "delta_E_ab": float(np.mean(de_ab[mask])),
        "delta_E_ab_mean": float(delta_E_ab_mean),
        "delta_E_2000_mean": float(de2000_mean),
        "lightness_error": float(np.mean(l_err[mask])),
        "chroma_error": float(np.mean(np.abs(c1[mask] - c2[mask]))),
        "ssim_L": ssim_L,
        "ssim_ab": ssim_ab,
        "angular_error_ab": float(angular_error_ab),
        "hue_error_ab": float(hue_err),
    }


def compute_for_probe_pair(gen_probe_path, gt_probe_path):
    """Compute colour metrics for a generated vs GT probe pair.

    Args:
        gen_probe_path: path to generated probe PNG (256x256).
        gt_probe_path: path to GT probe (gray256.jpg or similar).

    Returns:
        Dict of colour metrics plus average RGB values.
    """
    mask = get_probe_mask()
    gen = np.array(Image.open(gen_probe_path).convert("RGB")) / 255.0
    gt = np.array(Image.open(gt_probe_path).convert("RGB")) / 255.0

    metrics = compute_colour_metrics(gt, gen, mask)

    avg_real = np.mean(gt[mask], axis=0) if np.sum(mask) > 0 else np.zeros(3)
    avg_gen = np.mean(gen[mask], axis=0) if np.sum(mask) > 0 else np.zeros(3)
    metrics["avg_colour_real_r"] = float(avg_real[0])
    metrics["avg_colour_real_g"] = float(avg_real[1])
    metrics["avg_colour_real_b"] = float(avg_real[2])
    metrics["avg_colour_gen_r"] = float(avg_gen[0])
    metrics["avg_colour_gen_g"] = float(avg_gen[1])
    metrics["avg_colour_gen_b"] = float(avg_gen[2])

    n1, n2 = np.linalg.norm(avg_real), np.linalg.norm(avg_gen)
    if n1 > 1e-10 and n2 > 1e-10:
        cos_a = np.clip(np.dot(avg_real, avg_gen) / (n1 * n2), -1, 1)
        metrics["angular_error_rgb"] = float(np.degrees(np.arccos(cos_a)))
    else:
        metrics["angular_error_rgb"] = np.nan

    return metrics
