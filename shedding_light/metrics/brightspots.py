"""Bright-spot light direction extraction from specular highlights."""

import numpy as np
import scipy.ndimage
from PIL import Image

from ..converter import inverse_tonemap
from ..ldo import create_sphere_mask, create_sphere_normals, PROBE_SIZE, PROBE_MASK_RADIUS

_NORMALS = None
_MASK_BOOL = None
_VIEW_DIR = np.array([0.0, 0.0, 1.0])


def _get_geometry():
    global _NORMALS, _MASK_BOOL
    if _NORMALS is None:
        _NORMALS = create_sphere_normals(size_pixels=PROBE_SIZE)
        raw_mask = create_sphere_mask(size_pixels=PROBE_SIZE, radius=PROBE_MASK_RADIUS)
        _MASK_BOOL = raw_mask[..., 0] > 0
    return _NORMALS, _MASK_BOOL


def get_brightspots(image, normals, mask, view_dir, minpct=99.2, area_limit=10):
    """Find specular highlights and compute light direction from sphere normals.

    Returns (result_list, largest_index, largest_patch).
    """
    image = image * mask[..., np.newaxis] if mask.ndim == 2 else image * mask
    filtered = scipy.ndimage.gaussian_filter(image, (5, 5, 0))

    if filtered.ndim == 3 and filtered.shape[2] > 1:
        intensity = np.dot(filtered[:, :, :3], [0.299, 0.587, 0.114])
    else:
        intensity = filtered
    intensity[~np.isfinite(intensity)] = 0

    minval = np.percentile(intensity[intensity > 0], minpct) if np.any(intensity > 0) else 0
    threshold_map = intensity >= minval
    labelarray, n = scipy.ndimage.label(threshold_map, np.ones((3, 3), dtype=bool))

    result = []
    largest = [0, 0]
    count = -1
    largest_patch = np.zeros_like(mask if mask.ndim == 2 else mask[..., 0])

    for i in range(1, n + 1):
        patch = np.argwhere(labelarray == i)
        area = len(patch)
        if area < area_limit:
            continue

        count += 1
        if area > largest[0]:
            largest = [area, count]
            largest_patch = np.where(labelarray == i, 1, 0)

        centre = scipy.ndimage.center_of_mass(intensity, labelarray, i)
        normal = normals[int(round(centre[0])), int(round(centre[1]))]
        L = 2.0 * np.dot(normal, view_dir) * normal - view_dir
        L /= np.linalg.norm(L)

        result.append({"centre": centre, "direction_lumiere": L, "area": area})

    # 2026-11-05 off-by-one fix: largest[1] is already the 0-based index of the largest spot in result.
    # It used to return largest[1] - 1 (the spot listed before the largest; -1 for a single spot).
    return result, (largest[1] if result else -1), largest_patch


def compute_for_probe(probe_path):
    """Compute bright-spot light direction for a single probe image.

    Returns dict with direction (NaN if no spots found) and spot count.
    """
    normals, mask = _get_geometry()
    image = np.array(Image.open(probe_path).convert("RGB")) / 255.0
    image = inverse_tonemap(image)

    spots, largest_idx, _ = get_brightspots(image, normals, mask, _VIEW_DIR)

    if not spots:
        return {
            "direction_lumiere_x": float("nan"),
            "direction_lumiere_y": float("nan"),
            "direction_lumiere_z": float("nan"),
            "num_brightspots": 0,
            "largest_area": 0,
        }

    best = spots[largest_idx] if largest_idx >= 0 and largest_idx < len(spots) else spots[0]
    return {
        "direction_lumiere_x": best["direction_lumiere"][0],
        "direction_lumiere_y": best["direction_lumiere"][1],
        "direction_lumiere_z": best["direction_lumiere"][2],
        "num_brightspots": len(spots),
        "largest_area": best["area"],
    }
