"""Spherical Harmonics probe analysis — fit SH coefficients and extract light direction."""

import numpy as np
from PIL import Image

from ..converter import inverse_tonemap
from ..io_utils import load_exr
from ..ldo import (
    create_sphere_mask, create_sphere_normals,
    sh_basis, sh_light_direction,
    PROBE_SIZE, PROBE_MASK_RADIUS,
)

_SH_CACHE = {}


def _get_sh_mask_and_basis():
    if "mask" not in _SH_CACHE:
        mask_raw = create_sphere_mask(size_pixels=PROBE_SIZE, radius=PROBE_MASK_RADIUS)
        _SH_CACHE["mask"] = mask_raw[..., 0] > 0
        normals = create_sphere_normals(size_pixels=PROBE_SIZE)
        _SH_CACHE["basis"] = sh_basis(normals[_SH_CACHE["mask"]])
    return _SH_CACHE["mask"], _SH_CACHE["basis"]


def compute_sh_for_probe(probe_path, ldr_convert=True):
    """Compute SH coefficients and light direction for a single probe.

    Args:
        probe_path: path to probe image (PNG or EXR).
        ldr_convert: if True, apply inverse gamma for LDR PNGs.

    Returns:
        Dict with direction, intensity, SH coefficients, and reconstruction error.
    """
    mask, basis = _get_sh_mask_and_basis()
    luminance = np.array([0.2126, 0.7152, 0.0722])

    if str(probe_path).endswith(".exr"):
        image = load_exr(probe_path)
    else:
        image = np.array(Image.open(probe_path).convert("RGB")) / 255.0
        if ldr_convert:
            image = inverse_tonemap(image)

    direction, intensity, coeffs = sh_light_direction(
        image, basis, mask, luminance
    )

    original = image[mask]
    reconstructed = basis @ coeffs
    diff = original - reconstructed
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mean_val = float(np.mean(original))
    nrmse = rmse / mean_val if mean_val > 0 else 0.0

    return {
        "direction_lumiere_x": direction[0],
        "direction_lumiere_y": direction[1],
        "direction_lumiere_z": direction[2],
        "light_intensity": intensity,
        "SH_coefficients": coeffs.tolist() if isinstance(coeffs, np.ndarray) else coeffs,
        "sh_reconstruction_rmse": rmse,
        "sh_reconstruction_nrmse": nrmse,
    }
