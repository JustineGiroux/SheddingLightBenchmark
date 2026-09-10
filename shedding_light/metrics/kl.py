"""KL divergence and entropy metrics between generated and GT probes."""

import numpy as np
from PIL import Image
from scipy.special import rel_entr
from skimage.color import rgb2gray

from ..ldo import create_sphere_mask, PROBE_SIZE, PROBE_MASK_RADIUS

_MASK_CACHE = None


def _get_mask():
    global _MASK_CACHE
    if _MASK_CACHE is None:
        raw = create_sphere_mask(size_pixels=PROBE_SIZE, radius=PROBE_MASK_RADIUS)
        _MASK_CACHE = raw[..., 0] > 0
    return _MASK_CACHE


def kl_probe_intensity(gt_vals, gen_vals, n_bins=64, eps=1e-10):
    """KL divergence KL(gen || gt) on greyscale intensity histograms."""
    bins = np.linspace(0, 1, n_bins + 1)
    p_hist, _ = np.histogram(gen_vals, bins=bins, density=False)
    q_hist, _ = np.histogram(gt_vals, bins=bins, density=False)
    p_hist = p_hist.astype(float) + eps
    q_hist = q_hist.astype(float) + eps
    p_hist /= p_hist.sum()
    q_hist /= q_hist.sum()
    return float(np.sum(rel_entr(p_hist, q_hist)))


def joint_entropy(gt_vals, gen_vals, n_bins=64):
    """Shannon entropy of the 2D (gt, gen) joint histogram (bits)."""
    bins = np.linspace(0, 1, n_bins + 1)
    hist2d, _, _ = np.histogram2d(gt_vals, gen_vals, bins=[bins, bins])
    p = hist2d / hist2d.sum()
    p_nonzero = p[p > 0]
    return float(-np.sum(p_nonzero * np.log2(p_nonzero)))


def spatial_kl(gt_vals, gen_vals, eps=1e-10):
    """KL divergence treating each pixel as a probability mass."""
    p = gen_vals + eps
    q = gt_vals + eps
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(rel_entr(p, q)))


def compute_for_probe_pair(gen_probe_path, gt_probe_path):
    """Compute KL and entropy metrics for a generated vs GT probe pair.

    Returns dict with kl_intensity, joint_entropy, and spatial_kl.
    """
    mask = _get_mask()
    gen = rgb2gray(np.array(Image.open(gen_probe_path).convert("RGB")) / 255.0)
    gt = rgb2gray(np.array(Image.open(gt_probe_path).convert("RGB")) / 255.0)

    gen_vals = gen[mask]
    gt_vals = gt[mask]

    return {
        "kl_intensity": kl_probe_intensity(gt_vals, gen_vals),
        "joint_entropy": joint_entropy(gt_vals, gen_vals),
        "spatial_kl": spatial_kl(gt_vals, gen_vals),
    }
