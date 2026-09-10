"""Tests for KL divergence metrics."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="opencv-python-headless required")

from shedding_light.metrics.kl import kl_probe_intensity, joint_entropy, spatial_kl


def test_kl_identical_distributions():
    vals = np.random.rand(1000)
    kl = kl_probe_intensity(vals, vals)
    assert kl < 0.01


def test_kl_different_distributions():
    gt = np.random.rand(1000) * 0.3
    gen = np.random.rand(1000) * 0.3 + 0.7
    kl = kl_probe_intensity(gt, gen)
    assert kl > 0.5


def test_kl_non_negative():
    gt = np.random.rand(500)
    gen = np.random.rand(500)
    kl = kl_probe_intensity(gt, gen)
    assert kl >= 0


def test_joint_entropy_non_negative():
    vals = np.random.rand(500)
    h = joint_entropy(vals, vals)
    assert h >= 0


def test_spatial_kl_identical():
    vals = np.random.rand(100) + 0.01
    kl = spatial_kl(vals, vals)
    assert kl < 0.01
