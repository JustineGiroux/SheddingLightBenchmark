"""Tests for colour space conversions."""

import numpy as np
import pytest

from shedding_light.converter import (
    display_image,
    inverse_tonemap,
    sRGB2Linear,
    convert_cartesian2polar,
    convert_polar2cartesian,
)


def test_inverse_tonemap_roundtrip():
    image = np.random.rand(10, 10, 3).astype(np.float32)
    linear = inverse_tonemap(image, gamma=2.2)
    recovered = display_image(linear, gamma=2.2)
    np.testing.assert_allclose(recovered, image, atol=1e-5)


def test_srgb_to_linear_black_white():
    assert sRGB2Linear(np.array(0.0)) == pytest.approx(0.0, abs=1e-8)
    assert sRGB2Linear(np.array(1.0)) == pytest.approx(1.0, abs=1e-6)


def test_srgb_to_linear_midtones():
    mid = sRGB2Linear(np.array(0.5))
    assert 0.0 < mid < 0.5


def test_polar_cartesian_roundtrip():
    vecs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    vecs = vecs / np.linalg.norm(vecs, axis=-1, keepdims=True)
    theta, phi = convert_cartesian2polar(vecs)
    recovered = convert_polar2cartesian(theta, phi)
    np.testing.assert_allclose(
        recovered / np.linalg.norm(recovered, axis=-1, keepdims=True),
        vecs,
        atol=1e-4,
    )
