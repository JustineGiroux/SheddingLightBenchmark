"""Tests for sphere geometry utilities."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="opencv-python-headless required")

from shedding_light.ldo import create_sphere_mask, create_sphere_normals, sh_basis


def test_sphere_mask_shape():
    mask = create_sphere_mask(size_pixels=256, radius=122)
    assert mask.shape == (256, 256, 3)
    assert mask.dtype == np.uint8


def test_sphere_mask_is_circular():
    mask = create_sphere_mask(size_pixels=256, radius=100)
    binary = mask[..., 0] > 0
    area = binary.sum()
    expected_area = np.pi * 100**2
    assert abs(area - expected_area) / expected_area < 0.02


def test_sphere_normals_shape():
    normals = create_sphere_normals(size_pixels=256)
    assert normals.shape == (256, 256, 3)


def test_sphere_normals_unit_length():
    normals = create_sphere_normals(size_pixels=128)
    mask = create_sphere_mask(size_pixels=128, radius=60)
    inside = mask[..., 0] > 0
    lengths = np.linalg.norm(normals[inside], axis=-1)
    np.testing.assert_allclose(lengths, 1.0, atol=0.05)


def test_sphere_normals_centre_points_at_camera():
    normals = create_sphere_normals(size_pixels=256)
    centre = normals[128, 128]
    assert centre[2] > 0.9


def test_sh_basis_shape():
    normals = create_sphere_normals(size_pixels=64)
    mask = create_sphere_mask(size_pixels=64, radius=28)
    inside = mask[..., 0] > 0
    basis = sh_basis(normals[inside])
    assert basis.shape[1] == 9
    assert basis.shape[0] == inside.sum()
