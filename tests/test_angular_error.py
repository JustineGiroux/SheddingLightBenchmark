"""Tests for angular error computation."""

import numpy as np
import pytest

from shedding_light.io_utils import compute_angular_error


def test_identical_vectors():
    v = np.array([0.0, 0.0, 1.0])
    err = compute_angular_error(v, v)
    assert np.allclose(err, 0.0, atol=1e-6)


def test_opposite_vectors():
    v1 = np.array([0.0, 0.0, 1.0])
    v2 = np.array([0.0, 0.0, -1.0])
    err = compute_angular_error(v1, v2)
    assert np.allclose(err, 180.0, atol=1e-6)


def test_orthogonal_vectors():
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0])
    err = compute_angular_error(v1, v2)
    assert np.allclose(err, 90.0, atol=1e-6)


def test_45_degree_vectors():
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([1.0, 1.0, 0.0])
    err = compute_angular_error(v1, v2)
    assert np.allclose(err, 45.0, atol=1e-6)


def test_batch_computation():
    v1 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    v2 = np.array([[0, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    errs = compute_angular_error(v1, v2)
    expected = np.array([90.0, 0.0, 0.0])
    np.testing.assert_allclose(errs, expected, atol=1e-6)


def test_unnormalised_vectors():
    v1 = np.array([3.0, 0.0, 0.0])
    v2 = np.array([0.0, 5.0, 0.0])
    err = compute_angular_error(v1, v2)
    assert np.allclose(err, 90.0, atol=1e-6)
