"""Colour space and coordinate conversions."""

import numpy as np


def display_image(image, gamma=2.2):
    return np.power(np.clip(image, 0, None), 1.0 / gamma)


def inverse_tonemap(image, gamma=2.2):
    return np.power(np.clip(image, 0, 1), gamma)


def sRGB2Linear(image):
    return np.where(
        image <= 0.04045,
        image / 12.92,
        ((image + 0.055) / 1.055) ** 2.4,
    )


def convert_cartesian2polar(vec):
    x, y, z = vec[..., 0], vec[..., 2] * -1, vec[..., 1]
    theta = np.arctan2(x, y)
    phi = np.arcsin(np.clip(z / (np.linalg.norm(vec, axis=-1) + 1e-10), -1, 1))
    return theta, phi


def convert_polar2cartesian(theta, phi):
    x = np.sin(theta) * np.cos(phi)
    z = -np.cos(theta) * np.cos(phi)
    y = np.sin(phi)
    return np.stack([x, y, z], axis=-1)


def normalise_np_pos(positions):
    return positions / (np.linalg.norm(positions, axis=-1, keepdims=True) + 1e-10)
