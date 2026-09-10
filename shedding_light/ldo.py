"""Light Direction Optimisation via differentiable Cook-Torrance rendering.

This module estimates the light direction illuminating a sphere probe by fitting
a differentiable Cook-Torrance PBR renderer to the observed probe image. It also
provides a Spherical Harmonics (SH) fitting path as a faster alternative.
"""

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage.color import rgb2gray
from torch.nn.utils import parametrize
from tqdm import tqdm

from .converter import inverse_tonemap
from .io_utils import load_exr

PROBE_SIZE = 256
PROBE_MASK_RADIUS = 122


# ====================================================================
# Sphere geometry
# ====================================================================

def create_sphere_mask(size_pixels=PROBE_SIZE, centre=None, radius=PROBE_MASK_RADIUS):
    """Create a circular mask for the sphere probe."""
    if centre is None:
        centre = (size_pixels // 2, size_pixels // 2)
    mask = cv2.circle(
        np.zeros((size_pixels, size_pixels, 3), dtype=np.uint8),
        centre, radius, (255, 255, 255), -1,
    )
    return mask


def create_sphere_normals(size_pixels=PROBE_SIZE):
    """Create sphere normal map.

    Coordinate convention (Y-up world):
      x: right,  y: up,  z: towards camera
    """
    x = np.linspace(-1, 1, size_pixels)
    y = np.linspace(-1, 1, size_pixels)
    x, y = np.meshgrid(x, y)
    normals = np.stack([x, -y, np.sqrt(np.abs(1 - x**2 - y**2))], axis=-1)
    normals = normals / (np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-6)
    return normals


# ====================================================================
# Spherical Harmonics
# ====================================================================

def sh_basis(n):
    """Evaluate real SH basis up to order 2 at unit normals n.

    Input normals follow the create_sphere_normals() convention:
        n[:,0] = right,  n[:,1] = up,  n[:,2] = toward camera

    A coordinate swap maps these to the SH world frame:
        x_SH = right (n[:,0]),  y_SH = into scene (-n[:,2]),  z_SH = up (n[:,1])

    Returns 9 basis values per normal (N x 9 matrix).
    """
    x, z, y = n[:, 0], n[:, 1], n[:, 2] * -1

    return np.stack([
        np.ones_like(x) * 0.282095,                  # C0: DC
        0.488603 * y,                                  # C1: front-back
        0.488603 * z,                                  # C2: vertical
        0.488603 * x,                                  # C3: horizontal
        -1.092548 * x * y,                             # C4
        -1.092548 * y * z,                             # C5
        0.315392 * (3 * z**2 - 1),                     # C6
        1.092548 * x * z,                              # C7
        0.546274 * (x**2 - y**2),                      # C8
    ], axis=1)


def sh_light_direction(image, basis, mask, luminance=None, dering=False):
    """Fit SH coefficients via least-squares and extract light direction.

    Returns (direction, intensity, coefficients).
    """
    if luminance is None:
        luminance = np.array([0.2126, 0.7152, 0.0722])
    elif isinstance(luminance, list):
        luminance = np.array(luminance)

    coeffs = np.linalg.lstsq(basis, image[mask], rcond=None)[0]

    if dering:
        coeffs = deringing(coeffs)

    L1 = coeffs[1:4]
    L1_lum = L1 @ luminance if coeffs.ndim == 2 else L1

    direction = np.array([L1_lum[2], L1_lum[1], -1 * L1_lum[0]])
    norm_dir = np.linalg.norm(direction)
    direction /= norm_dir
    intensity = norm_dir / 0.488603

    return direction, intensity, coeffs


def deringing(coeffs, window=6.0):
    """Apply Lanczos-window deringing to SH coefficients."""
    deringed = np.zeros_like(coeffs)
    deringed[:, 0] += coeffs[:, 0]
    deringed[:, 1:4] += coeffs[:, 1:4] * math.pow(
        math.sin(math.pi / window) / (math.pi / window), 4.0
    )
    deringed[:, 4:9] += coeffs[:, 4:9] * math.pow(
        math.sin(2 * math.pi / window) / (2 * math.pi / window), 4.0
    )
    return deringed


def reconstruct_SH(B_all, coeffs, recon_img, mask):
    """Reconstruct an image from SH coefficients."""
    reconstructed = (B_all @ coeffs).clip(0, 1)
    recon_img[mask] = reconstructed
    return recon_img


def compute_sh_light_direction(image_paths, dering=False, greyscale=False,
                                mask_radius=PROBE_MASK_RADIUS):
    """Compute SH coefficients and light direction for each probe image.

    Args:
        image_paths: iterable of PNG/EXR paths (one probe each).
        dering: apply deringing to the SH coefficients.
        greyscale: convert to greyscale before fitting.
        mask_radius: radius for the sphere mask.

    Returns:
        List of result dicts with direction, intensity, and SH coefficients.
    """
    mask_raw = create_sphere_mask(radius=mask_radius)
    mask = mask_raw[..., 0] > 0
    normals = create_sphere_normals()
    basis = sh_basis(normals[mask])
    luminance = np.array([0.2126, 0.7152, 0.0722])

    results = []
    for image_path in tqdm(image_paths, desc="SH fitting"):
        if ".exr" in str(image_path):
            image = load_exr(image_path)
        else:
            image = inverse_tonemap(
                np.array(Image.open(image_path).convert("RGB")) / 255.0
            )

        if greyscale:
            image = np.mean(image * luminance, axis=-1)

        direction, intensity, coeffs = sh_light_direction(
            image, basis, mask, luminance, dering=dering
        )

        results.append({
            "direction_lumiere_x": direction[0],
            "direction_lumiere_y": direction[1],
            "direction_lumiere_z": direction[2],
            "light_intensity": intensity,
            "SH_coefficients": coeffs,
            "renderer": "SHLightDirection",
        })

    return results


# ====================================================================
# Differentiable rendering
# ====================================================================

def dotpos(a, b, dim=-1):
    """Clamped positive dot product."""
    return (a * b).sum(dim=dim, keepdim=True).clamp(0.0)


def CTSchlickGGX_render_sphere(light_dir, light_intensity, normals,
                                albedo, ambient, roughness, fresnel,
                                metallic, mask):
    """Cook-Torrance rendering with Schlick Fresnel and GGX geometry term."""
    view_dir = torch.tensor([0, 0, 1], device=light_dir.device).float()[None]

    NdotL = dotpos(normals[None], light_dir[:, :, None, None], dim=1)
    NdotV = dotpos(normals[None], view_dir[:, :, None, None], dim=1)

    halfway_vec = light_dir + view_dir
    halfway_vec = halfway_vec / (torch.norm(halfway_vec, dim=-1, keepdim=True) + 1e-8)
    NdotH = dotpos(normals[None], halfway_vec[:, :, None, None], dim=1)

    Fr = fresnel + (1.0 - fresnel) * (1.0 - NdotV) ** 5
    kD = (1.0 - Fr) * (1.0 - metallic.clamp(0))

    a2 = roughness ** 4
    NDF = a2 / (math.pi * ((NdotH**2) * (a2 - 1.0) + 1.0) ** 2)

    G_V = NdotV + torch.sqrt((NdotV**2) * (1 - a2) + a2)
    G_L = NdotL + torch.sqrt((NdotL**2) * (1 - a2) + a2)
    G = 1 / (G_L * G_V)

    F = fresnel + (1.0 - fresnel) * (1.0 - NdotH) ** 5
    specular = NDF * G * F

    return (
        ambient * albedo
        + ((kD * albedo) / math.pi + specular) * light_intensity * NdotL
    ) * mask


@torch.no_grad()
def initialise_light_direction(images):
    """Find rough initial light direction from brightest pixel."""
    B, _, H, W = images.shape
    images_BX = images.view(B, -1)

    idx = images_BX.argmax(1).view(-1, 1)
    idx_2 = torch.flip(images_BX, dims=[1]).argmax(1).view(-1, 1)
    idx_2 = images_BX.size(1) - 1.0 - idx_2

    indices_H = ((idx // H) + (idx_2 // H)) / 2.0
    indices_W = ((idx % W) + (idx_2 % W)) / 2.0
    indices_HW = torch.cat((indices_H, indices_W), dim=1)

    indices_YX = (indices_HW / H) * 2.0 - 1.0
    x = indices_YX[:, 1]
    y = -1.0 * indices_YX[:, 0]

    lat = torch.arcsin(y)
    cosLat = torch.cos(lat)
    z = torch.cos(torch.arcsin(x / cosLat))

    halfway_vecs = torch.stack((x, y, z), dim=-1)
    halfway_vecs /= torch.norm(halfway_vecs, dim=-1, keepdim=True) + 1e-16

    view_dir = torch.tensor([0.0, 0.0, 1.0], device=halfway_vecs.device)
    light_dir = 2 * dotpos(halfway_vecs, view_dir) * halfway_vecs - view_dir
    light_dir /= torch.norm(light_dir, dim=-1, keepdim=True) + 1e-16
    return light_dir, indices_HW


def has_settled(loss_history, window=50, threshold=1e-4):
    """Check if loss improvement over last `window` steps is below threshold."""
    if len(loss_history) < window:
        return False
    recent = loss_history[-window:]
    improvement = (recent[0] - recent[-1]) / (recent[0] + 1e-8)
    return improvement < threshold


# ====================================================================
# Parametrizations
# ====================================================================

class NormaliseVector(nn.Module):
    def forward(self, light_dir):
        return light_dir / (torch.norm(light_dir, dim=-1, keepdim=True) + 1e-16)

    def right_inverse(self, new_light_dir):
        return new_light_dir


class ConstrainParam(nn.Module):
    def __init__(self, lower=0, upper=1):
        super().__init__()
        self.lower = lower
        self.upper = upper

    def forward(self, parameter):
        return self.lower + (self.upper - self.lower) * torch.sigmoid(parameter)

    def right_inverse(self, new_parameter):
        return new_parameter


class PositiveParam(nn.Module):
    def forward(self, parameter):
        return torch.exp(parameter)

    def right_inverse(self, new_parameter):
        return new_parameter


class NonNegativeParam(nn.Module):
    def forward(self, parameter):
        return F.softplus(parameter) - math.log(2)

    def right_inverse(self, new_parameter):
        return torch.log(2 * torch.exp(new_parameter) - 1)


# ====================================================================
# Optimiser
# ====================================================================

class NormalisedLightDirection(nn.Module):
    """Base optimiser: fits light direction + material params via gradient descent."""

    def __init__(self, batch_size, x0_list=None, mask_radius=PROBE_MASK_RADIUS):
        super().__init__()

        if x0_list is None:
            light_dir = torch.rand(batch_size, 3) * 2 - 1
            light_dir /= torch.norm(light_dir, dim=-1, keepdim=True) + 1e-16
        else:
            if not isinstance(x0_list, torch.Tensor):
                x0_list = torch.tensor(x0_list, dtype=torch.float32)
            light_dir = x0_list

        self.light_dir = nn.Parameter(light_dir)
        parametrize.register_parametrization(self, "light_dir", NormaliseVector())

        mask = (
            torch.from_numpy(create_sphere_mask(radius=mask_radius) / 255.0)
            .permute(2, 0, 1).float().mean(dim=0).nan_to_num(0.0)
        )
        normals = (
            torch.from_numpy(create_sphere_normals()).permute(2, 0, 1).float() * mask
        )
        self.register_buffer("mask", mask)
        self.register_buffer("normals", normals)

        self.batch_len = batch_size
        self.albedo = nn.Parameter(torch.ones(batch_size)[:, None, None, None] * -1.07)
        parametrize.register_parametrization(self, "albedo", PositiveParam())

        self.fresnel = nn.Parameter(torch.ones(batch_size)[:, None, None, None] * -3.178)
        parametrize.register_parametrization(self, "fresnel", ConstrainParam())

        self.ambient = nn.Parameter(torch.ones(batch_size)[:, None, None, None] * 0.1)
        parametrize.register_parametrization(self, "ambient", NonNegativeParam())

    def initialise_parameters(self, data, initialise_ld):
        with torch.no_grad():
            if initialise_ld:
                est_light_dirs, _ = initialise_light_direction(data)
                self.light_dir = est_light_dirs
            self.ambient = torch.clamp_min(
                data.masked_fill(~self.mask.bool()[None, None], float('inf'))
                .amin(dim=(1, 2, 3))[:, None, None, None] / self.albedo,
                0.0,
            )

    def loss_function(self, loss_vector):
        return (
            loss_vector.abs().mean(dim=[1, 2, 3]).sum(),
            loss_vector.abs().mean(dim=[1, 2, 3]),
        )

    def train_loop(self, data, n_iterations=1500, lr=1e-2, initialise_ld=True,
                   device="cpu"):
        """Run gradient descent to fit light direction.

        Args:
            data: numpy array (B, H, W, C) of probe images in linear space.
            n_iterations: number of optimisation steps.
            lr: learning rate.
            initialise_ld: estimate initial direction from brightest pixel.
            device: torch device.

        Returns:
            light_dir: (B, 3) numpy array of estimated light directions.
            loss_history: list of loss values.
        """
        self.to(device)
        data = rgb2gray(data)
        data = torch.from_numpy(data).unsqueeze(1).float().to(device) * self.mask

        self.initialise_parameters(data, initialise_ld)

        optimiser = torch.optim.Adam(self.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser, mode="min", factor=0.5, patience=50
        )

        loss_history = []
        for _ in range(n_iterations):
            optimiser.zero_grad()
            loss, _ = self(data)
            loss_history.append(loss.item())
            loss.backward()
            optimiser.step()
            scheduler.step(loss)

        return self.light_dir.detach().cpu().numpy(), loss_history


class CookTorrLightDirection(NormalisedLightDirection):
    """Cook-Torrance PBR optimiser — the primary renderer for light direction estimation."""

    def __init__(self, batch_size, x0_list=None, mask_radius=PROBE_MASK_RADIUS):
        super().__init__(batch_size, x0_list, mask_radius)

        self.light_col = nn.Parameter(torch.ones(self.batch_len)[:, None, None, None])
        parametrize.register_parametrization(self, "light_col", PositiveParam())

        self.roughness = nn.Parameter(
            torch.zeros(self.batch_len)[:, None, None, None] + 0.9
        )
        parametrize.register_parametrization(self, "roughness", ConstrainParam())

        self.metallic = nn.Parameter(
            torch.zeros(self.batch_len)[:, None, None, None] - 6.0
        )
        parametrize.register_parametrization(self, "metallic", ConstrainParam())

        # Remove base class params not used by Cook-Torrance
        if hasattr(self, "spec"):
            parametrize.remove_parametrizations(self, "spec")
            del self.spec
        if hasattr(self, "spec_power"):
            parametrize.remove_parametrizations(self, "spec_power")
            del self.spec_power

    def forward(self, x):
        pred = CTSchlickGGX_render_sphere(
            self.light_dir, self.light_col, self.normals,
            self.albedo, self.ambient, self.roughness,
            self.fresnel, self.metallic, self.mask,
        )
        return self.loss_function(pred - x)

    def loss_function(self, loss_vector):
        return (
            loss_vector.abs().mean(dim=[1, 2, 3]).mean(),
            loss_vector.abs().mean(dim=[1, 2, 3]),
        )
