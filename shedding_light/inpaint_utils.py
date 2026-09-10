"""Shared utilities for preparing images and masks for inpainting.

The Shedding Light benchmark evaluates how well a generative model understands
scene lighting by asking it to inpaint matte spheres into real photographs.
Each Multilum scene contains two physical light probes (matte and mirror).
The inpainting process:
  1. Load the scene image at MIP 2 (1500x1000).
  2. Load both GT probe masks (matte + mirror) and combine them.
  3. Optionally dilate the combined mask.
  4. Paint the masked region flat grey RGB(128,128,128).
  5. Feed (image, mask) to the inpainting model with a prompt about matte spheres.
  6. Save the output at 1500x1000.
"""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


ORIGINAL_SIZE = (1500, 1000)  # width, height — Multilum MIP 2
GREY_VALUE = 128
MASK_DILATION_PX = 10
NUM_DIRECTIONS = 25

INPAINT_PROMPT = (
    "inpaint two perfectly round light grey matte spheres, fully visible, "
    "with smooth, uniform Lambertian shading that accurately responds to the "
    "existing scene lighting. The spheres are directly in front of the camera "
    "and appear in front of everything. There should be two spheres over the "
    "two circular grey masks in the image."
)


def load_and_combine_masks(mask_dir, scene_name, dir_id):
    """Load matte and mirror GT masks and combine them (logical OR).

    Args:
        mask_dir: Path to the mask directory (contains per-scene subdirectories).
        scene_name: Multilum scene name (e.g. 'main_experiment120').
        dir_id: Lighting direction index (0-24).

    Returns:
        Boolean numpy array (H, W) where True = probe region.
    """
    mask_dir = Path(mask_dir)
    combined = None
    for material in ["matte", "mirror"]:
        mask_path = mask_dir / scene_name / f"dir_{dir_id}_{material}_mask.png"
        mask = np.array(Image.open(mask_path).convert("L")) / 255.0 > 0.5
        combined = mask if combined is None else (combined | mask)
    return combined


def dilate_mask(mask, radius=MASK_DILATION_PX):
    """Dilate a boolean mask using a disk structuring element."""
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    disk = (xx**2 + yy**2) <= radius**2
    return ndimage.binary_dilation(mask, structure=disk)


def prepare_image_and_mask(image_path, mask_dir, scene_name, dir_id,
                           dilate=True, dilation_px=MASK_DILATION_PX):
    """Load a Multilum scene image and prepare it for inpainting.

    Returns:
        grey_image: PIL Image with probe regions painted grey.
        mask: Boolean numpy array (H, W) of the (possibly dilated) mask.
    """
    image = np.array(Image.open(image_path).convert("RGB"))
    mask = load_and_combine_masks(mask_dir, scene_name, dir_id)

    if dilate:
        mask = dilate_mask(mask, dilation_px)

    image[mask] = [GREY_VALUE, GREY_VALUE, GREY_VALUE]
    return Image.fromarray(image), mask


def mask_to_rgba(image, mask):
    """Convert RGB image + boolean mask to RGBA for ComfyUI.

    ComfyUI convention: alpha=0 means "inpaint here", alpha=255 means "keep".
    """
    img_array = np.array(image)
    rgba = np.zeros((*img_array.shape[:2], 4), dtype=np.uint8)
    rgba[:, :, :3] = img_array
    rgba[:, :, 3] = np.where(mask, 0, 255)
    return Image.fromarray(rgba, mode="RGBA")


def mask_to_pil(mask):
    """Convert boolean mask to single-channel PIL image (255=edit region)."""
    return Image.fromarray((mask.astype(np.uint8) * 255), mode="L")


def ensure_output_size(image, target_size=ORIGINAL_SIZE):
    """Resize image back to target size if needed (Lanczos)."""
    if image.size != target_size:
        image = image.resize(target_size, Image.LANCZOS)
    return image
