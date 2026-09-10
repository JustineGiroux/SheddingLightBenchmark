"""Sphere detection and probe extraction from inpainted images.

This module uses SAM3 (Segment Anything Model 3) to detect inpainted spheres,
then extracts 256x256 probe crops via ellipse-to-sphere unwarping.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


PROBE_OUTPUT_SIZE = (256, 256)
SAM3_TEXT_PROMPT = "matte sphere not mirror reflective sphere"


# ====================================================================
# Ellipse fitting and probe unwarping
# ====================================================================

def crop_resize_image(masked_image, threshold=0.0, size=PROBE_OUTPUT_SIZE):
    """Crop to non-zero bounding box and resize."""
    mask = masked_image[..., 0] if masked_image.ndim == 3 else masked_image
    xx, yy = np.where(mask > threshold)
    if len(xx) == 0 or len(yy) == 0:
        raise ValueError("No pixels above threshold in the masked image.")
    cropped = masked_image[xx.min():xx.max() + 1, yy.min():yy.max() + 1]
    return cv2.resize(cropped, size, interpolation=cv2.INTER_CUBIC)


def fit_ellipse(mask):
    """Fit an ellipse to a binary mask. Returns (a, b, cx, cy, angle_degrees)."""
    mask = mask.astype(np.uint8)
    if mask.ndim == 3:
        mask = (np.any(mask > 0, axis=2)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        return (radius, radius, float(cx), float(cy), 0.0)
    opencv_ellipse = cv2.fitEllipse(contour)
    center, axes, angle = opencv_ellipse
    return (axes[0] / 2, axes[1] / 2, center[0], center[1], angle)


def fit_mask_ellipse(mask):
    """Fit an ellipse to a mask and return a new ellipse-shaped mask."""
    mask = mask.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return mask
    cnt = max(contours, key=cv2.contourArea)
    boundary = cnt.squeeze(1).astype(np.float32)
    if len(boundary) < 5:
        return mask
    (cx, cy), (w, h), angle = cv2.fitEllipse(boundary)
    new_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.ellipse(new_mask, ((cx, cy), (w + 2, h + 2), angle), color=255, thickness=-1)
    return new_mask


def _sort_points_clockwise(points):
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    return sorted(points, key=lambda p: math.atan2(cy - p[1], p[0] - cx), reverse=True)


def unwarp_probe(masked_image):
    """Unwarp an elliptical probe to a circle via perspective transform."""
    probe_mask = masked_image[..., 0] > 0
    ellipse = fit_ellipse(probe_mask)
    a, b, cx, cy, angle = ellipse
    angle_rad = np.deg2rad(angle)
    c, s = np.cos(angle_rad), np.sin(angle_rad)

    ellipse_pts = _sort_points_clockwise([
        (cx + a * c, cy + a * s), (cx - a * c, cy - a * s),
        (cx - b * s, cy + b * c), (cx + b * s, cy - b * c),
    ])

    r = masked_image.shape[1] // 2
    circle_pts = _sort_points_clockwise([
        (cx + r * c, cy + r * s), (cx - r * c, cy - r * s),
        (cx - r * s, cy + r * c), (cx + r * s, cy - r * c),
    ])

    M = cv2.getPerspectiveTransform(np.float32(ellipse_pts), np.float32(circle_pts))
    return cv2.warpPerspective(
        masked_image, M, (masked_image.shape[1], masked_image.shape[0]),
        flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )


def extract_probe(image, mask):
    """Extract a 256x256 probe crop from an image and its mask.

    Pipeline: mask image -> crop -> unwarp ellipse to circle -> re-crop -> clip.

    Args:
        image: (H, W, 3) float image.
        mask: (H, W) boolean mask of the detected sphere.

    Returns:
        (256, 256, 3) float probe image, or None if extraction fails.
    """
    try:
        masked_image = image * mask[..., np.newaxis]
        cropped = crop_resize_image(masked_image)
        unwarped = unwarp_probe(cropped)
        unwarped = crop_resize_image(unwarped, threshold=0.1)
        return np.clip(unwarped, 0, 1)
    except (ValueError, cv2.error):
        return None


# ====================================================================
# SAM3 detection
# ====================================================================

class SAM3Detector:
    """Wrapper around the SAM3 segmentation model for sphere detection.

    SAM3 weights are downloaded automatically from Hugging Face on first use.
    """

    def __init__(self, device=None):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import Sam3Model, Sam3Processor
        self._model = Sam3Model.from_pretrained(
            "facebook/sam3", trust_remote_code=True
        ).to(self.device)
        self._processor = Sam3Processor.from_pretrained(
            "facebook/sam3", trust_remote_code=True
        )

    def detect(self, images, text_prompt=SAM3_TEXT_PROMPT):
        """Run SAM3 segmentation on a list of PIL images.

        Returns a list of result dicts with 'masks' and 'scores' keys.
        """
        self._load()
        inputs = self._processor(
            images=images, text=text_prompt, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)
        results = self._processor.post_process_instance_segmentation(
            outputs, threshold=0.5, mask_threshold=0.5,
            target_sizes=[(img.height, img.width) for img in images],
        )
        return results

    def detect_and_extract_probes(self, image_paths, output_dir,
                                  text_prompt=SAM3_TEXT_PROMPT,
                                  gt_mask_dir=None):
        """Full detection pipeline: SAM3 detection -> mask extraction -> probe crop.

        For each inpainted image, detects the matte sphere, extracts the mask,
        and saves a 256x256 probe PNG.

        Args:
            image_paths: list of paths to inpainted images.
            output_dir: directory to save probe PNGs and masks.
            text_prompt: SAM3 text prompt.
            gt_mask_dir: optional GT mask directory for material classification.

        Returns:
            List of dicts with 'scene', 'dir_id', 'probe_path', 'mask_path' keys.
        """
        output_dir = Path(output_dir)
        results = []

        for img_path in tqdm(image_paths, desc="Detecting spheres"):
            img_path = Path(img_path)
            image = Image.open(img_path).convert("RGB")

            detections = self.detect([image], text_prompt)
            if not detections or not detections[0].get("masks", []):
                continue

            best_mask = None
            best_score = -1
            for mask_tensor, score in zip(
                detections[0]["masks"], detections[0]["scores"]
            ):
                if score > best_score:
                    best_score = score
                    best_mask = mask_tensor

            if best_mask is None:
                continue

            mask_np = best_mask.cpu().numpy().astype(bool)
            image_np = np.array(image) / 255.0

            probe = extract_probe(image_np, mask_np)
            if probe is None:
                continue

            scene = img_path.parent.name
            dir_id = int(img_path.stem.split("_")[1])

            probe_dir = output_dir / "probes" / scene
            probe_dir.mkdir(parents=True, exist_ok=True)
            probe_path = probe_dir / f"dir_{dir_id}_probe.png"
            Image.fromarray((probe * 255).astype(np.uint8)).save(probe_path)

            mask_dir = output_dir / "masks" / scene
            mask_dir.mkdir(parents=True, exist_ok=True)
            mask_path = mask_dir / f"dir_{dir_id}_mask.png"
            Image.fromarray(mask_np.astype(np.uint8) * 255).save(mask_path)

            results.append({
                "scene": scene,
                "dir_id": dir_id,
                "probe_path": str(probe_path),
                "mask_path": str(mask_path),
            })

        return results
