#!/usr/bin/env python3
"""Example: inpaint matte spheres using Hugging Face Diffusers.

This script demonstrates the full inpainting workflow for the Shedding Light
benchmark using a diffusers inpainting pipeline:

  1. Download Multilum scene images (MIP 2, 1500x1000) if not cached locally.
  2. Load and combine the GT probe masks (matte + mirror).
  3. Dilate the mask by 10px and paint the region flat grey RGB(128,128,128).
  4. Run the diffusers inpainting pipeline.
  5. Resize the result back to 1500x1000 and save.

Prerequisites:
  - A GPU with enough VRAM for your model
  - pip install diffusers transformers accelerate torch

To adapt for your own model:
  - Change MODEL_ID to your model's Hugging Face ID or local path.
  - Adjust GENERATION_SIZE to your model's native resolution.
  - Modify load_pipeline() if your model uses a different pipeline class.
  - Adjust run_inpainting() if your model needs different arguments.

Usage:
  python run_diffusers.py --scenes main_experiment120 main_experiment44 \\
                          --mask-dir /path/to/masks \\
                          --output-dir ./inpainted \\
                          --seed 608313082563526
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from shedding_light.inpaint_utils import (
    INPAINT_PROMPT,
    NUM_DIRECTIONS,
    ORIGINAL_SIZE,
    prepare_image_and_mask,
    mask_to_pil,
    ensure_output_size,
)
from shedding_light.multilum import (
    impath,
    ensure_downloaded,
    set_datapath,
)


# ============================================================
# Configuration — edit these for your model
# ============================================================

MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
GENERATION_SIZE = (1024, 1024)  # (width, height) — model's native resolution
PIPELINE_CLASS = "StableDiffusionXLInpaintPipeline"
NEGATIVE_PROMPT = "watermark, text"


def load_pipeline(model_id, device="cuda"):
    """Load the diffusers inpainting pipeline.

    Replace this function to use a different pipeline class or loading strategy.
    """
    import diffusers
    PipelineClass = getattr(diffusers, PIPELINE_CLASS)

    pipe = PipelineClass.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        variant="fp16",
    )
    pipe = pipe.to(device)
    return pipe


def run_inpainting(pipe, image, mask, seed, prompt=INPAINT_PROMPT):
    """Run inpainting on a single image.

    Args:
        pipe: Diffusers pipeline.
        image: PIL Image with grey-painted probe regions.
        mask: Boolean numpy array (H, W) — True where to inpaint.
        seed: Random seed.
        prompt: Text prompt.

    Returns:
        PIL Image at the model's generation size.
    """
    gen_w, gen_h = GENERATION_SIZE
    image_resized = image.resize((gen_w, gen_h), Image.LANCZOS)
    mask_pil = mask_to_pil(mask).resize((gen_w, gen_h), Image.NEAREST)

    generator = torch.Generator(device=pipe.device).manual_seed(seed)

    result = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        image=image_resized,
        mask_image=mask_pil,
        num_inference_steps=20,
        guidance_scale=8.0,
        generator=generator,
    ).images[0]

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Inpaint matte spheres into Multilum scenes using Diffusers"
    )
    parser.add_argument("--scenes", nargs="+", required=True,
                        help="Multilum scene names to process")
    parser.add_argument("--dirs", nargs="+", type=int, default=None,
                        help="Direction indices (0-24). Default: all 25")
    parser.add_argument("--mask-dir", required=True, type=Path,
                        help="Directory containing GT probe masks")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="Output directory for inpainted images")
    parser.add_argument("--data-dir", type=Path, default=Path("./multilum_data"),
                        help="Local cache for downloaded Multilum images")
    parser.add_argument("--model", default=MODEL_ID,
                        help="Hugging Face model ID or local path")
    parser.add_argument("--seed", type=int, default=608313082563526,
                        help="Random seed for the sampler")
    parser.add_argument("--device", default="cuda",
                        help="Torch device (cuda or cpu)")
    args = parser.parse_args()

    set_datapath(str(args.data_dir))
    directions = args.dirs if args.dirs is not None else list(range(NUM_DIRECTIONS))

    print(f"Loading pipeline: {args.model}")
    pipe = load_pipeline(args.model, device=args.device)

    print(f"Downloading Multilum scenes (MIP 2) if needed...")
    ensure_downloaded(args.scenes, mip=2, hdr=False)

    for scene in args.scenes:
        for dir_id in directions:
            out_path = args.output_dir / scene / f"dir_{dir_id}_inpainted.png"
            if out_path.exists():
                print(f"  [{scene}/dir_{dir_id}] already exists, skipping")
                continue

            image_path = impath(scene, dir_id, mip=2, hdr=False)
            grey_image, mask = prepare_image_and_mask(
                image_path, args.mask_dir, scene, dir_id
            )

            result = run_inpainting(pipe, grey_image, mask, args.seed)
            result = ensure_output_size(result.convert("RGB"))

            out_path.parent.mkdir(parents=True, exist_ok=True)
            result.save(out_path)
            print(f"  [{scene}/dir_{dir_id}] saved to {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
