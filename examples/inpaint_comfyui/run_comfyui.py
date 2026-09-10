#!/usr/bin/env python3
"""Example: inpaint matte spheres using ComfyUI (FLUX Fill Dev).

This script demonstrates the full inpainting workflow for the Shedding Light
benchmark using ComfyUI as the inference backend:

  1. Download Multilum scene images (MIP 2, 1500x1000) if not cached locally.
  2. Load and combine the GT probe masks (matte + mirror).
  3. Paint the masked regions flat grey and encode as RGBA (alpha=0 = inpaint).
  4. Upload the RGBA PNG to ComfyUI's /upload/image endpoint.
  5. Execute the FLUX Fill Dev inpainting workflow.
  6. Save the result at 1500x1000.

Prerequisites:
  - ComfyUI running at --listen 127.0.0.1 --port 8188 (default)
  - FLUX Fill Dev weights: flux1-fill-dev.safetensors, ae.safetensors,
    clip_l.safetensors, t5xxl_fp16.safetensors
  - The SaveImageWebsocket custom node installed in ComfyUI

To adapt for your own model:
  - Edit workflow_flux_inpaint.json or create a new workflow JSON.
  - Change the checkpoint name in the UNETLoader node.
  - Adjust KSampler parameters (steps, cfg, sampler, scheduler) as needed.

Usage:
  python run_comfyui.py --scenes main_experiment120 main_experiment44 \\
                        --mask-dir /path/to/masks \\
                        --output-dir ./inpainted \\
                        --seed 608313082563526
"""

import argparse
import io
import json
import struct
import uuid
from pathlib import Path

import numpy as np
import websocket
from PIL import Image
from urllib import request

from shedding_light.inpaint_utils import (
    INPAINT_PROMPT,
    NUM_DIRECTIONS,
    ORIGINAL_SIZE,
    mask_to_rgba,
    prepare_image_and_mask,
    ensure_output_size,
)
from shedding_light.multilum import (
    impath,
    ensure_downloaded,
    set_datapath,
)


def upload_image(server, image_rgba, filename="input.png"):
    """Upload an RGBA PIL image to ComfyUI's /upload/image endpoint."""
    buf = io.BytesIO()
    image_rgba.save(buf, format="PNG")
    body = buf.getvalue()

    boundary = uuid.uuid4().hex
    content_type = f"multipart/form-data; boundary={boundary}"

    payload = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + body + f"\r\n--{boundary}--\r\n".encode()

    req = request.Request(
        f"http://{server}/upload/image",
        data=payload,
        headers={"Content-Type": content_type},
        method="POST",
    )
    resp = request.urlopen(req)
    return json.loads(resp.read())


def execute_workflow(server, workflow, seed, uploaded_filename):
    """Queue a ComfyUI workflow and retrieve the result via WebSocket."""
    workflow["17"]["inputs"]["image"] = f"{uploaded_filename} [input]"
    workflow["47:3"]["inputs"]["seed"] = seed
    workflow["47:23"]["inputs"]["text"] = INPAINT_PROMPT

    client_id = uuid.uuid4().hex
    prompt_data = json.dumps({"prompt": workflow, "client_id": client_id}).encode()

    req = request.Request(
        f"http://{server}/prompt",
        data=prompt_data,
        headers={"Content-Type": "application/json"},
    )
    request.urlopen(req)

    ws = websocket.WebSocket()
    ws.connect(f"ws://{server}/ws?clientId={client_id}")

    output_images = []
    try:
        while True:
            out = ws.recv()
            if isinstance(out, str):
                msg = json.loads(out)
                if msg["type"] == "executing" and msg["data"]["node"] is None:
                    break
            else:
                if len(out) > 8:
                    event_type = struct.unpack(">I", out[:4])[0]
                    if event_type == 1:
                        image_data = out[8:]
                        output_images.append(Image.open(io.BytesIO(image_data)))
    finally:
        ws.close()

    if not output_images:
        raise RuntimeError("No images received from ComfyUI")
    return output_images[-1]


def main():
    parser = argparse.ArgumentParser(
        description="Inpaint matte spheres into Multilum scenes using ComfyUI"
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
    parser.add_argument("--seed", type=int, default=608313082563526,
                        help="Random seed for the sampler")
    parser.add_argument("--server", default="127.0.0.1:8188",
                        help="ComfyUI server address")
    parser.add_argument("--workflow", type=Path,
                        default=Path(__file__).parent / "workflow_flux_inpaint.json",
                        help="ComfyUI workflow JSON file")
    args = parser.parse_args()

    set_datapath(str(args.data_dir))
    directions = args.dirs if args.dirs is not None else list(range(NUM_DIRECTIONS))

    with open(args.workflow) as f:
        workflow_template = json.load(f)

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

            rgba_image = mask_to_rgba(grey_image, mask)

            upload_resp = upload_image(args.server, rgba_image)
            uploaded_name = upload_resp["name"]

            workflow = json.loads(json.dumps(workflow_template))
            result = execute_workflow(args.server, workflow, args.seed, uploaded_name)
            result = ensure_output_size(result.convert("RGB"))

            out_path.parent.mkdir(parents=True, exist_ok=True)
            result.save(out_path)
            print(f"  [{scene}/dir_{dir_id}] saved to {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
