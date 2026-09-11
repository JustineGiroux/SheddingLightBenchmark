# Shedding Light Benchmark

> Do generative image models truly understand lighting? This benchmark measures how accurately **16 generative models** reproduce ground-truth illumination when asked to inpaint light probes into real photographs — evaluating direction, colour, and radiance distribution across **1,006 indoor scenes**.

**[Project page](https://lvsn.github.io/SheddingLight/)** &ensp;|&ensp; **[Paper](https://arxiv.org/abs/2609.10787)**

## Installation

```bash
pip install -e ".[all]"
```

Requires Python 3.9+. Optional extras: `colour`, `detection`, `diffusers`, `comfyui`, `dev`.

## Data

Benchmark data is hosted on [Hugging Face Hub](https://huggingface.co/datasets/JueGiroux/SheddingLightBenchmark) and downloaded automatically when needed.

```bash
# Download GT, masks, and precomputed results (~220 MB)
shedding-light download

# Or just what you need
shedding-light download --subsets gt masks
shedding-light download --subsets precomputed

# Download inpainted images for 3 open models (~122 GB)
shedding-light download --subsets inpainted_images
```

The data directory can be overridden with `--data-dir` or the `SHEDDING_LIGHT_DATA` environment variable.

### Contents

| Subset | Description | Size |
|--------|-------------|------|
| `gt/` | Ground-truth light directions and scene lists | ~5 MB |
| `masks/` | GT probe masks (matte + mirror, per scene and direction) | ~120 MB |
| `precomputed/` | Light direction estimates for the 16 paper models | ~95 MB |
| `inpainted_images/` | Full 1500×1000 inpainted outputs (FLUX.1 Fill [dev], Z-Image-Turbo, Stable Diffusion 2 Inpainting) | ~122 GB |

## Usage

### Evaluate your model

```bash
shedding-light evaluate \
    --input-dir my_inpainted_images/ \
    --output-dir results/

# Full metrics (colour, SH, KL divergence):
shedding-light evaluate --input-dir my_inpainted_images/ --output-dir results/ --full
```

GT data is auto-downloaded if not present.

### Reproduce paper figures

```bash
shedding-light figures --output-dir figures/

# Add your model to the comparison:
shedding-light figures --output-dir figures/ --add-model results/ --model-name "My Model"

# Use the results for probes inpainted at the chrome-probe position instead:
shedding-light figures --output-dir figures/ --results chrome_pos_probe
```

`--add-model` accepts the `results/` directory written by `shedding-light evaluate` (containing `light_directions.json`), a directory in the Hugging Face layout described below, or a direct path to a JSON file.

### Precomputed results layout

`precomputed/` holds one directory per model, named by the identifiers in the [Evaluated models](#evaluated-models) table (see `shedding_light/models.py`). Each contains two files:

| File | Content |
|------|---------|
| `<id>_probe_light_directions.json` | Light direction estimated from the diffuse probe inpainted at the matte-probe position (the main benchmark result) |
| `<id>_chrome_pos_probe_light_directions.json` | Light direction estimated from the diffuse probe inpainted at the chrome-probe position |

Both are lists of records `{"scene", "direction_id", "direction_lumiere_x", "direction_lumiere_y", "direction_lumiere_z"}`, using the same convention as `gt/real_probe_light_direction.json`. Open-weight models were run with seed `608313082563526`, the same seed as the released inpainted images. Entries are missing where the pipeline could not detect a usable probe.

## Method

Given an image containing real light probes, we mask the probes and prompt a generative model to inpaint diffuse grey spheres. The generated probes are detected, cropped, and their lighting parameters estimated through inverse rendering. We compare against the ground truth across three measures: **angular error** in light direction, **colour error** (Delta E), and **KL divergence** of radiance distributions.

1. **Inpaint**: Insert matte spheres into [Multilum](https://projects.csail.mit.edu/illumination/) scenes (1500x1000) using GT probe masks
2. **Detect**: SAM3 segments the inpainted spheres and extracts 256x256 probe crops
3. **Estimate**: A differentiable Cook-Torrance renderer fits the light direction via gradient descent
4. **Compare**: Angular error, colour difference, and radiance distribution against ground truth

## Inpainting your model

### Prerequisites

1. **Multilum images**: Download from the [Multilum project page](https://projects.csail.mit.edu/illumination/). The benchmark uses MIP 2 (1500×1000). Set the path with `--data-dir` or place images in `./multilum_data/`.
2. **GT probe masks**: Download from this benchmark's HuggingFace dataset:
   ```bash
   shedding-light download --subsets masks
   ```
3. **Model weights**: Download your model's weights (e.g. from HuggingFace).
4. **GPU**: Required for both inpainting and evaluation.

### Image preparation

For each scene and direction (0-24):
1. Load the Multilum scene image at MIP 2 (1500×1000)
2. Combine the matte and mirror masks (logical OR)
3. Optionally dilate by 10px
4. Paint the masked region grey RGB(128, 128, 128)
5. Inpaint with the prompt: *"inpaint two perfectly round light grey matte spheres, fully visible, with smooth, uniform Lambertian shading that accurately responds to the existing scene lighting"*
6. Save at 1500×1000

Each scene has a `dir_N_matte_mask.png` and `dir_N_mirror_mask.png` for each of the 25 lighting directions.

### Example scripts

See `examples/` for complete inpainting pipelines:

- **`examples/inpaint_diffusers/`** — Uses HuggingFace Diffusers. Default model: SDXL 1.0 Inpainting. Requires `pip install -e ".[diffusers]"`.
- **`examples/inpaint_comfyui/`** — Uses a ComfyUI server. Default workflow: FLUX.1 Fill [dev]. Requires `pip install -e ".[comfyui]"` and a running ComfyUI instance with the appropriate model weights.

Both examples default to seed `608313082563526`, which matches the inpainted images in the HuggingFace dataset.

## Evaluated models

The identifier is the directory name used in the Hugging Face dataset (the Hub repository name for open-weight models).

| Identifier | Model | Organisation | Category | Availability |
|------------|-------|--------------|----------|--------------|
| `stable-diffusion-xl-1.0-inpainting-0.1` | [SDXL 1.0 Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) | Stability AI / Diffusers | Inpainting | Open |
| `stable-diffusion-2-inpainting` | [Stable Diffusion 2 Inpainting](https://huggingface.co/stabilityai/stable-diffusion-2-inpainting) | Stability AI | Inpainting | Open |
| `stable-diffusion-3.5` | [Stable Diffusion 3.5](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) | Stability AI | Inpainting | Open |
| `FLUX.1-Fill-dev` | [FLUX.1 Fill [dev]](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) | Black Forest Labs | Inpainting | Open |
| `FLUX.2-klein-base-4B` | [FLUX.2 [klein] 4B Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) | Black Forest Labs | Editing | Open |
| `FLUX.2-dev` | [FLUX.2 [dev]](https://huggingface.co/black-forest-labs/FLUX.2-dev) | Black Forest Labs | Editing | Open |
| `FLUX.2-klein-base-9B` | [FLUX.2 [klein] 9B Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) | Black Forest Labs | Editing | Open |
| `Kolors-Inpainting` | [Kolors Inpainting](https://huggingface.co/Kwai-Kolors/Kolors-Inpainting) | Kuaishou | Inpainting | Open |
| `Z-Image-Turbo` | [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Alibaba Tongyi-MAI | Inpainting | Open |
| `HiDream-E1-1` | [HiDream-E1.1](https://huggingface.co/HiDream-ai/HiDream-E1-1) | HiDream AI | Editing | Open |
| `HunyuanImage-2.1` | [HunyuanImage 2.1](https://huggingface.co/tencent/HunyuanImage-2.1) | Tencent | Inpainting | Open |
| `Qwen-Image-Edit-2509` | [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) | Alibaba | Editing | Open |
| `Gemini-2.5-Flash-Image` | Gemini 2.5 Flash Image (Nano Banana) | Google DeepMind | Editing | Closed |
| `Gemini-3.1-Flash-Image` | Gemini 3.1 Flash Image (Nano Banana 2) | Google DeepMind | Editing | Closed |
| `Firefly-Image-5` | Adobe Firefly Image Model 5 | Adobe | Editing | Closed |
| `Photoshop-Generative-Fill` | Photoshop Generative Fill | Adobe | Inpainting | Closed |

## Metrics

| Metric | Description | Flag |
|--------|-------------|------|
| **Angular error** | Degrees between estimated and GT light direction | default |
| Delta E (CIE 2000) | Perceptual colour difference | `--full` |
| SH coefficients | Spherical harmonics decomposition (order 2) | `--full` |
| Bright spots | Light direction from specular highlights | `--full` |
| KL divergence | Radiance distribution similarity | `--full` |

## Source data

This benchmark builds on the [**Multilum dataset**](https://projects.csail.mit.edu/illumination/) (Murmann et al., ICCV 2019), which provides 1,016 indoor scenes each photographed under 25 calibrated lighting directions. Multilum images are not redistributed here — download them from the [Multilum project page](https://projects.csail.mit.edu/illumination/).

The inpainted images in the HuggingFace dataset were generated by [FLUX.1 Fill [dev]](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), and [Stable Diffusion 2 Inpainting](https://huggingface.co/stabilityai/stable-diffusion-2-inpainting) using the probe masks and Multilum scenes, and are stored under `inpainted_images/FLUX.1-Fill-dev/`, `inpainted_images/Z-Image-Turbo/` and `inpainted_images/stable-diffusion-2-inpainting/`.

## Testing

```bash
pip install -e ".[dev]"
pytest
```

## Citation

```bibtex
@article{giroux2026shedding,
  title     = {Shedding Light: A Benchmark for Evaluating Lighting
               Understanding in Generative Image Models},
  author    = {Giroux, Justine and Hilliard, Jack Oliver and
               Hold-Geoffroy, Yannick and Vazquez-Corral, Javier
               and Lalonde, Jean-Fran{\c{c}}ois},
  journal   = {ACM Transactions on Graphics (TOG)},
  volume    = {45},
  number    = {6},
  articleno = {227},
  numpages  = {25},
  year      = {2026},
  month     = dec,
  doi       = {10.1145/3842579},
}
```

## License

[MIT](LICENSE)
