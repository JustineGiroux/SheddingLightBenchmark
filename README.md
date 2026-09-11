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
# Download GT, masks, and precomputed results (~330 MB)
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
| `gt/` | Ground-truth light directions for 1,006 scenes | ~5 MB |
| `masks/` | GT probe masks (matte + mirror, per scene and direction) | ~120 MB |
| `precomputed/` | Light direction estimates for 16 models | ~208 MB |
| `inpainted_images/` | Full 1500×1000 inpainted outputs (FLUX, Z-Image Turbo, SD 2.0 Inpaint) | ~122 GB |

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
```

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

| Model | Category | Availability |
|-------|----------|--------------|
| SD 1.0 Inpaint | Inpainting | Open |
| SD 2.0 Inpaint | Inpainting | Open |
| SD 3.5 | Inpainting | Open |
| FLUX.1 Fill [dev] | Inpainting | Open |
| FLUX.2 [klein] 4B | Editing | Open |
| FLUX.2 [dev] | Editing | Open |
| FLUX.2 [klein] 9B | Editing | Open |
| Kolors | Inpainting | Open |
| Z-Image Turbo | Inpainting | Open |
| HiDream | Editing | Open |
| Hunyuan 2.1 | Inpainting | Open |
| Qwen Edit | Editing | Open |
| Nano Banana 1 (Gemini 2.5 Flash) | Editing | Closed |
| Nano Banana 2 (Gemini 3.1 Flash) | Editing | Closed |
| Firefly 5 | Editing | Closed |
| Photoshop Generative Fill | Inpainting | Closed |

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

The inpainted images in the HuggingFace dataset were generated by [FLUX.1 Fill [dev]](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev), [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), and [Stable Diffusion 2 Inpainting](https://huggingface.co/stabilityai/stable-diffusion-2-inpainting) using the probe masks and Multilum scenes.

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
