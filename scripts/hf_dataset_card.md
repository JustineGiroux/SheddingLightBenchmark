---
license: mit
task_categories:
  - image-to-image
tags:
  - lighting
  - benchmark
  - inpainting
  - illumination
  - computer-vision
pretty_name: Shedding Light Benchmark
size_categories:
  - 10K<n<100K
---

# Shedding Light Benchmark

Data for the **Shedding Light** benchmark, which evaluates how accurately generative image models reproduce real-world illumination when inpainting light probes into photographs.

**[Project page](https://lvsn.github.io/SheddingLight/)** | **[Paper](https://arxiv.org/abs/2609.10787)** | **[Code](https://github.com/JustineGiroux/SheddingLightBenchmark)**

## Dataset structure

```
├── gt/                        Ground-truth data (~5 MB)
│   ├── real_probe_light_direction.json
│   ├── canonical_scenes.txt
│   ├── excluded_scenes.txt
│   └── model_details.csv
├── masks/                     GT probe masks (~120 MB)
│   └── <scene>/
│       ├── dir_N_matte_mask.png
│       └── dir_N_mirror_mask.png
├── precomputed/               Evaluation results for 16 models (~208 MB)
│   └── <model>/*.json
└── inpainted_images/          Full inpainted outputs (~122 GB)
    ├── FLUX/<scene>/dir_N_inpainted.png
    ├── ZImageTurbo/<scene>/dir_N_inpainted.png
    └── SDXL/<scene>/dir_N_inpainted.png
```

### Downloading subsets

Use the benchmark CLI to download only what you need:

```bash
pip install shedding-light-benchmark
shedding-light download --subsets gt masks          # just GT + masks (~125 MB)
shedding-light download --subsets precomputed        # add precomputed results (~208 MB)
shedding-light download --subsets inpainted_images   # add inpainted images (~122 GB)
shedding-light download                              # everything
```

## Source data

### Scene images

The benchmark scenes come from the [**Multilum dataset**](https://projects.csail.mit.edu/illumination/) (Murmann et al., 2019), which provides 1,016 indoor scenes each photographed under 25 calibrated lighting directions. Multilum images are not redistributed here — download them from the [Multilum project page](https://projects.csail.mit.edu/illumination/).

### Masks

The `masks/` subset contains binary masks (PNG, same resolution as the Multilum images at MIP 2: 1500×1000) marking where the ground-truth matte and mirror chrome probes appear in each scene and lighting direction. These masks define the inpainting regions used by all evaluated models.

### Inpainted images

The `inpainted_images/` subset contains the **full 1500×1000 inpainted outputs** (seed `608313082563526`) from three open-weight models. Each scene directory has 25 images (`dir_0_inpainted.png` through `dir_24_inpainted.png`), one per Multilum lighting direction.

| Directory | Model | Organisation | License | Weights |
|-----------|-------|-------------|---------|---------|
| `FLUX/` | [FLUX.1 Fill [dev]](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) | Black Forest Labs | FLUX-1-dev Non-Commercial | [HF](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) |
| `ZImageTurbo/` | [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Alibaba Tongyi-MAI | Apache 2.0 | [HF](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) |
| `SDXL/` | [Stable Diffusion 2 Inpainting](https://huggingface.co/stabilityai/stable-diffusion-2-inpainting) | Stability AI | CreativeML Open RAIL++-M | [HF](https://huggingface.co/stabilityai/stable-diffusion-2-inpainting) |

These images were produced by applying the models to Multilum scenes using the probe masks from the `masks/` subset in this dataset. The inpainting prompt, parameters, and pipeline code are documented in the [benchmark repository](https://github.com/JustineGiroux/SheddingLightBenchmark).

**Note:** The inpainted images inherit the license terms of both the generating model and the source data. The FLUX.1 Fill [dev] outputs are subject to the FLUX-1-dev Non-Commercial License.

### Precomputed results

The `precomputed/` subset contains the light direction estimation results (JSON) for all 16 models evaluated in the paper. These are sufficient to reproduce all figures and tables without re-running the evaluation pipeline.

## How the data connects

1. **Multilum scenes** (external) provide the input photographs
2. **Masks** (this dataset) define where probes are placed in each scene
3. **Inpainted images** (this dataset) are model outputs after filling the masked regions
4. **Precomputed results** (this dataset) are the extracted lighting estimates
5. **GT** (this dataset) provides the ground-truth light directions for comparison

To evaluate your own model, you need the Multilum images and the masks from this dataset. See the [benchmark code](https://github.com/JustineGiroux/SheddingLightBenchmark) for the full pipeline.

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

## References

- **Multilum dataset**: Murmann, L., Gharbi, M., Aittala, M., & Durand, F. (2019). A Multi-Illumination Dataset of Indoor Object Appearance. ICCV. [Project page](https://projects.csail.mit.edu/illumination/)
- **FLUX.1 Fill [dev]**: Black Forest Labs. [HuggingFace](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev)
- **Z-Image Turbo**: Alibaba Tongyi-MAI. [HuggingFace](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | [arXiv:2511.22699](https://arxiv.org/abs/2511.22699)
- **Stable Diffusion 2 Inpainting**: Stability AI. [HuggingFace](https://huggingface.co/stabilityai/stable-diffusion-2-inpainting) | [arXiv:2112.10752](https://arxiv.org/abs/2112.10752)
