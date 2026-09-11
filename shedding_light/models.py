"""Registry of the 16 models evaluated in the paper.

Each model has a stable public identifier used for directory and file names
in the Hugging Face dataset::

    precomputed/<id>/<id>_probe_light_directions.json
    precomputed/<id>/<id>_chrome_pos_probe_light_directions.json
    inpainted_images/<id>/<scene>/dir_N_inpainted.png

Identifiers contain no spaces, underscores, brackets or slashes, so they can be
recovered from a file name with ``name.split("_", 1)[0]``.  Where a model is
hosted on Hugging Face, the identifier is the Hub repository name.
"""

from pathlib import Path

MODELS = {
    "stable-diffusion-2-inpainting": {
        "name": "Stable Diffusion 2 Inpainting",
        "organisation": "Stability AI",
        "category": "Inpainting",
        "availability": "Open",
        "weights": "https://huggingface.co/stabilityai/stable-diffusion-2-inpainting",
    },
    "stable-diffusion-xl-1.0-inpainting-0.1": {
        "name": "SDXL 1.0 Inpainting 0.1",
        "organisation": "Stability AI / Diffusers",
        "category": "Inpainting",
        "availability": "Open",
        "weights": "https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    },
    "stable-diffusion-3.5": {
        "name": "Stable Diffusion 3.5",
        "organisation": "Stability AI",
        "category": "Inpainting",
        "availability": "Open",
        "weights": "https://huggingface.co/stabilityai/stable-diffusion-3.5-large",
    },
    "FLUX.1-Fill-dev": {
        "name": "FLUX.1 Fill [dev]",
        "organisation": "Black Forest Labs",
        "category": "Inpainting",
        "availability": "Open",
        "weights": "https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev",
    },
    "FLUX.2-klein-base-4B": {
        "name": "FLUX.2 [klein] 4B Base",
        "organisation": "Black Forest Labs",
        "category": "Editing",
        "availability": "Open",
        "weights": "https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B",
    },
    "FLUX.2-dev": {
        "name": "FLUX.2 [dev]",
        "organisation": "Black Forest Labs",
        "category": "Editing",
        "availability": "Open",
        "weights": "https://huggingface.co/black-forest-labs/FLUX.2-dev",
    },
    "FLUX.2-klein-base-9B": {
        "name": "FLUX.2 [klein] 9B Base",
        "organisation": "Black Forest Labs",
        "category": "Editing",
        "availability": "Open",
        "weights": "https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B",
    },
    "Kolors-Inpainting": {
        "name": "Kolors Inpainting",
        "organisation": "Kuaishou",
        "category": "Inpainting",
        "availability": "Open",
        "weights": "https://huggingface.co/Kwai-Kolors/Kolors-Inpainting",
    },
    "Z-Image-Turbo": {
        "name": "Z-Image-Turbo",
        "organisation": "Alibaba Tongyi-MAI",
        "category": "Inpainting",
        "availability": "Open",
        "weights": "https://huggingface.co/Tongyi-MAI/Z-Image-Turbo",
    },
    "HiDream-E1-1": {
        "name": "HiDream-E1.1",
        "organisation": "HiDream AI",
        "category": "Editing",
        "availability": "Open",
        "weights": "https://huggingface.co/HiDream-ai/HiDream-E1-1",
    },
    "HunyuanImage-2.1": {
        "name": "HunyuanImage 2.1",
        "organisation": "Tencent",
        "category": "Inpainting",
        "availability": "Open",
        "weights": "https://huggingface.co/tencent/HunyuanImage-2.1",
    },
    "Qwen-Image-Edit-2509": {
        "name": "Qwen-Image-Edit-2509",
        "organisation": "Alibaba",
        "category": "Editing",
        "availability": "Open",
        "weights": "https://huggingface.co/Qwen/Qwen-Image-Edit-2509",
    },
    "Gemini-2.5-Flash-Image": {
        "name": "Gemini 2.5 Flash Image (Nano Banana)",
        "organisation": "Google DeepMind",
        "category": "Editing",
        "availability": "Closed",
        "weights": None,
    },
    "Gemini-3.1-Flash-Image": {
        "name": "Gemini 3.1 Flash Image (Nano Banana 2)",
        "organisation": "Google DeepMind",
        "category": "Editing",
        "availability": "Closed",
        "weights": None,
    },
    "Firefly-Image-5": {
        "name": "Adobe Firefly Image Model 5",
        "organisation": "Adobe",
        "category": "Editing",
        "availability": "Closed",
        "weights": None,
    },
    "Photoshop-Generative-Fill": {
        "name": "Photoshop Generative Fill",
        "organisation": "Adobe",
        "category": "Inpainting",
        "availability": "Closed",
        "weights": None,
    },
}

# Kinds of precomputed light-direction results shipped per model.
RESULT_KINDS = ("probe", "chrome_pos_probe")


def display_name(model_id):
    """Human-readable name for a model identifier (falls back to the id)."""
    return MODELS.get(model_id, {}).get("name", model_id)


def model_id_from_filename(filename):
    """Recover the model identifier from a results file name.

    >>> model_id_from_filename("FLUX.1-Fill-dev_probe_light_directions.json")
    'FLUX.1-Fill-dev'
    """
    return Path(filename).name.split("_", 1)[0]
