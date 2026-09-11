"""Download and manage benchmark data from Hugging Face Hub.

The benchmark data has four subsets:
  - gt/                Ground-truth light directions and scene lists
  - precomputed/       Light direction estimates for the 16 paper models, one
                       directory per model id (see ``shedding_light.models``):
                       <id>/<id>_probe_light_directions.json and
                       <id>/<id>_chrome_pos_probe_light_directions.json
  - masks/             GT probe masks for inpainting
  - inpainted_images/  Full inpainted outputs for 3 open models
                       (FLUX.1-Fill-dev, Z-Image-Turbo, stable-diffusion-2-inpainting)

These are hosted on Hugging Face Hub and downloaded on demand.
"""

import logging
import os
from pathlib import Path

from huggingface_hub import snapshot_download

log = logging.getLogger(__name__)

HF_REPO_ID = "JueGiroux/SheddingLightBenchmark"

_DATA_DIR = None


def _default_data_dir():
    return Path(__file__).resolve().parent.parent / "data"


def get_data_dir():
    """Return the resolved data directory, respecting SHEDDING_LIGHT_DATA env var."""
    global _DATA_DIR
    if _DATA_DIR is not None:
        return _DATA_DIR
    env = os.environ.get("SHEDDING_LIGHT_DATA")
    if env:
        return Path(env)
    return _default_data_dir()


def set_data_dir(path):
    """Override the data directory."""
    global _DATA_DIR
    _DATA_DIR = Path(path)


def _is_downloaded(subset):
    """Check whether a data subset has been downloaded."""
    target = get_data_dir() / subset
    if not target.exists():
        return False
    return any(target.iterdir())


def download(subsets=None, force=False):
    """Download benchmark data from Hugging Face Hub.

    Args:
        subsets: list of subsets to download ("gt", "precomputed", "masks",
                 "inpainted_images"), or None for gt + precomputed + masks.
        force: re-download even if already present.

    Returns:
        Path to the data directory.
    """
    ALL_SUBSETS = ["gt", "precomputed", "masks", "inpainted_images"]
    if subsets is None:
        subsets = ["gt", "precomputed", "masks"]

    data_dir = get_data_dir()
    need_download = [s for s in subsets if force or not _is_downloaded(s)]

    if not need_download:
        log.info("All requested data already present in %s", data_dir)
        return data_dir

    log.info("Downloading %s from %s ...", ", ".join(need_download), HF_REPO_ID)

    allow_patterns = [f"{s}/**" for s in need_download]

    snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        local_dir=str(data_dir),
        allow_patterns=allow_patterns,
    )

    log.info("Data saved to %s", data_dir)
    return data_dir


def ensure_gt():
    """Ensure ground-truth data is available, downloading if needed.

    Returns the path to the gt directory.
    """
    gt_dir = get_data_dir() / "gt"
    gt_file = gt_dir / "real_probe_light_direction.json"
    if not gt_file.exists():
        log.info("GT data not found locally — downloading...")
        download(subsets=["gt"])
    if not gt_file.exists():
        raise FileNotFoundError(
            f"GT data not found at {gt_file}. "
            f"Run 'shedding-light download' or set SHEDDING_LIGHT_DATA to "
            f"point to a directory containing the benchmark data."
        )
    return gt_dir


def ensure_precomputed():
    """Ensure pre-computed model results are available.

    Returns the path to the precomputed directory.
    """
    precomputed_dir = get_data_dir() / "precomputed"
    if not _is_downloaded("precomputed"):
        log.info("Precomputed results not found locally — downloading...")
        download(subsets=["precomputed"])
    if not precomputed_dir.exists() or not any(precomputed_dir.iterdir()):
        raise FileNotFoundError(
            f"Precomputed data not found at {precomputed_dir}. "
            f"Run 'shedding-light download' or set SHEDDING_LIGHT_DATA."
        )
    return precomputed_dir


def ensure_masks():
    """Ensure GT probe masks are available.

    Returns the path to the masks directory.
    """
    masks_dir = get_data_dir() / "masks"
    if not _is_downloaded("masks"):
        log.info("GT masks not found locally — downloading...")
        download(subsets=["masks"])
    if not masks_dir.exists() or not any(masks_dir.iterdir()):
        raise FileNotFoundError(
            f"Mask data not found at {masks_dir}. "
            f"Run 'shedding-light download' or set SHEDDING_LIGHT_DATA."
        )
    return masks_dir


def find_results_file(model_dir, kind="probe"):
    """Locate a light-direction results JSON for one model.

    Accepts the Hugging Face layout (``<id>_probe_light_directions.json`` or
    ``<id>_chrome_pos_probe_light_directions.json`` inside ``model_dir``), the
    ``light_directions.json`` written by ``shedding-light evaluate``, or a
    direct path to a JSON file.  Returns a Path, or None if nothing matches.
    """
    model_dir = Path(model_dir)
    if model_dir.is_file():
        return model_dir
    if not model_dir.is_dir():
        return None
    suffix = f"_{kind}_light_directions.json"
    candidates = [model_dir / f"{model_dir.name}{suffix}"]
    candidates += [
        p for p in sorted(model_dir.glob(f"*{suffix}"))
        if kind != "probe" or "_chrome_pos_probe_" not in p.name
    ]
    candidates.append(model_dir / "light_directions.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_precomputed(kind="probe"):
    """Load the precomputed results of every model, keyed by model id.

    Args:
        kind: "probe" (diffuse probe at the matte-probe position, the main
              benchmark result) or "chrome_pos_probe" (diffuse probe at the
              chrome-probe position).
    """
    from .io_utils import read_json

    precomputed_dir = ensure_precomputed()
    results = {}
    for model_dir in sorted(precomputed_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        results_file = find_results_file(model_dir, kind)
        if results_file is None:
            log.warning("No %s results found in %s — skipping", kind, model_dir)
            continue
        results[model_dir.name] = read_json(str(results_file))
    return results
