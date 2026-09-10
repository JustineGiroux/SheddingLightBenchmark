"""Download and manage benchmark data from Hugging Face Hub.

The benchmark requires three data assets:
  - gt/                Ground-truth light directions and exclusion lists
  - precomputed/       Pre-computed results for 16 paper models
  - masks/             GT probe masks for inpainting
  - inpainted_images/  Full inpainted outputs for 3 open models (FLUX, ZImageTurbo, SDXL)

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
