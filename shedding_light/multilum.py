"""Multilum dataset access — download and read scene images at MIP 2.

Based on the SDK from "A Dataset of Multi-Illumination Images in the Wild"
(https://github.com/lmurmann/multi_illumination).

Images are downloaded on demand from https://data.csail.mit.edu/multilum and
cached locally. Set the cache directory with set_datapath() before first use.
"""

import io
import os
import urllib.request
import zipfile
from collections.abc import Iterable

import numpy as np
from PIL import Image
from tqdm import tqdm


BASE_URL = "https://data.csail.mit.edu/multilum"
basedir = "./multilum_data"

NUM_DIRECTIONS = 25
DEFAULT_MIP = 2


def set_datapath(path):
    """Set the local directory for caching downloaded Multilum data."""
    global basedir
    basedir = path
    os.makedirs(basedir, exist_ok=True)


# ====================================================================
# Image paths and shapes
# ====================================================================

def imshape(mip=DEFAULT_MIP):
    """Compute image dimensions for a given mip level."""
    return 4000 // 2**mip, 6000 // 2**mip


def impath(scene, dir_id, mip=DEFAULT_MIP, hdr=False):
    """Generate local file path for a scene image."""
    ext = "exr" if hdr else "jpg"
    return os.path.join(basedir, scene, f"dir_{dir_id}_mip{mip}.{ext}")


def probepath(scene, dir_id, material="gray", size=256, hdr=False):
    """Generate local file path for a light probe image."""
    ext = "exr" if hdr else "jpg"
    return os.path.join(basedir, scene, "probes", f"dir_{dir_id}_{material}{size}.{ext}")


# ====================================================================
# Image I/O
# ====================================================================

def readimage(path):
    """Read an image file (JPG or EXR)."""
    if path.endswith("exr"):
        import cv2
        os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        image = cv2.imread(path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        return np.array(Image.open(path))


# ====================================================================
# Download
# ====================================================================

def scene_is_downloaded(scene, mip=DEFAULT_MIP, hdr=False):
    """Check whether a scene's images exist on disk."""
    return os.path.isfile(impath(scene, NUM_DIRECTIONS - 1, mip, hdr))


def probe_is_downloaded(scene, material="gray", size=256, hdr=False):
    """Check whether probes exist on disk for a scene."""
    return os.path.isfile(probepath(scene, NUM_DIRECTIONS - 1, material, size, hdr))


def download_scenes(scenes, *, mip=DEFAULT_MIP, hdr=False, force=False):
    """Download and unzip scene images from the Multilum server."""
    fmt = "exr" if hdr else "jpg"
    for scene in tqdm(scenes, desc="Downloading scenes"):
        if not force and scene_is_downloaded(scene, mip, hdr):
            continue
        url = f"{BASE_URL}/{scene}/{scene}_mip{mip}_{fmt}.zip"
        req = urllib.request.urlopen(url)
        archive = zipfile.ZipFile(io.BytesIO(req.read()))
        archive.extractall(basedir)


def download_probes(scenes, *, material="gray", size=256, hdr=False):
    """Download and unzip light probes for a list of scenes."""
    fmt = "exr" if hdr else "jpg"
    for scene in tqdm(scenes, desc="Downloading probes"):
        if probe_is_downloaded(scene, material, size, hdr):
            continue
        url = f"{BASE_URL}/{scene}/{scene}_probes_{size}px_{fmt}.zip"
        req = urllib.request.urlopen(url)
        archive = zipfile.ZipFile(io.BytesIO(req.read()))
        archive.extractall(basedir)


def ensure_downloaded(scenes, mip=DEFAULT_MIP, hdr=False):
    """Download scenes if not already cached locally."""
    if isinstance(scenes, str):
        scenes = [scenes]
    not_downloaded = [s for s in scenes if not scene_is_downloaded(s, mip, hdr)]
    if not_downloaded:
        download_scenes(not_downloaded, mip=mip, hdr=hdr)


def ensure_probes_downloaded(scenes, material="gray", size=256, hdr=False):
    """Download probes if not already cached locally."""
    if isinstance(scenes, str):
        scenes = [scenes]
    not_downloaded = [s for s in scenes if not probe_is_downloaded(s, material, size, hdr)]
    if not_downloaded:
        download_probes(not_downloaded, material=material, size=size, hdr=hdr)


# ====================================================================
# Query functions
# ====================================================================

def query_images(scenes, dirs=None, *, mip=DEFAULT_MIP, hdr=False):
    """Load a batch of scene images as a 5D numpy array.

    Args:
        scenes: list of scene names.
        dirs: list of direction indices (0-24), or None for all.
        mip: mip level (2 = 1500x1000).
        hdr: if True, load EXR; else load JPG.

    Returns:
        (num_scenes, num_dirs, H, W, 3) array, uint8 or float32.
    """
    if isinstance(scenes, str):
        scenes = [scenes]
    if dirs is None:
        dirs = list(range(NUM_DIRECTIONS))

    ensure_downloaded(scenes, mip=mip, hdr=hdr)

    h, w = imshape(mip)
    dtype = "float32" if hdr else "uint8"
    result = np.zeros([len(scenes), len(dirs), h, w, 3], dtype=dtype)

    for i, scene in enumerate(scenes):
        for j, d in enumerate(dirs):
            result[i, j] = readimage(impath(scene, d, mip, hdr))

    return result


def query_probes(scenes, dirs=None, material="gray", *, size=256, hdr=False):
    """Load light probes as a 5D numpy array.

    Args:
        scenes: list of scene names.
        dirs: list of direction indices (0-24), or None for all.
        material: "gray" or "chrome".
        size: probe size in pixels.
        hdr: if True, load EXR; else load JPG.

    Returns:
        (num_scenes, num_dirs, size, size, 3) array, uint8 or float32.
    """
    if isinstance(scenes, str):
        scenes = [scenes]
    if dirs is None:
        dirs = list(range(NUM_DIRECTIONS))

    ensure_probes_downloaded(scenes, material=material, size=size, hdr=hdr)

    dtype = "float32" if hdr else "uint8"
    result = np.zeros([len(scenes), len(dirs), size, size, 3], dtype=dtype)

    for i, scene in enumerate(scenes):
        for j, d in enumerate(dirs):
            result[i, j] = readimage(probepath(scene, d, material, size, hdr))

    return result
