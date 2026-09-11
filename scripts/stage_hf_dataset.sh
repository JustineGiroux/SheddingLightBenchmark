#!/bin/bash
# Stage the benchmark data for Hugging Face Hub upload.
#
# Copies the relevant data from the cluster into a clean directory structure
# using the public model identifiers from shedding_light/models.py.
# Run it on a login node (no GPU needed).
#
# Usage:
#   bash scripts/stage_hf_dataset.sh [STAGING_DIR]
#
# Default staging dir: /scratch/$USER/hf_staging/SheddingLightBenchmark
#
# After staging, upload with:
#   python3 scripts/upload_hf_dataset.py --staging $STAGING_DIR

set -euo pipefail

STAGING_DIR="${1:-/scratch/$USER/hf_staging/SheddingLightBenchmark}"

# Source locations
GT_JSON="/scratch/justine/Data/Light_Direction/real_probe_light_direction.json"
MASK_DIR="/project/def-jlalonde/datasets/Data/Masks/Multilum"
LDO_DIR="/scratch/justine/Data/Dataset/qwerty/Light_Direction"
INPAINTED_DIR="/scratch/justine/Data/Dataset/qwerty/Inpainted_Images"
SCENE_LIST="/scratch/justine/Data/Dataset/qwerty/canonical_scenes.txt"
EXCLUDED_SCENES="/scratch/justine/Data/Dataset/qwerty/excluded_scenes.txt"

# Internal pipeline directory name -> public identifier (must match shedding_light/models.py)
declare -A MODEL_ID=(
    [SDXL]=stable-diffusion-2-inpainting
    [SDXLInpaint]=stable-diffusion-xl-1.0-inpainting-0.1
    [SD35]=stable-diffusion-3.5
    [FLUX]=FLUX.1-Fill-dev
    [FLUX2_editing]=FLUX.2-klein-base-4B
    [FLUX2Dev_editing]=FLUX.2-dev
    [FLUX2Klein9B_editing]=FLUX.2-klein-base-9B
    [Kolors]=Kolors-Inpainting
    [ZImageTurbo]=Z-Image-Turbo
    [HiDream]=HiDream-E1-1
    [HunyuanImage]=HunyuanImage-2.1
    [Qwen]=Qwen-Image-Edit-2509
    [NanoBanana1]=Gemini-2.5-Flash-Image
    [NanoBanana2]=Gemini-3.1-Flash-Image
    [Firefly5]=Firefly-Image-5
    [Photoshop]=Photoshop-Generative-Fill
)

# Seed whose results are shipped. Open-weight models use the paper seed;
# closed (API) models were run once under a nominal seed.
PAPER_SEED="608313082563526"
declare -A MODEL_SEED=(
    [NanoBanana1]=0
    [NanoBanana2]=0
    [Firefly5]=42
    [Photoshop]=1
)

MODELS=(SDXLInpaint SDXL SD35 FLUX FLUX2_editing FLUX2Dev_editing FLUX2Klein9B_editing Kolors ZImageTurbo HiDream HunyuanImage Qwen NanoBanana1 NanoBanana2 Firefly5 Photoshop)

# Inpainted images: 3 open models, paper seed
INPAINT_MODELS=(FLUX ZImageTurbo SDXL)

echo "=== Staging HF dataset to: $STAGING_DIR ==="
echo ""

# Clean and create structure
rm -rf "$STAGING_DIR"
mkdir -p "$STAGING_DIR"/{gt,masks,precomputed,inpainted_images}

# ── GT data ──
echo "[1/5] Copying ground-truth data..."
cp "$GT_JSON" "$STAGING_DIR/gt/"
for f in "$EXCLUDED_SCENES" "$SCENE_LIST"; do
    [ -f "$f" ] && cp "$f" "$STAGING_DIR/gt/"
done
echo "  Done."

# ── Masks ──
echo "[2/5] Copying GT probe masks..."
scene_count=0
while IFS= read -r scene; do
    src="$MASK_DIR/$scene"
    if [ -d "$src" ]; then
        mkdir -p "$STAGING_DIR/masks/$scene"
        cp "$src"/dir_*_matte_mask.png "$src"/dir_*_mirror_mask.png "$STAGING_DIR/masks/$scene/" 2>/dev/null || true
        scene_count=$((scene_count + 1))
    fi
done < "$SCENE_LIST"
echo "  Copied $scene_count scenes."

# ── Precomputed results: exactly two JSONs per model, from one seed ──
echo "[3/5] Copying precomputed results for ${#MODELS[@]} models..."
for model in "${MODELS[@]}"; do
    id="${MODEL_ID[$model]}"
    seed="${MODEL_SEED[$model]:-$PAPER_SEED}"
    src="$LDO_DIR/$model/$seed"
    dest="$STAGING_DIR/precomputed/$id"
    mkdir -p "$dest"
    for kind in probe chrome_pos_probe; do
        f="$src/${model}_${kind}_light_directions.json"
        if [ ! -f "$f" ]; then
            echo "  ERROR: missing $f" >&2
            exit 1
        fi
        cp "$f" "$dest/${id}_${kind}_light_directions.json"
    done
    echo "  $model -> $id (seed $seed)"
done

# ── Inpainted images (full 1500×1000 outputs, paper seed) ──
echo "[4/5] Copying inpainted images for ${#INPAINT_MODELS[@]} models (seed $PAPER_SEED)..."
for model in "${INPAINT_MODELS[@]}"; do
    id="${MODEL_ID[$model]}"
    src="$INPAINTED_DIR/$model/$PAPER_SEED"
    dest="$STAGING_DIR/inpainted_images/$id"
    mkdir -p "$dest"

    if [ ! -d "$src" ]; then
        echo "  WARNING: $model seed $PAPER_SEED not found at $src"
        continue
    fi

    # Copy already-extracted scene directories
    for scene_dir in "$src"/*/; do
        [ -d "$scene_dir" ] || continue
        scene=$(basename "$scene_dir")
        [[ "$scene" == *.tar ]] && continue
        mkdir -p "$dest/$scene"
        cp "$scene_dir"/dir_*_inpainted.png "$dest/$scene/" 2>/dev/null || true
    done

    # Extract scenes from tars
    for tarfile in "$src"/*.tar; do
        [ -f "$tarfile" ] || continue
        tar xf "$tarfile" -C "$dest"
    done

    total_imgs=$(find "$dest" -name "*.png" | wc -l)
    total_scenes=$(find "$dest" -mindepth 1 -maxdepth 1 -type d | wc -l)
    echo "  $model -> $id: $total_scenes scenes, $total_imgs images"
done

# ── Dataset card ──
echo "[5/5] Copying dataset card..."
cp "$(dirname "$0")/hf_dataset_card.md" "$STAGING_DIR/README.md"

# ── Summary ──
echo ""
echo "=== Sizes ==="
for d in gt masks precomputed inpainted_images; do
    printf "  %-18s %s\n" "$d:" "$(du -sh "$STAGING_DIR/$d" | cut -f1)"
done
echo "  TOTAL:             $(du -sh "$STAGING_DIR" | cut -f1)"
echo ""
echo "=== Staging complete ==="
echo "Upload with: python3 $(dirname "$0")/upload_hf_dataset.py --staging $STAGING_DIR"
