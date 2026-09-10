#!/bin/bash
# Stage the benchmark data for Hugging Face Hub upload.
#
# This script copies the relevant data from the cluster into a clean directory
# structure ready for `huggingface-cli upload`. Run it on a login node (no GPU needed).
#
# Usage:
#   bash scripts/stage_hf_dataset.sh [STAGING_DIR]
#
# Default staging dir: /scratch/$USER/hf_staging/SheddingLightBenchmark
#
# After staging, upload with:
#   huggingface-cli login
#   huggingface-cli upload YOUR_USERNAME/SheddingLightBenchmark $STAGING_DIR --repo-type dataset

set -euo pipefail

STAGING_DIR="${1:-/scratch/$USER/hf_staging/SheddingLightBenchmark}"

# Source locations
GT_JSON="/scratch/justine/Data/Light_Direction/real_probe_light_direction.json"
MASK_DIR="/project/def-jlalonde/datasets/Data/Masks/Multilum"
LDO_DIR="/scratch/justine/Data/Dataset/qwerty/Light_Direction"
INPAINTED_DIR="/scratch/justine/Data/Dataset/qwerty/Inpainted_Images"
SCENE_LIST="/scratch/justine/Data/Dataset/qwerty/canonical_scenes.txt"
MODEL_DETAILS="/scratch/justine/Data/Dataset/qwerty/model_details.csv"
EXCLUDED_SCENES="/scratch/justine/Data/Dataset/qwerty/excluded_scenes.txt"

# The 16 paper models (precomputed results)
MODELS_COMFYUI=(SDXL FLUX Qwen Kolors HiDream SDXLInpaint FLUX2_editing FLUX2Dev_editing FLUX2Klein9B_editing ZImageTurbo HunyuanImage SD35)
MODELS_API=(NanoBanana1 NanoBanana2 Firefly5 Photoshop)
MODELS=("${MODELS_COMFYUI[@]}" "${MODELS_API[@]}")

# Inpainted images: 3 open models, single seed for reproducibility
INPAINT_MODELS=(FLUX ZImageTurbo SDXL)
INPAINT_SEED="608313082563526"

echo "=== Staging HF dataset to: $STAGING_DIR ==="
echo ""

# Clean and create structure
rm -rf "$STAGING_DIR"
mkdir -p "$STAGING_DIR"/{gt,masks,precomputed,inpainted_images}

# ── GT data ──
echo "[1/5] Copying ground-truth data..."
cp "$GT_JSON" "$STAGING_DIR/gt/"
for f in "$EXCLUDED_SCENES" "$SCENE_LIST" "$MODEL_DETAILS"; do
    [ -f "$f" ] && cp "$f" "$STAGING_DIR/gt/"
done
echo "  Done."

# ── Masks ──
echo "[2/5] Copying GT probe masks (1,015 scenes)..."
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

# ── Precomputed results (JSONs only, no logs) ──
echo "[3/5] Copying precomputed results for ${#MODELS[@]} models..."
for model in "${MODELS[@]}"; do
    model_dir="$LDO_DIR/$model"
    if [ ! -d "$model_dir" ]; then
        echo "  WARNING: $model not found at $model_dir"
        continue
    fi

    dest="$STAGING_DIR/precomputed/$model"
    mkdir -p "$dest"

    find "$model_dir" -maxdepth 2 -name "*.json" -exec cp {} "$dest/" \;
    json_count=$(find "$dest" -name "*.json" | wc -l)
    echo "  $model: $json_count JSONs"
done

# ── Inpainted images (full 1500×1000 outputs, single seed) ──
echo "[4/5] Copying inpainted images for ${#INPAINT_MODELS[@]} models (seed $INPAINT_SEED)..."
for model in "${INPAINT_MODELS[@]}"; do
    src="$INPAINTED_DIR/$model/$INPAINT_SEED"
    dest="$STAGING_DIR/inpainted_images/$model"
    mkdir -p "$dest"

    if [ ! -d "$src" ]; then
        echo "  WARNING: $model seed $INPAINT_SEED not found at $src"
        continue
    fi

    img_count=0

    # Copy already-extracted scene directories
    for scene_dir in "$src"/*/; do
        [ -d "$scene_dir" ] || continue
        scene=$(basename "$scene_dir")
        [[ "$scene" == *.tar ]] && continue
        mkdir -p "$dest/$scene"
        cp "$scene_dir"/dir_*_inpainted.png "$dest/$scene/" 2>/dev/null || true
        img_count=$((img_count + $(ls "$dest/$scene"/dir_*_inpainted.png 2>/dev/null | wc -l)))
    done

    # Extract scenes from tars
    for tarfile in "$src"/*.tar; do
        [ -f "$tarfile" ] || continue
        tar xf "$tarfile" -C "$dest"
        extracted=$(find "$dest" -name "dir_*_inpainted.png" -newer "$tarfile" 2>/dev/null | wc -l)
        img_count=$((img_count + extracted))
    done

    total_imgs=$(find "$dest" -name "*.png" | wc -l)
    total_scenes=$(find "$dest" -mindepth 1 -maxdepth 1 -type d | wc -l)
    echo "  $model: $total_scenes scenes, $total_imgs images"
done

# ── Dataset card ──
echo "[5/5] Generating dataset card..."
cp "$(dirname "$0")/hf_dataset_card.md" "$STAGING_DIR/README.md" 2>/dev/null || echo "  WARNING: hf_dataset_card.md not found — create README.md manually"

# ── Summary ──
echo ""
echo "=== Sizes ==="
echo "  gt:               $(du -sh "$STAGING_DIR/gt" | cut -f1)"
echo "  masks:            $(du -sh "$STAGING_DIR/masks" | cut -f1)"
echo "  precomputed:      $(du -sh "$STAGING_DIR/precomputed" | cut -f1)"
echo "  inpainted_images: $(du -sh "$STAGING_DIR/inpainted_images" | cut -f1)"
echo "  TOTAL:            $(du -sh "$STAGING_DIR" | cut -f1)"
echo ""
echo "=== Staging complete ==="
echo ""
echo "To upload to Hugging Face Hub:"
echo "  huggingface-cli login"
echo "  huggingface-cli upload YOUR_USERNAME/SheddingLightBenchmark $STAGING_DIR --repo-type dataset"
