#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -d ".build/checkouts/mlx-swift/Source/Cmlx/mlx-generated/metal" ]]; then
    echo "Resolving SwiftPM dependencies..."
    swift package resolve
fi

METAL_SRC=".build/checkouts/mlx-swift/Source/Cmlx/mlx-generated/metal"
if [[ ! -d "$METAL_SRC" ]]; then
    echo "error: could not find MLX metal sources at $METAL_SRC" >&2
    exit 1
fi

AIR_DIR=".build/metal-air"
mkdir -p "$AIR_DIR"

KERNELS=(
    "arg_reduce.metal"
    "conv.metal"
    "dot.metal"
    "gather_mm_offsets.metal"
    "layer_norm.metal"
    "random.metal"
    "rms_norm.metal"
    "rope.metal"
    "searchsorted.metal"
    "scaled_dot_product_attention.metal"
    "scaled_dot_product_attention_vjp.metal"
    "gated_delta_update.metal"
    "gated_delta_update_vjp.metal"
    "steel/attn/kernels/steel_attention.metal"
)

echo "Compiling ${#KERNELS[@]} MLX Metal kernels..."
AIR_FILES=()
for rel in "${KERNELS[@]}"; do
    src="$METAL_SRC/$rel"
    base="$(basename "${rel%.metal}")"
    air="$AIR_DIR/${base}.air"
    xcrun -sdk macosx metal \
        -c "$src" \
        -I"$METAL_SRC" \
        -Wall -Wextra -fno-fast-math \
        -o "$air"
    AIR_FILES+=("$air")
done

OUT_METALLIB=".build/mlx.metallib"
echo "Linking $OUT_METALLIB..."
xcrun -sdk macosx metallib "${AIR_FILES[@]}" -o "$OUT_METALLIB"

DEV_CACHE="$HOME/.cache/acemusic-swift/dev"
mkdir -p "$DEV_CACHE"
cp -f "$OUT_METALLIB" "$DEV_CACHE/mlx.metallib"
echo "Built $OUT_METALLIB ($(wc -c < "$OUT_METALLIB") bytes) and updated $DEV_CACHE/mlx.metallib"
