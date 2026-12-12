#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

./Scripts/build-metallib.sh

echo "Building standalone release binary with embedded __DATA,__mlx_metallib section..."
swift build -c release --product acemusic-cli
BIN_DIR="$(swift build -c release --show-bin-path)"
rm -f "$BIN_DIR/acemusic-cli"
swift build -c release --product acemusic-cli \
    -Xlinker -sectcreate \
    -Xlinker __DATA \
    -Xlinker __mlx_metallib \
    -Xlinker "$ROOT_DIR/.build/mlx.metallib"

BIN_PATH="$BIN_DIR/acemusic-cli"
echo "Built standalone binary: $BIN_PATH"
ls -lh "$BIN_PATH"
