#!/usr/bin/env bash
set -euo pipefail

# setup_ace_step.sh
# Bootstrap script for ACE-Step 1.5 Local MLX Music Generation on macOS Apple Silicon.

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERNAL_DIR="$WORKSPACE_DIR/external"
ACE_DIR="$EXTERNAL_DIR/ACE-Step-1.5"

echo "=== Setting up ACE-Step 1.5 on Apple Silicon ==="
mkdir -p "$EXTERNAL_DIR"

if [ ! -d "$ACE_DIR" ]; then
    echo "Cloning ACE-Step 1.5 repository..."
    git clone --depth 1 https://github.com/StepFun-ai/ACE-Step-1.5.git "$ACE_DIR"
fi

cd "$ACE_DIR"

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment with uv..."
    uv venv --python 3.11 .venv
fi

echo "Installing ACE-Step dependencies..."
uv pip install -e .
uv pip install mlx mlx-lm loguru safetensors huggingface_hub

echo "Synchronizing standalone generator script..."
cp "$WORKSPACE_DIR/src/music/generate_soundtrack.py" "$ACE_DIR/generate_soundtrack.py"

echo "Downloading official checkpoints (acestep-v15-turbo & aquestep-5Hz-lm-1.7B)..."
uv run python3 -c "
from acestep.model_downloader import download_all_models
download_all_models(
    checkpoint_dir='checkpoints',
    dit_model='acestep-v15-turbo',
    lm_model='acestep-5Hz-lm-1.7B'
)
print('✅ Checkpoints verified successfully.')
"

echo "=== ACE-Step 1.5 Setup Complete ==="
