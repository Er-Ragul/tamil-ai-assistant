#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== Tamil Voice AI — Linux Setup ==="

if [ ! -f "$ROOT_DIR/.env" ]; then
  cp "$ROOT_DIR/.env.example" "$ROOT_DIR/.env"
  echo "Created .env from .env.example"
fi

# 1. Backend Python environment (uses uv if installed, otherwise python3 -m venv)
if command -v uv >/dev/null 2>&1 || [ -x "$HOME/.local/bin/uv" ]; then
  UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"
  "$UV_BIN" venv "$ROOT_DIR/backend/.venv" --python 3.11
  "$UV_BIN" pip install --python "$ROOT_DIR/backend/.venv/bin/python" -r "$ROOT_DIR/backend/requirements.txt"
else
  python3 -m venv "$ROOT_DIR/backend/.venv"
  "$ROOT_DIR/backend/.venv/bin/pip" install --upgrade pip
  "$ROOT_DIR/backend/.venv/bin/pip" install -r "$ROOT_DIR/backend/requirements.txt"
fi

# 2. Frontend dependencies (CPU-only; skips optional CUDA node binary download)
npm --prefix "$ROOT_DIR/frontend" install --onnxruntime-node-install-cuda=skip

# 3. Download exact pinned models into ./models_cache
echo "=== Downloading exact pinned local AI models ==="
PYTHONPATH="$ROOT_DIR/backend" "$ROOT_DIR/backend/.venv/bin/python" -c '
from app.models.manager import get_model_manager
mgr = get_model_manager()
for mid in ["silero_vad", "parakeet_tamil_stt", "ninada_tts", "gemma_llm"]:
    print(f"--> Verifying/downloading {mid} ...")
    mgr.ensure_downloaded(mid)
print("All 4 models are cached in:", mgr.settings.resolved_model_cache_dir)
'

echo ""
echo "Setup complete! Ensure llama-server is in ./runtime/llama.cpp/llama-server or on PATH."
echo "Run ./scripts/start_linux.sh to start Tamil Voice AI."
