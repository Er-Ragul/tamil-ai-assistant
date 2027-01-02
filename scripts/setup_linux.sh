#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Pinned portable runtime versions (overridable via environment variables)
PYTHON_VERSION="${PYTHON_VERSION:-3.11.18}"
PYTHON_BUILD_TAG="${PYTHON_BUILD_TAG:-20261215}"
NODE_VERSION="${NODE_VERSION:-v22.24.0}"
LLAMA_CPP_TAG="${LLAMA_CPP_TAG:-b12816}"

SKIP_MODELS=0
FORCE_BINARIES=0

for arg in "$@"; do
  case "$arg" in
    --skip-models)
      SKIP_MODELS=1
      ;;
    --force-binaries)
      FORCE_BINARIES=1
      ;;
    -h|--help)
      cat <<'EOF'
Usage: ./scripts/setup_linux.sh [OPTIONS]

One-click automated Linux setup for Tamil Voice AI (no sudo required).
Downloads and installs standalone portable binaries into ./runtime/:
  - Python 3.11 (python-build-standalone)
  - Node.js LTS + npm
  - llama.cpp (llama-server)
Then installs backend Python packages, frontend npm packages, ONNX WASM assets,
and all 4 local AI models into ./models_cache/.

Options:
  --skip-models      Skip downloading AI models into ./models_cache
  --force-binaries   Re-download Python, Node.js, and llama.cpp binaries
  -h, --help         Show this help message
EOF
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $arg (use --help for usage)" >&2
      exit 1
      ;;
  esac
done

echo "=== Tamil Voice AI — One-Click Automated Linux Setup ==="

# ---------------------------------------------------------------------------
# Detect architecture & verify minimal POSIX archive/download utilities
# ---------------------------------------------------------------------------
OS_NAME="$(uname -s)"
if [ "$OS_NAME" != "Linux" ]; then
  echo "ERROR: This script is intended for Linux (detected: $OS_NAME)." >&2
  exit 1
fi

ARCH_RAW="$(uname -m)"
case "$ARCH_RAW" in
  x86_64|amd64)
    PY_ARCH="x86_64"
    NODE_ARCH="x64"
    LLAMA_ARCH="x64"
    ;;
  aarch64|arm64)
    PY_ARCH="aarch64"
    NODE_ARCH="arm64"
    LLAMA_ARCH="arm64"
    ;;
  *)
    echo "ERROR: Unsupported Linux CPU architecture: $ARCH_RAW (supported: x86_64, aarch64)." >&2
    exit 1
    ;;
esac

if ! command -v tar >/dev/null 2>&1 || ! command -v gzip >/dev/null 2>&1; then
  echo "ERROR: 'tar' and 'gzip' are required to extract runtime binaries." >&2
  exit 1
fi

if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
  echo "ERROR: Either 'curl' or 'wget' is required to download runtime binaries." >&2
  exit 1
fi

RUNTIME_DIR="$ROOT_DIR/runtime"
TMP_DIR="$RUNTIME_DIR/.tmp-setup-$$"
mkdir -p "$RUNTIME_DIR" "$TMP_DIR"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

download_file() {
  local url="$1"
  local dest="$2"
  echo "    Downloading: $url"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --retry-delay 2 --progress-bar -o "$dest" "$url"
  else
    if wget --help 2>&1 | grep -q -- "--show-progress"; then
      wget -q --show-progress --tries=3 -O "$dest" "$url"
    else
      wget --tries=3 -O "$dest" "$url"
    fi
  fi
}

# ---------------------------------------------------------------------------
# 1. Create .env from .env.example if missing
# ---------------------------------------------------------------------------
echo ""
echo "[1/7] Checking environment configuration (.env)..."
if [ ! -f "$ROOT_DIR/.env" ]; then
  cp "$ROOT_DIR/.env.example" "$ROOT_DIR/.env"
  echo "    Created .env from .env.example"
else
  echo "    Using existing .env"
fi

# ---------------------------------------------------------------------------
# 2. Install standalone portable Python 3.11 binary into ./runtime/python
# ---------------------------------------------------------------------------
PYTHON_DIR="$RUNTIME_DIR/python"
PYTHON_BIN="$PYTHON_DIR/bin/python3"
echo ""
echo "[2/7] Setting up portable Python ${PYTHON_VERSION} (${PY_ARCH})..."
if [ "$FORCE_BINARIES" -eq 1 ] || [ ! -x "$PYTHON_BIN" ] || ! "$PYTHON_BIN" --version >/dev/null 2>&1; then
  PY_ARCHIVE="$TMP_DIR/python.tar.gz"
  PY_STAGE="$TMP_DIR/python_extract"
  PY_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PYTHON_BUILD_TAG}/cpython-${PYTHON_VERSION}%2B${PYTHON_BUILD_TAG}-${PY_ARCH}-unknown-linux-gnu-install_only_stripped.tar.gz"
  download_file "$PY_URL" "$PY_ARCHIVE"
  mkdir -p "$PY_STAGE"
  tar -xzf "$PY_ARCHIVE" -C "$PY_STAGE" --strip-components=1
  rm -rf "$PYTHON_DIR"
  mv "$PY_STAGE" "$PYTHON_DIR"
  rm -f "$PY_ARCHIVE"
else
  echo "    Portable Python already installed at $PYTHON_DIR"
fi
echo "    Python ready: $("$PYTHON_BIN" --version)"

# ---------------------------------------------------------------------------
# 3. Install standalone portable Node.js LTS binary into ./runtime/node
# ---------------------------------------------------------------------------
NODE_DIR="$RUNTIME_DIR/node"
NODE_BIN="$NODE_DIR/bin/node"
NPM_BIN="$NODE_DIR/bin/npm"
echo ""
echo "[3/7] Setting up portable Node.js ${NODE_VERSION} (${NODE_ARCH})..."
if [ "$FORCE_BINARIES" -eq 1 ] || [ ! -x "$NODE_BIN" ] || [ ! -x "$NPM_BIN" ] || ! "$NODE_BIN" --version >/dev/null 2>&1; then
  NODE_ARCHIVE="$TMP_DIR/node.tar.gz"
  NODE_STAGE="$TMP_DIR/node_extract"
  NODE_URL="https://nodejs.org/dist/${NODE_VERSION}/node-${NODE_VERSION}-linux-${NODE_ARCH}.tar.gz"
  download_file "$NODE_URL" "$NODE_ARCHIVE"
  mkdir -p "$NODE_STAGE"
  tar -xzf "$NODE_ARCHIVE" -C "$NODE_STAGE" --strip-components=1
  rm -rf "$NODE_DIR"
  mv "$NODE_STAGE" "$NODE_DIR"
  rm -f "$NODE_ARCHIVE"
else
  echo "    Portable Node.js already installed at $NODE_DIR"
fi
export PATH="$NODE_DIR/bin:$PYTHON_DIR/bin:$PATH"
echo "    Node.js ready: $("$NODE_BIN" --version) (npm v$("$NPM_BIN" --version))"

# ---------------------------------------------------------------------------
# 4. Install standalone llama.cpp (llama-server) & TinyASR WASM runtimes
# ---------------------------------------------------------------------------
LLAMA_DIR="$RUNTIME_DIR/llama.cpp"
LLAMA_BIN="$LLAMA_DIR/llama-server"
echo ""
echo "[4/7] Setting up portable llama.cpp ${LLAMA_CPP_TAG} (${LLAMA_ARCH}) & TinyASR runtime..."
if [ "$FORCE_BINARIES" -eq 1 ] || [ ! -x "$LLAMA_BIN" ]; then
  LLAMA_ARCHIVE="$TMP_DIR/llama.tar.gz"
  LLAMA_STAGE="$TMP_DIR/llama_extract"
  LLAMA_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP_TAG}/llama-${LLAMA_CPP_TAG}-bin-ubuntu-${LLAMA_ARCH}.tar.gz"
  download_file "$LLAMA_URL" "$LLAMA_ARCHIVE"
  mkdir -p "$LLAMA_STAGE"
  tar -xzf "$LLAMA_ARCHIVE" -C "$LLAMA_STAGE" --strip-components=1
  rm -rf "$LLAMA_DIR"
  mv "$LLAMA_STAGE" "$LLAMA_DIR"
  rm -f "$LLAMA_ARCHIVE"
else
  echo "    llama-server already installed at $LLAMA_DIR"
fi
LLAMA_VER="$(LD_LIBRARY_PATH="$LLAMA_DIR:${LD_LIBRARY_PATH:-}" "$LLAMA_BIN" --version 2>&1 | head -n 1 || echo "installed")"
echo "    llama-server ready: $LLAMA_VER"

TINYASR_DIR="$RUNTIME_DIR/tinyasr"
mkdir -p "$TINYASR_DIR"
for wasm_file in tinyasr-relaxed.wasm tinyasr.wasm; do
  if [ "$FORCE_BINARIES" -eq 1 ] || [ ! -s "$TINYASR_DIR/$wasm_file" ]; then
    download_file "https://raw.githubusercontent.com/dkaraush/tinyasr/main/web/${wasm_file}" "$TMP_DIR/${wasm_file}"
    mv "$TMP_DIR/${wasm_file}" "$TINYASR_DIR/${wasm_file}"
  fi
done
echo "    TinyASR runtime ready at $TINYASR_DIR"

# ---------------------------------------------------------------------------
# 5. Create backend virtual environment & install Python dependencies
# ---------------------------------------------------------------------------
VENV_DIR="$ROOT_DIR/backend/.venv"
echo ""
echo "[5/7] Setting up backend Python virtual environment & dependencies..."
NEED_VENV_CREATE=1
if [ -x "$VENV_DIR/bin/python" ] && [ -f "$VENV_DIR/pyvenv.cfg" ]; then
  if grep -qF "$PYTHON_DIR" "$VENV_DIR/pyvenv.cfg" && "$VENV_DIR/bin/python" --version >/dev/null 2>&1; then
    NEED_VENV_CREATE=0
  fi
fi

if [ "$NEED_VENV_CREATE" -eq 1 ]; then
  echo "    Creating fresh virtual environment at $VENV_DIR using portable Python..."
  rm -rf "$VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

if command -v uv >/dev/null 2>&1 || [ -x "$HOME/.local/bin/uv" ]; then
  UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"
  "$UV_BIN" pip install --python "$VENV_DIR/bin/python" -r "$ROOT_DIR/backend/requirements.txt"
else
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/python" -m pip install -r "$ROOT_DIR/backend/requirements.txt"
fi

# ---------------------------------------------------------------------------
# 6. Install frontend Node.js dependencies (CPU-only) & copy ONNX WASM assets
# ---------------------------------------------------------------------------
echo ""
echo "[6/7] Installing frontend dependencies (CPU-only) & ONNX Runtime Web assets..."
if [ -f "$ROOT_DIR/frontend/package-lock.json" ]; then
  "$NPM_BIN" --prefix "$ROOT_DIR/frontend" ci --onnxruntime-node-install-cuda=skip || \
    "$NPM_BIN" --prefix "$ROOT_DIR/frontend" install --onnxruntime-node-install-cuda=skip
else
  "$NPM_BIN" --prefix "$ROOT_DIR/frontend" install --onnxruntime-node-install-cuda=skip
fi
"$NPM_BIN" --prefix "$ROOT_DIR/frontend" run copy-ort

# ---------------------------------------------------------------------------
# 7. Download exact pinned local AI models into ./models_cache
# ---------------------------------------------------------------------------
echo ""
if [ "$SKIP_MODELS" -eq 1 ]; then
  echo "[7/7] Skipping local AI model downloads (--skip-models specified)."
else
  echo "[7/7] Verifying/downloading exact pinned local AI models into ./models_cache..."
  PYTHONPATH="$ROOT_DIR/backend" "$VENV_DIR/bin/python" -c '
from app.models.manager import get_model_manager
mgr = get_model_manager()
for mid in ["silero_vad", "tinyasr_stt", "ninada_tts", "llm"]:
    print(f"    --> Verifying/downloading {mid} ...", flush=True)
    mgr.ensure_downloaded(mid)
print("    All 4 models are cached in:", mgr.settings.resolved_model_cache_dir, flush=True)
'
fi

echo ""
echo "============================================================"
echo "Setup complete! All runtimes, dependencies, and models ready."
echo "  Python:       $("$VENV_DIR/bin/python" --version) ($PYTHON_DIR)"
echo "  Node.js:      $("$NODE_BIN" --version) / npm v$("$NPM_BIN" --version) ($NODE_DIR)"
echo "  llama-server: $LLAMA_BIN"
echo ""
echo "Start Tamil Voice AI:"
echo "  Dev mode:       ./scripts/start_linux.sh"
echo "  Prod mode:      ./scripts/start_linux.sh prod"
echo "  LAN HTTPS mode: ./scripts/start_linux.sh lan"
echo "============================================================"
