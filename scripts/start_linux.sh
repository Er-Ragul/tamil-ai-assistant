#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Prefer portable Node.js and Python binaries installed by setup_linux.sh
if [ -d "$ROOT_DIR/runtime/node/bin" ]; then
  export PATH="$ROOT_DIR/runtime/node/bin:$PATH"
fi
if [ -d "$ROOT_DIR/runtime/python/bin" ]; then
  export PATH="$ROOT_DIR/runtime/python/bin:$PATH"
fi

http_get() {
  local url="$1"
  if command -v curl >/dev/null 2>&1; then
    curl -sf "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- "$url"
  elif [ -x "$ROOT_DIR/backend/.venv/bin/python" ]; then
    "$ROOT_DIR/backend/.venv/bin/python" -c "import sys, urllib.request; sys.stdout.write(urllib.request.urlopen(sys.argv[1], timeout=5).read().decode('utf-8', 'replace'))" "$url"
  else
    return 1
  fi
}

if [ -f "$ROOT_DIR/.env" ]; then
  # Source for local script variables only (do NOT export into uvicorn's os.environ,
  # so live edits to .env are hot-reloaded by the backend without stale env shadowing).
  source "$ROOT_DIR/.env"
fi

APP_HOST="${APP_HOST:-127.0.0.1}"
APP_PORT="${APP_PORT:-8000}"
LLM_CONTEXT_LENGTH="${LLM_CONTEXT_LENGTH:-2048}"
ORT_NUM_THREADS="${ORT_NUM_THREADS:-4}"
ACTIVE_LLM_REQUESTED="${LLM_MODEL:-${LLAMA_CPP_MODEL:-qwen3.5:2b}}"
MODE="${1:-dev}" # dev (Vite 5173 + FastAPI 8000), prod (single FastAPI 8000), or lan (HTTPS 0.0.0.0:8443 for LAN mic access)
LAN_HTTPS_PORT="${LAN_HTTPS_PORT:-8443}"

LLAMA_BIN=""
if [ -x "$ROOT_DIR/runtime/llama.cpp/llama-server" ]; then
  LLAMA_BIN="$ROOT_DIR/runtime/llama.cpp/llama-server"
  export LD_LIBRARY_PATH="$ROOT_DIR/runtime/llama.cpp:${LD_LIBRARY_PATH:-}"
elif command -v llama-server >/dev/null 2>&1; then
  LLAMA_BIN="$(command -v llama-server)"
fi

RESOLVED_LLM_ALIAS="$ACTIVE_LLM_REQUESTED"
RESOLVED_LLM_DISPLAY="$ACTIVE_LLM_REQUESTED"
RESOLVED_LLM_GGUF=""

# Resolve (and auto-download if missing) the active LLM configured via LLM_MODEL in .env
if [ -x "$ROOT_DIR/backend/.venv/bin/python" ]; then
  echo "Resolving local LLM model '${ACTIVE_LLM_REQUESTED}' from .env..."
  if LLM_ENV_OUT="$(PYTHONPATH="$ROOT_DIR/backend" "$ROOT_DIR/backend/.venv/bin/python" -m app.models resolve-llm --download --format shell)"; then
    eval "$LLM_ENV_OUT"
  else
    echo "WARNING: Could not resolve/download '${ACTIVE_LLM_REQUESTED}'. Falling back to cached GGUF scan."
  fi
fi

GGUF_FILE="$RESOLVED_LLM_GGUF"
if [ -z "$GGUF_FILE" ]; then
  GGUF_FILE="$(ls "$ROOT_DIR"/models_cache/Qwen3.5-2B-GGUF/*.gguf "$ROOT_DIR"/models_cache/gemma-4-E2B-it-GGUF/*.gguf 2>/dev/null | grep -vi mmproj | head -n 1 || true)"
fi

PIDS=()
cleanup() {
  echo ""
  echo "Stopping Tamil Voice AI services..."
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

# 1. Start local llama-server bound strictly to 127.0.0.1:8080 if not already running
if ! http_get http://127.0.0.1:8080/health >/dev/null 2>&1; then
  if [ -n "$LLAMA_BIN" ] && [ -n "$GGUF_FILE" ]; then
    echo "Starting local llama-server (${RESOLVED_LLM_DISPLAY}) on 127.0.0.1:8080..."
    "$LLAMA_BIN" -m "$GGUF_FILE" --alias "$RESOLVED_LLM_ALIAS" \
      --host 127.0.0.1 --port 8080 -c "$LLM_CONTEXT_LENGTH" -np 1 --threads "$ORT_NUM_THREADS" \
      --jinja --reasoning off --reasoning-budget 0 &
    PIDS+=($!)
    sleep 3
  else
    echo "WARNING: llama-server or GGUF for '${RESOLVED_LLM_ALIAS}' not found. Start llama-server manually on 127.0.0.1:8080."
  fi
else
  RUNNING_MODELS="$(http_get http://127.0.0.1:8080/v1/models 2>/dev/null || true)"
  if [ -n "$RUNNING_MODELS" ] && ! echo "$RUNNING_MODELS" | grep -qi "$RESOLVED_LLM_ALIAS"; then
    echo "WARNING: llama-server is already running on 127.0.0.1:8080 with a different model than LLM_MODEL=${RESOLVED_LLM_ALIAS}."
    echo "         Stop the existing llama-server process and re-run start_linux.sh to switch models."
  fi
fi

# 2. LAN HTTPS mode (required by browsers for microphone access over IP address)
if [ "$MODE" = "lan" ]; then
  npm --prefix "$ROOT_DIR/frontend" run build
  mkdir -p "$ROOT_DIR/certs"
  LAN_IPS="$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' | grep -v '^127\.' || true)"
  SAN="DNS:localhost,IP:127.0.0.1"
  for ip in $LAN_IPS; do
    SAN="${SAN},IP:${ip}"
  done
  openssl req -x509 -newkey rsa:2048 -nodes \
    -keyout "$ROOT_DIR/certs/lan.key" \
    -out "$ROOT_DIR/certs/lan.crt" \
    -days 365 \
    -subj "/CN=TamilVoiceAI-Local" \
    -addext "subjectAltName=${SAN}" >/dev/null 2>&1
  export ENABLE_LAN_ACCESS=true
  echo "Starting Tamil Voice AI (LAN HTTPS) on port ${LAN_HTTPS_PORT}:"
  for ip in $LAN_IPS; do
    echo "  -> https://${ip}:${LAN_HTTPS_PORT}"
  done
  echo "  -> https://localhost:${LAN_HTTPS_PORT}"
  echo "(llama-server remains strictly bound to 127.0.0.1:8080)"
  PYTHONPATH="$ROOT_DIR/backend" "$ROOT_DIR/backend/.venv/bin/uvicorn" app.main:app \
    --host 0.0.0.0 --port "$LAN_HTTPS_PORT" \
    --ssl-keyfile "$ROOT_DIR/certs/lan.key" \
    --ssl-certfile "$ROOT_DIR/certs/lan.crt"
  exit 0
fi

# 3. Build frontend for single-server production mode if requested
if [ "$MODE" = "prod" ]; then
  npm --prefix "$ROOT_DIR/frontend" run build
  BIND_HOST="$APP_HOST"
  if [ "${ENABLE_LAN_ACCESS:-false}" = "true" ]; then
    BIND_HOST="0.0.0.0"
  fi
  echo "Starting Tamil Voice AI (single-server production) at http://${BIND_HOST}:${APP_PORT}"
  PYTHONPATH="$ROOT_DIR/backend" "$ROOT_DIR/backend/.venv/bin/uvicorn" app.main:app --host "$BIND_HOST" --port "$APP_PORT"
  exit 0
fi

# 3. Development mode: FastAPI (8000) + Vite (5173)
echo "Starting FastAPI backend at http://${APP_HOST}:${APP_PORT}..."
PYTHONPATH="$ROOT_DIR/backend" "$ROOT_DIR/backend/.venv/bin/uvicorn" app.main:app --host "$APP_HOST" --port "$APP_PORT" &
PIDS+=($!)

echo "Starting Vite frontend at http://localhost:5173..."
npm --prefix "$ROOT_DIR/frontend" run dev &
PIDS+=($!)

wait
