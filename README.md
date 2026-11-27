# Tamil Voice AI — Local-First Conversational Assistant

A complete, lightweight, privacy-first **Tamil Voice Conversational AI** application that runs **100% locally** on entry-level CPUs (no dedicated GPU or cloud AI API required) and is accessible from desktop and mobile web browsers on the same machine or over a local network (LAN).

The assistant listens to natural Tamil, Tanglish, or Tamil-English mixed speech, detects speech boundaries locally, transcribes Tamil Unicode text, generates concise spoken Tamil replies using a local LLM, and speaks back in a natural **24 kHz native Tamil female voice** in real time.

---

## Table of Contents

1. [Architecture & AI Models](#1-architecture--ai-models)
2. [Hardware & Software Prerequisites](#2-hardware--software-prerequisites)
3. [Project Folder Structure](#3-project-folder-structure)
4. [Quick Setup — Linux (Debian / Ubuntu / Fedora / Arch)](#4-quick-setup--linux-debian--ubuntu--fedora--arch)
5. [Quick Setup — Windows 10 / 11](#5-quick-setup--windows-10--11)
6. [Manual Step-by-Step Setup (Any OS including macOS)](#6-manual-step-by-step-setup-any-os-including-macos)
7. [Running the Application (Dev, Production, and LAN HTTPS)](#7-running-the-application-dev-production-and-lan-https)
8. [Customizing Assistant Behavior (Dedicated Prompt File)](#8-customizing-assistant-behavior-dedicated-prompt-file)
9. [Environment Configuration (`.env`)](#9-environment-configuration-env)
10. [Low-End Hardware & 4 GB RAM Optimization Guide](#10-low-end-hardware--4-gb-ram-optimization-guide)
11. [API Reference](#11-api-reference)
12. [Running Automated Tests](#12-running-automated-tests)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Architecture & AI Models

### End-to-End Local Voice Pipeline

```text
Browser Microphone (Desktop / Mobile)
   │
   ▼
Web Audio API (16 kHz mono + optional 85 Hz high-pass filter & RMS noise gate)
   │
   ▼
Silero VAD v5 (ONNX Runtime Web — WASM CPU / optional WebGPU, persistent LSTM state)
   │  (speech start/end segmentation + pre-speech padding)
   ▼
Local FastAPI Server (WebSocket /ws/conversation & REST /api/*)
   │
   ├──► Speech-to-Text: OpenVoiceOS/ai4bharat-indicconformer-ta-onnx (INT8 ONNX Runtime)
   │       └─► Recognized Tamil Unicode text
   │
   ├──► Local LLM: llama.cpp (127.0.0.1:8080) — Gemma 4 E2B (gemma4:e2b, streaming)
   │       └─► Hot-reloaded prompts/system_prompt.txt -> 100% Tamil script response
   │
   └──► Text-to-Speech: MatiasLin/sherpa-onnx-vits-rasa-13 (24 kHz Native Tamil Female, sid=18)
           ├─► Default: Real-time sentence-by-sentence Local ONNX streaming over WebSocket
           └─► Optional: Browser ONNX Runtime Web Worker (off main UI thread)
                   └─► Browser audio playback with FIFO queue, Replay, & Stop Speaking interruption
```

### Exact Pinned Local AI Models

No audio or conversation data is sent to any third-party cloud service. Models are downloaded once into `./models_cache` and verified against pinned Hugging Face commit revisions:

| Stage | Model Repository | Pinned Revision | License | Runtime | Disk Size |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **VAD** | `onnx-community/silero-vad` (Silero VAD v5) | `e71cae966052b992a7eca6b17738916ce0eca4ec` | MIT | Browser ONNX Runtime Web (`/ort/` WASM CPU default, optional WebGPU) | ~2.2 MB |
| **STT** | `OpenVoiceOS/ai4bharat-indicconformer-ta-onnx` | `10e43940d12106763c3aebe1922b70d37fc0c6fd` | MIT | Local Python ONNX Runtime (`onnx-asr`, `model.int8.onnx` default) | ~138 MB |
| **LLM** | `ggml-org/gemma-4-E2B-it-GGUF` (`gemma4:e2b`, `Q4_0`) | `2a8538c2e2d4687953a86c422c7c623cfd022880` | Apache-2.0 | Local `llama.cpp` (`llama-server` strictly bound to `127.0.0.1:8080`) | ~2.84 GB |
| **TTS** | `MatiasLin/sherpa-onnx-vits-rasa-13` (AI4Bharat VITS Rasa-13) | `b5afd4e991e3bdd6195528de650e2ed219d47506` | CC-BY-4.0 | Local Python ONNX Runtime streaming & Browser ONNX Web Worker (`sid=18` `TAM_F`, 24 kHz) | ~123 MB |

**Total model disk footprint:** ~3.1 GB (one-time download; works completely offline afterward).

> **Note on Silero VAD:** Silero VAD is a voice activity detector (start/end of speech), not full neural noise cancellation. Optional lightweight Web Audio preprocessing (85 Hz high-pass filter + RMS noise gate) can be toggled in Settings.

---

## 2. Hardware & Software Prerequisites

### Hardware Requirements

| Tier | RAM | CPU | GPU | Storage | Recommended Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Minimum** | **4 GB RAM** | Dual/Quad-core Intel/AMD x86_64 or ARM64 | Integrated (not required) | 5 GB free | Enable **Low-Memory Mode** + use `Q3_K_S` (~2.45 GB) or `UD-IQ2_M` (~2.29 GB) Gemma 4 E2B GGUF with `-c 1024 -np 1` |
| **Recommended** | **8 GB+ RAM** | 4+ core Intel/AMD/Apple Silicon CPU | Integrated (not required) | 6 GB free | Default settings (`Q4_0` Gemma 4 E2B + real-time streaming TTS) |

### Measured Resource Usage (AMD Ryzen 5 3400G, CPU-only, 4 threads)

| Component | Measured Latency | Measured RAM (RSS) |
| :--- | :--- | :--- |
| Silero VAD v5 (WASM) | **0.24 ms / 32 ms frame** | ~20 MB (browser) |
| AI4Bharat IndicConformer INT8 STT | **280 – 490 ms** per utterance | +271 MB delta |
| Gemma 4 E2B (`Q4_0`, `llama-server -np 1 -c 2048`) | **280 – 650 ms TTFT**, ~1.5–3.3 s turn | **4,020 MB RSS** |
| Rasa-13 Tamil Female TTS (24 kHz ONNX) | **~400 – 1,500 ms** per sentence | +250 MB delta |
| Backend post-unload (Low-Memory Mode) | — | **~585 MB RSS** |

### Required Software Tools (Install Before Setup)

| Software | Required Version | Why It's Needed |
| :--- | :--- | :--- |
| **Python** | **3.11 or 3.12** (with `venv` & `pip`, or `uv`) | FastAPI backend, ONNX Runtime, `onnx-asr` |
| **Node.js & npm** | **Node.js 20+ (LTS)** & npm 10+ | React + TypeScript + Vite frontend & ONNX Runtime Web assets |
| **llama.cpp (`llama-server`)** | **Recent build with Gemma 4 support** (e.g., `b12816+`) | Local streaming HTTP server for Gemma 4 E2B (`gemma4:e2b`) |
| **OpenSSL** *(optional)* | OpenSSL 3.x | Auto-generating local self-signed HTTPS certs for LAN microphone access |
| **Modern Browser** | Chrome, Edge, Firefox, or Safari | Microphone capture, Silero VAD WASM, and audio playback |
| **Internet (first-time setup only)** | — | Installing Python/npm packages and downloading the 4 pinned models (~3.1 GB). After setup, the app runs **100% offline**. |

---

## 3. Project Folder Structure

```text
tamil-voice-ai/
├── .env.example                 # Template configuration (copy to .env)
├── README.md                    # This documentation
├── prompts/
│   ├── system_prompt.txt        # Active editable LLM persona/behavior file (hot-reloaded)
│   └── examples/                # Ready-to-use persona presets
│       ├── default_assistant.txt
│       ├── hospital_receptionist.txt
│       ├── customer_support.txt
│       └── tamil_tutor.txt
├── backend/
│   ├── requirements.txt         # Python dependencies
│   └── app/
│       ├── main.py              # FastAPI app, COOP/COEP headers, /models & /ort static serving
│       ├── config/              # Settings & hot-reloading PromptManager
│       ├── models/              # Pinned model registry & downloader/cache manager
│       ├── audio/               # WAV/PCM decoding, validation, 16 kHz polyphase resampler
│       ├── services/            # STT (IndicConformer), LLM (llama.cpp), TTS (Rasa-13), Queue
│       └── api/                 # REST routes (/api/*) & WebSocket (/ws/conversation)
├── frontend/
│   ├── package.json             # React, TypeScript, Vite, onnxruntime-web
│   ├── .npmrc                   # Skips unused CUDA download for CPU-only machines
│   └── src/
│       ├── audio/               # Silero VAD, Mic capture, Rasa-13 Web Worker, Tamil normalizer
│       ├── services/            # REST & WebSocket clients
│       ├── hooks/               # useVoiceAssistant state machine & streaming audio queue
│       ├── components/          # MicOrb, TranscriptView, SettingsDrawer, DiagnosticsPanel
│       └── pages/               # HomePage
├── scripts/
│   ├── setup_linux.sh           # One-step Linux setup & model download
│   ├── start_linux.sh           # Start dev / prod / lan (HTTPS) modes on Linux
│   ├── setup_windows.bat        # One-step Windows setup & model download
│   └── start_windows.bat        # Start local servers on Windows
├── tests/                       # Automated unit + real 4-model end-to-end test suite
├── runtime/llama.cpp/           # Place extracted llama-server binary here (ignored by git)
├── models_cache/                # Downloaded local AI models (auto-created, ignored by git)
└── certs/                       # Auto-generated local TLS cert for LAN HTTPS (ignored by git)
```

---

## 4. Quick Setup — Linux (Debian / Ubuntu / Fedora / Arch)

### Step 1: Install System Prerequisites

**Debian / Ubuntu:**
```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip curl openssl git
```
*(Or install [`uv`](https://docs.astral.sh/uv/) in user space without `sudo`: `curl -LsSf https://astral.sh/uv/install.sh | sh`)*

Install **Node.js 20+** (e.g., via [nvm](https://github.com/nvm-sh/nvm) or NodeSource):
```bash
node --version   # should be v20.x or newer
npm --version
```

### Step 2: Install `llama.cpp` (`llama-server`)

Download the latest prebuilt Linux x64 release from [ggml-org/llama.cpp/releases](https://github.com/ggml-org/llama.cpp/releases) and extract it into `runtime/llama.cpp/`:

```bash
cd /path/to/tamil-voice-ai
mkdir -p runtime/llama.cpp

# Example (replace tag with latest release from GitHub if newer):
curl -L --fail -o runtime/llama.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b12816/llama-b12816-bin-ubuntu-x64.tar.gz
tar -xzf runtime/llama.tar.gz -C runtime/llama.cpp --strip-components=1
rm runtime/llama.tar.gz

# Verify llama-server works:
LD_LIBRARY_PATH=./runtime/llama.cpp ./runtime/llama.cpp/llama-server --version
```

*(Alternatively, if `llama-server` is already installed on your system `PATH`, the startup script will detect it automatically.)*

### Step 3: Run Setup Script (Installs Python + Node Dependencies & Downloads All 4 Models)

```bash
chmod +x scripts/setup_linux.sh scripts/start_linux.sh
./scripts/setup_linux.sh
```

What `setup_linux.sh` does:
1. Copies `.env.example` to `.env` (if missing).
2. Creates `backend/.venv` and installs `backend/requirements.txt` (uses `uv` if installed, otherwise `python3 -m venv` + `pip`).
3. Runs `npm --prefix frontend install --onnxruntime-node-install-cuda=skip` (CPU-only safe).
4. Downloads and verifies all 4 exact pinned models into `./models_cache/`.

---

## 5. Quick Setup — Windows 10 / 11

### Step 1: Install System Prerequisites
1. Install **Python 3.11 or 3.12** from [python.org](https://www.python.org/downloads/) — check **"Add Python to PATH"** during install.
2. Install **Node.js 20+ LTS** from [nodejs.org](https://nodejs.org/).
3. Download the latest **Windows CPU (`win-cpu-x64`)** zip from [ggml-org/llama.cpp/releases](https://github.com/ggml-org/llama.cpp/releases) and extract `llama-server.exe` (and its `.dll` files) into:
   ```text
   tamil-voice-ai\runtime\llama.cpp\
   ```

### Step 2: Run Windows Setup Script
Open Command Prompt or PowerShell inside `tamil-voice-ai\`:
```bat
scripts\setup_windows.bat
```

### Step 3: Start on Windows
```bat
scripts\start_windows.bat
```
This launches:
- `llama-server.exe` on `127.0.0.1:8080` (`gemma4:e2b`, `-c 2048 -np 1`)
- FastAPI backend on `http://127.0.0.1:8000`
- Vite frontend on `http://localhost:5173`

Open **`http://localhost:5173`** in Chrome or Edge.

---

## 6. Manual Step-by-Step Setup (Any OS including macOS)

If you prefer setting up manually (for example on macOS Apple Silicon or a custom Python environment):

```bash
# 1. Environment file
cp .env.example .env

# 2. Backend virtual environment
python3 -m venv backend/.venv
source backend/.venv/bin/activate       # Windows: backend\.venv\Scripts\activate
pip install --upgrade pip
pip install -r backend/requirements.txt

# 3. Frontend packages & ONNX Runtime Web WASM assets
npm --prefix frontend install --onnxruntime-node-install-cuda=skip
npm --prefix frontend run build         # automatically copies /ort/*.wasm & *.mjs

# 4. Download the 4 exact pinned models into ./models_cache
PYTHONPATH=backend python -c "
from app.models.manager import get_model_manager
mgr = get_model_manager()
for m in ['silero_vad', 'indicconformer_stt', 'rasa_tts', 'gemma_llm']:
    mgr.ensure_downloaded(m)
"
```

Install `llama.cpp` on macOS via Homebrew (`brew install llama.cpp`) or from [GitHub releases](https://github.com/ggml-org/llama.cpp/releases).

---

## 7. Running the Application (Dev, Production, and LAN HTTPS)

### Mode A — Local Development Mode (Default)
Runs `llama-server` (`127.0.0.1:8080`), FastAPI (`127.0.0.1:8000`), and Vite dev server (`http://localhost:5173`):

```bash
./scripts/start_linux.sh
```
Open **`http://localhost:5173`** in Chrome, Edge, or Firefox.

### Mode B — Single-Server Local Production Mode
Builds `frontend/dist` and serves both the React UI and backend API from a single FastAPI server on port `8000`:

```bash
./scripts/start_linux.sh prod
```
Open **`http://127.0.0.1:8000`**.

### Mode C — LAN Access from Phone / Other Devices on the Same Wi-Fi (HTTPS Required)

Browsers **block microphone access (`getUserMedia`)** over plain HTTP for IP addresses (anything other than `localhost`). Use the built-in **LAN HTTPS** mode:

```bash
./scripts/start_linux.sh lan
```

What `start_linux.sh lan` does automatically:
1. Detects your machine's LAN IP address(es) (e.g., `192.168.1.7`, `192.168.1.15`).
2. Generates a local self-signed TLS certificate in `./certs/lan.crt` + `./certs/lan.key` with Subject Alternative Names (`SAN`) for all detected LAN IPs and `localhost`.
3. Builds `frontend/dist` and starts FastAPI over **HTTPS on `0.0.0.0:8443`**.
4. Keeps **`llama-server` strictly bound to `127.0.0.1:8080`** (never exposed to LAN or internet).

**Connecting from your phone or another laptop on the same network:**
1. Open **`https://<YOUR-HOST-IP>:8443`** (e.g., `https://192.168.1.7:8443`) in Chrome / Safari / Edge.
2. On the self-signed certificate warning, tap **Advanced → Proceed to `<IP>` (unsafe)** once.
3. Tap the central microphone button and **Allow** microphone access.
4. *(If the page doesn't load from another device, allow port `8443/tcp` in your OS firewall: e.g., `sudo ufw allow 8443/tcp` on Linux or Windows Defender Firewall inbound rule for TCP `8443`.)*

### Starting Services Manually (3 Terminals)

If you want to run each service in its own terminal:

```bash
# Terminal 1 — Local Gemma 4 E2B LLM (loopback-only)
LD_LIBRARY_PATH=./runtime/llama.cpp ./runtime/llama.cpp/llama-server \
  -m ./models_cache/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_0.gguf \
  --alias gemma4:e2b --host 127.0.0.1 --port 8080 -c 2048 -np 1 --threads 4 --jinja

# Terminal 2 — FastAPI Backend
PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 3 — Vite Frontend (Dev)
npm --prefix frontend run dev
```

---

## 8. Customizing Assistant Behavior (Dedicated Prompt File)

You can customize how the LLM behaves for any domain (hospital receptionist, customer support, retail kiosk, Tamil tutor, etc.) without writing code or restarting the server.

### Option 1 — Edit the Prompt File Directly
Open **`prompts/system_prompt.txt`** in any text editor and save your changes. The backend automatically checks file modification time and reloads the prompt on the **very next message**.

### Option 2 — Edit or Switch Presets in the Web UI
Click the **Settings (gear icon)** → **Assistant Role & Prompt File**:
- Select a built-in preset from `prompts/examples/` and click **Load Preset**:
  - `default_assistant.txt` — Friendly Tamil female assistant
  - `hospital_receptionist.txt` — Polite Tamil hospital receptionist (`நலம் மருத்துவமனை`: greets patients, asks department/name/time, shares timings, refuses diagnosis, escalates emergencies to 108)
  - `customer_support.txt` — Calm Tamil customer support executive
  - `tamil_tutor.txt` — Patient Tamil language coach
- Or edit the prompt directly in the text box and click **Save Prompt File** (persisted directly to `prompts/system_prompt.txt`).

> **Tip for Best Tamil Voice Quality:** Keep the `# Voice & Script Rules` section in your prompt so Gemma 4 E2B responds strictly in Tamil Unicode script without English letters, emojis, or markdown symbols.

---

## 9. Environment Configuration (`.env`)

Copy `.env.example` to `.env` and adjust as needed:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `APP_HOST` | `127.0.0.1` | FastAPI bind host (`0.0.0.0` only when `ENABLE_LAN_ACCESS=true`) |
| `APP_PORT` | `8000` | FastAPI HTTP port (LAN HTTPS mode uses `LAN_HTTPS_PORT=8443`) |
| `ENABLE_LAN_ACCESS` | `false` | Explicitly enable LAN CORS/binding |
| `MODEL_CACHE_DIR` | `./models_cache` | Directory where pinned models are cached locally |
| `SYSTEM_PROMPT_FILE` | `./prompts/system_prompt.txt` | Path to hot-reloaded LLM behavior prompt file |
| `LOW_MEMORY_MODE` | `false` | Sequential inference + auto-unload STT/TTS after each turn (for 4 GB RAM PCs) |
| `ORT_NUM_THREADS` | `4` | ONNX Runtime CPU threads |
| `STT_QUANTIZATION` | `int8` | IndicConformer precision (`int8` recommended for CPU) |
| `LLAMA_CPP_BASE_URL` | `http://127.0.0.1:8080` | Local `llama-server` URL (strictly restricted to localhost) |
| `LLAMA_CPP_MODEL` | `gemma4:e2b` | Model alias served by `llama-server` |
| `LLM_TEMPERATURE` | `0.6` | Default generation temperature |
| `LLM_MAX_TOKENS` | `160` | Max output tokens per spoken turn (keeps voice replies concise) |
| `LLM_CONTEXT_LENGTH` | `2048` | `llama-server` context window (`-c`) |
| `TTS_SAMPLE_RATE` | `24000` | Output sample rate for `sherpa-onnx-vits-rasa-13` |
| `TTS_SPEAKER_ID` | `18` | Rasa-13 speaker ID (`18` = `TAM_F` native Tamil female) |
| `TTS_EMOTION_ID` | `4` | Default Rasa-13 style (`4`=CONV, `0`=ALEXA, `8`=HAPPY, `3`=BOOK, `10`=NEWS) |
| `LOG_CONVERSATION_TEXT` | `false` | Privacy safeguard: disables logging user/AI transcripts |

---

## 10. Low-End Hardware & 4 GB RAM Optimization Guide

Holding Gemma 4 E2B `Q4_0` (~4.0 GB RSS) together with resident STT and TTS exceeds 4 GB RAM. To run smoothly on a **4 GB RAM computer**:

1. **Enable Low-Memory Mode:** Toggle **Low-Memory Mode** in Settings (or set `LOW_MEMORY_MODE=true` in `.env`). This enforces strictly sequential processing (never running LLM + TTS concurrently) and automatically unloads STT & TTS ONNX sessions after every turn.
2. **Use a Smaller Gemma 4 E2B Quantization:** Download a smaller quantization from `unsloth/gemma-4-E2B-it-GGUF` (such as `gemma-4-E2B-it-Q3_K_S.gguf` ~2.45 GB or `gemma-4-E2B-it-UD-IQ2_M.gguf` ~2.29 GB) into `models_cache/gemma-4-E2B-it-GGUF/` (removing the larger `Q4_0` file) and start `llama-server` with `-c 1024 -np 1`.
3. **Keep Single-Slot Enabled:** Always launch `llama-server` with `-np 1` so KV cache is allocated for 1 user instead of 4.
4. **Use Local ONNX Streaming TTS (Default):** Avoids loading the 123 MB TTS model inside the browser tab, keeping browser RAM under ~150 MB.
5. **Free RAM Anytime:** Click **Unload ONNX Models & Free RAM** in Settings.

---

## 11. API Reference

| Method / Protocol | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend health, local-only status, `llama-server` health, live RSS memory |
| `GET` | `/api/models/status` | Download/load status, sizes, licenses, and runtime details for all 4 models |
| `POST` | `/api/models/{model_id}/load` | Download/load/retry (`silero_vad`, `indicconformer_stt`, `rasa_tts`, `gemma_llm`) |
| `POST` | `/api/models/unload-all` | Unload STT & TTS ONNX sessions and reclaim RAM |
| `POST` | `/api/stt/transcribe` | Multipart audio upload → validated 16 kHz PCM → IndicConformer INT8 Tamil text |
| `POST` | `/api/tts/generate` | JSON `{text, speaker_id?, emotion_id?}` → 24 kHz Tamil Female WAV audio |
| `POST` | `/api/chat` | JSON `{message, history, stream?}` → Gemma 4 E2B reply (SSE stream or JSON) |
| `GET` | `/api/prompt` | Read active `prompts/system_prompt.txt` and list presets |
| `PUT` | `/api/prompt` | Save updated content to `prompts/system_prompt.txt` (hot-reloaded immediately) |
| `POST` | `/api/prompt/preset/{preset_id}` | Apply a built-in preset from `prompts/examples/` |
| `WS` | `/ws/conversation` | Bidirectional voice/text turns, live token deltas, real-time `tts_chunk` streaming, & instant `cancel` |

---

## 12. Running Automated Tests

Ensure `llama-server` is running on `127.0.0.1:8080` for live LLM & E2E tests (LLM tests skip cleanly if `llama-server` is stopped):

```bash
# 1. Full Python backend + real 4-model end-to-end tests (15 tests)
PYTHONPATH=backend:. backend/.venv/bin/pytest -v tests/

# 2. Frontend TypeScript + Vitest unit tests (5 tests)
npm --prefix frontend run test

# 3. Verify clean production frontend build
npm --prefix frontend run build
```

---

## 13. Troubleshooting

| Issue | Cause & Solution |
| :--- | :--- |
| **Microphone permission blocked on LAN IP** | Browsers require HTTPS for `getUserMedia` on non-localhost IPs. Start with `./scripts/start_linux.sh lan` and open `https://<IP>:8443`. |
| **Another device on Wi-Fi cannot connect to `:8443`** | Open TCP port `8443` in the host firewall (`sudo ufw allow 8443/tcp` on Linux; allow port `8443` in Windows Defender Firewall) and ensure both devices are on the same LAN/subnet (not Guest Wi-Fi with AP isolation). |
| **`npm install` fails on `onnxruntime-node` CUDA download** | Always install with `npm --prefix frontend install --onnxruntime-node-install-cuda=skip` (already configured in `frontend/.npmrc`). |
| **Gemma 4 E2B shows `Error` in Settings** | `llama-server` is not running on `127.0.0.1:8080` or the GGUF file is missing in `models_cache/gemma-4-E2B-it-GGUF/`. Start `llama-server` via `./scripts/start_linux.sh` or check the manual command in Section 7. |
| **No audio playback on mobile browser** | Tap the microphone or Send button once (required by mobile browser autoplay policy to unlock audio), and verify your phone isn't on silent mode. |
| **Slow TTS or browser freeze on low-end device** | Keep **TTS Execution Location** set to **Local ONNX Streaming (Default)** in Settings so synthesis runs on the host CPU instead of mobile WASM. |
| **Out of memory on 4 GB RAM laptop** | Enable **Low-Memory Mode** in Settings and use a `Q3_K_S` / `UD-IQ2_M` Gemma 4 E2B GGUF quantization with `-c 1024 -np 1`. |
