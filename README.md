# Tamil Voice AI — Local-First Conversational Voice & Cellular Assistant

A lightweight, privacy-first **Tamil & Casual Tanglish Voice AI** that runs **100% locally on CPU** (no GPU or cloud AI API required). It handles **Web Browser calls (Desktop/Mobile LAN HTTPS)** and **live Cellular SIM / SIP Trunk phone calls** concurrently through a single local backend.

Powered by **Silero VAD v5** (ONNX), **`shrirajh/parakeet-tamil-kili`** (INT8 ONNX STT), switchable local **`llama.cpp` LLMs** (**Qwen 3.5 2B** or **Gemma 4 E2B**), **`gnumanth/ninada`** (v5.1.2 24 kHz ONNX TTS), dynamic **Multi-Persona + Tool Calling (`tools_config.json` → n8n/MongoDB)**, and the **`androidsip`** Expo Android Cellular/SIP gateway with **Bluetooth HFP** digital audio routing.

---

## Table of Contents

1. [System Flow & Architecture](#1-system-flow--architecture)
2. [Key Features](#2-key-features)
3. [Local AI Models & Hardware Requirements](#3-local-ai-models--hardware-requirements)
4. [Quick Start — Setup & Run](#4-quick-start--setup--run)
5. [Running Cellular SIM Calls (`androidsip` + Bluetooth HFP)](#5-running-cellular-sim-calls-androidsip--bluetooth-hfp)
6. [Dynamic Personas, Prompts & n8n Tool Calling](#6-dynamic-personas-prompts--n8n-tool-calling)
7. [Environment Configuration (`.env`)](#7-environment-configuration-env)
8. [Project Structure](#8-project-structure)
9. [API Reference](#9-api-reference)
10. [Automated Tests & Troubleshooting](#10-automated-tests--troubleshooting)

---

## 1. System Flow & Architecture

```mermaid
flowchart LR
    subgraph Inputs["Call Channels (Concurrent)"]
        WEB["Web Browser (LAN HTTPS)\nBinary WebSocket (/ws/conversation) + Silero VAD"]
        CELL["Android SIM / SIP App (androidsip)\nBluetooth HFP or WebSocket /ws/cellular"]
    end

    subgraph Core["Local AI Voice Engine (100% On-Device CPU)"]
        STT["Parakeet Tamil Kili\nINT8 ONNX STT + Clarity Gate"]
        NLP["Local NLP State Processor (<2 ms)\nstates_config.json + Session JSON"]
        LLM["Local llama-server (127.0.0.1:8080)\nQwen 3.5 2B / Gemma 4 E2B (Focused Context)"]
        TTS["Ninada v5.1.2 (24 kHz ONNX)\nTanglish Normalizer + Studio Voice"]
    end

    TOOLS["Persona Tools (tools_config.json)\nn8n Webhooks + MongoDB"]

    WEB <-->|"16 kHz Mic / 24 kHz Voice"| STT
    CELL <-->|"Digital HFP / PCM Stream"| STT
    STT --> NLP
    NLP <-->|"Active State Context Only"| LLM
    NLP -->|"Verified Tool Actions"| TOOLS
    LLM <-->|"Dynamic Persona Tools"| TOOLS
    NLP -->|"Instant Template Reply"| TTS
    LLM --> TTS
    TTS -->|"24 kHz Audio Reply"| WEB
    TTS -->|"24 kHz Audio Reply"| CELL
```

---

## 2. Key Features

- **Dual-Channel Voice Calling (Full-Duplex Binary WebSocket + Cellular SIM / SIP):**
  - **Web UI (Phone-Call Style over Binary WebSocket):** Minimal responsive interface featuring your configurable `AI_TITLE`, microphone toggle, and live chat transcript over a single full-duplex Binary WebSocket (`/ws/conversation` — streaming raw 16 kHz int16 mic PCM upstream, atomic 24 kHz int16 Ninada TTS PCM downstream, and JSON control events with zero `aiortc`/FFmpeg/UDP overhead). Auto-greets when the mic turns on, prompts the caller on prolonged silence (`USER_RESPONSE_WAIT_SECONDS`), supports instant barge-in interruption, and auto-mutes & resets cleanly when a conversation wraps up.
  - **Cellular SIM & SIP Gateway (`androidsip/`):** Expo React Native app (100% vanilla JS UI + native Kotlin modules) that answers incoming SIM calls (controlled by an in-app permission switch and `.env` `ENABLE_CELLULAR_CALLS=true/false`), supports an embedded RFC 3261 SIP Trunk (`UDP 5060`), and streams clear two-way caller audio digitally over **Bluetooth HFP** (`CELLULAR_AUDIO_BRIDGE=bluetooth_hfp`) or LAN WebSocket (`app_ws`).
- **Switchable Local LLMs (`LLM_MODEL` in `.env`):**
  - Switch between **`qwen3.5:2b`** (default, ~1.22 GB `Q4_K_M`), **`gemma4:e2b`** (~2.84 GB `Q4_0`), or any custom Hugging Face GGUF spec (`org/repo[:file_or_quant]`) — automatically downloaded into `models_cache/` on startup.
- **Fast Local NLP State Processor (`states_config.json`):**
  - Sits between STT and LLM (`STT → NLP State Processor → LLM → TTS`), classifying Tamil/Tanglish/English utterances, mid-sentence self-corrections, negations, and past-vs-present mentions in **< 2 ms on CPU** using Pydantic schemas + NumPy character n-gram TF-IDF scoring.
  - Decouples persona state definitions out of `prompts/system_prompt.txt` into a dedicated hot-reloaded [`states_config.json`](states_config.json) file so each `PERSONA` can define custom states while sending **only the active state's focused context** to the LLM (eliminating multi-state LLM overload).
- **Dynamic Multi-Persona & Tool Calling:**
  - Switch personas in `.env` (`PERSONA=RECEPTIONIST`, `GENERAL_ASSISTANT`, or `TAMIL_TUTOR`) with lean hot-reloaded roles in [`prompts/system_prompt.txt`](prompts/system_prompt.txt), persona-specific states in [`states_config.json`](states_config.json), and persona-scoped n8n tool permissions in [`tools_config.json`](tools_config.json).
  - `RECEPTIONIST` persona supports full hospital appointment lifecycle via n8n + MongoDB ([`n8n_api/ai-middleware.json`](n8n_api/ai-middleware.json)): **book**, **phone-validated lookup**, **reschedule** (validating dates from today up to +2 days), **cancel** (offering reschedule first), and **revoke cancellation**.
- **Pure-ONNX Verbatim Tamil/Tanglish STT (`parakeet-tamil-kili`):**
  - Runs 0.6B FastConformer-TDT INT8 on CPU ONNX Runtime + NumPy (zero PyTorch/NeMo), recognizing natural Tamil, English, Tanglish, initialed names (`V. பானு`), and formal/colloquial Tamil & English phone numbers.
- **Real-Time 24 kHz TTS (`gnumanth/ninada` v5.1.2 ONNX):**
  - Configurable voice (`TTS_SPEAKER_ID`: `0` Female / `1` Male), quality tier (`TTS_EMOTION_ID`: `0` Fast Mobile iSTFTNet / `1` Studio HiFi-GAN v1), and speed (`TTS_VOICE_SPEED`, default `0.85`), with Tanglish pronunciation polishing and adaptive Tamil/English phone digit readback.
- **Persistent Session Memory & Guardrail:**
  - Saves structured per-call slots to `logs/sessions/<session_id>.json` to prevent repeated questions, guardian-as-patient mix-ups, and hallucinations.

---

## 3. Local AI Models & Hardware Requirements

All models are downloaded once into `./models_cache` and run completely offline afterward:

| Stage | Model | Runtime | Disk Size |
| :--- | :--- | :--- | :--- |
| **VAD** | `onnx-community/silero-vad` (Silero VAD v5) | Browser WASM + Backend ONNX Runtime CPU | ~2.2 MB |
| **STT** | `shrirajh/parakeet-tamil-kili` (INT8) | Pure ONNX Runtime CPU + NumPy TDT | ~919 MB |
| **LLM (Default)** | `ggml-org/gemma-4-E2B-it-GGUF` (`gemma4:e2b`, `Q4_0`) | Local `llama-server` (`127.0.0.1:8080`) | ~1.22 GB |
| **LLM (Alt)** | `unsloth/Qwen3.5-2B-GGUF` (`qwen3.5:2b`, `Q4_K_M`) | Local `llama-server` (`127.0.0.1:8080`) | ~2.84 GB |
| **TTS** | `gnumanth/ninada` (v5.1.2 24 kHz) | Pure ONNX Runtime CPU (Studio HiFi-GAN / Mobile iSTFTNet) | ~155 MB |

### Prerequisites
- **Hardware:** 8 GB+ RAM & 4-core CPU recommended (4 GB RAM supported using `LOW_MEMORY_MODE=true` + `LLM_MODEL=qwen3.5:2b` or smaller quantizations). No GPU required.
- **Software:** **Python 3.11/3.12**, **Node.js 20+ (LTS)**, **`llama.cpp` (`llama-server`)** placed in `runtime/llama.cpp/` (or on `PATH`), and **OpenSSL** (for LAN HTTPS certs).
- **Optional (for Cellular SIM calls):** Android phone with USB debugging + Android SDK (for `androidsip` build) and a PC Bluetooth 5.x adapter (e.g., **TP-Link UB500**) + PipeWire/WirePlumber for `bluetooth_hfp` digital call audio.

---

## 4. Quick Start — Setup & Run

### Step 1: Install `llama.cpp` (`llama-server`)
Download the latest prebuilt release for your OS from [ggml-org/llama.cpp/releases](https://github.com/ggml-org/llama.cpp/releases) and extract it into `runtime/llama.cpp/`:

```bash
mkdir -p runtime/llama.cpp
# Linux x64 example (replace tag with latest release if newer):
curl -L --fail -o runtime/llama.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b12816/llama-b12816-bin-ubuntu-x64.tar.gz
tar -xzf runtime/llama.tar.gz -C runtime/llama.cpp --strip-components=1
rm runtime/llama.tar.gz
```
*(Windows: extract `win-cpu-x64` zip into `runtime\llama.cpp\`. macOS: `brew install llama.cpp`.)*

### Step 2: One-Step Setup (Dependencies + Model Downloads)

**Linux:**
```bash
chmod +x scripts/setup_linux.sh scripts/start_linux.sh
./scripts/setup_linux.sh
```

**Windows (PowerShell / CMD):**
```bat
scripts\setup_windows.bat
```

This creates `.env` (from `.env.example`), sets up `backend/.venv`, installs frontend packages (CPU-only safe), and downloads the pinned VAD, STT, TTS, and active `LLM_MODEL` into `./models_cache/`.

### Step 3: Start / Run the Application

| Mode | Command | URL to Open | Best For |
| :--- | :--- | :--- | :--- |
| **LAN HTTPS (Recommended)** | `./scripts/start_linux.sh lan` | `https://<YOUR-LAN-IP>:8443` | Phone browser, LAN devices, and `androidsip` app (auto-generates TLS certs in `./certs/`) |
| **Local Dev** | `./scripts/start_linux.sh` | `http://localhost:5173` | Frontend/backend development with Vite HMR |
| **Local Prod** | `./scripts/start_linux.sh prod` | `http://127.0.0.1:8000` | Single-server local build on localhost |
| **Windows** | `scripts\start_windows.bat` | `http://localhost:5173` | Local Windows usage |

> **First time opening LAN HTTPS (`https://<IP>:8443`):** Accept the local self-signed certificate warning once (**Advanced → Proceed**), then tap the microphone icon to allow audio. Ensure TCP port `8443` is allowed in your firewall (`sudo ufw allow 8443/tcp`).
>
> **Security:** `llama-server` always remains strictly bound to `127.0.0.1:8080` and is never exposed to the LAN.

#### Running Services Manually (Optional — 3 Terminals)
```bash
# Terminal 1 — Local LLM (matches LLM_MODEL in .env; example for qwen3.5:2b)
LD_LIBRARY_PATH=./runtime/llama.cpp ./runtime/llama.cpp/llama-server \
  -m ./models_cache/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf \
  --alias qwen3.5:2b --host 127.0.0.1 --port 8080 -c 2048 -np 1 --threads 4 \
  --jinja --reasoning off --reasoning-budget 0

# Terminal 2 — FastAPI Backend (Full-Duplex Binary WebSocket + Cellular Gateway)
PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 3 — Vite Frontend
npm --prefix frontend run dev
```

---

## 5. Running Cellular SIM Calls (`androidsip` + Bluetooth HFP)

To let the AI answer incoming mobile SIM calls alongside web calls:

1. **Enable Cellular Support in `.env`:**
   ```env
   ENABLE_CELLULAR_CALLS=true
   CELLULAR_AUDIO_BRIDGE=bluetooth_hfp   # or app_ws for Wi-Fi WebSocket bridge
   ```
2. **Start the Backend in LAN HTTPS Mode:**
   ```bash
   ./scripts/start_linux.sh lan
   ```
3. **Pair Your Android Phone via Bluetooth (for `bluetooth_hfp`):**
   - Pair your Android phone with the host PC (`TamilVoiceAI-BT`) with **Phone calls (HFP)** enabled.
   - Verify the PC Bluetooth HFP audio bridge is ready:
     ```bash
     curl -sk https://127.0.0.1:8443/api/cellular/bluetooth/status
     ```
     Look for `"ready_for_calls": true` and `"hfp_audio_ready": true`.
4. **Build & Run the Android Gateway App (`androidsip/`):**
   Connect your Android phone over USB (with USB debugging enabled) and run:
   ```bash
   cd androidsip
   npm install
   npx expo prebuild --platform android
   npx expo run:android
   ```
5. **Configure Inside the Android App:**
   - Set the Backend URL to `https://<YOUR-LAN-IP>:8443`.
   - Toggle **"Allow App to Handle Incoming Calls"** ON and grant Phone/Audio permissions.
   - Place a call to the phone — the app answers the SIM call, connects to `/ws/cellular`, and routes caller audio digitally through Bluetooth HFP to Tamil Voice AI.

*(Set `ENABLE_CELLULAR_CALLS=false` in `.env` anytime to disable cellular/SIP endpoints while keeping web calls active. See [`androidsip/README.md`](androidsip/README.md) for full details.)*

---

## 6. Dynamic Personas, Prompts & n8n Tool Calling

- **Switch Persona Without Code Changes:** Set `PERSONA` in `.env` to `RECEPTIONIST`, `GENERAL_ASSISTANT`, or `TAMIL_TUTOR` (and customize `AI_TITLE`).
- **Unified Hot-Reloaded Prompt:** Edit [`prompts/system_prompt.txt`](prompts/system_prompt.txt) (`[COMMON]` + `[PERSONA: ...]` sections with `{ai_title}` interpolation). Changes take effect automatically on the next turn.
- **Persona-Specific Tool Permissions:** [`tools_config.json`](tools_config.json) defines which tools and n8n webhooks each persona may invoke. `RECEPTIONIST` gets the 5 appointment tools; `GENERAL_ASSISTANT` and `TAMIL_TUTOR` have `enabled_tools: []`.
- **n8n + MongoDB Middleware Setup:**
  1. Start n8n locally (`http://127.0.0.1:5678`) and import [`n8n_api/ai-middleware.json`](n8n_api/ai-middleware.json).
  2. Configure your MongoDB credential on the workflow's MongoDB nodes and activate the workflow.
  3. Verify the 5 webhook URLs in `.env` (`BOOKING_API_URL`, `CHECK_APPOINTMENT_API_URL`, `RESCHEDULE_APPOINTMENT_API_URL`, `CANCEL_APPOINTMENT_API_URL`, `REVOKE_CANCELLATION_API_URL`).

---

## 7. Environment Configuration (`.env`)

Copy [`.env.example`](.env.example) to `.env` and customize as needed:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AI_TITLE` | `Rahul Multi Speciality Hospital — Voice AI` | Title displayed in the Web UI header and `{ai_title}` greetings |
| `PERSONA` | `RECEPTIONIST` | Active persona (`RECEPTIONIST`, `GENERAL_ASSISTANT`, `TAMIL_TUTOR`) |
| `LLM_MODEL` | `qwen3.5:2b` | Local LLM preset (`qwen3.5:2b`, `gemma4:e2b`) or HF GGUF (`org/repo[:file_or_quant]`) |
| `SYSTEM_PROMPT_FILE` | `./prompts/system_prompt.txt` | Unified lean multi-persona prompt file (hot-reloaded) |
| `STATES_CONFIG_FILE` | `./states_config.json` | Dedicated persona-specific state definitions for the local NLP State Processor (hot-reloaded) |
| `TOOLS_CONFIG_FILE` | `./tools_config.json` | Persona-to-tool mapping & n8n endpoint config (hot-reloaded) |
| `NLP_STATE_PROCESSOR_ENABLED` | `true` | Enable the <2 ms local NLP State Processor between STT and LLM |
| `NLP_DIRECT_TOOL_EXECUTION` | `true` | Execute verified persona tools directly once NLP + session JSON validate all args |
| `APP_HOST` / `APP_PORT` | `127.0.0.1` / `8000` | Backend bind host/port (`start_linux.sh lan` uses `0.0.0.0:8443` HTTPS) |
| `LLAMA_CPP_BASE_URL` | `http://127.0.0.1:8080` | Local `llama-server` URL (loopback only) |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `0.15` / `140` | Decoding temperature & max spoken reply tokens |
| `LLM_CONTEXT_LENGTH` / `LLM_MAX_HISTORY_TURNS` | `2048` / `8` | Context window (`-c`) & retained chat turns |
| `LOW_MEMORY_MODE` | `false` | Sequential inference + unload STT/TTS after each turn (for 4 GB RAM PCs) |
| `ORT_NUM_THREADS` / `STT_QUANTIZATION` | `4` / `int8` | ONNX Runtime CPU threads & Parakeet STT precision |
| `TTS_SPEAKER_ID` | `0` | Ninada voice (`0` = Female, `1` = Male) |
| `TTS_EMOTION_ID` | `1` | Ninada quality (`1` = Studio HiFi-GAN v1, `0` = Fast Mobile iSTFTNet) |
| `TTS_VOICE_SPEED` | `0.85` | Speaking speed (`1.0` normal, `<1.0` slower/clearer, `>1.0` faster) |
| `USER_RESPONSE_WAIT_SECONDS` | `5` | Seconds of silence before AI politely prompts the caller (`0` disables) |
| `ENABLE_CELLULAR_CALLS` | `true` | `true` = handle Web + Cellular/SIP calls; `false` = Web calls only |
| `CELLULAR_AUDIO_BRIDGE` | `bluetooth_hfp` | `bluetooth_hfp` (digital PC Bluetooth HFP) or `app_ws` (Android WebSocket) |
| `CELLULAR_BLUETOOTH_DEVICE` | `""` (auto) | Optional Bluetooth MAC or PipeWire node filter for HFP audio |
| `CELLULAR_SIP_PORT` | `5060` | Local UDP port for `androidsip` embedded SIP Trunk |
| `BOOKING_API_URL` *(+ Check/Reschedule/Cancel/Revoke)* | `http://127.0.0.1:5678/webhook/...` | n8n webhook `POST` endpoints for `RECEPTIONIST` tools |
| `LOG_CONVERSATION_TEXT` | `false` | Set `true` to write diagnostic turn logs to `logs/conversations.jsonl` |

---

## 8. Project Structure

```text
tamil-voice-ai/
├── .env.example                    # Configuration template (copy to .env)
├── states_config.json              # Persona-specific state definitions, NLP keywords & templates
├── tools_config.json               # Persona-specific tool schemas & n8n permissions
├── prompts/
│   ├── system_prompt.txt           # Unified hot-reloaded multi-persona prompt
│   └── examples/                   # Standalone reference persona templates
├── n8n_api/
│   └── ai-middleware.json          # n8n + MongoDB workflow (book/check/reschedule/cancel/revoke)
├── backend/
│   ├── requirements.txt            # FastAPI, websockets, onnxruntime, numpy, scipy, httpx (zero aiortc/FFmpeg)
│   └── app/
│       ├── main.py                 # FastAPI entrypoint, static UI & /models, /ort routes
│       ├── config/                 # Settings, PromptManager, PersonaToolsRegistry, StateConfig
│       ├── models/                 # Model registry (Qwen/Gemma/Parakeet/Ninada/VAD) & downloader
│       ├── services/               # STT, TTS, Tamil normalizer, NLP state processor, LLM, booking tools,
│       │                           # memory, Binary WebSocket voice engine, Cellular & Bluetooth HFP bridge
│       └── api/                    # REST (/api/*), Binary WebSocket (/ws/conversation), Cellular (/ws/cellular)
├── frontend/                       # Minimal responsive React + TypeScript + Vite Web UI (wsClient.ts)
├── androidsip/                     # Expo React Native (JS UI + Kotlin native) SIM/SIP Android app
├── scripts/                        # setup_linux.sh, start_linux.sh, setup_windows.bat, start_windows.bat
├── tests/                          # Backend & frontend automated test suites
├── runtime/llama.cpp/              # Local llama-server binary (ignored by git)
├── models_cache/                   # Downloaded ONNX & GGUF models (ignored by git)
└── logs/                           # Per-session JSON records & optional JSONL logs (ignored by git)
```

---

## 9. API Reference

| Protocol | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health status, active `persona`, `ai_title`, `llm_model`, `permitted_tools`, `llama-server` & RAM |
| `GET` | `/api/personas` | List available personas, state counts, and active tool permissions |
| `GET` | `/api/states` | Inspect active (or `?persona=...`) state definitions loaded from `states_config.json` |
| `GET` / `PUT` | `/api/prompt` | Read or update `prompts/system_prompt.txt` (hot-reloaded) |
| `GET` / `POST` | `/api/models/status`, `/api/models/{id}/load`, `/api/models/unload-all` | Inspect, load, or unload local AI models |
| `POST` | `/api/stt/transcribe`, `/api/tts/generate`, `/api/chat` | Direct STT, 24 kHz TTS, and local LLM endpoints |
| `WS` | `/ws/conversation` | Full-duplex Binary WebSocket (16 kHz int16 mic PCM upstream, 24 kHz int16 TTS PCM downstream + JSON events) |
| `GET` / `DELETE` | `/api/ws/status`, `/api/ws/replay/{session_id}/{turn_id}`, `/api/ws/sessions/{session_id}` | Active WebSocket voice session diagnostics, 24 kHz WAV reply replay, and session teardown |
| `GET` | `/api/cellular/status` | Cellular gateway toggle state (`ENABLE_CELLULAR_CALLS`) & active calls |
| `GET` / `POST` | `/api/cellular/bluetooth/status`, `/api/cellular/bluetooth/discoverable` | Bluetooth HFP adapter, paired phone, & PipeWire virtual sink readiness |
| `WS` / `POST` | `/ws/cellular`, `/api/cellular/hangup/{call_id}` | Real-time cellular/SIP call signaling, PCM audio bridge, and remote hangup |

---

## 10. Automated Tests & Troubleshooting

### Running Automated Tests
```bash
# Backend unit & integration tests (STT, TTS, LLM, NLP States, Personas, Booking tools, Binary WebSocket, Cellular)
PYTHONPATH=backend backend/.venv/bin/pytest -v tests/

# Frontend unit tests & production build check
npm --prefix frontend test -- --run
npm --prefix frontend run build
```

### Common Troubleshooting

| Issue | Fix |
| :--- | :--- |
| **Mic blocked on LAN IP** | Browsers require HTTPS for `getUserMedia` on LAN IPs. Run `./scripts/start_linux.sh lan` and open `https://<IP>:8443`. |
| **Cannot reach `:8443` from phone** | Allow port `8443/tcp` in firewall (`sudo ufw allow 8443/tcp`) and verify phone & PC are on the same Wi-Fi subnet. |
| **LLM switch in `.env` not active** | Restart the server (`./scripts/start_linux.sh lan`) so `llama-server` downloads/loads the new `LLM_MODEL`. |
| **Caller hears no audio on SIM call** | Verify `CELLULAR_AUDIO_BRIDGE=bluetooth_hfp`, phone is paired with **Phone calls** enabled, and `GET /api/cellular/bluetooth/status` returns `"ready_for_calls": true`. |
| **n8n appointment tools fail** | Confirm n8n is running on `127.0.0.1:5678`, [`n8n_api/ai-middleware.json`](n8n_api/ai-middleware.json) is active, and MongoDB credentials are connected. |
| **Low RAM (4 GB PC)** | Set `LOW_MEMORY_MODE=true` and `LLM_MODEL=qwen3.5:2b` in `.env`, and use `TTS_EMOTION_ID=0` (Mobile iSTFTNet). |
