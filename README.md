# Tamil Voice AI — Automated Hospital Appointment Booking Assistant

A 100% **local-first, CPU-friendly Tamil & Casual Tanglish AI Voice Receptionist** built to **automate hospital appointment booking** end-to-end over voice calls — with zero GPU or cloud AI API required.

It answers incoming **Web Browser calls (Desktop/Mobile LAN HTTPS)** and optional **Cellular SIM / SIP phone calls (Bluetooth HFP / WebSocket)** concurrently, guides callers naturally in spoken Tamil & Tanglish, validates real-time doctor & hospital timings, and executes verified **book, lookup, reschedule, cancel, and revoke** operations against **n8n + MongoDB**.

Powered by **Silero VAD v5** (ONNX), **`shrirajh/parakeet-tamil-kili`** (INT8 ONNX STT), a **<2 ms Local NLP State Processor (`states_config.json`)**, switchable local **`llama.cpp` LLMs** (**Gemma 4 E2B** or **Qwen 3.5 2B**), and **`gnumanth/ninada`** (v5.1.2 24 kHz ONNX TTS).

---

## Table of Contents

1. [What It Automates](#1-what-it-automates)
2. [System Flow & Architecture](#2-system-flow--architecture)
3. [Key Features](#3-key-features)
4. [Local AI Models & Hardware Requirements](#4-local-ai-models--hardware-requirements)
5. [Quick Start — Setup & Run](#5-quick-start--setup--run)
6. [Hospital Configuration: Prompt, States, Doctors & Ledger UI](#6-hospital-configuration-prompt-states-doctors--ledger-ui)
7. [n8n + MongoDB Appointment Middleware & JWT Security](#7-n8n--mongodb-appointment-middleware--jwt-security)
8. [Cellular SIM / Bluetooth HFP Call Support](#8-cellular-sim--bluetooth-hfp-call-support)
9. [Environment Configuration (`.env`)](#9-environment-configuration-env)
10. [Project Structure](#10-project-structure)
11. [API Reference](#11-api-reference)
12. [Automated Tests & Troubleshooting](#12-automated-tests--troubleshooting)

---

## 1. What It Automates

Designed around the dedicated **`RECEPTIONIST`** persona, the assistant automates the full hospital front-desk phone workflow:

| Workflow | Automated Behavior |
| :--- | :--- |
| **New Appointment Booking** | Collects and verifies 5 required details — **Patient Name**, **Age**, **Health Issue / Department**, **Appointment Date** (today up to +2 days), and **10-digit Phone Number** — for self or third-party/guardian callers (`அம்மா`, `அப்பா`, `மனைவி`, `குழந்தை`, etc.) without confusing the caller with the patient. |
| **Doctor Directory & Smart Switching** | Answers questions about available specialist departments and consultation hours across the configured doctor roster (`states_config.json`), handles multi-doctor requests, respects doctor negations/switches (`"வேற doctor"`, `"<doctor> வேண்டாம்"`), and avoids looping back to rejected or expired doctors. |
| **Real-Time Timing Enforcement** | Checks live hospital OPD hours (`8:00 AM - 9:00 PM`) and per-doctor consultation timings (`9:00 AM - 5:00 PM`, customizable per doctor). When a doctor's hours have ended today, offers open-today alternatives (if any) or next-day booking and 24-hour emergency guidance. |
| **Duplicate Same-Day Guard** | Cross-checks MongoDB before creating a booking on the same phone number & date, asking whether to **update** the existing appointment or add an **additional** booking. |
| **Reschedule, Cancel & Revoke** | Validates the caller's 10-digit registered phone via `check_appointment` first; offers rescheduling before cancelling; supports restoring previously cancelled appointments via `revoke_cancellation`. |
| **Hospital Safety & Scope Guardrails** | Immediately directs urgent symptoms (`chest pain`, `breathing trouble`, `accident`) to the **emergency ward / 108 ambulance**, politely refuses medicine/prescription advice, handles mid-call corrections & interruptions gracefully, and deflects off-topic queries (`OUT_OF_SCOPE`) back to appointment booking. |

---

## 2. System Flow & Architecture

```mermaid
flowchart LR
    subgraph Inputs["Voice Call Channels (Concurrent)"]
        WEB["Web Browser (LAN HTTPS)\nFull-Duplex Binary WebSocket (/ws/conversation) + Silero VAD"]
        CELL["Cellular SIM / SIP Gateway\nBluetooth HFP or WebSocket (/ws/cellular)"]
    end

    subgraph Core["Local Hospital Voice AI Engine (100% On-Device CPU)"]
        STT["Parakeet Tamil Kili\nINT8 ONNX STT + Clarity Gate"]
        NLP["Local NLP State Processor (<2 ms)\nstates_config.json + Session JSON"]
        LLM["Local llama-server (127.0.0.1:8080)\nGemma 4 E2B / Qwen 3.5 2B (Focused Context)"]
        TTS["Ninada v5.1.2 (24 kHz ONNX)\nTanglish Normalizer + Studio Voice"]
    end

    TOOLS["Receptionist Tools (tools_config.json)\nHS256 JWT → n8n Webhooks + MongoDB"]
    LEDGER["Admin State & Doctor Ledger UI\n/login → /ledger (Hot-Reloads states_config.json)"]

    WEB <-->|"16 kHz Mic / 24 kHz Voice"| STT
    CELL <-->|"Digital HFP / PCM Stream"| STT
    STT --> NLP
    NLP <-->|"Active State Context Only"| LLM
    NLP -->|"Verified Tool Actions"| TOOLS
    LLM <-->|"Scoped Tool Calls"| TOOLS
    NLP -->|"Instant Template Reply"| TTS
    LLM --> TTS
    TTS -->|"24 kHz Audio Reply"| WEB
    TTS -->|"24 kHz Audio Reply"| CELL
    LEDGER -.->|"Live Updates"| NLP
```

---

## 3. Key Features

- **Natural Spoken Tamil & Casual Tanglish Understanding:**
  - Pure-ONNX `shrirajh/parakeet-tamil-kili` INT8 STT recognizes colloquial Tamil, English, and Tanglish speech, initialed names (`V. பானு`), Tamil/English phone digits, and relative dates (`இன்னிக்கி`, `நாளைக்கு`, `நாளை மறுநாள்`, `2 days after`, `2 நாள் கழிச்சு`, `ஒரு நாள் கழிச்சு`).
- **Fast Local NLP State Processor (`<2 ms` on CPU):**
  - Runs between STT and LLM using `states_config.json` + Pydantic schemas + NumPy character n-gram TF-IDF scoring.
  - Handles mid-sentence self-corrections (`"reschedule ..., sorry cancel ..."`), negations (`"அருண் பிரசாத் வேண்டாம்"`), doctor switching, and past-vs-present cues without wasting 4–8 seconds per turn on an extra LLM NLU call.
- **Persistent Per-Call Session Memory (`logs/sessions/<session_id>.json`):**
  - Tracks collected slots, third-party relations, verified state, and `excluded_doctors` across turns so the receptionist never re-asks filled details, never overwrites age/party slots on noisy turns, and never loops back into a rejected doctor.
- **Full-Duplex Web Voice UI + Instant Barge-In:**
  - Phone-call-style responsive interface over a single Binary WebSocket (`/ws/conversation` — 16 kHz int16 mic PCM upstream, 24 kHz int16 Ninada TTS PCM downstream, zero `aiortc`/FFmpeg/UDP overhead).
  - Auto-greets when the mic turns on, supports instant barge-in interruption, prompts gently on silence (`USER_RESPONSE_WAIT_SECONDS`), and resets cleanly when the call ends.
- **Built-in Hospital State & Doctor Ledger UI (`/login` → `/ledger`):**
  - Password-protected admin UI (PBKDF2-HMAC-SHA256) to manage the hospital doctor roster (availability toggle, consultation hours, aliases, specialty keywords), OPD timings, and conversation states in `states_config.json` with immediate hot-reload.
- **Real-Time 24 kHz Tamil/Tanglish TTS (`gnumanth/ninada` v5.1.2 ONNX):**
  - Configurable speaker (`TTS_SPEAKER_ID`: `0` Female / `1` Male), quality tier (`TTS_EMOTION_ID`: `1` Studio HiFi-GAN v1 / `0` Fast Mobile iSTFTNet), and speaking speed (`TTS_VOICE_SPEED`), with curated Tanglish pronunciation and Tamil/English phone digit readback.

---

## 4. Local AI Models & Hardware Requirements

All models are downloaded once into `./models_cache` and run completely offline afterward:

| Stage | Model | Runtime | Approx. Size |
| :--- | :--- | :--- | :--- |
| **VAD** | `onnx-community/silero-vad` (Silero VAD v5) | Browser WASM + Backend ONNX Runtime CPU | ~2.2 MB |
| **STT** | `shrirajh/parakeet-tamil-kili` (INT8) | Pure ONNX Runtime CPU + NumPy TDT | ~919 MB |
| **LLM (`.env` Default)** | `ggml-org/gemma-4-E2B-it-GGUF` (`gemma4:e2b`, `Q4_0`) | Local `llama-server` (`127.0.0.1:8080`) | ~2.84 GB |
| **LLM (Lightweight Alt)** | `unsloth/Qwen3.5-2B-GGUF` (`qwen3.5:2b`, `Q4_K_M`) | Local `llama-server` (`127.0.0.1:8080`) | ~1.22 GB |
| **TTS** | `gnumanth/ninada` (v5.1.2 24 kHz) | Pure ONNX Runtime CPU (Studio HiFi-GAN / Mobile iSTFTNet) | ~155 MB |

### Prerequisites
- **Hardware:** 8 GB+ RAM & 4-core CPU recommended (4 GB RAM supported using `LOW_MEMORY_MODE=true` + `LLM_MODEL=qwen3.5:2b` + `TTS_EMOTION_ID=0`). No GPU required.
- **Software:** **Python 3.11/3.12**, **Node.js 20+ (LTS)**, **`llama.cpp` (`llama-server`)** placed in `runtime/llama.cpp/` (or on `PATH`), and **OpenSSL** (for LAN HTTPS certs).
- **Optional (for Cellular SIM calls):** Bluetooth 5.x adapter (e.g., TP-Link UB500) + PipeWire/WirePlumber on Linux for `bluetooth_hfp` digital call audio.

---

## 5. Quick Start — Setup & Run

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

This creates `.env` (from `.env.example`), sets up `backend/.venv`, installs frontend packages, and downloads VAD, STT, TTS, and the active `LLM_MODEL` into `./models_cache/`.

### Step 3: Start the Hospital Voice AI

| Mode | Command | URL to Open | Best For |
| :--- | :--- | :--- | :--- |
| **LAN HTTPS (Recommended)** | `./scripts/start_linux.sh lan` | `https://<YOUR-LAN-IP>:8443` | Phone browsers, hospital LAN reception desks, and cellular gateway (auto-generates TLS certs in `./certs/`) |
| **Local Dev** | `./scripts/start_linux.sh` | `http://localhost:5173` | Frontend/backend development with Vite HMR |
| **Local Prod** | `./scripts/start_linux.sh prod` | `http://127.0.0.1:8000` | Single-server local build on localhost |
| **Windows** | `scripts\start_windows.bat` | `http://localhost:5173` | Local Windows usage |

> **First time opening LAN HTTPS (`https://<IP>:8443`):** Accept the local self-signed certificate warning once (**Advanced → Proceed**), then allow microphone access. Ensure TCP port `8443` is open in your firewall (`sudo ufw allow 8443/tcp`).
>
> **Security:** `llama-server` always binds strictly to `127.0.0.1:8080` and is never exposed to the LAN.

#### Running Services Manually (Optional — 3 Terminals)
```bash
# Terminal 1 — Local LLM (matches LLM_MODEL in .env; example for gemma4:e2b)
LD_LIBRARY_PATH=./runtime/llama.cpp ./runtime/llama.cpp/llama-server \
  -m ./models_cache/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_0.gguf \
  --alias gemma4:e2b --host 127.0.0.1 --port 8080 -c 2048 -np 1 --threads 4 --jinja

# Terminal 2 — FastAPI Backend (Full-Duplex Binary WebSocket + Ledger + Cellular Gateway)
PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 3 — Vite Frontend
npm --prefix frontend run dev
```

---

## 6. Hospital Configuration: Prompt, States, Doctors & Ledger UI

Everything controlling the hospital receptionist is hot-reloaded from disk — edits apply immediately on the next turn without restarting the server:

- **Hospital Name & Voice Identity (`.env`):**
  - Set `AI_TITLE` (e.g. `"Ragul Multi Speciality Hospital"`) and `AI_NAME` (e.g. `"ஜார்விஸ்"`).
- **Receptionist Role & Guardrails ([`prompts/system_prompt.txt`](prompts/system_prompt.txt)):**
  - Contains `[COMMON]` Tamil/Tanglish voice rules and `[PERSONA: RECEPTIONIST]` behavior & strict scope guardrails (`{ai_title}` interpolated dynamically).
  - Reference preset available at [`prompts/examples/hospital_receptionist.txt`](prompts/examples/hospital_receptionist.txt).
- **States, Templates & Doctor Roster ([`states_config.json`](states_config.json)):**
  - Defines hospital OPD hours (`hospital_timing`), all specialist doctors (`name`, `department`, `available`, `available_timing`, `aliases`, `specialty_keywords`), and all conversation states (booking slots, verification, doctor directory, switch doctor, timing checks, reschedule/cancel/revoke, `OUT_OF_SCOPE`, etc.).
- **State & Doctor Ledger Admin UI (`/login` → `/ledger`):**
  1. Set an encrypted PBKDF2-HMAC-SHA256 admin password in `.env`:
     ```bash
     python3 scripts/set_ledger_password.py --write-env
     ```
  2. Open `https://<YOUR-LAN-IP>:8443/login` (or `http://localhost:5173/login`) to sign in and edit doctors, live availability toggles, consultation hours, and state templates visually via `/ledger`.

---

## 7. n8n + MongoDB Appointment Middleware & JWT Security

The `RECEPTIONIST` persona's 5 appointment tools are defined in [`tools_config.json`](tools_config.json) and wired to [`n8n_api/ai-middleware.json`](n8n_api/ai-middleware.json):

- `book_appointment` → `BOOKING_API_URL`
- `check_appointment` → `CHECK_APPOINTMENT_API_URL`
- `reschedule_appointment` → `RESCHEDULE_APPOINTMENT_API_URL`
- `cancel_appointment` → `CANCEL_APPOINTMENT_API_URL`
- `revoke_cancellation` → `REVOKE_CANCELLATION_API_URL`

### Setup Steps
1. Start n8n locally (`http://127.0.0.1:5678`) and import [`n8n_api/ai-middleware.json`](n8n_api/ai-middleware.json).
2. Configure your MongoDB credential on the workflow's MongoDB nodes and **Activate/Publish** the workflow.
3. Configure authenticated HS256 JWT tool calls (body-bound short-lived tokens):
   ```bash
   # Generate a 256-bit shared secret + signed JWT:
   python3 scripts/generate_tool_token.py --new-secret --expires-in 24h
   ```
   Put the shared secret in both `.env` (`TOOL_API_SECRET`) and your n8n environment (`TOOL_API_SECRET`). When `TOOL_API_TOKEN` is left empty and `TOOL_API_SECRET` is set, the backend automatically mints a fresh body-bound JWT per webhook request.

---

## 8. Cellular SIM / Bluetooth HFP Call Support

To answer live hospital phone line / SIM calls alongside web calls:

1. Enable cellular support in `.env`:
   ```env
   ENABLE_CELLULAR_CALLS=true
   CELLULAR_AUDIO_BRIDGE=bluetooth_hfp   # or app_ws for WebSocket PCM audio bridge
   ```
2. Start the backend in LAN HTTPS mode (`./scripts/start_linux.sh lan`).
3. Pair the Android phone with the host PC with **Phone calls (HFP)** enabled (helper agent: `scripts/bt_auto_agent.py`), then verify bridge readiness:
   ```bash
   curl -sk https://127.0.0.1:8443/api/cellular/bluetooth/status
   ```
   Look for `"ready_for_calls": true` and `"hfp_audio_ready": true`.
4. Connect your cellular/SIP gateway client to `wss://<YOUR-LAN-IP>:8443/ws/cellular`. Set `ENABLE_CELLULAR_CALLS=false` anytime to run in web-only mode.

---

## 9. Environment Configuration (`.env`)

Copy [`.env.example`](.env.example) to `.env` and customize as needed:

| Variable | Default (`.env.example`) | Description |
| :--- | :--- | :--- |
| `AI_TITLE` | `Ragul Multi Speciality Hospital` | Hospital title shown in the Web UI header and `{ai_title}` prompts |
| `AI_NAME` | `ஜார்விஸ்` | Spoken personal name of the AI receptionist (hot-reloaded) |
| `PERSONA` | `RECEPTIONIST` | Active persona (`RECEPTIONIST`) |
| `LLM_MODEL` | `gemma4:e2b` | Local LLM preset (`gemma4:e2b`, `qwen3.5:2b`) or HF GGUF (`org/repo[:file_or_quant]`) |
| `SYSTEM_PROMPT_FILE` | `./prompts/system_prompt.txt` | Receptionist prompt file (hot-reloaded) |
| `STATES_CONFIG_FILE` | `./states_config.json` | Hospital states, doctor roster, NLP keywords & templates (hot-reloaded) |
| `TOOLS_CONFIG_FILE` | `./tools_config.json` | Appointment tool schemas & n8n webhook mapping (hot-reloaded) |
| `NLP_STATE_PROCESSOR_ENABLED` | `true` | Enable the <2 ms local NLP State Processor between STT and LLM |
| `NLP_DIRECT_TOOL_EXECUTION` | `true` | Execute verified appointment tools directly once slots are confirmed |
| `APP_HOST` / `APP_PORT` | `127.0.0.1` / `8000` | Backend bind host/port (`start_linux.sh lan` serves HTTPS on `0.0.0.0:8443`) |
| `LLAMA_CPP_BASE_URL` | `http://127.0.0.1:8080` | Local `llama-server` URL (loopback only) |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `0.15` / `140` | Decoding temperature & max spoken reply tokens |
| `LLM_CONTEXT_LENGTH` / `LLM_MAX_HISTORY_TURNS` | `2048` / `10` | Context window (`-c`) & retained chat turns |
| `LOW_MEMORY_MODE` | `false` | Sequential inference + unload STT/TTS after each turn (for 4 GB RAM PCs) |
| `ORT_NUM_THREADS` / `STT_QUANTIZATION` | `4` / `int8` | ONNX Runtime CPU threads & Parakeet STT precision |
| `TTS_SPEAKER_ID` | `1` | Ninada voice (`0` = Female, `1` = Male) |
| `TTS_EMOTION_ID` | `1` | Ninada quality (`1` = Studio HiFi-GAN v1, `0` = Fast Mobile iSTFTNet) |
| `TTS_VOICE_SPEED` | `0.95` | Speaking speed (`1.0` normal, `<1.0` slower/clearer, `>1.0` faster) |
| `USER_RESPONSE_WAIT_SECONDS` | `5` | Seconds of silence before AI politely prompts the caller (`0` disables) |
| `BOOKING_API_URL` *(+ Check/Reschedule/Cancel/Revoke)* | `http://127.0.0.1:5678/webhook/...` | n8n webhook `POST` endpoints for hospital appointment actions |
| `TOOL_API_SECRET` / `TOOL_API_TOKEN` | `""` | HS256 signing secret (or static JWT) for authenticating AI → n8n requests |
| `LEDGER_PASSWORD_HASH` | `""` | PBKDF2-HMAC-SHA256 hash protecting `/login` → `/ledger` |
| `ENABLE_CELLULAR_CALLS` | `true` | `true` = handle Web + Cellular/SIP calls; `false` = Web calls only |
| `CELLULAR_AUDIO_BRIDGE` | `bluetooth_hfp` | `bluetooth_hfp` (digital PC Bluetooth HFP) or `app_ws` (WebSocket PCM) |
| `LOG_CONVERSATION_TEXT` | `true` | Write per-turn pipeline diagnostics to `logs/conversations.jsonl` |

---

## 10. Project Structure

```text
tamil-voice-ai/
├── .env.example                    # Configuration template (copy to .env)
├── states_config.json              # RECEPTIONIST conversation states, 19-doctor roster, timings & templates
├── tools_config.json               # 5 hospital appointment tool schemas & n8n endpoint permissions
├── prompts/
│   ├── system_prompt.txt           # Hot-reloaded RECEPTIONIST prompt & strict scope guardrails
│   └── examples/
│       └── hospital_receptionist.txt  # Standalone hospital receptionist prompt preset
├── n8n_api/
│   └── ai-middleware.json          # n8n + MongoDB workflow (book/check/reschedule/cancel/revoke + JWT verify)
├── backend/
│   ├── requirements.txt            # FastAPI, websockets, onnxruntime, numpy, scipy, httpx
│   └── app/
│       ├── main.py                 # FastAPI entrypoint, SPA routes (/, /login, /ledger) & static assets
│       ├── config/                 # Settings, PromptManager, PersonaToolsRegistry, StateConfig
│       ├── models/                 # Model registry (Gemma/Qwen/Parakeet/Ninada/VAD) & downloader
│       ├── services/               # STT, TTS, Tamil normalizer, NLP state processor, conversation memory,
│       │                           # session store, booking tools, JWT/ledger auth, LLM, WS & Bluetooth HFP
│       └── api/                    # REST (/api/*), Ledger (/api/ledger/*), WS (/ws/conversation, /ws/cellular)
├── frontend/                       # React + TypeScript + Vite Web UI (HomePage, LoginPage, LedgerPage)
├── scripts/                        # setup/start scripts, bt_auto_agent.py, generate_tool_token.py, set_ledger_password.py
├── tests/                          # Automated backend & frontend unit, replay & integration test suites
├── runtime/llama.cpp/              # Local llama-server binary (ignored by git)
├── models_cache/                   # Downloaded ONNX & GGUF models (ignored by git)
└── logs/                           # Per-session JSON records (logs/sessions/) & JSONL turn logs
```

---

## 11. API Reference

| Protocol | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health status, `ai_title`, `persona`, `llm_model`, `permitted_tools`, `llama-server` & RAM |
| `GET` | `/api/personas`, `/api/states` | Inspect active `RECEPTIONIST` configuration, doctors, states & tool permissions |
| `GET` / `PUT` / `POST` | `/api/prompt`, `/api/prompt/preset/{preset_id}` | Read, update, or apply preset to `prompts/system_prompt.txt` (hot-reloaded) |
| `POST` / `GET` / `PUT` | `/api/ledger/login`, `/api/ledger/session`, `/api/ledger/logout`, `/api/ledger/config` | Authenticated State & Doctor Ledger API for editing `states_config.json` |
| `GET` / `POST` | `/api/models/status`, `/api/models/{id}/load`, `/api/models/{id}/unload`, `/api/models/unload-all` | Inspect, load, or unload local AI models |
| `POST` | `/api/stt/transcribe`, `/api/tts/generate`, `/api/chat` | Direct STT, 24 kHz TTS, and local LLM endpoints |
| `WS` | `/ws/conversation` | Full-duplex Binary WebSocket (16 kHz int16 mic PCM upstream, 24 kHz int16 TTS PCM downstream + JSON events) |
| `GET` / `DELETE` | `/api/ws/status`, `/api/ws/replay/{session_id}/{turn_id}`, `/api/ws/sessions/{session_id}` | Active WebSocket voice session diagnostics, 24 kHz WAV reply replay, and session teardown |
| `GET` / `POST` | `/api/cellular/status`, `/api/cellular/bluetooth/status`, `/api/cellular/bluetooth/discoverable` | Cellular toggle state, Bluetooth HFP adapter & PipeWire readiness |
| `WS` / `POST` | `/ws/cellular`, `/api/cellular/hangup/{call_id}` | Real-time cellular/SIP call signaling, PCM audio bridge, and remote hangup |

---

## 12. Automated Tests & Troubleshooting

### Running Automated Tests
```bash
# Backend unit, replay & integration tests (Doctor states, NLP processor, Booking tools, Ledger auth, STT/TTS, WS, Cellular)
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
| **Cannot sign in to `/ledger`** | Run `python3 scripts/set_ledger_password.py --write-env` to generate `LEDGER_PASSWORD_HASH` in `.env`. |
| **n8n appointment tools fail or return 401** | Confirm n8n is running, [`n8n_api/ai-middleware.json`](n8n_api/ai-middleware.json) is **Active**, MongoDB credentials are configured, and `TOOL_API_SECRET` matches in both `.env` and n8n. |
| **LLM switch in `.env` not active** | Restart the server (`./scripts/start_linux.sh lan`) so `llama-server` downloads/loads the new `LLM_MODEL`. |
| **Caller hears no audio on SIM call** | Verify `CELLULAR_AUDIO_BRIDGE=bluetooth_hfp`, phone is paired with **Phone calls** enabled, and `GET /api/cellular/bluetooth/status` returns `"ready_for_calls": true`. |
| **Low RAM (4 GB PC)** | Set `LOW_MEMORY_MODE=true`, `LLM_MODEL=qwen3.5:2b`, and `TTS_EMOTION_ID=0` (Mobile iSTFTNet) in `.env`. |
