# Hiranyakashipu (ஹிரண்யகசிபு) — Tamil Voice AI

**A 100% Local-First Tamil & Casual Tanglish Conversational Voice Assistant, System Automation Agent, and n8n Workflow Hub — running completely on CPU with zero cloud AI dependencies.**

> **Author:** **H.Ragul**, B.Tech - IT, Cloud Operations Engineer

Powered by **Silero VAD v5** (ONNX), **`shrirajh/parakeet-tamil-kili`** (INT8 ONNX STT), local **`llama.cpp` (`gemma4:e2b` / `qwen3.5:2b`)** with single-pass native function calling, **`gnumanth/ninada`** (v5.1.2 24 kHz ONNX TTS with a 126K-word Tanglish phonetic engine), **Standardized n8n Webhook Automations (v1.0)**, an animated **Holographic HUD Web UI**, and an optional **Android Cellular SIM / Bluetooth HFP** call bridge.

---

## Table of Contents

1. [HUD Interface Preview](#1-hud-interface-preview)
2. [System Architecture](#2-system-architecture)
3. [Key Features](#3-key-features)
4. [Local AI Models & Hardware Requirements](#4-local-ai-models--hardware-requirements)
5. [Quick Start — Setup & Run](#5-quick-start--setup--run)
6. [n8n Automations & `/features` Console](#6-n8n-automations--features-console)
7. [Cellular SIM Calls (`androidsip` + Bluetooth HFP)](#7-cellular-sim-calls-androidsip--bluetooth-hfp)
8. [Environment Configuration (`.env`)](#8-environment-configuration-env)
9. [Project Structure & API Reference](#9-project-structure--api-reference)
10. [Tests & Troubleshooting](#10-tests--troubleshooting)
11. [Author](#11-author)

---

## 1. HUD Interface Preview

### Main Voice HUD (`/`)
A lightweight, golden-orange holographic reactor interface that stays clean and minimal by default, materializing animated projection cards on demand only when the AI has visual data to display (emails, dispatched mail receipts, live CPU/RAM/disk bars, HITL approval requests, terminal output, or drafted letters), plus a slide-over `LOG` transcript drawer.

![Hiranyakashipu Main Page Holographic HUD](docs/images/hud-main.png)

### Features & n8n Webhooks Console (`/features`)
Password-protected management console (`/login` → `/features`, authenticated against `LEDGER_PASSWORD_HASH` in `.env`) to add, modify, test, enable/disable, or delete standardized v1.0 n8n webhooks (Email, WhatsApp, Telegram, or custom workflows) with instant hot-reload.

![AI Features and n8n Webhooks HUD](docs/images/hud-features.png)

---

## 2. System Architecture

```mermaid
flowchart LR
    UI["Holographic HUD (/)\nBinary WebSocket + Silero VAD"] <-->|"16 kHz Mic / 24 kHz Voice"| STT["Parakeet Tamil Kili\nINT8 ONNX STT"]
    CELL["Android SIM / SIP\nBluetooth HFP"] <-->|"Digital Call Audio"| STT
    STT --> LLM["Local llama-server (127.0.0.1:8080)\nGemma 4 E2B — Single-Pass Native Tools"]
    LLM <-->|"Read-Only Telemetry & HITL Shell"| SYS["System Ops\nMetrics + Approval Gate"]
    LLM <-->|"Standard Contract v1.0"| N8N["n8n Workflows\nCheck/Send Email, WhatsApp, Telegram"]
    LLM --> TTS["Ninada v5.1.2 (24 kHz ONNX)\nSingle-Voice Lock + 126K Tanglish Phonetics"]
    TTS --> UI
    TTS --> CELL
```

---

## 3. Key Features

- **Holographic HUD & On-Demand Projections (`/` & `/features`):**
  - Clean, distraction-free golden-orange rotating reactor core with real-time audio reactivity, instant barge-in interruption, and slide-over conversation log.
  - Animated holographic projection cards automatically appear when displaying inbox summaries, sent email receipts, live system telemetry bars, Linux command approvals, terminal outputs, or copyable drafts.
  - Password-protected `/features` dashboard (`/login` → `/features`) to manage n8n webhook integrations without editing code.
- **Full-Duplex Binary WebSocket + Cellular Bridge:**
  - Streams raw 16 kHz int16 microphone PCM upstream and atomic 24 kHz int16 Ninada TTS PCM downstream over `/ws/conversation` (zero `aiortc`/FFmpeg/UDP overhead).
  - Concurrent live cellular SIM & SIP call support via the `androidsip` Expo Android app over **Bluetooth HFP** (`CELLULAR_AUDIO_BRIDGE=bluetooth_hfp`) or LAN WebSocket.
- **Single-Pass Native Tool Calling (`gemma4:e2b`):**
  - Zero NLP routing middleware overhead in General Assistant mode — `gemma4:e2b` streams normal conversational replies straight to TTS while natively invoking tools when needed:
  - **Autonomous Read-Only System Metrics (`get_system_metrics`):** Instantly fetches live date, time, CPU usage, RAM usage, and disk space without confirmation.
  - **Human-in-the-Loop Linux Command Execution (`request_command_execution`):** Proposes exact Linux commands for file/folder ops, hardware checks (`lspci`/`lsusb`), or package installs and waits for explicit voice or UI approval via a deterministic Python HITL gate before executing.
- **Voice-Driven Email Automation (`check_email` & `send_email` via n8n):**
  - **Check Email (`check_email`):** Reads recent/unread Gmail messages autonomously via `POST /webhook/ai-check-email` and projects full details on screen.
  - **Guided 3-Step Send Email (`send_email`):**
    1. Drafts the email (`Subject` + body) and reads it aloud for user confirmation (supporting voice revisions).
    2. Once confirmed, asks for recipient `To` address (with optional `Cc` and `Bcc`).
    3. Normalizes Tamil/Tanglish spoken email addresses (e.g., `"ராகுல் online 4 at gmail dot com"` → `ragulonline4@gmail.com`) and dispatches directly via `POST /webhook/ai-send-email` (protected by a deterministic anti-hallucination recipient guard).
- **Natural Single-Voice Tamil & Tanglish TTS (`gnumanth/ninada` v5.1.2):**
  - Locked to a **single consistent speaker voice** (`force_lang="ta"`) across mixed Tamil/English sentences, email subjects, and drafts — eliminating mid-sentence voice switching.
  - Powered by a **3-tier phonetic engine** ([`tanglish_phonetics.py`](backend/app/services/tanglish_phonetics.py)): 450+ curated Indian-English / Chennai Tanglish words + 126,052-word CMUdict ARPAbet-to-Tamil synthesizer + morphological/rule fallback.
- **Pure-ONNX Verbatim Tamil/Tanglish STT (`shrirajh/parakeet-tamil-kili`):**
  - Runs 0.6B FastConformer-TDT INT8 directly on CPU ONNX Runtime + NumPy (zero PyTorch/NeMo), with custom wake/nickname recognition (`ஹிரண்யகசிபு`, `கசிபு`, `ஹிரண்ய`) and JSONL conversation logging (`LOG_CONVERSATION_TEXT=true`).

---

## 4. Local AI Models & Hardware Requirements

All models download once into `./models_cache/` and run completely offline afterward:

| Stage | Model | Runtime | Disk Size |
| :--- | :--- | :--- | :--- |
| **VAD** | `onnx-community/silero-vad` (Silero VAD v5) | Browser WASM + Backend ONNX Runtime CPU | ~2.2 MB |
| **STT** | `shrirajh/parakeet-tamil-kili` (INT8) | Pure ONNX Runtime CPU + NumPy TDT | ~919 MB |
| **LLM (Default)** | `ggml-org/gemma-4-E2B-it-GGUF` (`gemma4:e2b`, `Q4_0`) | Local `llama-server` (`127.0.0.1:8080`) | ~2.84 GB |
| **LLM (Alt)** | `unsloth/Qwen3.5-2B-GGUF` (`qwen3.5:2b`, `Q4_K_M`) | Local `llama-server` (`127.0.0.1:8080`) | ~1.22 GB |
| **TTS** | `gnumanth/ninada` (v5.1.2 24 kHz) | Pure ONNX Runtime CPU (Studio HiFi-GAN / Mobile iSTFTNet) | ~155 MB |

### Prerequisites
- **Hardware:** 8 GB+ RAM & 4-core CPU recommended (4 GB RAM supported with `LOW_MEMORY_MODE=true` + `LLM_MODEL=qwen3.5:2b`). No GPU required.
- **Software:** Python 3.11/3.12, Node.js 20+ (LTS), `llama.cpp` (`llama-server`) in `runtime/llama.cpp/` (or on `PATH`), OpenSSL (for LAN HTTPS certs), and optional self-hosted **n8n** (`http://127.0.0.1:5678`) for email/messaging automations.

---

## 5. Quick Start — Setup & Run

### Step 1: Install `llama.cpp` (`llama-server`)
Download the latest prebuilt release from [ggml-org/llama.cpp/releases](https://github.com/ggml-org/llama.cpp/releases) and extract it into `runtime/llama.cpp/`:

```bash
mkdir -p runtime/llama.cpp
curl -L --fail -o runtime/llama.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b12816/llama-b12816-bin-ubuntu-x64.tar.gz
tar -xzf runtime/llama.tar.gz -C runtime/llama.cpp --strip-components=1
rm runtime/llama.tar.gz
```

### Step 2: One-Step Setup (Dependencies + Models)

**Linux:**
```bash
chmod +x scripts/setup_linux.sh scripts/start_linux.sh
./scripts/setup_linux.sh
```

**Windows:**
```bat
scripts\setup_windows.bat
```

### Step 3: Set `/features` Console Password (Optional)
```bash
python3 scripts/set_ledger_password.py --write-env
```

### Step 4: Start the Application

| Mode | Command | URL to Open | Best For |
| :--- | :--- | :--- | :--- |
| **LAN HTTPS (Recommended)** | `./scripts/start_linux.sh lan` | `https://<YOUR-LAN-IP>:8443` | Desktop/mobile browsers on LAN & `androidsip` app (auto-generates TLS certs in `./certs/`) |
| **Local Dev** | `./scripts/start_linux.sh` | `http://localhost:5173` | Frontend/backend development with Vite HMR |
| **Local Prod** | `./scripts/start_linux.sh prod` | `http://127.0.0.1:8000` | Single-server local build on localhost |
| **Windows** | `scripts\start_windows.bat` | `http://localhost:5173` | Local Windows usage |

> **Security:** `llama-server` remains strictly bound to `127.0.0.1:8080` and is never exposed to the LAN.

---

## 6. n8n Automations & `/features` Console

The assistant uses **Standard Contract v1.0** JSON payloads so any n8n workflow (Email, WhatsApp, Telegram, Calendar, Slack, or custom APIs) plugs in without backend code changes:

1. Start n8n locally (`http://127.0.0.1:5678`) and import [`n8n_api/email-check-workflow.json`](n8n_api/email-check-workflow.json).
2. Connect your **Gmail OAuth2** credential on `Gmail - Get Messages` and `Gmail - Send Message`, then publish/activate the workflow.
   - `POST /webhook/ai-check-email` — fetches recent/unread inbox emails.
   - `POST /webhook/ai-send-email` — validates and sends emails with `to`, optional `cc`, optional `bcc`, `subject`, and `body`.
3. Open `https://<YOUR-LAN-IP>:8443/features` to add, edit, test, or remove any n8n webhook live in [`tools_config.json`](tools_config.json).

---

## 7. Cellular SIM Calls (`androidsip` + Bluetooth HFP)

To bridge incoming mobile SIM calls to the local AI assistant:
1. Set `ENABLE_CELLULAR_CALLS=true` and `CELLULAR_AUDIO_BRIDGE=bluetooth_hfp` in `.env`, then start `./scripts/start_linux.sh lan`.
2. Pair your Android phone with the host PC (`TamilVoiceAI-BT`) with **Phone calls (HFP)** enabled and verify:
   ```bash
   curl -sk https://127.0.0.1:8443/api/cellular/bluetooth/status
   ```
3. Build and install the Android gateway app (`androidsip/`):
   ```bash
   cd androidsip && npm install && npx expo prebuild --platform android && npx expo run:android
   ```
4. Point the app to `https://<YOUR-LAN-IP>:8443` and toggle **"Allow App to Handle Incoming Calls"** ON.

---

## 8. Environment Configuration (`.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AI_TITLE` / `AI_NAME` | `Tamil Voice AI` / `ஹிரண்யகசிபு` | UI title and spoken assistant name (hot-reloaded) |
| `PERSONA` | `GENERAL_ASSISTANT` | Active assistant persona |
| `LLM_MODEL` | `gemma4:e2b` | Local LLM preset (`gemma4:e2b`, `qwen3.5:2b`) or HF GGUF spec |
| `NLP_STATE_PROCESSOR_ENABLED` | `false` | Disabled in General Assistant mode for clean single-pass native tool calling |
| `SYSTEM_PROMPT_FILE` / `TOOLS_CONFIG_FILE` | `./prompts/system_prompt.txt` / `./tools_config.json` | Hot-reloaded prompt and tool/webhook definitions |
| `TTS_SPEAKER_ID` / `TTS_EMOTION_ID` | `1` / `1` | Ninada voice (`0` Female / `1` Male) & tier (`1` Studio / `0` Fast Mobile) |
| `TTS_VOICE_SPEED` | `0.95` | Speaking speed (`<1.0` calmer/clearer, `1.0` normal) |
| `LEDGER_PASSWORD_HASH` | *(generated)* | PBKDF2-SHA256 hash protecting `/features` (single-quoted in `.env`) |
| `LOG_CONVERSATION_TEXT` | `true` | Writes structured per-turn logs to `logs/conversations.jsonl` |
| `ENABLE_CELLULAR_CALLS` / `CELLULAR_AUDIO_BRIDGE` | `true` / `bluetooth_hfp` | Enable/disable Android SIM/SIP gateway and audio bridge mode |

---

## 9. Project Structure & API Reference

```text
tamil-voice-ai/
├── .env.example                    # Configuration template (copy to .env)
├── tools_config.json               # Permitted tools & n8n webhook endpoints (hot-reloaded)
├── states_config.json              # Optional state definitions
├── prompts/system_prompt.txt       # Lean hot-reloaded assistant prompt & 3-step email workflow
├── n8n_api/email-check-workflow.json # Standardized n8n Check Email & Send Email workflow (v1.0)
├── docs/images/                    # HUD UI screenshots (hud-main.png, hud-features.png)
├── backend/app/
│   ├── main.py                     # FastAPI entrypoint, static HUD & ONNX asset routes
│   ├── config/                     # Settings, PromptManager, PersonaToolsRegistry
│   ├── models/                     # Model registry & downloader
│   ├── services/                   # STT, TTS, Tanglish 126K phonetics, LLM, System Ops, n8n, WS, Cellular/BT
│   └── api/                        # REST (/api/*), Features CRUD, Binary WS (/ws/conversation)
├── frontend/                       # React + TypeScript + Vite Holographic HUD & /features UI
├── androidsip/                     # Expo React Native SIM/SIP Android gateway
├── scripts/                        # setup_linux.sh, start_linux.sh, set_ledger_password.py
└── tests/                          # Automated backend & TTS/n8n/system-ops test suites
```

| Protocol | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health status, `ai_name`, `llm_model`, `permitted_tools`, & system RAM |
| `WS` | `/ws/conversation` | Full-duplex Binary WebSocket (16 kHz mic PCM ↔ 24 kHz TTS PCM + HUD JSON events) |
| `POST` | `/api/chat`, `/api/stt/transcribe`, `/api/tts/generate` | Direct LLM, STT, and 24 kHz Ninada TTS endpoints |
| `POST` | `/api/features/login`, `/api/features/logout`, `GET /api/features/session` | `/features` console authentication |
| `GET/POST/PUT/DELETE` | `/api/features/webhooks[/{tool_name}]` | Live CRUD & test runner for Standard Contract v1.0 n8n webhooks |
| `WS` / `GET` | `/ws/cellular`, `/api/cellular/bluetooth/status` | Android SIM/SIP gateway & Bluetooth HFP readiness |

---

## 10. Tests & Troubleshooting

```bash
# Run backend test suites (TTS & Tanglish phonetics, n8n webhooks & send_email, System Ops & HITL)
PYTHONPATH=backend backend/.venv/bin/pytest -v tests/test_tts.py tests/test_n8n_features.py tests/test_system_ops.py

# Type-check & build frontend HUD
npm --prefix frontend run build
```

| Issue | Fix |
| :--- | :--- |
| **Mic blocked on LAN IP** | Browsers require HTTPS for `getUserMedia` on LAN IPs. Run `./scripts/start_linux.sh lan` and open `https://<IP>:8443`. |
| **Cannot reach `:8443` from phone** | Allow port `8443/tcp` (`sudo ufw allow 8443/tcp`) and verify both devices are on the same LAN. |
| **n8n email webhooks not responding** | Confirm n8n is running on `127.0.0.1:5678`, [`n8n_api/email-check-workflow.json`](n8n_api/email-check-workflow.json) is published, and Gmail OAuth2 credentials are attached. |
| **Low RAM (4 GB PC)** | Set `LOW_MEMORY_MODE=true`, `LLM_MODEL=qwen3.5:2b`, and `TTS_EMOTION_ID=0` in `.env`. |

---

## 11. Author

**H.Ragul**  
*B.Tech - IT | Cloud Operations Engineer*
