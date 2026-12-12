# Tamil Voice AI — Local-First Conversational Assistant

A complete, lightweight, privacy-first **Tamil & Casual Tanglish Voice Conversational AI** application that runs **100% locally** on entry-level CPUs (no dedicated GPU or cloud AI API required) and is accessible from desktop and mobile web browsers on the same machine or over a local network (LAN).

The assistant listens to natural Tamil, English, or Tamil-English code-switched (Tanglish) speech over **local-first WebRTC**, filters background room chatter with near-field Silero VAD + acoustic clarity checks, transcribes verbatim conversational Tamil & Tanglish using **`shrirajh/parakeet-tamil-kili`** (INT8 ONNX + NumPy TDT), tracks every appointment turn in a **persistent per-session JSON booking store** with an **anti-hallucination guardrail**, generates concise casual Tanglish replies using local **Gemma 4 E2B**, and speaks back in real time at **24 kHz** using **`gnumanth/ninada`** (v5.1.2 ONNX) with mid-speech barge-in interruption.

---

## Table of Contents

1. [Architecture & AI Models](#1-architecture--ai-models)
2. [Key Voice & Conversation Features](#2-key-voice--conversation-features)
3. [Hardware & Software Prerequisites](#3-hardware--software-prerequisites)
4. [Project Folder Structure](#4-project-folder-structure)
5. [Quick Setup — Linux (Debian / Ubuntu / Fedora / Arch)](#5-quick-setup--linux-debian--ubuntu--fedora--arch)
6. [Quick Setup — Windows 10 / 11](#6-quick-setup--windows-10--11)
7. [Manual Step-by-Step Setup (Any OS including macOS)](#7-manual-step-by-step-setup-any-os-including-macos)
8. [Running the Application (Dev, Production, and LAN HTTPS)](#8-running-the-application-dev-production-and-lan-https)
9. [Customizing Assistant Behavior (Dedicated Prompt File)](#9-customizing-assistant-behavior-dedicated-prompt-file)
10. [Environment Configuration (`.env`)](#10-environment-configuration-env)
11. [Low-End Hardware & 4 GB RAM Optimization Guide](#11-low-end-hardware--4-gb-ram-optimization-guide)
12. [API Reference](#12-api-reference)
13. [Running Automated Tests](#13-running-automated-tests)
14. [Troubleshooting](#14-troubleshooting)

---

## 1. Architecture & AI Models

### End-to-End Local Voice Workflow Diagram

```mermaid
flowchart TD
    subgraph Client["Browser Client (Desktop / Mobile — 100% Local LAN HTTPS)"]
        MIC["Microphone Capture\n16 kHz Mono + 85 Hz HPF & Noise Gate"]
        VAD["Silero VAD v5 (WASM ONNX)\nAdaptive Room Noise Floor & Speech Boundaries"]
        BARGE{"User speaks while\nAI is speaking?"}
        PLAY["Full-Volume Media Playback\nDouble-Buffered 24 kHz Audio Queue + Replay"]
    end

    subgraph Transport["Local-First WebRTC (aiortc DataChannels — No 80% Voice-Call Ducking)"]
        DC_MIC["Binary DataChannel: mic\nLive 16 kHz PCM16 Audio"]
        DC_EVT["JSON DataChannel: events\nspeech_start / speech_end / cancel / llm_done"]
        DC_AUD["Binary DataChannel: audio\nLossless 24 kHz PCM16 Stream"]
    end

    subgraph STT_Stage["1. Speech-to-Text & Clarity Gate (CPU ONNX + NumPy)"]
        PARAKEET["Parakeet Tamil Kili (INT8 FastConformer-TDT)\nVerbatim Tamil + English Tanglish Transcript"]
        NUM["Number & Phone Style Parser\nDetects Tamil vs English Digits & Formal Tamil Pairs\n(e.g. 'எழுபது பத்து அறுவத்தி 2 முப்பத்தினாலு 82' -> 7010623482)"]
        CLARITY{"Speech Clarity Gate\nClear RMS, SNR & Words?"}
        UNCLEAR_OUT["Polite Spoken Retry\n(Does not pollute memory)"]
    end

    subgraph Brain_Stage["2. Persistent JSON Memory, Local LLM & Guardrail"]
        JSON_DB[("Session JSON Store\nlogs/sessions/peer_id.json\nInputs + Extracted Slots")]
        MEM["Memory & Slot Extractor\nGuardian Detection, Initialed Names ('வீபானு' -> 'V. பானு'),\nClean Symptoms, Regular Caller Detection"]
        PROMPT["Hot-Reloaded Prompt (~220 tokens)\nprompts/system_prompt.txt"]
        LLM["Local llama-server (127.0.0.1:8080)\nGemma 4 E2B (Q4_0, --reasoning off)\nReads [BOOKING_JSON] + [TASK] + Last 2 Turns"]
        GUARD{"Anti-Hallucination Guardrail\nMatches JSON? No Repeats,\nGuardian Mix-up, or Hindi Leak?"}
        FALLBACK["Use Clean Tanglish Reply\nBuilt From Session JSON"]
    end

    subgraph TTS_Stage["3. Real-Time 24 kHz Text-to-Speech (CPU ONNX)"]
        NORM["Tanglish Text Normalizer\nInitials ('V. பானு' -> 'வீ, பானு')\nAdaptive 5+5 Phone Digits (Tamil OR English Style)"]
        NINADA["Ninada v5.1.2 ONNX (24 kHz)\nMobile iSTFTNet (~0.17x RTF) / Studio HiFi-GAN\nPause Compression + Loudness Polish"]
        REPLAY["Replay Cache\n/api/webrtc/replay/peer_id/turn_id"]
    end

    MIC --> VAD
    VAD --> BARGE
    BARGE -- "Yes (Barge-In)" --> DC_EVT
    DC_EVT -. "Cancel Active Turn\n& Clear Audio Queue" .-> LLM
    BARGE -- "No (Normal Utterance)" --> DC_MIC
    DC_MIC --> PARAKEET
    PARAKEET --> NUM
    NUM --> CLARITY
    CLARITY -- "No (Noisy / Chatter)" --> UNCLEAR_OUT
    UNCLEAR_OUT --> NORM
    CLARITY -- "Yes (Clear Speech)" --> MEM

    JSON_DB <--> MEM
    MEM -- "Save User Turn &\nBuild [BOOKING_JSON]" --> LLM
    PROMPT --> LLM
    LLM --> GUARD
    GUARD -- "Pass" --> JSON_DB
    GUARD -- "Violation Caught" --> FALLBACK
    FALLBACK --> JSON_DB

    GUARD -- "Verified Reply" --> NORM
    FALLBACK --> NORM
    NORM --> NINADA
    NINADA --> DC_AUD
    NINADA --> REPLAY
    DC_AUD --> PLAY
```

### Multi-Turn Appointment & Clarity State Flow

```mermaid
flowchart LR
    START(["Caller Speaks (Turn 1)"]) --> T1{"Bare Greeting\n('hello' / 'வணக்கம்')?"}
    T1 -- "Yes" --> INTRO["Single Hospital Intro\n(Rahul Multi Speciality Hospital)"]
    T1 -- "No (Direct / Regular Caller\nor Audio Check)" --> SKIP["Skip Hospital Intro\nHelp Immediately"]

    INTRO --> PARTY
    SKIP --> PARTY

    PARTY["Detect Booking Party\nSelf vs Guardian (அம்மா / அப்பா / Friend)\nNever Treat Guardian as Patient"] --> SLOTS

    subgraph SLOTS["Collect & Validate 4 Slots (Saved in logs/sessions/*.json)"]
        direction TB
        S1["1. Patient Name\nNormalize Initials ('வீபானு' -> 'V. பானு')\n& Confirm ('V. பானு தானே?')"]
        S2["2. Patient Age\nValidate 1..110"]
        S3["3. Health Issue\nDistill Clean Symptoms\n(Never Echo Raw Fillers)"]
        S4["4. 10-Digit Phone Number\nParse Tamil / English / Formal Pairs\n& Remember Digit Style ('ta' / 'en')"]
        S1 --> S2 --> S3 --> S4
    end

    SLOTS -- "Any Slot Unclear\nor Partial (<10 digits)" --> REASK["Politely Re-Ask\nUntil Clear"]
    REASK --> SLOTS

    SLOTS -- "All 4 Slots Collected" --> VERIFY["Clean Verification Summary\nRead Phone in Caller's Digit Style\nAsk 'எல்லாம் correct-ஆ இருக்காங்க?'"]
    VERIFY -- "Caller Corrects Field" --> SLOTS
    VERIFY -- "Unclear Reply" --> CLARIFY["Short Clarify Prompt\n(No Full Re-Read)"]
    CLARIFY --> VERIFY
    VERIFY -- "Caller Confirms ('Yes' / 'ஆமா')" --> CONFIRM["Confirm Appointment\n(Self or Third-Party Phrasing)\nMark confirmed=true in JSON"]
```

### Exact Pinned Local AI Models

No audio or conversation data is sent to any third-party cloud service. Models are downloaded once into `./models_cache` and verified against pinned Hugging Face commit revisions:

| Stage | Model Repository | Pinned Revision | License | Runtime | Disk Size |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **VAD** | `onnx-community/silero-vad` (Silero VAD v5) | `e71cae966052b992a7eca6b17738916ce0eca4ec` | MIT | Browser ONNX Runtime Web (`/ort/` WASM CPU default, optional WebGPU) | ~2.2 MB |
| **STT** | `shrirajh/parakeet-tamil-kili` (Parakeet Tamil Kili) | `9601f5f6d330745ba308f77eb7021d65ae4a9ca9` | CC-BY-SA-4.0 | Pure ONNX Runtime CPU (`encoder_int8.onnx`) + NumPy TDT decoder (`dec.npz`, zero PyTorch/NeMo) | ~919 MB |
| **LLM** | `ggml-org/gemma-4-E2B-it-GGUF` (`gemma4:e2b`, `Q4_0`) | `2a8538c2e2d4687953a86c422c7c623cfd022880` | Apache-2.0 | Local `llama.cpp` (`llama-server` strictly bound to `127.0.0.1:8080`) | ~2.84 GB |
| **TTS** | `gnumanth/ninada` (Ninada v5.1.2 24 kHz) | `25143ee2842dd7bd9e2955b94797d43590ca676e` | CC-BY-4.0 | Pure ONNX Runtime CPU (24 kHz Mobile iSTFTNet & Studio HiFi-GAN `ta`/`en`) | ~155 MB |

**Total model disk footprint:** ~3.9 GB (one-time download; works completely offline afterward).

---

## 2. Key Voice & Conversation Features

- **Full-Volume DataChannel WebRTC Audio:** Uses three ordered WebRTC DTLS/SCTP DataChannels (`"mic"`, `"audio"`, `"events"`) negotiated over the local Signaling Server (`/ws/webrtc/signal` with HTTP `/api/webrtc/offer` fallback). Omitting a browser `m=audio` RTP transceiver keeps desktop/mobile browsers in full-volume **OS Media** mode instead of 80%-ducked Voice-Call mode, matching Replay volume and clarity 100%.
- **Pure-ONNX Verbatim Tanglish STT (`parakeet-tamil-kili`):**
  - Runs 0.6B FastConformer-TDT INT8 directly on ONNX Runtime CPU + NumPy (with `session.x64quantprecision=1` so non-VNNI AVX2 CPUs like Ryzen Zen+ decode cleanly with zero empty outputs).
  - Understands natural Tamil, English, and Tanglish code-switching, single-digit phone recitals (`"ஏழு பூஜ்யம்..."` or `"seven zero..."`), and **formal Tamil paired phone recitals** (`"எழுபது பத்து அறுவத்தி இரண்டு முப்பத்தினாலு எண்பத்தி இரண்டு"` → `"7010623482"`).
- **Real-Time 24 kHz Ninada v5.1.2 ONNX TTS:**
  - Dual-tier CPU ONNX synthesis: **Fast Mobile iSTFTNet** (`TTS_EMOTION_ID=0`, ~0.17x RTF) and **Studio HiFi-GAN** (`TTS_EMOTION_ID=1`, ~0.40x RTF), with Female (`TTS_SPEAKER_ID=0`) and Male (`TTS_SPEAKER_ID=1`) voices.
  - **Adaptive Phone Number Pronunciation:** Automatically matches the caller's spoken digit language — if the caller gives their phone number in Tamil (single digits or formal pairs), the assistant reads it back in Tamil digits (`"ஏழு பூஜ்யம் ஒன்று பூஜ்யம் ஆறு, இரண்டு மூன்று நான்கு எட்டு இரண்டு"`); if the caller recites it in English, it reads it back in crisp English digits inside the same Tamil voice (`"செவன் ஜீரோ ஒன் ஜீரோ சிக்ஸ், டூ த்ரீ போர் எய்ட் டூ"`).
  - **Initialed Name Pronunciation:** Protects South Indian name initials (`V. பானு`, `V.Banu`, `S. K. Rahul`) from sentence splitting and speaks them clearly with a natural initial pause (`"வீ, பானு"` instead of `"vbanu"`).
  - Compresses long internal dead-air pauses (`> 160 ms`) into natural `~120 ms` breaths and streams lossless 24 kHz PCM16 slices to a double-buffered playback queue.
- **Persistent Per-Session JSON Memory & Anti-Hallucination Guardrail:**
  - Writes an atomic structured JSON record per call to `logs/sessions/<session_id>.json` capturing `booking` slots (`booking_for`, `is_third_party`, `patient_name`, `patient_age`, `health_issue`, `phone_number`, `phone_digit_style`, `verified`, `confirmed`) and every turn's `user_inputs[]`.
  - Feeds the compact `[BOOKING_JSON]` + single `[TASK]` + `[GUIDE]` (plus only the last 2 turns of raw dialogue) to Gemma 4 E2B so details are never lost on long calls and the 2B model never falls into repetitive Q&A loops.
  - Validates Gemma's reply against the session JSON before speaking — blocking repeated questions, skipped verifications, guardian-as-patient mistakes, repeated hospital introductions, and accidental non-Tamil foreign-script leaks (e.g., Devanagari/Hindi).
- **Smart Receptionist Dialogue Behavior (Rahul Multi Speciality Hospital):**
  - **Casual Tanglish Persona:** Lean hot-reloaded `prompts/system_prompt.txt` (~220 tokens) speaking friendly casual Tanglish.
  - **Guardian / Third-Party Booking:** Automatically detects family/friend/guardian callers (`அம்மா`, `அப்பா`, `அண்ணன்`, `friend`, `"patient name வந்து..."`, or `"பானு பேசல நான் ... பையன் பேசுறேன்"`), never addresses the caller by the patient's name, and uses third-person Tamil (`அவங்க` / `அவங்களுக்கு` / `உங்க அம்மா-க்கு`).
  - **Direct / Regular Caller Detection:** Skips the hospital introduction on Turn 1 when the caller jumps directly into booking, symptoms, or an audio check (`"நான் பேசுறது கேக்குதா?"`); only introduces the hospital once on bare greetings (`"hello"`, `"வணக்கம்"`).
  - **Clean Verification & Clarity Re-Asking:** Distills messy spoken symptom descriptions into crisp topics (never echoing raw fillers), validates initialed names (`"V. பானு தானே?"`), and politely re-asks until Name, Age (`1–110`), Health Issue, and 10-digit Phone Number are clear.
- **Mid-Speech Barge-In & Surrounding Chatter Rejection:**
  - Silero VAD stays active while the assistant is speaking for instant interruption, with adaptive noise-floor gating and backend **Speech Clarity Gate** (`assess_speech_clarity`) that politely asks for repetition on noisy/unclear room chatter.

---

## 3. Hardware & Software Prerequisites

### Hardware Requirements

| Tier | RAM | CPU | GPU | Storage | Recommended Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Minimum** | **4 GB RAM** | Dual/Quad-core Intel/AMD x86_64 or ARM64 | Integrated (not required) | 6 GB free | Enable **Low-Memory Mode** + use `Q3_K_S` (~2.45 GB) or `UD-IQ2_M` (~2.29 GB) Gemma 4 E2B GGUF with `-c 1024 -np 1` |
| **Recommended** | **8 GB+ RAM** | 4+ core Intel/AMD/Apple Silicon CPU | Integrated (not required) | 8 GB free | Default settings (`Q4_0` Gemma 4 E2B + Parakeet INT8 STT + Ninada Mobile 24 kHz ONNX TTS) |

### Measured Resource Usage (AMD Ryzen 5 3400G, CPU-only, 4 threads)

| Component | Measured Latency | Measured RAM (RSS) |
| :--- | :--- | :--- |
| Silero VAD v5 (WASM) | **0.24 ms / 32 ms frame** | ~20 MB (browser) |
| Parakeet Tamil Kili INT8 STT (ONNX + NumPy) | **330 – 900 ms** per utterance | ~1.0 GB resident |
| Gemma 4 E2B (`Q4_0`, `llama-server -np 1 -c 2048 --reasoning off`) | **1.0 – 2.2 s TTFT**, ~2.4 – 3.6 s turn | **~4.0 GB RSS** |
| Ninada v5.1.2 ONNX TTS (24 kHz Mobile iSTFTNet) | **RTF ~0.17** (~300 – 750 ms per sentence) | ~90 MB delta |
| Backend post-unload (Low-Memory Mode) | — | **~585 MB RSS** |

### Required Software Tools (Install Before Setup)

| Software | Required Version | Why It's Needed |
| :--- | :--- | :--- |
| **Python** | **3.11 or 3.12** (with `venv` & `pip`, or `uv`) | FastAPI backend, `aiortc` WebRTC, ONNX Runtime, NumPy, SciPy |
| **Node.js & npm** | **Node.js 20+ (LTS)** & npm 10+ | React + TypeScript + Vite frontend & ONNX Runtime Web assets |
| **llama.cpp (`llama-server`)** | **Recent build with Gemma 4 support** (e.g., `b12816+`) | Local streaming HTTP server for Gemma 4 E2B (`gemma4:e2b`) |
| **OpenSSL** *(optional)* | OpenSSL 3.x | Auto-generating local self-signed HTTPS certs for LAN microphone access |
| **Modern Browser** | Chrome, Edge, Firefox, or Safari | Microphone capture, WebRTC DataChannels, Silero VAD WASM, and Media playback |
| **Internet (first-time setup only)** | — | Installing Python/npm packages and downloading the 4 pinned models (~3.9 GB). After setup, the app runs **100% offline**. |

---

## 4. Project Folder Structure

```text
tamil-voice-ai/
├── .env.example                 # Template configuration (copy to .env)
├── README.md                    # This documentation
├── prompts/
│   ├── system_prompt.txt        # Active editable LLM persona/behavior file (~220 tokens, hot-reloaded)
│   └── examples/                # Ready-to-use persona presets
│       ├── default_assistant.txt
│       ├── hospital_receptionist.txt
│       ├── customer_support.txt
│       └── tamil_tutor.txt
├── backend/
│   ├── requirements.txt         # Python dependencies (FastAPI, aiortc, onnxruntime, numpy, scipy, etc.)
│   └── app/
│       ├── main.py              # FastAPI app, COOP/COEP headers, /models & /ort static serving
│       ├── config/              # Settings (llm_max_history_turns up to 200) & hot-reloading PromptManager
│       ├── models/              # Pinned model registry (silero_vad, parakeet_tamil_stt, gemma_llm, ninada_tts) & cache manager
│       ├── audio/               # WAV/PCM decoding, validation, 16 kHz polyphase resampler
│       ├── services/
│       │   ├── stt_service.py           # Parakeet Tamil Kili INT8 ONNX + NumPy TDT decoder + speech clarity gate
│       │   ├── tts_service.py           # Ninada v5.1.2 24 kHz ONNX (ta/en, Mobile/Studio, Female/Male, adaptive phone & initial TTS)
│       │   ├── tamil_normalizer.py      # Formal/colloquial Tamil & English phone parser, phone language detector, initial expander
│       │   ├── session_store.py         # Atomic per-session JSON booking store (logs/sessions/<session_id>.json)
│       │   ├── conversation_memory.py   # Slot tracker, initialed name normalizer, clean symptom mapper, anti-hallucination guardrail
│       │   ├── conversation_logger.py   # Optional structured JSONL turn diagnostics (logs/conversations.jsonl)
│       │   ├── llm_service.py           # Local llama.cpp Gemma 4 E2B streaming client with JSON memory injection
│       │   ├── webrtc_service.py        # DataChannel-only WebRTC engine (mic/audio/events + guardrail + replay)
│       │   └── pipeline_queue.py        # Concurrency & Low-Memory Mode inference queue
│       └── api/                 # REST routes (/api/*), WebRTC signaling (/ws/webrtc/signal, /api/webrtc/*), & legacy WS (/ws/conversation)
├── frontend/
│   ├── package.json             # React, TypeScript, Vite, onnxruntime-web
│   ├── .npmrc                   # Skips unused CUDA download for CPU-only machines
│   └── src/
│       ├── audio/               # Silero VAD (adaptive noise floor + barge-in), Mic capture, double-buffered Media TTS player, Tamil normalizer
│       ├── services/            # WebRTC DataChannel client & REST client
│       ├── hooks/               # useVoiceAssistant state machine & playback orchestration
│       ├── components/          # MicOrb, TranscriptView, SettingsDrawer, DiagnosticsPanel, ModelStatusBar
│       └── pages/               # HomePage
├── scripts/
│   ├── setup_linux.sh           # One-step Linux setup & model download
│   ├── start_linux.sh           # Start dev / prod / lan (HTTPS) modes on Linux
│   ├── setup_windows.bat        # One-step Windows setup & model download
│   └── start_windows.bat        # Start local servers on Windows
├── tests/                       # Automated backend (31 tests) & frontend (7 tests) suites
├── logs/                        # Session JSON records (logs/sessions/*.json) & optional JSONL logs (ignored by git)
├── runtime/llama.cpp/           # Place extracted llama-server binary here (ignored by git)
├── models_cache/                # Downloaded local AI models (auto-created, ignored by git)
└── certs/                       # Auto-generated local TLS cert for LAN HTTPS (ignored by git)
```

---

## 5. Quick Setup — Linux (Debian / Ubuntu / Fedora / Arch)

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
4. Downloads and verifies all 4 exact pinned models (`silero_vad`, `parakeet_tamil_stt`, `ninada_tts`, `gemma_llm`) into `./models_cache/`.

---

## 6. Quick Setup — Windows 10 / 11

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
- `llama-server.exe` on `127.0.0.1:8080` (`gemma4:e2b`, `-c 2048 -np 1 --reasoning off`)
- FastAPI backend (with WebRTC Signaling Server) on `http://127.0.0.1:8000`
- Vite frontend on `http://localhost:5173`

Open **`http://localhost:5173`** in Chrome or Edge.

---

## 7. Manual Step-by-Step Setup (Any OS including macOS)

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
for m in ['silero_vad', 'parakeet_tamil_stt', 'ninada_tts', 'gemma_llm']:
    mgr.ensure_downloaded(m)
"
```

Install `llama.cpp` on macOS via Homebrew (`brew install llama.cpp`) or from [GitHub releases](https://github.com/ggml-org/llama.cpp/releases).

---

## 8. Running the Application (Dev, Production, and LAN HTTPS)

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
# Terminal 1 — Local Gemma 4 E2B LLM (loopback-only, thinking disabled for low latency)
LD_LIBRARY_PATH=./runtime/llama.cpp ./runtime/llama.cpp/llama-server \
  -m ./models_cache/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_0.gguf \
  --alias gemma4:e2b --host 127.0.0.1 --port 8080 -c 2048 -np 1 --threads 4 \
  --jinja --reasoning off --reasoning-budget 0

# Terminal 2 — FastAPI Backend & WebRTC Signaling Server
PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 3 — Vite Frontend (Dev)
npm --prefix frontend run dev
```

---

## 9. Customizing Assistant Behavior (Dedicated Prompt File)

You can customize how the LLM behaves for any domain (hospital receptionist, customer support, retail kiosk, Tamil tutor, etc.) without writing code or restarting the server.

### Option 1 — Edit the Prompt File Directly
Open **`prompts/system_prompt.txt`** in any text editor and save your changes. The backend automatically checks file modification time and reloads the prompt on the **very next message**.

By default, `prompts/system_prompt.txt` is configured for **Rahul Multi Speciality Hospital**:
- Speaks in friendly, natural **casual Tanglish** (Tamil words in Tamil Unicode script + everyday English words in English — never Hindi/other scripts, emojis, or markdown).
- Reads the session's durable `[BOOKING_JSON]` (`logs/sessions/<session_id>.json`) before every reply so collected details (**Patient Name**, **Age**, **Health Issue**, **10-digit Phone Number**, and **Guardian/Third-Party** status) are never re-asked.
- Stays ultra-lean (~220 tokens) so Gemma 4 E2B responds quickly and reliably inside `LLM_CONTEXT_LENGTH=2048`.

### Option 2 — Edit or Switch Presets in the Web UI
Click the **Settings (gear icon)** → **Assistant Role & Prompt File**:
- Select a built-in preset from `prompts/examples/` and click **Load Preset**:
  - `default_assistant.txt` — Friendly Tamil female assistant
  - `hospital_receptionist.txt` — Casual friendly Tamil hospital receptionist
  - `customer_support.txt` — Calm Tamil customer support executive
  - `tamil_tutor.txt` — Patient Tamil language coach
- Or edit the prompt directly in the text box and click **Save Prompt File** (persisted directly to `prompts/system_prompt.txt`).

> **Tip for Best Tanglish Voice Quality:** Keep prompts concise (under ~300 tokens for Gemma 4 E2B), instruct the model to write Tamil words in Tamil script with everyday English loanwords (avoiding markdown, emojis, and foreign scripts), and let the session JSON store handle structured multi-turn memory.

---

## 10. Environment Configuration (`.env`)

Copy `.env.example` to `.env` and adjust as needed:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AI_TITLE` | `Rahul Multi Speciality Hospital — Voice AI` | Display title shown in the UI header and browser tab |
| `APP_HOST` | `127.0.0.1` | FastAPI bind host (`0.0.0.0` only when `ENABLE_LAN_ACCESS=true`) |
| `APP_PORT` | `8000` | FastAPI HTTP port (LAN HTTPS mode uses `LAN_HTTPS_PORT=8443`) |
| `ENABLE_LAN_ACCESS` | `false` | Explicitly enable LAN CORS/binding |
| `MODEL_CACHE_DIR` | `./models_cache` | Directory where pinned models are cached locally |
| `SYSTEM_PROMPT_FILE` | `./prompts/system_prompt.txt` | Path to hot-reloaded LLM behavior prompt file |
| `LOW_MEMORY_MODE` | `false` | Sequential inference + auto-unload STT/TTS after each turn (for 4 GB RAM PCs) |
| `ORT_NUM_THREADS` | `4` | ONNX Runtime CPU threads |
| `STT_QUANTIZATION` | `int8` | Parakeet Tamil Kili encoder precision (`int8` recommended for CPU) |
| `AUTO_LOAD_MODELS_ON_STARTUP` | `true` | Pre-warm Parakeet STT, Ninada TTS, and Gemma KV-cache on backend startup |
| `LLAMA_CPP_BASE_URL` | `http://127.0.0.1:8080` | Local `llama-server` URL (strictly restricted to localhost) |
| `LLAMA_CPP_MODEL` | `gemma4:e2b` | Model alias served by `llama-server` |
| `LLM_TEMPERATURE` | `0.15` | Low-hallucination decoding temperature for accurate responses |
| `LLM_TOP_P` | `0.80` | Nucleus sampling threshold |
| `LLM_TOP_K` | `20` | Top-k token cap |
| `LLM_MIN_P` | `0.05` | Min-p sampling cutoff |
| `LLM_REPEAT_PENALTY` | `1.08` | Mild repetition penalty |
| `LLM_MAX_TOKENS` | `140` | Max output tokens per spoken turn (keeps voice replies concise) |
| `LLM_CONTEXT_LENGTH` | `2048` | `llama-server` context window (`-c`) |
| `LLM_MAX_HISTORY_TURNS` | `8` | Max chat turns retained (configurable up to `200`; hospital flow uses durable JSON + last 2 raw turns) |
| `TTS_SAMPLE_RATE` | `24000` | Output sample rate for Ninada v5.1.2 ONNX |
| `TTS_SPEAKER_ID` | `0` | Ninada voice (`0` = Female default, `1` = Male) |
| `TTS_EMOTION_ID` | `0` | Ninada quality tier (`0` = Fast Mobile iSTFTNet ~0.17x RTF, `1` = Studio HiFi-GAN ~0.40x RTF) |
| `TTS_LENGTH_SCALE` | `1.0` | Playback speed ratio (`0.5`–`2.0`; `1.0` = natural native pace) |
| `WEBRTC_STUN_URLS` | `""` (empty) | Optional comma-separated STUN URLs (empty by default for 100% local/LAN host candidates) |
| `WEBRTC_TURN_URL` | `""` (empty) | Optional local TURN relay URL (if needed across routed subnets) |
| `LOG_CONVERSATION_TEXT` | `false` | Privacy safeguard: set `true` to write turn diagnostics to `logs/conversations.jsonl` |
| `BOOKING_API_URL` | `http://127.0.0.1:5678/webhook/book-appointment` | n8n webhook URL called via `POST` by Gemma's `book_appointment` tool once all 5 details are verified (stores appointment in MongoDB) |
| `CHECK_APPOINTMENT_API_URL` | `http://127.0.0.1:5678/webhook/check-appointment` | n8n webhook URL called via `POST` to validate whether an active appointment exists in MongoDB by `phone_number` before reschedule/cancel |
| `RESCHEDULE_APPOINTMENT_API_URL` | `http://127.0.0.1:5678/webhook/reschedule-appointment` | n8n webhook URL called via `POST` to reschedule a phone-validated appointment in MongoDB |
| `CANCEL_APPOINTMENT_API_URL` | `http://127.0.0.1:5678/webhook/cancel-appointment` | n8n webhook URL called via `POST` to cancel a phone-validated appointment in MongoDB |
| `REVOKE_CANCELLATION_API_URL` | `http://127.0.0.1:5678/webhook/revoke-cancellation` | n8n webhook URL called via `POST` to revoke a cancellation and restore a cancelled appointment to `booked` in MongoDB |
| `BOOKING_API_TIMEOUT_SECONDS` | `15` | HTTP timeout (seconds) for the n8n booking `POST` request |
| `BOOKING_API_AUTH_HEADER` | `""` (empty) | Optional `Authorization` header (e.g. `Bearer <token>`) sent to the n8n webhook |

---

## 11. Low-End Hardware & 4 GB RAM Optimization Guide

Holding Gemma 4 E2B `Q4_0` (~4.0 GB RSS) together with resident Parakeet STT (~1.0 GB) exceeds 4 GB RAM. To run smoothly on a **4 GB RAM computer**:

1. **Enable Low-Memory Mode:** Toggle **Low-Memory Mode** in Settings (or set `LOW_MEMORY_MODE=true` in `.env`). This enforces strictly sequential processing (never running LLM + TTS concurrently) and automatically unloads STT & TTS ONNX sessions after every turn.
2. **Use a Smaller Gemma 4 E2B Quantization:** Download a smaller quantization from `unsloth/gemma-4-E2B-it-GGUF` (such as `gemma-4-E2B-it-Q3_K_S.gguf` ~2.45 GB or `gemma-4-E2B-it-UD-IQ2_M.gguf` ~2.29 GB) into `models_cache/gemma-4-E2B-it-GGUF/` (removing the larger `Q4_0` file) and start `llama-server` with `-c 1024 -np 1`.
3. **Keep Single-Slot Enabled:** Always launch `llama-server` with `-np 1` so KV cache is allocated for 1 user instead of 4.
4. **Use Ninada Mobile Tier (`TTS_EMOTION_ID=0`):** Uses the lightweight 22 MB iSTFTNet ONNX model at ~0.17x RTF on CPU while keeping browser tab RAM under ~150 MB.
5. **Free RAM Anytime:** Click **Unload ONNX Models & Free RAM** in Settings.

---

## 12. API Reference

| Method / Protocol | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend health, local-only status, `llama-server` health, live RSS memory |
| `GET` | `/api/models/status` | Download/load status, sizes, licenses, and runtime details for all 4 models |
| `POST` | `/api/models/{model_id}/load` | Download/load/retry (`silero_vad`, `parakeet_tamil_stt`, `ninada_tts`, `gemma_llm`) |
| `POST` | `/api/models/unload-all` | Unload STT & TTS ONNX sessions and reclaim RAM |
| `POST` | `/api/stt/transcribe` | Multipart audio upload → validated 16 kHz PCM → Parakeet Tamil Kili INT8 text + `spoken_number_lang` |
| `POST` | `/api/tts/generate` | JSON `{text, speaker_id?, emotion_id?, length_scale?}` → 24 kHz Ninada v5.1.2 WAV |
| `POST` | `/api/chat` | JSON `{message, history, stream?}` → Gemma 4 E2B reply (SSE stream or JSON) |
| `GET` | `/api/prompt` | Read active `prompts/system_prompt.txt` and list presets |
| `PUT` | `/api/prompt` | Save updated content to `prompts/system_prompt.txt` (hot-reloaded immediately) |
| `POST` | `/api/prompt/preset/{preset_id}` | Apply a built-in preset from `prompts/examples/` |
| `WS` | `/ws/webrtc/signal` | Primary WebRTC Signaling Server (SDP Offer/Answer + Trickle ICE + keepalive) |
| `GET` | `/api/webrtc/ice-config` | ICE server configuration (`iceServers`) and signaling endpoint discovery |
| `POST` | `/api/webrtc/offer` | HTTP fallback SDP Offer/Answer signaling |
| `POST` | `/api/webrtc/ice-candidate` | HTTP Trickle-ICE candidate ingestion |
| `GET` | `/api/webrtc/status` | Active WebRTC peer connection states, DataChannel states, and audio counters |
| `DELETE` | `/api/webrtc/peers/{peer_id}` | Close and clean up an active WebRTC peer session |
| `GET` | `/api/webrtc/replay/{peer_id}/{turn_id}` | Serve cached 24 kHz WAV for replaying a WebRTC assistant reply |
| `WS` | `/ws/conversation` | Legacy WebSocket voice/text pipeline endpoint (also backed by session JSON store & guardrail) |

---

## 13. Running Automated Tests

Ensure `llama-server` is running on `127.0.0.1:8080` for live LLM & E2E tests (the 4 live LLM tests skip cleanly when `llama-server` is stopped):

```bash
# 1. Full Python backend + Parakeet STT + Ninada TTS + session JSON + guardrail + WebRTC tests (31 tests)
PYTHONPATH=backend backend/.venv/bin/pytest -v tests/

# 2. Frontend TypeScript + Vitest unit tests (7 tests)
npm --prefix frontend test -- --run

# 3. Verify clean production frontend build
npm --prefix frontend run build
```

---

## 14. Troubleshooting

| Issue | Cause & Solution |
| :--- | :--- |
| **Microphone permission blocked on LAN IP** | Browsers require HTTPS for `getUserMedia` on non-localhost IPs. Start with `./scripts/start_linux.sh lan` and open `https://<IP>:8443`. |
| **Another device on Wi-Fi cannot connect to `:8443`** | Open TCP port `8443` in the host firewall (`sudo ufw allow 8443/tcp` on Linux; allow port `8443` in Windows Defender Firewall) and ensure both devices are on the same LAN/subnet (not Guest Wi-Fi with AP isolation). |
| **Live audio still sounds quiet after updating** | Restart the FastAPI backend and hard-refresh the browser (`Ctrl+Shift+R`) so the DataChannel-only WebRTC client and full-volume `HTMLAudioElement` playback take effect. |
| **Inspecting what the assistant remembered in a call** | Check `logs/sessions/<peer_id>.json` for the structured booking JSON & turn history, and enable `LOG_CONVERSATION_TEXT=true` in `.env` for detailed `logs/conversations.jsonl` timing & guardrail logs. |
| **Surrounding chatter triggers the mic in a noisy room** | Increase the **VAD Speech Threshold** slider slightly (e.g., `0.55–0.65`) and ensure **Noise Gate** is enabled in Settings. Unclear/noisy captures are also automatically caught by the backend clarity gate. |
| **`npm install` fails on `onnxruntime-node` CUDA download** | Always install with `npm --prefix frontend install --onnxruntime-node-install-cuda=skip` (already configured in `frontend/.npmrc`). |
| **Gemma 4 E2B shows `Error` in Settings** | `llama-server` is not running on `127.0.0.1:8080` or the GGUF file is missing in `models_cache/gemma-4-E2B-it-GGUF/`. Start `llama-server` via `./scripts/start_linux.sh` or check the manual command in Section 8. |
| **No audio playback on mobile browser** | Tap the microphone or Send button once (required by mobile browser autoplay policy to unlock audio), and verify your phone isn't on silent mode. |
| **Out of memory on 4 GB RAM laptop** | Enable **Low-Memory Mode** in Settings and use a `Q3_K_S` / `UD-IQ2_M` Gemma 4 E2B GGUF quantization with `-c 1024 -np 1`. |
