"""End-to-end tests covering FastAPI REST, WebSocket conversation, interruption, and Low-Memory Mode."""

from __future__ import annotations

import base64
import io

import numpy as np
import psutil
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.stt_service import get_stt_service
from app.services.tts_service import get_tts_service


def test_rest_health_and_models_status() -> None:
    app = create_app()
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        hdata = h.json()
        assert hdata["status"] == "ok"
        assert hdata["local_only"] is True
        assert "memory" in hdata

        m = client.get("/api/models/status")
        assert m.status_code == 200
        models = m.json()["models"]
        assert set(models.keys()) == {"silero_vad", "parakeet_tamil_stt", "llm", "ninada_tts"}
        assert models["parakeet_tamil_stt"]["repo_id"] == "shrirajh/parakeet-tamil-kili"
        assert models["ninada_tts"]["repo_id"] == "gnumanth/ninada"
        assert models["llm"]["repo_id"] in {"unsloth/Qwen3.5-2B-GGUF", "ggml-org/gemma-4-E2B-it-GGUF"}


def test_full_voice_pipeline_websocket_e2e_and_low_memory() -> None:
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        if not health["llama_cpp"]["reachable"]:
            pytest.skip("Local llama-server is not running on 127.0.0.1:8080")

        # 1. Generate realistic Tamil female speech WAV via /api/tts/generate (24 kHz Ninada v5.1.2 ONNX)
        tts_resp = client.post("/api/tts/generate", json={"text": "வணக்கம், எப்படி இருக்கிறீர்கள்?"})
        assert tts_resp.status_code == 200
        assert tts_resp.headers["X-TTS-Model"] == "gnumanth/ninada"
        wav_bytes = tts_resp.content

        # 2. Run full voice turn over WS /ws/conversation with Low-Memory Mode enabled
        b64_wav = base64.b64encode(wav_bytes).decode("ascii")
        events = []
        with client.websocket_connect("/ws/conversation") as ws:
            ws.send_json(
                {
                    "type": "audio_utterance",
                    "turn_id": "e2e-turn-1",
                    "audio_base64": b64_wav,
                    "history": [],
                    "settings": {
                        "max_tokens": 80,
                        "temperature": 0.5,
                        "tts_mode": "backend-onnx",
                        "voice_playback": True,
                        "low_memory_mode": True,
                    },
                }
            )
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev["type"] in ("tts_audio", "turn_complete", "error"):
                    break

        ev_types = [e["type"] for e in events]
        assert "transcript" in ev_types, f"Missing STT transcript event: {events}"
        assert "llm_done" in ev_types, f"Missing Gemma 4 E2B completion event: {events}"
        assert "tts_audio" in ev_types, f"Missing MMS-TTS audio event: {events}"

        transcript_ev = next(e for e in events if e["type"] == "transcript")
        llm_ev = next(e for e in events if e["type"] == "llm_done")
        tts_ev = next(e for e in events if e["type"] == "tts_audio")

        assert "வணக்கம்" in transcript_ev["text"]
        assert any("\u0B80" <= ch <= "\u0BFF" for ch in llm_ev["text"])

        out_wav = base64.b64decode(tts_ev["audio_base64"])
        audio, sr = sf.read(io.BytesIO(out_wav), dtype="float32")
        assert sr == 24000
        assert float(np.sqrt(np.mean(np.square(audio)))) > 0.01

        # 3. Verify Low-Memory Mode unloaded STT & TTS sessions after the turn
        assert not get_stt_service().is_loaded
        assert not get_tts_service().is_loaded
        rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        print(f"E2E verified! Transcript={transcript_ev['text']!r} | Reply={llm_ev['text']!r} | Post-unload RSS={rss_mb:.1f} MB")

        # 4. Verify real-time streaming tts_chunk mode (low_memory_mode=False)
        client.post("/api/settings/low-memory", json={"enabled": False})
        stream_events = []
        with client.websocket_connect("/ws/conversation") as ws:
            ws.send_json(
                {
                    "type": "text_message",
                    "turn_id": "e2e-stream-tts-1",
                    "text": "வணக்கம்! இன்று எப்படி இருக்கீங்க?",
                    "history": [],
                    "settings": {
                        "max_tokens": 64,
                        "temperature": 0.5,
                        "tts_mode": "backend-onnx",
                        "voice_playback": True,
                        "low_memory_mode": False,
                    },
                }
            )
            while True:
                ev = ws.receive_json()
                stream_events.append(ev)
                if ev["type"] in ("turn_complete", "error"):
                    break

        stream_types = [e["type"] for e in stream_events]
        assert "tts_chunk" in stream_types, f"Expected streaming tts_chunk events: {stream_types}"
        assert "turn_complete" in stream_types

        # 5. Verify explicit unload-all REST endpoint resets cleanly
        unload_resp = client.post("/api/models/unload-all")
        assert unload_resp.status_code == 200
