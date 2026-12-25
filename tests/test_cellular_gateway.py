"""Tests for backend Cellular SIM / Android SIP Trunk gateway & ENABLE_CELLULAR_CALLS toggle."""

from __future__ import annotations

import struct

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio.processing import resample_to_16k
from app.config.settings import Settings
from app.main import create_app
from app.services.cellular_service import (
    PCM2_MAGIC,
    CellularUtteranceVAD,
    encode_pcm2_packet,
    get_cellular_manager,
)
from app.services.tts_service import get_tts_service


def test_cellular_env_toggle_and_status_endpoint() -> None:
    assert Settings(enable_cellular_calls=True).enable_cellular_calls is True
    assert Settings(enable_cellular_calls=False).enable_cellular_calls is False
    assert Settings().cellular_sip_port == 5060

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert "cellular_calls_enabled" in health.json()

        status = client.get("/api/cellular/status")
        assert status.status_code == 200
        data = status.json()
        assert data["enabled"] is True
        assert data["endpoints"]["ws_cellular"] == "/ws/cellular"
        assert data["endpoints"]["ws_conversation"] == "/ws/conversation"
        assert data["sip_port"] == 5060


def test_cellular_disabled_blocks_cellular_while_web_calls_keep_working(monkeypatch) -> None:
    app = create_app()
    cel_mgr = get_cellular_manager()
    monkeypatch.setattr(cel_mgr, "is_enabled", lambda: False)

    with TestClient(app) as client:
        # Cellular status reports disabled
        st = client.get("/api/cellular/status")
        assert st.status_code == 200
        assert st.json()["enabled"] is False

        # Cellular WebSocket rejects cleanly with CELLULAR_DISABLED
        with client.websocket_connect("/ws/cellular") as ws:
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "CELLULAR_DISABLED"

        # Existing web-based Binary WebSocket endpoints continue working normally!
        web_st = client.get("/api/ws/status")
        assert web_st.status_code == 200
        assert web_st.json()["transport"] == "websocket-binary"


def test_cellular_ws_full_duplex_greeting_pcm2_audio_and_silero_vad() -> None:
    app = create_app()
    with TestClient(app) as client:
        with client.websocket_connect("/ws/cellular?caller=%2B917010623482&in_sr=16000&out_sr=24000") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "session_ready"
            assert ready["caller_number"] == "+917010623482"
            assert ready["cellular_enabled"] is True

            # Verify active cellular call is tracked concurrently with web status
            st = client.get("/api/cellular/status").json()
            assert st["active_call_count"] >= 1
            assert any(c["call_id"] == ready["call_id"] for c in st["active_calls"])

            # Trigger call_answered proactive greeting with Ninada TTS binary PCM2 output (explicit app_ws transport)
            ws.send_json({
                "type": "call_answered",
                "caller_number": "+917010623482",
                "audio_mode": "app_ws",
                "auto_greet": True,
                "voice_playback": True,
            })

            got_llm_done = False
            got_pcm2_chunks = 0
            got_turn_complete = False
            while not got_turn_complete:
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    raw = msg["bytes"]
                    assert raw[:4] == PCM2_MAGIC
                    sr = struct.unpack("<I", raw[4:8])[0]
                    assert sr == 24000
                    pcm_samples = np.frombuffer(raw[8:], dtype="<i2")
                    assert pcm_samples.size > 0
                    got_pcm2_chunks += 1
                elif msg.get("text") is not None:
                    import json
                    ev = json.loads(msg["text"])
                    if ev["type"] == "llm_done":
                        got_llm_done = True
                        assert ev["is_greeting"] is True
                        assert ev["text"].strip()
                    elif ev["type"] == "turn_complete":
                        got_turn_complete = True

            assert got_llm_done is True
            assert got_pcm2_chunks >= 1

            # Verify 8 kHz telephony PCM2 resampling for SIP G.711 trunk
            ws.send_json({
                "type": "call_answered",
                "audio_mode": "app_ws",
                "output_sample_rate": 8000,
                "auto_greet": True,
                "voice_playback": True,
            })
            got_8k = False
            while True:
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    raw = msg["bytes"]
                    assert raw[:4] == PCM2_MAGIC
                    assert struct.unpack("<I", raw[4:8])[0] == 8000
                    got_8k = True
                elif msg.get("text") is not None:
                    import json
                    ev = json.loads(msg["text"])
                    if ev["type"] == "turn_complete":
                        break
            assert got_8k is True

            # Silence hangup triggers hangup_call control event for Android Telecom/SIP
            ws.send_json({"type": "user_silence", "silence_count": 3, "voice_playback": False})
            got_hangup = False
            for _ in range(10):
                ev = ws.receive_json()
                if ev["type"] == "hangup_call":
                    got_hangup = True
                    break
            assert got_hangup is True

            ws.send_json({"type": "call_ended"})

    # Verify server-side Silero VAD detects real Tamil speech + trailing silence cleanly
    tts = get_tts_service()
    wav, sr, _, _ = tts.synthesize_waveform("வணக்கம், எனக்கு உதவி வேணும்.")
    speech_16k = resample_to_16k(wav, sr, 16000)
    sil_1s = np.zeros(16000, dtype=np.float32)
    full_f32 = np.concatenate([sil_1s[:8000], speech_16k, sil_1s])
    pcm_bytes = (np.clip(full_f32, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    vad = CellularUtteranceVAD()
    saw_start = False
    utterance = None
    chunk_bytes = 512 * 2 * 4  # 128 ms chunks
    for i in range(0, len(pcm_bytes), chunk_bytes):
        res = vad.push_pcm16(pcm_bytes[i : i + chunk_bytes], input_sample_rate=16000)
        if res["speech_started"]:
            saw_start = True
        if res["utterance"] is not None:
            utterance = res["utterance"]
            break

    assert saw_start is True
    assert utterance is not None and utterance.size > 4000

    # Verify PCM2 packet encoder helper directly
    pkt = encode_pcm2_packet(wav, sr, target_sample_rate=8000)
    assert pkt[:4] == PCM2_MAGIC
    assert struct.unpack("<I", pkt[4:8])[0] == 8000


@pytest.mark.asyncio
async def test_cellular_waits_for_confirmation_audio_drain_before_hangup() -> None:
    """Regression test: booking confirmation audio must finish playing before hangup_call is sent."""
    import asyncio
    import time
    from app.services.cellular_service import CellularCallSession

    sent_audio: list[bytes] = []

    async def _send_bytes(b: bytes) -> None:
        sent_audio.append(b)

    sess = CellularCallSession(
        call_id="cell-drain-test",
        caller_number="+917010623482",
        output_sample_rate=24000,
        send_bytes=_send_bytes,
    )

    # Simulate 2 consecutive spoken segments (progress_msg 0.25s + confirmation 0.30s = 0.55s total)
    sr = 24000
    seg1 = np.zeros(int(sr * 0.25), dtype=np.float32)
    seg2 = np.zeros(int(sr * 0.30), dtype=np.float32)
    t0 = time.monotonic()
    await sess.emit_audio(seg1, sr)
    await sess.emit_audio(seg2, sr)
    assert len(sent_audio) == 2
    assert sess.is_playback_active is True

    waited = await sess.wait_for_playback_drain(tail_pad_s=0.15)
    elapsed = time.monotonic() - t0
    assert waited >= 0.55
    assert elapsed >= 0.65

