"""Automated tests for full-duplex Binary WebSocket voice transport (/ws/conversation & /api/ws/*)."""

from __future__ import annotations

import asyncio
import struct
from typing import Any, List

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.ws_voice_service import IncomingAudioRingBuffer, WsVoiceSession


class _DummyWebSocket:
    """Minimal in-memory WebSocket fake for direct WsVoiceSession unit tests."""

    def __init__(self) -> None:
        self.sent_texts: List[str] = []
        self.sent_bytes: List[bytes] = []
        self.closed = False

    async def send_text(self, data: str) -> None:
        self.sent_texts.append(data)

    async def send_bytes(self, data: bytes) -> None:
        self.sent_bytes.append(data)

    async def close(self) -> None:
        self.closed = True


def test_ws_status_and_conversation_handshake_ping_cancel() -> None:
    app = create_app()
    with TestClient(app) as client:
        st0 = client.get("/api/ws/status")
        assert st0.status_code == 200
        assert st0.json()["transport"] == "websocket-binary"

        with client.websocket_connect("/ws/conversation") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ws_ready"
            assert ready["transport"] == "websocket-binary"
            assert ready["input_sample_rate"] == 16000
            assert ready["audio_sample_rate"] == 24000
            sid = ready["session_id"]

            st1 = client.get("/api/ws/status").json()
            assert st1["active_sessions"] >= 1
            assert any(s["session_id"] == sid for s in st1["sessions"])

            ws.send_json({"type": "ping"})
            pong = ws.receive_json()
            assert pong["type"] == "pong"
            assert pong["session_id"] == sid

            # Stream 10 continuous 16 kHz mono int16 PCM mic frames (320 ms)
            t = np.arange(512, dtype=np.float32) / 16000.0
            frame = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2").tobytes()
            ws.send_json({"type": "speech_start", "preroll_ms": 200})
            for _ in range(10):
                ws.send_bytes(frame)

            st2 = client.get("/api/ws/status").json()
            sess_info = next(s for s in st2["sessions"] if s["session_id"] == sid)
            assert sess_info["inbound_audio"]["frames_received"] == 10
            assert sess_info["inbound_audio"]["total_samples"] == 5120

            # Cancel works cleanly
            ws.send_json({"type": "cancel"})
            cancelled = ws.receive_json()
            assert cancelled["type"] == "cancelled"
            idle = ws.receive_json()
            assert idle["type"] == "state"
            assert idle["state"] == "IDLE"

        # Session cleans up on disconnect
        st_after = client.get("/api/ws/status").json()
        assert not any(s["session_id"] == sid for s in st_after["sessions"])


def test_ws_full_duplex_greeting_binary_audio_and_replay_endpoint() -> None:
    app = create_app()
    with TestClient(app) as client:
        with client.websocket_connect("/ws/conversation") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ws_ready"
            sid = ready["session_id"]

            ws.send_json({
                "type": "start_greeting",
                "turn_id": "ws-greet-1",
                "settings": {"voice_playback": True},
            })

            events: List[dict[str, Any]] = []
            binary_frames: List[bytes] = []
            while True:
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    binary_frames.append(msg["bytes"])
                elif msg.get("text") is not None:
                    import json

                    ev = json.loads(msg["text"])
                    events.append(ev)
                    if ev.get("type") == "turn_complete":
                        break

            assert len(binary_frames) >= 1
            # Validate 12-byte LE header (seq, sample_rate, is_final) + lossless int16 PCM payload
            seq, sr, is_final = struct.unpack("<III", binary_frames[0][:12])
            assert seq == 0
            assert sr == 24000
            assert is_final == 1
            pcm = np.frombuffer(binary_frames[0][12:], dtype="<i2").astype(np.float32) / 32768.0
            assert pcm.size > 2400
            assert float(np.sqrt(np.mean(pcm ** 2))) > 0.01

            done_ev = next(e for e in events if e.get("type") == "turn_complete")
            assert done_ev["audio_via_ws"] is True
            assert done_ev["audio_via_binary_ws"] is True
            assert done_ev["replay_url"] == f"/api/ws/replay/{sid}/ws-greet-1"

            # Verify cached 24 kHz WAV replay endpoint returns valid RIFF WAVE bytes
            replay = client.get(done_ev["replay_url"])
            assert replay.status_code == 200
            assert replay.headers["content-type"].startswith("audio/wav")
            assert replay.content[:4] == b"RIFF"


@pytest.mark.asyncio
async def test_ws_binary_audio_lossless_24k_rms_fidelity() -> None:
    dummy = _DummyWebSocket()
    sess = WsVoiceSession("ws-rms-test", dummy, Settings())  # type: ignore[arg-type]

    sr = 24000
    t = np.arange(sr // 2, dtype=np.float32) / float(sr)
    tone = (0.4 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    src_rms = float(np.sqrt(np.mean(tone ** 2)))

    ok = await sess.send_audio_pcm_chunk(0, tone, sample_rate=sr)
    assert ok is True
    assert len(dummy.sent_bytes) == 1

    seq, recv_sr, is_final = struct.unpack("<III", dummy.sent_bytes[0][:12])
    assert (seq, recv_sr, is_final) == (0, 24000, 1)
    decoded = np.frombuffer(dummy.sent_bytes[0][12:], dtype="<i2").astype(np.float32) / 32768.0
    dst_rms = float(np.sqrt(np.mean(decoded ** 2)))
    assert abs(dst_rms - src_rms) < 1e-3


def test_incoming_audio_ring_buffer_preroll_and_extract() -> None:
    ring = IncomingAudioRingBuffer(sample_rate=16000, max_seconds=5.0)
    # Push 1.0s of 16 kHz audio
    pcm = (np.ones(16000, dtype=np.float32) * 0.25 * 32767.0).astype("<i2").tobytes()
    ring.push_pcm16_bytes(pcm)
    ring.mark_speech_start(preroll_s=0.25)
    # Push another 0.5s
    pcm2 = (np.ones(8000, dtype=np.float32) * 0.5 * 32767.0).astype("<i2").tobytes()
    ring.push_pcm16_bytes(pcm2)

    seg, dur = ring.extract_utterance(max_duration_s=10.0)
    assert abs(dur - 0.75) < 0.02
    assert seg.size == 12000
