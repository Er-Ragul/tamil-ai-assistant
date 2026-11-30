"""Automated tests for WebRTC Signaling Server, ICE config, DataChannel, and bidirectional RTP audio."""

from __future__ import annotations

import asyncio
from fractions import Fraction

import av
import numpy as np
import pytest
from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.webrtc_service import (
    WEBRTC_AUDIO_SAMPLE_RATE,
    WEBRTC_SAMPLES_PER_FRAME,
    AssistantAudioStreamTrack,
    WebRTCPeerManager,
)


class _SineMicTrack(MediaStreamTrack):
    """Synthetic 48 kHz mono mic track sending 20 ms Opus-ready frames for loopback testing."""

    kind = "audio"

    def __init__(self, freq_hz: float = 440.0) -> None:
        super().__init__()
        self._freq_hz = freq_hz
        self._pts = 0

    async def recv(self) -> av.AudioFrame:
        await asyncio.sleep(0.02)
        t = (np.arange(WEBRTC_SAMPLES_PER_FRAME, dtype=np.float32) + self._pts) / float(WEBRTC_AUDIO_SAMPLE_RATE)
        pcm = (np.sin(2.0 * np.pi * self._freq_hz * t) * 8000.0).astype(np.int16)
        frame = av.AudioFrame(format="s16", layout="mono", samples=WEBRTC_SAMPLES_PER_FRAME)
        frame.sample_rate = WEBRTC_AUDIO_SAMPLE_RATE
        frame.pts = self._pts
        frame.time_base = Fraction(1, WEBRTC_AUDIO_SAMPLE_RATE)
        frame.planes[0].update(pcm.tobytes())
        self._pts += WEBRTC_SAMPLES_PER_FRAME
        return frame


def test_webrtc_ice_config_and_http_signaling_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        cfg_resp = client.get("/api/webrtc/ice-config")
        assert cfg_resp.status_code == 200
        cfg = cfg_resp.json()
        assert "iceServers" in cfg
        assert cfg["signaling"]["ws"] == "/ws/webrtc/signal"
        assert cfg["signaling"]["http_offer"] == "/api/webrtc/offer"
        assert cfg["audio"]["sample_rate"] == 48000

        status_resp = client.get("/api/webrtc/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["active_peers"] == 0


def test_webrtc_websocket_signaling_offer_answer_and_hangup() -> None:
    app = create_app()

    async def make_offer_sdp() -> str:
        pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        pc.createDataChannel("events")
        pc.addTransceiver("audio", direction="sendrecv")
        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        sdp = pc.localDescription.sdp
        await pc.close()
        return sdp

    offer_sdp = asyncio.run(make_offer_sdp())

    with TestClient(app) as client:
        with client.websocket_connect("/ws/webrtc/signal") as ws:
            ice_msg = ws.receive_json()
            assert ice_msg["type"] == "ice_config"
            assert ice_msg["signaling"]["ws"] == "/ws/webrtc/signal"

            ws.send_json({"type": "offer", "sdp": offer_sdp, "sdp_type": "offer"})
            ans = ws.receive_json()
            assert ans["type"] == "answer"
            assert ans["peer_id"].startswith("peer-")
            assert "v=0" in ans["sdp"]
            assert "m=audio" in ans["sdp"]
            assert "a=candidate:" in ans["sdp"]

            ws.send_json({"type": "ping"})
            pong = ws.receive_json()
            assert pong["type"] == "pong"
            assert pong["peer_id"] == ans["peer_id"]

            ws.send_json({"type": "hangup"})
            closed = ws.receive_json()
            assert closed["type"] == "closed"

        status = client.get("/api/webrtc/status").json()
        assert status["active_peers"] == 0


@pytest.mark.asyncio
async def test_webrtc_bidirectional_audio_and_datachannel_streaming() -> None:
    manager = WebRTCPeerManager()
    client_pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
    dc = client_pc.createDataChannel("events", ordered=True)

    dc_open = asyncio.Event()
    got_pong = asyncio.Event()
    got_drain = asyncio.Event()
    received_energy: list[float] = []

    @dc.on("open")
    def on_open() -> None:
        dc_open.set()
        dc.send('{"type": "ping"}')

    @dc.on("message")
    def on_message(msg: str) -> None:
        if '"pong"' in msg:
            got_pong.set()
        elif '"audio_drain"' in msg and '"test-turn-1"' in msg:
            got_drain.set()

    @client_pc.on("track")
    def on_track(track: MediaStreamTrack) -> None:
        async def consume_remote() -> None:
            for _ in range(35):
                frame = await track.recv()
                if isinstance(frame, av.AudioFrame):
                    arr = frame.to_ndarray().astype(np.float32)
                    received_energy.append(float(np.sqrt(np.mean(np.square(arr)))))

        asyncio.create_task(consume_remote())

    mic_track = _SineMicTrack()
    transceiver = client_pc.addTransceiver("audio", direction="sendrecv")
    transceiver.sender.replaceTrack(mic_track)

    offer = await client_pc.createOffer()
    await client_pc.setLocalDescription(offer)

    peer_id, answer, session = await manager.handle_offer(
        client_pc.localDescription.sdp,
        client_pc.localDescription.type,
    )
    await client_pc.setRemoteDescription(RTCSessionDescription(sdp=answer.sdp, type=answer.type))

    try:
        await asyncio.wait_for(dc_open.wait(), timeout=5.0)
        await asyncio.wait_for(got_pong.wait(), timeout=5.0)

        # Verify client mic RTP stream arrives into server's 16 kHz ring buffer
        session.incoming_audio.mark_speech_start(preroll_s=0.1)
        await asyncio.sleep(0.25)
        utterance, dur_s = session.incoming_audio.extract_utterance()
        assert dur_s >= 0.12
        assert utterance.dtype == np.float32
        assert float(np.sqrt(np.mean(np.square(utterance)))) > 0.01

        # Push a 24 kHz synthetic speech burst into AssistantAudioStreamTrack and verify
        # client receives non-silent 48 kHz Opus RTP frames + audio_drain event
        t = np.arange(int(24000 * 0.25), dtype=np.float32) / 24000.0
        synth_24k = (0.4 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
        session.assistant_audio.push_waveform("test-turn-1", synth_24k, sample_rate=24000)
        session.assistant_audio.mark_turn_end("test-turn-1")

        await asyncio.wait_for(got_drain.wait(), timeout=5.0)
        await asyncio.sleep(0.15)
        assert any(e > 500.0 for e in received_energy), f"Expected non-silent RTP audio, got max={max(received_energy or [0])}"
        assert session.assistant_audio.stats["speech_frames_sent"] >= 10
    finally:
        mic_track.stop()
        await client_pc.close()
        await manager.close_peer(peer_id)


@pytest.mark.asyncio
async def test_assistant_audio_track_clear_stops_immediately() -> None:
    track = AssistantAudioStreamTrack()
    wav = np.full(24000, 0.3, dtype=np.float32)
    track.push_waveform("t1", wav, sample_rate=24000)
    assert track.stats["queued_chunks"] == 1
    track.clear()
    assert track.stats["queued_chunks"] == 0
    assert track.stats["buffered_samples"] == 0
    frame = await track.recv()
    assert frame.sample_rate == 48000
    assert frame.samples == 960
    assert int(np.max(np.abs(frame.to_ndarray()))) == 0
    track.stop()


@pytest.mark.asyncio
async def test_webrtc_binary_audio_datachannel_lossless_24k_streaming() -> None:
    import struct

    manager = WebRTCPeerManager()
    client_pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
    events_dc = client_pc.createDataChannel("events", ordered=True)
    audio_dc = client_pc.createDataChannel("audio", ordered=True)

    audio_open = asyncio.Event()
    got_complete = asyncio.Event()
    received_slices: list[bytes] = []
    meta_out: list[tuple[int, int]] = []

    @audio_dc.on("open")
    def on_audio_open() -> None:
        audio_open.set()

    @audio_dc.on("message")
    def on_audio_msg(data: bytes) -> None:
        seq, sr, is_final = struct.unpack("<III", data[:12])
        received_slices.append(data[12:])
        if is_final == 1:
            meta_out.append((seq, sr))
            got_complete.set()

    client_pc.addTransceiver("audio", direction="sendrecv")
    offer = await client_pc.createOffer()
    await client_pc.setLocalDescription(offer)

    peer_id, answer, session = await manager.handle_offer(
        client_pc.localDescription.sdp,
        client_pc.localDescription.type,
    )
    await client_pc.setRemoteDescription(RTCSessionDescription(sdp=answer.sdp, type=answer.type))

    try:
        await asyncio.wait_for(audio_open.wait(), timeout=5.0)
        # Wait briefly for server on_datachannel("audio") to attach
        for _ in range(20):
            if session.audio_channel is not None and session.audio_channel.readyState == "open":
                break
            await asyncio.sleep(0.05)

        t = np.arange(12000, dtype=np.float32) / 24000.0
        wav = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        sent = session.send_audio_pcm_chunk(0, wav, sample_rate=24000)
        assert sent is True

        await asyncio.wait_for(got_complete.wait(), timeout=5.0)
        assert meta_out == [(0, 24000)]
        pcm_bytes = b"".join(received_slices)
        pcm_int16 = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        assert pcm_int16.size == 12000
        # Verify 100% lossless full amplitude (same RMS as input WAV — zero WebRTC attenuation!)
        in_rms = float(np.sqrt(np.mean(np.square(wav))))
        out_rms = float(np.sqrt(np.mean(np.square(pcm_int16))))
        assert abs(in_rms - out_rms) < 0.002
    finally:
        _ = events_dc
        await client_pc.close()
        await manager.close_peer(peer_id)


@pytest.mark.asyncio
async def test_webrtc_datachannel_only_no_audio_transceiver_mic_and_audio_streaming() -> None:
    """Verify DataChannel-only WebRTC peer (events + audio + mic, NO m=audio transceiver)
    avoids OS call-mode ducking while streaming live 16 kHz mic PCM and 24 kHz TTS PCM losslessly."""
    import struct

    manager = WebRTCPeerManager()
    client_pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
    events_dc = client_pc.createDataChannel("events", ordered=True)
    audio_dc = client_pc.createDataChannel("audio", ordered=True)
    mic_dc = client_pc.createDataChannel("mic", ordered=True)

    all_open = asyncio.Event()
    got_audio = asyncio.Event()
    open_count = 0
    received_slices: list[bytes] = []

    def mark_open() -> None:
        nonlocal open_count
        open_count += 1
        if open_count >= 3:
            all_open.set()

    events_dc.on("open", mark_open)
    audio_dc.on("open", mark_open)
    mic_dc.on("open", mark_open)

    @audio_dc.on("message")
    def on_audio_msg(data: bytes) -> None:
        _seq, _sr, is_final = struct.unpack("<III", data[:12])
        received_slices.append(data[12:])
        if is_final == 1:
            got_audio.set()

    # Deliberately NO client_pc.addTransceiver("audio") — DataChannel-only SDP!
    offer = await client_pc.createOffer()
    await client_pc.setLocalDescription(offer)
    assert "m=audio" not in client_pc.localDescription.sdp

    peer_id, answer, session = await manager.handle_offer(
        client_pc.localDescription.sdp,
        client_pc.localDescription.type,
    )
    assert "m=audio" not in answer.sdp
    await client_pc.setRemoteDescription(RTCSessionDescription(sdp=answer.sdp, type=answer.type))

    try:
        await asyncio.wait_for(all_open.wait(), timeout=5.0)
        for _ in range(20):
            if (
                session.audio_channel is not None
                and session.audio_channel.readyState == "open"
                and session.mic_channel is not None
                and session.mic_channel.readyState == "open"
            ):
                break
            await asyncio.sleep(0.05)

        # Stream 10 frames of 16 kHz mono PCM16 (10 * 512 = 5120 samples = 0.32s) over 'mic' DC
        session.incoming_audio.mark_speech_start(preroll_s=0.1)
        t_mic = np.arange(512, dtype=np.float32) / 16000.0
        mic_frame = (0.3 * np.sin(2.0 * np.pi * 440.0 * t_mic) * 32767.0).astype("<i2").tobytes()
        for _ in range(10):
            mic_dc.send(mic_frame)
            await asyncio.sleep(0.01)

        await asyncio.sleep(0.08)
        utterance, dur_s = session.incoming_audio.extract_utterance()
        assert dur_s >= 0.25
        assert float(np.sqrt(np.mean(np.square(utterance)))) > 0.15

        # Stream 24 kHz TTS audio back over 'audio' DC at full lossless amplitude
        t_tts = np.arange(6000, dtype=np.float32) / 24000.0
        tts_wav = (0.4 * np.sin(2.0 * np.pi * 330.0 * t_tts)).astype(np.float32)
        assert session.send_audio_pcm_chunk(0, tts_wav, sample_rate=24000) is True
        await asyncio.wait_for(got_audio.wait(), timeout=5.0)
        pcm_int16 = np.frombuffer(b"".join(received_slices), dtype="<i2").astype(np.float32) / 32768.0
        assert pcm_int16.size == 6000
        assert abs(float(np.sqrt(np.mean(np.square(tts_wav)))) - float(np.sqrt(np.mean(np.square(pcm_int16))))) < 0.002
    finally:
        await client_pc.close()
        await manager.close_peer(peer_id)


def test_speech_clarity_filters_noisy_or_unclear_background_chatter() -> None:
    from app.services.stt_service import assess_speech_clarity

    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr

    # Clean near-field speech (silent margins + loud foreground voice)
    clear_wave = np.zeros(sr, dtype=np.float32)
    clear_wave[sr // 4 : (3 * sr) // 4] = 0.12 * np.sin(2.0 * np.pi * 220.0 * t[: sr // 2])
    assert assess_speech_clarity(clear_wave, "எனக்கு டாக்டர் அப்பாயிண்ட்மென்ட் வேணும்", sr).is_clear is True
    assert assess_speech_clarity(clear_wave, "ஆம்", sr).is_clear is True
    assert assess_speech_clarity(clear_wave, "சரி", sr).is_clear is True
    assert assess_speech_clarity(clear_wave, "25", sr).is_clear is True
    assert assess_speech_clarity(clear_wave, "8", sr).is_clear is True

    # Single-letter noise fragment rejected
    frag = assess_speech_clarity(clear_wave, "ம்", sr)
    assert frag.is_clear is False
    assert frag.reason == "garbled_fragment"

    # Empty transcript rejected
    empty = assess_speech_clarity(clear_wave, "", sr)
    assert empty.is_clear is False
    assert empty.reason == "empty_transcript"

    # Distant quiet surrounding voice rejected
    quiet_wave = 0.006 * np.sin(2.0 * np.pi * 220.0 * t)
    quiet = assess_speech_clarity(quiet_wave, "என்ன சொல்றாங்க", sr)
    assert quiet.is_clear is False
    assert quiet.reason == "too_quiet"

    # Constant flat room chatter / low SNR rejected
    rng = np.random.default_rng(42)
    noisy_wave = (rng.standard_normal(sr) * 0.022).astype(np.float32)
    noisy = assess_speech_clarity(noisy_wave, "அது வந்து", sr)
    assert noisy.is_clear is False
    assert noisy.reason == "noisy_background"
