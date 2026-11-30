"""Real-time WebRTC voice streaming engine powered by aiortc.

Architecture:
- Downstream (Assistant -> Client): AssistantAudioStreamTrack emits 48 kHz mono 20 ms
  PCM frames over WebRTC RTP/Opus directly from the 2–3 word streaming Rasa-13 TTS pipeline.
- Upstream (Client -> Assistant): IncomingAudioRingBuffer continuously consumes the client's
  live WebRTC microphone audio track, resampling to 16 kHz mono float32 for instant zero-upload
  IndicConformer STT triggered by Silero VAD speech_start / speech_end markers.
- Control & Text Events: Ordered RTCDataChannel ("events") carries transcript, streaming
  Gemma 4 E2B deltas, state updates, metrics, and instant barge-in cancellation.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import struct
import time
import uuid
from collections import OrderedDict, deque
from fractions import Fraction
from typing import Any, Callable, Coroutine, Deque, Dict, List, Optional, Tuple

import av
import aioice.ice as _aioice_ice
import numpy as np
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCDataChannel,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.sdp import candidate_from_sdp
from scipy.signal import resample_poly

# Ensure local-first loopback (127.0.0.1) is always gathered as an ICE host candidate alongside
# LAN interfaces so WebRTC connects reliably even completely offline or in localhost-only setups.
_ORIG_GET_HOST_ADDRESSES = _aioice_ice.get_host_addresses


def _local_first_get_host_addresses(use_ipv4: bool, use_ipv6: bool) -> List[str]:
    addresses = list(_ORIG_GET_HOST_ADDRESSES(use_ipv4, use_ipv6))
    if use_ipv4 and "127.0.0.1" not in addresses:
        addresses.append("127.0.0.1")
    return addresses


_aioice_ice.get_host_addresses = _local_first_get_host_addresses

from app.audio.processing import AudioValidationError, encode_wav_bytes, validate_and_prepare_pcm16k
from app.config import Settings, get_settings
from app.services.llm_service import LLMServiceError, get_llm_service
from app.services.pipeline_queue import get_inference_queue
from app.services.stt_service import STTServiceError, assess_speech_clarity, get_stt_service
from app.services.tamil_normalizer import extract_ready_streaming_phrases as _extract_ready_sentences
from app.services.tts_service import TTSServiceError, get_tts_service

logger = logging.getLogger(__name__)

WEBRTC_AUDIO_SAMPLE_RATE = 48000
WEBRTC_FRAME_DURATION_MS = 20
WEBRTC_SAMPLES_PER_FRAME = int(WEBRTC_AUDIO_SAMPLE_RATE * WEBRTC_FRAME_DURATION_MS / 1000)  # 960
WEBRTC_TIME_BASE = Fraction(1, WEBRTC_AUDIO_SAMPLE_RATE)

_CONTINUOUS_SENTENCE_END_RE = re.compile(r"([.!?।]+\s+|\n+)")


def _extract_continuous_sentences(
    buffer: str,
    *,
    min_words: int = 6,
    min_chars: int = 42,
    max_chars: int = 190,
) -> Tuple[List[str], str]:
    """Flush ONLY complete, natural sentences for Pocket TTS — never chopping on commas or mid-phrase.

    Keeping short opening fragments (e.g. 'சரிங்க.') attached to the following sentence prevents
    mid-reply pauses and lets Pocket TTS speak continuously like a normal human.
    """
    ready: List[str] = []
    remaining = buffer

    while remaining:
        m = _CONTINUOUS_SENTENCE_END_RE.search(remaining)
        if m:
            candidate = remaining[: m.end()].strip()
            rest = remaining[m.end() :]
            words = candidate.split()
            if len(words) >= min_words or len(candidate) >= min_chars:
                ready.append(candidate)
                remaining = rest
                continue
            # Short sentence (e.g. "சரிங்க."): wait until another sentence completes so they speak as one flow
            m2 = _CONTINUOUS_SENTENCE_END_RE.search(rest)
            if m2:
                combined = remaining[: m.end() + m2.end()].strip()
                ready.append(combined)
                remaining = rest[m2.end() :]
                continue
            break

        # Safety split only for very long unpunctuated monologues (>190 chars)
        if len(remaining) >= max_chars:
            last_space = remaining.rfind(" ", 0, max_chars)
            if last_space > 40:
                candidate = remaining[:last_space].strip()
                if candidate:
                    ready.append(candidate)
                    remaining = remaining[last_space:].lstrip()
                    continue
        break

    return ready, remaining


def resample_to_48k_int16(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Convert mono float32 waveform (e.g. 24 kHz Rasa-13 output) to 48 kHz int16 PCM."""
    w = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if w.size == 0:
        return np.zeros(0, dtype=np.int16)

    if sample_rate == WEBRTC_AUDIO_SAMPLE_RATE:
        out = w
    elif sample_rate == 24000:
        # Exact 2x polyphase upsampling (fast & crisp, <1 ms per chunk)
        out = resample_poly(w, 2, 1).astype(np.float32)
    elif sample_rate == 16000:
        out = resample_poly(w, 3, 1).astype(np.float32)
    else:
        ratio = WEBRTC_AUDIO_SAMPLE_RATE / float(sample_rate)
        target_len = max(1, int(round(w.size * ratio)))
        x_old = np.linspace(0.0, 1.0, num=w.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        out = np.interp(x_new, x_old, w).astype(np.float32)

    out = np.clip(out, -1.0, 1.0)
    return (out * 32767.0).astype(np.int16)


class AssistantAudioStreamTrack(MediaStreamTrack):
    """Live 48 kHz mono WebRTC outbound audio track fed by streaming Tamil TTS chunks."""

    kind = "audio"

    def __init__(
        self,
        on_turn_drained: Optional[Callable[[str], Coroutine[Any, Any, None]]] = None,
    ) -> None:
        super().__init__()
        self._on_turn_drained = on_turn_drained
        # Items are either ("audio", turn_id, np.ndarray[int16]) or ("end", turn_id, None)
        self._queue: Deque[Tuple[str, str, Optional[np.ndarray]]] = deque()
        self._current_buf: np.ndarray = np.zeros(0, dtype=np.int16)
        self._current_turn_id: Optional[str] = None
        self._start_time: Optional[float] = None
        self._timestamp: int = 0
        self._frames_sent: int = 0
        self._speech_frames_sent: int = 0
        # Stereo 48 kHz silence (2 channels x 960 samples) matches aiortc OpusEncoder natively with 0 dB pan loss
        self._silence_bytes: bytes = np.zeros(WEBRTC_SAMPLES_PER_FRAME * 2, dtype=np.int16).tobytes()

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "sample_rate": WEBRTC_AUDIO_SAMPLE_RATE,
            "frame_ms": WEBRTC_FRAME_DURATION_MS,
            "frames_sent": self._frames_sent,
            "speech_frames_sent": self._speech_frames_sent,
            "queued_chunks": len(self._queue),
            "buffered_samples": int(self._current_buf.size),
        }

    def push_waveform(self, turn_id: str, waveform: np.ndarray, sample_rate: int = 24000) -> int:
        """Upsample and enqueue a synthesized TTS waveform chunk for immediate RTP streaming."""
        pcm16 = resample_to_48k_int16(waveform, sample_rate)
        if pcm16.size > 0:
            self._queue.append(("audio", turn_id, pcm16))
        return int(pcm16.size)

    def mark_turn_end(self, turn_id: str) -> None:
        """Signal that no more audio chunks will arrive for this turn."""
        self._queue.append(("end", turn_id, None))

    def clear(self) -> None:
        """Immediately flush queued audio for instant (<20 ms) barge-in / cancellation."""
        self._queue.clear()
        self._current_buf = np.zeros(0, dtype=np.int16)
        self._current_turn_id = None

    def _pop_frame_pcm(self) -> Tuple[bytes, bool, List[str]]:
        """Pull exactly 960 int16 samples (20 ms), collecting any completed turn IDs."""
        drained_turns: List[str] = []
        collected: List[np.ndarray] = []
        needed = WEBRTC_SAMPLES_PER_FRAME
        has_speech = False

        while needed > 0:
            if self._current_buf.size > 0:
                take = min(needed, self._current_buf.size)
                collected.append(self._current_buf[:take])
                self._current_buf = self._current_buf[take:]
                needed -= take
                has_speech = True
                continue

            if not self._queue:
                break

            kind, turn_id, data = self._queue.popleft()
            if kind == "end":
                drained_turns.append(turn_id)
                if self._current_turn_id == turn_id:
                    self._current_turn_id = None
                continue

            if data is not None and data.size > 0:
                self._current_turn_id = turn_id
                self._current_buf = data

        # Drain any immediately following end-of-turn sentinels once buffer is empty
        while self._current_buf.size == 0 and self._queue and self._queue[0][0] == "end":
            _, turn_id, _ = self._queue.popleft()
            drained_turns.append(turn_id)
            if self._current_turn_id == turn_id:
                self._current_turn_id = None

        if not has_speech:
            return self._silence_bytes, False, drained_turns

        if needed > 0:
            collected.append(np.zeros(needed, dtype=np.int16))

        pcm = collected[0] if len(collected) == 1 else np.concatenate(collected)
        # Duplicate mono speech equally to L+R stereo so libswresample in aiortc OpusEncoder
        # does not apply -3 dB mono-to-stereo pan attenuation.
        stereo = np.empty(WEBRTC_SAMPLES_PER_FRAME * 2, dtype=np.int16)
        stereo[0::2] = pcm
        stereo[1::2] = pcm
        return stereo.tobytes(), True, drained_turns

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise Exception("AssistantAudioStreamTrack is not live")

        if self._start_time is None:
            self._start_time = time.monotonic()
            self._timestamp = 0
        else:
            self._timestamp += WEBRTC_SAMPLES_PER_FRAME
            wait_s = (self._start_time + self._timestamp / float(WEBRTC_AUDIO_SAMPLE_RATE)) - time.monotonic()
            if wait_s > 0:
                await asyncio.sleep(wait_s)
            elif wait_s < -0.5:
                # Re-sync monotonic clock if event loop stalled briefly
                self._start_time = time.monotonic() - (self._timestamp / float(WEBRTC_AUDIO_SAMPLE_RATE))

        pcm_bytes, has_speech, drained_turns = self._pop_frame_pcm()

        frame = av.AudioFrame(format="s16", layout="stereo", samples=WEBRTC_SAMPLES_PER_FRAME)
        frame.sample_rate = WEBRTC_AUDIO_SAMPLE_RATE
        frame.pts = self._timestamp
        frame.time_base = WEBRTC_TIME_BASE
        frame.planes[0].update(pcm_bytes)

        self._frames_sent += 1
        if has_speech:
            self._speech_frames_sent += 1

        if drained_turns and self._on_turn_drained is not None:
            for tid in drained_turns:
                asyncio.create_task(self._on_turn_drained(tid))

        return frame


class IncomingAudioRingBuffer:
    """Rolling 16 kHz mono float32 ring buffer fed by the client's live WebRTC mic track."""

    def __init__(self, sample_rate: int = 16000, max_seconds: float = 32.0) -> None:
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * max_seconds)
        self._chunks: Deque[np.ndarray] = deque()
        self._stored_samples: int = 0
        self._total_samples: int = 0
        self._speech_start_sample: Optional[int] = None
        self._frames_received: int = 0
        self._resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "frames_received": self._frames_received,
            "total_samples": self._total_samples,
            "buffered_seconds": round(self._stored_samples / float(self.sample_rate), 2),
        }

    def push_pcm16_bytes(self, pcm_bytes: bytes) -> None:
        """Ingest raw 16 kHz mono little-endian int16 PCM bytes from the WebRTC binary 'mic' DataChannel."""
        if not pcm_bytes or len(pcm_bytes) < 2:
            return
        self._frames_received += 1
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        pcm = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        if pcm.size == 0:
            return
        self._chunks.append(pcm)
        self._stored_samples += pcm.size
        self._total_samples += pcm.size

        while self._stored_samples > self.max_samples and self._chunks:
            dropped = self._chunks.popleft()
            self._stored_samples -= dropped.size

    def push_av_frame(self, frame: av.AudioFrame) -> None:
        """Resample incoming WebRTC Opus/PCM AudioFrame to 16 kHz mono float32 and append."""
        self._frames_received += 1
        resampled_frames = self._resampler.resample(frame)
        if not resampled_frames:
            return
        for rf in resampled_frames:
            arr = rf.to_ndarray()
            if arr.ndim > 1:
                arr = arr[0]
            pcm = np.asarray(arr, dtype=np.float32).reshape(-1)
            if pcm.size == 0:
                continue
            self._chunks.append(pcm)
            self._stored_samples += pcm.size
            self._total_samples += pcm.size

        while self._stored_samples > self.max_samples and self._chunks:
            dropped = self._chunks.popleft()
            self._stored_samples -= dropped.size

    def mark_speech_start(self, preroll_s: float = 0.35) -> None:
        preroll_samples = int(preroll_s * self.sample_rate)
        self._speech_start_sample = max(0, self._total_samples - preroll_samples)

    def extract_utterance(self, max_duration_s: float = 30.0) -> Tuple[np.ndarray, float]:
        """Slice audio from speech_start_sample (or recent buffer) up to now."""
        if not self._chunks or self._stored_samples == 0:
            return np.zeros(0, dtype=np.float32), 0.0

        full = np.concatenate(list(self._chunks)).astype(np.float32)
        buffer_start_sample = self._total_samples - full.size

        if self._speech_start_sample is not None:
            rel_start = max(0, self._speech_start_sample - buffer_start_sample)
        else:
            # Default to last 5 seconds if speech_start wasn't sent explicitly
            rel_start = max(0, full.size - int(5.0 * self.sample_rate))

        self._speech_start_sample = None
        segment = full[rel_start:]
        max_samples = int(max_duration_s * self.sample_rate)
        if segment.size > max_samples:
            segment = segment[-max_samples:]

        duration_s = float(segment.size) / float(self.sample_rate)
        return np.ascontiguousarray(segment, dtype=np.float32), duration_s


class WebRTCPeerSession:
    """Single client <-> assistant WebRTC session (RTP audio tracks + DataChannel pipeline)."""

    def __init__(self, peer_id: str, pc: RTCPeerConnection, settings: Settings) -> None:
        self.peer_id = peer_id
        self.pc = pc
        self.settings = settings
        self.created_at = time.time()

        self.assistant_audio = AssistantAudioStreamTrack(on_turn_drained=self._handle_audio_drained)
        self.incoming_audio = IncomingAudioRingBuffer(sample_rate=settings.stt_sample_rate)
        self.data_channel: Optional[RTCDataChannel] = None
        self.audio_channel: Optional[RTCDataChannel] = None
        self.mic_channel: Optional[RTCDataChannel] = None

        self._active_task: Optional[asyncio.Task[None]] = None
        self._active_cancel: Optional[asyncio.Event] = None
        self._incoming_track_task: Optional[asyncio.Task[None]] = None
        self._pending_audio_chunks: Dict[str, Dict[str, Any]] = {}
        self._replay_wavs: "OrderedDict[str, bytes]" = OrderedDict()
        self._closed = False

    def get_status(self) -> Dict[str, Any]:
        return {
            "peer_id": self.peer_id,
            "connection_state": self.pc.connectionState,
            "ice_connection_state": self.pc.iceConnectionState,
            "ice_gathering_state": self.pc.iceGatheringState,
            "signaling_state": self.pc.signalingState,
            "data_channel_state": self.data_channel.readyState if self.data_channel else "none",
            "audio_channel_state": self.audio_channel.readyState if self.audio_channel else "none",
            "mic_channel_state": self.mic_channel.readyState if self.mic_channel else "none",
            "outbound_audio": self.assistant_audio.stats,
            "inbound_audio": self.incoming_audio.stats,
            "age_s": round(time.time() - self.created_at, 1),
        }

    def get_replay_wav(self, turn_id: str) -> Optional[bytes]:
        return self._replay_wavs.get(turn_id)

    def _store_replay_wav(self, turn_id: str, wav_bytes: bytes) -> None:
        self._replay_wavs[turn_id] = wav_bytes
        self._replay_wavs.move_to_end(turn_id)
        while len(self._replay_wavs) > 6:
            self._replay_wavs.popitem(last=False)

    def send_event(self, payload: Dict[str, Any]) -> bool:
        dc = self.data_channel
        if dc is None or dc.readyState != "open":
            return False
        try:
            dc.send(json.dumps(payload, ensure_ascii=False))
            return True
        except Exception as exc:
            logger.debug("WebRTC DataChannel send failed (%s): %s", self.peer_id, exc)
            return False

    async def _handle_audio_drained(self, turn_id: str) -> None:
        self.send_event({"type": "audio_drain", "turn_id": turn_id})

    def attach_mic_channel(self, channel: RTCDataChannel) -> None:
        """Attach binary WebRTC DataChannel ('mic') streaming live 16 kHz mono PCM16 frames from client mic."""
        self.mic_channel = channel
        logger.info("WebRTC binary mic DataChannel '%s' attached for peer %s", channel.label, self.peer_id)

        @channel.on("message")
        def on_mic_bytes(data: Any) -> None:
            if isinstance(data, (bytes, bytearray)):
                self.incoming_audio.push_pcm16_bytes(bytes(data))

    def attach_audio_channel(self, channel: RTCDataChannel) -> None:
        """Attach dedicated binary WebRTC DataChannel ('audio') for full-volume lossless 24 kHz PCM streaming."""
        self.audio_channel = channel
        logger.info("WebRTC binary audio DataChannel '%s' attached for peer %s", channel.label, self.peer_id)

    def send_audio_pcm_chunk(self, seq: int, waveform: np.ndarray, sample_rate: int = 24000) -> bool:
        """Stream a 24 kHz PCM16 waveform chunk over the WebRTC binary 'audio' DataChannel."""
        ch = self.audio_channel
        if ch is None or ch.readyState != "open":
            return False
        w = np.clip(np.asarray(waveform, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pcm_bytes = (w * 32767.0).astype("<i2").tobytes()
        if not pcm_bytes:
            return False
        slice_size = 12000  # Safe SCTP binary chunk size (well under 16 KB)
        total = len(pcm_bytes)
        try:
            for offset in range(0, total, slice_size):
                piece = pcm_bytes[offset : offset + slice_size]
                is_final = 1 if (offset + slice_size >= total) else 0
                header = struct.pack("<III", int(seq), int(sample_rate), is_final)
                ch.send(header + piece)
            return True
        except Exception as exc:
            logger.warning("WebRTC binary audio send failed (%s): %s", self.peer_id, exc)
            return False

    def attach_data_channel(self, channel: RTCDataChannel) -> None:
        self.data_channel = channel
        logger.info("WebRTC DataChannel '%s' attached for peer %s", channel.label, self.peer_id)

        @channel.on("open")
        def on_open() -> None:
            self.send_event({
                "type": "webrtc_ready",
                "peer_id": self.peer_id,
                "audio_sample_rate": WEBRTC_AUDIO_SAMPLE_RATE,
            })

        @channel.on("message")
        def on_message(raw: Any) -> None:
            if isinstance(raw, bytes):
                try:
                    raw = raw.decode("utf-8")
                except Exception:
                    return
            if not isinstance(raw, str):
                return
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                self.send_event({"type": "error", "code": "BAD_JSON", "message": "Malformed DataChannel JSON."})
                return
            asyncio.create_task(self._handle_control_message(msg))

    def attach_incoming_audio_track(self, track: MediaStreamTrack) -> None:
        """Continuously consume client's live WebRTC microphone track into IncomingAudioRingBuffer."""
        if self._incoming_track_task is not None and not self._incoming_track_task.done():
            self._incoming_track_task.cancel()

        async def _consume() -> None:
            logger.info("Started ingesting live WebRTC client audio track for peer %s", self.peer_id)
            try:
                while not self._closed:
                    frame = await track.recv()
                    if isinstance(frame, av.AudioFrame):
                        self.incoming_audio.push_av_frame(frame)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.info("WebRTC client audio track ended for peer %s (%s)", self.peer_id, exc)

        self._incoming_track_task = asyncio.create_task(_consume())

    async def cancel_active_turn(self) -> None:
        self.assistant_audio.clear()
        if self._active_cancel is not None:
            self._active_cancel.set()
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
            try:
                await self._active_task
            except (asyncio.CancelledError, Exception):
                pass
        self._active_task = None
        self._active_cancel = None

    async def _handle_control_message(self, msg: Dict[str, Any]) -> None:
        msg_type = msg.get("type")

        if msg_type == "ping":
            self.send_event({"type": "pong", "ts": time.time(), "peer_id": self.peer_id})
            return

        if msg_type == "cancel":
            await self.cancel_active_turn()
            self.send_event({"type": "cancelled"})
            self.send_event({"type": "state", "state": "IDLE"})
            return

        if msg_type == "speech_start":
            # Natural barge-in: immediately silence assistant audio track when user begins speaking
            if self._active_task is not None and not self._active_task.done():
                await self.cancel_active_turn()
            else:
                self.assistant_audio.clear()
            preroll_s = float(msg.get("preroll_ms", 350)) / 1000.0
            self.incoming_audio.mark_speech_start(preroll_s=max(0.1, min(1.5, preroll_s)))
            return

        if msg_type == "audio_chunk":
            # Optional chunked DataChannel fallback for non-RTP audio payloads (>16 KB)
            turn_id = str(msg.get("turn_id") or "")
            if not turn_id:
                return
            entry = self._pending_audio_chunks.setdefault(
                turn_id,
                {"chunks": [], "meta": msg},
            )
            data_piece = msg.get("chunk") or ""
            entry["chunks"].append(str(data_piece))
            if msg.get("is_final"):
                full_b64 = "".join(entry["chunks"])
                meta = entry["meta"]
                self._pending_audio_chunks.pop(turn_id, None)
                combined_msg = {
                    "type": "audio_utterance",
                    "turn_id": turn_id,
                    "audio_base64": full_b64,
                    "content_type": meta.get("content_type"),
                    "sample_rate": meta.get("sample_rate"),
                    "history": msg.get("history") or meta.get("history") or [],
                    "settings": msg.get("settings") or meta.get("settings") or {},
                }
                await self.cancel_active_turn()
                self._active_cancel = asyncio.Event()
                self._active_task = asyncio.create_task(self._run_turn(combined_msg, self._active_cancel))
            return

        if msg_type in ("speech_end", "audio_utterance", "text_message"):
            await self.cancel_active_turn()
            self._active_cancel = asyncio.Event()
            self._active_task = asyncio.create_task(self._run_turn(msg, self._active_cancel))
            return

        self.send_event({
            "type": "error",
            "code": "UNKNOWN_MESSAGE_TYPE",
            "message": f"Unsupported WebRTC DataChannel message type: {msg_type}",
        })

    async def _run_turn(self, msg: Dict[str, Any], cancel_event: asyncio.Event) -> None:
        settings = self.settings
        stt = get_stt_service()
        llm = get_llm_service()
        tts = get_tts_service()
        queue = get_inference_queue()

        turn_id = str(msg.get("turn_id") or int(time.time() * 1000))
        history: List[Dict[str, str]] = msg.get("history") or []
        req_settings: Dict[str, Any] = msg.get("settings") or {}
        temperature = req_settings.get("temperature")
        max_tokens = req_settings.get("max_tokens")
        tts_mode = req_settings.get("tts_mode", "backend-onnx")
        speaker_id = req_settings.get("speaker_id", settings.tts_speaker_id)
        emotion_id = req_settings.get("emotion_id", settings.tts_emotion_id)
        raw_length_scale = req_settings.get("length_scale", settings.tts_length_scale)
        try:
            length_scale = max(0.5, min(2.0, float(raw_length_scale)))
        except (TypeError, ValueError):
            length_scale = settings.tts_length_scale
        voice_playback = bool(req_settings.get("voice_playback", True))
        low_memory = req_settings.get("low_memory_mode")
        if isinstance(low_memory, bool):
            settings.low_memory_mode = low_memory

        t_e2e_start = time.perf_counter()
        metrics: Dict[str, Any] = {"transport": "webrtc"}
        user_text = ""

        try:
            msg_type = msg.get("type")

            # Step 1: STT from live WebRTC RTP mic stream (speech_end) or fallback audio_utterance
            if msg_type in ("speech_end", "audio_utterance"):
                self.send_event({"type": "state", "turn_id": turn_id, "state": "PROCESSING_SPEECH"})
                waveform: Optional[np.ndarray] = None
                duration_s = 0.0

                if msg_type == "speech_end":
                    # Wait briefly (80 ms) for any trailing 20 ms RTP Opus packets in flight
                    await asyncio.sleep(0.08)
                    if cancel_event.is_set():
                        return
                    waveform, duration_s = self.incoming_audio.extract_utterance(
                        max_duration_s=settings.max_audio_duration_seconds
                    )
                    # Optional fallback if client included audio_base64 and RTP track had no samples
                    if waveform.size < int(settings.stt_sample_rate * 0.15) and msg.get("audio_base64"):
                        raw_bytes = base64.b64decode(msg["audio_base64"])
                        waveform, duration_s = validate_and_prepare_pcm16k(
                            raw_bytes,
                            max_bytes=settings.max_audio_upload_bytes,
                            max_duration_seconds=settings.max_audio_duration_seconds,
                            target_sr=settings.stt_sample_rate,
                            content_type=msg.get("content_type"),
                            raw_pcm_sample_rate=msg.get("sample_rate"),
                        )
                    elif waveform.size < int(settings.stt_sample_rate * 0.12):
                        self.send_event({
                            "type": "error",
                            "turn_id": turn_id,
                            "code": "EMPTY_SPEECH",
                            "message": "No WebRTC microphone audio was received. Please check your mic and try speaking again.",
                        })
                        self.send_event({"type": "state", "turn_id": turn_id, "state": "IDLE"})
                        return
                else:
                    b64_audio = msg.get("audio_base64") or ""
                    try:
                        raw_bytes = base64.b64decode(b64_audio)
                        waveform, duration_s = validate_and_prepare_pcm16k(
                            raw_bytes,
                            max_bytes=settings.max_audio_upload_bytes,
                            max_duration_seconds=settings.max_audio_duration_seconds,
                            target_sr=settings.stt_sample_rate,
                            content_type=msg.get("content_type"),
                            raw_pcm_sample_rate=msg.get("sample_rate"),
                        )
                    except (ValueError, AudioValidationError) as exc:
                        self.send_event({
                            "type": "error",
                            "turn_id": turn_id,
                            "code": "INVALID_AUDIO",
                            "message": str(exc),
                        })
                        self.send_event({"type": "state", "turn_id": turn_id, "state": "IDLE"})
                        return

                assert waveform is not None
                async with queue.acquire("stt"):
                    if cancel_event.is_set():
                        return
                    stt_res = await asyncio.to_thread(
                        stt.transcribe_waveform,
                        waveform,
                        settings.stt_sample_rate,
                    )

                user_text = stt_res.text.strip()
                metrics["stt_recognition_ms"] = stt_res.recognition_ms
                metrics["audio_duration_s"] = round(duration_s, 3)

                clarity = assess_speech_clarity(waveform, user_text, sample_rate=settings.stt_sample_rate)
                if not clarity.is_clear:
                    logger.info(
                        "Unclear speech detected (%s, rms=%.4f, snr=%.1fdB, text=%r) — asking user to repeat.",
                        clarity.reason,
                        clarity.active_rms,
                        clarity.snr_db,
                        user_text,
                    )
                    await self._respond_unclear_speech(
                        turn_id=turn_id,
                        reason=clarity.reason,
                        voice_playback=voice_playback,
                        tts_mode=tts_mode,
                        speaker_id=speaker_id,
                        emotion_id=emotion_id,
                        length_scale=length_scale,
                        metrics=metrics,
                        t_e2e_start=t_e2e_start,
                        cancel_event=cancel_event,
                    )
                    return

                self.send_event({
                    "type": "transcript",
                    "turn_id": turn_id,
                    "text": user_text,
                    "stt_recognition_ms": stt_res.recognition_ms,
                    "audio_duration_s": round(duration_s, 3),
                })
            else:
                user_text = (msg.get("text") or "").strip()
                if not user_text:
                    self.send_event({
                        "type": "error",
                        "turn_id": turn_id,
                        "code": "EMPTY_TEXT",
                        "message": "Message cannot be empty.",
                    })
                    return

            if cancel_event.is_set():
                return

            # Step 2: Streaming Gemma 4 E2B -> 2-3 Word Real-Time TTS -> Live WebRTC RTP Audio Track
            self.send_event({"type": "state", "turn_id": turn_id, "state": "GENERATING_RESPONSE"})
            reply_text = ""

            stream_backend_tts = voice_playback and tts_mode == "backend-onnx" and not settings.low_memory_mode
            tts_sentence_queue: Optional[asyncio.Queue[Optional[str]]] = (
                asyncio.Queue() if stream_backend_tts else None
            )
            tts_worker_task: Optional[asyncio.Task[None]] = None
            tts_total_gen_ms = 0.0
            tts_chunks_sent = 0
            used_binary_audio_dc = False
            replay_waveforms: List[np.ndarray] = []
            replay_sr = settings.tts_sample_rate

            async def _tts_webrtc_worker() -> None:
                nonlocal tts_total_gen_ms, tts_chunks_sent, replay_sr, used_binary_audio_dc
                assert tts_sentence_queue is not None
                if not tts.is_loaded and not cancel_event.is_set():
                    try:
                        await asyncio.to_thread(tts.load, True)
                    except TTSServiceError as load_err:
                        logger.warning("WebRTC TTS pre-warm failed: %s", load_err)
                seq = 0
                prev_ended_mid_sentence = False
                while True:
                    sentence = await tts_sentence_queue.get()
                    if sentence is None or cancel_event.is_set():
                        break
                    cleaned_sent = llm.clean_response_text(sentence)
                    if not cleaned_sent:
                        continue
                    try:
                        wav, sr, gen_ms, normalized = await asyncio.to_thread(
                            tts.synthesize_waveform,
                            cleaned_sent,
                            unload_after=False,
                            speaker_id=speaker_id,
                            emotion_id=emotion_id,
                            length_scale=length_scale,
                            is_continuation=prev_ended_mid_sentence,
                        )
                    except TTSServiceError as tts_err:
                        logger.warning("Skipping non-synthesizable WebRTC TTS chunk: %s", tts_err)
                        continue
                    if cancel_event.is_set():
                        break

                    prev_ended_mid_sentence = not cleaned_sent.rstrip().endswith((".", "?", "!", ",", "।"))
                    replay_sr = sr
                    replay_waveforms.append(wav)
                    tts_total_gen_ms += gen_ms
                    tts_chunks_sent += 1

                    if seq == 0:
                        self.send_event({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})

                    # Prefer lossless 24 kHz binary WebRTC 'audio' DataChannel (avoids OS/Chrome WebRTC
                    # voice-call attenuation and matches full Replay volume), falling back to RTP track.
                    sent_dc = self.send_audio_pcm_chunk(seq, wav, sample_rate=sr)
                    if sent_dc:
                        used_binary_audio_dc = True
                    else:
                        self.assistant_audio.push_waveform(turn_id, wav, sample_rate=sr)

                    self.send_event({
                        "type": "tts_stream_chunk",
                        "turn_id": turn_id,
                        "seq": seq,
                        "sample_rate": sr,
                        "duration_s": round(float(wav.size) / float(sr), 3),
                        "tts_generation_ms": gen_ms,
                        "via_binary_dc": sent_dc,
                    })
                    seq += 1

                if tts_chunks_sent > 0 and not used_binary_audio_dc and not cancel_event.is_set():
                    self.assistant_audio.mark_turn_end(turn_id)

            if stream_backend_tts:
                tts_worker_task = asyncio.create_task(_tts_webrtc_worker())

            sentence_buf = ""
            first_tts_chunk_pending = True
            try:
                async with queue.acquire("llm"):
                    async for ev in llm.stream_chat(
                        user_text,
                        history=history,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        cancel_event=cancel_event,
                    ):
                        if cancel_event.is_set():
                            return
                        if ev["type"] == "delta":
                            tok = ev["token"]
                            self.send_event({
                                "type": "llm_delta",
                                "turn_id": turn_id,
                                "token": tok,
                                "first_token_ms": ev["first_token_ms"],
                            })
                            if tts_sentence_queue is not None:
                                sentence_buf += tok
                                ready_sents, sentence_buf = _extract_continuous_sentences(sentence_buf)
                                for sent in ready_sents:
                                    first_tts_chunk_pending = False
                                    await tts_sentence_queue.put(sent)
                        elif ev["type"] == "done":
                            reply_text = ev["text"]
                            metrics["llm_first_token_ms"] = ev["first_token_ms"]
                            metrics["llm_completion_ms"] = ev["completion_ms"]

                if cancel_event.is_set():
                    return

                self.send_event({
                    "type": "llm_done",
                    "turn_id": turn_id,
                    "text": reply_text,
                    "metrics": metrics,
                })

                # Flush remaining tail text into real-time WebRTC TTS worker
                if tts_sentence_queue is not None and tts_worker_task is not None:
                    if sentence_buf.strip():
                        await tts_sentence_queue.put(sentence_buf.strip())
                    await tts_sentence_queue.put(None)
                    await tts_worker_task

                    replay_url: Optional[str] = None
                    if replay_waveforms:
                        merged_wav = np.concatenate(replay_waveforms).astype(np.float32)
                        wav_bytes = encode_wav_bytes(merged_wav, sample_rate=replay_sr)
                        self._store_replay_wav(turn_id, wav_bytes)
                        replay_url = f"/api/webrtc/replay/{self.peer_id}/{turn_id}"

                    metrics["tts_generation_ms"] = round(tts_total_gen_ms, 2)
                    metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                    self.send_event({
                        "type": "turn_complete",
                        "turn_id": turn_id,
                        "tts_chunks_sent": tts_chunks_sent,
                        "audio_via_webrtc": tts_chunks_sent > 0,
                        "audio_via_binary_dc": used_binary_audio_dc,
                        "replay_url": replay_url,
                        "metrics": metrics,
                    })
                    return
            finally:
                if tts_worker_task is not None and not tts_worker_task.done():
                    if tts_sentence_queue is not None:
                        await tts_sentence_queue.put(None)
                    tts_worker_task.cancel()
                    try:
                        await tts_worker_task
                    except (asyncio.CancelledError, Exception):
                        pass

            # Sequential Low-Memory Mode path (still streams synthesized audio over WebRTC RTP track!)
            if voice_playback and tts_mode == "backend-onnx" and reply_text:
                self.send_event({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})
                async with queue.acquire("tts"):
                    if cancel_event.is_set():
                        return
                    wav, sr, gen_ms, _ = await asyncio.to_thread(
                        tts.synthesize_waveform,
                        reply_text,
                        speaker_id=speaker_id,
                        emotion_id=emotion_id,
                        length_scale=length_scale,
                    )
                if cancel_event.is_set():
                    return

                sent_dc = self.send_audio_pcm_chunk(0, wav, sample_rate=sr)
                if not sent_dc:
                    self.assistant_audio.push_waveform(turn_id, wav, sample_rate=sr)
                    self.assistant_audio.mark_turn_end(turn_id)

                wav_bytes = encode_wav_bytes(wav, sample_rate=sr)
                self._store_replay_wav(turn_id, wav_bytes)
                replay_url = f"/api/webrtc/replay/{self.peer_id}/{turn_id}"

                metrics["tts_generation_ms"] = gen_ms
                metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                self.send_event({
                    "type": "turn_complete",
                    "turn_id": turn_id,
                    "tts_chunks_sent": 1,
                    "audio_via_webrtc": True,
                    "audio_via_binary_dc": sent_dc,
                    "replay_url": replay_url,
                    "metrics": metrics,
                })
            else:
                metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                self.send_event({
                    "type": "turn_complete",
                    "turn_id": turn_id,
                    "audio_via_webrtc": False,
                    "metrics": metrics,
                })

        except asyncio.CancelledError:
            self.assistant_audio.clear()
            self.send_event({"type": "cancelled", "turn_id": turn_id})
            raise
        except (STTServiceError, LLMServiceError, TTSServiceError) as exc:
            self.send_event({
                "type": "error",
                "turn_id": turn_id,
                "code": "MODEL_ERROR",
                "message": str(exc),
            })
            self.send_event({"type": "state", "turn_id": turn_id, "state": "ERROR"})
        except Exception as exc:
            logger.exception("Unexpected pipeline error in WebRTC session %s", self.peer_id)
            self.send_event({
                "type": "error",
                "turn_id": turn_id,
                "code": "INTERNAL_ERROR",
                "message": f"WebRTC pipeline error: {exc}",
            })
            self.send_event({"type": "state", "turn_id": turn_id, "state": "ERROR"})

    async def _respond_unclear_speech(
        self,
        *,
        turn_id: str,
        reason: str,
        voice_playback: bool,
        tts_mode: str,
        speaker_id: int,
        emotion_id: int,
        length_scale: float,
        metrics: Dict[str, Any],
        t_e2e_start: float,
        cancel_event: asyncio.Event,
    ) -> None:
        """Politely ask the user to repeat in casual friendly Tamil and wait for clear input."""
        if reason in ("noisy_background", "too_quiet"):
            reply_text = (
                "மன்னிச்சுக்கோங்க, சுத்தி சத்தம் இருக்கிறதால உங்க குரல் தெளிவா கேட்கல. "
                "இன்னொரு தடவை கொஞ்சம் தெளிவா சொல்ல முடியுமா?"
            )
        else:
            reply_text = (
                "மன்னிச்சுக்கோங்க, நீங்க சொன்னது தெளிவா கேட்கல. "
                "இன்னொரு தடவை கொஞ்சம் தெளிவா சொல்றீங்களா?"
            )

        self.send_event({
            "type": "llm_done",
            "turn_id": turn_id,
            "text": reply_text,
            "clarification": True,
            "metrics": metrics,
        })

        if cancel_event.is_set():
            return

        if voice_playback and tts_mode == "backend-onnx":
            tts = get_tts_service()
            queue = get_inference_queue()
            self.send_event({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})
            async with queue.acquire("tts"):
                if cancel_event.is_set():
                    return
                wav, sr, gen_ms, _ = await asyncio.to_thread(
                    tts.synthesize_waveform,
                    reply_text,
                    unload_after=self.settings.low_memory_mode,
                    speaker_id=speaker_id,
                    emotion_id=emotion_id,
                    length_scale=length_scale,
                )
            if cancel_event.is_set():
                return

            sent_dc = self.send_audio_pcm_chunk(0, wav, sample_rate=sr)
            if not sent_dc:
                self.assistant_audio.push_waveform(turn_id, wav, sample_rate=sr)
                self.assistant_audio.mark_turn_end(turn_id)

            wav_bytes = encode_wav_bytes(wav, sample_rate=sr)
            self._store_replay_wav(turn_id, wav_bytes)
            replay_url = f"/api/webrtc/replay/{self.peer_id}/{turn_id}"

            metrics["tts_generation_ms"] = gen_ms
            metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
            self.send_event({
                "type": "turn_complete",
                "turn_id": turn_id,
                "tts_chunks_sent": 1,
                "audio_via_webrtc": True,
                "audio_via_binary_dc": sent_dc,
                "replay_url": replay_url,
                "clarification": True,
                "metrics": metrics,
            })
        else:
            metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
            self.send_event({
                "type": "turn_complete",
                "turn_id": turn_id,
                "audio_via_webrtc": False,
                "clarification": True,
                "metrics": metrics,
            })

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self.cancel_active_turn()
        if self._incoming_track_task is not None and not self._incoming_track_task.done():
            self._incoming_track_task.cancel()
            try:
                await self._incoming_track_task
            except (asyncio.CancelledError, Exception):
                pass
        self.assistant_audio.stop()
        try:
            await self.pc.close()
        except Exception:
            pass
        self._replay_wavs.clear()


class WebRTCPeerManager:
    """Manages WebRTC signaling, ICE negotiation, and active peer sessions."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._peers: Dict[str, WebRTCPeerSession] = {}
        self._lock = asyncio.Lock()

    def build_rtc_configuration(self) -> RTCConfiguration:
        ice_servers: List[RTCIceServer] = []
        for entry in self.settings.webrtc_ice_servers:
            ice_servers.append(
                RTCIceServer(
                    urls=entry["urls"],
                    username=entry.get("username"),
                    credential=entry.get("credential"),
                )
            )
        return RTCConfiguration(iceServers=ice_servers)

    def get_ice_config_payload(self) -> Dict[str, Any]:
        return {
            "iceServers": self.settings.webrtc_ice_servers,
            "signaling": {
                "ws": "/ws/webrtc/signal",
                "http_offer": "/api/webrtc/offer",
                "http_ice": "/api/webrtc/ice-candidate",
            },
            "audio": {
                "sample_rate": WEBRTC_AUDIO_SAMPLE_RATE,
                "frame_ms": WEBRTC_FRAME_DURATION_MS,
                "codec_preferred": "opus",
            },
        }

    def get_peer(self, peer_id: str) -> Optional[WebRTCPeerSession]:
        return self._peers.get(peer_id)

    def get_status(self) -> Dict[str, Any]:
        return {
            "active_peers": len(self._peers),
            "ice_servers": self.settings.webrtc_ice_servers,
            "peers": [p.get_status() for p in self._peers.values()],
        }

    async def handle_offer(
        self,
        sdp: str,
        sdp_type: str = "offer",
        *,
        peer_id: Optional[str] = None,
    ) -> Tuple[str, RTCSessionDescription, WebRTCPeerSession]:
        """Process a client SDP offer, attach bidirectional audio + DataChannel, return SDP answer."""
        if peer_id and peer_id in self._peers:
            await self.close_peer(peer_id)

        assigned_id = peer_id or f"peer-{uuid.uuid4().hex[:12]}"
        pc = RTCPeerConnection(configuration=self.build_rtc_configuration())
        session = WebRTCPeerSession(assigned_id, pc, self.settings)

        async with self._lock:
            self._peers[assigned_id] = session

        @pc.on("datachannel")
        def on_datachannel(channel: RTCDataChannel) -> None:
            if channel.label == "audio":
                session.attach_audio_channel(channel)
            elif channel.label == "mic":
                session.attach_mic_channel(channel)
            else:
                session.attach_data_channel(channel)

        @pc.on("track")
        def on_track(track: MediaStreamTrack) -> None:
            if track.kind == "audio":
                session.attach_incoming_audio_track(track)

        @pc.on("connectionstatechange")
        async def on_connectionstatechange() -> None:
            state = pc.connectionState
            logger.info("WebRTC peer %s connection state -> %s", assigned_id, state)
            if state in ("failed", "closed"):
                await self.close_peer(assigned_id)

        offer = RTCSessionDescription(sdp=sdp, type=sdp_type)
        await pc.setRemoteDescription(offer)

        # Only bind AssistantAudioStreamTrack when the client SDP actually negotiated an m=audio
        # media line; DataChannel-only browser peers avoid triggering OS WebRTC call-mode ducking!
        audio_transceiver = next(
            (t for t in pc.getTransceivers() if t.kind == "audio"),
            None,
        )
        if audio_transceiver is not None:
            audio_transceiver.sender.replaceTrack(session.assistant_audio)
            audio_transceiver.direction = "sendrecv"

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        # Wait briefly for ICE gathering if not already complete
        if pc.iceGatheringState != "complete":
            gather_done = asyncio.Event()

            @pc.on("icegatheringstatechange")
            def on_ice_gathering() -> None:
                if pc.iceGatheringState == "complete":
                    gather_done.set()

            try:
                await asyncio.wait_for(
                    gather_done.wait(),
                    timeout=self.settings.webrtc_ice_gather_timeout_seconds,
                )
            except asyncio.TimeoutError:
                logger.warning("ICE gathering timed out for peer %s; returning gathered candidates.", assigned_id)

        assert pc.localDescription is not None
        return assigned_id, pc.localDescription, session

    async def add_ice_candidate(
        self,
        peer_id: str,
        candidate: str,
        sdp_mid: Optional[str] = None,
        sdp_mline_index: Optional[int] = None,
    ) -> bool:
        """Apply a trickle ICE candidate from the client to its RTCPeerConnection."""
        session = self._peers.get(peer_id)
        if session is None:
            return False
        if not candidate:
            # Empty candidate marks end-of-candidates
            await session.pc.addIceCandidate(None)
            return True

        cand_str = candidate.strip()
        if cand_str.startswith("candidate:"):
            cand_str = cand_str[len("candidate:") :]
        try:
            ice_cand = candidate_from_sdp(cand_str)
            ice_cand.sdpMid = sdp_mid
            ice_cand.sdpMLineIndex = sdp_mline_index
            await session.pc.addIceCandidate(ice_cand)
            return True
        except Exception as exc:
            logger.debug("Ignoring unparseable ICE candidate for %s (%s): %s", peer_id, candidate, exc)
            return False

    async def close_peer(self, peer_id: str) -> bool:
        async with self._lock:
            session = self._peers.pop(peer_id, None)
        if session is None:
            return False
        await session.close()
        logger.info("Closed WebRTC peer %s", peer_id)
        return True

    async def close_all(self) -> None:
        async with self._lock:
            sessions = list(self._peers.values())
            self._peers.clear()
        if sessions:
            await asyncio.gather(*(s.close() for s in sessions), return_exceptions=True)
            logger.info("Closed all %d WebRTC peer sessions.", len(sessions))


_webrtc_manager: Optional[WebRTCPeerManager] = None


def get_webrtc_manager() -> WebRTCPeerManager:
    global _webrtc_manager
    if _webrtc_manager is None:
        _webrtc_manager = WebRTCPeerManager()
    return _webrtc_manager
