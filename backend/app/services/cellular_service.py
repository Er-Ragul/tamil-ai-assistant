"""Cellular SIM & Android SIP Trunk full-duplex voice gateway service.

Runs concurrently alongside the full-duplex Binary WebSocket web-call pipeline using the same
Parakeet STT, Qwen/Gemma LLM, Ninada v5.1.2 TTS, unified multi-persona prompt,
and persona-scoped n8n tools. Controlled live via `ENABLE_CELLULAR_CALLS` in `.env`.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import re
import struct
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
try:
    from scipy.signal import butter as _scipy_butter, resample_poly as _scipy_resample_poly, sosfilt as _scipy_sosfilt
    _HAS_SCIPY_SIGNAL = True
except Exception:
    _HAS_SCIPY_SIGNAL = False

from app.audio.processing import resample_to_16k
from app.config import Settings, get_settings, reload_env_settings
from app.models.manager import get_model_manager
from app.services.bluetooth_hfp_service import HostBluetoothHfpBridge, get_bluetooth_status
from app.services.conversation_logger import log_conversation_event
from app.services.conversation_memory import (
    AppointmentMemoryState,
    build_hospital_memory_state,
    is_explicit_goodbye,
    parse_state_templates,
)
from app.services.llm_service import TOOL_ACTION_CODES, get_llm_service
from app.services.pipeline_queue import get_inference_queue
from app.services.session_store import get_session_store
from app.services.stt_service import STTServiceError, assess_speech_clarity, get_stt_service
from app.services.n8n_webhook_service import get_n8n_approval_manager
from app.services.system_ops_service import get_system_ops_manager
from app.services.tamil_normalizer import detect_spoken_phone_language
from app.services.tts_service import TTSServiceError, get_tts_service

logger = logging.getLogger(__name__)

# Compact 8-byte binary audio framing sent to Android SIP bridge:
#   4-byte magic b"PCM2" + uint32 little-endian sample_rate + int16 mono PCM payload
PCM2_MAGIC = b"PCM2"


_TELEPHONY_HP_SOS_CACHE: Dict[int, np.ndarray] = {}


def resample_telephony(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Band-limited polyphase resampler for telephony output (24 kHz -> 16 kHz / 8 kHz) with zero aliasing."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if src_sr == dst_sr or arr.size == 0:
        return arr
    if _HAS_SCIPY_SIGNAL:
        g = math.gcd(int(src_sr), int(dst_sr))
        up = int(dst_sr) // g
        down = int(src_sr) // g
        out = _scipy_resample_poly(arr, up, down)
        return np.asarray(out, dtype=np.float32)
    ratio = float(dst_sr) / float(src_sr)
    out_len = max(1, int(round(arr.size * ratio)))
    x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def condition_telephony_audio(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply clean telephony vocal conditioning so Bluetooth HFP mSBC/CVSD & phone AGC sound warm and natural.

    - 100 Hz 2nd-order Butterworth high-pass removes low-frequency mud that triggers HFP codec pumping.
    - Gentle `-15.5 dBFS` RMS leveling + soft ceiling limiter (`0.84`) prevents mobile AGC distortion/dropouts.
    """
    w = np.asarray(samples, dtype=np.float32).reshape(-1)
    if w.size < 32:
        return w
    if _HAS_SCIPY_SIGNAL and sample_rate >= 8000:
        sos = _TELEPHONY_HP_SOS_CACHE.get(sample_rate)
        if sos is None:
            sos = _scipy_butter(2, 100.0 / (0.5 * float(sample_rate)), btype="highpass", output="sos")
            _TELEPHONY_HP_SOS_CACHE[sample_rate] = sos
        w = np.asarray(_scipy_sosfilt(sos, w), dtype=np.float32)
    # Gentle HFP-safe headroom (only attenuate overly hot slices; preserve natural quiet syllables & silence)
    active = w[np.abs(w) > 0.008]
    if active.size > 64:
        rms = float(np.sqrt(np.mean(np.square(active))))
        if rms > 0.175:
            w = w * (0.175 / rms)
    # Smooth soft-knee ceiling so HFP codec never hard-clips
    thresh = 0.68
    ceiling = 0.84
    abs_w = np.abs(w)
    over = abs_w > thresh
    if np.any(over):
        w = w.copy()
        w[over] = np.sign(w[over]) * (
            thresh + (ceiling - thresh) * np.tanh((abs_w[over] - thresh) / (ceiling - thresh))
        )
    return np.ascontiguousarray(w, dtype=np.float32)


def resample_linear(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Backwards-compatible alias delegating to anti-aliased `resample_telephony`."""
    return resample_telephony(samples, src_sr, dst_sr)


def encode_pcm2_packet(
    samples_f32: np.ndarray,
    sample_rate: int,
    *,
    target_sample_rate: Optional[int] = None,
) -> bytes:
    """Pack float32 mono waveform into `PCM2` binary packet for Android AudioTrack / SIP RTP."""
    out_sr = int(target_sample_rate or sample_rate)
    audio = resample_telephony(samples_f32, sample_rate, out_sr)
    audio = condition_telephony_audio(audio, out_sr)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    return PCM2_MAGIC + struct.pack("<I", out_sr) + pcm16.tobytes()


class _SharedSileroVADModel:
    """Thread-safe singleton loader for the local Silero VAD v5 ONNX session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session: Optional[ort.InferenceSession] = None
        self._load_attempted = False

    def get_session(self) -> Optional[ort.InferenceSession]:
        if self._session is not None:
            return self._session
        with self._lock:
            if self._session is not None or self._load_attempted:
                return self._session
            self._load_attempted = True
            try:
                model_path = get_model_manager().get_model_dir("silero_vad") / "onnx" / "model.onnx"
                if model_path.is_file():
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 1
                    opts.inter_op_num_threads = 1
                    self._session = ort.InferenceSession(
                        str(model_path),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    logger.info("Loaded server-side Silero VAD v5 ONNX for cellular calls from %s", model_path)
            except Exception as exc:
                logger.warning("Server-side Silero VAD unavailable, falling back to RMS VAD: %s", exc)
            return self._session


_shared_vad_model = _SharedSileroVADModel()


class CellularUtteranceVAD:
    """Per-call stateful Silero VAD v5 endpoint detector for 16 kHz mono PCM streams."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        threshold: float = 0.50,
        min_speech_ms: int = 250,
        silence_end_ms: int = 750,
        max_utterance_ms: int = 15000,
    ) -> None:
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.silence_end_ms = silence_end_ms
        self.max_utterance_ms = max_utterance_ms
        self._frame_samples = 512  # 32 ms at 16 kHz
        self._frame_ms = 32
        self._sr_arr = np.array(16000, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros(64, dtype=np.float32)
        self._remainder = np.zeros(0, dtype=np.float32)
        self._pre_roll: Deque[np.ndarray] = deque(maxlen=6)  # ~192 ms pre-speech cushion
        self._speech_frames: List[np.ndarray] = []
        self.in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0

    def _frame_prob(self, frame_512: np.ndarray) -> float:
        sess = _shared_vad_model.get_session()
        if sess is not None:
            inp = np.concatenate([self._ctx, frame_512])[None, :].astype(np.float32)
            self._ctx = frame_512[-64:].copy()
            out_prob, self._state = sess.run(
                ["output", "stateN"],
                {"input": inp, "state": self._state, "sr": self._sr_arr},
            )
            return float(out_prob[0, 0])
        # Fallback RMS energy VAD when Silero ONNX file is not cached
        rms = float(np.sqrt(np.mean(np.square(frame_512)) + 1e-12))
        return min(1.0, rms / 0.03)

    def push_pcm16(self, pcm16_bytes: bytes, *, input_sample_rate: int = 16000) -> Dict[str, Any]:
        """Feed incoming little-endian PCM16 bytes; returns VAD events & any completed 16 kHz utterance."""
        if not pcm16_bytes:
            return {"speech_started": False, "utterance": None, "max_prob": 0.0}

        n_samples = len(pcm16_bytes) // 2
        if n_samples <= 0:
            return {"speech_started": False, "utterance": None, "max_prob": 0.0}

        raw_i16 = np.frombuffer(pcm16_bytes[: n_samples * 2], dtype="<i2")
        audio = raw_i16.astype(np.float32) / 32768.0
        if input_sample_rate != 16000:
            audio = resample_to_16k(audio, input_sample_rate, 16000)

        buf = np.concatenate([self._remainder, audio]) if self._remainder.size else audio
        speech_started = False
        completed_utterance: Optional[np.ndarray] = None
        max_prob = 0.0

        offset = 0
        while offset + self._frame_samples <= buf.size:
            frame = buf[offset : offset + self._frame_samples]
            offset += self._frame_samples
            prob = self._frame_prob(frame)
            if prob > max_prob:
                max_prob = prob

            if prob >= self.threshold:
                if not self.in_speech:
                    self.in_speech = True
                    speech_started = True
                    self._speech_frames = list(self._pre_roll)
                    self._speech_ms = 0
                    self._silence_ms = 0
                self._speech_frames.append(frame)
                self._speech_ms += self._frame_ms
                self._silence_ms = 0
                if self._speech_ms >= self.max_utterance_ms:
                    completed_utterance = np.concatenate(self._speech_frames).astype(np.float32)
                    self.reset()
                    break
            else:
                if self.in_speech:
                    self._speech_frames.append(frame)
                    self._silence_ms += self._frame_ms
                    if self._silence_ms >= self.silence_end_ms:
                        if self._speech_ms >= self.min_speech_ms:
                            completed_utterance = np.concatenate(self._speech_frames).astype(np.float32)
                        self.reset()
                        break
                else:
                    self._pre_roll.append(frame)

        self._remainder = buf[offset:].copy() if offset < buf.size else np.zeros(0, dtype=np.float32)
        return {
            "speech_started": speech_started,
            "utterance": completed_utterance,
            "max_prob": round(max_prob, 3),
        }

    def flush(self) -> Optional[np.ndarray]:
        """Force-complete any buffered speech utterance (e.g., on explicit speech_end)."""
        if self.in_speech and self._speech_frames and self._speech_ms >= self.min_speech_ms:
            utt = np.concatenate(self._speech_frames).astype(np.float32)
            self.reset()
            return utt
        self.reset()
        return None


@dataclass
class CellularCallSession:
    """Manages one active cellular SIM / Android SIP Trunk call bridged to Tamil Voice AI."""

    call_id: str
    caller_number: str = "Unknown"
    transport: str = "cellular-ws"
    input_sample_rate: int = 16000
    output_sample_rate: int = 24000
    send_json: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None
    send_bytes: Optional[Callable[[bytes], Awaitable[None]]] = None
    created_at: float = field(default_factory=time.time)
    state: str = "CONNECTED"
    turn_count: int = 0
    history: List[Dict[str, str]] = field(default_factory=list)
    phone_digit_style: str = "en"
    is_ai_speaking: bool = False
    audio_bridge_mode: str = "app_ws"
    bt_bridge: Optional[HostBluetoothHfpBridge] = field(default=None, repr=False)
    vad: CellularUtteranceVAD = field(default_factory=CellularUtteranceVAD)
    _playback_ends_at: float = 0.0
    _was_playback_active: bool = False
    _active_task: Optional[asyncio.Task[None]] = field(default=None, repr=False)
    _active_cancel: Optional[asyncio.Event] = field(default=None, repr=False)
    _closed: bool = False

    @property
    def is_playback_active(self) -> bool:
        """True while TTS is synthesizing/emitting OR buffered audio is still playing out over HFP/WS."""
        bt_playing = bool(self.bt_bridge is not None and self.bt_bridge.is_active and self.bt_bridge.is_tx_playing)
        return self.is_ai_speaking or bt_playing or (time.monotonic() < self._playback_ends_at + 0.32)

    async def start_bluetooth_hfp(self, device_hint: str = "") -> bool:
        """Attach this cellular session directly to a paired Android phone's PipeWire Bluetooth HFP SCO nodes."""
        if self.bt_bridge is not None and self.bt_bridge.is_active:
            return True
        if self.bt_bridge is not None:
            await self.bt_bridge.stop()
            self.bt_bridge = None

        bridge = HostBluetoothHfpBridge(
            on_caller_pcm16=self._handle_bt_caller_pcm16,
            device_hint=device_hint,
            sample_rate=16000,
        )
        ok = await bridge.start(wait_timeout_s=4.0)
        if ok:
            self.bt_bridge = bridge
            self.audio_bridge_mode = "bluetooth_hfp"
            self.transport = "cellular-bluetooth-hfp"
            await self.emit_json({
                "type": "bluetooth_hfp_ready",
                "call_id": self.call_id,
                "source": bridge.source_name,
                "sink": bridge.sink_name,
            })
            return True
        self.audio_bridge_mode = "app_ws"
        return False

    async def _handle_bt_caller_pcm16(self, pcm16_16k: bytes) -> None:
        if self._closed:
            return
        if self.is_playback_active:
            self._was_playback_active = True
            return
        if self._was_playback_active:
            # Clear any stale pre-roll/echo state right as AI playback finishes
            self._was_playback_active = False
            self.vad.reset()
        vad_res = self.vad.push_pcm16(pcm16_16k, input_sample_rate=16000)
        if vad_res["speech_started"]:
            await self.emit_json({
                "type": "vad",
                "call_id": self.call_id,
                "speaking": True,
                "prob": vad_res["max_prob"],
            })
        utt = vad_res["utterance"]
        if utt is not None and utt.size > 0:
            await self.emit_json({"type": "vad", "call_id": self.call_id, "speaking": False})
            await self.cancel_active_turn()
            self.schedule_utterance(audio_16k=utt, voice_playback=True)

    async def emit_json(self, payload: Dict[str, Any]) -> None:
        if self._closed or self.send_json is None:
            return
        try:
            await self.send_json(payload)
        except Exception:
            pass

    async def emit_audio(self, samples_f32: np.ndarray, sample_rate: int) -> None:
        if self._closed or samples_f32.size == 0:
            return
        dur_s = float(samples_f32.size) / float(max(8000, int(sample_rate)))
        now = time.monotonic()
        if self.bt_bridge is not None and self.bt_bridge.is_active:
            bt_audio = resample_telephony(samples_f32, sample_rate, self.bt_bridge.sample_rate)
            bt_audio = condition_telephony_audio(bt_audio, self.bt_bridge.sample_rate)
            pcm16 = (np.clip(bt_audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            await self.bt_bridge.write_pcm16(pcm16)
            self._playback_ends_at = max(now + self.bt_bridge.queued_duration_s, self._playback_ends_at)
            return
        self._playback_ends_at = max(now, self._playback_ends_at) + dur_s
        if self.send_bytes is None:
            return
        try:
            packet = encode_pcm2_packet(
                samples_f32,
                sample_rate,
                target_sample_rate=self.output_sample_rate,
            )
            await self.send_bytes(packet)
        except Exception:
            pass

    async def wait_for_playback_drain(
        self,
        *,
        cancel_event: Optional[asyncio.Event] = None,
        tail_pad_s: float = 1.2,
    ) -> float:
        """Wait until all previously queued TTS audio has finished playing out over Bluetooth HFP / WS."""
        if self._closed:
            return 0.0
        now = time.monotonic()
        bt_rem = (
            self.bt_bridge.queued_duration_s
            if (self.bt_bridge is not None and self.bt_bridge.is_active)
            else 0.0
        )
        ends_at = max(self._playback_ends_at, now + bt_rem)
        if ends_at <= 0.0:
            return 0.0
        target = ends_at + max(0.0, tail_pad_s)
        t_start = now
        remaining = target - t_start
        if remaining <= 0.0:
            return 0.0
        logger.info(
            "Waiting %.2fs for cellular audio playback to finish before hangup on %s (mode=%s)",
            remaining,
            self.call_id,
            self.audio_bridge_mode,
        )
        while not self._closed:
            if cancel_event is not None and cancel_event.is_set():
                break
            if self.bt_bridge is not None and self.bt_bridge.is_active and self.bt_bridge.is_tx_playing:
                target = max(target, time.monotonic() + self.bt_bridge.queued_duration_s + max(0.0, tail_pad_s))
            left = target - time.monotonic()
            if left <= 0.0:
                break
            await asyncio.sleep(min(0.08, left))
        return round(time.monotonic() - t_start, 3)

    async def cancel_active_turn(self) -> None:
        self._playback_ends_at = 0.0
        if self.bt_bridge is not None:
            self.bt_bridge.clear_tx_queue()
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
        self.is_ai_speaking = False

    async def close(self) -> None:
        self._closed = True
        self.state = "CLOSED"
        get_system_ops_manager().clear_session(self.call_id)
        get_n8n_approval_manager().clear_session(self.call_id)
        await self.cancel_active_turn()
        if self.bt_bridge is not None:
            await self.bt_bridge.stop()
            self.bt_bridge = None

    def to_status_dict(self) -> Dict[str, Any]:
        return {
            "call_id": self.call_id,
            "caller_number": self.caller_number,
            "transport": self.transport,
            "audio_bridge_mode": self.audio_bridge_mode,
            "state": self.state,
            "turn_count": self.turn_count,
            "input_sample_rate": self.input_sample_rate,
            "output_sample_rate": self.output_sample_rate,
            "duration_s": round(time.time() - self.created_at, 1),
        }

    def schedule_greeting(self, *, turn_id: Optional[str] = None, voice_playback: bool = True) -> None:
        tid = turn_id or f"cell-greet-{int(time.time() * 1000)}"
        self._active_cancel = asyncio.Event()
        self._active_task = asyncio.create_task(
            self._run_greeting_turn(tid, self._active_cancel, voice_playback=voice_playback)
        )

    def schedule_utterance(
        self,
        *,
        audio_16k: Optional[np.ndarray] = None,
        text: Optional[str] = None,
        turn_id: Optional[str] = None,
        voice_playback: bool = True,
    ) -> None:
        tid = turn_id or f"cell-turn-{int(time.time() * 1000)}"
        self._active_cancel = asyncio.Event()
        self._active_task = asyncio.create_task(
            self._run_conversation_turn(
                tid,
                self._active_cancel,
                audio_16k=audio_16k,
                text=text,
                voice_playback=voice_playback,
            )
        )

    def schedule_silence_prompt(self, *, silence_count: int = 1, voice_playback: bool = True) -> None:
        tid = f"cell-sil-{int(time.time() * 1000)}"
        self._active_cancel = asyncio.Event()
        self._active_task = asyncio.create_task(
            self._run_silence_turn(tid, silence_count, self._active_cancel, voice_playback=voice_playback)
        )

    async def _speak_text(
        self,
        text: str,
        *,
        turn_id: str,
        cancel_event: asyncio.Event,
        settings: Settings,
        voice_playback: bool = True,
    ) -> tuple[int, float]:
        if not voice_playback or not text.strip() or cancel_event.is_set():
            return 0, 0.0
        tts = get_tts_service()
        queue = get_inference_queue()
        chunks_sent = 0
        total_gen_ms = 0.0
        self.is_ai_speaking = True
        self.state = "SPEAKING"
        await self.emit_json({"type": "state", "call_id": self.call_id, "turn_id": turn_id, "state": "SPEAKING"})
        try:
            loop = asyncio.get_running_loop()
            slice_q: asyncio.Queue[Optional[Tuple[np.ndarray, int, float]]] = asyncio.Queue()

            async with queue.acquire("tts"):
                if cancel_event.is_set():
                    return 0, 0.0

                def _produce_slices() -> None:
                    try:
                        pp = tts.create_streaming_preprocessor(force_lang="ta", ssml_mode="ninada")
                        clauses = pp.process_text(text)
                        if clauses:
                            for cl in clauses:
                                if cancel_event.is_set():
                                    break
                                for pcm_slice, sr_val, g_ms in tts.synthesize_preprocessed_clause(
                                    cl,
                                    speaker_id=settings.tts_speaker_id,
                                    emotion_id=settings.tts_emotion_id,
                                    length_scale=settings.tts_length_scale,
                                    cancel_check=cancel_event.is_set,
                                ):
                                    if cancel_event.is_set():
                                        break
                                    loop.call_soon_threadsafe(slice_q.put_nowait, (pcm_slice, sr_val, g_ms))
                        else:
                            for pcm_slice, sr_val, g_ms in tts.synthesize_waveform_stream(
                                text,
                                speaker_id=settings.tts_speaker_id,
                                emotion_id=settings.tts_emotion_id,
                                length_scale=settings.tts_length_scale,
                                phone_lang="en",
                                force_lang="ta",
                                cancel_check=cancel_event.is_set,
                            ):
                                if cancel_event.is_set():
                                    break
                                loop.call_soon_threadsafe(slice_q.put_nowait, (pcm_slice, sr_val, g_ms))
                    except TTSServiceError as exc:
                        logger.warning("Cellular TTS error on %s: %s", self.call_id, exc)
                    except Exception as exc:
                        logger.warning("Cellular TTS streaming error on %s: %s", self.call_id, exc)
                    finally:
                        loop.call_soon_threadsafe(slice_q.put_nowait, None)

                producer = asyncio.create_task(asyncio.to_thread(_produce_slices))
                try:
                    while True:
                        item = await slice_q.get()
                        if item is None or cancel_event.is_set():
                            break
                        chunk_wav, sr, gen_ms = item
                        total_gen_ms += gen_ms
                        await self.emit_audio(chunk_wav, sr)
                        chunks_sent += 1
                finally:
                    await producer
        except TTSServiceError as exc:
            logger.warning("Cellular TTS error on %s: %s", self.call_id, exc)
        finally:
            self.is_ai_speaking = False
            self.state = "LISTENING"
        return chunks_sent, total_gen_ms

    async def _run_greeting_turn(
        self,
        turn_id: str,
        cancel_event: asyncio.Event,
        *,
        voice_playback: bool = True,
    ) -> None:
        settings = reload_env_settings()
        llm = get_llm_service()
        session_store = get_session_store()
        t0 = time.perf_counter()
        try:
            active_persona = llm.tools_registry.get_active_persona()
            is_hospital = llm.is_hospital_booking_prompt(persona=active_persona)
            prompt_text = llm.prompt_manager.get_system_prompt(persona=active_persona)
            templates = parse_state_templates(prompt_text, persona=active_persona)
            ai_title = (settings.ai_title or "").strip()
            ai_name = (settings.ai_name or "").strip() or (
                ai_title if (ai_title and "hospital" not in ai_title.lower() and "voice ai" not in ai_title.lower()) else ""
            )
            if is_hospital:
                fallback_greetings = [
                    "வணக்கம்! Ragul Multi Speciality Hospital. உங்களுக்கு appointment book பண்ணணுமா?"
                ]
            elif ai_name:
                fallback_greetings = [
                    f"வணக்கம்! நான் {ai_name}. சொல்லுங்க, இன்னைக்கு உங்களுக்கு எப்படி help பண்ணலாம்?"
                ]
            else:
                fallback_greetings = [
                    "வணக்கம்! சொல்லுங்க, இன்னைக்கு உங்களுக்கு எப்படி help பண்ணலாம்?"
                ]
            greeting_pool = templates.get("Greeting") or fallback_greetings
            greeting_text = (
                random.choice(greeting_pool)
                .replace("{ai_name}", ai_name or ai_title or "Assistant")
                .replace("{ai_title}", ai_title or "Assistant")
            )

            if is_hospital:
                session_store.load_session(self.call_id, reset=True)
                session_store.save_assistant_turn(
                    self.call_id,
                    assistant_text=greeting_text,
                    action_code="BARE_GREETING",
                    hospital_introduced=True,
                    state_name="Greeting",
                )

            self.history.append({"role": "assistant", "content": greeting_text})
            await self.emit_json({
                "type": "llm_done",
                "call_id": self.call_id,
                "turn_id": turn_id,
                "text": greeting_text,
                "is_greeting": True,
                "persona": active_persona,
                "llm_model": llm.active_model_name,
            })

            chunks_sent, tts_gen_ms = await self._speak_text(
                greeting_text,
                turn_id=turn_id,
                cancel_event=cancel_event,
                settings=settings,
                voice_playback=voice_playback,
            )
            if cancel_event.is_set():
                return

            metrics = {
                "transport": self.transport,
                "tts_generation_ms": round(tts_gen_ms, 2),
                "end_to_end_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            log_conversation_event({
                "event": "greeting_complete",
                "peer_id": self.call_id,
                "caller_number": self.caller_number,
                "turn_id": turn_id,
                "persona": active_persona,
                "llm_model": llm.active_model_name,
                "assistant_text": greeting_text,
                "metrics": metrics,
            })
            await self.emit_json({
                "type": "turn_complete",
                "call_id": self.call_id,
                "turn_id": turn_id,
                "is_greeting": True,
                "end_session": False,
                "tts_chunks_sent": chunks_sent,
                "metrics": metrics,
            })
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Cellular greeting error on %s", self.call_id)
            await self.emit_json({"type": "error", "call_id": self.call_id, "code": "GREETING_ERROR", "message": str(exc)})

    async def _run_silence_turn(
        self,
        turn_id: str,
        silence_count: int,
        cancel_event: asyncio.Event,
        *,
        voice_playback: bool = True,
    ) -> None:
        settings = reload_env_settings()
        llm = get_llm_service()
        active_persona = llm.tools_registry.get_active_persona()
        prompt_text = llm.prompt_manager.get_system_prompt(persona=active_persona)
        templates = parse_state_templates(prompt_text, persona=active_persona)
        should_end = silence_count >= 3
        state_name = "Silence Prompt" if silence_count == 1 else ("Silence Followup" if silence_count == 2 else "Silence Hangup")
        pool = templates.get(state_name) or ["Hello, line-ல இருக்கீங்களா? சொல்லுங்க, நான் கேட்டுட்டு தான் இருக்கேன்."]
        reply = random.choice(pool)
        await self.emit_json({
            "type": "llm_done",
            "call_id": self.call_id,
            "turn_id": turn_id,
            "text": reply,
            "is_silence_prompt": True,
            "silence_count": silence_count,
        })
        chunks_sent, _ = await self._speak_text(
            reply,
            turn_id=turn_id,
            cancel_event=cancel_event,
            settings=settings,
            voice_playback=voice_playback,
        )
        if cancel_event.is_set():
            return
        await self.emit_json({
            "type": "turn_complete",
            "call_id": self.call_id,
            "turn_id": turn_id,
            "end_session": should_end,
            "tts_chunks_sent": chunks_sent,
        })
        if should_end:
            self.is_ai_speaking = True
            try:
                if chunks_sent > 0:
                    await self.wait_for_playback_drain(cancel_event=cancel_event, tail_pad_s=1.2)
            finally:
                self.is_ai_speaking = False
            if not cancel_event.is_set() and not self._closed:
                await self.emit_json({
                    "type": "hangup_call",
                    "call_id": self.call_id,
                    "reason": "caller_silence",
                    "delay_ms": 600,
                })

    async def _run_conversation_turn(
        self,
        turn_id: str,
        cancel_event: asyncio.Event,
        *,
        audio_16k: Optional[np.ndarray] = None,
        text: Optional[str] = None,
        voice_playback: bool = True,
    ) -> None:
        settings = reload_env_settings()
        stt = get_stt_service()
        llm = get_llm_service()
        queue = get_inference_queue()
        session_store = get_session_store()

        t0 = time.perf_counter()
        metrics: Dict[str, Any] = {"transport": self.transport}
        try:
            # 1. Transcribe cellular audio if audio turn
            if audio_16k is not None:
                self.state = "PROCESSING_SPEECH"
                await self.emit_json({"type": "state", "call_id": self.call_id, "turn_id": turn_id, "state": "PROCESSING_SPEECH"})
                async with queue.acquire("stt"):
                    if cancel_event.is_set():
                        return
                    try:
                        stt_res = await asyncio.to_thread(
                            stt.transcribe_waveform,
                            audio_16k,
                            16000,
                            unload_after=settings.low_memory_mode,
                        )
                    except STTServiceError as exc:
                        await self.emit_json({"type": "error", "call_id": self.call_id, "code": "STT_ERROR", "message": str(exc)})
                        return
                user_text = stt_res.text.strip()
                clarity = assess_speech_clarity(audio_16k, user_text, sample_rate=16000)
                if not clarity.is_clear:
                    await self.emit_json({
                        "type": "clarification",
                        "call_id": self.call_id,
                        "turn_id": turn_id,
                        "reason": clarity.reason,
                    })
                    self.state = "LISTENING"
                    return
                metrics["stt_recognition_ms"] = round(stt_res.recognition_ms, 2)
                await self.emit_json({
                    "type": "transcript",
                    "call_id": self.call_id,
                    "turn_id": turn_id,
                    "text": user_text,
                    "stt_recognition_ms": metrics["stt_recognition_ms"],
                })
                if not user_text:
                    self.state = "LISTENING"
                    return
                det_lang = detect_spoken_phone_language(user_text)
                if det_lang in ("ta", "en"):
                    self.phone_digit_style = det_lang
            else:
                user_text = (text or "").strip()
                if not user_text:
                    return
                await self.emit_json({"type": "transcript", "call_id": self.call_id, "turn_id": turn_id, "text": user_text})

            if cancel_event.is_set():
                return

            # 2. Persona-aware LLM / state-machine / tool execution
            self.state = "GENERATING_RESPONSE"
            await self.emit_json({"type": "state", "call_id": self.call_id, "turn_id": turn_id, "state": "GENERATING_RESPONSE"})
            active_persona = llm.tools_registry.get_active_persona()
            is_hospital = llm.is_hospital_booking_prompt(persona=active_persona)
            reply_text = ""
            should_end_session = False
            mem_state: Optional[AppointmentMemoryState] = None
            tool_result_log: Optional[Dict[str, Any]] = None

            if is_hospital:
                is_new = self.turn_count == 0 and len(self.history) == 0
                session_rec = session_store.load_session(self.call_id, reset=is_new)
                nlp_state_ctx, llm_decision = await llm.resolve_turn_state(
                    user_text,
                    prior_booking=session_rec["booking"],
                    prior_last_assistant=session_rec.get("last_assistant_text", ""),
                    persona=active_persona,
                    system_prompt_text=llm.prompt_manager.get_system_prompt(persona=active_persona),
                )
                metrics["nlp_state_ms"] = nlp_state_ctx.latency_ms
                metrics["nlp_detected_state"] = nlp_state_ctx.detected_state
                metrics["nlp_processor"] = nlp_state_ctx.matched_via
                if cancel_event.is_set():
                    return
                mem_state = build_hospital_memory_state(
                    self.history,
                    user_text,
                    prior_booking=session_rec["booking"],
                    prior_last_assistant=session_rec.get("last_assistant_text", ""),
                    system_prompt_text=llm.prompt_manager.get_system_prompt(persona=active_persona),
                    llm_decision=llm_decision,
                )
                session_store.save_user_turn(
                    self.call_id,
                    user_text=user_text,
                    booking_updates=mem_state.to_booking_dict(),
                    extracted_fields=mem_state.extracted_fields,
                    action_code=mem_state.action_code,
                    phone_digit_style=self.phone_digit_style,
                    reset=is_new,
                )

                if mem_state.action_code in TOOL_ACTION_CODES:
                    progress_msg = (
                        mem_state.booking_progress_reply
                        or "சரிங்க, ஒரு நிமிஷம் இருங்க — இப்போ உங்க request process பண்ணிட்டு இருக்கேன்."
                    )
                    await self._speak_text(
                        progress_msg,
                        turn_id=turn_id,
                        cancel_event=cancel_event,
                        settings=settings,
                        voice_playback=voice_playback,
                    )
                    async with queue.acquire("llm"):
                        booking_res, final_msg, state_updates = await llm.run_appointment_tool_action(
                            mem_state,
                            session_id=self.call_id,
                            phone_digit_style=self.phone_digit_style,
                            history=self.history,
                            user_text=user_text,
                        )
                    # Wait for progress audio + a calm ~0.55 s natural pause before speaking confirmation
                    if voice_playback and not cancel_event.is_set():
                        await self.wait_for_playback_drain(tail_pad_s=0.55)
                    tool_result_log = booking_res.to_log_dict()
                    next_action = str(state_updates.pop("action_code_next", mem_state.action_code))
                    next_state = str(state_updates.get("state_name") or mem_state.state_name)
                    reply_text = final_msg
                    session_store.save_assistant_turn(
                        self.call_id,
                        assistant_text=f"{progress_msg} {final_msg}".strip(),
                        action_code=next_action,
                        hospital_introduced=True,
                        verified=bool(state_updates.get("verified", mem_state.already_verified)),
                        confirmed=bool(state_updates.get("confirmed", False)),
                        state_name=next_state,
                        booking_api_result=tool_result_log,
                        booking_updates=state_updates,
                    )
                    should_end_session = bool(state_updates.get("action_completed", False))
                elif mem_state.action_code == "OPEN_QUESTION":
                    async with queue.acquire("llm"):
                        if cancel_event.is_set():
                            return
                        gen = await llm.generate_open_question_reply(
                            user_text,
                            mem_state=mem_state,
                            history=self.history,
                            cancel_event=cancel_event,
                        )
                    reply_text = (gen.text or "").strip() or mem_state.fallback_reply.strip()
                    metrics["llm_first_token_ms"] = gen.first_token_ms
                    metrics["llm_completion_ms"] = gen.completion_ms
                    session_store.save_assistant_turn(
                        self.call_id,
                        assistant_text=reply_text,
                        action_code=mem_state.action_code,
                        hospital_introduced=True,
                        verified=mem_state.already_verified,
                        confirmed=mem_state.already_confirmed,
                        state_name=mem_state.state_name,
                    )
                elif mem_state.fallback_reply:
                    reply_text = mem_state.fallback_reply.strip()
                    session_store.save_assistant_turn(
                        self.call_id,
                        assistant_text=reply_text,
                        action_code=mem_state.action_code,
                        hospital_introduced=True,
                        verified=(mem_state.already_verified or mem_state.action_code == "VERIFY"),
                        confirmed=(mem_state.already_confirmed or mem_state.action_code == "CONFIRM"),
                        state_name=mem_state.state_name,
                    )
                    should_end_session = mem_state.action_code == "GOODBYE"
            else:
                # GENERAL_ASSISTANT: Unified Schema-Driven Intent Dispatch + Session State + Self-Verification
                sys_ops_res = await llm.dispatch_preflight_turn(
                    user_text,
                    session_id=self.call_id,
                    history=self.history,
                    persona=active_persona,
                    has_screen=False,
                    cancel_event=cancel_event,
                )

                # 2. Single-pass native Gemma 4 E2B call with all permitted tools
                if sys_ops_res is None:
                    tool_call_ev: Optional[Dict[str, Any]] = None
                    async with queue.acquire("llm"):
                        if cancel_event.is_set():
                            return
                        async for ev in llm.stream_chat_with_tools(
                            user_text,
                            history=self.history,
                            persona=active_persona,
                            cancel_event=cancel_event,
                            session_id=self.call_id,
                        ):
                            if cancel_event.is_set():
                                return
                            if ev["type"] == "tool_call":
                                tool_call_ev = ev
                                metrics["llm_first_token_ms"] = ev["first_token_ms"]
                                metrics["llm_completion_ms"] = ev["completion_ms"]
                                metrics["llm_tool_call"] = ev["name"]
                            elif ev["type"] == "done":
                                reply_text = str(ev.get("text") or "").strip()
                                metrics["llm_first_token_ms"] = ev["first_token_ms"]
                                metrics["llm_completion_ms"] = ev["completion_ms"]

                    if tool_call_ev is not None:
                        sys_ops_res = await llm.execute_llm_tool_call(
                            str(tool_call_ev["name"]),
                            dict(tool_call_ev.get("arguments") or {}),
                            user_text=user_text,
                            session_id=self.call_id,
                            persona=active_persona,
                            has_screen=False,
                            history=self.history,
                        )
                    elif is_explicit_goodbye(user_text):
                        should_end_session = True

                if sys_ops_res is not None:
                    kind = str(sys_ops_res.get("kind") or "")
                    reply_text = str(sys_ops_res.get("spoken_text") or sys_ops_res.get("reply_text") or "").strip()
                    metrics["execution_mode"] = str(sys_ops_res.get("execution_mode") or "")
                    metrics["system_ops_kind"] = kind
                    ev_payload = sys_ops_res.get("event_payload") or {}
                    tool_result_log = ev_payload if isinstance(ev_payload, dict) else None
                    if kind == "system_metrics":
                        await self.emit_json({
                            "type": "system_tool_result",
                            "call_id": self.call_id,
                            "turn_id": turn_id,
                            "result": ev_payload,
                        })
                    elif kind == "command_approval_request":
                        await self.emit_json({
                            "type": "command_approval_request",
                            "call_id": self.call_id,
                            "turn_id": turn_id,
                            "approval": ev_payload,
                        })
                    elif kind == "command_executed":
                        await self.emit_json({
                            "type": "command_approval_resolved",
                            "call_id": self.call_id,
                            "turn_id": turn_id,
                            "approval": sys_ops_res.get("approval_payload") or {},
                        })
                        await self.emit_json({
                            "type": "system_command_result",
                            "call_id": self.call_id,
                            "turn_id": turn_id,
                            "result": ev_payload,
                        })
                    elif kind == "n8n_webhook_result":
                        await self.emit_json({
                            "type": "n8n_tool_result",
                            "call_id": self.call_id,
                            "turn_id": turn_id,
                            "result": ev_payload,
                        })
                    elif kind == "command_rejected":
                        await self.emit_json({
                            "type": "command_approval_resolved",
                            "call_id": self.call_id,
                            "turn_id": turn_id,
                            "approval": ev_payload,
                        })

            if not reply_text:
                async with queue.acquire("llm"):
                    if cancel_event.is_set():
                        return
                    gen = await llm.generate(
                        user_text,
                        history=self.history,
                        memory_state=mem_state,
                        session_id=self.call_id,
                    )
                reply_text = gen.text
                metrics["llm_first_token_ms"] = gen.first_token_ms
                metrics["llm_completion_ms"] = gen.completion_ms
                if is_explicit_goodbye(user_text):
                    should_end_session = True

            if cancel_event.is_set():
                return

            self.turn_count += 1
            self.history.append({"role": "user", "content": user_text})
            self.history.append({"role": "assistant", "content": reply_text})
            if len(self.history) > 20:
                self.history = self.history[-20:]
            if not is_hospital and user_text and reply_text:
                try:
                    from app.services.dual_memory import get_dual_memory_manager

                    get_dual_memory_manager().record_turn(
                        self.call_id,
                        user_text,
                        reply_text,
                        persona=active_persona,
                        metadata={"turn_id": turn_id, "transport": "cellular"},
                    )
                except Exception as dm_exc:
                    logger.warning("Cellular DualMemory record_turn failed (%s): %s", self.call_id, dm_exc)

            await self.emit_json({
                "type": "llm_done",
                "call_id": self.call_id,
                "turn_id": turn_id,
                "text": reply_text,
                "persona": active_persona,
                "llm_model": llm.active_model_name,
                "tool_result": tool_result_log,
            })

            chunks_sent, tts_gen_ms = await self._speak_text(
                reply_text,
                turn_id=turn_id,
                cancel_event=cancel_event,
                settings=settings,
                voice_playback=voice_playback,
            )
            if cancel_event.is_set():
                return

            metrics["tts_generation_ms"] = round(tts_gen_ms, 2)
            metrics["end_to_end_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            log_conversation_event({
                "event": "turn_complete",
                "peer_id": self.call_id,
                "caller_number": self.caller_number,
                "turn_id": turn_id,
                "persona": active_persona,
                "llm_model": llm.active_model_name,
                "input_mode": "cellular_voice" if audio_16k is not None else "cellular_text",
                "user_text": user_text,
                "assistant_text": reply_text,
                "metrics": metrics,
            })
            await self.emit_json({
                "type": "turn_complete",
                "call_id": self.call_id,
                "turn_id": turn_id,
                "end_session": should_end_session,
                "tts_chunks_sent": chunks_sent,
                "metrics": metrics,
            })
            if should_end_session:
                self.is_ai_speaking = True
                try:
                    if chunks_sent > 0:
                        await self.wait_for_playback_drain(cancel_event=cancel_event, tail_pad_s=1.2)
                finally:
                    self.is_ai_speaking = False
                if not cancel_event.is_set() and not self._closed:
                    await self.emit_json({
                        "type": "hangup_call",
                        "call_id": self.call_id,
                        "reason": "session_complete",
                        "delay_ms": 600,
                    })
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Cellular turn error on %s", self.call_id)
            await self.emit_json({"type": "error", "call_id": self.call_id, "code": "PIPELINE_ERROR", "message": str(exc)})


class CellularCallManager:
    """Tracks active cellular SIM / Android SIP Trunk calls alongside web calls."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._explicit_settings = settings is not None
        self.settings = settings or get_settings()
        self._calls: Dict[str, CellularCallSession] = {}

    def is_enabled(self) -> bool:
        """Read live `ENABLE_CELLULAR_CALLS` toggle from `.env` (hot-reloaded)."""
        if self._explicit_settings and "enable_cellular_calls" in self.settings.model_fields_set:
            return bool(self.settings.enable_cellular_calls)
        try:
            return bool(reload_env_settings().enable_cellular_calls)
        except Exception:
            return bool(self.settings.enable_cellular_calls)

    def create_session(
        self,
        *,
        call_id: Optional[str] = None,
        caller_number: str = "Unknown",
        transport: str = "cellular-ws",
        input_sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        send_json: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        send_bytes: Optional[Callable[[bytes], Awaitable[None]]] = None,
    ) -> CellularCallSession:
        cid = call_id or f"cell-{uuid.uuid4().hex[:10]}"
        sess = CellularCallSession(
            call_id=cid,
            caller_number=caller_number,
            transport=transport,
            input_sample_rate=input_sample_rate,
            output_sample_rate=output_sample_rate,
            send_json=send_json,
            send_bytes=send_bytes,
        )
        self._calls[cid] = sess
        return sess

    def get_session(self, call_id: str) -> Optional[CellularCallSession]:
        return self._calls.get(call_id)

    async def close_session(self, call_id: str) -> bool:
        sess = self._calls.pop(call_id, None)
        if sess is None:
            return False
        await sess.close()
        return True

    async def close_all(self) -> None:
        for cid in list(self._calls.keys()):
            await self.close_session(cid)

    def get_status(self) -> Dict[str, Any]:
        try:
            live = reload_env_settings()
        except Exception:
            live = self.settings
        llm = get_llm_service()
        return {
            "enabled": self.is_enabled(),
            "audio_bridge": live.cellular_audio_bridge,
            "bluetooth": get_bluetooth_status(live.cellular_bluetooth_device),
            "active_call_count": len(self._calls),
            "active_calls": [s.to_status_dict() for s in self._calls.values()],
            "sip_port": live.cellular_sip_port,
            "audio_sample_rate": live.cellular_audio_sample_rate,
            "ai_title": live.ai_title,
            "active_persona": llm.tools_registry.get_active_persona(),
            "llm_model": llm.active_model_name,
            "endpoints": {
                "ws_cellular": "/ws/cellular",
                "ws_conversation": "/ws/conversation",
                "status": "/api/cellular/status",
                "bluetooth_status": "/api/cellular/bluetooth/status",
                "bluetooth_discoverable": "/api/cellular/bluetooth/discoverable",
            },
        }


_cellular_manager_instance: Optional[CellularCallManager] = None


def get_cellular_manager() -> CellularCallManager:
    global _cellular_manager_instance
    if _cellular_manager_instance is None:
        _cellular_manager_instance = CellularCallManager()
    return _cellular_manager_instance
