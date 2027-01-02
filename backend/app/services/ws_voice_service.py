"""Real-time full-duplex Binary WebSocket voice streaming engine for Tamil Voice AI.

Zero WebRTC / aiortc / FFmpeg dependencies — runs natively over standard HTTP/HTTPS
WebSocket (`/ws/conversation`):

Protocol:
- Upstream (Client -> Server):
    * Binary frames: Raw 16 kHz mono little-endian int16 PCM mic frames streamed continuously
      into `IncomingAudioRingBuffer` for zero-upload Parakeet-Tamil-Kili INT8 STT.
    * Text (JSON) frames: Control & text events (`start_greeting`, `speech_start`, `speech_end`,
      `audio_utterance`, `audio_chunk`, `text_message`, `user_silence_timeout`, `cancel`, `ping`).
- Downstream (Server -> Client):
    * Binary frames: 12-byte little-endian header `struct.pack("<III", seq, sample_rate, is_final)`
      followed by raw 24 kHz mono little-endian int16 PCM Ninada v5.1.2 TTS audio.
    * Text (JSON) frames: `ws_ready`, `state`, `transcript`, `llm_delta`, `llm_done`,
      `tts_stream_chunk`, `booking_status`, `booking_tool_result`, `turn_complete`,
      `cancelled`, `error`, `pong`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import re
import struct
import time
import uuid
from collections import OrderedDict, deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
from fastapi import WebSocket

from app.audio.processing import AudioValidationError, encode_wav_bytes, validate_and_prepare_pcm16k
from app.config import Settings, get_settings, reload_env_settings
from app.services.conversation_logger import log_conversation_event
from app.services.conversation_memory import (
    AppointmentMemoryState,
    build_hospital_memory_state,
    is_explicit_goodbye,
    parse_state_templates,
    validate_reply_against_state,
)
from app.services.dual_memory import get_dual_memory_manager
from app.services.llm_service import (
    LLMServiceError,
    TOOL_ACTION_CODES,
    get_llm_service,
    is_email_draft_request,
)
from app.services.pipeline_queue import get_inference_queue
from app.services.session_store import get_session_store
from app.services.stt_service import STTServiceError, assess_speech_clarity, get_stt_service
from app.services.n8n_webhook_service import execute_n8n_webhook, get_n8n_approval_manager
from app.services.system_ops_service import get_system_ops_manager
from app.services.tamil_normalizer import detect_spoken_phone_language
from app.services.tts_service import TTSServiceError, get_tts_service
from app.services.tts_streaming_preprocessor import NinadaTTSClause
from app.services.wake_word import (
    STANDBY_ACK_REPLY,
    detect_wake_word,
    is_standby_command,
    pick_wake_reply,
)

logger = logging.getLogger(__name__)

_CONTINUOUS_SENTENCE_END_RE = re.compile(r"([.!?।]+\s+|\n+)")


def _extract_continuous_sentences(
    buffer: str,
    *,
    is_first: bool = False,
    first_chunk_words: int = 3,
    min_words: int = 5,
    min_chars: int = 34,
    max_chars: int = 160,
) -> Tuple[List[str], str]:
    """Flush complete natural sentences into streaming Ninada ONNX TTS for crisp prosody."""
    _ = (is_first, first_chunk_words)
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
            m2 = _CONTINUOUS_SENTENCE_END_RE.search(rest)
            if m2:
                combined = remaining[: m.end() + m2.end()].strip()
                ready.append(combined)
                remaining = rest[m2.end() :]
                continue
            break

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


class IncomingAudioRingBuffer:
    """Rolling 16 kHz mono float32 ring buffer fed by continuous binary WebSocket mic frames."""

    def __init__(self, sample_rate: int = 16000, max_seconds: float = 32.0) -> None:
        self.sample_rate = sample_rate
        self.max_samples = int(sample_rate * max_seconds)
        self._chunks: Deque[np.ndarray] = deque()
        self._stored_samples: int = 0
        self._total_samples: int = 0
        self._speech_start_sample: Optional[int] = None
        self._frames_received: int = 0

    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "frames_received": self._frames_received,
            "total_samples": self._total_samples,
            "buffered_seconds": round(self._stored_samples / float(self.sample_rate), 2),
        }

    def push_pcm16_bytes(self, pcm_bytes: bytes) -> None:
        """Ingest raw 16 kHz mono little-endian int16 PCM bytes from client binary WS frames."""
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
            rel_start = max(0, full.size - int(5.0 * self.sample_rate))

        self._speech_start_sample = None
        segment = full[rel_start:]
        max_samples = int(max_duration_s * self.sample_rate)
        if segment.size > max_samples:
            segment = segment[-max_samples:]

        duration_s = float(segment.size) / float(self.sample_rate)
        return np.ascontiguousarray(segment, dtype=np.float32), duration_s


class WsVoiceSession:
    """Single client <-> assistant full-duplex Binary WebSocket voice session."""

    def __init__(self, session_id: str, websocket: WebSocket, settings: Settings) -> None:
        self.session_id = session_id
        self.ws = websocket
        self.settings = settings
        self.created_at = time.time()

        self.incoming_audio = IncomingAudioRingBuffer(sample_rate=settings.stt_sample_rate)
        self._send_lock = asyncio.Lock()
        self._active_task: Optional[asyncio.Task[None]] = None
        self._active_cancel: Optional[asyncio.Event] = None
        self._pending_audio_chunks: Dict[str, Dict[str, Any]] = {}
        self._replay_wavs: "OrderedDict[str, bytes]" = OrderedDict()
        self._outbound_chunks_sent: int = 0
        self.phone_digit_style: str = "ta"
        self._cancelled_phone_prefix: str = ""
        self._cancelled_phone_ts: float = 0.0
        self.in_standby: bool = False
        self.has_introduced: bool = False
        self._closed = False

    def get_status(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "transport": "websocket-binary",
            "connected": not self._closed,
            "in_standby": self.in_standby,
            "has_introduced": self.has_introduced,
            "outbound_chunks_sent": self._outbound_chunks_sent,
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

    async def send_event(self, payload: Dict[str, Any]) -> bool:
        if self._closed:
            return False
        try:
            text = json.dumps(payload, ensure_ascii=False)
            async with self._send_lock:
                if self._closed:
                    return False
                await self.ws.send_text(text)
            return True
        except Exception as exc:
            logger.debug("WebSocket JSON send failed (%s): %s", self.session_id, exc)
            return False

    async def send_audio_pcm_chunk(
        self,
        seq: int,
        waveform: np.ndarray,
        sample_rate: int = 24000,
    ) -> bool:
        """Stream a lossless 24 kHz mono PCM16 chunk as a single atomic binary WebSocket frame."""
        if self._closed:
            return False
        w = np.clip(np.asarray(waveform, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pcm_bytes = (w * 32767.0).astype("<i2").tobytes()
        if not pcm_bytes:
            return False
        header = struct.pack("<III", int(seq), int(sample_rate), 1)
        try:
            async with self._send_lock:
                if self._closed:
                    return False
                await self.ws.send_bytes(header + pcm_bytes)
            self._outbound_chunks_sent += 1
            return True
        except Exception as exc:
            logger.warning("WebSocket binary audio send failed (%s): %s", self.session_id, exc)
            return False

    def push_mic_pcm16_bytes(self, data: bytes) -> None:
        """Ingest raw 16 kHz mono int16 PCM mic frame from client binary WebSocket message."""
        if not self._closed:
            self.incoming_audio.push_pcm16_bytes(data)

    async def cancel_active_turn(self) -> None:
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

    async def handle_control_message(self, msg: Dict[str, Any]) -> None:
        msg_type = msg.get("type")

        if msg_type == "ping":
            await self.send_event({"type": "pong", "ts": time.time(), "session_id": self.session_id})
            return

        if msg_type == "cancel":
            await self.cancel_active_turn()
            await self.send_event({"type": "cancelled"})
            await self.send_event({"type": "state", "state": "STANDBY" if self.in_standby else "IDLE"})
            return

        if msg_type == "enter_standby":
            await self.cancel_active_turn()
            self.in_standby = True
            await self.send_event({"type": "standby_state", "in_standby": True, "reason": "manual"})
            await self.send_event({"type": "state", "state": "STANDBY"})
            return

        if msg_type == "wake_up":
            self.in_standby = False
            await self.send_event({"type": "standby_state", "in_standby": False, "woke_up": True})
            await self.send_event({"type": "state", "state": "LISTENING"})
            return

        if msg_type == "speech_start":
            # Natural barge-in: immediately cancel active synthesis when user starts speaking
            if self._active_task is not None and not self._active_task.done():
                await self.cancel_active_turn()
            preroll_s = float(msg.get("preroll_ms", 350)) / 1000.0
            self.incoming_audio.mark_speech_start(preroll_s=max(0.1, min(1.5, preroll_s)))
            return

        if msg_type == "audio_chunk":
            # Optional chunked base64 fallback for non-streaming audio payloads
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

        if msg_type == "start_greeting":
            await self.cancel_active_turn()
            self._active_cancel = asyncio.Event()
            self._active_task = asyncio.create_task(self._run_greeting_turn(msg, self._active_cancel))
            return

        if msg_type == "user_silence_timeout":
            if self._active_task is not None and not self._active_task.done():
                return
            self._active_cancel = asyncio.Event()
            self._active_task = asyncio.create_task(self._run_silence_prompt_turn(msg, self._active_cancel))
            return

        if msg_type in ("speech_end", "audio_utterance", "text_message"):
            await self.cancel_active_turn()
            self._active_cancel = asyncio.Event()
            self._active_task = asyncio.create_task(self._run_turn(msg, self._active_cancel))
            return

        if msg_type == "command_approval":
            await self.cancel_active_turn()
            self._active_cancel = asyncio.Event()
            self._active_task = asyncio.create_task(self._run_command_approval_turn(msg, self._active_cancel))
            return

        await self.send_event({
            "type": "error",
            "code": "UNKNOWN_MESSAGE_TYPE",
            "message": f"Unsupported WebSocket message type: {msg_type}",
        })

    async def _run_greeting_turn(self, msg: Dict[str, Any], cancel_event: asyncio.Event) -> None:
        """Proactively greet the caller as soon as the microphone is turned on (phone-call style)."""
        settings = reload_env_settings()
        llm = get_llm_service()
        tts = get_tts_service()
        queue = get_inference_queue()
        session_store = get_session_store()

        turn_id = str(msg.get("turn_id") or f"greet-{int(time.time() * 1000)}")
        req_settings: Dict[str, Any] = msg.get("settings") or {}
        speaker_id = settings.tts_speaker_id
        emotion_id = settings.tts_emotion_id
        length_scale = settings.tts_length_scale
        voice_playback = bool(req_settings.get("voice_playback", True))

        t0 = time.perf_counter()
        try:
            active_persona = llm.tools_registry.get_active_persona()
            is_hospital = llm.is_hospital_booking_prompt(persona=active_persona)
            already_introduced = bool(msg.get("already_introduced", False))

            # Only introduce ONCE at the start of a General Assistant conversation — never repeat!
            if not is_hospital and (self.has_introduced or already_introduced):
                self.has_introduced = True
                self.in_standby = False
                await self.send_event({"type": "state", "turn_id": turn_id, "state": "LISTENING"})
                await self.send_event({
                    "type": "turn_complete",
                    "turn_id": turn_id,
                    "is_greeting": True,
                    "skipped_intro": True,
                    "end_session": False,
                    "tts_chunks_sent": 0,
                    "audio_via_ws": False,
                    "metrics": {"transport": "websocket"},
                })
                return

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
                    f"வணக்கம்ங்க! நான் {ai_name}. சொல்லுங்க, இன்னைக்கு உங்களுக்கு எப்படி help பண்ணலாம்?"
                ]
            else:
                fallback_greetings = [
                    "வணக்கம்ங்க! சொல்லுங்க, இன்னைக்கு உங்களுக்கு எப்படி help பண்ணலாம்?"
                ]
            greeting_pool = templates.get("Greeting") or fallback_greetings
            greeting_text = (
                random.choice(greeting_pool)
                .replace("{ai_name}", ai_name or ai_title or "Assistant")
                .replace("{ai_title}", ai_title or "Assistant")
            )
            self.has_introduced = True
            self.in_standby = False

            if is_hospital:
                session_store.load_session(self.session_id, reset=True)
                session_store.save_assistant_turn(
                    self.session_id,
                    assistant_text=greeting_text,
                    action_code="BARE_GREETING",
                    hospital_introduced=True,
                    state_name="Greeting",
                )

            await self.send_event({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})
            await self.send_event({
                "type": "llm_done",
                "turn_id": turn_id,
                "text": greeting_text,
                "is_greeting": True,
                "metrics": {"transport": "websocket"},
            })

            tts_chunks_sent = 0
            used_binary_ws = False
            replay_url: Optional[str] = None
            tts_gen_ms = 0.0

            if voice_playback and not cancel_event.is_set():
                replay_waveforms: List[np.ndarray] = []
                replay_sr = settings.tts_sample_rate
                async with queue.acquire("tts"):
                    if cancel_event.is_set():
                        return
                    slices = await asyncio.to_thread(
                        lambda: list(
                            tts.synthesize_waveform_stream(
                                greeting_text,
                                speaker_id=speaker_id,
                                emotion_id=emotion_id,
                                length_scale=length_scale,
                                phone_lang="en",
                                force_lang="ta",
                            )
                        )
                    )
                for wav, sr, gen_ms in slices:
                    if cancel_event.is_set():
                        return
                    dur_s = float(wav.size) / float(sr) if sr > 0 else 0.0
                    replay_waveforms.append(wav)
                    replay_sr = sr
                    tts_gen_ms += gen_ms
                    sent_bin = await self.send_audio_pcm_chunk(tts_chunks_sent, wav, sample_rate=sr)
                    if sent_bin:
                        used_binary_ws = True
                    await self.send_event({
                        "type": "tts_stream_chunk",
                        "turn_id": turn_id,
                        "seq": tts_chunks_sent,
                        "sample_rate": sr,
                        "duration_s": round(dur_s, 3),
                        "tts_generation_ms": round(gen_ms, 2),
                        "via_binary_ws": sent_bin,
                    })
                    tts_chunks_sent += 1

                if replay_waveforms:
                    merged_wav = np.concatenate(replay_waveforms).astype(np.float32)
                    self._store_replay_wav(turn_id, encode_wav_bytes(merged_wav, sample_rate=replay_sr))
                    replay_url = f"/api/ws/replay/{self.session_id}/{turn_id}"

            if cancel_event.is_set():
                return

            metrics = {
                "transport": "websocket",
                "tts_speaker_id": speaker_id,
                "tts_emotion_id": emotion_id,
                "tts_voice_speed": settings.tts_voice_speed,
                "tts_length_scale": length_scale,
                "tts_generation_ms": round(tts_gen_ms, 2),
                "end_to_end_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            log_conversation_event({
                "event": "greeting_complete",
                "session_id": self.session_id,
                "turn_id": turn_id,
                "persona": active_persona,
                "llm_model": llm.active_model_name,
                "assistant_text": greeting_text,
                "metrics": metrics,
            })
            await self.send_event({
                "type": "turn_complete",
                "turn_id": turn_id,
                "is_greeting": True,
                "end_session": False,
                "tts_chunks_sent": tts_chunks_sent,
                "audio_via_ws": tts_chunks_sent > 0,
                "audio_via_binary_ws": used_binary_ws,
                "replay_url": replay_url,
                "metrics": metrics,
            })
        except asyncio.CancelledError:
            await self.send_event({"type": "cancelled", "turn_id": turn_id})
            raise
        except Exception as exc:
            logger.exception("Error during proactive greeting in WS session %s", self.session_id)
            await self.send_event({"type": "error", "turn_id": turn_id, "code": "GREETING_ERROR", "message": str(exc)})

    async def _run_silence_prompt_turn(self, msg: Dict[str, Any], cancel_event: asyncio.Event) -> None:
        """Politely check in when the caller stays silent beyond USER_RESPONSE_WAIT_SECONDS."""
        settings = reload_env_settings()
        llm = get_llm_service()
        tts = get_tts_service()
        queue = get_inference_queue()

        turn_id = str(msg.get("turn_id") or f"silence-{int(time.time() * 1000)}")
        req_settings: Dict[str, Any] = msg.get("settings") or {}
        speaker_id = settings.tts_speaker_id
        emotion_id = settings.tts_emotion_id
        length_scale = settings.tts_length_scale
        voice_playback = bool(req_settings.get("voice_playback", True))
        try:
            silence_count = max(1, int(msg.get("silence_count", 1)))
        except (TypeError, ValueError):
            silence_count = 1
        try:
            wait_seconds = float(msg.get("wait_seconds", settings.user_response_wait_seconds))
        except (TypeError, ValueError):
            wait_seconds = settings.user_response_wait_seconds

        t0 = time.perf_counter()
        try:
            active_persona = llm.tools_registry.get_active_persona()
            is_hospital = llm.is_hospital_booking_prompt(persona=active_persona)

            # GENERAL_ASSISTANT: When user is not responding, enter quiet STANDBY mode instead of
            # nagging with repeated prompts or hanging up the mic. Wakes up when user calls AI's name!
            if not is_hospital:
                self.in_standby = True
                metrics = {
                    "transport": "websocket",
                    "standby_wait_s": wait_seconds,
                    "silence_count": silence_count,
                    "end_to_end_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
                log_conversation_event({
                    "event": "standby_entered",
                    "session_id": self.session_id,
                    "turn_id": turn_id,
                    "reason": "user_idle",
                    "wait_seconds": wait_seconds,
                    "metrics": metrics,
                })
                await self.send_event({
                    "type": "standby_state",
                    "turn_id": turn_id,
                    "in_standby": True,
                    "reason": "user_idle",
                })
                await self.send_event({"type": "state", "turn_id": turn_id, "state": "STANDBY"})
                await self.send_event({
                    "type": "turn_complete",
                    "turn_id": turn_id,
                    "in_standby": True,
                    "end_session": False,
                    "tts_chunks_sent": 0,
                    "audio_via_ws": False,
                    "metrics": metrics,
                })
                return

            prompt_text = llm.prompt_manager.get_system_prompt(persona=active_persona)
            templates = parse_state_templates(prompt_text, persona=active_persona)
            should_end_session = silence_count >= 3

            if silence_count == 1:
                state_name = "Silence Prompt"
            elif silence_count == 2:
                state_name = "Silence Followup"
            else:
                state_name = "Silence Hangup"
            pool = templates.get(state_name) or [
                "Hello, line-ல இருக்கீங்களா? சொல்லுங்க, நான் கேட்டுட்டு தான் இருக்கேன்."
            ]
            prompt_reply = random.choice(pool)

            if cancel_event.is_set():
                return

            await self.send_event({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})
            await self.send_event({
                "type": "llm_done",
                "turn_id": turn_id,
                "text": prompt_reply,
                "clarification": True,
                "is_silence_prompt": True,
                "silence_count": silence_count,
                "metrics": {"transport": "websocket", "silence_wait_s": wait_seconds},
            })

            tts_chunks_sent = 0
            used_binary_ws = False
            replay_url: Optional[str] = None
            tts_gen_ms = 0.0

            if voice_playback and not cancel_event.is_set():
                replay_waveforms: List[np.ndarray] = []
                replay_sr = settings.tts_sample_rate
                async with queue.acquire("tts"):
                    if cancel_event.is_set():
                        return
                    slices = await asyncio.to_thread(
                        lambda: list(
                            tts.synthesize_waveform_stream(
                                prompt_reply,
                                speaker_id=speaker_id,
                                emotion_id=emotion_id,
                                length_scale=length_scale,
                                phone_lang="en",
                                force_lang="ta",
                                cancel_check=cancel_event.is_set,
                            )
                        )
                    )
                for wav, sr, gen_ms in slices:
                    if cancel_event.is_set():
                        return
                    dur_s = float(wav.size) / float(sr) if sr > 0 else 0.0
                    replay_waveforms.append(wav)
                    replay_sr = sr
                    tts_gen_ms += gen_ms
                    sent_bin = await self.send_audio_pcm_chunk(tts_chunks_sent, wav, sample_rate=sr)
                    if sent_bin:
                        used_binary_ws = True
                    await self.send_event({
                        "type": "tts_stream_chunk",
                        "turn_id": turn_id,
                        "seq": tts_chunks_sent,
                        "sample_rate": sr,
                        "duration_s": round(dur_s, 3),
                        "tts_generation_ms": round(gen_ms, 2),
                        "via_binary_ws": sent_bin,
                    })
                    tts_chunks_sent += 1

                if replay_waveforms:
                    merged_wav = np.concatenate(replay_waveforms).astype(np.float32)
                    self._store_replay_wav(turn_id, encode_wav_bytes(merged_wav, sample_rate=replay_sr))
                    replay_url = f"/api/ws/replay/{self.session_id}/{turn_id}"

            if cancel_event.is_set():
                return

            metrics = {
                "transport": "websocket",
                "silence_wait_s": wait_seconds,
                "silence_count": silence_count,
                "template_state": state_name,
                "tts_speaker_id": speaker_id,
                "tts_emotion_id": emotion_id,
                "tts_voice_speed": settings.tts_voice_speed,
                "tts_length_scale": length_scale,
                "tts_generation_ms": round(tts_gen_ms, 2),
                "end_to_end_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            log_conversation_event({
                "event": "silence_prompt_complete",
                "session_id": self.session_id,
                "turn_id": turn_id,
                "silence_count": silence_count,
                "wait_seconds": wait_seconds,
                "assistant_text": prompt_reply,
                "end_session": should_end_session,
                "metrics": metrics,
            })
            await self.send_event({
                "type": "turn_complete",
                "turn_id": turn_id,
                "is_silence_prompt": True,
                "silence_count": silence_count,
                "end_session": should_end_session,
                "tts_chunks_sent": tts_chunks_sent,
                "audio_via_ws": tts_chunks_sent > 0,
                "audio_via_binary_ws": used_binary_ws,
                "replay_url": replay_url,
                "metrics": metrics,
            })
        except asyncio.CancelledError:
            await self.send_event({"type": "cancelled", "turn_id": turn_id})
            raise
        except Exception as exc:
            logger.exception("Error during silence prompt in WS session %s", self.session_id)
            await self.send_event({"type": "error", "turn_id": turn_id, "code": "SILENCE_PROMPT_ERROR", "message": str(exc)})

    async def _run_turn(self, msg: Dict[str, Any], cancel_event: asyncio.Event) -> None:
        settings = reload_env_settings()
        stt = get_stt_service()
        llm = get_llm_service()
        tts = get_tts_service()
        queue = get_inference_queue()

        turn_id = str(msg.get("turn_id") or int(time.time() * 1000))
        history: List[Dict[str, str]] = msg.get("history") or []
        req_settings: Dict[str, Any] = msg.get("settings") or {}
        temperature = req_settings.get("temperature")
        if temperature is None:
            temperature = settings.llm_temperature
        max_tokens = req_settings.get("max_tokens")
        if max_tokens is None:
            max_tokens = settings.llm_max_tokens
        tts_mode = req_settings.get("tts_mode", "backend-onnx")
        speaker_id = settings.tts_speaker_id
        emotion_id = settings.tts_emotion_id
        length_scale = settings.tts_length_scale
        voice_playback = bool(req_settings.get("voice_playback", True))
        low_memory = req_settings.get("low_memory_mode")
        if isinstance(low_memory, bool):
            self.settings.low_memory_mode = low_memory
            settings.low_memory_mode = low_memory

        t_e2e_start = time.perf_counter()
        metrics: Dict[str, Any] = {
            "transport": "websocket",
            "tts_speaker_id": speaker_id,
            "tts_emotion_id": emotion_id,
            "tts_voice_speed": settings.tts_voice_speed,
            "tts_length_scale": length_scale,
        }
        user_text = ""
        raw_stt_text = ""
        mem_state: Optional[AppointmentMemoryState] = None

        try:
            msg_type = msg.get("type")

            # Step 1: STT from continuous binary WebSocket mic stream (speech_end) or fallback audio_utterance
            if msg_type in ("speech_end", "audio_utterance"):
                if not self.in_standby:
                    await self.send_event({"type": "state", "turn_id": turn_id, "state": "PROCESSING_SPEECH"})
                waveform: Optional[np.ndarray] = None
                duration_s = 0.0

                if msg_type == "speech_end":
                    # Brief settle (60 ms) for any trailing 32 ms PCM frames in flight
                    await asyncio.sleep(0.06)
                    if cancel_event.is_set():
                        return
                    waveform, duration_s = self.incoming_audio.extract_utterance(
                        max_duration_s=settings.max_audio_duration_seconds
                    )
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
                        if self.in_standby:
                            await self.send_event({"type": "standby_ignored", "turn_id": turn_id, "in_standby": True, "reason": "empty_speech"})
                            await self.send_event({"type": "state", "turn_id": turn_id, "state": "STANDBY"})
                            await self.send_event({"type": "turn_complete", "turn_id": turn_id, "in_standby": True, "ignored": True, "audio_via_ws": False, "metrics": metrics})
                            return
                        await self.send_event({
                            "type": "error",
                            "turn_id": turn_id,
                            "code": "EMPTY_SPEECH",
                            "message": "No microphone audio was received over WebSocket. Please check your mic and try again.",
                        })
                        await self.send_event({"type": "state", "turn_id": turn_id, "state": "IDLE"})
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
                        if self.in_standby:
                            await self.send_event({"type": "standby_ignored", "turn_id": turn_id, "in_standby": True, "reason": "invalid_audio"})
                            await self.send_event({"type": "state", "turn_id": turn_id, "state": "STANDBY"})
                            await self.send_event({"type": "turn_complete", "turn_id": turn_id, "in_standby": True, "ignored": True, "audio_via_ws": False, "metrics": metrics})
                            return
                        await self.send_event({
                            "type": "error",
                            "turn_id": turn_id,
                            "code": "INVALID_AUDIO",
                            "message": str(exc),
                        })
                        await self.send_event({"type": "state", "turn_id": turn_id, "state": "IDLE"})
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
                raw_stt_text = stt_res.raw_text.strip()
                if not history:
                    self.phone_digit_style = "ta"
                    self._cancelled_phone_prefix = ""
                if stt_res.spoken_number_lang in ("ta", "en"):
                    self.phone_digit_style = stt_res.spoken_number_lang
                metrics["stt_recognition_ms"] = stt_res.recognition_ms
                metrics["audio_duration_s"] = round(duration_s, 3)

                clarity = assess_speech_clarity(waveform, user_text, sample_rate=settings.stt_sample_rate)
                if not clarity.is_clear:
                    if self.in_standby:
                        # Ignore background noise/unclear chatter silently while in STANDBY
                        await self.send_event({
                            "type": "standby_ignored",
                            "turn_id": turn_id,
                            "in_standby": True,
                            "reason": clarity.reason,
                        })
                        await self.send_event({"type": "state", "turn_id": turn_id, "state": "STANDBY"})
                        await self.send_event({
                            "type": "turn_complete",
                            "turn_id": turn_id,
                            "in_standby": True,
                            "ignored": True,
                            "audio_via_ws": False,
                            "metrics": metrics,
                        })
                        return
                    logger.info(
                        "Unclear speech detected (%s, rms=%.4f, snr=%.1fdB, text=%r) — asking user to repeat.",
                        clarity.reason,
                        clarity.active_rms,
                        clarity.snr_db,
                        user_text,
                    )
                    log_conversation_event({
                        "event": "unclear_speech",
                        "session_id": self.session_id,
                        "turn_id": turn_id,
                        "raw_stt_text": user_text,
                        "clarity": {
                            "reason": clarity.reason,
                            "active_rms": clarity.active_rms,
                            "noise_rms": clarity.noise_rms,
                            "snr_db": clarity.snr_db,
                        },
                        "metrics": metrics,
                    })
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

                # STANDBY Wake-Word Gate: only respond when the user calls the AI by name/nickname!
                is_hospital_now = llm.is_hospital_booking_prompt()
                if self.in_standby and not is_hospital_now:
                    wake_match = detect_wake_word(user_text, ai_name=settings.ai_name)
                    if not wake_match.matched:
                        logger.info("Standby ignored speech without wake word (%s): %r", self.session_id, user_text)
                        log_conversation_event({
                            "event": "standby_ignored",
                            "session_id": self.session_id,
                            "turn_id": turn_id,
                            "user_text": user_text,
                            "metrics": metrics,
                        })
                        await self.send_event({
                            "type": "standby_ignored",
                            "turn_id": turn_id,
                            "in_standby": True,
                            "reason": "no_wake_word",
                        })
                        await self.send_event({"type": "state", "turn_id": turn_id, "state": "STANDBY"})
                        await self.send_event({
                            "type": "turn_complete",
                            "turn_id": turn_id,
                            "in_standby": True,
                            "ignored": True,
                            "audio_via_ws": False,
                            "metrics": metrics,
                        })
                        return

                    # Wake word matched -> exit standby without re-introducing!
                    self.in_standby = False
                    self.has_introduced = True
                    metrics["wake_word_matched"] = wake_match.matched_phrase
                    await self.send_event({
                        "type": "standby_state",
                        "turn_id": turn_id,
                        "in_standby": False,
                        "woke_up": True,
                        "matched_phrase": wake_match.matched_phrase,
                    })
                    await self.send_event({
                        "type": "transcript",
                        "turn_id": turn_id,
                        "text": user_text,
                        "stt_recognition_ms": stt_res.recognition_ms,
                        "audio_duration_s": round(duration_s, 3),
                    })
                    if not wake_match.remaining_text:
                        wake_reply = pick_wake_reply(is_ready_check=wake_match.is_ready_check)
                        await self._respond_direct_colloquial(
                            turn_id=turn_id,
                            user_text=user_text,
                            reply_text=wake_reply,
                            event_name="wake_word_reply",
                            voice_playback=voice_playback,
                            tts_mode=tts_mode,
                            speaker_id=speaker_id,
                            emotion_id=emotion_id,
                            length_scale=length_scale,
                            metrics=metrics,
                            t_e2e_start=t_e2e_start,
                            cancel_event=cancel_event,
                            in_standby_after=False,
                        )
                        return
                    # User woke AI AND gave a command/question in the same sentence -> process immediately!
                    user_text = wake_match.remaining_text
                else:
                    await self.send_event({
                        "type": "transcript",
                        "turn_id": turn_id,
                        "text": user_text,
                        "stt_recognition_ms": stt_res.recognition_ms,
                        "audio_duration_s": round(duration_s, 3),
                    })
            else:
                user_text = (msg.get("text") or "").strip()
                if not user_text:
                    await self.send_event({
                        "type": "error",
                        "turn_id": turn_id,
                        "code": "EMPTY_TEXT",
                        "message": "Message cannot be empty.",
                    })
                    return
                if self.in_standby:
                    self.in_standby = False
                    self.has_introduced = True
                    await self.send_event({
                        "type": "standby_state",
                        "turn_id": turn_id,
                        "in_standby": False,
                        "woke_up": True,
                        "matched_phrase": "text_input",
                    })
                if not history:
                    self.phone_digit_style = "ta"
                typed_phone_lang = detect_spoken_phone_language(user_text)
                if typed_phone_lang in ("ta", "en"):
                    has_tamil_script = bool(re.search(r"[\u0B80-\u0BFF]", user_text))
                    has_en_digit_word = bool(re.search(r"\b(zero|one|two|three|four|five|six|seven|eight|nine|double|triple)\b", user_text, re.IGNORECASE))
                    if has_tamil_script and typed_phone_lang == "en" and not has_en_digit_word:
                        self.phone_digit_style = "ta"
                    else:
                        self.phone_digit_style = typed_phone_lang

            if cancel_event.is_set():
                return

            # Active-mode explicit standby command or pure wake/readiness call ("hey kashipu", "hiranyakashipu ready ya")
            if not llm.is_hospital_booking_prompt():
                if is_standby_command(user_text):
                    self.in_standby = True
                    await self.send_event({
                        "type": "standby_state",
                        "turn_id": turn_id,
                        "in_standby": True,
                        "reason": "voice_command",
                    })
                    await self._respond_direct_colloquial(
                        turn_id=turn_id,
                        user_text=user_text,
                        reply_text=STANDBY_ACK_REPLY,
                        event_name="standby_command_reply",
                        voice_playback=voice_playback,
                        tts_mode=tts_mode,
                        speaker_id=speaker_id,
                        emotion_id=emotion_id,
                        length_scale=length_scale,
                        metrics=metrics,
                        t_e2e_start=t_e2e_start,
                        cancel_event=cancel_event,
                        in_standby_after=True,
                    )
                    return

                active_wake = detect_wake_word(user_text, ai_name=settings.ai_name)
                if active_wake.matched and not active_wake.remaining_text:
                    self.has_introduced = True
                    metrics["wake_word_matched"] = active_wake.matched_phrase
                    wake_reply = pick_wake_reply(is_ready_check=active_wake.is_ready_check)
                    await self._respond_direct_colloquial(
                        turn_id=turn_id,
                        user_text=user_text,
                        reply_text=wake_reply,
                        event_name="wake_word_reply",
                        voice_playback=voice_playback,
                        tts_mode=tts_mode,
                        speaker_id=speaker_id,
                        emotion_id=emotion_id,
                        length_scale=length_scale,
                        metrics=metrics,
                        t_e2e_start=t_e2e_start,
                        cancel_event=cancel_event,
                        in_standby_after=False,
                    )
                    return
                if active_wake.matched and active_wake.remaining_text:
                    # Strip leading wake phrase so LLM / tool routing sees the clean request directly
                    user_text = active_wake.remaining_text
                    metrics["wake_word_matched"] = active_wake.matched_phrase

            # Step 2: Fast local NLP State Processor (<2 ms between STT & LLM) + Session JSON update
            await self.send_event({"type": "state", "turn_id": turn_id, "state": "GENERATING_RESPONSE"})
            reply_text = ""
            spoken_tts_text = ""
            raw_llm_text = ""
            guardrail_reason: Optional[str] = None
            llm_decision: Optional[Dict[str, Any]] = None
            nlp_state_ctx = None
            session_store = get_session_store()
            if llm.is_hospital_booking_prompt():
                is_new_session = len(history) == 0
                session_rec = session_store.load_session(self.session_id, reset=is_new_session)
                if (
                    not is_new_session
                    and self._cancelled_phone_prefix
                    and (time.monotonic() - self._cancelled_phone_ts) <= 15.0
                    and session_rec["booking"].get("phone_number") is None
                    and session_rec.get("last_action_code") in ("ASK_PHONE", "UNCLEAR_PHONE")
                ):
                    new_digits = "".join(re.findall(r"\d", user_text))
                    if 1 <= len(new_digits) <= 9 and (len(self._cancelled_phone_prefix) + len(new_digits)) <= 10:
                        combined_digits = f"{self._cancelled_phone_prefix}{new_digits}"
                        user_text = combined_digits
                        logger.info(
                            "Stitched split phone continuation for %s: %s + %s -> %s",
                            self.session_id,
                            self._cancelled_phone_prefix,
                            new_digits,
                            combined_digits,
                        )
                self._cancelled_phone_prefix = ""

                nlp_state_ctx, llm_decision = await llm.resolve_turn_state(
                    user_text,
                    prior_booking=session_rec["booking"],
                    prior_last_assistant=session_rec.get("last_assistant_text", ""),
                    system_prompt_text=llm.prompt_manager.get_system_prompt(),
                )
                metrics["nlp_state_ms"] = nlp_state_ctx.latency_ms
                metrics["nlp_detected_state"] = nlp_state_ctx.detected_state
                metrics["nlp_processor"] = nlp_state_ctx.matched_via
                if cancel_event.is_set():
                    return

                mem_state = build_hospital_memory_state(
                    history,
                    user_text,
                    prior_booking=session_rec["booking"],
                    prior_last_assistant=session_rec.get("last_assistant_text", ""),
                    system_prompt_text=llm.prompt_manager.get_system_prompt(),
                    llm_decision=llm_decision,
                )
                session_store.save_user_turn(
                    self.session_id,
                    user_text=user_text,
                    booking_updates=mem_state.to_booking_dict(),
                    extracted_fields=mem_state.extracted_fields,
                    action_code=mem_state.action_code,
                    phone_digit_style=self.phone_digit_style,
                    reset=is_new_session,
                )
            sys_ops_result: Optional[Dict[str, Any]] = None
            if mem_state is None:
                # GENERAL_ASSISTANT: Unified Schema-Driven preflight dispatch
                # (HITL approvals + stateful draft lifecycle + Self-Verification).
                sys_ops_result = await llm.dispatch_preflight_turn(
                    user_text,
                    session_id=self.session_id,
                    history=history,
                    has_screen=True,
                    cancel_event=cancel_event,
                )
                if cancel_event.is_set():
                    return

            stream_backend_tts = voice_playback and tts_mode == "backend-onnx" and not settings.low_memory_mode
            overlap_llm_tts = stream_backend_tts and mem_state is None and sys_ops_result is None
            tts_total_gen_ms = 0.0
            tts_chunks_sent = 0
            tts_slice_log: List[Dict[str, Any]] = []
            first_audio_offset_ms: Optional[float] = None
            used_binary_audio_ws = False
            replay_waveforms: List[np.ndarray] = []
            replay_sr = settings.tts_sample_rate

            sentence_q: asyncio.Queue[Optional[Any]] = asyncio.Queue()
            tts_worker_task: Optional[asyncio.Task[None]] = None
            tts_preprocessor = (
                tts.create_streaming_preprocessor(force_lang="ta", ssml_mode="ninada")
                if stream_backend_tts
                else None
            )

            def _enqueue_preprocessed_text(raw_text: str) -> int:
                """Run `StreamingTTSPreprocessor` over complete text and enqueue `NinadaTTSClause` items."""
                nonlocal sentences_enqueued
                if not raw_text or tts_preprocessor is None:
                    return 0
                tts_preprocessor.reset()
                clauses = tts_preprocessor.process_text(raw_text)
                if clauses:
                    for cl in clauses:
                        sentence_q.put_nowait(cl)
                        sentences_enqueued += 1
                    return len(clauses)
                sentence_q.put_nowait(raw_text)
                sentences_enqueued += 1
                return 1

            if stream_backend_tts:
                if not tts.is_loaded and not cancel_event.is_set():
                    try:
                        await asyncio.to_thread(tts.load, True)
                    except TTSServiceError as load_err:
                        logger.warning("WebSocket TTS pre-warm failed: %s", load_err)

                async def _ninada_tts_worker() -> None:
                    nonlocal tts_total_gen_ms, tts_chunks_sent, first_audio_offset_ms, used_binary_audio_ws, replay_sr
                    seq = 0
                    loop = asyncio.get_running_loop()
                    while True:
                        sentence = await sentence_q.get()
                        if sentence is None or cancel_event.is_set():
                            break
                        # Explicit natural breath pause marker (float seconds) between progress & confirmation audio
                        if isinstance(sentence, (int, float)):
                            pause_s = max(0.05, min(2.0, float(sentence)))
                            sr = replay_sr or settings.tts_sample_rate
                            sil_wav = np.zeros(int(sr * pause_s), dtype=np.float32)
                            replay_waveforms.append(sil_wav)
                            tts_chunks_sent += 1
                            sent_bin = await self.send_audio_pcm_chunk(seq, sil_wav, sample_rate=sr)
                            if sent_bin:
                                used_binary_audio_ws = True
                            await self.send_event({
                                "type": "tts_stream_chunk",
                                "turn_id": turn_id,
                                "seq": seq,
                                "sample_rate": sr,
                                "duration_s": round(pause_s, 3),
                                "tts_generation_ms": 0.0,
                                "via_binary_ws": sent_bin,
                            })
                            seq += 1
                            continue
                        slice_q: asyncio.Queue[Optional[Tuple[np.ndarray, int, float]]] = asyncio.Queue()

                        def _produce_slices(item_in: Any = sentence) -> None:
                            try:
                                if isinstance(item_in, NinadaTTSClause):
                                    gen_iter = tts.synthesize_preprocessed_clause(
                                        item_in,
                                        speaker_id=speaker_id,
                                        emotion_id=emotion_id,
                                        length_scale=length_scale,
                                        cancel_check=cancel_event.is_set,
                                    )
                                else:
                                    gen_iter = tts.synthesize_waveform_stream(
                                        str(item_in),
                                        speaker_id=speaker_id,
                                        emotion_id=emotion_id,
                                        length_scale=length_scale,
                                        phone_lang="en",
                                        force_lang="ta",
                                        cancel_check=cancel_event.is_set,
                                    )
                                for pcm_slice, sr_val, g_ms in gen_iter:
                                    if cancel_event.is_set():
                                        break
                                    loop.call_soon_threadsafe(slice_q.put_nowait, (pcm_slice, sr_val, g_ms))
                            except TTSServiceError as tts_err:
                                logger.warning("Skipping non-synthesizable WS TTS clause: %s", tts_err)
                            except Exception as exc:
                                logger.warning("WS Ninada TTS slice error: %s", exc)
                            finally:
                                loop.call_soon_threadsafe(slice_q.put_nowait, None)

                        producer = asyncio.create_task(asyncio.to_thread(_produce_slices))
                        try:
                            while True:
                                item = await slice_q.get()
                                if item is None or cancel_event.is_set():
                                    break
                                wav, sr, gen_ms = item
                                replay_sr = sr
                                replay_waveforms.append(wav)
                                tts_total_gen_ms += gen_ms
                                tts_chunks_sent += 1

                                if seq == 0:
                                    first_audio_offset_ms = round((time.perf_counter() - t_e2e_start) * 1000.0, 1)
                                    await self.send_event({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})

                                sent_bin = await self.send_audio_pcm_chunk(seq, wav, sample_rate=sr)
                                if sent_bin:
                                    used_binary_audio_ws = True

                                slice_dur_s = round(float(wav.size) / float(sr), 3)
                                tts_slice_log.append({
                                    "seq": seq,
                                    "dur_s": slice_dur_s,
                                    "gen_ms": gen_ms,
                                    "t_offset_ms": round((time.perf_counter() - t_e2e_start) * 1000.0, 1),
                                })

                                await self.send_event({
                                    "type": "tts_stream_chunk",
                                    "turn_id": turn_id,
                                    "seq": seq,
                                    "sample_rate": sr,
                                    "duration_s": slice_dur_s,
                                    "tts_generation_ms": gen_ms,
                                    "via_binary_ws": sent_bin,
                                })
                                seq += 1
                        finally:
                            await producer

                tts_worker_task = asyncio.create_task(_ninada_tts_worker())

            stream_buf = ""
            sentences_enqueued = 0
            booking_tool_result_log: Optional[Dict[str, Any]] = None
            booking_confirmed_ok = False
            should_end_session = False
            try:
                if mem_state is not None and mem_state.action_code in TOOL_ACTION_CODES:
                    progress_msg = (
                        mem_state.booking_progress_reply
                        or "சரிங்க, ஒரு நிமிஷம் இருங்க, இப்போ உங்க ரெக்வெஸ்ட் பிராசஸ் பண்ணிட்டு இருக்கேன்."
                    )
                    await self.send_event({
                        "type": "booking_status",
                        "turn_id": turn_id,
                        "state": mem_state.state_name,
                        "action": mem_state.action_code,
                        "message": progress_msg,
                    })
                    await self.send_event({
                        "type": "llm_delta",
                        "turn_id": turn_id,
                        "token": progress_msg + " ",
                        "first_token_ms": round((time.perf_counter() - t_e2e_start) * 1000.0, 1),
                    })
                    if stream_backend_tts:
                        sentence_q.put_nowait(progress_msg)
                        sentences_enqueued += 1

                    async with queue.acquire("llm"):
                        booking_res, final_msg, state_updates = await llm.run_appointment_tool_action(
                            mem_state,
                            session_id=self.session_id,
                            phone_digit_style=self.phone_digit_style,
                            history=history,
                            user_text=user_text,
                        )
                    if cancel_event.is_set():
                        return

                    booking_tool_result_log = booking_res.to_log_dict()
                    metrics["booking_api_ms"] = round(booking_res.duration_ms, 2)
                    metrics["booking_api_status"] = booking_res.status
                    metrics["booking_api_action"] = booking_res.action
                    await self.send_event({
                        "type": "booking_tool_result",
                        "turn_id": turn_id,
                        "result": booking_tool_result_log,
                    })

                    next_action_code = str(state_updates.pop("action_code_next", mem_state.action_code))
                    next_state_name = str(state_updates.get("state_name") or mem_state.state_name)
                    mem_state.state_name = next_state_name
                    booking_confirmed_ok = bool(state_updates.get("confirmed", False))
                    if bool(state_updates.get("action_completed", False)):
                        should_end_session = True

                    reply_text = f"{progress_msg} {final_msg}".strip()
                    session_store.save_assistant_turn(
                        self.session_id,
                        assistant_text=reply_text,
                        action_code=next_action_code,
                        hospital_introduced=True,
                        verified=bool(state_updates.get("verified", mem_state.already_verified)),
                        confirmed=bool(state_updates.get("confirmed", False)),
                        state_name=next_state_name,
                        booking_api_result=booking_tool_result_log,
                        booking_updates=state_updates,
                    )

                    await self.send_event({
                        "type": "llm_done",
                        "turn_id": turn_id,
                        "text": reply_text,
                        "metrics": metrics,
                    })

                    if stream_backend_tts:
                        if final_msg:
                            # Insert a calm 0.65 s natural pause after "booking in progress" before speaking confirmation
                            sentence_q.put_nowait(0.65)
                            sentence_q.put_nowait(final_msg)
                            sentences_enqueued += 1
                        sentence_q.put_nowait(None)
                        if tts_worker_task is not None:
                            await tts_worker_task
                            tts_worker_task = None
                elif mem_state is not None and mem_state.action_code == "OPEN_QUESTION":
                    async with queue.acquire("llm"):
                        if cancel_event.is_set():
                            return
                        gen = await llm.generate_open_question_reply(
                            user_text,
                            mem_state=mem_state,
                            history=history,
                            cancel_event=cancel_event,
                        )
                    reply_text = (gen.text or "").strip() or mem_state.fallback_reply.strip()
                    metrics["llm_first_token_ms"] = gen.first_token_ms
                    metrics["llm_completion_ms"] = gen.completion_ms
                    metrics["template_state"] = mem_state.state_name
                    session_store.save_assistant_turn(
                        self.session_id,
                        assistant_text=reply_text,
                        action_code=mem_state.action_code,
                        hospital_introduced=True,
                        verified=mem_state.already_verified,
                        confirmed=mem_state.already_confirmed,
                        state_name=mem_state.state_name,
                    )
                    await self.send_event({
                        "type": "llm_delta",
                        "turn_id": turn_id,
                        "token": reply_text,
                        "first_token_ms": round((time.perf_counter() - t_e2e_start) * 1000.0, 1),
                    })
                    await self.send_event({
                        "type": "llm_done",
                        "turn_id": turn_id,
                        "text": reply_text,
                        "metrics": metrics,
                    })
                    if stream_backend_tts:
                        sentence_q.put_nowait(reply_text)
                        sentences_enqueued += 1
                        sentence_q.put_nowait(None)
                        if tts_worker_task is not None:
                            await tts_worker_task
                            tts_worker_task = None
                elif mem_state is not None and mem_state.fallback_reply:
                    t_tmpl_ms = round((time.perf_counter() - t_e2e_start) * 1000.0, 1)
                    reply_text = mem_state.fallback_reply.strip()
                    metrics["llm_first_token_ms"] = 0.0
                    metrics["llm_completion_ms"] = 0.0
                    metrics["template_state"] = mem_state.state_name

                    session_store.save_assistant_turn(
                        self.session_id,
                        assistant_text=reply_text,
                        action_code=mem_state.action_code,
                        hospital_introduced=(
                            mem_state.hospital_introduced
                            or mem_state.action_code in ("BARE_GREETING", "DIRECT_GREETING")
                        ),
                        verified=(mem_state.already_verified or mem_state.action_code == "VERIFY"),
                        confirmed=(mem_state.already_confirmed or mem_state.action_code == "CONFIRM"),
                        state_name=mem_state.state_name,
                    )

                    await self.send_event({
                        "type": "llm_delta",
                        "turn_id": turn_id,
                        "token": reply_text,
                        "first_token_ms": t_tmpl_ms,
                    })
                    await self.send_event({
                        "type": "llm_done",
                        "turn_id": turn_id,
                        "text": reply_text,
                        "metrics": metrics,
                    })

                    if stream_backend_tts:
                        sentence_q.put_nowait(reply_text)
                        sentences_enqueued += 1
                        sentence_q.put_nowait(None)
                        if tts_worker_task is not None:
                            await tts_worker_task
                            tts_worker_task = None
                elif sys_ops_result is not None:
                    kind = str(sys_ops_result.get("kind") or "")
                    reply_text = str(sys_ops_result.get("reply_text") or "").strip()
                    spoken_tts_text = str(sys_ops_result.get("spoken_text") or reply_text).strip()
                    exec_mode = str(sys_ops_result.get("execution_mode") or "")
                    ev_payload = sys_ops_result.get("event_payload") or {}
                    metrics["execution_mode"] = exec_mode
                    metrics["system_ops_kind"] = kind
                    if sys_ops_result.get("tool_name"):
                        metrics["dispatched_tool"] = sys_ops_result["tool_name"]
                    if isinstance(sys_ops_result.get("parsed_turn"), dict):
                        metrics["parsed_turn"] = sys_ops_result["parsed_turn"]
                    if isinstance(sys_ops_result.get("verification"), dict):
                        metrics["self_verification"] = sys_ops_result["verification"]
                    if kind == "email_draft_created":
                        metrics["email_draft_mode"] = True

                    if kind == "system_metrics":
                        await self.send_event({
                            "type": "system_tool_result",
                            "turn_id": turn_id,
                            "result": ev_payload,
                        })
                    elif kind == "command_approval_request":
                        await self.send_event({
                            "type": "command_approval_request",
                            "turn_id": turn_id,
                            "approval": ev_payload,
                        })
                    elif kind == "command_executed":
                        approval_payload = sys_ops_result.get("approval_payload") or {}
                        if isinstance(approval_payload, dict) and approval_payload:
                            await self.send_event({
                                "type": "command_approval_resolved",
                                "turn_id": turn_id,
                                "approval": approval_payload,
                            })
                        await self.send_event({
                            "type": "system_command_result",
                            "turn_id": turn_id,
                            "result": ev_payload,
                        })
                    elif kind == "n8n_webhook_result":
                        approval_payload = sys_ops_result.get("approval_payload")
                        if isinstance(approval_payload, dict) and approval_payload:
                            await self.send_event({
                                "type": "command_approval_resolved",
                                "turn_id": turn_id,
                                "approval": approval_payload,
                            })
                        await self.send_event({
                            "type": "n8n_tool_result",
                            "turn_id": turn_id,
                            "result": ev_payload,
                        })
                    elif kind == "command_rejected":
                        await self.send_event({
                            "type": "command_approval_resolved",
                            "turn_id": turn_id,
                            "approval": ev_payload,
                        })

                    t_sys_ms = round((time.perf_counter() - t_e2e_start) * 1000.0, 1)
                    metrics["llm_first_token_ms"] = t_sys_ms
                    metrics["llm_completion_ms"] = t_sys_ms
                    await self.send_event({
                        "type": "llm_delta",
                        "turn_id": turn_id,
                        "token": reply_text,
                        "first_token_ms": t_sys_ms,
                    })
                    await self.send_event({
                        "type": "llm_done",
                        "turn_id": turn_id,
                        "text": reply_text,
                        "metrics": metrics,
                    })
                    if stream_backend_tts and spoken_tts_text:
                        _enqueue_preprocessed_text(spoken_tts_text)
                        sentence_q.put_nowait(None)
                        if tts_worker_task is not None:
                            await tts_worker_task
                            tts_worker_task = None
                elif mem_state is None:
                    # Single-pass native Gemma 4 E2B streaming with all permitted tools
                    # (get_system_metrics, request_command_execution, check_email, and all /features n8n webhooks).
                    # Real-time LLM deltas stream directly through StreamingTTSPreprocessor -> Ninada TTS!
                    tool_call_ev: Optional[Dict[str, Any]] = None
                    async with queue.acquire("llm"):
                        async for ev in llm.stream_chat_with_tools(
                            user_text,
                            history=history,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            cancel_event=cancel_event,
                            session_id=self.session_id,
                        ):
                            if cancel_event.is_set():
                                return
                            if ev["type"] == "delta":
                                tok = ev["token"]
                                await self.send_event({
                                    "type": "llm_delta",
                                    "turn_id": turn_id,
                                    "token": tok,
                                    "first_token_ms": ev["first_token_ms"],
                                })
                                if overlap_llm_tts and tts_preprocessor is not None:
                                    # Stream token deltas directly into StreamingTTSPreprocessor
                                    for clause in tts_preprocessor.push(tok):
                                        sentence_q.put_nowait(clause)
                                        sentences_enqueued += 1
                            elif ev["type"] == "tool_call":
                                tool_call_ev = ev
                                metrics["llm_first_token_ms"] = ev["first_token_ms"]
                                metrics["llm_completion_ms"] = ev["completion_ms"]
                                metrics["llm_tool_call"] = ev["name"]
                            elif ev["type"] == "done":
                                raw_llm_text = ev["text"]
                                reply_text = raw_llm_text
                                metrics["llm_first_token_ms"] = ev["first_token_ms"]
                                metrics["llm_completion_ms"] = ev["completion_ms"]
                                mem_ret = ev.get("memory_retrieval")
                                if isinstance(mem_ret, dict):
                                    metrics["episodic_memory_recalled"] = mem_ret.get("recalled_count", 0)
                                    metrics["episodic_retrieval_ms"] = mem_ret.get("retrieval_ms", 0.0)
                                    metrics["episodic_mode"] = mem_ret.get("mode", "skip")
                                    if mem_ret.get("recalled_count", 0) > 0:
                                        await self.send_event({
                                            "type": "memory_recalled",
                                            "turn_id": turn_id,
                                            "retrieval": mem_ret,
                                        })

                    if cancel_event.is_set():
                        return

                    if tool_call_ev is not None:
                        sys_ops_result = await llm.execute_llm_tool_call(
                            str(tool_call_ev["name"]),
                            dict(tool_call_ev.get("arguments") or {}),
                            user_text=user_text,
                            session_id=self.session_id,
                            has_screen=True,
                            history=history,
                        )
                        if cancel_event.is_set():
                            return
                        if sys_ops_result is not None:
                            kind = str(sys_ops_result.get("kind") or "")
                            reply_text = str(sys_ops_result.get("reply_text") or "").strip()
                            spoken_tts_text = str(sys_ops_result.get("spoken_text") or reply_text).strip()
                            metrics["execution_mode"] = str(sys_ops_result.get("execution_mode") or "")
                            metrics["system_ops_kind"] = kind
                            if sys_ops_result.get("tool_name"):
                                metrics["dispatched_tool"] = sys_ops_result["tool_name"]
                            if isinstance(sys_ops_result.get("verification"), dict):
                                metrics["self_verification"] = sys_ops_result["verification"]
                            ev_payload = sys_ops_result.get("event_payload") or {}

                            if kind == "system_metrics":
                                await self.send_event({
                                    "type": "system_tool_result",
                                    "turn_id": turn_id,
                                    "result": ev_payload,
                                })
                            elif kind == "command_approval_request":
                                await self.send_event({
                                    "type": "command_approval_request",
                                    "turn_id": turn_id,
                                    "approval": ev_payload,
                                })
                            elif kind == "command_executed":
                                await self.send_event({
                                    "type": "system_command_result",
                                    "turn_id": turn_id,
                                    "result": ev_payload,
                                })
                            elif kind == "n8n_webhook_result":
                                await self.send_event({
                                    "type": "n8n_tool_result",
                                    "turn_id": turn_id,
                                    "result": ev_payload,
                                })

                            await self.send_event({
                                "type": "llm_delta",
                                "turn_id": turn_id,
                                "token": reply_text,
                                "first_token_ms": metrics.get("llm_first_token_ms", 0.0),
                            })
                            await self.send_event({
                                "type": "llm_done",
                                "turn_id": turn_id,
                                "text": reply_text,
                                "metrics": metrics,
                            })
                            if stream_backend_tts and spoken_tts_text:
                                _enqueue_preprocessed_text(spoken_tts_text)
                                sentence_q.put_nowait(None)
                                if tts_worker_task is not None:
                                    await tts_worker_task
                                    tts_worker_task = None
                        else:
                            reply_text = "சாரிங்க, அந்த action இப்போ run பண்ண முடியல. கொஞ்சம் தெளிவா சொல்லுங்க."
                            await self.send_event({
                                "type": "llm_done",
                                "turn_id": turn_id,
                                "text": reply_text,
                                "metrics": metrics,
                            })
                            if stream_backend_tts:
                                _enqueue_preprocessed_text(reply_text)
                                sentence_q.put_nowait(None)
                                if tts_worker_task is not None:
                                    await tts_worker_task
                                    tts_worker_task = None
                    else:
                        await self.send_event({
                            "type": "llm_done",
                            "turn_id": turn_id,
                            "text": reply_text,
                            "metrics": metrics,
                        })
                        if stream_backend_tts:
                            if overlap_llm_tts and tts_preprocessor is not None:
                                for clause in tts_preprocessor.flush():
                                    sentence_q.put_nowait(clause)
                                    sentences_enqueued += 1
                                if sentences_enqueued == 0 and reply_text:
                                    _enqueue_preprocessed_text(reply_text)
                            elif reply_text:
                                _enqueue_preprocessed_text(reply_text)
                            sentence_q.put_nowait(None)
                            if tts_worker_task is not None:
                                await tts_worker_task
                                tts_worker_task = None
                else:
                    async with queue.acquire("llm"):
                        async for ev in llm.stream_chat(
                            user_text,
                            history=history,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            cancel_event=cancel_event,
                            memory_state=mem_state,
                            state_context=nlp_state_ctx,
                            session_id=self.session_id,
                        ):
                            if cancel_event.is_set():
                                return
                            if ev["type"] == "delta":
                                tok = ev["token"]
                                if overlap_llm_tts or mem_state is None:
                                    await self.send_event({
                                        "type": "llm_delta",
                                        "turn_id": turn_id,
                                        "token": tok,
                                        "first_token_ms": ev["first_token_ms"],
                                    })
                                if overlap_llm_tts:
                                    stream_buf += tok
                                    ready_sents, stream_buf = _extract_continuous_sentences(
                                        stream_buf,
                                        is_first=(sentences_enqueued == 0),
                                    )
                                    for sent in ready_sents:
                                        cleaned_sent = llm.clean_streaming_chunk(sent)
                                        if cleaned_sent:
                                            sentence_q.put_nowait(cleaned_sent)
                                            sentences_enqueued += 1
                            elif ev["type"] == "done":
                                raw_llm_text = ev["text"]
                                reply_text = raw_llm_text
                                metrics["llm_first_token_ms"] = ev["first_token_ms"]
                                metrics["llm_completion_ms"] = ev["completion_ms"]

                    if cancel_event.is_set():
                        return

                    if mem_state is not None:
                        reply_text, guardrail_reason = validate_reply_against_state(reply_text, mem_state)
                        if guardrail_reason:
                            logger.warning(
                                "WebSocket guardrail (%s) corrected LLM reply for %s: %r -> %r",
                                guardrail_reason,
                                self.session_id,
                                raw_llm_text,
                                reply_text,
                            )
                        session_store.save_assistant_turn(
                            self.session_id,
                            assistant_text=reply_text,
                            action_code=mem_state.action_code,
                            hospital_introduced=(
                                mem_state.hospital_introduced
                                or mem_state.action_code in ("BARE_GREETING", "DIRECT_GREETING")
                            ),
                            verified=(mem_state.already_verified or mem_state.action_code == "VERIFY"),
                            confirmed=(mem_state.already_confirmed or mem_state.action_code == "CONFIRM"),
                            state_name=mem_state.state_name,
                        )

                    await self.send_event({
                        "type": "llm_done",
                        "turn_id": turn_id,
                        "text": reply_text,
                        "metrics": metrics,
                    })

                    if stream_backend_tts:
                        if overlap_llm_tts:
                            leftover = llm.clean_streaming_chunk(stream_buf)
                            if leftover:
                                sentence_q.put_nowait(leftover)
                                sentences_enqueued += 1
                            elif sentences_enqueued == 0 and reply_text:
                                sentence_q.put_nowait(reply_text)
                                sentences_enqueued += 1
                        elif reply_text:
                            sentence_q.put_nowait(reply_text)
                            sentences_enqueued += 1
                        sentence_q.put_nowait(None)
                        if tts_worker_task is not None:
                            await tts_worker_task
                            tts_worker_task = None
            finally:
                if tts_worker_task is not None and not tts_worker_task.done():
                    sentence_q.put_nowait(None)
                    try:
                        await tts_worker_task
                    except (asyncio.CancelledError, Exception):
                        pass

            def _record_dual_memory_turn() -> None:
                if mem_state is None and user_text and reply_text:
                    try:
                        active_p = llm.tools_registry.get_active_persona()
                        get_dual_memory_manager().record_turn(
                            self.session_id,
                            user_text,
                            reply_text,
                            persona=active_p,
                            metadata={"turn_id": turn_id, "transport": "websocket"},
                        )
                    except Exception as dm_exc:
                        logger.warning("DualMemory record_turn failed (%s): %s", self.session_id, dm_exc)

            def _build_turn_log_payload() -> Dict[str, Any]:
                active_p = llm.tools_registry.get_active_persona()
                payload: Dict[str, Any] = {
                    "event": "turn_complete",
                    "session_id": self.session_id,
                    "turn_id": turn_id,
                    "persona": active_p,
                    "llm_model": llm.active_model_name,
                    "input_mode": "voice" if msg_type in ("speech_end", "audio_utterance") else "text",
                    "history_len": len(history),
                    "phone_digit_style": self.phone_digit_style,
                    "user_text": user_text,
                    "assistant_text": reply_text,
                    "tts_slices": tts_slice_log,
                    "metrics": metrics,
                }
                if mem_state is not None:
                    payload["session_json"] = str(session_store.session_file_path(self.session_id))
                    payload["memory"] = {
                        "turn": mem_state.turn_number,
                        "state_name": mem_state.state_name,
                        "action_code": mem_state.action_code,
                        "booking_for": mem_state.booking_for,
                        "booking_for_known": mem_state.booking_for_known,
                        "name": mem_state.patient_name,
                        "age": mem_state.patient_age,
                        "reason": mem_state.consultation_reason,
                        "appointment_date": mem_state.appointment_date,
                        "phone": mem_state.phone_number,
                        "verified": mem_state.already_verified or mem_state.action_code == "VERIFY",
                        "confirmed": mem_state.already_confirmed or booking_confirmed_ok,
                        "next_action": mem_state.next_action,
                    }
                if sys_ops_result is not None:
                    payload["system_ops"] = {
                        "kind": sys_ops_result.get("kind"),
                        "execution_mode": sys_ops_result.get("execution_mode"),
                        "event_payload": sys_ops_result.get("event_payload"),
                    }
                if booking_tool_result_log is not None:
                    payload["booking_tool_result"] = booking_tool_result_log
                if llm_decision is not None:
                    payload["llm_decision"] = llm_decision
                if raw_stt_text and raw_stt_text != user_text:
                    payload["raw_stt_text"] = raw_stt_text
                if guardrail_reason:
                    payload["guardrail_triggered"] = guardrail_reason
                    payload["raw_llm_text"] = raw_llm_text
                return payload

            if stream_backend_tts and reply_text:
                if cancel_event.is_set():
                    return

                replay_url: Optional[str] = None
                if replay_waveforms:
                    merged_wav = np.concatenate(replay_waveforms).astype(np.float32)
                    wav_bytes = encode_wav_bytes(merged_wav, sample_rate=replay_sr)
                    self._store_replay_wav(turn_id, wav_bytes)
                    replay_url = f"/api/ws/replay/{self.session_id}/{turn_id}"

                metrics["tts_generation_ms"] = round(tts_total_gen_ms, 2)
                metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                if first_audio_offset_ms is not None:
                    metrics["time_to_first_audio_ms"] = first_audio_offset_ms
                if mem_state is not None:
                    if mem_state.action_code == "GOODBYE":
                        should_end_session = True
                elif is_explicit_goodbye(user_text):
                    should_end_session = True
                _record_dual_memory_turn()
                log_conversation_event(_build_turn_log_payload())
                await self.send_event({
                    "type": "turn_complete",
                    "turn_id": turn_id,
                    "end_session": should_end_session,
                    "tts_chunks_sent": tts_chunks_sent,
                    "audio_via_ws": tts_chunks_sent > 0,
                    "audio_via_binary_ws": used_binary_audio_ws,
                    "replay_url": replay_url,
                    "metrics": metrics,
                })
                return

            # Sequential Low-Memory Mode path (still streams binary PCM over WebSocket)
            if voice_playback and tts_mode == "backend-onnx" and reply_text:
                await self.send_event({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})
                async with queue.acquire("tts"):
                    if cancel_event.is_set():
                        return
                    wav, sr, gen_ms, _ = await asyncio.to_thread(
                        tts.synthesize_waveform,
                        spoken_tts_text or reply_text,
                        speaker_id=speaker_id,
                        emotion_id=emotion_id,
                        length_scale=length_scale,
                        phone_lang="en",
                        force_lang="ta",
                    )
                if cancel_event.is_set():
                    return

                sent_bin = await self.send_audio_pcm_chunk(0, wav, sample_rate=sr)
                wav_bytes = encode_wav_bytes(wav, sample_rate=sr)
                self._store_replay_wav(turn_id, wav_bytes)
                replay_url = f"/api/ws/replay/{self.session_id}/{turn_id}"

                metrics["tts_generation_ms"] = gen_ms
                metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                if mem_state is not None and mem_state.action_code == "GOODBYE":
                    should_end_session = True
                elif mem_state is None and is_explicit_goodbye(user_text):
                    should_end_session = True
                _record_dual_memory_turn()
                log_conversation_event(_build_turn_log_payload())
                await self.send_event({
                    "type": "turn_complete",
                    "turn_id": turn_id,
                    "end_session": should_end_session,
                    "tts_chunks_sent": 1,
                    "audio_via_ws": sent_bin,
                    "audio_via_binary_ws": sent_bin,
                    "replay_url": replay_url,
                    "metrics": metrics,
                })
            else:
                if mem_state is not None and mem_state.action_code == "GOODBYE":
                    should_end_session = True
                elif mem_state is None and is_explicit_goodbye(user_text):
                    should_end_session = True
                metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                _record_dual_memory_turn()
                log_conversation_event(_build_turn_log_payload())
                await self.send_event({
                    "type": "turn_complete",
                    "turn_id": turn_id,
                    "end_session": should_end_session,
                    "audio_via_ws": False,
                    "metrics": metrics,
                })

        except asyncio.CancelledError:
            if mem_state is not None and mem_state.action_code == "UNCLEAR_PHONE" and not mem_state.phone_number:
                partial_digits = "".join(re.findall(r"\d", user_text))
                if 1 <= len(partial_digits) <= 9:
                    self._cancelled_phone_prefix = partial_digits
                    self._cancelled_phone_ts = time.monotonic()
            log_conversation_event({
                "event": "turn_cancelled",
                "session_id": self.session_id,
                "turn_id": turn_id,
                "elapsed_ms": round((time.perf_counter() - t_e2e_start) * 1000.0, 1),
            })
            await self.send_event({"type": "cancelled", "turn_id": turn_id})
            raise
        except (STTServiceError, LLMServiceError, TTSServiceError) as exc:
            await self.send_event({
                "type": "error",
                "turn_id": turn_id,
                "code": "MODEL_ERROR",
                "message": str(exc),
            })
            await self.send_event({"type": "state", "turn_id": turn_id, "state": "ERROR"})
        except Exception as exc:
            logger.exception("Unexpected pipeline error in WS session %s", self.session_id)
            await self.send_event({
                "type": "error",
                "turn_id": turn_id,
                "code": "INTERNAL_ERROR",
                "message": f"WebSocket pipeline error: {exc}",
            })
            await self.send_event({"type": "state", "turn_id": turn_id, "state": "ERROR"})

    async def _respond_direct_colloquial(
        self,
        *,
        turn_id: str,
        user_text: str,
        reply_text: str,
        event_name: str,
        voice_playback: bool,
        tts_mode: str,
        speaker_id: int,
        emotion_id: int,
        length_scale: float,
        metrics: Dict[str, Any],
        t_e2e_start: float,
        cancel_event: asyncio.Event,
        in_standby_after: bool = False,
    ) -> None:
        """Emit an immediate respectful colloquial Tamil response (e.g., wake ack or standby ack) with TTS."""
        await self.send_event({
            "type": "llm_delta",
            "turn_id": turn_id,
            "token": reply_text,
            "first_token_ms": round((time.perf_counter() - t_e2e_start) * 1000.0, 1),
        })
        await self.send_event({
            "type": "llm_done",
            "turn_id": turn_id,
            "text": reply_text,
            "in_standby": in_standby_after,
            "metrics": metrics,
        })

        if cancel_event.is_set():
            return

        tts_chunks_sent = 0
        used_binary_ws = False
        replay_url: Optional[str] = None
        tts_gen_ms = 0.0

        if voice_playback and tts_mode == "backend-onnx":
            tts = get_tts_service()
            queue = get_inference_queue()
            replay_waveforms: List[np.ndarray] = []
            replay_sr = self.settings.tts_sample_rate
            await self.send_event({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})
            async with queue.acquire("tts"):
                if cancel_event.is_set():
                    return
                slices = await asyncio.to_thread(
                    lambda: list(
                        tts.synthesize_waveform_stream(
                            reply_text,
                            speaker_id=speaker_id,
                            emotion_id=emotion_id,
                            length_scale=length_scale,
                            phone_lang="en",
                            force_lang="ta",
                            cancel_check=cancel_event.is_set,
                        )
                    )
                )
            for wav, sr, gen_ms in slices:
                if cancel_event.is_set():
                    return
                replay_waveforms.append(wav)
                replay_sr = sr
                tts_gen_ms += gen_ms
                sent_bin = await self.send_audio_pcm_chunk(tts_chunks_sent, wav, sample_rate=sr)
                if sent_bin:
                    used_binary_ws = True
                await self.send_event({
                    "type": "tts_stream_chunk",
                    "turn_id": turn_id,
                    "seq": tts_chunks_sent,
                    "sample_rate": sr,
                    "duration_s": round(float(wav.size) / float(sr), 3) if sr > 0 else 0.0,
                    "tts_generation_ms": round(gen_ms, 2),
                    "via_binary_ws": sent_bin,
                })
                tts_chunks_sent += 1
            if replay_waveforms:
                merged_wav = np.concatenate(replay_waveforms).astype(np.float32)
                self._store_replay_wav(turn_id, encode_wav_bytes(merged_wav, sample_rate=replay_sr))
                replay_url = f"/api/ws/replay/{self.session_id}/{turn_id}"

        metrics["tts_generation_ms"] = round(tts_gen_ms, 2)
        metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
        log_conversation_event({
            "event": event_name,
            "session_id": self.session_id,
            "turn_id": turn_id,
            "user_text": user_text,
            "assistant_text": reply_text,
            "in_standby": in_standby_after,
            "metrics": metrics,
        })
        await self.send_event({
            "type": "turn_complete",
            "turn_id": turn_id,
            "in_standby": in_standby_after,
            "end_session": False,
            "tts_chunks_sent": tts_chunks_sent,
            "audio_via_ws": tts_chunks_sent > 0,
            "audio_via_binary_ws": used_binary_ws,
            "replay_url": replay_url,
            "metrics": metrics,
        })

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

        await self.send_event({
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
            await self.send_event({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})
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
                    force_lang="ta",
                )
            if cancel_event.is_set():
                return

            sent_bin = await self.send_audio_pcm_chunk(0, wav, sample_rate=sr)
            wav_bytes = encode_wav_bytes(wav, sample_rate=sr)
            self._store_replay_wav(turn_id, wav_bytes)
            replay_url = f"/api/ws/replay/{self.session_id}/{turn_id}"

            metrics["tts_generation_ms"] = gen_ms
            metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
            await self.send_event({
                "type": "turn_complete",
                "turn_id": turn_id,
                "tts_chunks_sent": 1,
                "audio_via_ws": sent_bin,
                "audio_via_binary_ws": sent_bin,
                "replay_url": replay_url,
                "clarification": True,
                "metrics": metrics,
            })
        else:
            metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
            await self.send_event({
                "type": "turn_complete",
                "turn_id": turn_id,
                "audio_via_ws": False,
                "clarification": True,
                "metrics": metrics,
            })

    async def _run_command_approval_turn(self, msg: Dict[str, Any], cancel_event: asyncio.Event) -> None:
        """Handle explicit UI Approve/Reject action for a staged Human-in-the-Loop command."""
        settings = reload_env_settings()
        tts = get_tts_service()
        queue = get_inference_queue()
        sys_ops = get_system_ops_manager()

        turn_id = str(msg.get("turn_id") or f"cmd-act-{int(time.time() * 1000)}")
        approval_id = str(msg.get("approval_id") or "").strip() or None
        decision = str(msg.get("decision") or "").strip().lower()
        req_settings: Dict[str, Any] = msg.get("settings") or {}
        voice_playback = bool(req_settings.get("voice_playback", True))
        tts_mode = req_settings.get("tts_mode", "backend-onnx")
        speaker_id = settings.tts_speaker_id
        emotion_id = settings.tts_emotion_id
        length_scale = settings.tts_length_scale

        t0 = time.perf_counter()
        metrics: Dict[str, Any] = {
            "transport": "websocket",
            "execution_mode": "human_in_the_loop",
        }
        try:
            await self.send_event({"type": "state", "turn_id": turn_id, "state": "GENERATING_RESPONSE"})
            wh_mgr = get_n8n_approval_manager()
            pending_wh = wh_mgr.get_pending(self.session_id)
            if pending_wh is not None and (not approval_id or pending_wh.approval_id == approval_id):
                if decision == "approve":
                    consumed = wh_mgr.consume(self.session_id, approval_id=pending_wh.approval_id)
                    assert consumed is not None
                    wh_res = await execute_n8n_webhook(
                        consumed.webhook,
                        user_text=consumed.user_text,
                        params=consumed.params,
                        session_id=self.session_id,
                        persona=consumed.persona,
                    )
                    reply_text = wh_res.display_text
                    spoken_tts_text = wh_res.spoken_text
                    metrics["system_ops_kind"] = "n8n_webhook_executed"
                    await self.send_event({
                        "type": "command_approval_resolved",
                        "turn_id": turn_id,
                        "approval": {
                            **consumed.to_event_dict(),
                            "status": "executed" if wh_res.ok else "failed",
                        },
                    })
                    await self.send_event({
                        "type": "n8n_tool_result",
                        "turn_id": turn_id,
                        "result": wh_res.to_event_dict(),
                    })
                else:
                    rej_wh = wh_mgr.reject(self.session_id, approval_id=pending_wh.approval_id)
                    lbl = str((rej_wh or pending_wh).webhook.get("display_name") or "n8n action")
                    reply_text = f"சரிங்க, {lbl} cancel பண்ணிட்டேன். எதுவும் send ஆகல."
                    spoken_tts_text = reply_text
                    metrics["system_ops_kind"] = "n8n_webhook_rejected"
                    await self.send_event({
                        "type": "command_approval_resolved",
                        "turn_id": turn_id,
                        "approval": {
                            **(rej_wh.to_event_dict() if rej_wh else pending_wh.to_event_dict()),
                            "status": "rejected",
                        },
                    })
                # Reuse pending object reference for logging below
                pending = pending_wh  # type: ignore[assignment]
            else:
                pending = sys_ops.get_pending_approval(self.session_id)
                if pending is None or (approval_id and pending.approval_id != approval_id):
                    reply_text = "இந்த command approval ஏற்கனவே expire ஆகிடுச்சு இல்ல cancel ஆயிடுச்சுங்க."
                    await self.send_event({
                        "type": "llm_done",
                        "turn_id": turn_id,
                        "text": reply_text,
                        "metrics": metrics,
                    })
                    await self.send_event({
                        "type": "turn_complete",
                        "turn_id": turn_id,
                        "audio_via_ws": False,
                        "metrics": metrics,
                    })
                    return

                if decision == "approve":
                    exec_res = await sys_ops.execute_approved_command(
                        self.session_id,
                        approval_id=pending.approval_id,
                    )
                    reply_text = exec_res.display_summary or exec_res.spoken_summary
                    spoken_tts_text = exec_res.spoken_summary
                    metrics["system_ops_kind"] = "command_executed"
                    await self.send_event({
                        "type": "command_approval_resolved",
                        "turn_id": turn_id,
                        "approval": {
                            **pending.to_event_dict(),
                            "status": "executed" if exec_res.ok else "failed",
                            "exit_code": exec_res.exit_code,
                            "stdout": exec_res.stdout,
                            "stderr": exec_res.stderr,
                        },
                    })
                    await self.send_event({
                        "type": "system_command_result",
                        "turn_id": turn_id,
                        "result": exec_res.to_event_dict(),
                    })
                else:
                    rejected = sys_ops.reject_pending_command(self.session_id, approval_id=pending.approval_id)
                    cmd_lbl = rejected.command if rejected else pending.command
                    reply_text = f"சரிங்க, `{cmd_lbl}` command-ஐ cancel பண்ணிட்டேன். எதுவும் execute ஆகல."
                    spoken_tts_text = "சரிங்க, அந்த command-ஐ cancel பண்ணிட்டேன். எதுவும் execute ஆகல."
                    metrics["system_ops_kind"] = "command_rejected"
                    await self.send_event({
                        "type": "command_approval_resolved",
                        "turn_id": turn_id,
                        "approval": {
                            **(rejected.to_event_dict() if rejected else pending.to_event_dict()),
                            "status": "rejected",
                        },
                    })

            if cancel_event.is_set():
                return

            await self.send_event({
                "type": "llm_delta",
                "turn_id": turn_id,
                "token": reply_text,
                "first_token_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            })
            await self.send_event({
                "type": "llm_done",
                "turn_id": turn_id,
                "text": reply_text,
                "metrics": metrics,
            })

            tts_chunks_sent = 0
            used_binary_ws = False
            replay_url: Optional[str] = None
            tts_gen_ms = 0.0
            if voice_playback and tts_mode == "backend-onnx" and spoken_tts_text and not cancel_event.is_set():
                replay_waveforms: List[np.ndarray] = []
                replay_sr = settings.tts_sample_rate
                await self.send_event({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})
                async with queue.acquire("tts"):
                    if cancel_event.is_set():
                        return
                    slices = await asyncio.to_thread(
                        lambda: list(
                            tts.synthesize_waveform_stream(
                                spoken_tts_text,
                                speaker_id=speaker_id,
                                emotion_id=emotion_id,
                                length_scale=length_scale,
                                phone_lang="en",
                                force_lang="ta",
                                cancel_check=cancel_event.is_set,
                            )
                        )
                    )
                for wav, sr, gen_ms in slices:
                    if cancel_event.is_set():
                        return
                    replay_waveforms.append(wav)
                    replay_sr = sr
                    tts_gen_ms += gen_ms
                    sent_bin = await self.send_audio_pcm_chunk(tts_chunks_sent, wav, sample_rate=sr)
                    if sent_bin:
                        used_binary_ws = True
                    await self.send_event({
                        "type": "tts_stream_chunk",
                        "turn_id": turn_id,
                        "seq": tts_chunks_sent,
                        "sample_rate": sr,
                        "duration_s": round(float(wav.size) / float(sr), 3) if sr > 0 else 0.0,
                        "tts_generation_ms": round(gen_ms, 2),
                        "via_binary_ws": sent_bin,
                    })
                    tts_chunks_sent += 1
                if replay_waveforms:
                    merged_wav = np.concatenate(replay_waveforms).astype(np.float32)
                    self._store_replay_wav(turn_id, encode_wav_bytes(merged_wav, sample_rate=replay_sr))
                    replay_url = f"/api/ws/replay/{self.session_id}/{turn_id}"

            metrics["tts_generation_ms"] = round(tts_gen_ms, 2)
            metrics["end_to_end_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            log_conversation_event({
                "event": "command_approval",
                "session_id": self.session_id,
                "turn_id": turn_id,
                "approval_id": pending.approval_id,
                "decision": decision,
                "command": getattr(pending, "command", getattr(pending, "command_preview", "")),
                "user_text": f"[UI {decision}] {getattr(pending, 'command', getattr(pending, 'command_preview', ''))}",
                "assistant_text": reply_text,
                "metrics": metrics,
            })
            await self.send_event({
                "type": "turn_complete",
                "turn_id": turn_id,
                "tts_chunks_sent": tts_chunks_sent,
                "audio_via_ws": tts_chunks_sent > 0,
                "audio_via_binary_ws": used_binary_ws,
                "replay_url": replay_url,
                "metrics": metrics,
            })
        except asyncio.CancelledError:
            await self.send_event({"type": "cancelled", "turn_id": turn_id})
            raise
        except Exception as exc:
            logger.exception("Command approval turn failed for session %s", self.session_id)
            await self.send_event({
                "type": "error",
                "turn_id": turn_id,
                "code": "COMMAND_APPROVAL_ERROR",
                "message": str(exc),
            })
            await self.send_event({"type": "state", "turn_id": turn_id, "state": "ERROR"})

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        get_system_ops_manager().clear_session(self.session_id)
        get_n8n_approval_manager().clear_session(self.session_id)
        get_dual_memory_manager().working.clear_session(self.session_id)
        await self.cancel_active_turn()
        try:
            await self.ws.close()
        except Exception:
            pass
        self._replay_wavs.clear()


class WsVoiceManager:
    """Manages active full-duplex Binary WebSocket voice sessions & replay WAV cache."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._sessions: Dict[str, WsVoiceSession] = {}
        self._lock = asyncio.Lock()

    def get_session(self, session_id: str) -> Optional[WsVoiceSession]:
        return self._sessions.get(session_id)

    def get_status(self) -> Dict[str, Any]:
        return {
            "transport": "websocket-binary",
            "active_sessions": len(self._sessions),
            "sessions": [s.get_status() for s in self._sessions.values()],
        }

    async def create_session(
        self,
        websocket: WebSocket,
        *,
        session_id: Optional[str] = None,
    ) -> WsVoiceSession:
        assigned_id = session_id or f"ws-{uuid.uuid4().hex[:12]}"
        if assigned_id in self._sessions:
            await self.close_session(assigned_id)
        session = WsVoiceSession(assigned_id, websocket, self.settings)
        async with self._lock:
            self._sessions[assigned_id] = session
        return session

    async def close_session(self, session_id: str) -> bool:
        async with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        await session.close()
        logger.info("Closed Binary WebSocket session %s", session_id)
        return True

    async def close_all(self) -> None:
        async with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        if sessions:
            await asyncio.gather(*(s.close() for s in sessions), return_exceptions=True)
            logger.info("Closed all %d Binary WebSocket voice sessions.", len(sessions))


_ws_voice_manager: Optional[WsVoiceManager] = None


def get_ws_voice_manager() -> WsVoiceManager:
    global _ws_voice_manager
    if _ws_voice_manager is None:
        _ws_voice_manager = WsVoiceManager()
    return _ws_voice_manager
