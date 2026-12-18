"""WebSocket endpoint (/ws/conversation) with real-time streaming Tamil TTS & instant cancellation."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.audio.processing import AudioValidationError, validate_and_prepare_pcm16k
from app.config import get_settings, reload_env_settings
from app.services.conversation_memory import (
    AppointmentMemoryState,
    build_hospital_memory_state,
    validate_reply_against_state,
)
from app.services.llm_service import LLMServiceError, TOOL_ACTION_CODES, get_llm_service
from app.services.pipeline_queue import get_inference_queue
from app.services.session_store import get_session_store
from app.services.stt_service import STTServiceError, get_stt_service
from app.services.tamil_normalizer import (
    detect_spoken_phone_language,
    extract_ready_streaming_phrases as _extract_ready_sentences,
)
from app.services.tts_service import TTSServiceError, get_tts_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["websocket"])


@router.websocket("/ws/conversation")
async def conversation_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    settings = get_settings()
    stt = get_stt_service()
    llm = get_llm_service()
    tts = get_tts_service()
    queue = get_inference_queue()

    active_task: Optional[asyncio.Task[None]] = None
    active_cancel: Optional[asyncio.Event] = None
    phone_digit_style: str = "ta"
    ws_session_id = f"ws-{uuid.uuid4().hex[:12]}"
    session_store = get_session_store()

    async def safe_send(payload: Dict[str, Any]) -> None:
        try:
            await websocket.send_json(payload)
        except Exception:
            pass

    async def cancel_active_turn() -> None:
        nonlocal active_task, active_cancel
        if active_cancel is not None:
            active_cancel.set()
        if active_task is not None and not active_task.done():
            active_task.cancel()
            try:
                await active_task
            except (asyncio.CancelledError, Exception):
                pass
        active_task = None
        active_cancel = None

    async def run_turn(msg: Dict[str, Any], cancel_event: asyncio.Event) -> None:
        nonlocal phone_digit_style
        live_settings = reload_env_settings()
        turn_id = msg.get("turn_id") or str(int(time.time() * 1000))
        history: List[Dict[str, str]] = msg.get("history") or []
        req_settings: Dict[str, Any] = msg.get("settings") or {}
        temperature = req_settings.get("temperature")
        if temperature is None:
            temperature = live_settings.llm_temperature
        max_tokens = req_settings.get("max_tokens")
        if max_tokens is None:
            max_tokens = live_settings.llm_max_tokens
        tts_mode = req_settings.get("tts_mode", "backend-onnx")
        speaker_id = live_settings.tts_speaker_id
        emotion_id = live_settings.tts_emotion_id
        length_scale = live_settings.tts_length_scale
        voice_playback = bool(req_settings.get("voice_playback", True))
        low_memory = req_settings.get("low_memory_mode")
        if isinstance(low_memory, bool):
            settings.low_memory_mode = low_memory

        t_e2e_start = time.perf_counter()
        metrics: Dict[str, Any] = {}
        user_text = ""

        try:
            # Step 1: STT if audio utterance provided
            if msg.get("type") == "audio_utterance":
                await safe_send({"type": "state", "turn_id": turn_id, "state": "PROCESSING_SPEECH"})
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
                    await safe_send({
                        "type": "error",
                        "turn_id": turn_id,
                        "code": "INVALID_AUDIO",
                        "message": str(exc),
                    })
                    await safe_send({"type": "state", "turn_id": turn_id, "state": "IDLE"})
                    return

                async with queue.acquire("stt"):
                    if cancel_event.is_set():
                        return
                    stt_res = await asyncio.to_thread(
                        stt.transcribe_waveform,
                        waveform,
                        settings.stt_sample_rate,
                    )

                user_text = stt_res.text.strip()
                if not history:
                    phone_digit_style = "ta"
                if stt_res.spoken_number_lang in ("ta", "en"):
                    phone_digit_style = stt_res.spoken_number_lang
                metrics["stt_recognition_ms"] = stt_res.recognition_ms
                metrics["audio_duration_s"] = round(duration_s, 3)

                await safe_send({
                    "type": "transcript",
                    "turn_id": turn_id,
                    "text": user_text,
                    "stt_recognition_ms": stt_res.recognition_ms,
                    "audio_duration_s": round(duration_s, 3),
                })

                if not user_text:
                    await safe_send({
                        "type": "error",
                        "turn_id": turn_id,
                        "code": "EMPTY_SPEECH",
                        "message": "No Tamil speech was recognized in that clip. Please try speaking again.",
                    })
                    await safe_send({"type": "state", "turn_id": turn_id, "state": "IDLE"})
                    return
            else:
                user_text = (msg.get("text") or "").strip()
                if not user_text:
                    await safe_send({
                        "type": "error",
                        "turn_id": turn_id,
                        "code": "EMPTY_TEXT",
                        "message": "Message cannot be empty.",
                    })
                    return
                if not history:
                    phone_digit_style = "ta"
                typed_phone_lang = detect_spoken_phone_language(user_text)
                if typed_phone_lang in ("ta", "en"):
                    has_tamil_script = bool(re.search(r"[\u0B80-\u0BFF]", user_text))
                    has_en_digit_word = bool(re.search(r"\b(zero|one|two|three|four|five|six|seven|eight|nine|double|triple)\b", user_text, re.IGNORECASE))
                    if has_tamil_script and typed_phone_lang == "en" and not has_en_digit_word:
                        phone_digit_style = "ta"
                    else:
                        phone_digit_style = typed_phone_lang

            if cancel_event.is_set():
                return

            # Step 2: Update durable per-session JSON booking store BEFORE invoking Gemma 4 E2B
            await safe_send({"type": "state", "turn_id": turn_id, "state": "GENERATING_RESPONSE"})
            reply_text = ""
            mem_state: Optional[AppointmentMemoryState] = None
            llm_decision: Optional[Dict[str, Any]] = None
            if llm.is_hospital_booking_prompt():
                is_new_session = len(history) == 0
                session_rec = session_store.load_session(ws_session_id, reset=is_new_session)
                if llm.should_analyze_turn_with_gemma(
                    user_text,
                    prior_booking=session_rec["booking"],
                    prior_last_assistant=session_rec.get("last_assistant_text", ""),
                ):
                    async with queue.acquire("llm"):
                        if cancel_event.is_set():
                            return
                        llm_decision = await llm.analyze_user_turn_intent(
                            user_text,
                            prior_booking=session_rec["booking"],
                            prior_last_assistant=session_rec.get("last_assistant_text", ""),
                            system_prompt_text=llm.prompt_manager.get_system_prompt(),
                        )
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
                    ws_session_id,
                    user_text=user_text,
                    booking_updates=mem_state.to_booking_dict(),
                    extracted_fields=mem_state.extracted_fields,
                    action_code=mem_state.action_code,
                    phone_digit_style=phone_digit_style,
                    reset=is_new_session,
                )

            stream_backend_tts = voice_playback and tts_mode == "backend-onnx" and not settings.low_memory_mode
            overlap_llm_tts = stream_backend_tts and mem_state is None
            tts_sentence_queue: Optional[asyncio.Queue[Optional[str]]] = (
                asyncio.Queue() if stream_backend_tts else None
            )
            tts_worker_task: Optional[asyncio.Task[None]] = None
            tts_total_gen_ms = 0.0
            tts_chunks_sent = 0

            async def _tts_stream_worker() -> None:
                nonlocal tts_total_gen_ms, tts_chunks_sent
                assert tts_sentence_queue is not None
                # Pre-warm Rasa-13 ONNX session while LLM is doing prompt prefill so first chunk has zero load delay
                if not tts.is_loaded and not cancel_event.is_set():
                    try:
                        await asyncio.to_thread(tts.load, True)
                    except TTSServiceError as load_err:
                        logger.warning("TTS pre-warm failed: %s", load_err)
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
                        tts_res = await asyncio.to_thread(
                            tts.synthesize_wav,
                            cleaned_sent,
                            unload_after=False,
                            speaker_id=speaker_id,
                            emotion_id=emotion_id,
                            length_scale=length_scale,
                            is_continuation=prev_ended_mid_sentence,
                            phone_lang="en",
                        )
                    except TTSServiceError as tts_err:
                        logger.warning("Skipping non-synthesizable TTS chunk: %s", tts_err)
                        continue
                    prev_ended_mid_sentence = not cleaned_sent.rstrip().endswith((".", "?", "!", ",", "।"))
                    if cancel_event.is_set():
                        break
                    tts_total_gen_ms += tts_res.generation_ms
                    tts_chunks_sent += 1
                    if seq == 0:
                        await safe_send({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})
                    await safe_send({
                        "type": "tts_chunk",
                        "turn_id": turn_id,
                        "seq": seq,
                        "audio_base64": base64.b64encode(tts_res.wav_bytes).decode("ascii"),
                        "sample_rate": tts_res.sample_rate,
                        "duration_s": tts_res.duration_s,
                        "tts_generation_ms": tts_res.generation_ms,
                    })
                    seq += 1

            if stream_backend_tts:
                tts_worker_task = asyncio.create_task(_tts_stream_worker())

            sentence_buf = ""
            first_tts_chunk_pending = True
            try:
                if mem_state is not None and mem_state.action_code in TOOL_ACTION_CODES:
                    progress_msg = (
                        mem_state.booking_progress_reply
                        or "சரிங்க, ஒரு நிமிஷம் இருங்க, இப்போ உங்க ரெக்வெஸ்ட் பிராசஸ் பண்ணிட்டு இருக்கேன்."
                    )
                    await safe_send({
                        "type": "booking_status",
                        "turn_id": turn_id,
                        "state": mem_state.state_name,
                        "action": mem_state.action_code,
                        "message": progress_msg,
                    })
                    if tts_sentence_queue is not None:
                        await tts_sentence_queue.put(progress_msg)

                    async with queue.acquire("llm"):
                        booking_res, final_msg, state_updates = await llm.run_appointment_tool_action(
                            mem_state,
                            session_id=ws_session_id,
                            phone_digit_style=phone_digit_style,
                            history=history,
                            user_text=user_text,
                        )
                    if cancel_event.is_set():
                        return

                    await safe_send({
                        "type": "booking_tool_result",
                        "turn_id": turn_id,
                        "result": booking_res.to_log_dict(),
                    })
                    next_action_code = str(state_updates.pop("action_code_next", mem_state.action_code))
                    next_state_name = str(state_updates.get("state_name") or mem_state.state_name)
                    mem_state.state_name = next_state_name

                    reply_text = f"{progress_msg} {final_msg}".strip()
                    session_store.save_assistant_turn(
                        ws_session_id,
                        assistant_text=reply_text,
                        action_code=next_action_code,
                        hospital_introduced=True,
                        verified=bool(state_updates.get("verified", mem_state.already_verified)),
                        confirmed=bool(state_updates.get("confirmed", False)),
                        state_name=next_state_name,
                        booking_api_result=booking_res.to_log_dict(),
                        booking_updates=state_updates,
                    )
                    await safe_send({
                        "type": "llm_done",
                        "turn_id": turn_id,
                        "text": reply_text,
                        "metrics": metrics,
                    })
                    if tts_sentence_queue is not None and tts_worker_task is not None:
                        if final_msg:
                            await tts_sentence_queue.put(final_msg)
                        await tts_sentence_queue.put(None)
                        await tts_worker_task
                        metrics["tts_generation_ms"] = round(tts_total_gen_ms, 2)
                        metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                        await safe_send({
                            "type": "turn_complete",
                            "turn_id": turn_id,
                            "tts_chunks_sent": tts_chunks_sent,
                            "metrics": metrics,
                        })
                        return
                elif mem_state is not None and mem_state.fallback_reply:
                    reply_text = mem_state.fallback_reply.strip()
                    metrics["llm_first_token_ms"] = 0.0
                    metrics["llm_completion_ms"] = 0.0
                    metrics["template_state"] = mem_state.state_name
                    session_store.save_assistant_turn(
                        ws_session_id,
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
                    await safe_send({
                        "type": "llm_done",
                        "turn_id": turn_id,
                        "text": reply_text,
                        "metrics": metrics,
                    })
                    if tts_sentence_queue is not None and tts_worker_task is not None:
                        await tts_sentence_queue.put(reply_text)
                        await tts_sentence_queue.put(None)
                        await tts_worker_task
                        metrics["tts_generation_ms"] = round(tts_total_gen_ms, 2)
                        metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                        await safe_send({
                            "type": "turn_complete",
                            "turn_id": turn_id,
                            "tts_chunks_sent": tts_chunks_sent,
                            "metrics": metrics,
                        })
                        return
                elif mem_state is None and llm.tools_registry.get_permitted_tools():
                    async with queue.acquire("llm"):
                        if cancel_event.is_set():
                            return
                        dyn_res = await llm.run_dynamic_persona_tool_turn(
                            user_text,
                            history=history,
                            session_id=ws_session_id,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    if cancel_event.is_set():
                        return
                    if dyn_res is not None:
                        reply_text, dyn_tool = dyn_res
                        if dyn_tool is not None:
                            await safe_send({
                                "type": "booking_tool_result",
                                "turn_id": turn_id,
                                "result": dyn_tool.to_log_dict(),
                            })
                        await safe_send({
                            "type": "llm_done",
                            "turn_id": turn_id,
                            "text": reply_text,
                            "metrics": metrics,
                        })
                        if tts_sentence_queue is not None and tts_worker_task is not None:
                            if reply_text:
                                await tts_sentence_queue.put(reply_text)
                            await tts_sentence_queue.put(None)
                            await tts_worker_task
                            metrics["tts_generation_ms"] = round(tts_total_gen_ms, 2)
                            metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                            await safe_send({
                                "type": "turn_complete",
                                "turn_id": turn_id,
                                "tts_chunks_sent": tts_chunks_sent,
                                "metrics": metrics,
                            })
                            return
                else:
                    async with queue.acquire("llm"):
                        async for ev in llm.stream_chat(
                            user_text,
                            history=history,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            cancel_event=cancel_event,
                            memory_state=mem_state,
                        ):
                            if cancel_event.is_set():
                                return
                            if ev["type"] == "delta":
                                tok = ev["token"]
                                if overlap_llm_tts or mem_state is None:
                                    await safe_send({
                                        "type": "llm_delta",
                                        "turn_id": turn_id,
                                        "token": tok,
                                        "first_token_ms": ev["first_token_ms"],
                                    })
                                if overlap_llm_tts and tts_sentence_queue is not None:
                                    sentence_buf += tok
                                    ready_sents, sentence_buf = _extract_ready_sentences(
                                        sentence_buf,
                                        is_first=first_tts_chunk_pending,
                                    )
                                    for sent in ready_sents:
                                        first_tts_chunk_pending = False
                                        await tts_sentence_queue.put(sent)
                            elif ev["type"] == "done":
                                reply_text = ev["text"]
                                metrics["llm_first_token_ms"] = ev["first_token_ms"]
                                metrics["llm_completion_ms"] = ev["completion_ms"]

                    if cancel_event.is_set():
                        return

                    if mem_state is not None:
                        reply_text, guardrail_reason = validate_reply_against_state(reply_text, mem_state)
                        if guardrail_reason:
                            logger.warning("WS guardrail (%s) corrected reply -> %r", guardrail_reason, reply_text)
                        session_store.save_assistant_turn(
                            ws_session_id,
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

                    await safe_send({
                        "type": "llm_done",
                        "turn_id": turn_id,
                        "text": reply_text,
                        "metrics": metrics,
                    })

                    # Flush remaining tail text into real-time TTS worker
                    if tts_sentence_queue is not None and tts_worker_task is not None:
                        if overlap_llm_tts:
                            if sentence_buf.strip():
                                await tts_sentence_queue.put(sentence_buf.strip())
                        elif reply_text:
                            await tts_sentence_queue.put(reply_text)
                        await tts_sentence_queue.put(None)
                        await tts_worker_task
                        metrics["tts_generation_ms"] = round(tts_total_gen_ms, 2)
                        metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                        await safe_send({
                            "type": "turn_complete",
                            "turn_id": turn_id,
                            "tts_chunks_sent": tts_chunks_sent,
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

            # Sequential backend-onnx path (used in Low-Memory Mode so LLM & TTS never overlap)
            if voice_playback and tts_mode == "backend-onnx" and reply_text:
                await safe_send({"type": "state", "turn_id": turn_id, "state": "SPEAKING"})
                async with queue.acquire("tts"):
                    if cancel_event.is_set():
                        return
                    tts_res = await asyncio.to_thread(
                        tts.synthesize_wav,
                        reply_text,
                        speaker_id=speaker_id,
                        emotion_id=emotion_id,
                        length_scale=length_scale,
                        phone_lang="en",
                    )

                if cancel_event.is_set():
                    return

                metrics["tts_generation_ms"] = tts_res.generation_ms
                metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                await safe_send({
                    "type": "tts_audio",
                    "turn_id": turn_id,
                    "audio_base64": base64.b64encode(tts_res.wav_bytes).decode("ascii"),
                    "sample_rate": tts_res.sample_rate,
                    "duration_s": tts_res.duration_s,
                    "tts_generation_ms": tts_res.generation_ms,
                    "normalized_text": tts_res.normalized_text,
                    "metrics": metrics,
                })
            else:
                metrics["end_to_end_ms"] = round((time.perf_counter() - t_e2e_start) * 1000.0, 2)
                await safe_send({
                    "type": "turn_complete",
                    "turn_id": turn_id,
                    "metrics": metrics,
                })

        except asyncio.CancelledError:
            await safe_send({"type": "cancelled", "turn_id": turn_id})
            raise
        except (STTServiceError, LLMServiceError, TTSServiceError) as exc:
            await safe_send({
                "type": "error",
                "turn_id": turn_id,
                "code": "MODEL_ERROR",
                "message": str(exc),
            })
            await safe_send({"type": "state", "turn_id": turn_id, "state": "ERROR"})
        except Exception as exc:
            logger.exception("Unexpected pipeline error in WS conversation")
            await safe_send({
                "type": "error",
                "turn_id": turn_id,
                "code": "INTERNAL_ERROR",
                "message": f"Pipeline error: {exc}",
            })
            await safe_send({"type": "state", "turn_id": turn_id, "state": "ERROR"})

    try:
        while True:
            msg = await websocket.receive_json()
            msg_type = msg.get("type")

            if msg_type == "ping":
                await safe_send({"type": "pong", "ts": time.time()})
            elif msg_type == "cancel":
                await cancel_active_turn()
                await safe_send({"type": "cancelled"})
                await safe_send({"type": "state", "state": "IDLE"})
            elif msg_type in ("audio_utterance", "text_message"):
                await cancel_active_turn()
                active_cancel = asyncio.Event()
                active_task = asyncio.create_task(run_turn(msg, active_cancel))
            else:
                await safe_send({
                    "type": "error",
                    "code": "UNKNOWN_MESSAGE_TYPE",
                    "message": f"Unsupported WebSocket message type: {msg_type}",
                })
    except WebSocketDisconnect:
        await cancel_active_turn()
    except Exception:
        await cancel_active_turn()
