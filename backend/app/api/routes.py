"""REST API endpoints for Tamil Voice AI."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.audio.processing import AudioValidationError, validate_and_prepare_pcm16k
from app.config import get_prompt_manager, get_settings
from app.models.manager import get_model_manager
from app.models.registry import MODEL_SPECS
from app.services.llm_service import LLMServiceError, get_llm_service
from app.services.pipeline_queue import get_inference_queue
from app.services.stt_service import STTServiceError, get_stt_service
from app.services.tts_service import TTSServiceError, get_tts_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["api"])


class ChatHistoryItem(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: List[ChatHistoryItem] = Field(default_factory=list)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=16, le=512)
    stream: bool = Field(default=False)


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1500)
    speaker_id: Optional[int] = Field(default=None, ge=0, le=1023)
    emotion_id: Optional[int] = Field(default=None, ge=0, le=31)
    length_scale: Optional[float] = Field(default=None, ge=0.5, le=2.0)


class LowMemoryRequest(BaseModel):
    enabled: bool


class PromptUpdateRequest(BaseModel):
    content: str = Field(..., min_length=5, max_length=12000)


@router.get("/prompt")
async def get_system_prompt() -> Dict[str, Any]:
    return get_prompt_manager().get_prompt_info()


@router.put("/prompt")
async def update_system_prompt(body: PromptUpdateRequest) -> Dict[str, Any]:
    try:
        return get_prompt_manager().save_system_prompt(body.content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/prompt/preset/{preset_id}")
async def apply_prompt_preset(preset_id: str) -> Dict[str, Any]:
    try:
        return get_prompt_manager().apply_preset(preset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/health")
async def health_check() -> Dict[str, Any]:
    settings = get_settings()
    manager = get_model_manager()
    llm = get_llm_service()
    queue = get_inference_queue()
    llm_health = await llm.check_health()

    return {
        "status": "ok",
        "app": "Tamil Voice AI",
        "local_only": True,
        "low_memory_mode": settings.low_memory_mode,
        "pipeline_stage": queue.active_stage,
        "llama_cpp": llm_health,
        "memory": manager.get_memory_snapshot(),
    }


@router.get("/models/status")
async def models_status() -> Dict[str, Any]:
    manager = get_model_manager()
    llm = get_llm_service()
    llm_health = await llm.check_health()
    return manager.get_all_statuses(llm_health=llm_health)


@router.post("/models/{model_id}/load")
async def load_model(model_id: str) -> Dict[str, Any]:
    if model_id not in MODEL_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown model_id '{model_id}'")

    manager = get_model_manager()
    queue = get_inference_queue()

    if model_id == "gemma_llm":
        llm = get_llm_service()
        health = await llm.check_health()
        info = manager.check_llama_cpp_installation()
        if not health["reachable"]:
            raise HTTPException(
                status_code=503,
                detail={
                    "message": f"llama.cpp server is not reachable at {health['endpoint']}.",
                    "setup_instructions": info["setup_instructions"],
                    "weights_cached": info["weights_cached"],
                },
            )
        return {"model_id": model_id, "status": "ready", "llama_cpp": health}

    async with queue.acquire(f"load:{model_id}"):
        try:
            if model_id == "silero_vad":
                await asyncio.to_thread(manager.ensure_downloaded, model_id)
            elif model_id == "indicconformer_stt":
                stt = get_stt_service()
                await asyncio.to_thread(stt.load, True)
            elif model_id == "pocket_tts":
                tts = get_tts_service()
                await asyncio.to_thread(tts.load, True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return manager.get_all_statuses()


@router.post("/models/{model_id}/unload")
async def unload_model(model_id: str) -> Dict[str, Any]:
    if model_id not in MODEL_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown model_id '{model_id}'")

    queue = get_inference_queue()
    if model_id == "indicconformer_stt":
        get_stt_service().unload()
    elif model_id == "pocket_tts":
        get_tts_service().unload()
    queue.release_unused_memory()
    return get_model_manager().get_all_statuses()


@router.post("/models/unload-all")
async def unload_all_models() -> Dict[str, Any]:
    get_stt_service().unload()
    get_tts_service().unload()
    get_inference_queue().release_unused_memory()
    return get_model_manager().get_all_statuses()


@router.post("/settings/low-memory")
async def set_low_memory_mode(body: LowMemoryRequest) -> Dict[str, Any]:
    settings = get_settings()
    settings.low_memory_mode = body.enabled
    if body.enabled:
        get_stt_service().unload()
        get_tts_service().unload()
        get_inference_queue().release_unused_memory()
    return {
        "low_memory_mode": settings.low_memory_mode,
        "memory": get_model_manager().get_memory_snapshot(),
    }


@router.post("/stt/transcribe")
async def transcribe_speech(
    audio: UploadFile = File(...),
    sample_rate: Optional[int] = Form(default=None),
) -> Dict[str, Any]:
    settings = get_settings()
    stt = get_stt_service()
    queue = get_inference_queue()

    raw_bytes = await audio.read()
    try:
        waveform, duration_s = validate_and_prepare_pcm16k(
            raw_bytes,
            max_bytes=settings.max_audio_upload_bytes,
            max_duration_seconds=settings.max_audio_duration_seconds,
            target_sr=settings.stt_sample_rate,
            content_type=audio.content_type,
            raw_pcm_sample_rate=sample_rate,
        )
    except AudioValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async with queue.acquire("stt"):
        try:
            result = await asyncio.to_thread(
                stt.transcribe_waveform,
                waveform,
                settings.stt_sample_rate,
            )
        except STTServiceError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "text": result.text,
        "audio_duration_s": round(duration_s, 3),
        "stt_recognition_ms": result.recognition_ms,
        "quantization": result.quantization,
        "model": "OpenVoiceOS/ai4bharat-indicconformer-ta-onnx",
    }


@router.post("/tts/generate")
async def generate_tts(body: TTSRequest) -> Response:
    tts = get_tts_service()
    queue = get_inference_queue()

    async with queue.acquire("tts"):
        try:
            result = await asyncio.to_thread(
                tts.synthesize_wav,
                body.text,
                speaker_id=body.speaker_id,
                emotion_id=body.emotion_id,
                length_scale=body.length_scale,
            )
        except TTSServiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    headers = {
        "X-TTS-Generation-Ms": str(result.generation_ms),
        "X-Audio-Duration-S": str(result.duration_s),
        "X-Sample-Rate": str(result.sample_rate),
        "X-TTS-Model": "prasadvittaldev/pocket-tts-tamil-onnx-int4",
        "X-TTS-Speaker-Id": str(result.speaker_id),
        "X-TTS-Emotion-Id": str(result.emotion_id),
        "Cache-Control": "no-store",
    }
    return Response(content=result.wav_bytes, media_type="audio/wav", headers=headers)


@router.post("/chat")
async def chat_endpoint(body: ChatRequest, request: Request) -> Any:
    llm = get_llm_service()
    queue = get_inference_queue()
    history = [item.model_dump() for item in body.history]

    if body.stream:
        cancel_event = asyncio.Event()

        async def event_stream():
            async with queue.acquire("llm"):
                try:
                    async for ev in llm.stream_chat(
                        body.message,
                        history=history,
                        temperature=body.temperature,
                        max_tokens=body.max_tokens,
                        cancel_event=cancel_event,
                    ):
                        if await request.is_disconnected():
                            cancel_event.set()
                            break
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except LLMServiceError as exc:
                    yield f"data: {json.dumps({'type': 'error', 'error': str(exc)}, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    t0 = time.perf_counter()
    async with queue.acquire("llm"):
        try:
            res = await llm.generate(
                body.message,
                history=history,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
            )
        except LLMServiceError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "reply": res.text,
        "model": get_settings().llama_cpp_model,
        "metrics": {
            "llm_first_token_ms": res.first_token_ms,
            "llm_completion_ms": res.completion_ms,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }
