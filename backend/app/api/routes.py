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
from app.config import (
    Settings,
    get_persona_states_registry,
    get_persona_tools_registry,
    get_prompt_manager,
    get_settings,
    reload_env_settings,
)
from app.models.manager import get_model_manager
from app.models.registry import LLM_MODEL_PRESETS, MODEL_SPECS
from app.services.conversation_logger import (
    get_conversation_log_path,
    is_conversation_logging_enabled,
    log_conversation_event,
)
from app.services.conversation_memory import build_hospital_memory_state
from app.services.dual_memory import get_dual_memory_manager
from app.services.ledger_auth import (
    LEDGER_COOKIE_NAME,
    mint_ledger_session_token,
    verify_ledger_password,
    verify_ledger_session_token,
)
from app.services.llm_service import (
    LLMServiceError,
    TOOL_ACTION_CODES,
    get_llm_service,
    is_email_draft_request,
)
from app.services.n8n_webhook_service import (
    N8N_CONTRACT_VERSION,
    N8N_WEBHOOK_PRESETS,
    STANDARD_REQUEST_EXAMPLE,
    STANDARD_RESPONSE_EXAMPLE,
    execute_n8n_webhook,
)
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
    session_id: str = Field(default="http-chat", max_length=120)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=16, le=512)
    stream: bool = Field(default=False)


class MemorySearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=20)
    min_similarity: float = Field(default=0.12, ge=0.0, le=1.0)
    session_id: Optional[str] = Field(default=None, max_length=120)
    persona: Optional[str] = Field(default=None, max_length=80)


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1500)
    speaker_id: Optional[int] = Field(default=None, ge=0, le=1023)
    emotion_id: Optional[int] = Field(default=None, ge=0, le=31)
    length_scale: Optional[float] = Field(default=None, ge=0.5, le=2.0)


class LowMemoryRequest(BaseModel):
    enabled: bool


class PromptUpdateRequest(BaseModel):
    content: str = Field(..., min_length=5, max_length=32000)


class LedgerLoginRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=256)


class LedgerConfigUpdateRequest(BaseModel):
    config: Dict[str, Any]


class N8nWebhookUpsertRequest(BaseModel):
    tool_name: str = Field(..., min_length=1, max_length=80)
    display_name: str = Field(default="", max_length=120)
    channel: str = Field(default="automation", max_length=60)
    action: str = Field(default="execute", max_length=60)
    description: str = Field(default="", max_length=500)
    endpoint_url: str = Field(..., min_length=8, max_length=500)
    http_method: str = Field(default="POST", max_length=10)
    execution_mode: str = Field(default="autonomous_read_only", max_length=40)
    enabled: bool = Field(default=True)
    auth_header: str = Field(default="Authorization", max_length=80)
    auth_token: str = Field(default="", max_length=500)
    timeout_seconds: float = Field(default=15.0, ge=2.0, le=60.0)
    trigger_keywords: List[str] = Field(default_factory=list)
    default_params: Dict[str, Any] = Field(default_factory=dict)
    schema_override: Optional[Dict[str, Any]] = Field(default=None, alias="schema")


class N8nWebhookTestRequest(BaseModel):
    user_text: str = Field(default="Test webhook from Tamil Voice AI Features UI")
    params: Dict[str, Any] = Field(default_factory=dict)


def _get_live_ledger_auth_config() -> tuple[str, str, int]:
    try:
        fresh = reload_env_settings()
        return (
            fresh.ledger_password_hash.strip(),
            fresh.tool_api_secret.strip(),
            int(fresh.ledger_session_ttl_seconds),
        )
    except Exception:
        cfg = get_settings()
        return (
            cfg.ledger_password_hash.strip(),
            cfg.tool_api_secret.strip(),
            int(cfg.ledger_session_ttl_seconds),
        )


def _extract_ledger_token(request: Request) -> str:
    auth_hdr = (request.headers.get("authorization") or "").strip()
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    return (request.cookies.get(LEDGER_COOKIE_NAME) or "").strip()


def _require_ledger_session(request: Request) -> Dict[str, Any]:
    pw_hash, tool_secret, _ = _get_live_ledger_auth_config()
    if not pw_hash:
        raise HTTPException(
            status_code=503,
            detail="LEDGER_PASSWORD_HASH is not configured in .env. Run scripts/set_ledger_password.py to set it.",
        )
    token = _extract_ledger_token(request)
    ok, reason, payload = verify_ledger_session_token(
        token,
        password_hash=pw_hash,
        tool_secret=tool_secret,
    )
    if not ok or payload is None:
        raise HTTPException(status_code=401, detail=f"Authentication required ({reason}).")
    return payload


@router.post("/features/login")
@router.post("/ledger/login")
async def ledger_login(body: LedgerLoginRequest, response: Response) -> Dict[str, Any]:
    """Authenticate with the encrypted `LEDGER_PASSWORD_HASH` stored in `.env`."""
    pw_hash, tool_secret, ttl_s = _get_live_ledger_auth_config()
    if not pw_hash:
        raise HTTPException(
            status_code=503,
            detail="LEDGER_PASSWORD_HASH is not configured in .env.",
        )
    if not verify_ledger_password(body.password, pw_hash):
        raise HTTPException(status_code=401, detail="Invalid password. Please try again.")

    token, exp_unix = mint_ledger_session_token(
        password_hash=pw_hash,
        tool_secret=tool_secret,
        ttl_seconds=ttl_s,
    )
    response.set_cookie(
        key=LEDGER_COOKIE_NAME,
        value=token,
        max_age=ttl_s,
        httponly=True,
        samesite="lax",
        path="/",
    )
    return {
        "ok": True,
        "authenticated": True,
        "token": token,
        "expires_at": exp_unix,
        "ttl_seconds": ttl_s,
    }


@router.get("/features/session")
@router.get("/ledger/session")
async def ledger_session_status(request: Request) -> Dict[str, Any]:
    """Check whether the caller currently has a valid `/ledger` session."""
    pw_hash, tool_secret, ttl_s = _get_live_ledger_auth_config()
    if not pw_hash:
        return {"authenticated": False, "configured": False, "ttl_seconds": ttl_s}
    token = _extract_ledger_token(request)
    ok, reason, payload = verify_ledger_session_token(
        token,
        password_hash=pw_hash,
        tool_secret=tool_secret,
    )
    if not ok or payload is None:
        return {"authenticated": False, "configured": True, "reason": reason}
    return {
        "authenticated": True,
        "configured": True,
        "expires_at": payload.get("exp"),
        "ttl_seconds": ttl_s,
    }


@router.post("/features/logout")
@router.post("/ledger/logout")
async def ledger_logout(response: Response) -> Dict[str, Any]:
    """Clear the `/ledger` session cookie."""
    response.delete_cookie(key=LEDGER_COOKIE_NAME, path="/")
    return {"ok": True, "authenticated": False}


@router.get("/features/config")
@router.get("/ledger/config")
async def get_ledger_states_config(request: Request) -> Dict[str, Any]:
    """Return the full `states_config.json` document for authenticated `/ledger` editing."""
    _require_ledger_session(request)
    reg = get_persona_states_registry()
    raw = reg.get_raw_config()
    path = reg.config_path
    updated_at = path.stat().st_mtime if path.is_file() else 0.0
    return {
        "ok": True,
        "config": raw,
        "active_persona": reg.get_active_persona(),
        "file_path": str(path),
        "updated_at": updated_at,
    }


@router.put("/features/config")
@router.put("/ledger/config")
async def save_ledger_states_config(
    body: LedgerConfigUpdateRequest,
    request: Request,
) -> Dict[str, Any]:
    """Validate and persistently save `states_config.json` with immediate hot-reload."""
    _require_ledger_session(request)
    reg = get_persona_states_registry()
    try:
        saved = reg.save_raw_config(body.config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save states_config.json: {exc}") from exc
    path = reg.config_path
    updated_at = path.stat().st_mtime if path.is_file() else time.time()
    return {
        "ok": True,
        "config": saved,
        "active_persona": reg.get_active_persona(),
        "file_path": str(path),
        "updated_at": updated_at,
    }


@router.get("/features/webhooks")
async def list_feature_webhooks(request: Request, persona: Optional[str] = None) -> Dict[str, Any]:
    """List all configured n8n webhooks & the Standard JSON Contract v1.0 for `/features`."""
    _require_ledger_session(request)
    reg = get_persona_tools_registry()
    active = reg.get_active_persona(persona)
    return {
        "ok": True,
        "active_persona": active,
        "file_path": str(reg.config_path),
        "contract_version": N8N_CONTRACT_VERSION,
        "standard_request_example": STANDARD_REQUEST_EXAMPLE,
        "standard_response_example": STANDARD_RESPONSE_EXAMPLE,
        "presets": N8N_WEBHOOK_PRESETS,
        "webhooks": reg.list_n8n_webhooks(active),
    }


@router.post("/features/webhooks")
async def create_feature_webhook(
    body: N8nWebhookUpsertRequest,
    request: Request,
    persona: Optional[str] = None,
) -> Dict[str, Any]:
    """Add a new n8n webhook automation tool persistently to `tools_config.json`."""
    _require_ledger_session(request)
    reg = get_persona_tools_registry()
    active = reg.get_active_persona(persona)
    try:
        saved = reg.upsert_n8n_webhook(body.model_dump(by_alias=True), persona=active)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "webhook": saved,
        "webhooks": reg.list_n8n_webhooks(active),
        "active_persona": active,
    }


@router.put("/features/webhooks/{tool_name}")
async def update_feature_webhook(
    tool_name: str,
    body: N8nWebhookUpsertRequest,
    request: Request,
    persona: Optional[str] = None,
) -> Dict[str, Any]:
    """Modify an existing n8n webhook automation tool in `tools_config.json`."""
    _require_ledger_session(request)
    reg = get_persona_tools_registry()
    active = reg.get_active_persona(persona)
    payload = body.model_dump(by_alias=True)
    # If renamed, remove old tool_name cleanly after saving new entry
    new_name = str(payload.get("tool_name") or tool_name).strip().lower()
    try:
        saved = reg.upsert_n8n_webhook(payload, persona=active)
        if tool_name.strip().lower() != saved["tool_name"]:
            reg.delete_n8n_webhook(tool_name, persona=active)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "webhook": saved,
        "webhooks": reg.list_n8n_webhooks(active),
        "active_persona": active,
    }


@router.delete("/features/webhooks/{tool_name}")
async def delete_feature_webhook(
    tool_name: str,
    request: Request,
    persona: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete an n8n webhook automation tool from `tools_config.json`."""
    _require_ledger_session(request)
    reg = get_persona_tools_registry()
    active = reg.get_active_persona(persona)
    deleted = reg.delete_n8n_webhook(tool_name, persona=active)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"n8n webhook '{tool_name}' not found.")
    return {
        "ok": True,
        "deleted": tool_name,
        "webhooks": reg.list_n8n_webhooks(active),
        "active_persona": active,
    }


@router.post("/features/webhooks/{tool_name}/test")
async def test_feature_webhook(
    tool_name: str,
    body: N8nWebhookTestRequest,
    request: Request,
    persona: Optional[str] = None,
) -> Dict[str, Any]:
    """Send a live Standard Contract v1.0 test POST to a configured n8n webhook."""
    _require_ledger_session(request)
    reg = get_persona_tools_registry()
    active = reg.get_active_persona(persona)
    wh = reg.get_n8n_webhook(tool_name, persona=active)
    if wh is None:
        raise HTTPException(status_code=404, detail=f"n8n webhook '{tool_name}' not found.")
    res = await execute_n8n_webhook(
        wh,
        user_text=body.user_text,
        params=body.params,
        session_id="features-ui-test",
        persona=active,
    )
    return {
        "ok": res.ok,
        "result": res.to_event_dict(),
        "display_text": res.display_text,
        "spoken_text": res.spoken_text,
    }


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


@router.get("/personas")
async def list_personas() -> Dict[str, Any]:
    pm = get_prompt_manager()
    reg = get_persona_tools_registry()
    states_reg = get_persona_states_registry()
    active = reg.get_active_persona()
    return {
        "active_persona": active,
        "permitted_tools": reg.get_permitted_tool_names(active),
        "active_state_count": len(states_reg.get_persona_definition(active).states),
        "states_personas": states_reg.list_all_personas(),
        "prompt_personas": pm.list_personas(),
        "tools_personas": reg.list_personas(),
    }


@router.get("/states")
async def list_persona_states(persona: Optional[str] = None) -> Dict[str, Any]:
    """Inspect the active (or specified) persona's state definitions loaded from `states_config.json`."""
    return get_persona_states_registry().list_persona_states(persona=persona)


@router.get("/health")
async def health_check() -> Dict[str, Any]:
    settings = get_settings()
    try:
        fresh = reload_env_settings()
        ai_title = fresh.ai_title.strip() or settings.ai_title
        user_response_wait_seconds = fresh.user_response_wait_seconds
        standby_timeout_seconds = fresh.standby_timeout_seconds
        tts_speaker_id = fresh.tts_speaker_id
        tts_emotion_id = fresh.tts_emotion_id
        tts_voice_speed = fresh.tts_voice_speed
        tts_length_scale = fresh.tts_length_scale
        enable_cellular_calls = fresh.enable_cellular_calls
    except Exception:
        ai_title = settings.ai_title
        user_response_wait_seconds = settings.user_response_wait_seconds
        standby_timeout_seconds = settings.standby_timeout_seconds
        tts_speaker_id = settings.tts_speaker_id
        tts_emotion_id = settings.tts_emotion_id
        tts_voice_speed = settings.tts_voice_speed
        tts_length_scale = settings.tts_length_scale
        enable_cellular_calls = settings.enable_cellular_calls
    manager = get_model_manager()
    llm = get_llm_service()
    queue = get_inference_queue()
    reg = get_persona_tools_registry()
    states_reg = get_persona_states_registry()
    active_persona = reg.get_active_persona()
    active_states_def = states_reg.get_persona_definition(active_persona)
    llm_health = await llm.check_health()

    return {
        "status": "ok",
        "app": "Tamil Voice AI",
        "ai_title": ai_title,
        "persona": active_persona,
        "available_personas": get_prompt_manager().list_personas(),
        "permitted_tools": reg.get_permitted_tool_names(active_persona),
        "nlp_state_processor_enabled": settings.nlp_state_processor_enabled,
        "active_state_mode": active_states_def.mode,
        "active_state_count": len(active_states_def.states),
        "llm_model": llm.active_model_name,
        "available_llm_presets": list(LLM_MODEL_PRESETS.keys()),
        "cellular_calls_enabled": enable_cellular_calls,
        "log_conversation_text": is_conversation_logging_enabled(),
        "conversation_log_file": str(get_conversation_log_path()),
        "user_response_wait_seconds": user_response_wait_seconds,
        "standby_timeout_seconds": standby_timeout_seconds,
        "ai_name": (settings.ai_name or "").strip(),
        "tts_speaker_id": tts_speaker_id,
        "tts_emotion_id": tts_emotion_id,
        "tts_voice_speed": tts_voice_speed,
        "tts_length_scale": tts_length_scale,
        "local_only": True,
        "low_memory_mode": settings.low_memory_mode,
        "pipeline_stage": queue.active_stage,
        "llama_cpp": llm_health,
        "memory": manager.get_memory_snapshot(),
        "dual_memory": get_dual_memory_manager().get_status(),
    }


@router.get("/tools/capabilities")
async def list_tool_capabilities_endpoint(persona: Optional[str] = None) -> Dict[str, Any]:
    """Return JSON Schema tool capabilities registered in `SchemaDrivenDispatcher`."""
    llm = get_llm_service()
    active_p = llm.tools_registry.get_active_persona(persona)
    return {
        "ok": True,
        "persona": active_p,
        "capabilities": llm.dispatcher.get_capabilities_schema(persona=active_p),
    }


@router.get("/tools/state/{session_id}")
async def get_tool_session_state(session_id: str) -> Dict[str, Any]:
    """Inspect SessionStateManager metadata (active Draft ID, cached draft IDs, last tool verification)."""
    llm = get_llm_service()
    st = llm.session_state_manager.get_state(session_id)
    return {
        "ok": True,
        "state": st.to_summary_dict(),
    }


@router.post("/tools/parse")
async def parse_intent_entities_endpoint(body: ChatRequest) -> Dict[str, Any]:
    """Dry-run pure NLP intent & entity parsing (zero execution or state mutation)."""
    llm = get_llm_service()
    sid = (body.session_id or "default").strip() or "default"
    history = [item.model_dump() for item in body.history]
    parsed = llm.dispatcher.parse_turn(body.message, session_id=sid, history=history)
    active_p = llm.tools_registry.get_active_persona()
    matched_cap = llm.tools_registry.resolve_tool_by_intent(parsed.intent, persona=active_p)
    return {
        "ok": True,
        "parsed": parsed.to_dict(),
        "matched_tool": matched_cap["name"] if matched_cap else None,
        "persona": active_p,
    }


@router.get("/memory/status")
async def memory_status() -> Dict[str, Any]:
    """Return Active Working Memory + FAISS Long-Term Episodic Memory diagnostics."""
    return {
        "ok": True,
        **get_dual_memory_manager().get_status(),
    }


@router.post("/memory/search")
async def memory_search(body: MemorySearchRequest) -> Dict[str, Any]:
    """Query Long-Term Episodic Memory directly via FAISS cosine similarity + recency re-ranking."""
    dm = get_dual_memory_manager()
    t0 = time.perf_counter()
    results = dm.search_episodic(
        body.query,
        top_k=body.top_k,
        min_similarity=body.min_similarity,
        session_id=body.session_id,
        persona=body.persona,
    )
    return {
        "ok": True,
        "query": body.query,
        "count": len(results),
        "retrieval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "episodes": [r.to_dict() for r in results],
    }


@router.get("/memory/working/{session_id}")
async def get_working_memory(session_id: str) -> Dict[str, Any]:
    """Inspect the active working memory ring buffer for a specific session."""
    dm = get_dual_memory_manager()
    turns = dm.working.get_turns(session_id)
    return {
        "ok": True,
        "session_id": session_id,
        "max_turns": dm.working.max_turns,
        "turn_count": len(turns),
        "turns": [t.to_dict() for t in turns],
    }


@router.delete("/memory/working/{session_id}")
async def clear_working_memory(session_id: str) -> Dict[str, Any]:
    """Clear active working memory for a specific session."""
    cleared = get_dual_memory_manager().working.clear_session(session_id)
    return {
        "ok": True,
        "session_id": session_id,
        "cleared_turns": len(cleared),
    }


@router.delete("/memory/episodic")
async def clear_episodic_memory(session_id: Optional[str] = None) -> Dict[str, Any]:
    """Clear Long-Term Episodic Memory (all episodes, or filtered by `session_id`)."""
    deleted = get_dual_memory_manager().episodic.clear(session_id=session_id)
    return {
        "ok": True,
        "session_id": session_id,
        "deleted_episodes": deleted,
    }


@router.get("/models/status")
async def models_status() -> Dict[str, Any]:
    manager = get_model_manager()
    llm = get_llm_service()
    llm_health = await llm.check_health()
    return manager.get_all_statuses(llm_health=llm_health)


@router.post("/models/{model_id}/load")
async def load_model(model_id: str) -> Dict[str, Any]:
    manager = get_model_manager()
    canonical_id = manager.canonical_model_id(model_id)
    if canonical_id not in MODEL_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown model_id '{model_id}'")

    queue = get_inference_queue()

    if canonical_id == "llm":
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
        return {"model_id": canonical_id, "status": "ready", "llama_cpp": health}

    async with queue.acquire(f"load:{canonical_id}"):
        try:
            if canonical_id == "silero_vad":
                await asyncio.to_thread(manager.ensure_downloaded, canonical_id)
            elif canonical_id == "tinyasr_stt":
                stt = get_stt_service()
                await asyncio.to_thread(stt.load, True)
            elif canonical_id == "ninada_tts":
                tts = get_tts_service()
                await asyncio.to_thread(tts.load, True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return manager.get_all_statuses()


@router.post("/models/{model_id}/unload")
async def unload_model(model_id: str) -> Dict[str, Any]:
    canonical_id = get_model_manager().canonical_model_id(model_id)
    if canonical_id not in MODEL_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown model_id '{model_id}'")

    queue = get_inference_queue()
    if canonical_id == "tinyasr_stt":
        get_stt_service().unload()
    elif canonical_id == "ninada_tts":
        get_tts_service().unload()
    queue.release_unused_memory()
    return get_model_manager().get_all_statuses()


@router.post("/models/unload-all")
async def unload_all_models() -> Dict[str, Any]:
    get_stt_service().unload()
    get_tts_service().unload()
    get_dual_memory_manager().unload()
    get_inference_queue().release_unused_memory()
    return get_model_manager().get_all_statuses()


@router.post("/settings/low-memory")
async def set_low_memory_mode(body: LowMemoryRequest) -> Dict[str, Any]:
    settings = get_settings()
    settings.low_memory_mode = body.enabled
    if body.enabled:
        get_stt_service().unload()
        get_tts_service().unload()
        get_dual_memory_manager().unload()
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
        "model": "TelegramMessenger/TinyASR",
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
        "X-TTS-Model": "gnumanth/ninada",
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
    is_hospital = llm.is_hospital_booking_prompt()
    mem_state = (
        build_hospital_memory_state(
            history,
            body.message,
            system_prompt_text=llm.prompt_manager.get_system_prompt(),
        )
        if is_hospital
        else None
    )

    if body.stream:
        cancel_event = asyncio.Event()

        async def event_stream():
            async with queue.acquire("llm"):
                try:
                    if mem_state is not None and mem_state.action_code in TOOL_ACTION_CODES:
                        progress_msg = mem_state.booking_progress_reply or (
                            "சரிங்க, ஒரு நிமிஷம் இருங்க — இப்போ உங்க request process பண்ணிட்டு இருக்கேன்."
                        )
                        yield f"data: {json.dumps({'type': 'booking_status', 'state': mem_state.state_name, 'action': mem_state.action_code, 'text': progress_msg}, ensure_ascii=False)}\n\n"
                        booking_res, final_text, _updates = await llm.run_appointment_tool_action(
                            mem_state,
                            history=history,
                            user_text=body.message,
                        )
                        yield f"data: {json.dumps({'type': 'booking_tool_result', 'result': booking_res.to_log_dict()}, ensure_ascii=False)}\n\n"
                        full_reply = f"{progress_msg} {final_text}".strip()
                        yield f"data: {json.dumps({'type': 'delta', 'text': full_reply}, ensure_ascii=False)}\n\n"
                        yield f"data: {json.dumps({'type': 'done', 'text': full_reply, 'booking_tool': booking_res.to_log_dict()}, ensure_ascii=False)}\n\n"
                        return

                    if mem_state is None:
                        chat_sid = (body.session_id or "http-chat").strip() or "http-chat"
                        # 1. Unified Schema-Driven preflight dispatch (HITL approvals + stateful drafts + Self-Verification)
                        sys_ops_res = await llm.dispatch_preflight_turn(
                            body.message,
                            session_id=chat_sid,
                            history=history,
                            has_screen=True,
                            cancel_event=cancel_event,
                        )
                        if sys_ops_res is not None:
                            s_reply = str(sys_ops_res.get("reply_text") or "").strip()
                            active_p = llm.tools_registry.get_active_persona()
                            get_dual_memory_manager().record_turn(
                                chat_sid,
                                body.message,
                                s_reply,
                                persona=active_p,
                                metadata={
                                    "transport": "http-stream",
                                    "tool": str(sys_ops_res.get("tool_name") or ""),
                                    "kind": str(sys_ops_res.get("kind") or ""),
                                },
                            )
                            log_conversation_event({
                                "event": "http_chat",
                                "session_id": chat_sid,
                                "persona": active_p,
                                "llm_model": llm.active_model_name,
                                "user_text": body.message,
                                "assistant_text": s_reply,
                                "system_ops": {
                                    "kind": sys_ops_res.get("kind"),
                                    "tool_name": sys_ops_res.get("tool_name"),
                                    "execution_mode": sys_ops_res.get("execution_mode"),
                                    "verification": sys_ops_res.get("verification"),
                                },
                            })
                            yield f"data: {json.dumps({'type': 'delta', 'text': s_reply}, ensure_ascii=False)}\n\n"
                            yield f"data: {json.dumps({'type': 'done', 'text': s_reply, 'system_ops': sys_ops_res.get('event_payload'), 'verification': sys_ops_res.get('verification')}, ensure_ascii=False)}\n\n"
                            return

                        # 2. Single-pass native Gemma 4 E2B streaming with all permitted JSON Schema tools
                        tool_call_ev = None
                        async for ev in llm.stream_chat_with_tools(
                            body.message,
                            history=history,
                            temperature=body.temperature,
                            max_tokens=body.max_tokens,
                            cancel_event=cancel_event,
                            session_id=chat_sid,
                        ):
                            if await request.is_disconnected():
                                cancel_event.set()
                                break
                            if ev.get("type") == "tool_call":
                                tool_call_ev = ev
                                break
                            if ev.get("type") == "done":
                                asst_reply = str(ev.get("text") or "")
                                active_p = llm.tools_registry.get_active_persona()
                                get_dual_memory_manager().record_turn(
                                    chat_sid,
                                    body.message,
                                    asst_reply,
                                    persona=active_p,
                                    metadata={"transport": "http-stream"},
                                )
                                log_conversation_event({
                                    "event": "http_chat",
                                    "session_id": chat_sid,
                                    "persona": active_p,
                                    "llm_model": llm.active_model_name,
                                    "user_text": body.message,
                                    "assistant_text": asst_reply,
                                })
                            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

                        if tool_call_ev is not None:
                            sys_ops_res = await llm.execute_llm_tool_call(
                                str(tool_call_ev["name"]),
                                dict(tool_call_ev.get("arguments") or {}),
                                user_text=body.message,
                                session_id=chat_sid,
                                has_screen=True,
                                history=history,
                            )
                            s_reply = str((sys_ops_res or {}).get("reply_text") or "").strip()
                            ev_payload = (sys_ops_res or {}).get("event_payload")
                            active_p = llm.tools_registry.get_active_persona()
                            get_dual_memory_manager().record_turn(
                                chat_sid,
                                body.message,
                                s_reply,
                                persona=active_p,
                                metadata={"transport": "http-stream", "tool": str(tool_call_ev["name"])},
                            )
                            log_conversation_event({
                                "event": "http_chat",
                                "session_id": chat_sid,
                                "persona": active_p,
                                "llm_model": llm.active_model_name,
                                "user_text": body.message,
                                "assistant_text": s_reply,
                                "system_ops": {
                                    "kind": (sys_ops_res or {}).get("kind"),
                                    "execution_mode": (sys_ops_res or {}).get("execution_mode"),
                                },
                            })
                            yield f"data: {json.dumps({'type': 'delta', 'text': s_reply}, ensure_ascii=False)}\n\n"
                            yield f"data: {json.dumps({'type': 'done', 'text': s_reply, 'system_ops': ev_payload}, ensure_ascii=False)}\n\n"
                        return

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
                        if ev.get("type") == "done":
                            log_conversation_event({
                                "event": "http_chat",
                                "session_id": "http-chat",
                                "persona": llm.tools_registry.get_active_persona(),
                                "llm_model": llm.active_model_name,
                                "user_text": body.message,
                                "assistant_text": str(ev.get("text") or ""),
                            })
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except LLMServiceError as exc:
                    yield f"data: {json.dumps({'type': 'error', 'error': str(exc)}, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    t0 = time.perf_counter()
    if mem_state is not None and mem_state.action_code in TOOL_ACTION_CODES:
        async with queue.acquire("llm"):
            booking_res, final_text, _updates = await llm.run_appointment_tool_action(
                mem_state,
                history=history,
                user_text=body.message,
            )
        progress_msg = mem_state.booking_progress_reply or (
            "சரிங்க, ஒரு நிமிஷம் இருங்க — இப்போ உங்க request process பண்ணிட்டு இருக்கேன்."
        )
        return {
            "reply": f"{progress_msg} {final_text}".strip(),
            "booking_progress_reply": progress_msg,
            "confirmation_reply": final_text,
            "booking_tool": booking_res.to_log_dict(),
            "persona": llm.tools_registry.get_active_persona(),
            "model": llm.active_model_name,
            "metrics": {
                "booking_api_ms": booking_res.duration_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }

    if mem_state is None:
        chat_sid = (body.session_id or "http-chat").strip() or "http-chat"
        # 1. Unified Schema-Driven preflight dispatch (HITL approvals + stateful drafts + Self-Verification)
        sys_ops_res = await llm.dispatch_preflight_turn(
            body.message,
            session_id=chat_sid,
            history=history,
            has_screen=True,
        )
        if sys_ops_res is not None:
            s_reply = str(sys_ops_res.get("reply_text") or "").strip()
            active_p = llm.tools_registry.get_active_persona()
            get_dual_memory_manager().record_turn(
                chat_sid,
                body.message,
                s_reply,
                persona=active_p,
                metadata={
                    "transport": "http",
                    "tool": str(sys_ops_res.get("tool_name") or ""),
                    "kind": str(sys_ops_res.get("kind") or ""),
                },
            )
            log_conversation_event({
                "event": "http_chat",
                "session_id": chat_sid,
                "persona": active_p,
                "llm_model": llm.active_model_name,
                "user_text": body.message,
                "assistant_text": s_reply,
                "system_ops": {
                    "kind": sys_ops_res.get("kind"),
                    "tool_name": sys_ops_res.get("tool_name"),
                    "execution_mode": sys_ops_res.get("execution_mode"),
                    "verification": sys_ops_res.get("verification"),
                },
            })
            return {
                "reply": s_reply,
                "system_ops": sys_ops_res.get("event_payload"),
                "verification": sys_ops_res.get("verification"),
                "persona": active_p,
                "model": llm.active_model_name,
                "metrics": {
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            }

        # 2. Single-pass native Gemma 4 E2B call with all permitted JSON Schema tools + Dual Memory
        tool_call_ev = None
        final_text = ""
        first_ms = 0.0
        comp_ms = 0.0
        memory_retrieval_meta: Optional[Dict[str, Any]] = None
        async with queue.acquire("llm"):
            try:
                async for ev in llm.stream_chat_with_tools(
                    body.message,
                    history=history,
                    temperature=body.temperature,
                    max_tokens=body.max_tokens,
                    session_id=chat_sid,
                ):
                    if ev.get("type") == "tool_call":
                        tool_call_ev = ev
                        first_ms = float(ev.get("first_token_ms") or 0.0)
                        comp_ms = float(ev.get("completion_ms") or 0.0)
                        break
                    if ev.get("type") == "done":
                        final_text = str(ev.get("text") or "")
                        first_ms = float(ev.get("first_token_ms") or 0.0)
                        comp_ms = float(ev.get("completion_ms") or 0.0)
                        if isinstance(ev.get("memory_retrieval"), dict):
                            memory_retrieval_meta = ev["memory_retrieval"]
            except LLMServiceError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc

        if tool_call_ev is not None:
            sys_ops_res = await llm.execute_llm_tool_call(
                str(tool_call_ev["name"]),
                dict(tool_call_ev.get("arguments") or {}),
                user_text=body.message,
                session_id=chat_sid,
                has_screen=True,
                history=history,
            )
            s_reply = str((sys_ops_res or {}).get("reply_text") or "").strip()
            active_p = llm.tools_registry.get_active_persona()
            get_dual_memory_manager().record_turn(
                chat_sid,
                body.message,
                s_reply,
                persona=active_p,
                metadata={"transport": "http", "tool": str(tool_call_ev["name"])},
            )
            log_conversation_event({
                "event": "http_chat",
                "session_id": chat_sid,
                "persona": active_p,
                "llm_model": llm.active_model_name,
                "user_text": body.message,
                "assistant_text": s_reply,
                "system_ops": {
                    "kind": (sys_ops_res or {}).get("kind"),
                    "execution_mode": (sys_ops_res or {}).get("execution_mode"),
                },
            })
            return {
                "reply": s_reply,
                "system_ops": (sys_ops_res or {}).get("event_payload"),
                "persona": active_p,
                "model": llm.active_model_name,
                "metrics": {
                    "llm_first_token_ms": first_ms,
                    "llm_completion_ms": comp_ms,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            }

        active_p = llm.tools_registry.get_active_persona()
        get_dual_memory_manager().record_turn(
            chat_sid,
            body.message,
            final_text,
            persona=active_p,
            metadata={"transport": "http"},
        )
        log_conversation_event({
            "event": "http_chat",
            "session_id": chat_sid,
            "persona": active_p,
            "llm_model": llm.active_model_name,
            "user_text": body.message,
            "assistant_text": final_text,
            "metrics": {
                "llm_first_token_ms": first_ms,
                "llm_completion_ms": comp_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        })
        resp_metrics: Dict[str, Any] = {
            "llm_first_token_ms": first_ms,
            "llm_completion_ms": comp_ms,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if memory_retrieval_meta is not None:
            resp_metrics["memory_retrieval"] = memory_retrieval_meta
        return {
            "reply": final_text,
            "persona": active_p,
            "model": llm.active_model_name,
            "metrics": resp_metrics,
        }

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

    log_conversation_event({
        "event": "http_chat",
        "session_id": "http-chat",
        "persona": llm.tools_registry.get_active_persona(),
        "llm_model": llm.active_model_name,
        "user_text": body.message,
        "assistant_text": res.text,
        "metrics": {
            "llm_first_token_ms": res.first_token_ms,
            "llm_completion_ms": res.completion_ms,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    })
    return {
        "reply": res.text,
        "persona": llm.tools_registry.get_active_persona(),
        "model": llm.active_model_name,
        "metrics": {
            "llm_first_token_ms": res.first_token_ms,
            "llm_completion_ms": res.completion_ms,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        },
    }
