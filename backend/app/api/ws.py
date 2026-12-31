"""Full-duplex Binary WebSocket voice conversation endpoints (/ws/conversation, /api/ws/*)."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Response, WebSocket, WebSocketDisconnect

from app.services.tamil_normalizer import extract_ready_streaming_phrases as _extract_ready_sentences  # noqa: F401
from app.services.ws_voice_service import get_ws_voice_manager

logger = logging.getLogger(__name__)
router = APIRouter(tags=["websocket"])


@router.get("/api/ws/status")
async def get_ws_status() -> Dict[str, Any]:
    """Return active Binary WebSocket voice sessions and audio counters."""
    return get_ws_voice_manager().get_status()


@router.delete("/api/ws/sessions/{session_id}")
async def delete_ws_session(session_id: str) -> Dict[str, Any]:
    """Close and clean up an active Binary WebSocket voice session."""
    closed = await get_ws_voice_manager().close_session(session_id)
    return {"closed": closed, "session_id": session_id}


@router.get("/api/ws/replay/{session_id}/{turn_id}")
async def get_ws_replay_audio(session_id: str, turn_id: str) -> Response:
    """Serve cached 24 kHz WAV for replaying a previously streamed assistant reply."""
    session = get_ws_voice_manager().get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="WebSocket voice session not found.")
    wav_bytes = session.get_replay_wav(turn_id)
    if wav_bytes is None:
        raise HTTPException(status_code=404, detail="Replay audio not found for this turn.")
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@router.websocket("/ws/conversation")
async def conversation_ws(websocket: WebSocket) -> None:
    """Full-duplex real-time Binary WebSocket endpoint for Tamil Voice AI.

    - Binary frames (Client -> Server): 16 kHz mono int16 LE microphone PCM frames.
    - Binary frames (Server -> Client): 12-byte LE header (seq, sample_rate, is_final) + 24 kHz mono int16 PCM TTS.
    - Text frames (bidirectional): JSON control, transcript, streaming LLM deltas, tool status & metrics.
    """
    await websocket.accept()
    manager = get_ws_voice_manager()
    requested_id = websocket.query_params.get("session_id") or None
    session = await manager.create_session(websocket, session_id=requested_id)

    await session.send_event({
        "type": "ws_ready",
        "session_id": session.session_id,
        "input_sample_rate": session.settings.stt_sample_rate,
        "audio_sample_rate": session.settings.tts_sample_rate,
        "transport": "websocket-binary",
    })

    try:
        while True:
            packet = await websocket.receive()
            if packet.get("type") == "websocket.disconnect":
                break

            raw_bytes = packet.get("bytes")
            if raw_bytes is not None:
                session.push_mic_pcm16_bytes(raw_bytes)
                continue

            raw_text = packet.get("text")
            if raw_text is None:
                continue

            try:
                msg = json.loads(raw_text)
            except json.JSONDecodeError:
                await session.send_event({
                    "type": "error",
                    "code": "BAD_JSON",
                    "message": "Malformed WebSocket JSON payload.",
                })
                continue

            if isinstance(msg, dict):
                await session.handle_control_message(msg)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug("Binary WebSocket session %s closed: %s", session.session_id, exc)
    finally:
        await manager.close_session(session.session_id)
