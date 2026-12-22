"""Cellular SIM & Android SIP Trunk REST + WebSocket gateway endpoints.

Controlled live via `ENABLE_CELLULAR_CALLS=true|false` in `.env`.
When enabled, runs concurrently with the existing web-based WebRTC interface.
When disabled, rejects cellular connections cleanly while web calls continue unaffected.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from app.config import reload_env_settings
from app.services.bluetooth_hfp_service import enable_bluetooth_pairing_mode, get_bluetooth_status
from app.services.cellular_service import get_cellular_manager
from app.services.webrtc_service import get_webrtc_manager

logger = logging.getLogger(__name__)
router = APIRouter(tags=["cellular"])


class CellularOfferRequest(BaseModel):
    sdp: str = Field(..., min_length=10)
    type: str = Field(default="offer", pattern="^(offer)$")
    caller_number: str = Field(default="Unknown", max_length=64)
    call_id: Optional[str] = Field(default=None, max_length=64)


@router.get("/api/cellular/status")
async def get_cellular_status() -> Dict[str, Any]:
    """Return whether cellular SIM / SIP trunk calling is enabled and list active cellular calls."""
    return get_cellular_manager().get_status()


@router.get("/api/cellular/bluetooth/status")
async def get_cellular_bluetooth_status() -> Dict[str, Any]:
    """Inspect host Bluetooth adapter (TP-Link UB500), paired Android phones, and PipeWire HFP nodes."""
    live = reload_env_settings()
    return await asyncio.to_thread(get_bluetooth_status, live.cellular_bluetooth_device)


@router.post("/api/cellular/bluetooth/discoverable")
async def enable_cellular_bluetooth_discoverable() -> Dict[str, Any]:
    """Power on Bluetooth and enable discoverable/pairable mode as `TamilVoiceAI-BT`."""
    return await asyncio.to_thread(enable_bluetooth_pairing_mode, "TamilVoiceAI-BT")


@router.post("/api/cellular/offer")
async def post_cellular_webrtc_offer(body: CellularOfferRequest) -> Dict[str, Any]:
    """WebRTC SDP Offer/Answer endpoint for Android Cellular-to-WebRTC SIP bridge clients."""
    cel_mgr = get_cellular_manager()
    if not cel_mgr.is_enabled():
        raise HTTPException(
            status_code=403,
            detail="Cellular call support is disabled in .env (ENABLE_CELLULAR_CALLS=false).",
        )

    webrtc_mgr = get_webrtc_manager()
    peer_id_req = body.call_id or f"cellular-{int(time.time() * 1000)}"
    try:
        peer_id, local_desc, session = await webrtc_mgr.handle_offer(
            body.sdp,
            body.type,
            peer_id=peer_id_req,
        )
    except Exception as exc:
        logger.exception("Cellular WebRTC offer failed")
        raise HTTPException(status_code=400, detail=f"Cellular WebRTC SDP negotiation failed: {exc}") from exc

    return {
        "call_id": peer_id,
        "peer_id": peer_id,
        "caller_number": body.caller_number,
        "sdp": local_desc.sdp,
        "type": local_desc.type,
        "ice_connection_state": session.pc.iceConnectionState,
        "ice_gathering_state": session.pc.iceGatheringState,
    }


@router.post("/api/cellular/hangup/{call_id}")
async def hangup_cellular_call(call_id: str) -> Dict[str, Any]:
    """Terminate an active cellular call session (WebSocket or WebRTC)."""
    closed_ws = await get_cellular_manager().close_session(call_id)
    closed_rtc = await get_webrtc_manager().close_peer(call_id)
    return {"call_id": call_id, "closed": bool(closed_ws or closed_rtc)}


@router.websocket("/ws/cellular")
async def cellular_bridge_ws(websocket: WebSocket) -> None:
    """Full-duplex real-time audio & call-control WebSocket for the `androidsip` Android app.

    Protocol:
      - Client -> Server JSON control messages:
          {"type": "call_answered", "caller_number": "+91...", "input_sample_rate": 16000, "output_sample_rate": 24000, "auto_greet": true}
          {"type": "speech_end"}
          {"type": "user_silence", "silence_count": 1}
          {"type": "text_message", "text": "..."}
          {"type": "cancel"}
          {"type": "call_ended"}
          {"type": "ping"}
      - Client -> Server Binary frames:
          Raw little-endian 16-bit mono PCM audio captured from the Android cellular/SIP call.
      - Server -> Client JSON events:
          session_ready, state, vad, transcript, llm_done, turn_complete, hangup_call, error, pong
      - Server -> Client Binary frames:
          `PCM2` header (4B magic + 4B uint32 LE sample_rate) + raw int16 mono PCM AI voice audio.
    """
    await websocket.accept()
    cel_mgr = get_cellular_manager()
    if not cel_mgr.is_enabled():
        await websocket.send_json({
            "type": "error",
            "code": "CELLULAR_DISABLED",
            "message": "Cellular call support is disabled in .env (ENABLE_CELLULAR_CALLS=false).",
        })
        await websocket.close(code=4403, reason="ENABLE_CELLULAR_CALLS is false")
        return

    async def safe_send_json(payload: Dict[str, Any]) -> None:
        await websocket.send_json(payload)

    async def safe_send_bytes(data: bytes) -> None:
        await websocket.send_bytes(data)

    q_caller = websocket.query_params.get("caller") or "Unknown"
    q_in_sr = int(websocket.query_params.get("in_sr") or 16000)
    q_out_sr = int(websocket.query_params.get("out_sr") or 24000)

    session = cel_mgr.create_session(
        caller_number=q_caller,
        transport="cellular-ws",
        input_sample_rate=q_in_sr,
        output_sample_rate=q_out_sr,
        send_json=safe_send_json,
        send_bytes=safe_send_bytes,
    )

    await session.emit_json({
        "type": "session_ready",
        "call_id": session.call_id,
        "caller_number": session.caller_number,
        "input_sample_rate": session.input_sample_rate,
        "output_sample_rate": session.output_sample_rate,
        "cellular_enabled": True,
    })

    try:
        while True:
            packet = await websocket.receive()
            if packet.get("type") == "websocket.disconnect":
                break

            raw_bytes = packet.get("bytes")
            if raw_bytes is not None:
                # Ignore inbound frames while AI is actively playing over speakerphone acoustic bridge
                # unless client explicitly sends a `cancel` barge-in message
                if session.is_ai_speaking:
                    continue
                vad_res = session.vad.push_pcm16(raw_bytes, input_sample_rate=session.input_sample_rate)
                if vad_res["speech_started"]:
                    await session.emit_json({
                        "type": "vad",
                        "call_id": session.call_id,
                        "speaking": True,
                        "prob": vad_res["max_prob"],
                    })
                utt = vad_res["utterance"]
                if utt is not None and utt.size > 0:
                    await session.emit_json({"type": "vad", "call_id": session.call_id, "speaking": False})
                    await session.cancel_active_turn()
                    session.schedule_utterance(audio_16k=utt, voice_playback=True)
                continue

            raw_text = packet.get("text")
            if raw_text is None:
                continue

            import json
            try:
                msg = json.loads(raw_text)
            except json.JSONDecodeError:
                await session.emit_json({"type": "error", "code": "BAD_JSON", "message": "Invalid JSON control frame."})
                continue

            mtype = str(msg.get("type") or "")
            if mtype == "ping":
                await session.emit_json({"type": "pong", "call_id": session.call_id, "ts": time.time()})
            elif mtype == "call_answered":
                if msg.get("caller_number"):
                    session.caller_number = str(msg["caller_number"])
                if msg.get("input_sample_rate"):
                    session.input_sample_rate = int(msg["input_sample_rate"])
                if msg.get("output_sample_rate"):
                    session.output_sample_rate = int(msg["output_sample_rate"])
                session.vad.reset()
                req_audio_mode = str(msg.get("audio_mode") or "").strip().lower()
                live_cfg = reload_env_settings()
                want_bt = req_audio_mode == "bluetooth_hfp" or (
                    not req_audio_mode and live_cfg.cellular_audio_bridge.strip().lower() == "bluetooth_hfp"
                )
                if want_bt:
                    await session.start_bluetooth_hfp(device_hint=live_cfg.cellular_bluetooth_device)
                if msg.get("auto_greet", True):
                    await session.cancel_active_turn()
                    session.schedule_greeting(voice_playback=bool(msg.get("voice_playback", True)))
            elif mtype == "speech_end":
                utt = session.vad.flush()
                if utt is not None and utt.size > 0:
                    await session.cancel_active_turn()
                    session.schedule_utterance(audio_16k=utt, voice_playback=bool(msg.get("voice_playback", True)))
            elif mtype == "text_message":
                txt = str(msg.get("text") or "").strip()
                if txt:
                    await session.cancel_active_turn()
                    session.schedule_utterance(text=txt, voice_playback=bool(msg.get("voice_playback", True)))
            elif mtype == "user_silence":
                cnt = max(1, int(msg.get("silence_count", 1)))
                await session.cancel_active_turn()
                session.schedule_silence_prompt(silence_count=cnt, voice_playback=bool(msg.get("voice_playback", True)))
            elif mtype == "cancel":
                await session.cancel_active_turn()
                session.vad.reset()
                await session.emit_json({"type": "cancelled", "call_id": session.call_id})
            elif mtype in ("call_ended", "hangup"):
                await session.cancel_active_turn()
                await session.emit_json({"type": "call_closed", "call_id": session.call_id})
                break
            else:
                await session.emit_json({"type": "error", "code": "UNKNOWN_TYPE", "message": f"Unknown message type '{mtype}'"})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug("Cellular WebSocket closed (%s): %s", session.call_id, exc)
    finally:
        await cel_mgr.close_session(session.call_id)
