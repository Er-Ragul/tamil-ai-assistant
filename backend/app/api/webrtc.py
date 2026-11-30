"""WebRTC Signaling Server endpoints (WebSocket Trickle-ICE + HTTP Offer/Answer + Replay)."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Response, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from app.services.webrtc_service import get_webrtc_manager

logger = logging.getLogger(__name__)
router = APIRouter(tags=["webrtc"])


class OfferRequest(BaseModel):
    sdp: str = Field(..., min_length=10)
    type: str = Field(default="offer", pattern="^(offer)$")
    peer_id: Optional[str] = Field(default=None, max_length=64)


class IceCandidateRequest(BaseModel):
    peer_id: str = Field(..., min_length=1, max_length=64)
    candidate: str = Field(default="")
    sdpMid: Optional[str] = Field(default=None)
    sdpMLineIndex: Optional[int] = Field(default=None)


@router.get("/api/webrtc/ice-config")
async def get_webrtc_ice_config() -> Dict[str, Any]:
    """Return ICE server list (STUN/TURN) and signaling server endpoints."""
    return get_webrtc_manager().get_ice_config_payload()


@router.get("/api/webrtc/status")
async def get_webrtc_status() -> Dict[str, Any]:
    """Return active WebRTC peer connection states and audio track counters."""
    return get_webrtc_manager().get_status()


@router.post("/api/webrtc/offer")
async def post_webrtc_offer(body: OfferRequest) -> Dict[str, Any]:
    """HTTP SDP Offer/Answer signaling endpoint (fallback / direct REST signaling)."""
    manager = get_webrtc_manager()
    try:
        peer_id, local_desc, session = await manager.handle_offer(
            body.sdp,
            body.type,
            peer_id=body.peer_id,
        )
    except Exception as exc:
        logger.exception("WebRTC HTTP offer failed")
        raise HTTPException(status_code=400, detail=f"WebRTC SDP negotiation failed: {exc}") from exc

    return {
        "peer_id": peer_id,
        "sdp": local_desc.sdp,
        "type": local_desc.type,
        "ice_connection_state": session.pc.iceConnectionState,
        "ice_gathering_state": session.pc.iceGatheringState,
    }


@router.post("/api/webrtc/ice-candidate")
async def post_webrtc_ice_candidate(body: IceCandidateRequest) -> Dict[str, Any]:
    """HTTP Trickle-ICE candidate ingestion endpoint."""
    ok = await get_webrtc_manager().add_ice_candidate(
        peer_id=body.peer_id,
        candidate=body.candidate,
        sdp_mid=body.sdpMid,
        sdp_mline_index=body.sdpMLineIndex,
    )
    if not ok:
        raise HTTPException(status_code=404, detail=f"Unknown or invalid peer_id '{body.peer_id}'")
    return {"ok": True, "peer_id": body.peer_id}


@router.delete("/api/webrtc/peers/{peer_id}")
async def delete_webrtc_peer(peer_id: str) -> Dict[str, Any]:
    """Close and clean up an active WebRTC peer session."""
    closed = await get_webrtc_manager().close_peer(peer_id)
    return {"closed": closed, "peer_id": peer_id}


@router.get("/api/webrtc/replay/{peer_id}/{turn_id}")
async def get_webrtc_replay_audio(peer_id: str, turn_id: str) -> Response:
    """Serve cached 24 kHz WAV for replaying a previously streamed WebRTC assistant reply."""
    peer = get_webrtc_manager().get_peer(peer_id)
    if peer is None:
        raise HTTPException(status_code=404, detail="WebRTC peer session not found.")
    wav_bytes = peer.get_replay_wav(turn_id)
    if wav_bytes is None:
        raise HTTPException(status_code=404, detail="Replay audio not found for this turn.")
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@router.websocket("/ws/webrtc/signal")
async def webrtc_signaling_ws(websocket: WebSocket) -> None:
    """Real-time WebRTC Signaling Server over WebSocket (SDP offer/answer + Trickle ICE).

    Used strictly for WebRTC peer negotiation and keepalive; once connected, all real-time
    audio (RTP/Opus) and conversation events (RTCDataChannel) flow directly over WebRTC.
    """
    await websocket.accept()
    manager = get_webrtc_manager()
    bound_peer_id: Optional[str] = None

    async def safe_send(payload: Dict[str, Any]) -> None:
        try:
            await websocket.send_json(payload)
        except Exception:
            pass

    # Immediately advertise ICE configuration to the connecting client
    await safe_send({
        "type": "ice_config",
        **manager.get_ice_config_payload(),
    })

    try:
        while True:
            msg = await websocket.receive_json()
            msg_type = msg.get("type")

            if msg_type == "ping":
                await safe_send({"type": "pong", "ts": time.time(), "peer_id": bound_peer_id})
            elif msg_type == "offer":
                sdp = msg.get("sdp")
                sdp_type = msg.get("sdp_type") or msg.get("offer_type") or "offer"
                if not sdp or not isinstance(sdp, str):
                    await safe_send({"type": "error", "message": "Missing SDP in offer message."})
                    continue
                try:
                    peer_id, local_desc, session = await manager.handle_offer(
                        sdp,
                        sdp_type,
                        peer_id=msg.get("peer_id") or bound_peer_id,
                    )
                    bound_peer_id = peer_id
                    await safe_send({
                        "type": "answer",
                        "peer_id": peer_id,
                        "sdp": local_desc.sdp,
                        "sdp_type": local_desc.type,
                        "ice_gathering_state": session.pc.iceGatheringState,
                    })
                except Exception as exc:
                    logger.exception("WebRTC signaling offer failed")
                    await safe_send({"type": "error", "message": f"WebRTC offer failed: {exc}"})
            elif msg_type == "ice_candidate":
                target_peer = msg.get("peer_id") or bound_peer_id
                if not target_peer:
                    continue
                await manager.add_ice_candidate(
                    peer_id=target_peer,
                    candidate=str(msg.get("candidate") or ""),
                    sdp_mid=msg.get("sdpMid"),
                    sdp_mline_index=msg.get("sdpMLineIndex"),
                )
            elif msg_type in ("hangup", "close"):
                if bound_peer_id:
                    await manager.close_peer(bound_peer_id)
                    bound_peer_id = None
                await safe_send({"type": "closed"})
            else:
                await safe_send({
                    "type": "error",
                    "message": f"Unsupported WebRTC signaling message type: {msg_type}",
                })
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug("WebRTC signaling socket closed (%s): %s", bound_peer_id, exc)
    finally:
        # Note: Do NOT tear down an active WebRTC peer just because the signaling socket closed
        # after ICE connected — the RTCPeerConnection manages its own lifecycle via connectionstatechange!
        pass
