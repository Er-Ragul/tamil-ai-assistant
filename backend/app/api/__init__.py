"""FastAPI REST, WebRTC signaling, cellular SIP gateway, and WebSocket routers for Tamil Voice AI."""

from .cellular import router as cellular_router
from .routes import router as api_router
from .webrtc import router as webrtc_router
from .ws import router as ws_router

__all__ = ["api_router", "cellular_router", "webrtc_router", "ws_router"]
