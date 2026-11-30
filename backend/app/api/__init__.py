"""FastAPI REST, WebRTC signaling, and legacy WebSocket routers for Tamil Voice AI."""

from .routes import router as api_router
from .webrtc import router as webrtc_router
from .ws import router as ws_router

__all__ = ["api_router", "webrtc_router", "ws_router"]
