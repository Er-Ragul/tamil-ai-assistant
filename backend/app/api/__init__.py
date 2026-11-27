"""FastAPI REST and WebSocket routers for Tamil Voice AI."""

from .routes import router as api_router
from .ws import router as ws_router

__all__ = ["api_router", "ws_router"]
