"""FastAPI application entrypoint for Tamil Voice AI (Local-First)."""

from __future__ import annotations

import asyncio
import logging
import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional

# Ensure ES module (.mjs) and WebAssembly (.wasm) MIME types are always set for ONNX Runtime Web
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import api_router, cellular_router, ws_router
from app.config import get_settings
from app.models.manager import get_model_manager
from app.services.cellular_service import get_cellular_manager
from app.services.dual_memory import get_dual_memory_manager
from app.services.llm_service import get_llm_service
from app.services.stt_service import get_stt_service
from app.services.tts_service import get_tts_service
from app.services.ws_voice_service import get_ws_voice_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def _background_startup_warmup() -> None:
    """Preload TelegramMessenger/TinyASR STT, warm up Ninada v5.1.2 TTS kernels (Tamil + English),
    and prefill Gemma 4 E2B's system-prompt KV-cache so Turn 1 responds immediately."""
    try:
        # 1. Load & warm up Ninada v5.1.2 ONNX TTS (Tamil + Indian English 24 kHz)
        try:
            tts = get_tts_service()
            await asyncio.to_thread(tts.load, False)
            await asyncio.to_thread(tts.synthesize_waveform, "வணக்கம்.", unload_after=False)
            logger.info("Startup warmup: Ninada v5.1.2 ONNX TTS is hot and ready.")
        except Exception as exc:
            logger.warning("Startup warmup skipped Ninada TTS: %s", exc)

        # 2. Load TelegramMessenger/TinyASR INT4 Tamil/Tanglish STT
        try:
            stt = get_stt_service()
            await asyncio.to_thread(stt.load, False)
            logger.info("Startup warmup: TelegramMessenger/TinyASR INT4 STT is hot and ready.")
        except Exception as exc:
            logger.warning("Startup warmup skipped TinyASR STT: %s", exc)

        # 3. Pre-fill Gemma 4 E2B system-prompt KV-cache on llama-server (retry briefly if llama-server is still booting)
        llm = get_llm_service()
        for attempt in range(8):
            if await llm.warmup():
                break
            await asyncio.sleep(2.0 if attempt < 4 else 3.0)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("Background startup warmup ended early: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    manager = get_model_manager()
    manager.refresh_disk_status()
    logger.info(
        "Starting Tamil Voice AI backend on %s:%d (low_memory_mode=%s, auto_warmup=%s, cache=%s)",
        settings.app_host,
        settings.app_port,
        settings.low_memory_mode,
        settings.auto_load_models_on_startup,
        settings.resolved_model_cache_dir,
    )
    warmup_task: Optional[asyncio.Task[None]] = None
    if (
        settings.auto_load_models_on_startup
        and not settings.low_memory_mode
        and not os.getenv("PYTEST_CURRENT_TEST")
    ):
        warmup_task = asyncio.create_task(_background_startup_warmup())
    yield
    if warmup_task is not None and not warmup_task.done():
        warmup_task.cancel()
        try:
            await warmup_task
        except (asyncio.CancelledError, Exception):
            pass
    # Cleanly close all active WebSocket voice sessions, cellular calls, & release ONNX/FAISS resources on shutdown
    await get_cellular_manager().close_all()
    await get_ws_voice_manager().close_all()
    get_dual_memory_manager().unload()
    get_stt_service().unload()
    get_tts_service().unload()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Tamil Voice AI",
        description="Local-first Tamil/Tanglish conversational voice assistant (Silero VAD + TelegramMessenger/TinyASR INT4 + Gemma 4 E2B + Ninada v5.1.2 24 kHz ONNX).",
        version="2.0.0",
        lifespan=lifespan,
    )

    allow_origins = settings.cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins if not settings.enable_lan_access else ["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-TTS-Generation-Ms",
            "X-Audio-Duration-S",
            "X-Sample-Rate",
            "X-TTS-Model",
        ],
    )

    @app.middleware("http")
    async def add_wasm_coop_coep_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Embedder-Policy", "credentialless")
        return response

    app.include_router(api_router)
    app.include_router(cellular_router)
    app.include_router(ws_router)

    # Serve cached ONNX models locally (Silero VAD & MMS-TTS Tamil ONNX) so browser never needs cloud CDNs
    # and large model weights are never bundled inside frontend/dist
    model_cache = settings.resolved_model_cache_dir
    app.mount("/models", StaticFiles(directory=str(model_cache), follow_symlink=True), name="local_models")

    # Optional single-server production mode: serve built React frontend if frontend/dist exists
    frontend_dist = settings.project_root / "frontend" / "dist"
    if frontend_dist.is_dir() and (frontend_dist / "index.html").is_file():
        assets_dir = frontend_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend_assets")
        ort_dir = frontend_dist / "ort"
        if ort_dir.is_dir():
            app.mount("/ort", StaticFiles(directory=str(ort_dir)), name="ort_wasm_assets")

        no_cache_headers = {"Cache-Control": "no-cache, no-store, must-revalidate"}

        @app.get("/", include_in_schema=False)
        async def serve_spa_root() -> FileResponse:
            return FileResponse(frontend_dist / "index.html", headers=no_cache_headers)

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa_fallback(full_path: str) -> FileResponse:
            candidate = (frontend_dist / full_path).resolve()
            if candidate.is_file() and str(candidate).startswith(str(frontend_dist.resolve())):
                return FileResponse(candidate)
            return FileResponse(frontend_dist / "index.html", headers=no_cache_headers)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    host = "0.0.0.0" if cfg.enable_lan_access else cfg.app_host
    uvicorn.run("app.main:app", host=host, port=cfg.app_port, reload=False)
