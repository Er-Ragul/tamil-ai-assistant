"""Sequential inference queue & memory-aware coordinator.

Ensures multiple heavy AI model inferences never run simultaneously on low-end CPUs/4GB RAM.
"""

from __future__ import annotations

import asyncio
import gc
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

logger = logging.getLogger(__name__)


class InferenceQueue:
    """Global async lock preventing overlapping heavy CPU/RAM model inferences."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._active_stage: str = "idle"
        self._queued_count: int = 0

    @property
    def active_stage(self) -> str:
        return self._active_stage

    @property
    def queued_count(self) -> int:
        return self._queued_count

    @asynccontextmanager
    async def acquire(self, stage: str) -> AsyncIterator[None]:
        self._queued_count += 1
        try:
            async with self._lock:
                self._queued_count = max(0, self._queued_count - 1)
                self._active_stage = stage
                try:
                    yield
                finally:
                    self._active_stage = "idle"
        except BaseException:
            self._queued_count = max(0, self._queued_count - 1)
            raise

    @staticmethod
    def release_unused_memory() -> None:
        gc.collect()
        # On glibc Linux, immediately return freed ONNX heap arenas back to the OS
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass


_queue_instance: InferenceQueue | None = None


def get_inference_queue() -> InferenceQueue:
    global _queue_instance
    if _queue_instance is None:
        _queue_instance = InferenceQueue()
    return _queue_instance
