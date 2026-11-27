"""Speech-to-Text service using OpenVoiceOS/ai4bharat-indicconformer-ta-onnx (INT8 ONNX).

Uses the official OpenVoiceOS onnx-asr inference pipeline with ONNX Runtime CPU execution.
Never substitutes Whisper, Google Speech Recognition, or any cloud STT.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import onnx_asr
import onnxruntime as ort

from app.config import Settings, get_settings
from app.models.manager import ModelManager, get_model_manager
from app.models.registry import ModelStatus

logger = logging.getLogger(__name__)


@dataclass
class STTResult:
    text: str
    recognition_ms: float
    audio_duration_s: float
    quantization: str


class STTServiceError(RuntimeError):
    """Raised when the AI4Bharat IndicConformer ONNX model fails to load or transcribe."""


class IndicConformerSTTService:
    """Local INT8 ONNX Runtime Tamil speech recognizer."""

    MODEL_ID = "indicconformer_stt"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_manager = model_manager or get_model_manager()
        self._lock = threading.RLock()
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self, download_if_missing: bool = True) -> None:
        """Lazily load OpenVoiceOS/ai4bharat-indicconformer-ta-onnx via onnx-asr."""
        with self._lock:
            if self._model is not None:
                return

            ok, missing, _ = self.model_manager.verify_files(self.MODEL_ID)
            if not ok:
                if download_if_missing:
                    self.model_manager.ensure_downloaded(self.MODEL_ID)
                else:
                    raise STTServiceError(
                        f"AI4Bharat IndicConformer Tamil ONNX model files missing: {missing}. "
                        "Download the model first."
                    )

            model_dir = self.model_manager.get_model_dir(self.MODEL_ID)
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

            t0 = time.perf_counter()
            try:
                sess_options = ort.SessionOptions()
                # Cap CPU threads to avoid starving audio capture / UI on low-end CPUs
                threads = 2 if self.settings.low_memory_mode else self.settings.ort_num_threads
                sess_options.intra_op_num_threads = max(1, threads)
                sess_options.inter_op_num_threads = 1
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_options.enable_mem_pattern = not self.settings.low_memory_mode
                sess_options.enable_cpu_mem_arena = not self.settings.low_memory_mode

                quantization = self.settings.stt_quantization if self.settings.stt_quantization == "int8" else None

                self._model = onnx_asr.load_model(
                    "nemo-conformer-ctc",
                    path=model_dir,
                    quantization=quantization,
                    providers=["CPUExecutionProvider"],
                    sess_options=sess_options,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    "Loaded AI4Bharat IndicConformer Tamil (%s) in %.1f ms",
                    self.settings.stt_quantization,
                    elapsed_ms,
                )
                self.model_manager.set_runtime_state(
                    self.MODEL_ID,
                    status=ModelStatus.READY,
                    loaded_in_memory=True,
                    error=None,
                    extra={
                        "quantization": self.settings.stt_quantization,
                        "load_time_ms": round(elapsed_ms, 2),
                        "execution_provider": "CPUExecutionProvider",
                    },
                )
            except MemoryError as exc:
                self._model = None
                msg = "Out of memory while loading AI4Bharat IndicConformer ONNX model. Enable Low-Memory Mode."
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise STTServiceError(msg) from exc
            except Exception as exc:
                self._model = None
                msg = f"Failed to load AI4Bharat IndicConformer Tamil ONNX model: {exc}"
                logger.exception(msg)
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise STTServiceError(msg) from exc

    def unload(self) -> None:
        """Unload STT ONNX session to reclaim RAM."""
        with self._lock:
            if self._model is not None:
                self._model = None
                gc.collect()
                logger.info("Unloaded AI4Bharat IndicConformer Tamil ONNX model from memory.")
            ok, _, _ = self.model_manager.verify_files(self.MODEL_ID)
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.NOT_DOWNLOADED if not ok else ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

    def transcribe_waveform(
        self,
        waveform_16k: np.ndarray,
        sample_rate: int = 16000,
        *,
        unload_after: Optional[bool] = None,
    ) -> STTResult:
        """Recognize Tamil speech from a 16 kHz mono float32 waveform."""
        if sample_rate != 16000:
            raise STTServiceError(f"Expected 16000 Hz audio for IndicConformer, got {sample_rate} Hz.")
        if waveform_16k.size == 0:
            return STTResult(
                text="",
                recognition_ms=0.0,
                audio_duration_s=0.0,
                quantization=self.settings.stt_quantization,
            )

        audio_duration_s = float(waveform_16k.shape[0]) / float(sample_rate)
        should_unload = self.settings.low_memory_mode if unload_after is None else unload_after

        with self._lock:
            if self._model is None:
                self.load(download_if_missing=True)

            t0 = time.perf_counter()
            try:
                # Pad 160ms of silence on both ends so NeMo STFT/subsampling never clips first/last Tamil syllables
                pad = np.zeros(int(sample_rate * 0.16), dtype=np.float32)
                padded_wave = np.ascontiguousarray(
                    np.concatenate([pad, waveform_16k.astype(np.float32), pad]),
                    dtype=np.float32,
                )
                raw_text = self._model.recognize(
                    padded_wave,
                    sample_rate=sample_rate,
                )
            except MemoryError as exc:
                self.unload()
                raise STTServiceError(
                    "Out of memory during Tamil speech recognition. Try shorter utterances or Low-Memory Mode."
                ) from exc
            except Exception as exc:
                raise STTServiceError(f"STT inference failed: {exc}") from exc
            finally:
                if should_unload:
                    self.unload()

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            cleaned = (raw_text or "").strip()

            if self.settings.log_conversation_text:
                logger.info("STT recognized (%.1fms): %s", elapsed_ms, cleaned)
            else:
                logger.info(
                    "STT completed in %.1fms for %.2fs audio (chars=%d)",
                    elapsed_ms,
                    audio_duration_s,
                    len(cleaned),
                )

            return STTResult(
                text=cleaned,
                recognition_ms=round(elapsed_ms, 2),
                audio_duration_s=round(audio_duration_s, 3),
                quantization=self.settings.stt_quantization,
            )


_stt_instance: Optional[IndicConformerSTTService] = None


def get_stt_service() -> IndicConformerSTTService:
    global _stt_instance
    if _stt_instance is None:
        _stt_instance = IndicConformerSTTService()
    return _stt_instance
