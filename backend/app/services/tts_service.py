"""Text-to-Speech service using MatiasLin/sherpa-onnx-vits-rasa-13 (AI4Bharat VITS Rasa-13 ONNX).

Verified ONNX graph (MatiasLin/sherpa-onnx-vits-rasa-13 @ b5afd4e991e3bdd6195528de650e2ed219d47506):
  Inputs:
    - x:             int64   [N, L]  (character IDs from tokens.txt, interleaved with 0 via add_blank=1)
    - x_length:      int64   [N]
    - noise_scale:   float32 []      (0-D scalar, default 0.667)
    - length_scale:  float32 []      (0-D scalar, default 1.0)
    - noise_scale_w: float32 []      (0-D scalar, default 0.8)
    - sid:           int64   [N]     (18 = TAM_F native Tamil female speaker)
    - emotion_id:    int64   [N]     (0=ALEXA, 3=BOOK, 4=CONV, 8=HAPPY, 10=NEWS, 12=SAD)
  Outputs:
    - y:             float32 [N, 1, T] at 24,000 Hz (read from ONNX custom metadata)
"""

from __future__ import annotations

import gc
import logging
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from app.audio.processing import encode_wav_bytes
from app.config import Settings, get_settings
from app.models.manager import ModelManager, get_model_manager
from app.models.registry import ModelStatus
from app.services.tamil_normalizer import (
    _replace_latin_match,
    _replace_number_match,
    number_to_tamil,
    split_into_prosody_clauses,
)

logger = logging.getLogger(__name__)

RASA_EMOTION_PRESETS: Dict[int, str] = {
    4: "Conversational (CONV)",
    0: "Assistant (ALEXA)",
    8: "Happy (HAPPY)",
    3: "Story / Book (BOOK)",
    10: "News (NEWS)",
}


@dataclass
class TTSResult:
    wav_bytes: bytes
    sample_rate: int
    duration_s: float
    generation_ms: float
    normalized_text: str
    speaker_id: int
    emotion_id: int


class TTSServiceError(RuntimeError):
    """Raised when MatiasLin/sherpa-onnx-vits-rasa-13 cannot load or synthesize speech."""


class RasaTamilTTSService:
    """Local ONNX Runtime VITS Rasa-13 synthesizer (native 24 kHz Tamil female voice)."""

    MODEL_ID = "rasa_tts"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_manager = model_manager or get_model_manager()
        self._lock = threading.RLock()
        self._session: Optional[ort.InferenceSession] = None
        self._tokens: Dict[str, int] = {}
        self._sample_rate: int = 24000
        self._add_blank: bool = True

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def load(self, download_if_missing: bool = True) -> None:
        with self._lock:
            if self._session is not None:
                return

            ok, missing, _ = self.model_manager.verify_files(self.MODEL_ID)
            if not ok:
                if download_if_missing:
                    self.model_manager.ensure_downloaded(self.MODEL_ID)
                else:
                    raise TTSServiceError(
                        f"Rasa-13 Tamil ONNX TTS files missing: {missing}. Download the model first."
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
                tokens_map: Dict[str, int] = {}
                for line in (model_dir / "tokens.txt").read_text(encoding="utf-8").splitlines():
                    if not line:
                        continue
                    tok, tid = line.rsplit(" ", 1)
                    tokens_map[tok] = int(tid)
                self._tokens = tokens_map

                sess_options = ort.SessionOptions()
                threads = 2 if self.settings.low_memory_mode else self.settings.ort_num_threads
                sess_options.intra_op_num_threads = max(1, threads)
                sess_options.inter_op_num_threads = 1
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess_options.enable_mem_pattern = not self.settings.low_memory_mode
                sess_options.enable_cpu_mem_arena = not self.settings.low_memory_mode

                self._session = ort.InferenceSession(
                    str(model_dir / "model.onnx"),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )

                meta = self._session.get_modelmeta().custom_metadata_map or {}
                self._sample_rate = int(meta.get("sample_rate", str(self.settings.tts_sample_rate)))
                self._add_blank = meta.get("add_blank", "1") == "1"

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    "Loaded MatiasLin/sherpa-onnx-vits-rasa-13 in %.1f ms (sr=%d, tokens=%d, sid=%d, emo=%d)",
                    elapsed_ms,
                    self._sample_rate,
                    len(self._tokens),
                    self.settings.tts_speaker_id,
                    self.settings.tts_emotion_id,
                )
                self.model_manager.set_runtime_state(
                    self.MODEL_ID,
                    status=ModelStatus.READY,
                    loaded_in_memory=True,
                    error=None,
                    extra={
                        "sample_rate": self._sample_rate,
                        "vocab_size": len(self._tokens),
                        "speaker_id": self.settings.tts_speaker_id,
                        "emotion_id": self.settings.tts_emotion_id,
                        "load_time_ms": round(elapsed_ms, 2),
                        "execution_provider": "CPUExecutionProvider",
                    },
                )
            except MemoryError as exc:
                self._session = None
                msg = "Out of memory while loading Rasa-13 Tamil ONNX TTS model."
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise TTSServiceError(msg) from exc
            except Exception as exc:
                self._session = None
                msg = f"Failed to load MatiasLin/sherpa-onnx-vits-rasa-13: {exc}"
                logger.exception(msg)
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise TTSServiceError(msg) from exc

    def unload(self) -> None:
        with self._lock:
            if self._session is not None:
                self._session = None
                gc.collect()
                logger.info("Unloaded Rasa-13 Tamil ONNX TTS model from memory.")
            ok, _, _ = self.model_manager.verify_files(self.MODEL_ID)
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.NOT_DOWNLOADED if not ok else ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

    def normalize_clause(self, text: str) -> str:
        """Prepare Tamil text for Rasa-13: expand numbers, transliterate stray Latin words, preserve Tamil + commas."""
        if not text:
            return ""
        s = unicodedata.normalize("NFC", text)
        # Expand percentages, times, numbers into natural spoken Tamil words
        s = re.sub(r"(\d+)\s*%", lambda m: f"{number_to_tamil(int(m.group(1)))} சதவீதம்", s)
        s = re.sub(
            r"\b(\d{1,2}):(\d{2})\b",
            lambda m: f"{number_to_tamil(int(m.group(1)))} மணி {number_to_tamil(int(m.group(2)))} நிமிடம்",
            s,
        )
        s = re.sub(r"\b\d+(?:\.\d+)?\b", _replace_number_match, s)
        # Transliterate any stray English/Tanglish letters into phonetic Tamil script
        s = re.sub(r"[A-Za-z]+(?:-[A-Za-z]+)*", _replace_latin_match, s)
        # Strip trailing sentence-ending punctuation per Rasa-13 README (avoids trailing noise burst)
        # while preserving internal commas for natural prosody pauses
        s = re.sub(r"[.!?;:()\[\]{}\"'“”‘’/\\|—–\-…।]+", " ", s)
        s = re.sub(r"\s*,\s*", ", ", s)
        s = re.sub(r"\s+", " ", s).strip(" ,")
        # Keep only characters present in tokens.txt (full Tamil block + space + comma)
        if self._tokens:
            s = "".join(ch for ch in s if ch in self._tokens)
        return re.sub(r"\s+", " ", s).strip(" ,")

    def tokenize(self, normalized_text: str) -> Tuple[np.ndarray, np.ndarray]:
        raw_ids = [self._tokens[ch] for ch in normalized_text if ch in self._tokens]
        if not raw_ids:
            raise TTSServiceError("Normalized Tamil text produced zero valid Rasa-13 tokens.")

        if self._add_blank:
            ids = [0] * (len(raw_ids) * 2 + 1)
            ids[1::2] = raw_ids
        else:
            ids = raw_ids

        x = np.array([ids], dtype=np.int64)
        x_length = np.array([len(ids)], dtype=np.int64)
        return x, x_length

    @staticmethod
    def _polish_waveform(wav: np.ndarray, sample_rate: int) -> np.ndarray:
        """Gentle DC removal, consistent voice loudness, and click-free 12ms cosine fades."""
        w = np.asarray(wav, dtype=np.float32)
        if w.size < 64:
            return w
        w = w - float(np.mean(w))
        rms = float(np.sqrt(np.mean(np.square(w))))
        if rms > 1e-4:
            gain = min(3.2, 0.13 / rms)
            w = w * gain
        peak = float(np.max(np.abs(w)))
        if peak > 0.94:
            w = w * (0.94 / peak)

        fade_len = min(int(sample_rate * 0.012), w.size // 4)
        if fade_len > 4:
            t = np.linspace(0.0, np.pi, fade_len, dtype=np.float32)
            fade_in = 0.5 * (1.0 - np.cos(t))
            w[:fade_len] *= fade_in
            w[-fade_len:] *= fade_in[::-1]
        return np.ascontiguousarray(w, dtype=np.float32)

    def synthesize_waveform(
        self,
        text: str,
        *,
        unload_after: Optional[bool] = None,
        speaker_id: Optional[int] = None,
        emotion_id: Optional[int] = None,
        length_scale: Optional[float] = None,
    ) -> Tuple[np.ndarray, int, float, str]:
        """Generate 24 kHz float32 native Tamil female speech waveform."""
        if not text or not text.strip():
            raise TTSServiceError("Cannot synthesize empty text.")

        should_unload = self.settings.low_memory_mode if unload_after is None else unload_after
        sid_val = self.settings.tts_speaker_id if speaker_id is None else int(speaker_id)
        emo_val = self.settings.tts_emotion_id if emotion_id is None else int(emotion_id)
        len_scale = self.settings.tts_length_scale if length_scale is None else float(length_scale)

        with self._lock:
            if self._session is None:
                self.load(download_if_missing=True)

            # Rasa-13 handles internal commas natively, so keep natural full sentences (up to 180 chars)
            raw_clauses = split_into_prosody_clauses(text, max_chars=180)
            normalized_clauses: List[Tuple[str, float]] = []
            for clause, pause_s in raw_clauses:
                norm = self.normalize_clause(clause)
                if norm:
                    normalized_clauses.append((norm, pause_s))

            if not normalized_clauses:
                raise TTSServiceError(
                    "Input text contains no synthesizable Tamil characters after normalization."
                )

            t0 = time.perf_counter()
            audio_segments: List[np.ndarray] = []

            noise_scale_t = np.array(0.667, dtype=np.float32)
            length_scale_t = np.array(len_scale, dtype=np.float32)
            noise_scale_w_t = np.array(0.8, dtype=np.float32)
            sid_t = np.array([sid_val], dtype=np.int64)
            emo_t = np.array([emo_val], dtype=np.int64)

            try:
                assert self._session is not None
                for idx, (clause_text, pause_s) in enumerate(normalized_clauses):
                    x, x_length = self.tokenize(clause_text)
                    outputs = self._session.run(
                        ["y"],
                        {
                            "x": x,
                            "x_length": x_length,
                            "noise_scale": noise_scale_t,
                            "length_scale": length_scale_t,
                            "noise_scale_w": noise_scale_w_t,
                            "sid": sid_t,
                            "emotion_id": emo_t,
                        },
                    )
                    wav = np.asarray(outputs[0], dtype=np.float32).squeeze()
                    if wav.ndim == 0 or wav.size < 64:
                        continue
                    wav = self._polish_waveform(wav, self._sample_rate)
                    audio_segments.append(wav)
                    if idx < len(normalized_clauses) - 1:
                        audio_segments.append(
                            np.zeros(int(self._sample_rate * pause_s), dtype=np.float32)
                        )
            except MemoryError as exc:
                self.unload()
                raise TTSServiceError(
                    "Out of memory during Rasa-13 Tamil TTS synthesis. Enable Low-Memory Mode."
                ) from exc
            except Exception as exc:
                raise TTSServiceError(f"Rasa-13 ONNX inference failed: {exc}") from exc
            finally:
                if should_unload:
                    self.unload()

            if not audio_segments:
                raise TTSServiceError("Rasa-13 TTS produced empty audio output.")

            edge_pad = np.zeros(int(self._sample_rate * 0.06), dtype=np.float32)
            full_waveform = np.concatenate([edge_pad, *audio_segments, edge_pad]).astype(np.float32)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            joined_norm = " ".join(c for c, _ in normalized_clauses)
            return full_waveform, self._sample_rate, round(elapsed_ms, 2), joined_norm

    def synthesize_wav(
        self,
        text: str,
        *,
        unload_after: Optional[bool] = None,
        speaker_id: Optional[int] = None,
        emotion_id: Optional[int] = None,
        length_scale: Optional[float] = None,
    ) -> TTSResult:
        sid_val = self.settings.tts_speaker_id if speaker_id is None else int(speaker_id)
        emo_val = self.settings.tts_emotion_id if emotion_id is None else int(emotion_id)
        waveform, sr, gen_ms, normalized = self.synthesize_waveform(
            text,
            unload_after=unload_after,
            speaker_id=sid_val,
            emotion_id=emo_val,
            length_scale=length_scale,
        )
        wav_bytes = encode_wav_bytes(waveform, sample_rate=sr)
        duration_s = round(float(waveform.shape[0]) / float(sr), 3)
        return TTSResult(
            wav_bytes=wav_bytes,
            sample_rate=sr,
            duration_s=duration_s,
            generation_ms=gen_ms,
            normalized_text=normalized,
            speaker_id=sid_val,
            emotion_id=emo_val,
        )


# Backwards-compatible alias for tests/imports
MmsTamilTTSService = RasaTamilTTSService

_tts_instance: Optional[RasaTamilTTSService] = None


def get_tts_service() -> RasaTamilTTSService:
    global _tts_instance
    if _tts_instance is None:
        _tts_instance = RasaTamilTTSService()
    return _tts_instance
