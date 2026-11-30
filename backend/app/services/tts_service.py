"""Text-to-Speech service using prasadvittaldev/pocket-tts-tamil-onnx-int4.

Verified ONNX architecture (prasadvittaldev/pocket-tts-tamil-onnx-int4 @ 30a1f0d5953eed95111c867f807f4851f27f2ef0):
  - text_conditioner.onnx   : float32 SentencePiece token IDs [1, seq_len] -> [1, seq_len, 1024]
  - mimi_encoder_int8.onnx  : encodes reference voice WAV (sample_geetha.wav) -> [1, voice_len, 1024]
                              (run once on load to precompute the voice KV-cache prefix, then released)
  - flow_lm_main_int4.onnx  : 6-layer INT4 MatMulNBits FlowLM transformer with 18 KV-cache state tensors
  - flow_lm_flow_int8.onnx  : INT8 Lagrangian Self-Distillation (LSD) flow head (c, s, t, x -> flow_dir)
  - mimi_decoder_int8.onnx  : stateful INT8 Mimi neural codec decoder (latent [1, 1, 32] -> 1920 samples @ 24 kHz)
  - tokenizer.model         : 4,000-piece Tamil SentencePiece model (supports Tamil Unicode + '.')
"""

from __future__ import annotations

import gc
import json
import logging
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import sentencepiece as spm
import soundfile as sf
from scipy.signal import resample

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

POCKET_VOICE_PRESETS: Dict[int, str] = {
    0: "Geetha — Tamil Female (Pocket TTS INT4)",
}

POCKET_QUALITY_PRESETS: Dict[int, str] = {
    1: "Fast (1 LSD step)",
    2: "Balanced (2 LSD steps — Default)",
    4: "High Quality (4 LSD steps)",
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
    """Raised when prasadvittaldev/pocket-tts-tamil-onnx-int4 cannot load or synthesize speech."""


def _init_manifest_states(manifest: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Allocate initial ONNX state tensors according to bundle.json manifest."""
    dtype_map = {
        "float32": np.float32,
        "int64": np.int64,
        "bool": np.bool_,
    }
    states: Dict[str, np.ndarray] = {}
    for item in manifest:
        dt = dtype_map[item["dtype"]]
        shape = tuple(int(d) for d in item["shape"])
        fill = item.get("fill", "zeros")
        if fill == "nan":
            arr = np.full(shape, np.nan, dtype=dt)
        elif fill == "ones":
            arr = np.ones(shape, dtype=dt)
        else:
            arr = np.zeros(shape, dtype=dt)
        states[item["input_name"]] = arr
    return states


class PocketTamilTTSService:
    """Local ONNX Runtime Pocket TTS Tamil INT4 synthesizer (24 kHz Tamil female Geetha voice)."""

    MODEL_ID = "pocket_tts"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_manager = model_manager or get_model_manager()
        self._lock = threading.RLock()

        self._bundle: Optional[Dict[str, Any]] = None
        self._sp: Optional[spm.SentencePieceProcessor] = None
        self._text_sess: Optional[ort.InferenceSession] = None
        self._lm_main_sess: Optional[ort.InferenceSession] = None
        self._lm_flow_sess: Optional[ort.InferenceSession] = None
        self._mimi_dec_sess: Optional[ort.InferenceSession] = None
        self._voice_lm_state: Optional[Dict[str, np.ndarray]] = None
        self._sample_rate: int = 24000
        self._latent_dim: int = 32
        self._cond_dim: int = 1024

    @property
    def is_loaded(self) -> bool:
        return (
            self._lm_main_sess is not None
            and self._lm_flow_sess is not None
            and self._mimi_dec_sess is not None
            and self._voice_lm_state is not None
        )

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _build_session_options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        threads = 2 if self.settings.low_memory_mode else self.settings.ort_num_threads
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_mem_pattern = not self.settings.low_memory_mode
        opts.enable_cpu_mem_arena = not self.settings.low_memory_mode
        return opts

    def _precompute_voice_state(self, model_dir: Path, sess_options: ort.SessionOptions) -> Dict[str, np.ndarray]:
        """Encode reference voice WAV once and precompute the FlowLM KV-cache prefix."""
        assert self._bundle is not None and self._lm_main_sess is not None

        voice_file = model_dir / self.settings.tts_voice_prompt
        if not voice_file.is_file():
            voice_file = model_dir / "sample_geetha.wav"
        ref_wav, ref_sr = sf.read(str(voice_file), dtype="float32")
        if ref_wav.ndim > 1:
            ref_wav = ref_wav.mean(axis=1)
        if ref_sr != self._sample_rate:
            target_len = max(1, int(round(ref_wav.size * self._sample_rate / float(ref_sr))))
            ref_wav = resample(ref_wav, target_len).astype(np.float32)

        # Trim dead leading/trailing silence from reference WAV (~1s saved in KV-cache & avoids cloning dead air)
        nz = np.where(np.abs(ref_wav) > 0.01)[0]
        if nz.size > 1600:
            pad = int(self._sample_rate * 0.04)
            start = max(0, int(nz[0]) - pad)
            end = min(ref_wav.size, int(nz[-1]) + pad)
            ref_wav = ref_wav[start:end]

        mimi_enc = ort.InferenceSession(
            str(model_dir / "mimi_encoder_int8.onnx"),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        try:
            ref_in = np.ascontiguousarray(ref_wav[np.newaxis, np.newaxis, :], dtype=np.float32)
            voice_latents = mimi_enc.run(None, {"audio": ref_in})[0].astype(np.float32)
        finally:
            del mimi_enc

        if self._bundle.get("insert_bos_before_voice", True):
            bos_path = model_dir / self._bundle.get("bos_before_voice_file", "bos_before_voice.npy")
            bos_vec = np.load(str(bos_path)).astype(np.float32)
            voice_cond = np.concatenate([bos_vec, voice_latents], axis=1)
        else:
            voice_cond = voice_latents

        lm_manifest = self._bundle["flow_lm_state_manifest"]
        init_state = _init_manifest_states(lm_manifest)
        empty_seq = np.zeros((1, 0, self._latent_dim), dtype=np.float32)
        res = self._lm_main_sess.run(
            None,
            {
                "sequence": empty_seq,
                "text_embeddings": np.ascontiguousarray(voice_cond, dtype=np.float32),
                **init_state,
            },
        )
        return {f"state_{i}": res[2 + i] for i in range(len(lm_manifest))}

    def load(self, download_if_missing: bool = True) -> None:
        with self._lock:
            if self.is_loaded:
                return

            ok, missing, _ = self.model_manager.verify_files(self.MODEL_ID)
            if not ok:
                if download_if_missing:
                    self.model_manager.ensure_downloaded(self.MODEL_ID)
                else:
                    raise TTSServiceError(
                        f"Pocket TTS Tamil ONNX files missing: {missing}. Download the model first."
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
                bundle = json.loads((model_dir / "bundle.json").read_text(encoding="utf-8"))
                self._bundle = bundle
                self._sample_rate = int(bundle.get("sample_rate", self.settings.tts_sample_rate))
                self._latent_dim = int(bundle.get("latent_dim", 32))
                self._cond_dim = int(bundle.get("conditioning_dim", 1024))

                tok_path = model_dir / bundle.get("tokenizer_file", "tokenizer.model")
                self._sp = spm.SentencePieceProcessor(model_file=str(tok_path))

                opts = self._build_session_options()
                self._text_sess = ort.InferenceSession(
                    str(model_dir / "text_conditioner.onnx"),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._lm_main_sess = ort.InferenceSession(
                    str(model_dir / "flow_lm_main_int4.onnx"),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._lm_flow_sess = ort.InferenceSession(
                    str(model_dir / "flow_lm_flow_int8.onnx"),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._mimi_dec_sess = ort.InferenceSession(
                    str(model_dir / "mimi_decoder_int8.onnx"),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )

                self._voice_lm_state = self._precompute_voice_state(model_dir, opts)
                gc.collect()

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                voice_steps = int(self._voice_lm_state["state_2"].reshape(-1)[0])
                logger.info(
                    "Loaded prasadvittaldev/pocket-tts-tamil-onnx-int4 in %.1f ms (sr=%d, vocab=%d, voice_steps=%d)",
                    elapsed_ms,
                    self._sample_rate,
                    self._sp.vocab_size(),
                    voice_steps,
                )
                self.model_manager.set_runtime_state(
                    self.MODEL_ID,
                    status=ModelStatus.READY,
                    loaded_in_memory=True,
                    error=None,
                    extra={
                        "sample_rate": self._sample_rate,
                        "vocab_size": self._sp.vocab_size(),
                        "voice_prompt": self.settings.tts_voice_prompt,
                        "voice_cache_steps": voice_steps,
                        "lsd_steps": self.settings.tts_lsd_steps,
                        "load_time_ms": round(elapsed_ms, 2),
                        "execution_provider": "CPUExecutionProvider",
                    },
                )
            except MemoryError as exc:
                self._clear_sessions()
                msg = "Out of memory while loading Pocket TTS Tamil INT4 ONNX model."
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise TTSServiceError(msg) from exc
            except Exception as exc:
                self._clear_sessions()
                msg = f"Failed to load prasadvittaldev/pocket-tts-tamil-onnx-int4: {exc}"
                logger.exception(msg)
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise TTSServiceError(msg) from exc

    def _clear_sessions(self) -> None:
        self._text_sess = None
        self._lm_main_sess = None
        self._lm_flow_sess = None
        self._mimi_dec_sess = None
        self._voice_lm_state = None
        self._sp = None
        self._bundle = None

    def unload(self) -> None:
        with self._lock:
            if self.is_loaded or self._lm_main_sess is not None:
                self._clear_sessions()
                gc.collect()
                logger.info("Unloaded Pocket TTS Tamil INT4 ONNX model from memory.")
            ok, _, _ = self.model_manager.verify_files(self.MODEL_ID)
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.NOT_DOWNLOADED if not ok else ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

    def normalize_clause(self, text: str) -> str:
        """Prepare Tamil text strictly for Pocket TTS Tamil tokenizer (Tamil Unicode + '.' only, zero <unk>/comma artifacts)."""
        if not text:
            return ""
        s = unicodedata.normalize("NFC", text)
        # Expand percentages, times, numbers (including 10-digit Tanglish phone numbers)
        s = re.sub(r"(\d+)\s*%", lambda m: f"{number_to_tamil(int(m.group(1)))} சதவீதம்", s)
        s = re.sub(
            r"\b(\d{1,2}):(\d{2})\b",
            lambda m: f"{number_to_tamil(int(m.group(1)))} மணி {number_to_tamil(int(m.group(2)))} நிமிடம்",
            s,
        )
        s = re.sub(r"\b\d+(?:\.\d+)?\b", _replace_number_match, s)
        # Transliterate any stray English/Tanglish letters into phonetic Tamil script
        s = re.sub(r"[A-Za-z]+(?:-[A-Za-z]+)*", _replace_latin_match, s)

        # Pocket TTS Tamil's tokenizer maps '?'/'!' to <unk> and pronounces ',' with an artifact.
        # Map terminal sentence endings to '.' and replace commas/secondary marks with spaces
        # (natural breath pauses are inserted cleanly between clauses via silence padding).
        s = re.sub(r"[?!।]+|\.{2,}|…+", ".", s)
        s = re.sub(r"[,;:—–()\[\]{}\"'“”‘’/\\|\-]+", " ", s)
        # Keep only Tamil Unicode characters, spaces, and periods
        s = "".join(ch for ch in s if ("\u0B80" <= ch <= "\u0BFF") or ch in (" ", "."))
        s = re.sub(r"\.+", ".", s)
        s = re.sub(r"\s*\.\s*", ". ", s)
        s = re.sub(r"\s+", " ", s).strip().lstrip(". ")
        if not re.search(r"[\u0B80-\u0BFF]", s):
            return ""
        # Ensure clean trailing period so Pocket TTS FlowLM triggers EOS crisply
        if not s.endswith("."):
            s = s + "."
        return s

    @staticmethod
    def _compress_internal_pauses(
        wav: np.ndarray,
        sample_rate: int,
        *,
        max_pause_s: float = 0.16,
        keep_pause_s: float = 0.12,
        rms_thresh: float = 0.008,
    ) -> np.ndarray:
        """Shorten long internal dead-air pauses (>160ms) into natural ~120ms human breaths with smooth crossfades."""
        win = max(1, int(sample_rate * 0.015))  # 15 ms analysis frame
        n_frames = wav.size // win
        if n_frames < 8:
            return wav

        rms = np.sqrt(np.mean(np.square(wav[: n_frames * win].reshape(n_frames, win)), axis=1))
        is_sil = rms < rms_thresh
        max_sil_frames = max(2, int(round(max_pause_s / 0.015)))
        keep_samples = int(sample_rate * keep_pause_s)
        xfade = min(int(sample_rate * 0.012), keep_samples // 2)

        pieces: List[np.ndarray] = []
        pos = 0
        i = 0
        while i < n_frames:
            if not is_sil[i]:
                i += 1
                continue
            j = i
            while j < n_frames and is_sil[j]:
                j += 1
            # Only compress internal pauses; leading/trailing edges are already trimmed
            if i > 0 and j < n_frames and (j - i) > max_sil_frames:
                sil_start = i * win
                sil_end = j * win
                half_keep = keep_samples // 2
                left_end = min(sil_end, sil_start + half_keep)
                right_start = max(left_end, sil_end - (keep_samples - half_keep))
                pieces.append(wav[pos:left_end])
                if xfade > 2 and pieces[-1].size >= xfade and (wav.size - right_start) >= xfade:
                    t = np.linspace(0.0, np.pi, xfade, dtype=np.float32)
                    fade_out = 0.5 * (1.0 + np.cos(t))
                    fade_in = 1.0 - fade_out
                    prev = pieces[-1].copy()
                    prev[-xfade:] = prev[-xfade:] * fade_out + wav[right_start : right_start + xfade] * fade_in
                    pieces[-1] = prev
                    pos = right_start + xfade
                else:
                    pos = right_start
            i = j

        if not pieces:
            return wav
        if pos < wav.size:
            pieces.append(wav[pos:])
        return np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)

    @staticmethod
    def _polish_waveform(wav: np.ndarray, sample_rate: int) -> np.ndarray:
        """Trim dead silence, remove DC, normalize voice loudness, compress awkward pauses, and apply 12ms fades."""
        w = np.asarray(wav, dtype=np.float32)
        if w.size < 64:
            return w
        w = w - float(np.mean(w))

        # Trim excessive leading/trailing dead silence from Pocket TTS frames so speech flows continuously
        nz = np.where(np.abs(w) > 0.008)[0]
        if nz.size > 256:
            pad_lead = int(sample_rate * 0.012)
            pad_trail = int(sample_rate * 0.025)
            start = max(0, int(nz[0]) - pad_lead)
            end = min(w.size, int(nz[-1]) + pad_trail)
            w = w[start:end]

        active = w[np.abs(w) > 0.005]
        rms = float(np.sqrt(np.mean(np.square(active if active.size > 64 else w))))
        if rms > 1e-4:
            gain = min(9.0, 0.26 / rms)
            w = w * gain

        # Smoothly compress any >160ms dead-air gaps inside Pocket TTS output into natural ~120ms breaths
        w = PocketTamilTTSService._compress_internal_pauses(w, sample_rate)

        thresh = 0.72
        ceiling = 0.96
        abs_w = np.abs(w)
        over = abs_w > thresh
        if np.any(over):
            w = w.copy()
            w[over] = np.sign(w[over]) * (
                thresh + (ceiling - thresh) * np.tanh((abs_w[over] - thresh) / (ceiling - thresh))
            )

        fade_len = min(int(sample_rate * 0.012), w.size // 4)
        if fade_len > 4:
            t = np.linspace(0.0, np.pi, fade_len, dtype=np.float32)
            fade_in = 0.5 * (1.0 - np.cos(t))
            w[:fade_len] *= fade_in
            w[-fade_len:] *= fade_in[::-1]
        return np.ascontiguousarray(w, dtype=np.float32)

    def _synthesize_single_clause(
        self,
        normalized_clause: str,
        *,
        lsd_steps: int,
        temperature: float,
    ) -> np.ndarray:
        assert (
            self._sp is not None
            and self._bundle is not None
            and self._text_sess is not None
            and self._lm_main_sess is not None
            and self._lm_flow_sess is not None
            and self._mimi_dec_sess is not None
            and self._voice_lm_state is not None
        )

        token_ids = [tid for tid in self._sp.encode(normalized_clause) if tid != 0]
        if not token_ids:
            return np.zeros(0, dtype=np.float32)

        text_embs = self._text_sess.run(
            None,
            {"token_ids": np.array([token_ids], dtype=np.int64)},
        )[0].astype(np.float32)

        lm_manifest = self._bundle["flow_lm_state_manifest"]
        cur_state = {k: v.copy() for k, v in self._voice_lm_state.items()}
        empty_seq = np.zeros((1, 0, self._latent_dim), dtype=np.float32)

        res = self._lm_main_sess.run(
            None,
            {"sequence": empty_seq, "text_embeddings": text_embs, **cur_state},
        )
        cur_state = {f"state_{i}": res[2 + i] for i in range(len(lm_manifest))}

        empty_text = np.zeros((1, 0, self._cond_dim), dtype=np.float32)
        curr_latent = np.full((1, 1, self._latent_dim), np.nan, dtype=np.float32)

        # Deterministic per-utterance seed avoids erratic noise spikes while keeping natural speech
        seed = abs(hash(normalized_clause)) % (2**31 - 1)
        rng = np.random.default_rng(seed)

        # Dynamic upper bound (~4.5 frames per SP token + safety buffer, max 220 frames = 17.6s)
        max_frames = min(220, max(28, int(len(token_ids) * 5.0) + 24))
        eos_threshold = float(self.settings.tts_eos_threshold)
        frames_after_eos = 1
        eos_step: Optional[int] = None
        sqrt_temp = float(np.sqrt(max(0.05, temperature)))
        dt = 1.0 / float(lsd_steps)

        gen_latents: List[np.ndarray] = []
        for step in range(max_frames):
            res = self._lm_main_sess.run(
                None,
                {"sequence": curr_latent, "text_embeddings": empty_text, **cur_state},
            )
            cond = res[0]
            eos_logit = float(res[1].reshape(-1)[0])
            cur_state = {f"state_{i}": res[2 + i] for i in range(len(lm_manifest))}

            if eos_step is None and eos_logit > eos_threshold:
                eos_step = step
            if eos_step is not None and step >= eos_step + frames_after_eos:
                break

            x = (rng.standard_normal((1, self._latent_dim)) * sqrt_temp).astype(np.float32)
            for j in range(lsd_steps):
                s_val = np.array([[j * dt]], dtype=np.float32)
                t_val = np.array([[(j + 1) * dt]], dtype=np.float32)
                flow_dir = self._lm_flow_sess.run(
                    None,
                    {"c": cond, "s": s_val, "t": t_val, "x": x},
                )[0]
                x = x + flow_dir * dt

            curr_latent = x.reshape(1, 1, self._latent_dim)
            gen_latents.append(curr_latent)

        if not gen_latents:
            return np.zeros(0, dtype=np.float32)

        # Stateful frame-by-frame Mimi decoding preserves crisp word onsets and avoids batch drift
        mimi_manifest = self._bundle["mimi_state_manifest"]
        mimi_state = _init_manifest_states(mimi_manifest)
        audio_chunks: List[np.ndarray] = []
        for lat in gen_latents:
            dres = self._mimi_dec_sess.run(None, {"latent": lat, **mimi_state})
            audio_chunks.append(np.asarray(dres[0], dtype=np.float32).reshape(-1))
            mimi_state = {f"state_{i}": dres[1 + i] for i in range(len(mimi_manifest))}

        return np.concatenate(audio_chunks).astype(np.float32)

    def synthesize_waveform(
        self,
        text: str,
        *,
        unload_after: Optional[bool] = None,
        speaker_id: Optional[int] = None,
        emotion_id: Optional[int] = None,
        length_scale: Optional[float] = None,
        is_continuation: bool = False,
    ) -> Tuple[np.ndarray, int, float, str]:
        """Generate 24 kHz float32 Tamil female speech waveform using Pocket TTS INT4 ONNX."""
        if not text or not text.strip():
            raise TTSServiceError("Cannot synthesize empty text.")

        should_unload = self.settings.low_memory_mode if unload_after is None else unload_after
        # emotion_id can optionally select LSD quality steps (1, 2, or 4) if passed from UI
        lsd_steps = (
            int(emotion_id)
            if emotion_id in (1, 2, 4)
            else int(self.settings.tts_lsd_steps)
        )
        temperature = float(self.settings.tts_temperature)
        _ = speaker_id  # Single Geetha Tamil female voice in this checkpoint

        with self._lock:
            if not self.is_loaded:
                self.load(download_if_missing=True)

            # Synthesize 1-2 short sentences (<= 220 chars) in a single continuous FlowLM pass so
            # speech flows naturally like a human without artificial inter-sentence silence gaps.
            stripped_input = text.strip()
            if len(stripped_input) <= 220:
                norm_full = self.normalize_clause(stripped_input)
                normalized_clauses: List[Tuple[str, float]] = [(norm_full, 0.0)] if norm_full else []
            else:
                raw_clauses = split_into_prosody_clauses(stripped_input, max_chars=200)
                normalized_clauses = []
                for clause, pause_s in raw_clauses:
                    norm = self.normalize_clause(clause)
                    if norm:
                        # Keep inter-clause breath crisp (<= 130ms) so multi-sentence speech never stalls
                        normalized_clauses.append((norm, min(pause_s, 0.13)))

            if not normalized_clauses:
                raise TTSServiceError(
                    "Input text contains no synthesizable Tamil characters after normalization."
                )

            t0 = time.perf_counter()
            audio_segments: List[np.ndarray] = []
            try:
                for idx, (clause_text, pause_s) in enumerate(normalized_clauses):
                    wav = self._synthesize_single_clause(
                        clause_text,
                        lsd_steps=lsd_steps,
                        temperature=temperature,
                    )
                    if wav.size < 64:
                        continue
                    wav = self._polish_waveform(wav, self._sample_rate)
                    audio_segments.append(wav)
                    if idx < len(normalized_clauses) - 1 and pause_s > 0:
                        audio_segments.append(
                            np.zeros(int(self._sample_rate * pause_s), dtype=np.float32)
                        )
            except MemoryError as exc:
                self.unload()
                raise TTSServiceError(
                    "Out of memory during Pocket TTS Tamil synthesis. Enable Low-Memory Mode."
                ) from exc
            except Exception as exc:
                raise TTSServiceError(f"Pocket TTS ONNX inference failed: {exc}") from exc
            finally:
                if should_unload:
                    self.unload()

            if not audio_segments:
                raise TTSServiceError("Pocket TTS produced empty audio output.")

            lead_pause_s = 0.006 if is_continuation else 0.01
            lead_pad = np.zeros(int(self._sample_rate * lead_pause_s), dtype=np.float32)
            if stripped_input.endswith((".", "?", "!", "।")):
                trail_pause_s = 0.08
            elif stripped_input.endswith(","):
                trail_pause_s = 0.05
            else:
                trail_pause_s = 0.01
            trail_pad = np.zeros(int(self._sample_rate * trail_pause_s), dtype=np.float32)
            full_waveform = np.concatenate([lead_pad, *audio_segments, trail_pad]).astype(np.float32)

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
        is_continuation: bool = False,
    ) -> TTSResult:
        sid_val = self.settings.tts_speaker_id if speaker_id is None else int(speaker_id)
        emo_val = (
            int(emotion_id)
            if emotion_id in (1, 2, 4)
            else int(self.settings.tts_lsd_steps)
        )
        waveform, sr, gen_ms, normalized = self.synthesize_waveform(
            text,
            unload_after=unload_after,
            speaker_id=sid_val,
            emotion_id=emo_val,
            length_scale=length_scale,
            is_continuation=is_continuation,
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


# Backwards-compatible aliases for tests & imports
RasaTamilTTSService = PocketTamilTTSService
MmsTamilTTSService = PocketTamilTTSService
RASA_SPEAKER_PRESETS = POCKET_VOICE_PRESETS
RASA_EMOTION_PRESETS = POCKET_QUALITY_PRESETS

_tts_instance: Optional[PocketTamilTTSService] = None


def get_tts_service() -> PocketTamilTTSService:
    global _tts_instance
    if _tts_instance is None:
        _tts_instance = PocketTamilTTSService()
    return _tts_instance
