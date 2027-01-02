"""Speech-to-Text service using TelegramMessenger/TinyASR (INT4 Zapformer).

Lightweight (~38.7 MB) on-device multilingual ASR supporting Tamil & Tamil-English
code-switching (Tanglish) with punctuation, word timestamps, and BPE context biasing
for wake words and domain terms — zero PyTorch / NeMo dependency:
  - Primary runtime: Wasmtime SIMD128 / Relaxed-SIMD executing official `tinyasr-relaxed.wasm`
    (auto-downloaded to `./runtime/tinyasr/`, falls back to `tinyasr.wasm` on older CPUs).
  - Optional native runtime: `./runtime/tinyasr/libtinyasr.so` via `ctypes` if compiled locally.
  - Model weights: `models/ta-te-kn-ml.tzf.gz` + `models/silero_vad.onnx.gz` from
    `TelegramMessenger/TinyASR` cached in `./models_cache/tinyasr/`.
"""

from __future__ import annotations

import ctypes
import gc
import gzip
import json
import logging
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import Settings, get_settings, reload_env_settings
from app.models.manager import ModelManager, get_model_manager
from app.models.registry import ModelStatus
from app.services.tamil_normalizer import convert_spoken_tamil_numbers_to_digits, detect_spoken_phone_language

logger = logging.getLogger(__name__)

_SR = 16000
_TINYASR_WASM_BASE_URL = "https://raw.githubusercontent.com/dkaraush/tinyasr/main/web"
_DEFAULT_CONTEXT_TITLE = "ஹிரண்யகசிபு, இரண்யகசிபு, கசிபு, Hiranyakashipu, Kashipu"
_DEFAULT_CONTEXT_DESC = (
    "sick leave, planned leave, email, draft, unread, inbox, manager, subject, body, "
    "gmail, dot com, CPU, RAM, disk, usage, utilization, standby, Ragul, "
    "WhatsApp, Telegram, appointment, hospital, Rahul"
)


@dataclass
class STTResult:
    text: str
    recognition_ms: float
    audio_duration_s: float
    quantization: str
    words: List[Tuple[str, float, float]] = field(default_factory=list)
    spoken_number_lang: Optional[str] = None
    raw_text: str = ""


@dataclass
class SpeechClarityResult:
    is_clear: bool
    reason: str
    active_rms: float
    noise_rms: float
    snr_db: float


# Tamil combining vowel signs / pulli (don't count as standalone base letters)
_TAMIL_COMBINING = frozenset(chr(c) for c in range(0x0BBE, 0x0BCE)) | {"\u0BD7", "\u0B82"}


def assess_speech_clarity(
    waveform_16k: np.ndarray,
    transcript: str,
    sample_rate: int = 16000,
) -> SpeechClarityResult:
    """Detect whether captured speech is clear near-field user input vs. distant/noisy chatter.

    Allows valid short Tamil/English replies (e.g. 'ஆம்', 'ஆமா', 'சரி', 'இல்ல', 'ok', 'yes', '25', '8')
    while rejecting empty transcripts, faint/distant background voices, low-SNR room chatter,
    and single-character noise fragments.
    """
    w = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)
    duration_s = float(w.size) / float(max(1, sample_rate))

    frame_len = max(1, int(sample_rate * 0.02))  # 20 ms frames
    n_frames = w.size // frame_len
    if n_frames >= 4:
        frames = w[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
        sorted_rms = np.sort(frame_rms)
        q = max(1, n_frames // 4)
        noise_rms = float(np.mean(sorted_rms[:q]))
        active_rms = float(np.mean(sorted_rms[-q:]))
    elif w.size > 0:
        active_rms = float(np.sqrt(np.mean(np.square(w))))
        noise_rms = active_rms * 0.5
    else:
        active_rms = 0.0
        noise_rms = 0.0

    snr_db = float(20.0 * np.log10((active_rms + 1e-6) / (noise_rms + 1e-6)))
    cleaned = (transcript or "").strip()

    if not cleaned:
        return SpeechClarityResult(False, "empty_transcript", round(active_rms, 4), round(noise_rms, 4), round(snr_db, 1))

    if active_rms < 0.014:
        return SpeechClarityResult(False, "too_quiet", round(active_rms, 4), round(noise_rms, 4), round(snr_db, 1))

    if snr_db < 4.5 and active_rms < 0.032:
        return SpeechClarityResult(False, "noisy_background", round(active_rms, 4), round(noise_rms, 4), round(snr_db, 1))

    has_digit = any(ch.isdigit() for ch in cleaned)
    base_letters = [
        ch
        for ch in cleaned
        if (("\u0B80" <= ch <= "\u0BFF" and ch not in _TAMIL_COMBINING) or ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    ]

    if not has_digit and len(base_letters) < 2:
        return SpeechClarityResult(False, "garbled_fragment", round(active_rms, 4), round(noise_rms, 4), round(snr_db, 1))

    if not has_digit and duration_s >= 1.8 and len(base_letters) <= 2:
        return SpeechClarityResult(False, "muffled_speech", round(active_rms, 4), round(noise_rms, 4), round(snr_db, 1))

    return SpeechClarityResult(True, "ok", round(active_rms, 4), round(noise_rms, 4), round(snr_db, 1))


class STTServiceError(RuntimeError):
    """Raised when TelegramMessenger/TinyASR fails to load or transcribe."""


_STT_TECH_CORRECTIONS: List[Tuple[re.Pattern[str], str]] = [
    # Common Tanglish tech/command slips observed in live Tamil voice logs (TinyASR & Parakeet)
    (re.compile(r"\bcp\s+(?:utili[sz]\w*)\b", re.IGNORECASE), "CPU utilization"),
    (re.compile(r"\bcp\s+usage\b", re.IGNORECASE), "CPU usage"),
    (re.compile(r"\butr?ili[sz]e\s+sன்னு", re.IGNORECASE), "utilization"),
    (re.compile(r"\butrili[sz]ation\b", re.IGNORECASE), "utilization"),
    # "system current utilisation / status" misheard as "sister current utilisation / status"
    (
        re.compile(
            r"\bsister\b(?=\s+(?:current\s+)?(?:utili[sz]\w*|usage|status|metrics|cpu|ram|disk|load|memory)\b)",
            re.IGNORECASE,
        ),
        "system",
    ),
    # "இன்னைக்கு என்ன தேதி?" (date) misheard as "இன்னைக்கு என்ன baby?"
    (re.compile(r"(இன்னைக்கு|இன்னிக்கு|இன்றைய)\s+என்ன\s+baby\b", re.IGNORECASE), r"\1 என்ன தேதி"),
    # "mail draft பண்ணி குடு" misheard as "mail drop/wrap/wrestle பண்ணி கூட"
    (re.compile(r"(?:இமையில்|ஈமெயில்)"), "email"),
    (re.compile(r"\b(e?mails?|மெயில்|இமெயில்)\s+(?:drop|wrap|wrestle|raft|graph)\b", re.IGNORECASE), r"\1 draft"),
    (re.compile(r"\bdraft\s+பண்ணி\s+கூட\b", re.IGNORECASE), "draft பண்ணி குடு"),
    (re.compile(r"\bready\s+பண்ணி\s+வயி\b", re.IGNORECASE), "ready பண்ணி வை"),
    # Tamil phonetic spellings of "sick leave" & "request" (prevents 2B LLM misreading as "cycling")
    (re.compile(r"(?:சிக்\s*லீவுக்காக|சிக்லீவுக்காக|சிக்கிவுக்காக|சிக்கலிட்(?:டுக்காக|ுக்காக))"), "sick leave-க்காக"),
    (re.compile(r"(?:சிக்\s*லீவுக்கு|சிக்லீவுக்கு|சிக்கிவுக்கு|சிக்கலிட்(?:டுக்கு|ுக்கு))"), "sick leave-க்கு"),
    (re.compile(r"(?:சிக்\s*லீவ்|சிக்லீவ்|சிக்\s*லீவு|சிக்லீவு|சிக்கலிட்)"), "sick leave"),
    (re.compile(r"ரெக்வெஸ்ட்க்காக"), "request-க்காக"),
    (re.compile(r"ரெக்வெஸ்ட்டுக்கு"), "request-க்கு"),
    (re.compile(r"ரெக்வெஸ்ட்"), "request"),
    (re.compile(r"\bmanager-த்து\b", re.IGNORECASE), "manager-க்கு"),
    (re.compile(r"\bfold(?=-?(?:ல|அ|ஐ|க்கு|கு|உள்ள|இல்|உடைய|ஓட))\b", re.IGNORECASE), "folder"),
    (re.compile(r"\bls\s+pci\b", re.IGNORECASE), "lspci"),
    (
        re.compile(
            r"(?:ஹே\s*கரன்\s*இயக்க\s*சி(?:பூ|பு|போ))",
            re.IGNORECASE,
        ),
        "ஹே இரண்யகசிபு",
    ),
    (
        re.compile(
            r"(?:ஐக்?(?:க|கா)(?:சி|ஷி|ஸி)(?:ப்)?(?:பூ|போ|பு))",
            re.IGNORECASE,
        ),
        "ஹாய் கசிபு",
    ),
    (
        re.compile(
            r"(?:ஹிரண்ய\s*கசி[ப்]?(?:பூ|போ|பு)|இரண்ய\s+கசி[ப்]?(?:பூ|போ|பு)|இரண்யத\s*CPU|கிருநீ\s*கசி[ப்]?(?:பூ|போ|பு)|கிருணி\s*கசி[ப்]?(?:பூ|போ|பு)|கிரண்ய\s*கசி[ப்]?(?:பூ|போ|பு)|ஆயிரக்கசிகு|திருநிய\s*கசி[ப்ம]?(?:பூ|போ|பு)|இறைய\s*கசிவு)",
            re.IGNORECASE,
        ),
        "இரண்யகசிபு",
    ),
    (
        re.compile(r"(?:க|கா)(?:சி|ஷி|ஸி)(?:ப்|ம்)?(?:பூ|போ|பு|மோ)(?![\u0B80-\u0BFF])", re.IGNORECASE),
        "கசிபு",
    ),
    (re.compile(r"\bhe\s+(kashipu|hiranyakashipu)\b", re.IGNORECASE), r"Hey \1"),
    (re.compile(r"\bstand[\s\-]*by\s*லயரு\b", re.IGNORECASE), "standby-ல இரு"),
]


def normalize_stt_tech_terms(text: str) -> str:
    """Fix unambiguous Tanglish tech/command/wake slips without altering normal speech."""
    s = (text or "").strip()
    if not s:
        return s
    # Strip occasional trailing stray apostrophe emitted by TinyASR after punctuation (e.g. "முடியுமா.'")
    s = re.sub(r"([.?!])'+$", r"\1", s)
    for pat, repl in _STT_TECH_CORRECTIONS:
        s = pat.sub(repl, s)
    return s.strip()


def _words_json_to_text_and_tuples(raw_chunks: List[str]) -> Tuple[str, List[Tuple[str, float, float]]]:
    """Reassemble TinyASR JSON word arrays into clean text and `(word, start_s, end_s)` tuples."""
    parts: List[str] = []
    tuples: List[Tuple[str, float, float]] = []
    for chunk_str in raw_chunks:
        if not chunk_str:
            continue
        try:
            items = json.loads(chunk_str)
        except Exception:
            continue
        if not isinstance(items, list):
            continue
        for w in items:
            if not isinstance(w, dict):
                continue
            tok = str(w.get("text") or "")
            if not tok:
                continue
            join_prev = bool(w.get("join", False))
            if parts and not join_prev:
                parts.append(" ")
            parts.append(tok)
            if tok.strip():
                tuples.append(
                    (
                        tok.strip(),
                        round(float(w.get("start", 0.0)), 2),
                        round(float(w.get("end", 0.0)), 2),
                    )
                )
    text = "".join(parts).strip()
    text = re.sub(r"([.?!])'+$", r"\1", text)
    return text, tuples


class _TinyASRWasmBackend:
    """Runs TelegramMessenger/TinyASR via Wasmtime SIMD128 / Relaxed-SIMD JIT."""

    def __init__(self, wasm_path: Path, *, relaxed_simd: bool = True) -> None:
        import wasmtime

        cfg = wasmtime.Config()
        cfg.wasm_simd = True
        cfg.wasm_relaxed_simd = relaxed_simd
        self._engine = wasmtime.Engine(cfg)
        self._module = wasmtime.Module.from_file(self._engine, str(wasm_path))
        self._store = wasmtime.Store(self._engine)
        linker = wasmtime.Linker(self._engine)
        linker.define_func(
            "env",
            "now",
            wasmtime.FuncType([], [wasmtime.ValType.f64()]),
            lambda: time.perf_counter(),
        )
        self._instance = linker.instantiate(self._store, self._module)
        self._exp = self._instance.exports(self._store)
        self._mem = self._exp["memory"]
        self._alloc = self._exp["tinyasr_alloc"]
        self._dealloc = self._exp["tinyasr_dealloc"]
        self._model_ptr: int = 0
        self.version: int = int(self._exp["tinyasr_version"](self._store))
        self.runtime_label = f"wasmtime-{'relaxed-' if relaxed_simd else ''}simd128"

    def _write_bytes(self, data: bytes) -> int:
        ptr = int(self._alloc(self._store, len(data)))
        if not ptr:
            raise MemoryError("tinyasr_alloc returned NULL inside WASM linear memory.")
        self._mem.write(self._store, data, ptr)
        return ptr

    def _write_cstr(self, s: Optional[str]) -> Tuple[int, int]:
        if not s:
            return 0, 0
        raw = s.encode("utf-8") + b"\0"
        return self._write_bytes(raw), len(raw)

    def _read_cstr(self, ptr: int) -> str:
        if not ptr:
            return ""
        data = self._mem.data_ptr(self._store)
        buf = bytearray()
        i = ptr
        while True:
            b = data[i]
            if b == 0:
                break
            buf.append(b)
            i += 1
        return buf.decode("utf-8", errors="replace")

    def load_model(self, tzf_bytes: bytes, vad_bytes: bytes) -> None:
        tzf_ptr = self._write_bytes(tzf_bytes)
        vad_ptr = self._write_bytes(vad_bytes)
        err_ptr = int(self._alloc(self._store, 512))
        try:
            self._model_ptr = int(
                self._exp["tinyasr_load"](
                    self._store,
                    tzf_ptr,
                    len(tzf_bytes),
                    vad_ptr,
                    len(vad_bytes),
                    err_ptr,
                    512,
                )
            )
            if not self._model_ptr:
                reason = self._read_cstr(err_ptr) or "unknown error"
                raise STTServiceError(f"tinyasr_load failed: {reason}")
        finally:
            self._dealloc(self._store, tzf_ptr, len(tzf_bytes))
            self._dealloc(self._store, vad_ptr, len(vad_bytes))
            self._dealloc(self._store, err_ptr, 512)

    def transcribe(
        self,
        waveform_16k: np.ndarray,
        *,
        language: str = "ta",
        beam: int = 0,
        context_title: Optional[str] = None,
        context_description: Optional[str] = None,
        context_score: float = 1.5,
    ) -> Tuple[str, List[Tuple[str, float, float]]]:
        if not self._model_ptr:
            raise STTServiceError("TinyASR WASM model is not loaded.")

        lang_ptr, lang_len = self._write_cstr(language)
        err_ptr = int(self._alloc(self._store, 512))
        f_ptr = 0
        try:
            f_ptr = int(
                self._exp["tinyasr_file_new"](
                    self._store,
                    self._model_ptr,
                    lang_ptr,
                    int(beam),
                    err_ptr,
                    512,
                )
            )
            if not f_ptr:
                reason = self._read_cstr(err_ptr) or "unknown error"
                raise STTServiceError(f"tinyasr_file_new({language!r}) failed: {reason}")
        finally:
            if lang_ptr:
                self._dealloc(self._store, lang_ptr, lang_len)
            self._dealloc(self._store, err_ptr, 512)

        raw_chunks: List[str] = []
        try:
            if context_title or context_description:
                t_ptr, t_len = self._write_cstr(context_title)
                d_ptr, d_len = self._write_cstr(context_description)
                try:
                    self._exp["tinyasr_file_set_context"](
                        self._store,
                        f_ptr,
                        t_ptr,
                        d_ptr,
                        0,
                        float(context_score),
                    )
                finally:
                    if t_ptr:
                        self._dealloc(self._store, t_ptr, t_len)
                    if d_ptr:
                        self._dealloc(self._store, d_ptr, d_len)

            pcm = np.ascontiguousarray(waveform_16k, dtype=np.float32).reshape(-1)
            pcm_bytes = pcm.tobytes()
            pcm_ptr = self._write_bytes(pcm_bytes)
            try:
                self._exp["tinyasr_file_push"](self._store, f_ptr, pcm_ptr, int(pcm.size))
            finally:
                self._dealloc(self._store, pcm_ptr, len(pcm_bytes))

            while True:
                w_ptr = int(self._exp["tinyasr_file_next"](self._store, f_ptr))
                if not w_ptr:
                    break
                raw_chunks.append(self._read_cstr(w_ptr))

            self._exp["tinyasr_file_finish"](self._store, f_ptr)
            while True:
                w_ptr = int(self._exp["tinyasr_file_next"](self._store, f_ptr))
                if not w_ptr:
                    break
                raw_chunks.append(self._read_cstr(w_ptr))
        finally:
            self._exp["tinyasr_file_free"](self._store, f_ptr)

        return _words_json_to_text_and_tuples(raw_chunks)

    def close(self) -> None:
        if self._model_ptr:
            try:
                self._exp["tinyasr_free"](self._store, self._model_ptr)
            except Exception:
                pass
            self._model_ptr = 0


class _TinyASRNativeBackend:
    """Optional native shared-library (`libtinyasr.so`) backend via `ctypes` for multi-threaded SIMD."""

    def __init__(self, so_path: Path, *, num_threads: int = 4) -> None:
        lib = ctypes.CDLL(str(so_path))
        lib.tinyasr_version.restype = ctypes.c_uint32
        lib.tinyasr_load.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.tinyasr_load.restype = ctypes.c_void_p
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_file_new.restype = ctypes.c_void_p
        lib.tinyasr_file_set_context.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_float,
        ]
        lib.tinyasr_file_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_char_p
        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]

        self._lib = lib
        self._num_threads = max(1, int(num_threads))
        self._model_ptr: Optional[int] = None
        self.version: int = int(lib.tinyasr_version())
        self.runtime_label = f"native-libtinyasr ({self._num_threads}T)"

    def load_model(self, tzf_bytes: bytes, vad_bytes: bytes) -> None:
        err = ctypes.create_string_buffer(512)
        ptr = self._lib.tinyasr_load(tzf_bytes, len(tzf_bytes), vad_bytes, len(vad_bytes), err, 512)
        if not ptr:
            raise STTServiceError(f"native tinyasr_load failed: {err.value.decode('utf-8', 'replace')}")
        self._model_ptr = ptr
        self._lib.tinyasr_set_threads(ptr, self._num_threads)

    def transcribe(
        self,
        waveform_16k: np.ndarray,
        *,
        language: str = "ta",
        beam: int = 0,
        context_title: Optional[str] = None,
        context_description: Optional[str] = None,
        context_score: float = 1.5,
    ) -> Tuple[str, List[Tuple[str, float, float]]]:
        if not self._model_ptr:
            raise STTServiceError("TinyASR native model is not loaded.")
        err = ctypes.create_string_buffer(512)
        f_ptr = self._lib.tinyasr_file_new(self._model_ptr, language.encode("utf-8"), int(beam), err, 512)
        if not f_ptr:
            raise STTServiceError(f"native tinyasr_file_new failed: {err.value.decode('utf-8', 'replace')}")
        raw_chunks: List[str] = []
        try:
            if context_title or context_description:
                self._lib.tinyasr_file_set_context(
                    f_ptr,
                    context_title.encode("utf-8") if context_title else None,
                    context_description.encode("utf-8") if context_description else None,
                    None,
                    ctypes.c_float(context_score),
                )
            pcm = np.ascontiguousarray(waveform_16k, dtype=np.float32).reshape(-1)
            self._lib.tinyasr_file_push(f_ptr, pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(pcm.size))
            while True:
                res = self._lib.tinyasr_file_next(f_ptr)
                if not res:
                    break
                raw_chunks.append(res.decode("utf-8", errors="replace"))
            self._lib.tinyasr_file_finish(f_ptr)
            while True:
                res = self._lib.tinyasr_file_next(f_ptr)
                if not res:
                    break
                raw_chunks.append(res.decode("utf-8", errors="replace"))
        finally:
            self._lib.tinyasr_file_free(f_ptr)
        return _words_json_to_text_and_tuples(raw_chunks)

    def close(self) -> None:
        if self._model_ptr:
            try:
                self._lib.tinyasr_free(self._model_ptr)
            except Exception:
                pass
            self._model_ptr = None


class TinyASRTamilSTTService:
    """Local INT4 Zapformer speech recognizer powered by TelegramMessenger/TinyASR.

    Supports conversational Tamil, English, and Tamil–English code-switching (Tanglish)
    natively in a compact ~38.7 MB quantized pack (`models/ta-te-kn-ml.tzf.gz`) with
    context biasing, punctuation, word timestamps, and spoken-number normalization.
    """

    MODEL_ID = "tinyasr_stt"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_manager = model_manager or get_model_manager()
        self._lock = threading.RLock()
        self._backend: Optional[Any] = None

    @property
    def is_loaded(self) -> bool:
        return self._backend is not None

    @property
    def is_bilingual_loaded(self) -> bool:
        """TinyASR `ta-te-kn-ml` natively recognizes Tamil + English code-switching (Tanglish)."""
        return self.is_loaded

    @property
    def runtime_dir(self) -> Path:
        return self.settings.project_root / "runtime" / "tinyasr"

    def _ensure_wasm_runtime(self, *, filename: str, download_if_missing: bool) -> Path:
        target = self.runtime_dir / filename
        if target.is_file() and target.stat().st_size > 100_000:
            return target
        if not download_if_missing:
            raise STTServiceError(
                f"TinyASR WASM runtime missing at {target}. Run scripts/setup_linux.sh or allow auto-download."
            )
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        url = f"{_TINYASR_WASM_BASE_URL}/{filename}"
        tmp = target.with_suffix(".wasm.tmp")
        logger.info("Downloading TinyASR runtime %s -> %s", url, target)
        req = urllib.request.Request(url, headers={"User-Agent": "tamil-ai-assistant"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            tmp.write_bytes(resp.read())
        os.replace(tmp, target)
        return target

    def _init_backend(self, *, download_if_missing: bool) -> Any:
        # 1. Prefer native compiled `libtinyasr.so` if installed in ./runtime/tinyasr/
        native_so = self.runtime_dir / "libtinyasr.so"
        if native_so.is_file():
            try:
                threads = 2 if self.settings.low_memory_mode else self.settings.ort_num_threads
                return _TinyASRNativeBackend(native_so, num_threads=threads)
            except Exception as exc:
                logger.warning("Native libtinyasr.so load failed (%s); falling back to Wasmtime.", exc)

        # 2. Primary portable path: Wasmtime SIMD128 / Relaxed-SIMD
        try:
            relaxed_path = self._ensure_wasm_runtime(
                filename="tinyasr-relaxed.wasm",
                download_if_missing=download_if_missing,
            )
            return _TinyASRWasmBackend(relaxed_path, relaxed_simd=True)
        except Exception as relaxed_err:
            logger.warning("TinyASR relaxed-SIMD load failed (%s); retrying standard SIMD128 wasm.", relaxed_err)
            std_path = self._ensure_wasm_runtime(
                filename="tinyasr.wasm",
                download_if_missing=download_if_missing,
            )
            return _TinyASRWasmBackend(std_path, relaxed_simd=False)

    def load(self, download_if_missing: bool = True) -> None:
        """Lazily load TelegramMessenger/TinyASR Tamil/Tanglish INT4 model + Silero VAD."""
        with self._lock:
            if self.is_loaded:
                return

            ok, missing, _ = self.model_manager.verify_files(self.MODEL_ID)
            if not ok:
                if download_if_missing:
                    self.model_manager.ensure_downloaded(self.MODEL_ID)
                else:
                    raise STTServiceError(
                        f"TinyASR model files missing: {missing}. Download the model first."
                    )

            model_dir = self.model_manager.get_model_dir(self.MODEL_ID)
            tzf_gz = model_dir / "models" / "ta-te-kn-ml.tzf.gz"
            vad_gz = model_dir / "models" / "silero_vad.onnx.gz"
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

            t0 = time.perf_counter()
            backend = None
            try:
                backend = self._init_backend(download_if_missing=download_if_missing)
                tzf_bytes = gzip.decompress(tzf_gz.read_bytes())
                vad_bytes = gzip.decompress(vad_gz.read_bytes())
                backend.load_model(tzf_bytes, vad_bytes)
                del tzf_bytes, vad_bytes
                self._backend = backend

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    "Loaded TelegramMessenger/TinyASR (ta-te-kn-ml int4, v%d, %s) in %.1f ms",
                    backend.version,
                    backend.runtime_label,
                    elapsed_ms,
                )
                self.model_manager.set_runtime_state(
                    self.MODEL_ID,
                    status=ModelStatus.READY,
                    loaded_in_memory=True,
                    error=None,
                    extra={
                        "quantization": "int4",
                        "bilingual_code_switching": True,
                        "tinyasr_version": backend.version,
                        "load_time_ms": round(elapsed_ms, 2),
                        "execution_provider": backend.runtime_label,
                    },
                )
            except MemoryError as exc:
                if backend is not None:
                    backend.close()
                self._backend = None
                msg = "Out of memory while loading TelegramMessenger/TinyASR. Enable Low-Memory Mode."
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise STTServiceError(msg) from exc
            except STTServiceError:
                if backend is not None:
                    backend.close()
                self._backend = None
                raise
            except Exception as exc:
                if backend is not None:
                    backend.close()
                self._backend = None
                msg = f"Failed to load TelegramMessenger/TinyASR model: {exc}"
                logger.exception(msg)
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise STTServiceError(msg) from exc

    def unload(self) -> None:
        """Unload TinyASR model from memory to reclaim RAM."""
        with self._lock:
            if self._backend is not None:
                try:
                    self._backend.close()
                except Exception:
                    pass
                self._backend = None
                gc.collect()
                logger.info("Unloaded TelegramMessenger/TinyASR model from memory.")
            ok, _, _ = self.model_manager.verify_files(self.MODEL_ID)
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.NOT_DOWNLOADED if not ok else ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

    def _build_context_bias(
        self,
        context_title: Optional[str],
        context_description: Optional[str],
    ) -> Tuple[str, str]:
        title = context_title
        if not title:
            ai_name = ""
            try:
                ai_name = (reload_env_settings().ai_name or "").strip()
            except Exception:
                ai_name = (self.settings.ai_name or "").strip()
            title = f"{ai_name}, {_DEFAULT_CONTEXT_TITLE}" if (ai_name and ai_name not in _DEFAULT_CONTEXT_TITLE) else _DEFAULT_CONTEXT_TITLE
        desc = context_description or _DEFAULT_CONTEXT_DESC
        return title, desc

    def transcribe_waveform(
        self,
        waveform_16k: np.ndarray,
        sample_rate: int = 16000,
        *,
        unload_after: Optional[bool] = None,
        language: str = "ta",
        context_title: Optional[str] = None,
        context_description: Optional[str] = None,
    ) -> STTResult:
        """Recognize conversational Tamil, English, or Tanglish speech from a 16 kHz mono float32 waveform,
        applying BPE context biasing and converting spoken numbers into clean digits for the LLM."""
        if sample_rate != _SR:
            raise STTServiceError(f"Expected 16000 Hz audio for TinyASR, got {sample_rate} Hz.")
        if waveform_16k.size == 0:
            return STTResult(
                text="",
                recognition_ms=0.0,
                audio_duration_s=0.0,
                quantization="int4",
            )

        audio_duration_s = float(waveform_16k.shape[0]) / float(sample_rate)
        should_unload = self.settings.low_memory_mode if unload_after is None else unload_after
        title_ctx, desc_ctx = self._build_context_bias(context_title, context_description)

        with self._lock:
            if not self.is_loaded:
                self.load(download_if_missing=True)
            assert self._backend is not None

            t0 = time.perf_counter()
            try:
                # Pad 240 ms leading + 400 ms trailing silence so TinyASR's internal Silero VAD
                # cleanly frames short utterances without clipping opening/closing syllables.
                lead_pad = np.zeros(int(sample_rate * 0.24), dtype=np.float32)
                tail_pad = np.zeros(int(sample_rate * 0.40), dtype=np.float32)
                padded_wave = np.ascontiguousarray(
                    np.concatenate([lead_pad, waveform_16k.astype(np.float32).reshape(-1), tail_pad]),
                    dtype=np.float32,
                )
                raw_text, words = self._backend.transcribe(
                    padded_wave,
                    language=language,
                    beam=0,
                    context_title=title_ctx,
                    context_description=desc_ctx,
                    context_score=1.5,
                )
            except MemoryError as exc:
                self.unload()
                raise STTServiceError(
                    "Out of memory during TinyASR speech recognition. Try shorter utterances or Low-Memory Mode."
                ) from exc
            except STTServiceError:
                raise
            except Exception as exc:
                raise STTServiceError(f"TinyASR STT inference failed: {exc}") from exc
            finally:
                if should_unload:
                    self.unload()

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            raw_stripped = (raw_text or "").strip()
            spoken_num_lang = detect_spoken_phone_language(raw_stripped)
            cleaned = normalize_stt_tech_terms(convert_spoken_tamil_numbers_to_digits(raw_stripped))

            if self.settings.log_conversation_text:
                logger.info(
                    "STT recognized [tinyasr-ta] (%.1fms, num_lang=%s): %s%s",
                    elapsed_ms,
                    spoken_num_lang,
                    cleaned,
                    f" [raw: {raw_stripped}]" if raw_stripped != cleaned else "",
                )
            else:
                logger.info(
                    "STT completed [tinyasr-ta] in %.1fms for %.2fs audio (chars=%d)",
                    elapsed_ms,
                    audio_duration_s,
                    len(cleaned),
                )

            return STTResult(
                text=cleaned,
                recognition_ms=round(elapsed_ms, 2),
                audio_duration_s=round(audio_duration_s, 3),
                quantization="int4",
                words=words,
                spoken_number_lang=spoken_num_lang,
                raw_text=raw_stripped,
            )


# Backwards-compatible aliases
ParakeetTamilSTTService = TinyASRTamilSTTService
IndicConformerSTTService = TinyASRTamilSTTService

_stt_instance: Optional[TinyASRTamilSTTService] = None


def get_stt_service() -> TinyASRTamilSTTService:
    global _stt_instance
    if _stt_instance is None:
        _stt_instance = TinyASRTamilSTTService()
    return _stt_instance
