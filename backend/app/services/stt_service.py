"""Speech-to-Text service using shrirajh/parakeet-tamil-kili (INT8 FastConformer-TDT ONNX).

Pure CPU inference via ONNX Runtime + NumPy (zero PyTorch / NeMo dependency):
  - NeMo AudioToMelSpectrogramPreprocessor (Slaney 128-mel, preemph=0.97, Hann 400/512, hop=160)
  - INT8 FastConformer encoder (`onnx/encoder_int8.onnx` + `onnx/encoder_int8.onnx.data`)
  - NumPy FP32 LSTM prediction network + joint greedy TDT decoder (`onnx/dec.npz`)
  - Native verbatim conversational Tamil + Tamil–English code-switching (Tanglish) & word timestamps
"""

from __future__ import annotations

import gc
import json
import logging
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

from app.config import Settings, get_settings
from app.models.manager import ModelManager, get_model_manager
from app.models.registry import ModelStatus
from app.services.tamil_normalizer import convert_spoken_tamil_numbers_to_digits, detect_spoken_phone_language

logger = logging.getLogger(__name__)

_SR = 16000
_HOP = 1280  # 10 ms mel hop * 8x FastConformer subsampling
_FRAME_S = _HOP / _SR  # 0.08 s per encoder frame

_DEFAULT_FEATURES: Dict[str, Any] = {
    "sample_rate": 16000,
    "n_fft": 512,
    "win_length": 400,
    "hop_length": 160,
    "n_mels": 128,
    "preemph": 0.97,
    "log_guard": 2.0 ** -24,
    "std_eps": 1e-5,
}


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
    """Raised when shrirajh/parakeet-tamil-kili ONNX fails to load or transcribe."""


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    lin = f / (200.0 / 3.0)
    return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), lin)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    return np.where(m >= 15.0, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), m * (200.0 / 3.0))


def _mel_filterbank(
    sr: int = 16000,
    n_fft: int = 512,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    fmax_val = sr / 2.0 if fmax is None else fmax
    fft_f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(np.array(fmin)), _hz_to_mel(np.array(fmax_val)), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fft_f[None, :]
    lower = -ramps[:n_mels] / fdiff[:n_mels, None]
    upper = ramps[2:] / fdiff[1:, None]
    w = np.maximum(0.0, np.minimum(lower, upper))
    w *= (2.0 / (mel_f[2:] - mel_f[:n_mels]))[:, None]
    return w.astype(np.float32)


class _ParakeetFrontend:
    """Exact NeMo AudioToMelSpectrogramPreprocessor in NumPy (zero PyTorch/librosa overhead)."""

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        fb: Optional[np.ndarray] = None,
        window: Optional[np.ndarray] = None,
    ) -> None:
        c = {**_DEFAULT_FEATURES, **(cfg or {})}
        self.n_fft = int(c["n_fft"])
        self.hop = int(c["hop_length"])
        self.preemph = float(c["preemph"])
        self.guard = float(c["log_guard"])
        self.eps = float(c["std_eps"])
        if fb is None:
            fb = _mel_filterbank(int(c["sample_rate"]), self.n_fft, int(c["n_mels"]))
        if window is None:
            window = np.hanning(int(c["win_length"]))
        self.fb = np.asarray(fb, dtype=np.float32)
        self.win = np.zeros(self.n_fft, dtype=np.float32)
        off = (self.n_fft - len(window)) // 2
        self.win[off : off + len(window)] = window

    @classmethod
    def from_onnx_dir(cls, onnx_dir: Path, meta: Dict[str, Any]) -> "_ParakeetFrontend":
        fe_path = onnx_dir / "frontend.npz"
        if not fe_path.is_file():
            return cls(meta.get("features"))
        z = np.load(str(fe_path), allow_pickle=False)
        return cls(meta.get("features"), z["fb"], z["window"])

    def __call__(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        n = len(x)
        if n == 0:
            return np.zeros((1, self.fb.shape[0], 1), dtype=np.float32), np.array([1], dtype=np.int64)
        x = np.concatenate([x[:1], x[1:] - self.preemph * x[:-1]])
        p = self.n_fft // 2
        x = np.pad(x, (p, p))
        frames = np.lib.stride_tricks.sliding_window_view(x, self.n_fft)[:: self.hop] * self.win
        spec = np.fft.rfft(frames, axis=-1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        m = np.log(self.fb @ power.T + self.guard)
        t = max(n // self.hop, 1)
        mean = m[:, :t].mean(axis=1, keepdims=True)
        std = np.sqrt(((m[:, :t] - mean) ** 2).sum(axis=1, keepdims=True) / max(t - 1, 1)) + self.eps
        m = (m - mean) / std
        m[:, t:] = 0.0
        return np.ascontiguousarray(m[None], dtype=np.float32), np.array([t], dtype=np.int64)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class _ParakeetNumpyTDTDecoder:
    """Fast NumPy BLAS FP32 LSTM prediction network + joint layer (zero per-step ORT dispatch overhead)."""

    def __init__(self, weights: Dict[str, np.ndarray]) -> None:
        self.w = weights
        self.layers = sum(1 for k in weights if k.startswith("wih"))
        self.hidden = int(weights["whh0"].shape[1])

    def init_state(self, blank: int) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        z = np.zeros((self.layers, self.hidden), dtype=np.float32)
        return self.pred(blank, (z, z.copy()))

    def pred(
        self,
        label: int,
        state: Tuple[np.ndarray, np.ndarray],
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        w = self.w
        h, c = state
        x = w["embed"][label]
        h2 = np.empty_like(h)
        c2 = np.empty_like(c)
        for k in range(self.layers):
            gates = w[f"wih{k}"] @ x + w[f"whh{k}"] @ h[k] + w[f"b{k}"]
            i, f, g, o = np.split(gates, 4)
            c2[k] = _sigmoid(f) * c[k] + _sigmoid(i) * np.tanh(g)
            h2[k] = _sigmoid(o) * np.tanh(c2[k])
            x = h2[k]
        return w["pred_w"] @ x + w["pred_b"], (h2, c2)

    def joint(self, f_t: np.ndarray, g: np.ndarray) -> np.ndarray:
        return self.w["joint_w"] @ np.maximum(f_t + g, 0.0) + self.w["joint_b"]


_STT_TECH_CORRECTIONS: List[Tuple[re.Pattern[str], str]] = [
    # Parakeet-Tamil-Kili common Tanglish tech slips observed in real live voice logs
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
    # "mail draft பண்ணி குடு" misheard as "mail drop பண்ணி கூட"
    (re.compile(r"\b(e?mails?|மெயில்|இமெயில்)\s+drop\b", re.IGNORECASE), r"\1 draft"),
    (re.compile(r"\bdraft\s+பண்ணி\s+கூட\b", re.IGNORECASE), "draft பண்ணி குடு"),
    (re.compile(r"\bfold(?=-?(?:ல|அ|ஐ|க்கு|கு|உள்ள|இல்|உடைய|ஓட))\b", re.IGNORECASE), "folder"),
    (re.compile(r"\bls\s+pci\b", re.IGNORECASE), "lspci"),
    (
        re.compile(
            r"(?:ஹிரண்ய\s*கசிபு|இரண்ய\s+கசிபு|ஆயிரக்கசிகு|திருநிய\s*கசி[ப்ம]?பு|இறைய\s*கசிவு)",
            re.IGNORECASE,
        ),
        "இரண்யகசிபு",
    ),
    (re.compile(r"(?:கசிப்பு|கஸிபு|கசிம்பு|கசிபூ)", re.IGNORECASE), "கசிபு"),
]


def normalize_stt_tech_terms(text: str) -> str:
    """Fix unambiguous Parakeet Tanglish tech/command slips without altering normal speech."""
    s = (text or "").strip()
    if not s:
        return s
    for pat, repl in _STT_TECH_CORRECTIONS:
        s = pat.sub(repl, s)
    return s


class ParakeetTamilSTTService:
    """Local INT8 ONNX Runtime speech recognizer using shrirajh/parakeet-tamil-kili.

    Supports verbatim conversational Tamil, English, and Tamil–English code-switching (Tanglish)
    natively in a single fast model (~28x real-time on CPU), with automatic spoken-number-to-digit
    normalization for downstream LLM & memory slots.
    """

    MODEL_ID = "parakeet_tamil_stt"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_manager = model_manager or get_model_manager()
        self._lock = threading.RLock()
        self._enc_sess: Optional[ort.InferenceSession] = None
        self._dec: Optional[_ParakeetNumpyTDTDecoder] = None
        self._front: Optional[_ParakeetFrontend] = None
        self._pieces: List[str] = []
        self._blank: int = 0
        self._durations: List[int] = [0, 1, 2, 3, 4]
        self._max_symbols: int = 10

    @property
    def is_loaded(self) -> bool:
        return self._enc_sess is not None and self._dec is not None and self._front is not None

    @property
    def is_bilingual_loaded(self) -> bool:
        """Parakeet-Tamil-Kili is natively bilingual (Tamil + English code-switched in one model)."""
        return self.is_loaded

    def load(self, download_if_missing: bool = True) -> None:
        """Lazily load shrirajh/parakeet-tamil-kili INT8 FastConformer-TDT ONNX encoder + NumPy decoder."""
        with self._lock:
            if self.is_loaded:
                return

            ok, missing, _ = self.model_manager.verify_files(self.MODEL_ID)
            if not ok:
                if download_if_missing:
                    self.model_manager.ensure_downloaded(self.MODEL_ID)
                else:
                    raise STTServiceError(
                        f"Parakeet-Tamil-Kili ONNX model files missing: {missing}. Download the model first."
                    )

            model_dir = self.model_manager.get_model_dir(self.MODEL_ID)
            onnx_dir = model_dir / "onnx"
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

            t0 = time.perf_counter()
            try:
                meta = json.loads((onnx_dir / "meta.json").read_text(encoding="utf-8"))
                self._pieces = list(meta["pieces"])
                self._blank = int(meta["blank"])
                self._durations = [int(d) for d in meta["durations"]]
                self._max_symbols = int(meta.get("max_symbols", 10))
                self._front = _ParakeetFrontend.from_onnx_dir(onnx_dir, meta)

                so = ort.SessionOptions()
                threads = 2 if self.settings.low_memory_mode else self.settings.ort_num_threads
                so.intra_op_num_threads = max(1, threads)
                so.inter_op_num_threads = 1
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so.add_session_config_entry("session.intra_op.allow_spinning", "0")
                # Prevent AVX2 U8S8 VPMADDUBSW 16-bit saturation overflow on non-VNNI x86_64 CPUs (e.g. AMD Zen/Zen+)
                so.add_session_config_entry("session.x64quantprecision", "1")
                so.enable_mem_pattern = not self.settings.low_memory_mode
                so.enable_cpu_mem_arena = not self.settings.low_memory_mode

                enc_file = "encoder.onnx" if (self.settings.stt_quantization == "fp32" and (onnx_dir / "encoder.onnx").is_file()) else "encoder_int8.onnx"
                self._enc_sess = ort.InferenceSession(
                    str(onnx_dir / enc_file),
                    sess_options=so,
                    providers=["CPUExecutionProvider"],
                )
                dec_npz = np.load(str(onnx_dir / "dec.npz"), allow_pickle=False)
                self._dec = _ParakeetNumpyTDTDecoder({k: dec_npz[k] for k in dec_npz.files})

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    "Loaded shrirajh/parakeet-tamil-kili (%s, vocab=%d) in %.1f ms",
                    self.settings.stt_quantization,
                    len(self._pieces),
                    elapsed_ms,
                )
                self.model_manager.set_runtime_state(
                    self.MODEL_ID,
                    status=ModelStatus.READY,
                    loaded_in_memory=True,
                    error=None,
                    extra={
                        "quantization": self.settings.stt_quantization,
                        "bilingual_code_switching": True,
                        "vocab_size": len(self._pieces),
                        "load_time_ms": round(elapsed_ms, 2),
                        "execution_provider": "CPUExecutionProvider",
                    },
                )
            except MemoryError as exc:
                self._clear_sessions()
                msg = "Out of memory while loading Parakeet-Tamil-Kili ONNX model. Enable Low-Memory Mode."
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise STTServiceError(msg) from exc
            except Exception as exc:
                self._clear_sessions()
                msg = f"Failed to load shrirajh/parakeet-tamil-kili ONNX model: {exc}"
                logger.exception(msg)
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise STTServiceError(msg) from exc

    def _clear_sessions(self) -> None:
        self._enc_sess = None
        self._dec = None
        self._front = None
        self._pieces = []

    def unload(self) -> None:
        """Unload Parakeet-Tamil-Kili ONNX sessions to reclaim RAM."""
        with self._lock:
            if self.is_loaded or self._enc_sess is not None:
                self._clear_sessions()
                gc.collect()
                logger.info("Unloaded Parakeet-Tamil-Kili ONNX model from memory.")
            ok, _, _ = self.model_manager.verify_files(self.MODEL_ID)
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.NOT_DOWNLOADED if not ok else ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

    def _encode(self, audio: np.ndarray) -> Tuple[np.ndarray, int]:
        assert self._front is not None and self._enc_sess is not None
        feats, flen = self._front(audio)
        f, n = self._enc_sess.run(None, {"feats": feats, "flen": flen})
        return f[0], int(n[0])

    def _tdt_greedy(
        self,
        f: np.ndarray,
        t: int,
        t_end: int,
        st: Dict[str, Any],
    ) -> int:
        assert self._dec is not None
        dec = self._dec
        blank = self._blank
        v1 = blank + 1
        durations = self._durations
        max_sym = self._max_symbols
        g, state, ids, ts, f0, sym = st["g"], st["state"], st["ids"], st["ts"], st["f0"], st["sym"]

        while t < t_end:
            lo = dec.joint(f[t - f0], g)
            k = int(lo[:v1].argmax())
            d = durations[int(lo[v1:].argmax())]
            if k == blank:
                t += max(d, 1)
                sym = 0
                continue
            ids.append(k)
            ts.append((t, d))
            g, state = dec.pred(k, state)
            if d == 0:
                sym += 1
                if sym >= max_sym:
                    t += 1
                    sym = 0
            else:
                t += d
                sym = 0

        st["g"], st["state"], st["sym"] = g, state, sym
        return t

    def _decode_ids_and_words(
        self,
        audio: np.ndarray,
        max_seconds: float = 60.0,
    ) -> Tuple[str, List[Tuple[str, float, float]]]:
        assert self._dec is not None
        g, state = self._dec.init_state(self._blank)
        st: Dict[str, Any] = {"g": g, "state": state, "ids": [], "ts": [], "f0": 0, "sym": 0}

        if len(audio) <= int(max_seconds * _SR):
            f, n = self._encode(audio)
            self._tdt_greedy(f, 0, n, st)
        else:
            chunk_frames = max(1, round(60.0 * _SR / _HOP))
            ctx_frames = round(20.48 * _SR / _HOP)
            n_frames = -(-len(audio) // _HOP)
            t = 0
            c0 = 0
            while True:
                c1 = min(c0 + chunk_frames, n_frames)
                w0 = max(0, c0 - ctx_frames)
                w1 = min(c1 + ctx_frames, n_frames)
                is_last = c1 >= n_frames
                f, n = self._encode(audio[w0 * _HOP : w1 * _HOP])
                st["f0"] = w0
                t = self._tdt_greedy(f, max(t, w0), w0 + n if is_last else c1, st)
                if is_last:
                    break
                c0 = c1

        ids: List[int] = st["ids"]
        ts: List[Tuple[int, int]] = st["ts"]
        text = "".join(self._pieces[i] for i in ids).replace("▁", " ").strip()

        words_raw: List[List[Any]] = []
        for idx_tok, (t_pos, dur) in zip(ids, ts):
            p = self._pieces[idx_tok]
            core = p.lstrip("▁")
            if words_raw and core and not any(unicodedata.category(c)[0] in "LMN" for c in core):
                words_raw[-1][0] += core
                continue
            if p.startswith("▁") or not words_raw:
                words_raw.append([core, t_pos, t_pos + dur])
            else:
                words_raw[-1][0] += p
                words_raw[-1][2] = t_pos + dur

        words = [(str(w), round(s * _FRAME_S, 2), round(e * _FRAME_S, 2)) for w, s, e in words_raw if w]
        return text, words

    def transcribe_waveform(
        self,
        waveform_16k: np.ndarray,
        sample_rate: int = 16000,
        *,
        unload_after: Optional[bool] = None,
    ) -> STTResult:
        """Recognize conversational Tamil, English, or Tanglish speech from a 16 kHz mono float32 waveform,
        converting all spoken Tamil/Tanglish/English numbers into clean numeric digits for the LLM."""
        if sample_rate != 16000:
            raise STTServiceError(f"Expected 16000 Hz audio for Parakeet-Tamil-Kili, got {sample_rate} Hz.")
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
            if not self.is_loaded:
                self.load(download_if_missing=True)

            t0 = time.perf_counter()
            try:
                # Pad 160 ms of silence on both ends so initial/final syllables are never clipped by STFT
                pad = np.zeros(int(sample_rate * 0.16), dtype=np.float32)
                padded_wave = np.ascontiguousarray(
                    np.concatenate([pad, waveform_16k.astype(np.float32), pad]),
                    dtype=np.float32,
                )
                raw_text, words = self._decode_ids_and_words(padded_wave)
            except MemoryError as exc:
                self.unload()
                raise STTServiceError(
                    "Out of memory during speech recognition. Try shorter utterances or Low-Memory Mode."
                ) from exc
            except Exception as exc:
                raise STTServiceError(f"Parakeet-Tamil-Kili STT inference failed: {exc}") from exc
            finally:
                if should_unload:
                    self.unload()

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            raw_stripped = (raw_text or "").strip()
            spoken_num_lang = detect_spoken_phone_language(raw_stripped)
            cleaned = normalize_stt_tech_terms(convert_spoken_tamil_numbers_to_digits(raw_stripped))

            if self.settings.log_conversation_text:
                logger.info(
                    "STT recognized [parakeet-tamil-kili] (%.1fms, num_lang=%s): %s%s",
                    elapsed_ms,
                    spoken_num_lang,
                    cleaned,
                    f" [raw: {raw_stripped}]" if raw_stripped != cleaned else "",
                )
            else:
                logger.info(
                    "STT completed [parakeet-tamil-kili] in %.1fms for %.2fs audio (chars=%d)",
                    elapsed_ms,
                    audio_duration_s,
                    len(cleaned),
                )

            return STTResult(
                text=cleaned,
                recognition_ms=round(elapsed_ms, 2),
                audio_duration_s=round(audio_duration_s, 3),
                quantization=self.settings.stt_quantization,
                words=words,
                spoken_number_lang=spoken_num_lang,
                raw_text=raw_stripped,
            )


# Backwards-compatible alias
IndicConformerSTTService = ParakeetTamilSTTService

_stt_instance: Optional[ParakeetTamilSTTService] = None


def get_stt_service() -> ParakeetTamilSTTService:
    global _stt_instance
    if _stt_instance is None:
        _stt_instance = ParakeetTamilSTTService()
    return _stt_instance
