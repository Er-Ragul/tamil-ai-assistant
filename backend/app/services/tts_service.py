"""Text-to-Speech service using gnumanth/ninada v5.1.2 (24 kHz ONNX Studio & Mobile Specialists).

Verified ONNX architecture (gnumanth/ninada @ 25143ee2842dd7bd9e2955b94797d43590ca676e):
  - Studio Tier (`onnx/ta_female.onnx`, `onnx/en_female.onnx`, `onnx/ta.onnx`, `onnx/en.onnx` — ~27.9 MiB):
    Full un-distilled 24,000 Hz HiFi-GAN v1 VITS specialists (~0.40x RTF on Ryzen 5 3400G CPU).
  - Mobile Tier (`onnx_mobile/ta_female.onnx`, `onnx_mobile/en_female.onnx` — ~21.7 MiB):
    Warm-started 24,000 Hz c8c8_384 iSTFTNet specialists (~0.17x RTF — ~6x faster than real-time on CPU!).
  - Inputs : `input_ids` [1, T] int64 (native script interleaved with `<BLNK>`),
             `scales` [3] float32 = `[length_scale, noise_scale, noise_scale_duration]`.
  - Outputs: `waveform` [1, 1, N] float32 @ 24,000 Hz, `durations` [1, T] int64.

Tanglish & Bilingual Handling:
  - Pure English clauses (Latin script only) -> routed natively to Ninada Indian English (`en_female` / `en`).
  - Tamil & casual Tanglish clauses (Tamil script + embedded English words like `doctor-அ`, `appointment`,
    `confirm`, `correct-ஆ`) -> seamlessly converts inline English words into natural phonetic Tamil and
    synthesizes in a single consistent 24 kHz Tamil voice (`ta_female` / `ta`) with zero speaker timbre jumps.
  - Phone numbers (7-12 digits) -> spoken clearly in natural Tamil 5+5 breath groups (or English digits for
    pure English clauses).
"""

from __future__ import annotations

import gc
import json
import logging
import math
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from scipy.signal import lfilter

from app.audio.processing import encode_wav_bytes
from app.config import Settings, get_settings, reload_env_settings
from app.models.manager import ModelManager, get_model_manager
from app.models.registry import ModelStatus
from app.services.tamil_normalizer import (
    _replace_latin_match,
    expand_initials_for_tamil_tts,
    expand_numbers_for_tamil_tts,
    split_into_prosody_clauses,
)

logger = logging.getLogger(__name__)

NINADA_VOICE_PRESETS: Dict[int, str] = {
    0: "Female — Tamil & Indian English (Ninada v5.1.2 24 kHz)",
    1: "Male — Tamil & Indian English (Ninada v5.1.2 24 kHz)",
}

NINADA_TIER_PRESETS: Dict[int, str] = {
    0: "Fast Real-Time (Mobile iSTFTNet 24 kHz — Default)",
    1: "Studio Quality (HiFi-GAN v1 24 kHz — Highest Clarity)",
}

# Backwards-compatible preset aliases
POCKET_VOICE_PRESETS = NINADA_VOICE_PRESETS
POCKET_QUALITY_PRESETS = NINADA_TIER_PRESETS

_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

# Common English-word + Tamil-suffix hyphen joins (e.g. "Hospital-ல", "correct-ஆ", "thanks-ங்க")
_TANGLISH_HYPHEN_RE = re.compile(r"([A-Za-z]+)-([\u0B80-\u0BFF]+)")

# Tamil-script Tanglish loanwords with denser consonant clusters that benefit from slightly slower VITS pacing
_TANGLISH_LOANWORD_RE = re.compile(
    r"அப்பாயிண்ட்மென்ட்|ரீஷெட்யூல்|கேன்சலேஷன்|கேன்சல்|ரெஜிஸ்டர்ட்|ஸ்பெஷாலிட்டி|"
    r"ஹாஸ்பிடல்|கன்ஃபார்ம்|கன்பார்ம்|அவைலபிள|டீடெயில்ஸ்|எமர்ஜென்சி|கன்சல்ட்|"
    r"ரீஸ்டோர்|ரிவோக்|பேஷன்ட்|புக்கிங்|ஆம்புலன்|சஜெஸ்ட்|அப்டேட்|ரெக்வெஸ்ட்|"
    r"பிராசஸ்|கனெக்ட்|வெயிட்|கரெக்ட்|கிளியரா|ஆக்டிவ்|காண்டாக்ட்|இஷ்யூ|"
    r"டாக்டர்|டேட்|போன்|நம்பர்|ஹெல்ப்|சர்வர்|வாய்ஸ்|லைன்ல|தாங்க்ஸ்|சாரி"
)
_LONG_TANGLISH_RE = re.compile(
    r"அப்பாயிண்ட்மென்ட்|ரீஷெட்யூல்|கேன்சலேஷன்|ரெஜிஸ்டர்ட்|ஸ்பெஷாலிட்டி|ஹாஸ்பிடல்|எமர்ஜென்சி|அவைலபிள|டீடெயில்ஸ்|காண்டாக்ட்"
)


def _effective_clause_length_scale(clause_text: str, base_ls: float, lang: str) -> float:
    """Apply a gentle pacing cushion on Tanglish-dense Tamil clauses for crisp consonant articulation."""
    if lang != "ta":
        return max(0.55, min(1.8, base_ls))
    hits = _TANGLISH_LOANWORD_RE.findall(clause_text)
    if not hits:
        return max(0.55, min(1.8, base_ls))
    bonus = 0.06 if (len(hits) >= 2 or _LONG_TANGLISH_RE.search(clause_text)) else 0.03
    return max(0.55, min(1.8, base_ls + bonus))


def _en_int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + _en_int_to_words(-n)
    if n < 20:
        return _EN_ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _EN_TENS[t] if r == 0 else f"{_EN_TENS[t]} {_EN_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_EN_ONES[h]} hundred" if r == 0 else f"{_EN_ONES[h]} hundred {_en_int_to_words(r)}"
    if n < 1_000_000:
        k, r = divmod(n, 1000)
        return f"{_en_int_to_words(k)} thousand" if r == 0 else f"{_en_int_to_words(k)} thousand {_en_int_to_words(r)}"
    return " ".join(_EN_ONES[int(d)] for d in str(n))


def _normalize_english_clause(text: str) -> str:
    """Normalize an English clause (grouped phone numbers, numbers, symbols) for Ninada Indian English ONNX."""
    t = unicodedata.normalize("NFC", text or "").strip()
    t = t.replace("&", " and ").replace("%", " percent ").replace("₹", " rupees ").replace("$", " dollars ")
    t = re.sub(r"\bdr\.", "doctor", t, flags=re.IGNORECASE)
    t = re.sub(r"\bmr\.", "mister", t, flags=re.IGNORECASE)
    t = re.sub(r"\bmrs\.", "missus", t, flags=re.IGNORECASE)
    t = re.sub(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", lambda m: f"{_en_int_to_words(int(m.group(1)))} {_en_int_to_words(int(m.group(2))) if int(m.group(2)) > 0 else 'o clock'}", t)

    # Expand grouped/spaced/hyphenated phone numbers (+91 98765 43210, 987-654-3210) digit-by-digit
    def _en_grouped_phone(m: re.Match[str]) -> str:
        prefix = m.group(1) or ""
        body = m.group(2)
        if re.fullmatch(r"\d{2}-\d{2}-\d{4}|\d{4}-\d{2}-\d{2}", body.strip()):
            return m.group(0)
        digits = re.sub(r"\D", "", body)
        if len(digits) < 7 or len(digits) > 12:
            return m.group(0)
        words = [_EN_ONES[int(d)] for d in digits]
        rendered = f"{' '.join(words[:5])}, {' '.join(words[5:])}" if len(words) == 10 else " ".join(words)
        return f"plus nine one, {rendered}" if prefix else rendered

    t = re.sub(r"(?<!\d)(\+91[\s\-]*)?(\d{3,5}(?:[\s\-]+\d{2,5}){1,3})(?!\d)", _en_grouped_phone, t)

    def _en_num(m: re.Match[str]) -> str:
        tok = m.group(0)
        if "." in tok:
            a, b = tok.split(".", 1)
            return f"{_en_int_to_words(int(a))} point {' '.join(_EN_ONES[int(d)] for d in b)}"
        if len(tok) >= 7 or (len(tok) > 1 and tok.startswith("0")):
            words = [_EN_ONES[int(d)] for d in tok]
            if len(words) == 10:
                return f"{' '.join(words[:5])}, {' '.join(words[5:])}"
            return " ".join(words)
        return _en_int_to_words(int(tok))

    t = re.sub(r"(?<!\d)\d+(?:\.\d+)?(?!\d)", _en_num, t)
    t = t.replace("–", " ").replace("—", ", ").replace("…", ".").replace(";", ",").replace(":", ",")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _apply_dc_blocker_1pole(
    pcm: np.ndarray,
    r: float = 0.9965,
    state: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Ninada causal 1-pole DC blocking filter (fc ≈ 13.3 Hz @ 24 kHz)."""
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.size == 0:
        return arr, state
    x_prev, y_prev = state
    b = np.array([1.0, -1.0], dtype=np.float32)
    a = np.array([1.0, -float(r)], dtype=np.float32)
    zi = np.array([-x_prev + float(r) * y_prev], dtype=np.float32)
    filtered, _ = lfilter(b, a, arr, zi=zi)
    out = np.asarray(filtered, dtype=np.float32)
    return out, (float(arr[-1]), float(out[-1]))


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
    """Raised when gnumanth/ninada ONNX cannot load or synthesize speech."""


class NinadaTTSService:
    """Local ONNX Runtime Ninada v5.1.2 24 kHz Tamil & Indian English neural TTS service."""

    MODEL_ID = "ninada_tts"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_manager = model_manager or get_model_manager()
        self._lock = threading.RLock()

        self._vocabs: Optional[Dict[str, Any]] = None
        self._sessions: Dict[Tuple[str, str, str], ort.InferenceSession] = {}
        self._sample_rate: int = 24000
        self._model_dir: Optional[Path] = None

    @property
    def is_loaded(self) -> bool:
        return self._vocabs is not None and len(self._sessions) > 0

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _build_session_options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        threads = 2 if self.settings.low_memory_mode else self.settings.ort_num_threads
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.enable_mem_pattern = not self.settings.low_memory_mode
        opts.enable_cpu_mem_arena = not self.settings.low_memory_mode
        return opts

    def _resolve_onnx_path(self, lang: str, voice: str, tier: str) -> Optional[Path]:
        assert self._model_dir is not None
        fname = f"{lang}_female.onnx" if voice == "female" else f"{lang}.onnx"
        candidates: List[Path] = []
        if tier == "mobile":
            candidates.append(self._model_dir / "onnx_mobile" / fname)
        candidates.append(self._model_dir / "onnx" / fname)
        if voice == "male":
            # Fallback to female if male weight wasn't cached
            if tier == "mobile":
                candidates.append(self._model_dir / "onnx_mobile" / f"{lang}_female.onnx")
            candidates.append(self._model_dir / "onnx" / f"{lang}_female.onnx")
        for p in candidates:
            if p.is_file() and p.stat().st_size > 0:
                return p
        return None

    def _get_session(self, lang: str, voice: str, tier: str) -> ort.InferenceSession:
        key = (lang, voice, tier)
        if key in self._sessions:
            return self._sessions[key]
        onnx_path = self._resolve_onnx_path(lang, voice, tier)
        if onnx_path is None:
            raise TTSServiceError(
                f"Ninada ONNX model for lang={lang!r}, voice={voice!r}, tier={tier!r} not found in {self._model_dir}."
            )
        sess = ort.InferenceSession(
            str(onnx_path),
            sess_options=self._build_session_options(),
            providers=["CPUExecutionProvider"],
        )
        self._sessions[key] = sess
        return sess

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
                        f"Ninada v5.1.2 ONNX files missing: {missing}. Download the model first."
                    )

            model_dir = self.model_manager.get_model_dir(self.MODEL_ID)
            self._model_dir = model_dir
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

            t0 = time.perf_counter()
            try:
                voc_data = json.loads((model_dir / "vocabs.json").read_text(encoding="utf-8"))
                self._vocabs = voc_data["languages"]
                self._sample_rate = int(voc_data.get("sample_rate", self.settings.tts_sample_rate))

                default_voice = "male" if self.settings.tts_speaker_id == 1 else "female"
                default_tier = "studio" if (self.settings.tts_emotion_id == 1 and not self.settings.low_memory_mode) else "mobile"
                if self._resolve_onnx_path("ta", default_voice, default_tier) is None:
                    default_tier = "studio"

                # Preload Tamil + Indian English sessions for instant Tanglish / bilingual switching
                self._get_session("ta", default_voice, default_tier)
                if self._resolve_onnx_path("en", default_voice, default_tier) is not None:
                    self._get_session("en", default_voice, default_tier)

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    "Loaded gnumanth/ninada v5.1.2 (voice=%s, tier=%s, sr=%d, sessions=%d) in %.1f ms",
                    default_voice,
                    default_tier,
                    self._sample_rate,
                    len(self._sessions),
                    elapsed_ms,
                )
                self.model_manager.set_runtime_state(
                    self.MODEL_ID,
                    status=ModelStatus.READY,
                    loaded_in_memory=True,
                    error=None,
                    extra={
                        "sample_rate": self._sample_rate,
                        "default_voice": default_voice,
                        "default_tier": default_tier,
                        "languages_loaded": sorted({k[0] for k in self._sessions}),
                        "load_time_ms": round(elapsed_ms, 2),
                        "execution_provider": "CPUExecutionProvider",
                    },
                )
            except MemoryError as exc:
                self._clear_sessions()
                msg = "Out of memory while loading Ninada v5.1.2 ONNX model."
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise TTSServiceError(msg) from exc
            except Exception as exc:
                self._clear_sessions()
                msg = f"Failed to load gnumanth/ninada v5.1.2 ONNX model: {exc}"
                logger.exception(msg)
                self.model_manager.set_runtime_state(
                    self.MODEL_ID, status=ModelStatus.ERROR, loaded_in_memory=False, error=msg
                )
                raise TTSServiceError(msg) from exc

    def _clear_sessions(self) -> None:
        self._sessions.clear()
        self._vocabs = None

    def unload(self) -> None:
        with self._lock:
            if self.is_loaded or self._sessions:
                self._clear_sessions()
                gc.collect()
                logger.info("Unloaded Ninada v5.1.2 ONNX models from memory.")
            ok, _, _ = self.model_manager.verify_files(self.MODEL_ID)
            self.model_manager.set_runtime_state(
                self.MODEL_ID,
                status=ModelStatus.NOT_DOWNLOADED if not ok else ModelStatus.LOADING,
                loaded_in_memory=False,
                error=None,
            )

    @staticmethod
    def _detect_clause_lang(text: str) -> str:
        """Route pure-English clauses to Ninada `en` and Tamil/Tanglish clauses to Ninada `ta`."""
        has_tamil = any("\u0B80" <= ch <= "\u0BFF" for ch in text)
        if has_tamil:
            return "ta"
        latin_count = sum(1 for ch in text if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
        return "en" if latin_count >= 2 else "ta"

    def normalize_clause(self, text: str, *, lang: Optional[str] = None, phone_lang: str = "ta") -> str:
        """Prepare Tamil, Tanglish, or English text for Ninada v5.1.2 character tokenizer."""
        if not text:
            return ""
        use_lang = lang or self._detect_clause_lang(text)
        if use_lang == "en":
            s = _normalize_english_clause(text)
            s = re.sub(r"[^A-Za-z0-9.,!?;:'\- ]+", " ", s)
            s = re.sub(r"\s+", " ", s).strip()
            return s if re.search(r"[A-Za-z]", s) else ""

        # Tamil / Casual Tanglish clause:
        # 1. Expand name initials ('V. பானு' / 'V.Banu' / 'வீ. பானு' -> 'வீ, பானு') & numbers
        s = expand_initials_for_tamil_tts(text)
        s = expand_numbers_for_tamil_tts(s, phone_lang=phone_lang)
        # Convert phone-group '|' markers into natural Ninada VITS comma pauses (zero syllable clipping!)
        s = re.sub(r"\s*\|\s*", ", ", s)
        # 2 & 3. Transliterate each embedded English word into natural phonetic Tamil and place a
        # brief comma pause (', ') right after every English word (keeping attached Tanglish suffixes
        # like 'Hospital-ல', 'date-க்கு', 'correct-ஆ' smoothly joined before the pause) so Ninada
        # pauses slightly and pronounces inline English words clearly.
        def _replace_english_with_pause(match: re.Match[str]) -> str:
            en_part = match.group(1)
            ta_suffix = match.group(2)
            ta_word = _replace_latin_match(re.match(r".*", en_part))  # type: ignore[arg-type]
            if not ta_word:
                return f" {ta_suffix}, " if ta_suffix else ""
            if ta_suffix:
                return f"{ta_word} {ta_suffix}, "
            return f"{ta_word}, "

        s = re.sub(
            r"([A-Za-z]+(?:['’][A-Za-z]+)?(?:-[A-Za-z]+)*)(?:-([\u0B80-\u0BFF]+))?",
            _replace_english_with_pause,
            s,
        )
        # 4. Ninada Tamil character normalization (preserve natural commas for breath phrasing; strip stray symbols)
        s = s.replace("\u0bd0", "ஓம்").replace("\u0bb6", "ஸ")
        s = re.sub(r"[?!।…]+", " ", s)
        s = re.sub(r"[.;:|—–()\[\]{}\"'“”‘’/\\\-]+", " ", s)
        s = "".join(ch for ch in s if ("\u0B80" <= ch <= "\u0BFF") or ch in (" ", ","))
        s = re.sub(r"\s*,\s*", ", ", s)
        s = re.sub(r",{2,}", ",", s)
        s = re.sub(r"\s+", " ", s).strip(" ,")
        if not re.search(r"[\u0B80-\u0BFF]", s):
            return ""
        return s

    def split_into_tts_clauses(
        self,
        text: str,
        *,
        max_clause_chars: int = 180,
        phone_lang: str = "ta",
    ) -> List[Tuple[str, float, str]]:
        """Split text into `(normalized_clause, pause_after_s, lang)` tuples for smooth Ninada streaming.

        Keeps all clauses of a Tamil/Tanglish utterance in the same `ta` speaker voice (no jarring
        mid-sentence timbre jumps) and uses native VITS comma pauses for 5+5 phone digit groups
        matching the caller's Tamil ('ta') or English ('en') digit style.
        """
        if not text or not text.strip():
            return []

        stripped = text.strip()
        utterance_lang = self._detect_clause_lang(stripped)
        if utterance_lang == "en":
            parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", stripped) if p.strip()]
            out_en: List[Tuple[str, float, str]] = []
            for p in parts:
                norm = self.normalize_clause(p, lang="en", phone_lang=phone_lang)
                if norm:
                    out_en.append((norm, 0.16, "en"))
            return out_en

        # Expand initials & numbers BEFORE splitting on '.' so initials ('V. பானு', 'S. K. Rahul')
        # and decimals (98.6) stay intact and phone digits use natural comma pauses in the caller's style.
        expanded = expand_initials_for_tamil_tts(stripped)
        expanded = expand_numbers_for_tamil_tts(expanded, phone_lang=phone_lang)
        expanded = re.sub(r"\s*\|\s*", ", ", expanded)
        tokens = re.split(r"([.?!।]+|\n+)", expanded)

        raw_segments: List[Tuple[str, float]] = []
        i = 0
        while i < len(tokens):
            seg = tokens[i].strip()
            delim = tokens[i + 1] if i + 1 < len(tokens) else ""
            i += 2
            if not seg:
                continue
            pause_s = 0.18 if delim else 0.0
            if len(seg) <= max_clause_chars:
                raw_segments.append((seg, pause_s))
            else:
                sub_clauses = split_into_prosody_clauses(seg, max_chars=max_clause_chars)
                for j, (sub, sub_pause) in enumerate(sub_clauses):
                    p = pause_s if j == len(sub_clauses) - 1 else min(sub_pause, 0.12)
                    raw_segments.append((sub, p))

        normalized: List[Tuple[str, float, str]] = []
        for seg, pause_s in raw_segments:
            norm = self.normalize_clause(seg, lang="ta", phone_lang=phone_lang)
            if norm:
                normalized.append((norm, pause_s, "ta"))
        return normalized

    def _encode_ninada_ids(self, cleaned_clause: str, lang: str) -> np.ndarray:
        assert self._vocabs is not None
        spec = self._vocabs[lang]
        c2i: Dict[str, int] = spec["char_to_id"]
        blank_id = int(spec["blank_id"])

        t = cleaned_clause.strip()
        if lang == "en":
            t = t.lower()
            if not t.endswith((".", "?", "!")):
                t = t + "."
        else:
            # Official Ninada v5.1.2 Studio Tamil sentence terminator (" . .") for crisp natural cadence
            stem = re.sub(r"[.,!?;\s]+$", "", t).strip()
            t = f"{stem} . ." if stem else t

        ids: List[int] = [blank_id]
        for ch in t:
            cid = c2i.get(ch)
            if cid is not None:
                ids.append(int(cid))
                ids.append(blank_id)
        if len(ids) <= 1:
            ids.extend([int(c2i.get(" ", spec.get("pad_id", 0))), blank_id])
        return np.array([ids], dtype=np.int64)

    @staticmethod
    def _compress_internal_pauses(
        wav: np.ndarray,
        sample_rate: int,
        *,
        max_pause_s: float = 0.24,
        keep_pause_s: float = 0.16,
        rms_thresh: float = 0.008,
    ) -> np.ndarray:
        """Shorten overly long internal dead-air pauses (>240ms) into calm ~160ms human breaths."""
        win = max(1, int(sample_rate * 0.015))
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
        """Apply Ninada DC blocker, trim leading/trailing dead air, normalize loudness, and fade edges smoothly."""
        w = np.asarray(wav, dtype=np.float32).reshape(-1)
        if w.size < 64:
            return w

        w, _ = _apply_dc_blocker_1pole(w, r=0.9965)

        nz = np.where(np.abs(w) > 0.006)[0]
        if nz.size > 256:
            pad_lead = int(sample_rate * 0.010)
            pad_trail = int(sample_rate * 0.020)
            start = max(0, int(nz[0]) - pad_lead)
            end = min(w.size, int(nz[-1]) + pad_trail)
            w = w[start:end]

        active = w[np.abs(w) > 0.005]
        rms = float(np.sqrt(np.mean(np.square(active if active.size > 64 else w))))
        if rms > 1e-4:
            # Ninada studio output averages ~0.11 RMS -> bring cleanly to ~0.24 RMS for loud clear WebRTC voice
            gain = min(5.0, 0.24 / rms)
            w = w * gain

        w = NinadaTTSService._compress_internal_pauses(w, sample_rate)

        thresh = 0.78
        ceiling = 0.96
        abs_w = np.abs(w)
        over = abs_w > thresh
        if np.any(over):
            w = w.copy()
            w[over] = np.sign(w[over]) * (
                thresh + (ceiling - thresh) * np.tanh((abs_w[over] - thresh) / (ceiling - thresh))
            )

        fade_in_len = min(192, w.size // 4)
        fade_out_len = min(256, w.size // 4)
        if fade_in_len > 4:
            t_in = np.linspace(0.0, math.pi, fade_in_len, dtype=np.float32)
            w[:fade_in_len] *= 0.5 * (1.0 - np.cos(t_in))
        if fade_out_len > 4:
            t_out = np.linspace(0.0, math.pi, fade_out_len, dtype=np.float32)
            w[-fade_out_len:] *= 0.5 * (1.0 + np.cos(t_out))
        return np.ascontiguousarray(w, dtype=np.float32)

    def _resolve_voice_and_tier(
        self,
        speaker_id: Optional[int],
        emotion_id: Optional[int],
    ) -> Tuple[str, str, int, int]:
        live = reload_env_settings()
        sid_val = live.tts_speaker_id if speaker_id is None else int(speaker_id)
        voice = "male" if sid_val == 1 else "female"
        emo_val = live.tts_emotion_id if emotion_id is None else int(emotion_id)
        # 0 = Fast Mobile iSTFTNet; 1 = Studio HiFi-GAN v1 (default)
        tier = "studio" if (emo_val == 1 and not self.settings.low_memory_mode) else "mobile"
        return voice, tier, sid_val, emo_val

    def _synthesize_single_clause(
        self,
        cleaned_clause: str,
        *,
        lang: str,
        voice: str,
        tier: str,
        length_scale: float,
    ) -> np.ndarray:
        sess = self._get_session(lang, voice, tier)
        input_ids = self._encode_ninada_ids(cleaned_clause, lang)
        # Official Ninada v5.1.2 scales: [length_scale, noise_scale, noise_scale_duration]
        # Slightly lower Tamil noise_scale (0.35) + Tanglish-adaptive pacing gives crisp, unhurried articulation.
        eff_ls = _effective_clause_length_scale(cleaned_clause, float(length_scale), lang)
        noise = 0.56 if lang == "en" else 0.35
        noise_dp = 0.616 if lang == "en" else 0.0
        scales = np.array([eff_ls, noise, noise_dp], dtype=np.float32)
        wav_out = sess.run(None, {"input_ids": input_ids, "scales": scales})[0]
        return np.asarray(wav_out, dtype=np.float32).reshape(-1)

    def synthesize_waveform_stream(
        self,
        text: str,
        *,
        chunk_frames: int = 6,
        first_chunk_frames: int = 10,
        speaker_id: Optional[int] = None,
        emotion_id: Optional[int] = None,
        length_scale: Optional[float] = None,
        phone_lang: str = "ta",
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Tuple[np.ndarray, int, float]]:
        """Stream 24 kHz float32 audio slices clause-by-clause using Ninada v5.1.2 ONNX.

        Because Ninada generates speech at ~0.17x RTF (Mobile iSTFTNet) / ~0.40x RTF (Studio HiFi-GAN),
        each clause finishes in ~150-500 ms and is emitted immediately in smooth ~480 ms slices for
        instant WebRTC playback with zero stalls.
        """
        _ = (chunk_frames, first_chunk_frames)
        if not text or not text.strip():
            raise TTSServiceError("Cannot synthesize empty text.")

        live = reload_env_settings()
        ls = float(length_scale) if length_scale is not None else float(live.tts_length_scale)
        ls = max(0.55, min(1.8, ls))
        voice, tier, _, _ = self._resolve_voice_and_tier(speaker_id, emotion_id)

        with self._lock:
            if not self.is_loaded:
                self.load(download_if_missing=True)

            clauses = self.split_into_tts_clauses(text.strip(), max_clause_chars=125, phone_lang=phone_lang)
            if not clauses:
                raise TTSServiceError("Input text contains no synthesizable characters after normalization.")

            # Slice large clause waveforms into ~0.48s WebRTC chunks so the DataChannel stays well under 64 KB
            slice_samples = int(self._sample_rate * 0.48)
            for idx, (clause_text, pause_s, lang) in enumerate(clauses):
                if cancel_check is not None and cancel_check():
                    return
                t0 = time.perf_counter()
                raw_wav = self._synthesize_single_clause(
                    clause_text,
                    lang=lang,
                    voice=voice,
                    tier=tier,
                    length_scale=ls,
                )
                if raw_wav.size < 64:
                    continue
                polished = self._polish_waveform(raw_wav, self._sample_rate)
                if idx < len(clauses) - 1 and pause_s > 0:
                    polished = np.concatenate(
                        [polished, np.zeros(int(self._sample_rate * pause_s), dtype=np.float32)]
                    )
                gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                pos = 0
                first_sub = True
                while pos < polished.size:
                    if cancel_check is not None and cancel_check():
                        return
                    end = min(polished.size, pos + slice_samples)
                    if polished.size - end < int(self._sample_rate * 0.12):
                        end = polished.size
                    chunk = np.ascontiguousarray(polished[pos:end], dtype=np.float32)
                    yield chunk, self._sample_rate, (gen_ms if first_sub else 0.0)
                    first_sub = False
                    pos = end

    def synthesize_waveform(
        self,
        text: str,
        *,
        unload_after: Optional[bool] = None,
        speaker_id: Optional[int] = None,
        emotion_id: Optional[int] = None,
        length_scale: Optional[float] = None,
        phone_lang: str = "ta",
        is_continuation: bool = False,
    ) -> Tuple[np.ndarray, int, float, str]:
        """Generate 24 kHz float32 Tamil / Tanglish / Indian English speech waveform via Ninada v5.1.2 ONNX."""
        if not text or not text.strip():
            raise TTSServiceError("Cannot synthesize empty text.")

        should_unload = self.settings.low_memory_mode if unload_after is None else unload_after
        live = reload_env_settings()
        ls = float(length_scale) if length_scale is not None else float(live.tts_length_scale)
        ls = max(0.55, min(1.8, ls))
        voice, tier, _, _ = self._resolve_voice_and_tier(speaker_id, emotion_id)

        with self._lock:
            if not self.is_loaded:
                self.load(download_if_missing=True)

            stripped_input = text.strip()
            normalized_clauses = self.split_into_tts_clauses(
                stripped_input, max_clause_chars=125, phone_lang=phone_lang
            )
            if not normalized_clauses:
                raise TTSServiceError(
                    "Input text contains no synthesizable Tamil or English characters after normalization."
                )

            t0 = time.perf_counter()
            audio_segments: List[np.ndarray] = []
            try:
                for idx, (clause_text, pause_s, lang) in enumerate(normalized_clauses):
                    wav = self._synthesize_single_clause(
                        clause_text,
                        lang=lang,
                        voice=voice,
                        tier=tier,
                        length_scale=ls,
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
                    "Out of memory during Ninada TTS synthesis. Enable Low-Memory Mode."
                ) from exc
            except Exception as exc:
                raise TTSServiceError(f"Ninada ONNX inference failed: {exc}") from exc
            finally:
                if should_unload:
                    self.unload()

            if not audio_segments:
                raise TTSServiceError("Ninada TTS produced empty audio output.")

            lead_pause_s = 0.005 if is_continuation else 0.010
            trail_pause_s = 0.070 if stripped_input.endswith((".", "?", "!", "।")) else 0.020
            lead_pad = np.zeros(int(self._sample_rate * lead_pause_s), dtype=np.float32)
            trail_pad = np.zeros(int(self._sample_rate * trail_pause_s), dtype=np.float32)
            full_waveform = np.concatenate([lead_pad, *audio_segments, trail_pad]).astype(np.float32)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            joined_norm = " ".join(c for c, _, _ in normalized_clauses)
            return full_waveform, self._sample_rate, round(elapsed_ms, 2), joined_norm

    def synthesize_wav(
        self,
        text: str,
        *,
        unload_after: Optional[bool] = None,
        speaker_id: Optional[int] = None,
        emotion_id: Optional[int] = None,
        length_scale: Optional[float] = None,
        phone_lang: str = "ta",
        is_continuation: bool = False,
    ) -> TTSResult:
        _, _, sid_val, emo_val = self._resolve_voice_and_tier(speaker_id, emotion_id)
        waveform, sr, gen_ms, normalized = self.synthesize_waveform(
            text,
            unload_after=unload_after,
            speaker_id=sid_val,
            emotion_id=emo_val,
            length_scale=length_scale,
            phone_lang=phone_lang,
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
PocketTamilTTSService = NinadaTTSService
RasaTamilTTSService = NinadaTTSService
MmsTamilTTSService = NinadaTTSService
RASA_SPEAKER_PRESETS = NINADA_VOICE_PRESETS
RASA_EMOTION_PRESETS = NINADA_TIER_PRESETS

_tts_instance: Optional[NinadaTTSService] = None


def get_tts_service() -> NinadaTTSService:
    global _tts_instance
    if _tts_instance is None:
        _tts_instance = NinadaTTSService()
    return _tts_instance
