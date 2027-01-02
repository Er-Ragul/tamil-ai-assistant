"""Real-time Streaming TTS Pre-processor for mixed Tamil/English & `gnumanth/ninada` v5.1.2.

Processes incremental text deltas (e.g., streaming LLM tokens) and yields ready-to-synthesize
`NinadaTTSClause` objects with ultra-low latency:

  1. Streaming Clause Boundary Splitter:
     Buffers incremental tokens safely (never splitting mid-SSML tag, mid-decimal, mid-domain,
     or mid-abbreviation) and flushes clauses at sentence terminators, SSML `<break>` / `</s>` /
     `</p>` boundaries, and long-clause soft prosody boundaries.
  2. Mixed Tamil & English Span Identifier (`identify_language_spans`):
     Classifies contiguous Tamil Unicode (`ta`), Latin/English (`en`), numeric (`num`),
     punctuation (`punct`), and Tanglish hyphenated compounds (`Docker-ல`, `API-க்கு`).
  3. Static Technical Lexicon Override (`TECHNICAL_LEXICON` + customizable overrides):
     Applies deterministic, Ninada-calibrated Tamil phonetic pronunciations for technical,
     AI/ML, Linux, cloud, networking, and brand terms before any fallback runs.
  4. `espeak-ng` Based G2P Fallback (`EspeakNGG2PFallback` + `ipa_to_tamil_phonetics`):
     For unknown words not covered by the static lexicon, invokes `espeak-ng --ipa` (with
     LRU caching and graceful degradation when `espeak-ng` is absent) and maps IPA phonemes
     into Ninada-calibrated Tamil Unicode (single-Aytham rule for VITS clarity).
  5. SSML Handling for `gnumanth/ninada` (`ssml_mode="ninada"` or `"strip"`):
     Translates `<break>`, `<prosody rate=...>`, `<sub alias=...>`, `<say-as>`, and
     `<phoneme alphabet="ipa" ph=...>` into Ninada-native text, `pause_after_s`, and
     `length_scale_multiplier`, stripping all residual XML/SSML tags cleanly.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import html
import logging
import re
import shutil
import subprocess
import threading
import unicodedata
from typing import Any, AsyncIterator, Callable, Dict, Iterable, Iterator, List, Literal, Optional, Sequence, Tuple

from app.services.tanglish_phonetics import (
    TANGLISH_LEXICON,
    transliterate_english_word_for_ninada,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

SpanLang = Literal["ta", "en", "num", "punct", "mixed"]
SSMLMode = Literal["ninada", "strip"]


@dataclass(frozen=True)
class LanguageSpan:
    """A contiguous language-classified span inside a clause."""

    text: str
    lang: SpanLang
    start: int
    end: int
    tamil_suffix: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "lang": self.lang,
            "start": self.start,
            "end": self.end,
            "tamil_suffix": self.tamil_suffix,
        }


@dataclass
class NinadaTTSClause:
    """Ready-to-synthesize streaming clause formatted for `gnumanth/ninada` v5.1.2 ONNX."""

    raw_text: str
    ninada_text: str
    lang: Literal["ta", "en"]
    spans: List[LanguageSpan] = field(default_factory=list)
    pause_after_s: float = 0.24
    length_scale_multiplier: float = 1.0
    lexicon_hits: List[str] = field(default_factory=list)
    g2p_fallbacks: Dict[str, Dict[str, str]] = field(default_factory=dict)
    ssml_directives: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "ninada_text": self.ninada_text,
            "lang": self.lang,
            "spans": [s.to_dict() for s in self.spans],
            "pause_after_s": round(self.pause_after_s, 3),
            "length_scale_multiplier": round(self.length_scale_multiplier, 3),
            "lexicon_hits": list(self.lexicon_hits),
            "g2p_fallbacks": dict(self.g2p_fallbacks),
            "ssml_directives": list(self.ssml_directives),
        }


# ---------------------------------------------------------------------------
# 1. Static Technical Lexicon Override (Ninada-Calibrated Tamil Phonetics)
# ---------------------------------------------------------------------------

TECHNICAL_LEXICON: Dict[str, str] = {
    # AI / ML / Speech / NLP
    "ai": "ஏ ஐ",
    "ml": "எம் எல்",
    "nlp": "என் எல் பி",
    "llm": "எல் எல் எம்",
    "llms": "எல் எல் எம்ஸ்",
    "rag": "ராக்",
    "stt": "எஸ் டி டி",
    "tts": "டி டி எஸ்",
    "vad": "வி ஏ டி",
    "g2p": "ஜி டூ பி",
    "ipa": "ஐ பி ஏ",
    "ssml": "எஸ் எஸ் எம் எல்",
    "asr": "ஏ எஸ் ஆர்",
    "vits": "விட்ஸ்",
    "onnx": "ஆனிக்ஸ்",
    "onnxruntime": "ஆனிக்ஸ் ரன்டைம்",
    "faiss": "ஃபெய்ஸ்",
    "qdrant": "க்யூட்ரன்ட்",
    "gguf": "ஜி ஜி யூ எஃப்",
    "ggml": "ஜி ஜி எம் எல்",
    "cuda": "கூடா",
    "cudnn": "கூ டி என் என்",
    "vram": "வி ராம்",
    "tpu": "டி பி யூ",
    "npu": "என் பி யூ",
    "gpu": "ஜி பி யூ",
    "cpu": "சி பி யூ",
    "ram": "ராம்",
    "rom": "ரோம்",
    "kv": "கே வி",
    "espeak": "ஈஸ்பீக்",
    "espeak-ng": "ஈஸ்பீக் என் ஜி",
    "ninada": "நினாதா",
    "tinyasr": "டைனி ஏ எஸ் ஆர்",
    "gemma": "ஜெம்மா",
    "qwen": "க்வென்",
    "llama": "லாமா",
    "llamacpp": "லாமா சி பி பி",
    "pytorch": "பைடார்ச்",
    "tensorflow": "டென்சர்ஃப்ளோ",
    "numpy": "நம்பை",
    "scipy": "சைபை",
    "silero": "சிலெரோ",
    "parakeet": "பாரகீட்",
    "huggingface": "ஹக்கிங்ஃபேஸ்",
    "tokenizer": "டோக்கனைசர்",
    "embedding": "எம்பெடிங்",
    "embeddings": "எம்பெடிங்க்ஸ்",
    "vector": "வெக்டர்",
    "vectors": "வெக்டர்ஸ்",
    "inference": "இன்ஃபரன்ஸ்",
    "latency": "லேட்டன்சி",
    "quantization": "குவான்டைசேஷன்",
    "int4": "இன்ட் ஃபோர்",
    "int8": "இன்ட் எய்ட்",
    "fp16": "எஃப் பி சிக்ஸ்டீன்",
    "fp32": "எஃப் பி தர்ட்டி டூ",
    "simd": "சிம்ட்",
    "wasm": "வாசம்",
    "wasmtime": "வாசம்டைம்",
    # Web / APIs / Protocols / Data Formats
    "api": "ஏ பி ஐ",
    "apis": "ஏ பி ஐஸ்",
    "rest": "ரெஸ்ட்",
    "graphql": "கிராஃப் க்யூ எல்",
    "grpc": "ஜி ஆர் பி சி",
    "http": "எச் டி டி பி",
    "https": "எச் டி டி பி எஸ்",
    "ws": "டபிள்யூ எஸ்",
    "wss": "டபிள்யூ எஸ் எஸ்",
    "websocket": "வெப்சாக்கெட்",
    "websockets": "வெப்சாக்கெட்ஸ்",
    "webhook": "வெப்ஹுக்",
    "webhooks": "வெப்ஹுக்ஸ்",
    "json": "ஜேசான்",
    "jsonl": "ஜேசான் எல்",
    "yaml": "யாமல்",
    "toml": "டோமல்",
    "xml": "எக்ஸ் எம் எல்",
    "html": "எச் டி எம் எல்",
    "css": "சி எஸ் எஸ்",
    "csv": "சி எஸ் வி",
    "sql": "எஸ் க்யூ எல்",
    "nosql": "நோ எஸ் க்யூ எல்",
    "sqlite": "எஸ் க்யூ லைட்",
    "postgres": "போஸ்ட்க்ரெஸ்",
    "postgresql": "போஸ்ட்க்ரெஸ் க்யூ எல்",
    "mysql": "மை எஸ் க்யூ எல்",
    "mongodb": "மாங்கோ டி பி",
    "redis": "ரெடிஸ்",
    "oauth": "ஓ ஆத்",
    "jwt": "ஜே டபிள்யூ டி",
    "ssl": "எஸ் எஸ் எல்",
    "tls": "டி எல் எஸ்",
    "ssh": "எஸ் எஸ் எச்",
    "dns": "டி என் எஸ்",
    "tcp": "டி சி பி",
    "udp": "யூ டி பி",
    "ip": "ஐ பி",
    "ipv4": "ஐ பி வி ஃபோர்",
    "ipv6": "ஐ பி வி சிக்ஸ்",
    "url": "யூ ஆர் எல்",
    "uri": "யூ ஆர் ஐ",
    "cors": "கோர்ஸ்",
    "vpn": "வி பி என்",
    "lan": "லான்",
    "wan": "வான்",
    "localhost": "லோக்கல்ஹோஸ்ட்",
    # DevOps / Cloud / Linux / Programming
    "docker": "டாக்கர்",
    "dockerfile": "டாக்கர்ஃபைல்",
    "kubernetes": "கூபர்நெட்டிஸ்",
    "k8s": "கே எய்ட் எஸ்",
    "kubectl": "க்யூப் கண்ட்ரோல்",
    "helm": "ஹெல்ம்",
    "nginx": "என்ஜின்க்ஸ்",
    "apache": "அப்பாச்சி",
    "caddy": "கேடி",
    "aws": "ஏ டபிள்யூ எஸ்",
    "gcp": "ஜி சி பி",
    "azure": "அஷ்யூர்",
    "n8n": "என் எய்ட் என்",
    "fastapi": "ஃபாஸ்ட் ஏ பி ஐ",
    "uvicorn": "யூவிகார்ன்",
    "pydantic": "பைடான்டிக்",
    "pytest": "பைடெஸ்ட்",
    "asyncio": "அசின்க் ஐ ஓ",
    "python": "பைத்தான்",
    "typescript": "டைப்ஸ்கிரிப்ட்",
    "javascript": "ஜாவாஸ்கிரிப்ட்",
    "nodejs": "நோட் ஜே எஸ்",
    "react": "ரியாக்ட்",
    "vite": "வீட்",
    "npm": "என் பி எம்",
    "pip": "பிப்",
    "venv": "வி என்வ்",
    "git": "கிட்",
    "github": "கிட்ஹப்",
    "gitlab": "கிட்லேப்",
    "ci": "சி ஐ",
    "cd": "சி டி",
    "cli": "சி எல் ஐ",
    "sdk": "எஸ் டி கே",
    "ide": "ஐ டி ஈ",
    "gui": "ஜி யூ ஐ",
    "ui": "யூ ஐ",
    "ux": "யூ எக்ஸ்",
    "os": "ஓ எஸ்",
    "linux": "லினக்ஸ்",
    "debian": "டெபியன்",
    "ubuntu": "உபுண்டு",
    "systemd": "சிஸ்டம் டி",
    "systemctl": "சிஸ்டம் கண்ட்ரோல்",
    "journalctl": "ஜர்னல் கண்ட்ரோல்",
    "sudo": "சூடோ",
    "chmod": "சி எச் மாட்",
    "chown": "சி எச் ஓன்",
    "mkdir": "எம் கே டி ஐ ஆர்",
    "lspci": "எல் எஸ் பி சி ஐ",
    "lsusb": "எல் எஸ் யூ எஸ் பி",
    "grep": "க்ரெப்",
    "regex": "ரெஜெக்ஸ்",
    "cron": "க்ரான்",
    "nvme": "என் வி எம் ஈ",
    "ssd": "எஸ் எஸ் டி",
    "hdd": "எச் டி டி",
    "nvidia": "என்விடியா",
    "geforce": "ஜீஃபோர்ஸ்",
    "rtx": "ஆர் டி எக்ஸ்",
    "gtx": "ஜி டி எக்ஸ்",
    "amd": "ஏ எம் டி",
    "intel": "இன்டெல்",
    "khz": "கிலோ ஹெர்ட்ஸ்",
    "mhz": "மெகா ஹெர்ட்ஸ்",
    "ghz": "ஜிகா ஹெர்ட்ஸ்",
    "pcm": "பி சி எம்",
    "wav": "வேவ்",
    "mp3": "எம் பி த்ரீ",
    "ogg": "ஆக்",
    "opus": "ஓபஸ்",
    "rtf": "ஆர் டி எஃப்",
    "ttfa": "டி டி எஃப் ஏ",
    "ttft": "டி டி எஃப் டி",
    "hitl": "எச் ஐ டி எல்",
}


# ---------------------------------------------------------------------------
# 2. IPA -> Ninada-Calibrated Tamil Unicode Converter (for espeak-ng & <phoneme>)
# ---------------------------------------------------------------------------

# Tamil vowel signs (உயிர்மெய் signs) attached to a consonant base
_TA_INDEP_VOWEL: Dict[str, str] = {
    "a": "அ", "aa": "ஆ", "i": "இ", "ii": "ஈ", "u": "உ", "uu": "ஊ",
    "e": "எ", "ee": "ஏ", "ai": "ஐ", "o": "ஒ", "oo": "ஓ", "au": "ஔ",
}
_TA_MATRA: Dict[str, str] = {
    "a": "", "aa": "ா", "i": "ி", "ii": "ீ", "u": "ு", "uu": "ூ",
    "e": "ெ", "ee": "ே", "ai": "ை", "o": "ொ", "oo": "ோ", "au": "ௌ",
}
_TA_PULLI = "்"

# Ordered longest-first IPA -> (kind, token) table calibrated for Indian-English Tamil TTS
_IPA_PHONEME_TABLE: Tuple[Tuple[str, str, str], ...] = (
    # Diphthongs & long vowels
    ("aɪə", "V", "ai"),
    ("aʊə", "V", "au"),
    ("eɪ", "V", "ee"),
    ("aɪ", "V", "ai"),
    ("ɔɪ", "V", "oo"),
    ("aʊ", "V", "au"),
    ("oʊ", "V", "oo"),
    ("əʊ", "V", "oo"),
    ("ɪə", "V", "ii"),
    ("eə", "V", "ee"),
    ("ʊə", "V", "uu"),
    ("iː", "V", "ii"),
    ("uː", "V", "uu"),
    ("ɑː", "V", "aa"),
    ("ɔː", "V", "aa"),
    ("ɜː", "V", "e"),
    ("ɝ", "V", "e"),
    ("ɚ", "V", "a"),
    ("oː", "V", "oo"),
    ("eː", "V", "ee"),
    ("aː", "V", "aa"),
    # Affricates
    ("tʃ", "C", "ச"),
    ("t͡ʃ", "C", "ச"),
    ("dʒ", "C", "ஜ"),
    ("d͡ʒ", "C", "ஜ"),
    ("ts", "C", "ச"),
    # Short vowels
    ("i", "V", "i"),
    ("ɪ", "V", "i"),
    ("e", "V", "e"),
    ("ɛ", "V", "e"),
    ("æ", "V", "aa"),
    ("a", "V", "a"),
    ("ɑ", "V", "aa"),
    ("ɒ", "V", "aa"),
    ("ɔ", "V", "o"),
    ("o", "V", "o"),
    ("ʊ", "V", "u"),
    ("u", "V", "u"),
    ("ʌ", "V", "a"),
    ("ə", "V", "a"),
    ("ɐ", "V", "a"),
    ("ɜ", "V", "e"),
    # Consonants
    ("ŋ", "C", "ங"),
    ("ɲ", "C", "ஞ"),
    ("ɳ", "C", "ண"),
    ("ʈ", "C", "ட"),
    ("ɖ", "C", "ட"),
    ("ɭ", "C", "ள"),
    ("ɻ", "C", "ழ"),
    ("ʃ", "C", "ஷ"),
    ("ʒ", "C", "ஷ"),
    ("θ", "C", "த"),
    ("ð", "C", "த"),
    ("ɹ", "C", "ர"),
    ("ɾ", "C", "ர"),
    ("r", "C", "ர"),
    ("l", "C", "ல"),
    ("ɫ", "C", "ல"),
    ("p", "C", "ப"),
    ("b", "C", "ப"),
    ("t", "C", "ட"),
    ("d", "C", "ட"),
    ("k", "C", "க"),
    ("ɡ", "C", "க"),
    ("g", "C", "க"),
    ("f", "C", "ஃப"),
    ("v", "C", "வ"),
    ("w", "C", "வ"),
    ("s", "C", "ச"),
    ("z", "C", "ஸ"),
    ("h", "C", "ஹ"),
    ("m", "C", "ம"),
    ("n", "C", "ன"),
    ("j", "C", "ய"),
)

_IPA_STRIP_RE = re.compile(r"[ˈˌːˑ̩̯ʰʲʷʼʔ()\[\]/\.\-_|‿\u0300-\u036F]+")


def ipa_to_tamil_phonetics(ipa_text: str) -> str:
    """Convert an IPA phoneme string (e.g. from `espeak-ng --ipa` or SSML `<phoneme>`) into Ninada Tamil Unicode.

    Enforces Ninada's single-Aytham (`ஃப`) clarity rule per word so VITS never slurs.
    """
    raw = (ipa_text or "").strip()
    if not raw:
        return ""

    words_out: List[str] = []
    for raw_word in re.split(r"\s+", raw):
        # Preserve length mark `ː` during lookup, strip stress marks (`ˈ`, `ˌ`) & brackets
        w = re.sub(r"[ˈˌ()\[\]/\.\-_|‿]+", "", raw_word)
        if not w:
            continue
        tokens: List[Tuple[str, str]] = []
        i = 0
        n = len(w)
        while i < n:
            matched = False
            for sym, kind, val in _IPA_PHONEME_TABLE:
                if w.startswith(sym, i):
                    tokens.append((kind, val))
                    i += len(sym)
                    matched = True
                    break
            if not matched:
                i += 1

        if not tokens:
            continue

        # Synthesize Tamil உயிர்மெய் syllables from (C|V) token stream
        out_chars: List[str] = []
        aytham_used = False
        idx = 0
        m = len(tokens)
        while idx < m:
            kind, val = tokens[idx]
            if kind == "V":
                out_chars.append(_TA_INDEP_VOWEL.get(val, "அ"))
                idx += 1
                continue

            cons = val
            if cons == "ஃப":
                if aytham_used:
                    cons = "ப"
                else:
                    aytham_used = True

            if idx + 1 < m and tokens[idx + 1][0] == "V":
                v_key = tokens[idx + 1][1]
                out_chars.append(cons + _TA_MATRA.get(v_key, ""))
                idx += 2
            else:
                out_chars.append(cons + _TA_PULLI)
                idx += 1

        tamil_word = unicodedata.normalize("NFC", "".join(out_chars))
        if tamil_word:
            words_out.append(tamil_word)

    return " ".join(words_out)


# ---------------------------------------------------------------------------
# 3. espeak-ng Based G2P Fallback (with Bounded LRU Cache & Graceful Degrade)
# ---------------------------------------------------------------------------

_GRAPHEME_RULES: Tuple[Tuple[str, str, str], ...] = (
    # Digraphs & trigraphs (longest first)
    ("tion", "C", "ஷன"),
    ("sion", "C", "ஷன"),
    ("tch", "C", "ச"),
    ("ph", "C", "ஃப"),
    ("sh", "C", "ஷ"),
    ("ch", "C", "ச"),
    ("th", "C", "த"),
    ("ng", "C", "ங"),
    ("ck", "C", "க"),
    ("qu", "C", "கவ"),
    ("ee", "V", "ii"),
    ("oo", "V", "uu"),
    ("ai", "V", "ai"),
    ("ay", "V", "ee"),
    ("ea", "V", "ii"),
    ("ou", "V", "au"),
    ("ow", "V", "oo"),
    ("oi", "V", "oo"),
    ("au", "V", "aa"),
    # Single letters
    ("a", "V", "a"),
    ("e", "V", "e"),
    ("i", "V", "i"),
    ("o", "V", "o"),
    ("u", "V", "u"),
    ("y", "V", "i"),
    ("b", "C", "ப"),
    ("c", "C", "க"),
    ("d", "C", "ட"),
    ("f", "C", "ஃப"),
    ("g", "C", "க"),
    ("h", "C", "ஹ"),
    ("j", "C", "ஜ"),
    ("k", "C", "க"),
    ("l", "C", "ல"),
    ("m", "C", "ம"),
    ("n", "C", "ன"),
    ("p", "C", "ப"),
    ("q", "C", "க"),
    ("r", "C", "ர"),
    ("s", "C", "ச"),
    ("t", "C", "ட"),
    ("v", "C", "வ"),
    ("w", "C", "வ"),
    ("x", "C", "ஸ"),
    ("z", "C", "ஸ"),
)


def orthographic_english_to_tamil(word: str) -> str:
    """Deterministic grapheme-to-Tamil fallback for unseen coined words when espeak-ng & CMUdict miss."""
    w = re.sub(r"[^a-z]", "", (word or "").lower())
    if not w:
        return ""
    # Initial 'x' sounds like 'z' ("Xylophone"), medial/final 'x' sounds like 'ks' ("Zorblax")
    if len(w) > 1 and w.startswith("x"):
        w = "z" + w[1:]
    w = w.replace("x", "ks")

    tokens: List[Tuple[str, str]] = []
    i = 0
    n = len(w)
    while i < n:
        matched = False
        for grapheme, kind, val in _GRAPHEME_RULES:
            if w.startswith(grapheme, i):
                if kind == "C" and len(val) > 1 and val != "ஃப":
                    for ch in val:
                        tokens.append(("C", ch))
                else:
                    tokens.append((kind, val))
                i += len(grapheme)
                matched = True
                break
        if not matched:
            i += 1

    out_chars: List[str] = []
    aytham_used = False
    idx = 0
    m = len(tokens)
    while idx < m:
        kind, val = tokens[idx]
        if kind == "V":
            out_chars.append(_TA_INDEP_VOWEL.get(val, "அ"))
            idx += 1
            continue
        cons = val
        if cons == "ஃப":
            if aytham_used:
                cons = "ப"
            else:
                aytham_used = True
        if idx + 1 < m and tokens[idx + 1][0] == "V":
            out_chars.append(cons + _TA_MATRA.get(tokens[idx + 1][1], ""))
            idx += 2
        else:
            out_chars.append(cons + _TA_PULLI)
            idx += 1
    return unicodedata.normalize("NFC", "".join(out_chars))


class EspeakNGG2PFallback:
    """`espeak-ng` IPA grapheme-to-phoneme fallback for unknown English/tech words.

    - Uses `espeak-ng -q --ipa=3 -v <voice>` when the binary is installed.
    - Caches results in a thread-safe bounded LRU cache (`max_cache_size=1024`).
    - Supports an injectable `runner(word, voice) -> str` for deterministic testing.
    - Gracefully falls back to `transliterate_english_word_for_ninada` when `espeak-ng`
      is unavailable on the host so TTS streaming never stalls or crashes.
    """

    def __init__(
        self,
        *,
        voice: str = "en-us",
        executable: Optional[str] = None,
        timeout_seconds: float = 1.5,
        max_cache_size: int = 1024,
        runner: Optional[Callable[[str, str], str]] = None,
    ) -> None:
        self.voice = voice
        self.timeout_seconds = max(0.2, float(timeout_seconds))
        self.max_cache_size = max(32, int(max_cache_size))
        self._runner = runner
        self._executable = executable or shutil.which("espeak-ng") or shutil.which("espeak")
        self._lock = threading.RLock()
        self._cache: "OrderedDict[Tuple[str, str], Tuple[str, str, str]]" = OrderedDict()

    @property
    def is_espeak_available(self) -> bool:
        return self._runner is not None or bool(self._executable)

    def _run_espeak_ipa(self, word: str, voice: str) -> str:
        if self._runner is not None:
            return (self._runner(word, voice) or "").strip()
        if not self._executable:
            return ""
        try:
            proc = subprocess.run(
                [self._executable, "-q", "--ipa=3", "-v", voice, "--", word],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            if proc.returncode != 0:
                return ""
            # espeak-ng `--ipa=3` separates phonemes with '_' — collapse them cleanly
            ipa_line = " ".join(ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip())
            return ipa_line.replace("_", "").strip()
        except Exception as exc:
            logger.debug("espeak-ng G2P call failed for %r (%s); falling back to rule G2P.", word, exc)
            return ""

    def word_to_tamil(self, word: str, *, voice: Optional[str] = None) -> Tuple[str, str, str]:
        """Convert an unknown English word to `(tamil_phonetic, ipa, source)`.

        `source` is `"espeak-ng"` when espeak-ng IPA succeeded, else `"cmudict_fallback"`.
        """
        clean = (word or "").strip()
        if not clean:
            return "", "", "empty"
        use_voice = voice or self.voice
        cache_key = (clean.lower(), use_voice)

        with self._lock:
            hit = self._cache.get(cache_key)
            if hit is not None:
                self._cache.move_to_end(cache_key)
                return hit

        ipa = self._run_espeak_ipa(clean, use_voice)
        if ipa:
            ta_text = ipa_to_tamil_phonetics(ipa)
            if ta_text:
                result = (ta_text, ipa, "espeak-ng")
                self._store_cache(cache_key, result)
                return result

        fallback_ta = transliterate_english_word_for_ninada(
            clean,
            fallback_fn=orthographic_english_to_tamil,
        )
        if not any("\u0B80" <= ch <= "\u0BFF" for ch in fallback_ta):
            fallback_ta = orthographic_english_to_tamil(clean)
        result = (fallback_ta, ipa, "cmudict_fallback")
        self._store_cache(cache_key, result)
        return result

    def _store_cache(self, key: Tuple[str, str], val: Tuple[str, str, str]) -> None:
        with self._lock:
            self._cache[key] = val
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_cache_size:
                self._cache.popitem(last=False)


# ---------------------------------------------------------------------------
# 4. Mixed Tamil & English Span Identifier + Sandhi-Safe Conversion
# ---------------------------------------------------------------------------

# Matches:
#  1. Mixed Tanglish hyphenated compound (`Docker-ல`, `API-க்கு`, `GPU-ஓட`)
#  2. Contiguous Tamil Unicode words
#  3. Contiguous Latin/English/tech identifiers (`FastAPI`, `espeak-ng`, `HTTP/2`, `v5.1.2`)
#  4. Numbers with optional decimals/units (`9.8%`, `24kHz`, `2027`)
#  5. Punctuation
_SPAN_TOKEN_RE = re.compile(
    r"(?P<mixed>[A-Za-z][A-Za-z0-9_]*-[\u0B80-\u0BFF]+)"
    r"|(?P<ta>[\u0B80-\u0BFF]+(?:-[\u0B80-\u0BFF]+)?)"
    r"|(?P<en>[A-Za-z][A-Za-z0-9'+./_-]*[A-Za-z0-9]|[A-Za-z])"
    r"|(?P<num>\d+(?:[.,:]\d+)*%?)"
    r"|(?P<punct>[^\s\w\u0B80-\u0BFF]+)",
    re.UNICODE,
)

_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# Tamil Sandhi (புணர்ச்சி) helper for fusing English stem + Tamil suffix smoothly (`Docker-ல` -> `டாக்கர்ல`)
_TA_CONSONANT_SET = frozenset("கஙசஜஞடணதநனபமயரறலளழவஶஷஸஹ")
_TA_VOWEL_TO_MATRA: Dict[str, str] = {
    "அ": "", "ஆ": "ா", "இ": "ி", "ஈ": "ீ", "உ": "ு", "ஊ": "ூ",
    "எ": "ெ", "ஏ": "ே", "ஐ": "ை", "ஒ": "ொ", "ஓ": "ோ", "ஔ": "ௌ",
}


def _fuse_tamil_suffix(stem_ta: str, suffix_ta: str) -> str:
    """Fuse a Tamil case suffix onto a transliterated Tamil stem without harsh hyphen breaks."""
    stem = (stem_ta or "").strip()
    suf = (suffix_ta or "").strip()
    if not stem or not suf:
        return (stem + suf).strip()
    if stem.endswith(_TA_PULLI) and len(stem) >= 2 and stem[-2] in _TA_CONSONANT_SET:
        first = suf[0]
        if first in _TA_VOWEL_TO_MATRA:
            # Drop pulli and attach vowel matra: `அப்டேட்` + `ஆ` -> `அப்டேட்டா` / `அப்டேடா`
            return stem[:-1] + _TA_VOWEL_TO_MATRA[first] + suf[1:]
        if first in ("க", "ச", "த", "ப"):
            return stem + suf
    return stem + suf


def identify_language_spans(text: str) -> List[LanguageSpan]:
    """Identify contiguous Tamil (`ta`), English (`en`), mixed Tanglish (`mixed`), numeric (`num`),
    and punctuation (`punct`) spans inside `text`."""
    if not text:
        return []
    spans: List[LanguageSpan] = []
    for m in _SPAN_TOKEN_RE.finditer(text):
        kind = m.lastgroup
        raw = m.group(0)
        if kind == "mixed":
            en_part, ta_suffix = raw.split("-", 1)
            spans.append(
                LanguageSpan(
                    text=en_part,
                    lang="mixed",
                    start=m.start(),
                    end=m.end(),
                    tamil_suffix=ta_suffix,
                )
            )
        elif kind in ("ta", "en", "num", "punct"):
            spans.append(
                LanguageSpan(
                    text=raw,
                    lang=kind,  # type: ignore[arg-type]
                    start=m.start(),
                    end=m.end(),
                )
            )
    return spans


# ---------------------------------------------------------------------------
# 5. SSML Parser / Formatter for `gnumanth/ninada`
# ---------------------------------------------------------------------------

_SSML_BREAK_STRENGTH_S: Dict[str, float] = {
    "none": 0.0,
    "x-weak": 0.10,
    "weak": 0.18,
    "medium": 0.30,
    "strong": 0.50,
    "x-strong": 0.75,
}

_SSML_RATE_MULTIPLIER: Dict[str, float] = {
    "x-slow": 1.35,
    "slow": 1.20,
    "medium": 1.00,
    "default": 1.00,
    "fast": 0.85,
    "x-fast": 0.75,
}

_SSML_TAG_RE = re.compile(r"<(/?)([A-Za-z][A-Za-z0-9:_-]*)([^>]*)>", re.DOTALL)
_ATTR_RE = re.compile(r"""([A-Za-z_:][A-Za-z0-9_.:-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""")


def _parse_attrs(attr_str: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for m in _ATTR_RE.finditer(attr_str or ""):
        out[m.group(1).lower()] = html.unescape(m.group(2) if m.group(2) is not None else (m.group(3) or ""))
    return out


def _parse_break_seconds(attrs: Dict[str, str]) -> float:
    raw_time = (attrs.get("time") or "").strip().lower()
    if raw_time:
        m_ms = re.fullmatch(r"(\d+(?:\.\d+)?)\s*ms", raw_time)
        if m_ms:
            return max(0.0, min(2.5, float(m_ms.group(1)) / 1000.0))
        m_s = re.fullmatch(r"(\d+(?:\.\d+)?)\s*s", raw_time)
        if m_s:
            return max(0.0, min(2.5, float(m_s.group(1))))
    strength = (attrs.get("strength") or "medium").strip().lower()
    return _SSML_BREAK_STRENGTH_S.get(strength, 0.30)


def _parse_rate_multiplier(raw_rate: str) -> float:
    r = (raw_rate or "").strip().lower()
    if not r:
        return 1.0
    if r in _SSML_RATE_MULTIPLIER:
        return _SSML_RATE_MULTIPLIER[r]
    m_pct = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", r)
    if m_pct:
        pct = max(40.0, min(200.0, float(m_pct.group(1))))
        # Higher speech rate (%) -> smaller Ninada length_scale
        return round(max(0.65, min(1.60, 100.0 / pct)), 3)
    return 1.0


@dataclass
class _SSMLSegment:
    text: str
    pause_after_s: Optional[float] = None
    length_scale_multiplier: float = 1.0
    directives: List[str] = field(default_factory=list)


def parse_ssml_for_ninada(
    text: str,
    *,
    ssml_mode: SSMLMode = "ninada",
    target_lang: Literal["ta", "en"] = "ta",
) -> List[_SSMLSegment]:
    """Strip or translate SSML tags into Ninada-compatible text segments + pause/rate metadata.

    - In `ssml_mode="strip"`: removes all SSML/XML tags and unescapes HTML entities cleanly.
    - In `ssml_mode="ninada"`:
      * `<break time="..." / strength="..."/>` -> splits segment with exact `pause_after_s`.
      * `<prosody rate="...">...</prosody>` -> maps speaking rate to `length_scale_multiplier`.
      * `<sub alias="...">...</sub>` -> substitutes `alias`.
      * `<say-as interpret-as="characters|spell-out|digits|telephone">...</say-as>` -> spaces tokens cleanly.
      * `<phoneme ph="...">...</phoneme>` -> maps IPA to Tamil phonetics (for `ta` mode).
      * `</p>` and `</s>` -> emits clean clause breaks.
      * All other tags (`<speak>`, `<emphasis>`, `<voice>`, etc.) -> stripped cleanly.
    """
    if not text:
        return []
    if "<" not in text:
        return [_SSMLSegment(text=html.unescape(text))]

    if ssml_mode == "strip":
        stripped = _SSML_TAG_RE.sub(" ", text)
        stripped = re.sub(r"\s+", " ", html.unescape(stripped)).strip()
        return [_SSMLSegment(text=stripped, directives=["ssml:stripped"])] if stripped else []

    # Pre-process inline substitution tags cleanly (`<sub>`, `<say-as>`, `<phoneme>`)
    directives_global: List[str] = []

    def _repl_sub(m: re.Match[str]) -> str:
        attrs = _parse_attrs(m.group(1))
        alias = attrs.get("alias", "").strip()
        directives_global.append(f"sub:{alias}" if alias else "sub")
        return alias if alias else m.group(2)

    s = re.sub(r"<sub\b([^>]*)>(.*?)</sub>", _repl_sub, text, flags=re.IGNORECASE | re.DOTALL)

    def _repl_say_as(m: re.Match[str]) -> str:
        attrs = _parse_attrs(m.group(1))
        interp = (attrs.get("interpret-as") or "").strip().lower()
        inner = html.unescape(m.group(2)).strip()
        directives_global.append(f"say-as:{interp or 'text'}")
        if interp in ("characters", "spell-out", "verbatim"):
            return " ".join(ch for ch in inner if not ch.isspace())
        if interp in ("digits", "telephone", "number"):
            digits = [ch for ch in inner if ch.isdigit()]
            return " ".join(digits) if digits else inner
        return inner

    s = re.sub(r"<say-as\b([^>]*)>(.*?)</say-as>", _repl_say_as, s, flags=re.IGNORECASE | re.DOTALL)

    def _repl_phoneme(m: re.Match[str]) -> str:
        attrs = _parse_attrs(m.group(1))
        ph = (attrs.get("ph") or "").strip()
        inner = html.unescape(m.group(2)).strip()
        directives_global.append(f"phoneme:{ph}" if ph else "phoneme")
        if ph and target_lang == "ta":
            ta_ph = ipa_to_tamil_phonetics(ph)
            if ta_ph:
                return ta_ph
        return inner

    s = re.sub(r"<phoneme\b([^>]*)>(.*?)</phoneme>", _repl_phoneme, s, flags=re.IGNORECASE | re.DOTALL)

    # Walk remaining tags (`<break>`, `<prosody>`, `<p>`, `<s>`, `<speak>`, etc.) sequentially
    segments: List[_SSMLSegment] = []
    rate_stack: List[float] = [1.0]
    buf: List[str] = []
    cur_directives: List[str] = list(directives_global)
    pos = 0

    def _flush_buf(pause_override: Optional[float] = None) -> None:
        nonlocal cur_directives
        chunk = re.sub(r"\s+", " ", html.unescape("".join(buf))).strip()
        buf.clear()
        if chunk:
            segments.append(
                _SSMLSegment(
                    text=chunk,
                    pause_after_s=pause_override,
                    length_scale_multiplier=rate_stack[-1],
                    directives=list(cur_directives),
                )
            )
            cur_directives = []
        elif pause_override is not None and segments:
            prev = segments[-1]
            prev.pause_after_s = max(prev.pause_after_s or 0.0, pause_override)
            prev.directives.extend(cur_directives)
            cur_directives = []

    for m in _SSML_TAG_RE.finditer(s):
        if m.start() > pos:
            buf.append(s[pos : m.start()])
        is_close = m.group(1) == "/"
        tag = m.group(2).lower()
        attrs = _parse_attrs(m.group(3))

        if tag == "break" and not is_close:
            pause_s = _parse_break_seconds(attrs)
            cur_directives.append(f"break:{int(round(pause_s * 1000))}ms")
            _flush_buf(pause_override=pause_s)
        elif tag == "prosody":
            if not is_close:
                _flush_buf()
                mult = _parse_rate_multiplier(attrs.get("rate", ""))
                rate_stack.append(mult)
                if attrs.get("rate"):
                    cur_directives.append(f"prosody:rate={attrs['rate']}")
            else:
                _flush_buf()
                if len(rate_stack) > 1:
                    rate_stack.pop()
        elif tag in ("p", "s") and is_close:
            cur_directives.append(f"ssml:{tag}")
            _flush_buf(pause_override=0.32 if tag == "p" else 0.24)
        else:
            # Strip `<speak>`, `<emphasis>`, `<voice>`, `<audio>`, etc. cleanly
            if not is_close:
                cur_directives.append(f"strip:{tag}")
        pos = m.end()

    if pos < len(s):
        buf.append(s[pos:])
    _flush_buf()
    return segments


# ---------------------------------------------------------------------------
# 6. Streaming Real-Time Pre-processor for `gnumanth/ninada`
# ---------------------------------------------------------------------------

# Abbreviations / domains / decimals that must NOT trigger a premature sentence split
_NON_BREAKING_DOT_RE = re.compile(
    r"(?:"
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Jr|Sr|St|vs|etc|e\.g|i\.e|No|Fig|v\d+)\.$"
    r"|\d\.$"
    r")",
    re.IGNORECASE,
)

_SOFT_SPLIT_CONNECTORS_RE = re.compile(
    r"\s+(?=(?:ஆனா|ஆனால்|அதனால|அப்புறம்|மற்றும்|இல்லனா|இல்லைனா|அப்படியே|so|but|and|or)\b)",
    re.IGNORECASE,
)

_DIGIT_TO_TA_EN: Dict[str, str] = {
    "0": "ஜீரோ", "1": "ஒன்", "2": "டூ", "3": "த்ரீ", "4": "ஃபோர்",
    "5": "ஃபைவ்", "6": "சிக்ஸ்", "7": "செவன்", "8": "எய்ட்", "9": "நைன்",
}


class StreamingTTSPreprocessor:
    """Real-time streaming text pre-processor targeting `gnumanth/ninada` v5.1.2 TTS.

    Usage (push streaming from LLM deltas):
        pp = StreamingTTSPreprocessor(force_lang="ta")
        for token in llm_token_stream:
            for clause in pp.push(token):
                synthesize(clause.ninada_text, pause=clause.pause_after_s, rate_mult=clause.length_scale_multiplier)
        for clause in pp.flush():
            synthesize(clause.ninada_text, ...)
    """

    def __init__(
        self,
        *,
        force_lang: Optional[Literal["ta", "en"]] = "ta",
        ssml_mode: SSMLMode = "ninada",
        lexicon_overrides: Optional[Dict[str, str]] = None,
        g2p_fallback: Optional[EspeakNGG2PFallback] = None,
        min_clause_chars: int = 16,
        first_clause_min_chars: int = 12,
        max_clause_chars: int = 180,
    ) -> None:
        self.force_lang = force_lang
        self.ssml_mode: SSMLMode = ssml_mode
        self.min_clause_chars = max(4, int(min_clause_chars))
        self.first_clause_min_chars = max(4, int(first_clause_min_chars))
        self.max_clause_chars = max(40, int(max_clause_chars))

        # Static lexicon hierarchy: user overrides > TECHNICAL_LEXICON > TANGLISH_LEXICON
        self.lexicon: Dict[str, str] = {
            **TANGLISH_LEXICON,
            **TECHNICAL_LEXICON,
            **({k.strip().lower(): v for k, v in (lexicon_overrides or {}).items() if k.strip() and v}),
        }
        self.g2p = g2p_fallback or EspeakNGG2PFallback()

        self._buffer: str = ""
        self._emitted_count: int = 0

    def reset(self) -> None:
        self._buffer = ""
        self._emitted_count = 0

    # --- Real-time streaming API ---

    def push(self, token_chunk: str) -> List[NinadaTTSClause]:
        """Ingest a real-time text delta and emit any completed clauses immediately."""
        if not token_chunk:
            return []
        self._buffer += token_chunk
        raw_clauses = self._extract_ready_clauses(final=False)
        out: List[NinadaTTSClause] = []
        for raw_clause, pause_hint in raw_clauses:
            out.extend(self._format_clause_for_ninada(raw_clause, default_pause_s=pause_hint))
        return out

    def flush(self) -> List[NinadaTTSClause]:
        """Flush all remaining buffered text at end-of-stream."""
        raw_clauses = self._extract_ready_clauses(final=True)
        out: List[NinadaTTSClause] = []
        for raw_clause, pause_hint in raw_clauses:
            out.extend(self._format_clause_for_ninada(raw_clause, default_pause_s=pause_hint))
        self._buffer = ""
        return out

    def process_text(self, text: str) -> List[NinadaTTSClause]:
        """Convenience one-shot helper for a complete utterance."""
        self.reset()
        clauses = self.push(text)
        clauses.extend(self.flush())
        return clauses

    def process_stream(self, token_iter: Iterable[str]) -> Iterator[NinadaTTSClause]:
        """Synchronous streaming generator over token chunks."""
        self.reset()
        for chunk in token_iter:
            for clause in self.push(chunk):
                yield clause
        for clause in self.flush():
            yield clause

    async def process_async_stream(self, token_iter: AsyncIterator[str]) -> AsyncIterator[NinadaTTSClause]:
        """Async streaming generator over async LLM delta streams."""
        self.reset()
        async for chunk in token_iter:
            for clause in self.push(chunk):
                yield clause
        for clause in self.flush():
            yield clause

    # --- Incremental Clause Boundary Detection ---

    @staticmethod
    def _has_unclosed_ssml_tag(text: str) -> bool:
        """Return True if `text` ends with an incomplete `<...` tag or an unclosed inline tag (`<sub>`, `<say-as>`, `<phoneme>`)."""
        last_lt = text.rfind("<")
        last_gt = text.rfind(">")
        if last_lt > last_gt:
            return True
        for inline_tag in ("sub", "say-as", "phoneme"):
            opens = len(re.findall(rf"<{inline_tag}\b[^>]*>", text, flags=re.IGNORECASE))
            closes = len(re.findall(rf"</{inline_tag}\s*>", text, flags=re.IGNORECASE))
            if opens > closes:
                return True
        return False

    def _extract_ready_clauses(self, *, final: bool) -> List[Tuple[str, float]]:
        """Pull completed clauses from `self._buffer` while keeping incomplete tails buffered."""
        ready: List[Tuple[str, float]] = []
        buf = self._buffer

        while buf:
            if not final and self._has_unclosed_ssml_tag(buf):
                break

            min_chars = self.first_clause_min_chars if self._emitted_count == 0 else self.min_clause_chars

            # 1. Explicit SSML `<break .../>` or `</p>` / `</s>` boundary
            m_ssml = re.search(r"(<break\b[^>]*/>|</(?:p|s)\s*>)", buf, flags=re.IGNORECASE)
            if m_ssml is not None:
                cut = m_ssml.end()
                candidate = buf[:cut].strip()
                buf = buf[cut:].lstrip()
                if candidate:
                    ready.append((candidate, 0.28))
                    self._emitted_count += 1
                    continue

            # 2. Strong sentence boundary (`.`, `?`, `!`, `।`, newline) followed by whitespace/end
            split_pos: Optional[int] = None
            split_pause = 0.28
            for m in re.finditer(r"(\n+|[?!।]+(?=\s|$)|\.(?=\s|$))", buf):
                end_i = m.end()
                prefix = buf[:end_i].strip()
                if not prefix:
                    continue
                if m.group(0) == "." and _NON_BREAKING_DOT_RE.search(prefix):
                    continue
                # Don't split inside an unclosed `<prosody>` / inline tag if non-final
                if not final and self._has_unclosed_ssml_tag(prefix):
                    continue
                # Visible text length excluding SSML tags
                vis_len = len(_SSML_TAG_RE.sub("", prefix).strip())
                if vis_len >= min_chars or final or "\n" in m.group(0):
                    split_pos = end_i
                    split_pause = 0.30 if ("?" in m.group(0) or "!" in m.group(0) or "\n" in m.group(0)) else 0.26
                    break

            if split_pos is not None:
                candidate = buf[:split_pos].strip()
                buf = buf[split_pos:].lstrip()
                if candidate:
                    ready.append((candidate, split_pause))
                    self._emitted_count += 1
                    continue

            # 3. Soft clause boundary (`,`, `;`, `:`, or discourse connectors) when buffer grows long
            vis_buf_len = len(_SSML_TAG_RE.sub("", buf).strip())
            if vis_buf_len >= max(min_chars * 2, self.max_clause_chars // 2):
                m_comma = re.search(r"([,;:])(?=\s)", buf)
                if m_comma is not None and m_comma.end() >= min_chars:
                    prefix = buf[: m_comma.end()].strip()
                    if not self._has_unclosed_ssml_tag(prefix):
                        buf = buf[m_comma.end() :].lstrip()
                        ready.append((prefix, 0.20))
                        self._emitted_count += 1
                        continue

                m_conn = _SOFT_SPLIT_CONNECTORS_RE.search(buf, pos=min_chars)
                if m_conn is not None and m_conn.start() <= self.max_clause_chars:
                    prefix = buf[: m_conn.start()].strip()
                    if prefix and not self._has_unclosed_ssml_tag(prefix):
                        buf = buf[m_conn.start() :].lstrip()
                        ready.append((prefix, 0.18))
                        self._emitted_count += 1
                        continue

            # 4. Hard cap split on whitespace if a run-on clause exceeds `max_clause_chars`
            if vis_buf_len >= self.max_clause_chars:
                space_idx = buf.rfind(" ", 0, self.max_clause_chars)
                if space_idx > min_chars:
                    prefix = buf[:space_idx].strip()
                    if prefix and not self._has_unclosed_ssml_tag(prefix):
                        buf = buf[space_idx:].lstrip()
                        ready.append((prefix, 0.18))
                        self._emitted_count += 1
                        continue

            if final:
                tail = buf.strip()
                buf = ""
                if tail:
                    ready.append((tail, 0.16))
                    self._emitted_count += 1
            break

        self._buffer = buf
        return ready

    # --- Lexicon + espeak-ng G2P + Ninada Target Formatting ---

    def _convert_english_token_to_tamil(
        self,
        word: str,
        *,
        lexicon_hits: List[str],
        g2p_fallbacks: Dict[str, Dict[str, str]],
    ) -> str:
        """Convert a single English/tech token via: Static Lexicon -> CamelCase/Hyphen parts -> espeak-ng G2P."""
        clean = word.strip(".,!?;:\"'()[]{}")
        if not clean:
            return ""
        low = clean.lower()

        # 1. Exact static lexicon override (covers TECHNICAL_LEXICON + TANGLISH_LEXICON + user overrides)
        if low in self.lexicon:
            lexicon_hits.append(clean)
            return self.lexicon[low]

        # 2. Hyphenated / slashed / dotted technical tokens (e.g. `HTTP/2`, `CI/CD`, `os-release`, `v5.1`)
        if any(sep in clean for sep in ("/", "-", ".")):
            parts = [p for p in re.split(r"([/.\-])", clean) if p]
            converted_parts: List[str] = []
            for p in parts:
                if p == ".":
                    converted_parts.append("டாட்")
                elif p == "/":
                    converted_parts.append(" ")
                elif p == "-":
                    converted_parts.append(" ")
                elif p.isdigit():
                    converted_parts.append(" ".join(_DIGIT_TO_TA_EN.get(d, d) for d in p))
                else:
                    converted_parts.append(
                        self._convert_english_token_to_tamil(
                            p,
                            lexicon_hits=lexicon_hits,
                            g2p_fallbacks=g2p_fallbacks,
                        )
                    )
            return re.sub(r"\s+", " ", " ".join(converted_parts)).strip()

        # 3. CamelCase decomposition (e.g. `FastAPI` -> `Fast` + `API`, `PyTorch` -> `Py` + `Torch`)
        camel_parts = [p for p in _CAMEL_SPLIT_RE.split(clean) if p]
        if len(camel_parts) > 1:
            sub_out = [
                self._convert_english_token_to_tamil(
                    cp,
                    lexicon_hits=lexicon_hits,
                    g2p_fallbacks=g2p_fallbacks,
                )
                for cp in camel_parts
            ]
            return " ".join(x for x in sub_out if x)

        # 4. Short ALL-CAPS acronyms not in lexicon (e.g. `CORS`, `SIMD`, `VLAN` <= 4 chars) -> spell letters cleanly
        if clean.isupper() and clean.isalpha() and 2 <= len(clean) <= 4:
            letter_map = {
                "A": "ஏ", "B": "பீ", "C": "சி", "D": "டி", "E": "ஈ", "F": "எஃப்", "G": "ஜி",
                "H": "எச்", "I": "ஐ", "J": "ஜே", "K": "கே", "L": "எல்", "M": "எம்", "N": "என்",
                "O": "ஓ", "P": "பி", "Q": "க்யூ", "R": "ஆர்", "S": "எஸ்", "T": "டி", "U": "யூ",
                "V": "வி", "W": "டபிள்யூ", "X": "எக்ஸ்", "Y": "வை", "Z": "ஸெட்",
            }
            spelled = " ".join(letter_map.get(ch, ch) for ch in clean)
            g2p_fallbacks[clean] = {"tamil": spelled, "ipa": "", "source": "acronym_spell"}
            return spelled

        # 5. espeak-ng G2P fallback (with IPA -> Tamil phonetics + graceful CMUdict/rule degrade)
        ta_text, ipa, source = self.g2p.word_to_tamil(clean)
        g2p_fallbacks[clean] = {"tamil": ta_text, "ipa": ipa, "source": source}
        return ta_text

    def _convert_number_token_to_tamil(self, num_token: str) -> str:
        s = num_token.strip()
        is_pct = s.endswith("%")
        if is_pct:
            s = s[:-1]
        if "." in s:
            parts = s.split(".")
            spoken = " பாயிண்ட் ".join(
                " ".join(_DIGIT_TO_TA_EN.get(d, d) for d in p) for p in parts
            )
        else:
            spoken = " ".join(_DIGIT_TO_TA_EN.get(d, d) for d in s if d.isdigit())
        return f"{spoken} பர்சன்ட்".strip() if is_pct else spoken

    def _detect_target_lang(self, spans: Sequence[LanguageSpan]) -> Literal["ta", "en"]:
        if self.force_lang in ("ta", "en"):
            return self.force_lang
        has_ta = any(sp.lang in ("ta", "mixed") for sp in spans)
        if has_ta:
            return "ta"
        return "en" if any(sp.lang == "en" for sp in spans) else "ta"

    def _format_clause_for_ninada(self, raw_clause: str, *, default_pause_s: float) -> List[NinadaTTSClause]:
        prelim_lang: Literal["ta", "en"] = self.force_lang if self.force_lang in ("ta", "en") else (
            "ta" if any("\u0B80" <= ch <= "\u0BFF" for ch in raw_clause) else "en"
        )
        ssml_segments = parse_ssml_for_ninada(
            raw_clause,
            ssml_mode=self.ssml_mode,
            target_lang=prelim_lang,
        )
        out: List[NinadaTTSClause] = []

        for seg in ssml_segments:
            if not seg.text:
                continue
            spans = identify_language_spans(seg.text)
            if not spans:
                continue
            target_lang = self._detect_target_lang(spans)
            lexicon_hits: List[str] = []
            g2p_fallbacks: Dict[str, Dict[str, str]] = {}

            if target_lang == "en":
                # Pure English Ninada specialist (`en.onnx` / `en_female.onnx`)
                clean_en = re.sub(r"[^A-Za-z0-9.,!?;:'\- ]+", " ", seg.text)
                clean_en = re.sub(r"\s+", " ", clean_en).strip()
                if not re.search(r"[A-Za-z0-9]", clean_en):
                    continue
                out.append(
                    NinadaTTSClause(
                        raw_text=seg.text,
                        ninada_text=clean_en,
                        lang="en",
                        spans=spans,
                        pause_after_s=seg.pause_after_s if seg.pause_after_s is not None else default_pause_s,
                        length_scale_multiplier=seg.length_scale_multiplier,
                        lexicon_hits=lexicon_hits,
                        g2p_fallbacks=g2p_fallbacks,
                        ssml_directives=list(seg.directives),
                    )
                )
                continue

            # Tamil / Tanglish Ninada specialist (`ta.onnx` / `ta_female.onnx`)
            trailing_punct = ""
            m_end = re.search(r"([?!])\s*$", seg.text)
            if m_end:
                trailing_punct = m_end.group(1)

            rendered_parts: List[str] = []
            for sp in spans:
                if sp.lang == "ta":
                    rendered_parts.append(sp.text)
                elif sp.lang == "mixed":
                    stem_ta = self._convert_english_token_to_tamil(
                        sp.text,
                        lexicon_hits=lexicon_hits,
                        g2p_fallbacks=g2p_fallbacks,
                    )
                    rendered_parts.append(_fuse_tamil_suffix(stem_ta, sp.tamil_suffix))
                elif sp.lang == "en":
                    ta_word = self._convert_english_token_to_tamil(
                        sp.text,
                        lexicon_hits=lexicon_hits,
                        g2p_fallbacks=g2p_fallbacks,
                    )
                    if ta_word:
                        rendered_parts.append(ta_word)
                elif sp.lang == "num":
                    rendered_parts.append(self._convert_number_token_to_tamil(sp.text))
                elif sp.lang == "punct":
                    if "," in sp.text:
                        rendered_parts.append(",")

            joined = " ".join(p for p in rendered_parts if p)
            # Ninada Tamil vocabulary sanitization (pure Tamil Unicode + Aytham `ஃ` + `,` + optional terminal `?`/`!`)
            joined = joined.replace("\u0bd0", "ஓம்").replace("\u0bb6", "ஸ")
            joined = "".join(ch for ch in joined if ("\u0B80" <= ch <= "\u0BFF") or ch in (" ", ","))
            joined = re.sub(r"\s*,\s*", ", ", joined)
            joined = re.sub(r"(?:,\s*){2,}", ", ", joined)
            joined = re.sub(r"\s+", " ", joined).strip(" ,")
            if not re.search(r"[\u0B80-\u0BFF]", joined):
                continue
            if trailing_punct:
                joined = f"{joined}{trailing_punct}"

            out.append(
                NinadaTTSClause(
                    raw_text=seg.text,
                    ninada_text=unicodedata.normalize("NFC", joined),
                    lang="ta",
                    spans=spans,
                    pause_after_s=seg.pause_after_s if seg.pause_after_s is not None else default_pause_s,
                    length_scale_multiplier=seg.length_scale_multiplier,
                    lexicon_hits=lexicon_hits,
                    g2p_fallbacks=g2p_fallbacks,
                    ssml_directives=list(seg.directives),
                )
            )

        return out
