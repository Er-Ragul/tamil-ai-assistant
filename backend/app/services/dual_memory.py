"""Dual Memory Architecture for Tamil Voice AI (Local-First, Low-RAM).

Combines two complementary memory tiers:

1. Active Working Memory (`WorkingMemoryManager`):
   - Per-session bounded ring buffer (`deque(maxlen=max_turns)`, default 10 turns)
     holding immediate conversation context with LRU session eviction so RAM per
     process remains strictly O(active_sessions * max_turns).

2. Long-Term Episodic Memory (`FaissEpisodicStore`):
   - Lightweight local FAISS vector index (`IndexIDMap2(IndexFlatIP)`) storing ONLY
     compact L2-normalized float32 embeddings in RAM (~1.5 KB per episode at 384-d).
   - Disk-backed SQLite (WAL mode) storing full conversation turn text & metadata so
     historical transcripts are NEVER held in Python RAM and are fetched strictly by
     top-k FAISS IDs on demand.
   - Supports lazy-loading, atomic disk persistence, episode capacity pruning, and
     `unload()` for `LOW_MEMORY_MODE=true`.

3. Context-Gated Retrieval (`RetrievalGate` + `DualMemoryManager`):
   - Evaluates each user turn before querying FAISS:
       * Skips phatic/trivial turns and topics already covered in Active Working Memory.
       * Triggers on explicit recall/temporal/personal-fact cues (Tamil, Tanglish, English)
         or substantive context-gap topics outside the active 10-turn window.
   - Deduplicates against Active Working Memory, re-ranks by cosine similarity + recency
     decay, and formats a strictly token-budgeted context block for KV-cache-friendly
     injection without bloating RAM or overflowing `LLM_CONTEXT_LENGTH`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import faiss  # type: ignore[import-untyped]

    _HAS_FAISS = True
except Exception:  # pragma: no cover - fallback only if faiss-cpu is absent
    faiss = None  # type: ignore[assignment]
    _HAS_FAISS = False

from app.config import Settings, get_settings, reload_env_settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lightweight Tamil + Tanglish + English tokenization & phonetic projection
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[\u0B80-\u0BFF]+|[A-Za-z0-9]+(?:['_-][A-Za-z0-9]+)?")

_PHATIC_SKIP_SET = frozenset(
    {
        "hi", "hii", "hello", "hey", "ok", "okay", "k", "kk", "yes", "yeah", "yep",
        "yup", "no", "nope", "nah", "thanks", "thank", "thankyou", "thx", "bye",
        "goodbye", "goodnight", "gm", "gn", "cool", "nice", "fine", "great", "sure",
        "done", "stop", "cancel", "hmm", "hm", "uh", "um", "aha", "oh",
        "வணக்கம்", "ஹலோ", "ஹாய்", "சரி", "சரிங்க", "ஓகே", "ஆமா", "ஆமாங்க",
        "இல்ல", "இல்லை", "இல்லைங்க", "நன்றி", "நன்றிங்க", "பாய்", "வேண்டாம்",
        "வேணாம்", "போதும்", "புரியுது", "புரிஞ்சது", "சொல்லு", "சொல்லுங்க",
        "vanakkam", "sari", "saringa", "aama", "aamanga", "illa", "illai",
        "nandri", "vendaam", "venam", "pothum", "seri", "sollu", "sollunga",
    }
)

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "am", "be", "been", "being",
        "to", "of", "in", "on", "at", "for", "with", "about", "into", "from", "by",
        "as", "it", "its", "this", "that", "these", "those", "i", "me", "my", "mine",
        "you", "your", "yours", "we", "our", "he", "she", "they", "them", "their",
        "do", "does", "did", "done", "have", "has", "had", "can", "could", "will",
        "would", "should", "may", "might", "what", "when", "where", "which", "who",
        "how", "why", "and", "or", "but", "if", "so", "just", "very", "too", "also",
        "please", "pls", "tell", "say", "said", "talk", "talked", "give", "get",
        "now", "then", "here", "there", "up", "out", "all", "any", "some", "not",
        "en", "enna", "ennoda", "enaku", "enakku", "naan", "nee", "neenga", "unga",
        "ungala", "athu", "ithu", "antha", "intha", "la", "le", "ku", "kku", "da",
        "di", "pa", "ma", "nga", "thaan", "than", "illa", "iruku", "irukku", "irukka",
        "pannu", "panna", "pannung", "pannunga", "sollu", "sollunga", "konjam",
        "நான்", "என்", "எனக்கு", "என்னோட", "நீ", "நீங்க", "உங்க", "அது", "இது",
        "அந்த", "இந்த", "என்ன", "எப்படி", "எப்போ", "எங்கே", "ஒரு", "மற்றும்",
        "இருக்கு", "இருக்கா", "பண்ணு", "பண்ணுங்க", "சொல்லு", "சொல்லுங்க", "கொஞ்சம்",
        "தான்", "கூட", "மட்டும்", "இப்போ", "அப்போ", "எல்லாம்",
    }
)

# Explicit memory / temporal / personal-fact recall cues (English + Tamil + Tanglish)
_EXPLICIT_RECALL_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(remember|recall|remind me|last time|earlier|previously|before|yesterday|last week|last month)\b",
        r"\b(we talked|we discussed|i told you|you told me|did i mention|did i tell|did we|as i said)\b",
        r"\b(what is my|what's my|whats my|who am i|do you know my|my name|my favorite|my favourite|my job|my work|my birthday|my preference)\b",
        r"\b(nyabagam|gnabagam|ninaivu|munnadi|munnaadi|nethu|netru|pona thadavai|erkanave|already sonnen|sonnene|pesinome|en peru|en peyar|ennoda|enaku pidicha)\b",
        r"(ஞாபகம்|நினைவிருக்கா|நினைவு|முன்னாடி(?!யே)|முன்பு|போன\s*தடவை|நேத்து|நேற்று|அன்னைக்கு|ஏற்கனவே|சொன்னேனே|சொன்னேன்|பேசினோமே|என்\s*பேர்|என்\s*பெயர்|எனக்கு\s*பிடிச்ச|எனக்குப்\s*பிடிச்ச|மறுபடியும்\s*சொல்லு)",
    )
)

# Tamil Unicode -> Romanized phonetic mapping for cross-script Tamil <-> Tanglish matching
_TAMIL_VOWELS: Dict[str, str] = {
    "அ": "a", "ஆ": "aa", "இ": "i", "ஈ": "ii", "உ": "u", "ஊ": "uu",
    "எ": "e", "ஏ": "ee", "ஐ": "ai", "ஒ": "o", "ஓ": "oo", "ஔ": "au",
}
_TAMIL_CONSONANTS: Dict[str, str] = {
    "க": "k", "ங": "ng", "ச": "ch", "ஜ": "j", "ஞ": "nj", "ட": "t",
    "ண": "n", "த": "th", "ந": "n", "ன": "n", "ப": "p", "ம": "m",
    "ய": "y", "ர": "r", "ற": "r", "ல": "l", "ள": "l", "ழ": "zh",
    "வ": "v", "ஶ": "sh", "ஷ": "sh", "ஸ": "s", "ஹ": "h",
}
_TAMIL_VOWEL_SIGNS: Dict[str, str] = {
    "ா": "aa", "ி": "i", "ீ": "ii", "ு": "u", "ூ": "uu",
    "ெ": "e", "ே": "ee", "ை": "ai", "ொ": "o", "ோ": "oo", "ௌ": "au",
}
_TAMIL_PULLI = "்"

# Bilingual Tamil / Tanglish / English concept anchors so cross-lingual queries align cleanly
_CONCEPT_ANCHORS: Dict[str, str] = {}
for _concept, _terms in (
    ("name", ("name", "peru", "peyar", "பேர்", "பெயர்", "கூப்பிடு")),
    ("work", ("work", "job", "office", "company", "role", "engineer", "developer", "வேலை", "ஆபீஸ்", "கம்பெனி")),
    ("email", ("email", "mail", "gmail", "inbox", "மெயில்", "இமெயில்", "மின்னஞ்சல்", "இன்பாக்ஸ்")),
    ("food", ("food", "coffee", "tea", "biryani", "dosa", "idli", "lunch", "dinner", "breakfast", "காபி", "டீ", "சாப்பாடு", "உணவு", "பிரியாணி", "தோசை")),
    ("preference", ("favorite", "favourite", "prefer", "preference", "like", "love", "pidikkum", "pidicha", "பிடிக்கும்", "பிடிச்ச", "விருப்பம்")),
    ("home", ("home", "house", "address", "city", "chennai", "coimbatore", "madurai", "bangalore", "வீடு", "ஊர்", "சென்னை", "கோயம்புத்தூர்", "மதுரை")),
    ("family", ("family", "mom", "mother", "dad", "father", "brother", "sister", "wife", "husband", "son", "daughter", "குடும்பம்", "அம்மா", "அப்பா", "அண்ணன்", "தம்பி", "அக்கா", "தங்கை")),
    ("birthday", ("birthday", "bday", "dob", "born", "பிறந்தநாள்", "பிறந்த")),
    ("medical", ("doctor", "hospital", "appointment", "medicine", "fever", "clinic", "health", "டாக்டர்", "மருத்துவர்", "மருத்துவமனை", "அப்பாயிண்ட்மென்ட்", "மருந்து", "காய்ச்சல்")),
    ("travel", ("trip", "travel", "flight", "train", "bus", "hotel", "vacation", "tour", "பயணம்", "டிரிப்", "ரயில்", "விமானம்")),
    ("tech", ("server", "docker", "kubernetes", "python", "linux", "database", "faiss", "project", "deploy", "code", "api", "n8n", "புராஜெக்ட்", "சர்வர்")),
    ("schedule", ("meeting", "schedule", "reminder", "deadline", "tomorrow", "agenda", "plan", "மீட்டிங்", "திட்டம்", "நினைவூட்டல்", "நாளை", "நாளைக்கு")),
    ("phone", ("phone", "mobile", "number", "call", "contact", "போன்", "நம்பர்", "மொபைல்")),
    ("money", ("money", "budget", "salary", "price", "cost", "rent", "rupees", "பணம்", "சம்பளம்", "வாடகை", "ரூபாய்")),
):
    for _t in _terms:
        _CONCEPT_ANCHORS[_t] = f"__concept_{_concept}__"


def romanize_tamil(text: str) -> str:
    """Deterministic lightweight Tamil Unicode -> Romanized Tanglish transliterator."""
    if not text:
        return ""
    out: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in _TAMIL_VOWELS:
            out.append(_TAMIL_VOWELS[ch])
            i += 1
        elif ch in _TAMIL_CONSONANTS:
            base = _TAMIL_CONSONANTS[ch]
            if i + 1 < n:
                nxt = text[i + 1]
                if nxt == _TAMIL_PULLI:
                    out.append(base)
                    i += 2
                    continue
                if nxt in _TAMIL_VOWEL_SIGNS:
                    out.append(base + _TAMIL_VOWEL_SIGNS[nxt])
                    i += 2
                    continue
            out.append(base + "a")
            i += 1
        elif ch == _TAMIL_PULLI or ch in _TAMIL_VOWEL_SIGNS:
            i += 1
        else:
            out.append(ch.lower())
            i += 1
    return "".join(out)


def phonetic_skeleton(token: str) -> str:
    """Normalize Tamil/Tanglish/English phonetic variants (e.g. ragul/rahul/ராகுல் -> rkl, coffee/காபி -> kp)."""
    rom = romanize_tamil(token).lower()
    rom = re.sub(r"[^a-z0-9]", "", rom)
    if not rom:
        return ""
    # Normalize common Tanglish / Indian-English consonant & vowel equivalences
    s = rom
    for src, dst in (
        ("ph", "p"),
        ("th", "t"),
        ("ch", "s"),
        ("sh", "s"),
        ("zh", "l"),
        ("ng", "n"),
        ("nj", "n"),
        ("ck", "k"),
        ("qu", "k"),
        ("g", "k"),
        ("d", "t"),
        ("b", "p"),
        ("f", "p"),
        ("v", "w"),
        ("c", "k"),
        ("z", "s"),
        ("h", ""),
    ):
        s = s.replace(src, dst)
    # Collapse repeated letters and normalize vowels
    s = re.sub(r"([a-z0-9])\1+", r"\1", s)
    s = re.sub(r"[aeiou]+", "a", s)
    return s


def extract_content_tokens(text: str) -> List[str]:
    """Extract normalized non-stopword content tokens from Tamil/Tanglish/English text."""
    if not text:
        return []
    tokens: List[str] = []
    for raw in _WORD_RE.findall(text.lower()):
        tok = raw.strip("'-_")
        if not tok or len(tok) < 2:
            continue
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


def _estimate_tokens(text: str) -> int:
    """Fast token estimate calibrated for Gemma 4 / Qwen 3.5 tokenizers (Tamil ~0.46, ASCII ~0.28)."""
    if not text:
        return 0
    tamil_chars = sum(1 for ch in text if "\u0B80" <= ch <= "\u0BFF")
    other_chars = len(text) - tamil_chars
    return max(1, int(tamil_chars * 0.46 + other_chars * 0.28) + 4)


def _content_hash(user_text: str, assistant_text: str) -> str:
    norm_u = re.sub(r"\s+", " ", (user_text or "").strip().lower())
    norm_a = re.sub(r"\s+", " ", (assistant_text or "").strip().lower())
    return hashlib.sha256(f"{norm_u}\n{norm_a}".encode("utf-8")).hexdigest()[:24]


_EPISODIC_POLLUTION_RE = re.compile(
    r"(?:Email\s+Draft\s+for|let\s+me\s+know\s+the\s+specific\s+details|so\s+i\s+can\s+draft\s+it|"
    r"நீங்க\s+என்ன\s+சொல்ல\s+வர்றீங்கன்னு\s+சொல்லுங்க|நீங்க\s+என்ன\s+எழுதணும்னு\s+சொல்லுங்க|"
    r"நீங்க\s+என்ன\s+மாதிரி\s+email-ஐ\s+draft\s+பண்ணனும்னு\s+சொல்லுங்க)",
    re.IGNORECASE,
)


def _is_trivial_utterance(text: str) -> bool:
    cleaned = re.sub(r"[^\w\u0B80-\u0BFF\s]", " ", (text or "").strip().lower())
    words = [w for w in cleaned.split() if w]
    if not words:
        return True
    if len(words) <= 2 and all(w in _PHATIC_SKIP_SET for w in words):
        return True
    if len(cleaned.replace(" ", "")) <= 2:
        return True
    return False


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class TurnRecord:
    session_id: str
    user_text: str
    assistant_text: str
    timestamp: float = field(default_factory=time.time)
    persona: str = "GENERAL_ASSISTANT"
    turn_index: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return _content_hash(self.user_text, self.assistant_text)

    def to_messages(self) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        if self.user_text.strip():
            msgs.append({"role": "user", "content": self.user_text.strip()})
        if self.assistant_text.strip():
            msgs.append({"role": "assistant", "content": self.assistant_text.strip()})
        return msgs

    def to_episode_text(self, max_chars: int = 600) -> str:
        u = re.sub(r"\s+", " ", self.user_text.strip())[: max_chars // 2]
        a = re.sub(r"\s+", " ", self.assistant_text.strip())[: max_chars // 2]
        return f"User: {u} | Assistant: {a}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "persona": self.persona,
            "timestamp": self.timestamp,
            "user_text": self.user_text,
            "assistant_text": self.assistant_text,
        }


@dataclass
class SavedEmailDraft:
    draft_id: int
    session_id: str
    subject: str
    body: str
    to_addr: str = ""
    cc_addr: str = ""
    bcc_addr: str = ""
    topic_hint: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    sent: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "draft_id": self.draft_id,
            "session_id": self.session_id,
            "subject": self.subject,
            "body": self.body,
            "to_addr": self.to_addr,
            "cc_addr": self.cc_addr,
            "bcc_addr": self.bcc_addr,
            "topic_hint": self.topic_hint,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "sent": self.sent,
        }


@dataclass
class RetrievedEpisode:
    episode_id: int
    session_id: str
    persona: str
    created_at: float
    user_text: str
    assistant_text: str
    summary_text: str
    similarity: float
    combined_score: float
    content_hash: str

    def format_for_prompt(self, max_chars: int = 220) -> str:
        age_s = max(0.0, time.time() - self.created_at)
        if age_s < 3600:
            age_lbl = f"{max(1, int(age_s // 60))}m ago"
        elif age_s < 86400:
            age_lbl = f"{int(age_s // 3600)}h ago"
        else:
            age_lbl = f"{int(age_s // 86400)}d ago"
        u = re.sub(r"\s+", " ", self.user_text.strip())
        a = re.sub(r"\s+", " ", self.assistant_text.strip())
        if "Subject:" in a and "Body:" in a and max_chars >= 260:
            u_cap = min(110, max(60, (max_chars - 24) // 4))
            a_cap = max(140, max_chars - 24 - u_cap)
        else:
            u_cap = max(60, (max_chars - 24) // 2)
            a_cap = u_cap
        if len(u) > u_cap:
            u = u[: u_cap - 1].rstrip() + "…"
        if len(a) > a_cap:
            a = a[: a_cap - 1].rstrip() + "…"
        return f"- ({age_lbl}) User: {u} | Assistant: {a}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.episode_id,
            "session_id": self.session_id,
            "persona": self.persona,
            "created_at": self.created_at,
            "created_at_iso": datetime.fromtimestamp(self.created_at, tz=timezone.utc).isoformat(),
            "user_text": self.user_text,
            "assistant_text": self.assistant_text,
            "similarity": round(self.similarity, 4),
            "score": round(self.combined_score, 4),
        }


@dataclass
class RetrievalDecision:
    should_query: bool
    mode: Literal["skip", "explicit_recall", "context_gap"]
    min_similarity: float
    reason: str
    novel_tokens: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "should_query": self.should_query,
            "mode": self.mode,
            "min_similarity": round(self.min_similarity, 3),
            "reason": self.reason,
            "novel_tokens": self.novel_tokens[:8],
        }


@dataclass
class MemoryContextBundle:
    working_messages: List[Dict[str, str]]
    recalled_episodes: List[RetrievedEpisode]
    context_block: str
    decision: RetrievalDecision
    retrieval_ms: float = 0.0
    injected_tokens: int = 0


# ---------------------------------------------------------------------------
# Tier 1: Active Working Memory (bounded ring buffer + LRU session eviction)
# ---------------------------------------------------------------------------

class WorkingMemoryManager:
    """Manages bounded per-session Active Working Memory (default: last 10 turns).

    Uses an LRU `OrderedDict` capped at `max_active_sessions` so inactive sessions
    never leak RAM on long-running servers.
    """

    def __init__(self, *, max_turns: int = 10, max_active_sessions: int = 64) -> None:
        self.max_turns = max(1, int(max_turns))
        self.max_active_sessions = max(4, int(max_active_sessions))
        self._lock = threading.RLock()
        self._sessions: "OrderedDict[str, Deque[TurnRecord]]" = OrderedDict()
        self._turn_counters: Dict[str, int] = {}

    def set_max_turns(self, max_turns: int) -> None:
        new_max = max(1, int(max_turns))
        with self._lock:
            if new_max == self.max_turns:
                return
            self.max_turns = new_max
            for sid, buf in list(self._sessions.items()):
                self._sessions[sid] = deque(list(buf)[-new_max:], maxlen=new_max)

    def _get_or_create_buffer(self, session_id: str) -> Deque[TurnRecord]:
        sid = (session_id or "default").strip() or "default"
        buf = self._sessions.get(sid)
        if buf is None:
            buf = deque(maxlen=self.max_turns)
            self._sessions[sid] = buf
            self._turn_counters.setdefault(sid, 0)
            while len(self._sessions) > self.max_active_sessions:
                old_sid, _ = self._sessions.popitem(last=False)
                self._turn_counters.pop(old_sid, None)
        else:
            self._sessions.move_to_end(sid)
        return buf

    def record_turn(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        *,
        persona: str = "GENERAL_ASSISTANT",
        timestamp: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[TurnRecord, Optional[TurnRecord]]:
        """Append a completed turn to Active Working Memory.

        Returns `(added_turn, evicted_turn)`. `evicted_turn` is non-None whenever the
        rolling window was already at `max_turns` and the oldest turn rolled out.
        """
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            buf = self._get_or_create_buffer(sid)
            evicted: Optional[TurnRecord] = buf[0] if len(buf) >= self.max_turns else None
            self._turn_counters[sid] = self._turn_counters.get(sid, 0) + 1
            rec = TurnRecord(
                session_id=sid,
                user_text=(user_text or "").strip(),
                assistant_text=(assistant_text or "").strip(),
                timestamp=float(timestamp if timestamp is not None else time.time()),
                persona=persona,
                turn_index=self._turn_counters[sid],
                metadata=dict(metadata or {}),
            )
            buf.append(rec)
            return rec, evicted

    def get_turns(self, session_id: str) -> List[TurnRecord]:
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            buf = self._sessions.get(sid)
            if buf is None:
                return []
            self._sessions.move_to_end(sid)
            return list(buf)

    def get_messages(
        self,
        session_id: str,
        *,
        client_history: Optional[Sequence[Dict[str, str]]] = None,
        max_turns: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """Return bounded `[user, assistant, ...]` messages for Active Working Memory.

        If `client_history` is provided (e.g. from the WebSocket/HTTP frontend), merges
        gracefully: uses the server-side rolling buffer when populated, or falls back to
        the bounded tail of `client_history` (e.g. right after a server restart or in
        stateless HTTP calls).
        """
        limit = max(1, int(max_turns or self.max_turns))
        turns = self.get_turns(session_id)
        if turns:
            msgs: List[Dict[str, str]] = []
            for t in turns[-limit:]:
                msgs.extend(t.to_messages())
            if client_history:
                # If client passed more recent messages not yet mirrored in working memory
                # (e.g. multi-tab or test harness), respect client history bounded to `limit` turns.
                clean_client = [
                    {"role": m["role"], "content": (m.get("content") or "").strip()}
                    for m in client_history
                    if isinstance(m, dict)
                    and m.get("role") in ("user", "assistant")
                    and (m.get("content") or "").strip()
                ]
                if len(clean_client) > len(msgs):
                    return clean_client[-(limit * 2) :]
            return msgs

        if not client_history:
            return []
        clean_client = [
            {"role": m["role"], "content": (m.get("content") or "").strip()}
            for m in client_history
            if isinstance(m, dict)
            and m.get("role") in ("user", "assistant")
            and (m.get("content") or "").strip()
        ]
        return clean_client[-(limit * 2) :]

    def get_active_hashes(
        self,
        session_id: str,
        *,
        client_history: Optional[Sequence[Dict[str, str]]] = None,
    ) -> Set[str]:
        """Compute content hashes of turns currently inside Active Working Memory for deduplication."""
        hashes: Set[str] = {t.content_hash for t in self.get_turns(session_id)}
        if client_history:
            pending_user: Optional[str] = None
            for msg in client_history[-(self.max_turns * 2) :]:
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                content = (msg.get("content") or "").strip()
                if role == "user":
                    pending_user = content
                elif role == "assistant" and pending_user is not None:
                    hashes.add(_content_hash(pending_user, content))
                    pending_user = None
        return hashes

    def clear_session(self, session_id: str) -> List[TurnRecord]:
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            buf = self._sessions.pop(sid, None)
            self._turn_counters.pop(sid, None)
            return list(buf) if buf is not None else []

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            total_turns = sum(len(b) for b in self._sessions.values())
            return {
                "max_turns_per_session": self.max_turns,
                "max_active_sessions": self.max_active_sessions,
                "active_sessions": len(self._sessions),
                "buffered_turns_total": total_turns,
            }


# ---------------------------------------------------------------------------
# Lightweight Local Multilingual Embedder (Zero-PyTorch, <1 MB RAM, <0.5 ms)
# ---------------------------------------------------------------------------

class MultilingualSubwordEmbedder:
    """Deterministic zero-RAM multilingual feature-hashing embedder for Tamil, Tanglish, and English.

    Combines 5 complementary feature channels into a single L2-normalized `float32` vector:
      1. Content word unigrams (stopword-filtered)
      2. Adjacent content word bigrams
      3. Character 3-grams & 4-grams (captures Tamil agglutinative inflections & English stems)
      4. Romanized phonetic skeleton tokens & 3-grams (bridges Tamil Unicode <-> Tanglish)
      5. Bilingual concept anchors (aligns Tamil & English equivalents like பேர் <-> name)
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = max(64, int(dim))

    def _hash_feature(self, key: str) -> Tuple[int, float]:
        digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest[:4], "little", signed=False)
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return val % self.dim, sign

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if not text or not text.strip():
            return vec

        tokens = extract_content_tokens(text)
        if not tokens:
            # Fallback to raw words if all words were stopwords
            tokens = [w.lower() for w in _WORD_RE.findall(text) if len(w) >= 2]
        if not tokens:
            return vec

        def _add(feat: str, weight: float) -> None:
            idx, sign = self._hash_feature(feat)
            vec[idx] += sign * weight

        # 1. Word unigrams + character n-grams + phonetic bridge + bilingual concept anchors
        phon_tokens: List[str] = []
        seen_concepts: Set[str] = set()
        for tok in tokens:
            _add(f"w:{tok}", 2.2)

            # Bilingual concept anchor (exact or prefix match for inflected Tamil words)
            concept = _CONCEPT_ANCHORS.get(tok)
            if concept is None and len(tok) >= 4:
                for anchor_term, anchor_tag in _CONCEPT_ANCHORS.items():
                    if len(anchor_term) >= 4 and tok.startswith(anchor_term):
                        concept = anchor_tag
                        break
            if concept is not None and concept not in seen_concepts:
                _add(f"c:{concept}", 2.4)
                seen_concepts.add(concept)

            # Character 3-grams and 4-grams (handles Tamil case suffixes & English morphology)
            padded = f"<{tok}>"
            for n in (3, 4):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        _add(f"g{n}:{padded[i : i + n]}", 0.55)

            # Phonetic skeleton bridges Tamil script <-> Tanglish spellings
            skel = phonetic_skeleton(tok)
            if len(skel) >= 3:
                phon_tokens.append(skel)
                _add(f"p:{skel}", 1.5)
                p_pad = f"<{skel}>"
                for i in range(len(p_pad) - 2):
                    _add(f"pg:{p_pad[i : i + 3]}", 0.4)

        # 2. Word bigrams & phonetic bigrams
        for i in range(len(tokens) - 1):
            _add(f"b:{tokens[i]}_{tokens[i + 1]}", 1.6)
        for i in range(len(phon_tokens) - 1):
            _add(f"pb:{phon_tokens[i]}_{phon_tokens[i + 1]}", 1.0)

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return np.ascontiguousarray(vec, dtype=np.float32)

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.ascontiguousarray(
            np.vstack([self.embed(t) for t in texts]),
            dtype=np.float32,
        )


# ---------------------------------------------------------------------------
# Tier 2: Long-Term Episodic Memory (FAISS Vector Index + Disk-Backed SQLite)
# ---------------------------------------------------------------------------

class FaissEpisodicStore:
    """Persistent lightweight vector store backed by FAISS (`IndexIDMap2(IndexFlatIP)`) + SQLite.

    RAM efficiency guarantees:
      - Only compact float32 vectors reside in FAISS (~1.5 KB/episode @ 384-d).
      - All conversation texts & metadata live strictly on disk in SQLite and are queried
        ONLY for the top-k IDs returned by FAISS.
      - Lazy-loads the FAISS index on demand and supports `unload()` to drop the vector
        index from RAM in `low_memory_mode`.
      - Enforces `max_episodes` cap by pruning oldest lowest-importance episodes from both
        FAISS and SQLite.
    """

    def __init__(
        self,
        store_dir: Path,
        *,
        dim: int = 384,
        max_episodes: int = 10000,
        recency_half_life_hours: float = 168.0,
        embedder: Optional[MultilingualSubwordEmbedder] = None,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.dim = max(64, int(dim))
        self.max_episodes = max(10, int(max_episodes))
        self.recency_half_life_hours = max(1.0, float(recency_half_life_hours))
        self.embedder = embedder or MultilingualSubwordEmbedder(dim=self.dim)

        self._lock = threading.RLock()
        self._index: Any = None  # faiss.IndexIDMap2 when loaded
        self._fallback_ids: Optional[np.ndarray] = None
        self._fallback_vecs: Optional[np.ndarray] = None
        self._db_initialized = False

    @property
    def faiss_path(self) -> Path:
        return self.store_dir / "episodic.faiss"

    @property
    def sqlite_path(self) -> Path:
        return self.store_dir / "episodic_meta.sqlite3"

    @property
    def backend_name(self) -> str:
        return "faiss" if _HAS_FAISS else "numpy-fallback"

    @property
    def is_index_loaded(self) -> bool:
        return (self._index is not None) if _HAS_FAISS else (self._fallback_vecs is not None)

    def _connect_db(self) -> sqlite3.Connection:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.sqlite_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        if not self._db_initialized:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    persona TEXT NOT NULL,
                    turn_index INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    importance REAL NOT NULL DEFAULT 1.0,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_hash ON episodes(content_hash)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_episodes_created ON episodes(created_at)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS saved_drafts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    body TEXT NOT NULL,
                    to_addr TEXT NOT NULL DEFAULT '',
                    cc_addr TEXT NOT NULL DEFAULT '',
                    bcc_addr TEXT NOT NULL DEFAULT '',
                    topic_hint TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    sent INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_saved_drafts_session_sent ON saved_drafts(session_id, sent, updated_at)"
            )
            conn.commit()
            self._db_initialized = True
        return conn

    def _new_empty_faiss_index(self) -> Any:
        base = faiss.IndexFlatIP(self.dim)
        return faiss.IndexIDMap2(base)

    def _save_index_unlocked(self) -> None:
        if not _HAS_FAISS or self._index is None:
            return
        self.store_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.store_dir / f"episodic.{os.getpid()}.faiss.tmp"
        faiss.write_index(self._index, str(tmp_path))
        os.replace(tmp_path, self.faiss_path)

    def _rebuild_index_from_db_unlocked(self, conn: sqlite3.Connection) -> None:
        """Rebuild FAISS index from SQLite in bounded streaming batches (never loads all rows at once)."""
        if _HAS_FAISS:
            idx = self._new_empty_faiss_index()
            cursor = conn.execute("SELECT id, summary_text FROM episodes ORDER BY id ASC")
            while True:
                rows = cursor.fetchmany(256)
                if not rows:
                    break
                ids = np.array([int(r["id"]) for r in rows], dtype=np.int64)
                vecs = self.embedder.embed_batch([str(r["summary_text"]) for r in rows])
                idx.add_with_ids(vecs, ids)
            self._index = idx
            self._save_index_unlocked()
        else:
            all_ids: List[int] = []
            all_vecs: List[np.ndarray] = []
            cursor = conn.execute("SELECT id, summary_text FROM episodes ORDER BY id ASC")
            while True:
                rows = cursor.fetchmany(256)
                if not rows:
                    break
                all_ids.extend(int(r["id"]) for r in rows)
                all_vecs.append(self.embedder.embed_batch([str(r["summary_text"]) for r in rows]))
            self._fallback_ids = np.array(all_ids, dtype=np.int64)
            self._fallback_vecs = (
                np.vstack(all_vecs).astype(np.float32)
                if all_vecs
                else np.zeros((0, self.dim), dtype=np.float32)
            )

    def _ensure_index_loaded_unlocked(self, conn: sqlite3.Connection) -> None:
        if self.is_index_loaded:
            return
        row_count = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])

        if _HAS_FAISS:
            if self.faiss_path.is_file():
                try:
                    loaded = faiss.read_index(str(self.faiss_path))
                    if loaded.d == self.dim and loaded.ntotal == row_count:
                        self._index = loaded
                        return
                    logger.info(
                        "Rebuilding episodic FAISS index (disk d=%d n=%d vs expected d=%d n=%d)",
                        loaded.d,
                        loaded.ntotal,
                        self.dim,
                        row_count,
                    )
                except Exception as exc:
                    logger.warning("Corrupt/unreadable FAISS index at %s (%s); rebuilding from SQLite.", self.faiss_path, exc)
            if row_count == 0:
                self._index = self._new_empty_faiss_index()
            else:
                self._rebuild_index_from_db_unlocked(conn)
        else:
            self._rebuild_index_from_db_unlocked(conn)

    def count_episodes(self) -> int:
        with self._lock:
            if not self.sqlite_path.is_file() and not self._db_initialized:
                return 0
            conn = self._connect_db()
            try:
                return int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
            finally:
                conn.close()

    def add_episode(
        self,
        *,
        session_id: str,
        user_text: str,
        assistant_text: str,
        persona: str = "GENERAL_ASSISTANT",
        turn_index: int = 0,
        created_at: Optional[float] = None,
        importance: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
        unload_after: bool = False,
    ) -> Optional[int]:
        """Embed and persist a completed turn into FAISS + SQLite (deduplicated & capacity-capped)."""
        u_clean = (user_text or "").strip()
        a_clean = (assistant_text or "").strip()
        if not u_clean or not a_clean:
            return None
        if _is_trivial_utterance(u_clean) or _EPISODIC_POLLUTION_RE.search(a_clean):
            return None

        ts = float(created_at if created_at is not None else time.time())
        c_hash = _content_hash(u_clean, a_clean)
        u_flat = re.sub(r"\s+", " ", u_clean)[:320]
        a_flat = re.sub(r"\s+", " ", a_clean)[:280]
        summary = f"User: {u_flat} | Assistant: {a_flat}"
        vec = self.embedder.embed(summary)
        if float(np.linalg.norm(vec)) <= 1e-8:
            return None

        with self._lock:
            conn = self._connect_db()
            try:
                existing = conn.execute(
                    "SELECT id FROM episodes WHERE content_hash = ? LIMIT 1",
                    (c_hash,),
                ).fetchone()
                if existing is not None:
                    # Touch timestamp so frequently referenced facts stay fresh without duplicating vectors
                    ep_id = int(existing["id"])
                    conn.execute("UPDATE episodes SET created_at = ? WHERE id = ?", (ts, ep_id))
                    conn.commit()
                    return ep_id

                self._ensure_index_loaded_unlocked(conn)
                cur = conn.execute(
                    """
                    INSERT INTO episodes
                        (session_id, persona, turn_index, created_at, user_text, assistant_text,
                         summary_text, content_hash, importance, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        (session_id or "default").strip() or "default",
                        persona,
                        int(turn_index),
                        ts,
                        u_clean[:1200],
                        a_clean[:1200],
                        summary,
                        c_hash,
                        float(importance),
                        json.dumps(metadata or {}, ensure_ascii=False),
                    ),
                )
                ep_id = int(cur.lastrowid)
                conn.commit()

                id_arr = np.array([ep_id], dtype=np.int64)
                vec_arr = vec.reshape(1, self.dim)
                if _HAS_FAISS:
                    self._index.add_with_ids(vec_arr, id_arr)
                else:
                    assert self._fallback_ids is not None and self._fallback_vecs is not None
                    self._fallback_ids = np.concatenate([self._fallback_ids, id_arr])
                    self._fallback_vecs = np.vstack([self._fallback_vecs, vec_arr])

                # Enforce episode capacity cap so RAM & disk never grow unbounded
                self._prune_excess_unlocked(conn)
                self._save_index_unlocked()

                if unload_after:
                    self._unload_unlocked()
                return ep_id
            finally:
                conn.close()

    def _prune_excess_unlocked(self, conn: sqlite3.Connection) -> int:
        total = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
        excess = total - self.max_episodes
        if excess <= 0:
            return 0
        rows = conn.execute(
            "SELECT id FROM episodes ORDER BY importance ASC, created_at ASC, id ASC LIMIT ?",
            (excess,),
        ).fetchall()
        prune_ids = [int(r["id"]) for r in rows]
        if not prune_ids:
            return 0
        placeholders = ",".join("?" for _ in prune_ids)
        conn.execute(f"DELETE FROM episodes WHERE id IN ({placeholders})", prune_ids)
        conn.commit()

        id_arr = np.array(prune_ids, dtype=np.int64)
        if _HAS_FAISS and self._index is not None:
            self._index.remove_ids(id_arr)
        elif self._fallback_ids is not None and self._fallback_vecs is not None:
            mask = ~np.isin(self._fallback_ids, id_arr)
            self._fallback_ids = self._fallback_ids[mask]
            self._fallback_vecs = self._fallback_vecs[mask]
        logger.info("Pruned %d oldest episodic memory records to honor max_episodes=%d", len(prune_ids), self.max_episodes)
        return len(prune_ids)

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        min_similarity: float = 0.22,
        exclude_hashes: Optional[Set[str]] = None,
        session_id: Optional[str] = None,
        persona: Optional[str] = None,
        unload_after: bool = False,
    ) -> List[RetrievedEpisode]:
        """Query FAISS for top-k semantically relevant past episodes, fetching text lazily from SQLite."""
        q_clean = (query or "").strip()
        if not q_clean or top_k <= 0:
            return []

        q_vec = self.embedder.embed(q_clean)
        if float(np.linalg.norm(q_vec)) <= 1e-8:
            return []

        excluded = exclude_hashes or set()
        now = time.time()

        with self._lock:
            if not self.sqlite_path.is_file() and not self._db_initialized:
                return []
            conn = self._connect_db()
            try:
                self._ensure_index_loaded_unlocked(conn)
                if _HAS_FAISS:
                    ntotal = int(self._index.ntotal) if self._index is not None else 0
                    if ntotal == 0:
                        return []
                    k_fetch = min(ntotal, max(top_k * 5, 16))
                    scores, ids = self._index.search(q_vec.reshape(1, self.dim), k_fetch)
                    cand_pairs = [
                        (int(eid), float(sc))
                        for eid, sc in zip(ids[0].tolist(), scores[0].tolist())
                        if eid >= 0 and float(sc) >= min_similarity
                    ]
                else:
                    if self._fallback_vecs is None or self._fallback_vecs.shape[0] == 0:
                        return []
                    assert self._fallback_ids is not None
                    sims = self._fallback_vecs @ q_vec
                    order = np.argsort(-sims)[: max(top_k * 5, 16)]
                    cand_pairs = [
                        (int(self._fallback_ids[i]), float(sims[i]))
                        for i in order
                        if float(sims[i]) >= min_similarity
                    ]

                if not cand_pairs:
                    if unload_after:
                        self._unload_unlocked()
                    return []

                sim_map = dict(cand_pairs)
                cand_ids = list(sim_map.keys())
                placeholders = ",".join("?" for _ in cand_ids)
                sql = f"SELECT * FROM episodes WHERE id IN ({placeholders})"
                params: List[Any] = list(cand_ids)
                if session_id:
                    sql += " AND session_id = ?"
                    params.append(session_id)
                if persona:
                    sql += " AND persona = ?"
                    params.append(persona)

                rows = conn.execute(sql, params).fetchall()
                results: List[RetrievedEpisode] = []
                ln2 = math.log(2.0)
                for row in rows:
                    c_hash = str(row["content_hash"])
                    if c_hash in excluded:
                        continue
                    eid = int(row["id"])
                    sim = sim_map.get(eid, 0.0)
                    created_at = float(row["created_at"])
                    age_hours = max(0.0, (now - created_at) / 3600.0)
                    recency = math.exp(-ln2 * age_hours / self.recency_half_life_hours)
                    combined = 0.85 * sim + 0.15 * recency
                    results.append(
                        RetrievedEpisode(
                            episode_id=eid,
                            session_id=str(row["session_id"]),
                            persona=str(row["persona"]),
                            created_at=created_at,
                            user_text=str(row["user_text"]),
                            assistant_text=str(row["assistant_text"]),
                            summary_text=str(row["summary_text"]),
                            similarity=sim,
                            combined_score=combined,
                            content_hash=c_hash,
                        )
                    )

                results.sort(key=lambda r: r.combined_score, reverse=True)
                if unload_after:
                    self._unload_unlocked()
                return results[:top_k]
            finally:
                conn.close()

    def save_email_draft(
        self,
        *,
        session_id: str,
        subject: str,
        body: str,
        to_addr: str = "",
        cc_addr: str = "",
        bcc_addr: str = "",
        topic_hint: str = "",
    ) -> SavedEmailDraft:
        """Persist a full, untruncated email draft to disk SQLite (zero RAM bloat)."""
        sid = (session_id or "default").strip() or "default"
        subj = (subject or "").strip()
        body_clean = (body or "").strip()
        now = time.time()
        with self._lock:
            conn = self._connect_db()
            try:
                cur = conn.execute(
                    """
                    INSERT INTO saved_drafts
                        (session_id, subject, body, to_addr, cc_addr, bcc_addr, topic_hint, created_at, updated_at, sent)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        sid,
                        subj[:300],
                        body_clean[:4000],
                        (to_addr or "").strip()[:300],
                        (cc_addr or "").strip()[:300],
                        (bcc_addr or "").strip()[:300],
                        (topic_hint or "").strip()[:500],
                        now,
                        now,
                    ),
                )
                draft_id = int(cur.lastrowid)
                # Keep at most 100 recent drafts on disk
                conn.execute(
                    """
                    DELETE FROM saved_drafts
                    WHERE id NOT IN (SELECT id FROM saved_drafts ORDER BY updated_at DESC LIMIT 100)
                    """
                )
                conn.commit()
                return SavedEmailDraft(
                    draft_id=draft_id,
                    session_id=sid,
                    subject=subj[:300],
                    body=body_clean[:4000],
                    to_addr=(to_addr or "").strip()[:300],
                    cc_addr=(cc_addr or "").strip()[:300],
                    bcc_addr=(bcc_addr or "").strip()[:300],
                    topic_hint=(topic_hint or "").strip()[:500],
                    created_at=now,
                    updated_at=now,
                    sent=False,
                )
            finally:
                conn.close()

    def get_latest_email_draft(
        self,
        *,
        session_id: Optional[str] = None,
        query: str = "",
        include_sent: bool = False,
    ) -> Optional[SavedEmailDraft]:
        """Fetch the best-matching saved email draft from SQLite (survives interruptions & reconnects)."""
        sid = (session_id or "").strip()
        with self._lock:
            if not self.sqlite_path.is_file() and not self._db_initialized:
                return None
            conn = self._connect_db()
            try:
                sql = "SELECT * FROM saved_drafts"
                if not include_sent:
                    sql += " WHERE sent = 0"
                sql += " ORDER BY updated_at DESC LIMIT 25"
                rows = conn.execute(sql).fetchall()
                if not rows:
                    return None

                drafts = [
                    SavedEmailDraft(
                        draft_id=int(r["id"]),
                        session_id=str(r["session_id"]),
                        subject=str(r["subject"]),
                        body=str(r["body"]),
                        to_addr=str(r["to_addr"] or ""),
                        cc_addr=str(r["cc_addr"] or ""),
                        bcc_addr=str(r["bcc_addr"] or ""),
                        topic_hint=str(r["topic_hint"] or ""),
                        created_at=float(r["created_at"]),
                        updated_at=float(r["updated_at"]),
                        sent=bool(r["sent"]),
                    )
                    for r in rows
                ]

                # Filter out generic draft-recall & email-address words when scoring topic match
                generic_words = {
                    "email", "mail", "draft", "drafted", "already", "send", "remember",
                    "recall", "earlier", "before", "content", "read", "show", "please",
                    "address", "gmail", "yahoo", "outlook", "dot", "com", "inbox", "official",
                    "மெயில்", "இமெயில்", "டிராஃப்ட்", "ஏற்கனவே", "முன்னாடி", "ஞாபகம்", "அனுப்பிடு",
                }
                q_tokens = [t for t in extract_content_tokens(query) if t not in generic_words]
                q_skels = {phonetic_skeleton(t) for t in q_tokens if len(phonetic_skeleton(t)) >= 3}

                # Strictly prefer drafts created in the current session when available so old
                # sessions / leftover drafts can NEVER hijack the active session's draft!
                pool = drafts
                if sid:
                    same_session = [d for d in drafts if d.session_id == sid]
                    if same_session:
                        pool = same_session

                best_draft: Optional[SavedEmailDraft] = None
                best_score = -1.0
                for idx, d in enumerate(pool):
                    # Recency tie-breaker (index 0 is newest)
                    score = max(0.0, 1.0 - idx * 0.03)
                    if sid and d.session_id == sid:
                        score += 2.0
                    if q_tokens:
                        d_blob = f"{d.subject} {d.body} {d.topic_hint}"
                        d_tokens = set(extract_content_tokens(d_blob))
                        d_skels = {phonetic_skeleton(t) for t in d_tokens if len(phonetic_skeleton(t)) >= 3}
                        tok_hits = sum(1 for t in q_tokens if t in d_tokens)
                        skel_hits = sum(1 for s in q_skels if s in d_skels)
                        score += tok_hits * 3.0 + skel_hits * 1.5
                    if score > best_score:
                        best_score = score
                        best_draft = d
                return best_draft
            finally:
                conn.close()

    def get_email_draft_by_id(self, draft_id: int) -> Optional[SavedEmailDraft]:
        """Fetch an exact saved email draft by its primary key ID from SQLite."""
        with self._lock:
            if not self.sqlite_path.is_file() and not self._db_initialized:
                return None
            conn = self._connect_db()
            try:
                r = conn.execute("SELECT * FROM saved_drafts WHERE id = ? LIMIT 1", (int(draft_id),)).fetchone()
                if r is None:
                    return None
                return SavedEmailDraft(
                    draft_id=int(r["id"]),
                    session_id=str(r["session_id"]),
                    subject=str(r["subject"]),
                    body=str(r["body"]),
                    to_addr=str(r["to_addr"] or ""),
                    cc_addr=str(r["cc_addr"] or ""),
                    bcc_addr=str(r["bcc_addr"] or ""),
                    topic_hint=str(r["topic_hint"] or ""),
                    created_at=float(r["created_at"]),
                    updated_at=float(r["updated_at"]),
                    sent=bool(r["sent"]),
                )
            finally:
                conn.close()

    def update_email_draft(
        self,
        draft_id: int,
        *,
        subject: str,
        body: str,
        to_addr: str = "",
        topic_hint: str = "",
    ) -> Optional[SavedEmailDraft]:
        """Update an existing saved email draft in place on revision (prevents duplicate draft rows)."""
        now = time.time()
        with self._lock:
            if not self.sqlite_path.is_file() and not self._db_initialized:
                return None
            conn = self._connect_db()
            try:
                conn.execute(
                    """
                    UPDATE saved_drafts
                    SET subject = ?,
                        body = ?,
                        to_addr = CASE WHEN ? != '' THEN ? ELSE to_addr END,
                        topic_hint = CASE WHEN ? != '' THEN ? ELSE topic_hint END,
                        updated_at = ?,
                        sent = 0
                    WHERE id = ?
                    """,
                    (
                        (subject or "").strip()[:300],
                        (body or "").strip()[:4000],
                        (to_addr or "").strip()[:300],
                        (to_addr or "").strip()[:300],
                        (topic_hint or "").strip()[:500],
                        (topic_hint or "").strip()[:500],
                        now,
                        int(draft_id),
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        return self.get_email_draft_by_id(draft_id)

    def mark_email_draft_sent(
        self,
        draft_id: int,
        *,
        to_addr: str = "",
        cc_addr: str = "",
        bcc_addr: str = "",
    ) -> None:
        with self._lock:
            if not self.sqlite_path.is_file() and not self._db_initialized:
                return
            conn = self._connect_db()
            try:
                conn.execute(
                    """
                    UPDATE saved_drafts
                    SET sent = 1,
                        to_addr = CASE WHEN ? != '' THEN ? ELSE to_addr END,
                        cc_addr = CASE WHEN ? != '' THEN ? ELSE cc_addr END,
                        bcc_addr = CASE WHEN ? != '' THEN ? ELSE bcc_addr END,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (to_addr, to_addr, cc_addr, cc_addr, bcc_addr, bcc_addr, time.time(), int(draft_id)),
                )
                conn.commit()
            finally:
                conn.close()

    def clear(self, *, session_id: Optional[str] = None) -> int:
        """Delete all episodic memories (or only those belonging to `session_id`)."""
        with self._lock:
            if not self.sqlite_path.is_file() and not self._db_initialized:
                return 0
            conn = self._connect_db()
            try:
                if session_id:
                    rows = conn.execute(
                        "SELECT id FROM episodes WHERE session_id = ?",
                        (session_id,),
                    ).fetchall()
                    del_ids = [int(r["id"]) for r in rows]
                    conn.execute("DELETE FROM saved_drafts WHERE session_id = ?", (session_id,))
                    if not del_ids:
                        conn.commit()
                        return 0
                    conn.execute("DELETE FROM episodes WHERE session_id = ?", (session_id,))
                    conn.commit()
                    self._ensure_index_loaded_unlocked(conn)
                    id_arr = np.array(del_ids, dtype=np.int64)
                    if _HAS_FAISS and self._index is not None:
                        self._index.remove_ids(id_arr)
                        self._save_index_unlocked()
                    elif self._fallback_ids is not None and self._fallback_vecs is not None:
                        mask = ~np.isin(self._fallback_ids, id_arr)
                        self._fallback_ids = self._fallback_ids[mask]
                        self._fallback_vecs = self._fallback_vecs[mask]
                    return len(del_ids)

                count = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
                conn.execute("DELETE FROM episodes")
                conn.execute("DELETE FROM saved_drafts")
                conn.commit()
                if _HAS_FAISS:
                    self._index = self._new_empty_faiss_index()
                    self._save_index_unlocked()
                else:
                    self._fallback_ids = np.zeros(0, dtype=np.int64)
                    self._fallback_vecs = np.zeros((0, self.dim), dtype=np.float32)
                return count
            finally:
                conn.close()

    def _unload_unlocked(self) -> None:
        self._index = None
        self._fallback_ids = None
        self._fallback_vecs = None

    def unload(self) -> None:
        """Flush and release the in-memory FAISS vector index to reclaim RAM."""
        with self._lock:
            if _HAS_FAISS and self._index is not None:
                try:
                    self._save_index_unlocked()
                except Exception as exc:
                    logger.warning("Failed saving FAISS index during unload: %s", exc)
            self._unload_unlocked()

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            episodes_count = self.count_episodes()
            faiss_loaded = self.is_index_loaded
            # float32 vectors (4 bytes * dim) + 8-byte int64 ID map per vector
            vector_ram_bytes = (episodes_count * (self.dim * 4 + 8)) if faiss_loaded else 0
            disk_bytes = 0
            for p in (self.faiss_path, self.sqlite_path):
                if p.is_file():
                    try:
                        disk_bytes += p.stat().st_size
                    except OSError:
                        pass
            return {
                "backend": self.backend_name,
                "embedding_dim": self.dim,
                "episodes_count": episodes_count,
                "max_episodes": self.max_episodes,
                "index_loaded_in_ram": faiss_loaded,
                "estimated_vector_ram_mb": round(vector_ram_bytes / (1024 * 1024), 4),
                "disk_usage_kb": round(disk_bytes / 1024.0, 2),
                "store_dir": str(self.store_dir),
            }


# ---------------------------------------------------------------------------
# Context-Aware Retrieval Gate
# ---------------------------------------------------------------------------

class RetrievalGate:
    """Decides when a turn requires querying Long-Term Episodic Memory."""

    def __init__(
        self,
        *,
        default_min_similarity: float = 0.26,
        explicit_recall_min_similarity: float = 0.15,
    ) -> None:
        self.default_min_similarity = float(default_min_similarity)
        self.explicit_recall_min_similarity = float(explicit_recall_min_similarity)

    @staticmethod
    def has_explicit_recall_cue(user_text: str) -> bool:
        if not user_text:
            return False
        return any(p.search(user_text) for p in _EXPLICIT_RECALL_PATTERNS)

    def assess(
        self,
        user_text: str,
        *,
        active_messages: Sequence[Dict[str, str]],
        episodic_count: int,
    ) -> RetrievalDecision:
        if episodic_count <= 0:
            return RetrievalDecision(
                should_query=False,
                mode="skip",
                min_similarity=self.default_min_similarity,
                reason="episodic_store_empty",
            )
        if _is_trivial_utterance(user_text):
            return RetrievalDecision(
                should_query=False,
                mode="skip",
                min_similarity=self.default_min_similarity,
                reason="trivial_or_phatic_turn",
            )

        query_tokens = extract_content_tokens(user_text)
        query_skeletons = {phonetic_skeleton(t) for t in query_tokens if len(phonetic_skeleton(t)) >= 3}

        # 1. Explicit recall / temporal back-reference / personal-fact cue -> ALWAYS query FAISS
        if self.has_explicit_recall_cue(user_text):
            return RetrievalDecision(
                should_query=True,
                mode="explicit_recall",
                min_similarity=self.explicit_recall_min_similarity,
                reason="explicit_recall_or_personal_fact_cue",
                novel_tokens=query_tokens,
            )

        # 2. Check whether query references substantive concepts NOT already covered in Active Working Memory
        if not query_tokens:
            return RetrievalDecision(
                should_query=False,
                mode="skip",
                min_similarity=self.default_min_similarity,
                reason="no_substantive_tokens",
            )

        active_blob = " ".join(
            str(m.get("content") or "")
            for m in active_messages
            if isinstance(m, dict)
        )
        active_tokens = set(extract_content_tokens(active_blob))
        active_skeletons = {phonetic_skeleton(t) for t in active_tokens if len(phonetic_skeleton(t)) >= 3}

        novel = [
            t
            for t in query_tokens
            if t not in active_tokens and (phonetic_skeleton(t) not in active_skeletons)
        ]

        # If every substantive concept in the user's utterance is already inside the active window,
        # active working memory suffices — skip unnecessary vector retrieval!
        if not novel:
            return RetrievalDecision(
                should_query=False,
                mode="skip",
                min_similarity=self.default_min_similarity,
                reason="covered_by_active_working_memory",
            )

        # Require either >= 2 substantive tokens (with novelty) or a single strong entity/topic token (>= 4 chars)
        if len(query_tokens) >= 2 or (len(novel) == 1 and len(novel[0]) >= 4 and len(query_skeletons) >= 1):
            return RetrievalDecision(
                should_query=True,
                mode="context_gap",
                min_similarity=self.default_min_similarity,
                reason="novel_topic_outside_active_window",
                novel_tokens=novel,
            )

        return RetrievalDecision(
            should_query=False,
            mode="skip",
            min_similarity=self.default_min_similarity,
            reason="insufficient_context_signal",
        )


# ---------------------------------------------------------------------------
# Unified Dual Memory Coordinator
# ---------------------------------------------------------------------------

class DualMemoryManager:
    """Coordinates Active Working Memory + FAISS Long-Term Episodic Memory."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        store_dir: Optional[Path] = None,
    ) -> None:
        self._explicit_settings = settings is not None
        self.settings = settings or get_settings()
        effective_dir = store_dir or self.settings.resolved_memory_store_dir

        self.working = WorkingMemoryManager(
            max_turns=self.settings.working_memory_max_turns,
            max_active_sessions=64,
        )
        self.embedder = MultilingualSubwordEmbedder(dim=self.settings.episodic_embedding_dim)
        self.episodic = FaissEpisodicStore(
            effective_dir,
            dim=self.settings.episodic_embedding_dim,
            max_episodes=self.settings.episodic_max_episodes,
            recency_half_life_hours=self.settings.episodic_recency_half_life_hours,
            embedder=self.embedder,
        )
        self.gate = RetrievalGate(
            default_min_similarity=self.settings.episodic_min_similarity,
            explicit_recall_min_similarity=self.settings.episodic_explicit_recall_min_similarity,
        )

        self._stats_lock = threading.Lock()
        self._total_queries = 0
        self._total_skips = 0
        self._total_injections = 0
        self._last_retrieval: Optional[Dict[str, Any]] = None

    def _live_settings(self) -> Settings:
        if self._explicit_settings:
            return self.settings
        try:
            return reload_env_settings()
        except Exception:
            return self.settings

    def is_enabled(self) -> bool:
        return bool(self._live_settings().dual_memory_enabled)

    def format_recalled_context_block(
        self,
        episodes: Sequence[RetrievedEpisode],
        *,
        max_tokens: int,
    ) -> Tuple[str, int]:
        """Format retrieved episodes into a compact token-budgeted block for active window injection."""
        if not episodes or max_tokens <= 30:
            return "", 0

        header = "[PAST_CONTEXT — Earlier conversation notes; refer naturally without mentioning 'memory':]\n"
        footer = "\n[/PAST_CONTEXT]"
        used_tokens = _estimate_tokens(header + footer)
        lines: List[str] = []

        for ep in episodes:
            is_draft_ep = ("Subject:" in ep.assistant_text and "Body:" in ep.assistant_text)
            line = ep.format_for_prompt(max_chars=480 if is_draft_ep else 220)
            line_toks = _estimate_tokens(line)
            if used_tokens + line_toks > max_tokens:
                if not lines:
                    # Fit at least a compact snippet of the top match if budget allows
                    short_line = ep.format_for_prompt(max_chars=260 if is_draft_ep else 120)
                    short_toks = _estimate_tokens(short_line)
                    if used_tokens + short_toks <= max_tokens:
                        lines.append(short_line)
                        used_tokens += short_toks
                break
            lines.append(line)
            used_tokens += line_toks

        if not lines:
            return "", 0
        block = f"{header}" + "\n".join(lines) + f"{footer}"
        return block, used_tokens

    def prepare_context(
        self,
        session_id: str,
        user_text: str,
        *,
        client_history: Optional[Sequence[Dict[str, str]]] = None,
        persona: str = "GENERAL_ASSISTANT",
        allow_episodic: bool = True,
    ) -> MemoryContextBundle:
        """Build Active Working Memory messages and conditionally inject Long-Term Episodic Memory."""
        live = self._live_settings()
        self.working.set_max_turns(live.working_memory_max_turns)
        self.gate.default_min_similarity = live.episodic_min_similarity
        self.gate.explicit_recall_min_similarity = live.episodic_explicit_recall_min_similarity

        working_msgs = self.working.get_messages(
            session_id,
            client_history=client_history,
            max_turns=live.working_memory_max_turns,
        )

        if not live.dual_memory_enabled or not allow_episodic:
            dec = RetrievalDecision(
                should_query=False,
                mode="skip",
                min_similarity=live.episodic_min_similarity,
                reason="disabled_for_turn",
            )
            return MemoryContextBundle(
                working_messages=working_msgs,
                recalled_episodes=[],
                context_block="",
                decision=dec,
                retrieval_ms=0.0,
                injected_tokens=0,
            )

        t0 = time.perf_counter()
        ep_count = self.episodic.count_episodes()
        decision = self.gate.assess(
            user_text,
            active_messages=working_msgs,
            episodic_count=ep_count,
        )

        if not decision.should_query:
            with self._stats_lock:
                self._total_skips += 1
            return MemoryContextBundle(
                working_messages=working_msgs,
                recalled_episodes=[],
                context_block="",
                decision=decision,
                retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                injected_tokens=0,
            )

        active_hashes = self.working.get_active_hashes(session_id, client_history=client_history)
        recalled = self.episodic.search(
            user_text,
            top_k=live.episodic_top_k,
            min_similarity=decision.min_similarity,
            exclude_hashes=active_hashes,
            persona=persona,
            unload_after=live.low_memory_mode,
        )
        block, injected_toks = self.format_recalled_context_block(
            recalled,
            max_tokens=live.episodic_max_injection_tokens,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        with self._stats_lock:
            self._total_queries += 1
            if recalled:
                self._total_injections += 1
            self._last_retrieval = {
                "session_id": session_id,
                "mode": decision.mode,
                "reason": decision.reason,
                "hits": len(recalled),
                "injected_tokens": injected_toks,
                "retrieval_ms": elapsed_ms,
                "ts": time.time(),
            }

        if recalled:
            logger.info(
                "DualMemory recalled %d episode(s) (%d tok, %.1f ms, mode=%s) for session=%s",
                len(recalled),
                injected_toks,
                elapsed_ms,
                decision.mode,
                session_id,
            )

        return MemoryContextBundle(
            working_messages=working_msgs,
            recalled_episodes=recalled,
            context_block=block,
            decision=decision,
            retrieval_ms=elapsed_ms,
            injected_tokens=injected_toks,
        )

    def record_turn(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        *,
        persona: str = "GENERAL_ASSISTANT",
        metadata: Optional[Dict[str, Any]] = None,
        archive_to_episodic: bool = True,
    ) -> Dict[str, Any]:
        """Record a completed conversation turn in Active Working Memory and archive to FAISS."""
        live = self._live_settings()
        if not live.dual_memory_enabled:
            return {"recorded": False}

        self.working.set_max_turns(live.working_memory_max_turns)
        added, evicted = self.working.record_turn(
            session_id,
            user_text,
            assistant_text,
            persona=persona,
            metadata=metadata,
        )

        ep_id: Optional[int] = None
        if archive_to_episodic:
            # Boost importance slightly for turns containing personal facts/preferences
            importance = 1.25 if self.gate.has_explicit_recall_cue(user_text) else 1.0
            ep_id = self.episodic.add_episode(
                session_id=session_id,
                user_text=added.user_text,
                assistant_text=added.assistant_text,
                persona=persona,
                turn_index=added.turn_index,
                created_at=added.timestamp,
                importance=importance,
                metadata=metadata,
                unload_after=live.low_memory_mode,
            )
            # Ensure any evicted turn that wasn't previously indexed is safely preserved
            if evicted is not None:
                self.episodic.add_episode(
                    session_id=evicted.session_id,
                    user_text=evicted.user_text,
                    assistant_text=evicted.assistant_text,
                    persona=evicted.persona,
                    turn_index=evicted.turn_index,
                    created_at=evicted.timestamp,
                    importance=1.0,
                    metadata=evicted.metadata,
                    unload_after=live.low_memory_mode,
                )

        return {
            "recorded": True,
            "turn_index": added.turn_index,
            "evicted_from_working": evicted is not None,
            "episode_id": ep_id,
        }

    def search_episodic(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        min_similarity: float = 0.12,
        session_id: Optional[str] = None,
        persona: Optional[str] = None,
    ) -> List[RetrievedEpisode]:
        live = self._live_settings()
        return self.episodic.search(
            query,
            top_k=top_k or live.episodic_top_k,
            min_similarity=min_similarity,
            session_id=session_id,
            persona=persona,
            unload_after=live.low_memory_mode,
        )

    def unload(self) -> None:
        """Release FAISS vector index from RAM while keeping SQLite & index safely on disk."""
        self.episodic.unload()

    def get_status(self) -> Dict[str, Any]:
        with self._stats_lock:
            stats_copy = {
                "total_queries": self._total_queries,
                "total_skips": self._total_skips,
                "total_injections": self._total_injections,
                "last_retrieval": dict(self._last_retrieval) if self._last_retrieval else None,
            }
        return {
            "enabled": self.is_enabled(),
            "working_memory": self.working.get_stats(),
            "episodic_memory": self.episodic.get_stats(),
            "retrieval": stats_copy,
        }


_dual_memory_instance: Optional[DualMemoryManager] = None
_dual_memory_lock = threading.Lock()


def get_dual_memory_manager() -> DualMemoryManager:
    global _dual_memory_instance
    if _dual_memory_instance is None:
        with _dual_memory_lock:
            if _dual_memory_instance is None:
                _dual_memory_instance = DualMemoryManager()
    return _dual_memory_instance
