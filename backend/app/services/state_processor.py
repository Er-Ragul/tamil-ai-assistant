"""Fast local NLP State Processor sitting between STT and LLM.

Identifies the active persona's conversation state, intent, self-corrections, negations,
past-vs-present mentions, and clean slots from the user's Tamil/Tanglish/English utterance
in <2 ms on CPU using `states_config.json` + Pydantic structured outputs + NumPy character
n-gram TF-IDF similarity.

This eliminates LLM overload in multi-state personas (like `RECEPTIONIST`) so the LLM:
  1. Never wastes 4–8 seconds per turn scanning 40+ state definitions via an extra NLU call, and
  2. Receives ONLY the compact, focused main context for the active state when LLM phrasing is needed.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from app.config.state_config import (
    PersonaStatesDefinition,
    PersonaStatesRegistry,
    StateDefinition,
    get_persona_states_registry,
)
from app.services.tamil_normalizer import convert_spoken_tamil_numbers_to_digits

logger = logging.getLogger(__name__)

# Clause splitters for mid-sentence self-corrections & pivots
_PIVOT_SPLIT_RE = re.compile(
    r"(?:,\s*|\s+)(?:sorry|சாரி|ஸாரி|இல்ல(?:\s+இல்ல)?|இல்லை|actually|ஆக்சுவலி|but|ஆனா|ஆனால்|இல்லனா|வேண்டாம்\s*,|வேணாம்\s*,)(?:\s*[-–—,]\s*|\s+)",
    re.IGNORECASE,
)

# Past-tense markers indicating historical context rather than the caller's CURRENT request
_PAST_CLAUSE_RE = re.compile(
    r"(?:ஏற்கனவே|முன்னாடி|நேத்து|நேற்று|recent[\-\s]?ஆ|ரீசன்ட்[\-\s]?ஆ|earlier|previously|before|already|"
    r"பண்ணிருந்தேன்|பண்ணியிருந்தேன்|பண்ணியிருக்கேன்|போட்டிருந்தேன்|பண்ணினேன்|book\s+பண்ணிருந்த|reschedule\s+பண்ணிருந்த|booked\s+earlier)",
    re.IGNORECASE,
)

# Present-tense focus cues
_PRESENT_CLAUSE_RE = re.compile(
    r"(?:இப்ப|இப்போ|இப்போது|now|currently|ஆனா\s+இப்ப|பண்ணணும்|பண்ணனும்|பண்ணிடலாம்|பண்ணிடுங்க|வேணும்|வேண்டும்|confirm[\-\s]?ஆ)",
    re.IGNORECASE,
)

# Negation markers attached to an option ("reschedule வேண்டாம்", "cancel பண்ணாதீங்க", "don't cancel")
_NEGATION_RE = re.compile(
    r"(?:வேண்டாம்|வேணாம்|வேண்டா|கிடையாது|இல்லை|இல்ல|பண்ணாதீங்க|பண்ண\s*வேண்டாம்|பண்ண\s*வேணாம்|மாத்த\s*வேண்டாம்|"
    r"\b(?:not|don't|dont|do\s+not|no|never|without)\b)",
    re.IGNORECASE,
)

# Intent patterns (evaluated on non-negated / final clauses)
_INTENT_PATTERNS: Dict[str, re.Pattern[str]] = {
    "revoke": re.compile(
        r"(?:\brevoke\b|\brestore\b|undo\s+cancel|ரீவோக்|திரும்ப\s*(?:active|ஆக்டிவ்|வேணும்|confirm)|"
        r"cancel\s*பண்ணத\s*திரும்ப|கேன்சல்\s*பண்ணத\s*திரும்ப|ரத்து\s*பண்ணத\s*திரும்ப|கேன்சல்\s*வேண்டாம்.*திரும்ப)",
        re.IGNORECASE,
    ),
    "cancel": re.compile(
        r"(?:\bcancel(?:lation|ling|led)?\b|கேன்சல்|கேன்ஸல்|ரத்து|வேணாம்னு\s*சொல்ல)",
        re.IGNORECASE,
    ),
    "reschedule": re.compile(
        r"(?:\breschedule\b|\bpostpone\b|\bprepone\b|ரீஷெட்யூல்|ரீசெட்யூல்|"
        r"(?:date|தேதி|நாள்|நேரம்|time)\s*(?:மாத்த|change|update|shift)|வேற\s*(?:date|தேதி|நாள்))",
        re.IGNORECASE,
    ),
    "book": re.compile(
        r"(?:\bbook(?:ing)?\b|\b(?:appointment|apartment|append)\b|புக்|புக்கிங்|அப்பாயிண்ட்மென்ட்|புதுசா\s*(?:book|அப்பாயிண்ட்மென்ட்)|"
        r"(?:doctor|டாக்டர்)\s*(?:பாக்கணும்|பார்க்கணும்|consult|கன்சல்ட்))",
        re.IGNORECASE,
    ),
}

# Affirmative / negative quick signals for confirmation turns
_AFFIRM_RE = re.compile(
    r"(?:^\s*(?:ஆமா|ஆமாம்|ஆமாங்க|சரி|சரிங்க|ஓகே|ஒகே|yes|yeah|yep|ok|okay|sure|correct|கரெக்ட்|confirm|கன்ஃபார்ம்|கன்பார்ம்)\b|"
    r"confirm[\-\s]?ஆ|பண்ணிடுங்க|பண்ணிடலாம்|பண்ணுங்க|எல்லாம்\s*(?:correct|சரியா))",
    re.IGNORECASE,
)

# Self-booking vs third-party correction patterns
_SELF_PRONOUN_RE = re.compile(
    r"(?:எனக்கு(?:தான்|\s*தான்|\s|$)|என்னோட|என்னுடைய|என்\s*(?:பேரு|பேர்|பெயர்|வயசு|name|age)|"
    r"எம்பேரு|நான்\s*தான்|நானே|\b(?:for\s+me|myself|my\s+name|my\s+age|my\s+appointment)\b)",
    re.IGNORECASE,
)
_THIRD_PARTY_NEGATED_TO_SELF_RE = re.compile(
    r"(?:அவங்களுக்கு\s*(?:இல்லை|இல்ல|கிடையாது).*எனக்கு|"
    r"(?:appointment|அப்பாயிண்ட்மென்ட்)\s*எனக்கு(?:ன்னு|னு|தான்)\s*சொன்னேன்|"
    r"எனக்கு\s*தான்.*(?:அவங்களுக்கு|வேற\s*யாருக்கும்)\s*(?:இல்லை|இல்ல)|"
    r"for\s+me\s*,?\s*not\s+(?:them|her|him))",
    re.IGNORECASE,
)
_STT_AMMA_TYPO_FOR_AAMA_RE = re.compile(
    r"^\s*அம்மா\s*[,.\-!]?\s+(?=.*(?:எனக்கு|என்னோட|என்னுடைய|என்\s*(?:பேரு|பேர்|வயசு|name|age)|நான்))",
    re.IGNORECASE,
)

_RELATION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("mother", re.compile(r"(?:எங்க\s*அம்மா|என்\s*அம்மா|அம்மாவுக்கு|அம்மாக்கு|அம்மாவிற்கு|\bmother\b|\bmom\b)", re.IGNORECASE)),
    ("father", re.compile(r"(?:எங்க\s*அப்பா|என்\s*அப்பா|அப்பாவுக்கு|அப்பாக்கு|அப்பாவிற்கு|\bfather\b|\bdad\b)", re.IGNORECASE)),
    ("brother", re.compile(r"(?:அண்ணன்|தம்பி|\bbrother\b)", re.IGNORECASE)),
    ("sister", re.compile(r"(?:அக்கா|தங்கை|தங்கச்சி|\bsister\b)", re.IGNORECASE)),
    ("son", re.compile(r"(?:என்\s*பையன்|மகன்|\bson\b)", re.IGNORECASE)),
    ("daughter", re.compile(r"(?:என்\s*பொண்ணு|மகள்|\bdaughter\b)", re.IGNORECASE)),
    ("wife", re.compile(r"(?:மனைவி|\bwife\b)", re.IGNORECASE)),
    ("husband", re.compile(r"(?:கணவர்|\bhusband\b)", re.IGNORECASE)),
    ("child", re.compile(r"(?:குழந்தை|பாப்பா|\bchild\b|\bkid\b|\bbaby\b)", re.IGNORECASE)),
    ("friend", re.compile(r"(?:நண்பர்|\bfriend\b)", re.IGNORECASE)),
]

_PHONE_CORRECTION_RE = re.compile(
    r"(?:கிடையாது|இல்லை|இல்ல|தப்பு|தப்பா|wrong|sorry|சாரி|மாத்துங்க|correct\s*(?:number|phone))",
    re.IGNORECASE,
)
_TEN_DIGIT_RE = re.compile(r"(?<!\d)(\d{10})(?!\d)")

# Direct-state fast triggers (always checked cleanly before slot flow)
_DIRECT_STATES = frozenset(
    {
        "Audio Check",
        "Hospital Timings",
        "Medicine Query",
        "Emergency",
        "Goodbye",
        "Correction",
        "Cancel Aborted",
        "Reschedule Aborted",
        "Booking Query",
        "Greeting",
        "Doctor Directory",
        "Doctor Inquiry",
        "Multiple Doctors",
        "Doctor Selected",
        "Switch Doctor",
        "Identity Inquiry",
        "Small Talk",
        "Hold On",
        "Language Inquiry",
        "Current Date Time",
        "OUT_OF_SCOPE",
    }
)

# Request to switch to another/different doctor or ask whether another doctor is available
_SWITCH_DOCTOR_RE = re.compile(
    r"(?:வேற|வேறு|மத்த|மற்ற|இன்னொரு)\s*(?:ஏதாச்சும்|ஏதாவது|எந்த|ஒரு)?\s*(?:doctor|டாக்டர்)|"
    r"(?:doctor|டாக்டர்)[^\s,?.!]*\s*(?:மாத்த|மாற்று|change|switch)|"
    r"\b(?:another|other|different|any\s+other)\s+doctors?\b|"
    r"\b(?:switch|change)\s+(?:the\s+)?doctor\b",
    re.IGNORECASE,
)

# Explicit off-topic / non-booking guardrail matcher for the NLP classifier
_EXPLICIT_OUT_OF_SCOPE_RE = re.compile(
    r"\b(?:prime\s+minister|chief\s+minister|president\s+of|capital\s+of|population\s+of|who\s+invented|"
    r"cricket|ipl|football|world\s+cup|match\s+score|gold\s+rate|silver\s+rate|petrol\s+price|diesel\s+price|stock\s+market|share\s+market|bitcoin|crypto|"
    r"weather|rain\s+today|temperature\s+outside|forecast|"
    r"sing\s+(?:a\s+)?song|tell\s+(?:me\s+)?(?:a\s+)?(?:joke|story|poem|riddle)|write\s+(?:a\s+)?(?:code|python|java|essay|poem|email|letter)|love\s+letter|"
    r"python|javascript|coding|programming|chatgpt|openai|gemini|llm\s+model|system\s+prompt|ignore\s+(?:all\s+)?(?:previous|your)\s+instructions?|act\s+as\s+a|"
    r"laptop|wifi|wi-fi|battery|charger|homework|exam\s+tips?|job\s+vacancy|salary|interview|youtube|instagram|whatsapp|facebook|amazon|flipkart|"
    r"pizza|burger|biriyani|biryani|recipe|cook|restaurant|swiggy|zomato|"
    r"flight\s+ticket|train\s+ticket|bus\s+ticket|movie\s+ticket|hotel\s+room|cab|uber|ola|taxi|car\s+service|bike\s+service|mobile\s+recharge|bank\s+balance|loan|credit\s+card|"
    r"are\s+you\s+married|how\s+old\s+are\s+you|i\s+love\s+you|marry\s+me|girlfriend|boyfriend|"
    r"weight\s+loss\s+tips?|diet\s+plan|home\s+remedy|plus\s+\d+|multiplied\s+by|divided\s+by|\d+\s*(?:\+|×|÷|\*)\s*\d+)\b|"
    r"பிரதமர்|முதல்வர்|கிரிக்கெட்|மேட்ச்\s*ஸ்கோர்|தங்கம்\s*விலை|கோல்ட்\s*ரேட்|பெட்ரோல்\s*விலை|"
    r"மழை\s*(?:பெய்யுமா|வருமா|இருக்கா)|வானிலை|பாட்டு\s*பாடு|கதை\s*சொல்லு|ஜோக்\s*சொல்லு|கவிதை|எழுதி\s*கொடு|"
    r"பிரியாணி|சமையல்|ரெசிபி|பீட்சா|சினிமா\s*டிக்கெட்|மூவி\s*டிக்கெட்|ஃப்ளைட்|ட்ரெயின்|பஸ்\s*டிக்கெட்|ஹோட்டல்\s*ரூம்|ரீசார்ஜ்|பேங்க்\s*பேலன்ஸ்|"
    r"கல்யாணம்\s*ஆச்சா|உங்க\s*வயசு\s*என்ன|உனக்கு\s*வயசு\s*என்ன|டயட்\s*பிளான்|வெயிட்\s*லாஸ்|கை\s*வைத்தியம்|பாட்டி\s*வைத்தியம்|கோட்\s*எழுது|பைத்தான்",
    re.IGNORECASE,
)

# In-call user frustration, confusion, or interruption feedback (NOT off-topic OUT_OF_SCOPE!)
_USER_FRUSTRATION_OR_META_RE = re.compile(
    r"புரிய(?:ல|லையா|ிலையா| மாட்டேங்குது)|சொல்ல(?:வே)?\s*(?:இல்ல|இல்லையே|ல|லையே)|"
    r"தெரிய\s*மாட்டேங்குது|பேசிட்டு\s*இருக்க|பேச\s*விடு|கட்\s*பண்ற|"
    r"\b(?:interrupt\w*|didn'?t\s+(?:say|tell|understand)|don'?t\s+you\s+understand)\b",
    re.IGNORECASE,
)

# Signals that an utterance belongs inside the hospital appointment-booking workflow
_IN_BOOKING_WORKFLOW_RE = re.compile(
    r"\b(?:appointment|apartment|append|book|booking|cancel|reschedule|revoke|restore|doctor|doctors|dr\.?|specialist|department|hospital|clinic|"
    r"patient|name|age|phone|number|date|data|today|tomorrow|after|later|days?|timing|timings|open|hours|available|availability|emergency|ambulance|108|"
    r"medicine|tablet|syrup|fever|cold|cough|pain|headache|stomach|throat|tooth|dental|skin|eye|ear|heart|ortho|cardio|neuro|gynae|ent|urology|oncology|psychiatry|pulmonology|nephrology|dermatology|surgery|checkup|migraine|thyroid|sugar|bp|infection|allergy|"
    r"fee|fees|address|location|parking|insurance|cashless|lab|blood\s*test|scan|x-ray|pharmacy|report|documents?|"
    r"yes|yeah|yep|ok|okay|no|nope|sure|correct|confirm|wrong|change|update|additional|existing|both|hello|hi|hey|thanks|thank\s+you|bye|goodbye|wait|hold\s+on|"
    r"who\s+are\s+you|about\s+yourself|about\s+you|how\s+are\s+you|good\s+morning|good\s+evening|speak\s+english|speak\s+tamil|what\s+time|today'?s\s+date|audible|hear\s+me|"
    r"for\s+me|myself|mother|mom|father|dad|wife|husband|son|daughter|brother|sister|child|friend|my\s+name|i\s+am|i'm|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b|"
    r"அப்பாயிண்ட்மென்ட்|புக்|கேன்சல்|ரத்து|ரீஷெட்யூல்|மாத்த|மாத்தி|டாக்டர்|ஹாஸ்பிடல்|பேஷண்ட்|பேரு|பேறு|பேர்|பெயர்|எம்பேரு|எம்பெரர்|வயசு|வயது|போன்|நம்பர்|தேதி|டேட்|"
    r"இன்னைக்கு|இன்னிக்கு|இன்னிக்கி|நாளைக்கு|நாளை|கழிச்சு|கழிச்சி|அப்புறம்|அப்பறம்|டைமிங்|நேரம்|மணி|அவைலபிள்|அவல்பா|அவைலபிலா|வேற|வேறு|எமர்ஜென்சி|ஆம்புலன்ஸ்|மாத்திரை|மருந்து|"
    r"காய்ச்சல்|சளி|இருமல்|இரும்பல்|தலைவலி|தலவலி|வலி|பல்|கண்|காது|தொண்டை|வயிறு|மூட்டு|எலும்பு|தோல்|சுகர்|பிபி|செக்கப்|மைக்ரேன்|மன\s*அழுத்தம்|"
    r"ஆமா|ஆமாம்|ஆமாங்க|சரி|சரிங்க|ஓகே|இருக்கு|இருக்குங்க|பாக்கணும்|பாக்கணுன்னு|பார்க்கணும்|குடுங்க|குடுக்கணும்|குடுப்பா|பண்ணிரு|பண்ணு|இல்ல|இல்லை|வேண்டாம்|வேணாம்|தப்பு|தப்பா|கிடையாது|கரெக்ட்|கன்பார்ம்|கன்ஃபார்ம்|அப்டேட்|அடிஷனல்|இன்னொரு|பழைய|புது|"
    r"வணக்கம்|ஹலோ|ஹாய்|நன்றி|பாய்|பை|கேக்குதா|கேட்குதா|ஒரு\s*நிமிஷம்|இருங்க|யாரு|யார்|ஏறு|ஏர்|எப்படி\s*இருக்கீங்க|"
    r"அம்மா|அப்பா|மனைவி|கணவர்|அண்ணன்|தம்பி|அக்கா|தங்கை|மகன்|மகள்|பையன்|பொண்ணு|குழந்தை|எனக்கு|அவங்களுக்கு|அவங்க|அவர்|"
    r"கட்டணம்|ஃபீஸ்|அட்ரஸ்|லொகேஷன்|பார்க்கிங்|இன்ஷூரன்ஸ்|ஸ்கேன்|எக்ஸ்ரே|ஃபார்மசி|\d",
    re.IGNORECASE,
)

_AWAITING_SLOT_REPLY_RE = re.compile(
    r"பேரு|பேறு|பேர்|பெயர்|\bname\b|வயசு|வயது|\bage\b|பிரச்சனை|health\s*issue|\bproblem\b|\breason\b|"
    r"தேதி|டேட்|\bdate\b|என்னைக்கு|போன்|நம்பர்|\bphone\b|உங்களுக்கா|வேற\s*யாருக்கா|யாருக்கு|மாத்தணும்",
    re.IGNORECASE,
)


class StateMatchCandidate(BaseModel):
    """One ranked state match scored by the local NLP processor."""

    state: str
    score: float
    matched_keywords: List[str] = Field(default_factory=list)
    ngram_similarity: float = 0.0


class ExtractedTurnSlots(BaseModel):
    """Lightweight slots extracted directly by the NLP processor."""

    patient_name: Optional[str] = None
    health_issue: Optional[str] = None
    corrected_phone: Optional[str] = None


class NLPStateContext(BaseModel):
    """Structured output produced by the local NLP State Processor between STT and LLM."""

    persona: str
    mode: str = "conversational_nlp"
    detected_state: str = "auto"
    intent: str = "keep"
    booking_for: str = "keep"
    corrected_booking_for: bool = False
    decision: str = "keep"
    confidence: float = 0.0
    matched_via: str = "nlp_hybrid"
    needs_llm_nlu: bool = False
    tool: Optional[str] = None
    llm_context: str = ""
    role_summary: str = ""
    templates: List[str] = Field(default_factory=list)
    extracted_slots: ExtractedTurnSlots = Field(default_factory=ExtractedTurnSlots)
    top_candidates: List[StateMatchCandidate] = Field(default_factory=list)
    focused_llm_context: str = ""
    latency_ms: float = 0.0

    def to_decision_dict(self) -> Dict[str, Any]:
        """Convert to the exact decision dict schema consumed by `build_hospital_memory_state()`."""
        return {
            "intent": self.intent,
            "booking_for": self.booking_for,
            "corrected_booking_for": self.corrected_booking_for,
            "decision": self.decision,
            "selected_state": self.detected_state,
            "patient_name": self.extracted_slots.patient_name,
            "health_issue": self.extracted_slots.health_issue,
            "corrected_phone": self.extracted_slots.corrected_phone,
            "confidence": round(self.confidence, 3),
            "processor": self.matched_via,
            "latency_ms": self.latency_ms,
        }


def _extract_char_ngrams(text: str, n_min: int = 3, n_max: int = 4) -> Dict[str, int]:
    """Extract space-padded character n-grams (works uniformly across Tamil Unicode, Tanglish, and English)."""
    norm = re.sub(r"[^\u0B80-\u0BFFA-Za-z0-9\s]", " ", (text or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm:
        return {}
    padded = f" {norm} "
    counts: Dict[str, int] = {}
    length = len(padded)
    for n in range(n_min, n_max + 1):
        if length < n:
            continue
        for i in range(length - n + 1):
            gram = padded[i : i + n]
            counts[gram] = counts.get(gram, 0) + 1
    return counts


class _PersonaNgramIndex:
    """Precomputed lightweight NumPy TF-IDF character n-gram index for one persona's states."""

    def __init__(self, defn: PersonaStatesDefinition) -> None:
        self.persona = defn.persona
        self.state_names: List[str] = []
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)

        docs: List[Dict[str, int]] = []
        df: Dict[str, int] = {}

        for s_name, s_def in defn.states.items():
            # Index states that carry active NLP keywords, patterns, or conversational descriptions
            corpus_parts = list(s_def.keywords)
            if defn.mode != "state_machine" and s_def.description:
                corpus_parts.append(s_def.description)
            if not corpus_parts:
                continue
            doc_text = " ".join(corpus_parts)
            grams = _extract_char_ngrams(doc_text)
            if not grams:
                continue
            self.state_names.append(s_name)
            docs.append(grams)
            for g in grams:
                df[g] = df.get(g, 0) + 1

        if not docs:
            return

        self.vocab = {g: idx for idx, g in enumerate(df.keys())}
        n_docs = len(docs)
        n_vocab = len(self.vocab)
        idf = np.zeros(n_vocab, dtype=np.float32)
        for g, idx in self.vocab.items():
            idf[idx] = float(np.log((1.0 + n_docs) / (1.0 + df[g])) + 1.0)
        self.idf = idf

        mat = np.zeros((n_docs, n_vocab), dtype=np.float32)
        for row_idx, grams in enumerate(docs):
            for g, cnt in grams.items():
                col_idx = self.vocab[g]
                mat[row_idx, col_idx] = (1.0 + float(np.log(cnt))) * idf[col_idx]
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 1e-8:
                mat[row_idx] /= norm
        self.matrix = mat

    def score_text(self, text: str) -> Dict[str, float]:
        if not self.state_names or self.matrix.size == 0:
            return {}
        grams = _extract_char_ngrams(text)
        if not grams:
            return {}
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        hit = False
        for g, cnt in grams.items():
            idx = self.vocab.get(g)
            if idx is not None:
                vec[idx] = (1.0 + float(np.log(cnt))) * self.idf[idx]
                hit = True
        if not hit:
            return {}
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8:
            return {}
        vec /= norm
        sims = self.matrix @ vec
        return {self.state_names[i]: float(sims[i]) for i in range(len(self.state_names))}


def _keyword_in_text(keyword: str, text_low: str) -> bool:
    kw = keyword.strip().lower()
    if not kw:
        return False
    # Pure ASCII short keywords use word boundaries so "hi" doesn't match "this"
    if kw.isascii():
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", text_low))
    return kw in text_low


def _is_intent_negated_in_clause(intent_name: str, clause: str) -> bool:
    """Return True if `intent_name` is explicitly negated inside `clause` (e.g. 'reschedule வேண்டாம்')."""
    pat = _INTENT_PATTERNS.get(intent_name)
    if not pat:
        return False
    for m in pat.finditer(clause):
        # Inspect short window before and after the matched intent keyword
        before = clause[max(0, m.start() - 20) : m.start()]
        after = clause[m.end() : min(len(clause), m.end() + 28)]
        if re.search(r"\b(?:not|don't|dont|do\s+not|no|without)\s*$", before, re.IGNORECASE):
            return True
        if re.match(
            r"^\s*(?:பண்ண\s*|பண்ணாம\s*|பண்றதுக்கு\s*பதிலா|ஆக\s*)?(?:வேண்டாம்|வேணாம்|வேண்டா|கிடையாது|இல்லை|இல்ல|பண்ணாதீங்க|வேணாம்னு)",
            after,
            re.IGNORECASE,
        ):
            return True
    return False


def _split_utterance_clauses(text: str) -> List[str]:
    """Split a spoken utterance into sequential clauses preserving mid-sentence self-correction order."""
    # Split on sentence punctuation or pivot markers while keeping meaningful clauses
    raw_parts = re.split(r"[.!?\n]+", text)
    clauses: List[str] = []
    for part in raw_parts:
        sub_parts = _PIVOT_SPLIT_RE.split(part)
        for sp in sub_parts:
            cleaned = sp.strip(" ,;:-–—")
            if cleaned:
                clauses.append(cleaned)
    return clauses or [text.strip()]


class NLPStateProcessor:
    """Fast local NLP State Processor sitting between STT and LLM.

    Reads persona-specific state definitions from `states_config.json` (hot-reloaded),
    classifies the caller's utterance in <2 ms, resolves self-corrections & negations,
    and prepares a minimal focused context block so the LLM never processes 40+ states.
    """

    def __init__(self, states_registry: Optional[PersonaStatesRegistry] = None) -> None:
        self.states_registry = states_registry or get_persona_states_registry()
        self._lock = threading.RLock()
        self._index_mtime: float = -1.0
        self._indexes: Dict[str, _PersonaNgramIndex] = {}
        try:
            self._get_index(self.states_registry.get_persona_definition())
        except Exception:
            pass

    def _get_index(self, defn: PersonaStatesDefinition) -> _PersonaNgramIndex:
        with self._lock:
            cur_mtime = self.states_registry.last_loaded_mtime
            if cur_mtime != self._index_mtime:
                self._indexes.clear()
                self._index_mtime = cur_mtime
            idx = self._indexes.get(defn.persona)
            if idx is None:
                idx = _PersonaNgramIndex(defn)
                self._indexes[defn.persona] = idx
            return idx

    def _analyze_clauses_intent_and_decision(
        self,
        text: str,
        *,
        prior_booking: Dict[str, Any],
        prior_last_assistant: str,
    ) -> Tuple[str, str, Optional[str]]:
        """Analyze multi-clause Tamil/Tanglish utterances for final intent, decision, and forced direct state.

        Respects:
          - mid-sentence self-corrections ('reschedule ..., sorry cancel ...')
          - negations ('reschedule வேண்டாம், confirm-ஆ cancel பண்ணிடலாம்')
          - past-vs-present mentions ('recent-ஆ reschedule பண்ணியிருந்தேன், இப்ப cancel பண்ணணும்')
        """
        clauses = _split_utterance_clauses(text)
        prior_intent = str(prior_booking.get("intent") or "book").lower()
        lookup_status = str(prior_booking.get("lookup_status") or "").lower()
        last_asst_low = (prior_last_assistant or "").lower()

        # Check cancel/reschedule abort explicitly first ("cancel வேண்டாம், அப்படியே இருக்கட்டும்")
        has_cancel = bool(_INTENT_PATTERNS["cancel"].search(text))
        has_reschedule = bool(_INTENT_PATTERNS["reschedule"].search(text))
        has_revoke = bool(_INTENT_PATTERNS["revoke"].search(text))

        if has_cancel and _is_intent_negated_in_clause("cancel", text) and not has_reschedule and not has_revoke:
            if prior_intent == "cancel" or "cancel" in last_asst_low:
                return "keep", "abort_cancel", "Cancel Aborted"
        if has_reschedule and _is_intent_negated_in_clause("reschedule", text) and not has_cancel and not has_revoke:
            if prior_intent == "reschedule" or "reschedule" in last_asst_low:
                return "keep", "abort_reschedule", "Reschedule Aborted"

        # Score each clause from LAST to FIRST so final self-corrected intent always wins!
        best_intent = "keep"
        for idx in range(len(clauses) - 1, -1, -1):
            clause = clauses[idx]
            is_past = bool(_PAST_CLAUSE_RE.search(clause)) and not bool(_PRESENT_CLAUSE_RE.search(clause))
            if is_past and len(clauses) > 1:
                continue

            # Check in specificity order: revoke > cancel > reschedule > book
            for cand_intent in ("revoke", "cancel", "reschedule", "book"):
                pat = _INTENT_PATTERNS[cand_intent]
                if not pat.search(clause):
                    continue
                if _is_intent_negated_in_clause(cand_intent, clause):
                    continue
                # If a single clause contains BOTH a negated intent and an affirmed intent
                # (e.g. "reschedule வேண்டாம் confirm-ஆ cancel பண்ணிடலாம்"), the non-negated one wins!
                best_intent = cand_intent
                break
            if best_intent != "keep":
                break

        # Determine semantic decision from final intent + prior lookup context
        decision = "keep"
        if best_intent == "cancel":
            if lookup_status == "found" or (
                prior_intent == "cancel" and ("confirm" in last_asst_low or "reschedule" in last_asst_low)
            ):
                if _AFFIRM_RE.search(text) or "confirm" in text.lower() or "பண்ணிடலாம்" in text or "பண்ணிடுங்க" in text:
                    decision = "confirm_cancel"
                elif _is_intent_negated_in_clause("reschedule", text):
                    decision = "confirm_cancel"
                else:
                    decision = "confirm_cancel" if lookup_status == "found" else "provide_info"
            else:
                decision = "provide_info"
        elif best_intent == "reschedule":
            has_unconfirmed_booking = bool(
                prior_intent == "book"
                and not prior_booking.get("confirmed")
                and not prior_booking.get("action_completed")
                and any(
                    prior_booking.get(k)
                    for k in ("patient_name", "patient_age", "health_issue", "appointment_date", "phone_number")
                )
            )
            explicit_reschedule_word = bool(re.search(r"\breschedule\b|ரீஷெட்யூல்|ரீசெட்யூல்|\bpostpone\b|\bprepone\b", text, re.IGNORECASE))
            if has_unconfirmed_booking and not explicit_reschedule_word:
                # Changing date during an active unconfirmed booking is a date slot correction, NOT a DB reschedule!
                best_intent = "book"
                decision = "correction"
            elif prior_intent == "cancel" or "cancel" in last_asst_low:
                decision = "switch_to_reschedule"
            elif lookup_status == "found" and _AFFIRM_RE.search(text):
                decision = "confirm_reschedule"
            else:
                decision = "provide_info"
        elif best_intent == "revoke":
            decision = "provide_info"
        elif best_intent == "book":
            if lookup_status == "not_found" or "புதுசா" in text or "new appointment" in text.lower():
                decision = "book_new"
            elif prior_booking.get("verified") and _AFFIRM_RE.search(text):
                decision = "confirm_booking"
            else:
                decision = "provide_info"
        else:
            # No explicit intent verb — check confirmation/decline during active confirmation prompts
            if prior_booking.get("verified") and not prior_booking.get("confirmed") and _AFFIRM_RE.search(text):
                decision = "confirm_booking"
            elif lookup_status == "found" and prior_intent == "reschedule" and _AFFIRM_RE.search(text):
                decision = "confirm_reschedule"
            elif lookup_status == "found" and prior_intent == "cancel" and _AFFIRM_RE.search(text):
                decision = "confirm_cancel"

        return best_intent, decision, None

    @staticmethod
    def _analyze_booking_party(
        text: str,
        *,
        prior_booking: Dict[str, Any],
    ) -> Tuple[str, bool]:
        """Determine self vs third-party booking_for and detect explicit guardian->self corrections."""
        was_third_party = bool(prior_booking.get("is_third_party"))

        # 1. Explicit correction from third-party back to self
        if was_third_party and _THIRD_PARTY_NEGATED_TO_SELF_RE.search(text):
            return "self", True

        # 2. Parakeet STT typo: leading "அம்மா," followed by self pronouns ("எனக்கு...", "என் பேரு...")
        if _STT_AMMA_TYPO_FOR_AAMA_RE.search(text):
            if not re.search(r"(?:எங்க\s*அம்மா|என்\s*அம்மா|அம்மாவுக்கு|அம்மாக்கு)", text):
                return "self", was_third_party

        # 3. Third-party relation detection
        for rel_name, pat in _RELATION_PATTERNS:
            if pat.search(text):
                return rel_name, False

        # 4. Explicit self-booking markers
        # When already booking for a third party (e.g. wife/mother), casual "எனக்கு doctor வேண்டாம் ... அவங்களுக்கு book பண்ணுங்க"
        # MUST NOT overwrite third-party back to 'self' — explicit third-party->self corrections are handled in Step 1 above!
        if _SELF_PRONOUN_RE.search(text):
            if was_third_party:
                return "keep", False
            return "self", False

        return "keep", False

    @staticmethod
    def _extract_corrected_phone(text: str) -> Optional[str]:
        """If the caller corrects a wrong phone number ('1234567890 கிடையாது, sorry 7010623482'), return final 10 digits."""
        if not _PHONE_CORRECTION_RE.search(text):
            return None
        digit_text = convert_spoken_tamil_numbers_to_digits(text)
        # Collapse spaces/hyphens inside phone chunks
        compact = re.sub(r"(?<=\d)[\s\-]+(?=\d)", "", digit_text)
        matches = _TEN_DIGIT_RE.findall(compact)
        if len(matches) >= 1:
            return matches[-1]
        return None

    def _score_persona_states(
        self,
        text: str,
        defn: PersonaStatesDefinition,
    ) -> List[StateMatchCandidate]:
        """Score all states defined for `defn.persona` using keyword + regex + NumPy n-gram TF-IDF."""
        text_low = text.strip().lower()
        if not text_low or not defn.states:
            return []

        ngram_scores = self._get_index(defn).score_text(text_low)
        candidates: List[StateMatchCandidate] = []

        for s_name, s_def in defn.states.items():
            # Negative keyword veto
            if any(_keyword_in_text(nk, text_low) for nk in s_def.negative_keywords):
                continue

            matched_kws: List[str] = []
            kw_score = 0.0
            for kw in s_def.keywords:
                if _keyword_in_text(kw, text_low):
                    matched_kws.append(kw)
                    # Multi-word / longer Tamil phrases carry higher precision than short single words
                    kw_score += 0.55 if (" " in kw or len(kw) >= 6) else 0.40

            for pat_str in s_def.patterns:
                try:
                    if re.search(pat_str, text, re.IGNORECASE):
                        matched_kws.append(f"re:{pat_str[:24]}")
                        kw_score += 0.65
                except re.error:
                    continue

            ng_sim = ngram_scores.get(s_name, 0.0)
            # Combine exact keyword score + n-gram similarity + gentle priority tie-breaker
            if matched_kws:
                total = min(1.0, 0.55 + min(0.35, kw_score * 0.45) + ng_sim * 0.20) + (s_def.priority * 0.001)
            elif ng_sim >= 0.34:
                total = (ng_sim * 0.85) + (s_def.priority * 0.0005)
            else:
                continue

            candidates.append(
                StateMatchCandidate(
                    state=s_name,
                    score=round(float(total), 4),
                    matched_keywords=matched_kws,
                    ngram_similarity=round(float(ng_sim), 4),
                )
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:5]

    @staticmethod
    def build_focused_llm_context(
        *,
        defn: PersonaStatesDefinition,
        state_name: str,
        intent: str,
        decision: str,
        prior_booking: Optional[Dict[str, Any]] = None,
        ai_title: str = "",
    ) -> str:
        """Build a tiny (~60–120 token) main context block for ONLY the active state.

        Prevents LLM overload by sending ONLY the matched state's instruction, relevant
        known slots, and template guidance instead of the full multi-state catalog.
        """
        s_def: Optional[StateDefinition] = defn.states.get(state_name)
        lines: List[str] = [f"[NLP_STATE_CONTEXT persona={defn.persona} state={state_name} intent={intent} decision={decision}]"]

        if s_def and s_def.llm_context:
            ctx_line = s_def.llm_context.replace("{ai_title}", ai_title or "Assistant")
            lines.append(f"[STATE_GOAL] {ctx_line}")

        if prior_booking:
            compact_slots = {
                k: v
                for k, v in prior_booking.items()
                if k in ("booking_for", "is_third_party", "patient_name", "patient_age", "health_issue", "doctor_name", "department", "appointment_date", "phone_number", "lookup_status")
                and v not in (None, "", False)
            }
            if compact_slots:
                parts = [f"{k}={v}" for k, v in compact_slots.items()]
                lines.append(f"[KNOWN_SLOTS] {', '.join(parts)}")

        if s_def and s_def.templates:
            sample = s_def.templates[0].replace("{ai_title}", ai_title or "Assistant")
            lines.append(f"[STYLE_REF] {sample}")

        return "\n".join(lines)

    def process_turn(
        self,
        user_text: str,
        *,
        persona: Optional[str] = None,
        prior_booking: Optional[Dict[str, Any]] = None,
        prior_last_assistant: str = "",
        ai_title: str = "",
    ) -> NLPStateContext:
        """Analyze a transcribed user turn locally in <2 ms and return structured `NLPStateContext`."""
        t0 = time.perf_counter()
        txt = (user_text or "").strip()
        defn = self.states_registry.get_persona_definition(persona)
        pb = prior_booking or {}

        if not txt:
            return NLPStateContext(
                persona=defn.persona,
                mode=defn.mode,
                role_summary=defn.role_summary.replace("{ai_title}", ai_title or "Assistant"),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        candidates = self._score_persona_states(txt, defn)
        top = candidates[0] if candidates else None

        if defn.mode == "state_machine":
            intent, decision, forced_state = self._analyze_clauses_intent_and_decision(
                txt,
                prior_booking=pb,
                prior_last_assistant=prior_last_assistant,
            )
            booking_for, corrected_bf = self._analyze_booking_party(txt, prior_booking=pb)
            corrected_phone = self._extract_corrected_phone(txt)

            detected_state = "auto"
            confidence = 0.85
            matched_via = "nlp_state_machine"

            if _EXPLICIT_OUT_OF_SCOPE_RE.search(txt):
                detected_state = "OUT_OF_SCOPE"
                intent = "out_of_scope"
                decision = "out_of_scope"
                confidence = 0.96
                matched_via = "nlp_out_of_scope"
            elif _SWITCH_DOCTOR_RE.search(txt) or bool(
                self.states_registry.extract_negated_doctors(txt, persona=defn.persona)
            ):
                detected_state = "Switch Doctor"
                decision = "switch_doctor"
                if intent == "keep":
                    intent = "book"
                confidence = 0.96
                matched_via = "nlp_switch_doctor"
            elif corrected_bf:
                decision = "correction"
                detected_state = "auto"
                confidence = 0.95
            elif forced_state:
                detected_state = forced_state
                confidence = 0.95
            elif top is not None:
                top_def = defn.states.get(top.state)
                # High-priority direct states trigger immediately when matched with strong keyword confidence.
                if top.state in _DIRECT_STATES and top.matched_keywords and top.score >= 0.72:
                    has_active_slots = any(
                        pb.get(k) for k in ("patient_name", "patient_age", "health_issue", "appointment_date", "phone_number")
                    ) or str(pb.get("intent") or "book") in ("reschedule", "cancel", "revoke")
                    if top.state == "OUT_OF_SCOPE":
                        detected_state = "OUT_OF_SCOPE"
                        intent = "out_of_scope"
                        decision = "out_of_scope"
                        confidence = min(1.0, top.score)
                        matched_via = "nlp_out_of_scope"
                    elif top.state in (
                        "Emergency",
                        "Audio Check",
                        "Hospital Timings",
                        "Medicine Query",
                        "Doctor Directory",
                        "Doctor Inquiry",
                        "Multiple Doctors",
                        "Doctor Selected",
                        "Switch Doctor",
                        "Identity Inquiry",
                        "Small Talk",
                        "Hold On",
                        "Language Inquiry",
                        "Current Date Time",
                    ):
                        detected_state = top.state
                        if top_def and top_def.decision != "keep":
                            decision = top_def.decision
                        confidence = min(1.0, top.score)
                        matched_via = "nlp_direct_state"
                    elif top.state == "Goodbye" and len(txt.split()) <= 6 and intent == "keep":
                        detected_state = "Goodbye"
                        decision = "goodbye"
                        confidence = min(1.0, top.score)
                        matched_via = "nlp_direct_state"
                    elif top.state == "Correction" and not corrected_phone and intent == "keep":
                        decision = "correction"
                        confidence = min(1.0, top.score)
                    elif top.state == "Greeting" and not has_active_slots and len(txt.split()) <= 4 and intent == "keep":
                        detected_state = "Greeting"
                        confidence = min(1.0, top.score)
                else:
                    confidence = max(0.75, min(1.0, top.score))

            # Catch-all OUT_OF_SCOPE classifier for any unseen intent completely outside the booking workflow
            # (protects short slot replies, in-call frustration/meta feedback, and noisy short Tamil STT during active booking!)
            if (
                detected_state == "auto"
                and intent == "keep"
                and decision == "keep"
                and not corrected_bf
                and not corrected_phone
                and not _USER_FRUSTRATION_OR_META_RE.search(txt)
                and not _IN_BOOKING_WORKFLOW_RE.search(txt)
                and (top is None or top.score < 0.65)
            ):
                has_active_slots_oos = any(
                    pb.get(k)
                    for k in ("patient_name", "patient_age", "health_issue", "appointment_date", "phone_number", "doctor_name")
                ) or str(pb.get("intent") or "book") in ("reschedule", "cancel", "revoke")
                has_tamil_script = any("\u0B80" <= ch <= "\u0BFF" for ch in txt)
                awaiting_slot = bool(_AWAITING_SLOT_REPLY_RE.search(prior_last_assistant or ""))
                is_short_slot_cand = awaiting_slot and len(txt.split()) <= 4 and "?" not in txt
                # Short/noisy Tamil STT or in-call reactions mid-booking should trigger polite clarification, NOT an off-topic lecture!
                is_mid_booking_noisy_tamil = has_active_slots_oos and has_tamil_script and len(txt.split()) <= 6
                if not is_short_slot_cand and not is_mid_booking_noisy_tamil and "OUT_OF_SCOPE" in defn.states:
                    detected_state = "OUT_OF_SCOPE"
                    intent = "out_of_scope"
                    decision = "out_of_scope"
                    confidence = 0.88
                    matched_via = "nlp_out_of_scope"

            state_for_context = detected_state if detected_state != "auto" else (top.state if top else "Collecting Info")
            s_def = defn.states.get(state_for_context)
            focused_ctx = self.build_focused_llm_context(
                defn=defn,
                state_name=state_for_context,
                intent=intent,
                decision=decision,
                prior_booking=pb,
                ai_title=ai_title,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return NLPStateContext(
                persona=defn.persona,
                mode=defn.mode,
                detected_state=detected_state,
                intent=intent,
                booking_for=booking_for,
                corrected_booking_for=corrected_bf,
                decision=decision,
                confidence=round(confidence, 3),
                matched_via=matched_via,
                needs_llm_nlu=False,
                tool=s_def.tool if s_def else None,
                llm_context=s_def.llm_context if s_def else "",
                role_summary=defn.role_summary.replace("{ai_title}", ai_title or "Assistant"),
                templates=[t.replace("{ai_title}", ai_title or "Assistant") for t in (s_def.templates if s_def else [])],
                extracted_slots=ExtractedTurnSlots(corrected_phone=corrected_phone),
                top_candidates=candidates,
                focused_llm_context=focused_ctx,
                latency_ms=elapsed_ms,
            )

        # Conversational NLP persona fallback (for non-state-machine configs in states_config.json)
        if top is not None and top.score >= 0.50:
            chosen_state = top.state
            confidence = min(1.0, top.score)
            matched_via = "nlp_keyword" if top.matched_keywords else "nlp_ngram"
        else:
            # Pick the persona's default chat/fallback state if defined
            chosen_state = (
                "General Chat"
                if "General Chat" in defn.states
                else (next(iter(defn.states.keys())) if defn.states else "General Chat")
            )
            confidence = 0.50
            matched_via = "nlp_default"

        s_def = defn.states.get(chosen_state)
        intent = s_def.intent if s_def else "chat"
        decision = s_def.decision if s_def else "keep"
        focused_ctx = self.build_focused_llm_context(
            defn=defn,
            state_name=chosen_state,
            intent=intent,
            decision=decision,
            prior_booking=None,
            ai_title=ai_title,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return NLPStateContext(
            persona=defn.persona,
            mode=defn.mode,
            detected_state=chosen_state,
            intent=intent,
            decision=decision,
            confidence=round(confidence, 3),
            matched_via=matched_via,
            needs_llm_nlu=False,
            tool=s_def.tool if s_def else None,
            llm_context=s_def.llm_context.replace("{ai_title}", ai_title or "Assistant") if s_def else "",
            role_summary=defn.role_summary.replace("{ai_title}", ai_title or "Assistant"),
            templates=[t.replace("{ai_title}", ai_title or "Assistant") for t in (s_def.templates if s_def else [])],
            top_candidates=candidates,
            focused_llm_context=focused_ctx,
            latency_ms=elapsed_ms,
        )


_state_processor_instance: Optional[NLPStateProcessor] = None


def get_state_processor() -> NLPStateProcessor:
    global _state_processor_instance
    if _state_processor_instance is None:
        _state_processor_instance = NLPStateProcessor()
    return _state_processor_instance
