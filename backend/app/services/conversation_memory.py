"""Deterministic multi-turn conversation memory tracker & anti-hallucination guardrail.

Maintains accurate appointment slots (Name, Age, Health Issue, Phone, Guardian/Third-Party
relation, Verification/Confirmation state, and per-slot clarity checks) backed by the
per-session JSON store (`logs/sessions/<session_id>.json`) so Gemma 4 E2B:
  - ALWAYS refers to the compact JSON booking record before responding,
  - NEVER repeats already-answered questions or enters Q&A loops,
  - frames clean natural verification sentences (never echoing raw filler transcripts),
  - treats guardians/family/friends booking on behalf of a patient properly,
  - skips unwanted hospital introductions for regular/direct callers, and
  - politely re-asks whenever Name, Age, Health Issue, or 10-digit Phone is unclear.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.services.tamil_normalizer import convert_spoken_tamil_numbers_to_digits

_DEFAULT_STATE_TEMPLATES: Dict[str, List[str]] = {
    "Greeting": [
        "வணக்கம்! ராகுல் மல்டி ஸ்பெஷாலிட்டி ஹாஸ்பிடல். உங்களுக்கு அப்பாயிண்ட்மென்ட் புக் பண்ணணுமா?",
        "ஹலோ, ஹாஸ்பிடல் புக்கிங். சொல்லுங்க, எப்படி உதவட்டும்?",
    ],
    "Booking Query": [
        "இந்த அப்பாயிண்ட்மென்ட் உங்களுக்கா, இல்ல வேற யாருக்கா?",
        "யாருக்கு அப்பாயிண்ட்மென்ட் புக் பண்ணனும்னு சொல்றீங்களா?",
    ],
    "Collecting Info": [
        "உங்க பேரு மற்றும் போன் நம்பர் சொல்லுங்க.",
        "பேஷன்ட் பேரு, ஏஜ் அப்புறம் என்ன பிரச்சனைக்காக வர்றீங்கன்னு சொல்ல முடியுமா?",
        "டாக்டர் கன்சல்ட் பண்ண போறவங்களோட டீடெயில்ஸ் கொஞ்சம் சொல்லுங்க.",
    ],
    "Verification": [
        "நான் சொல்ற டீடெயில்ஸ் கரெக்ட்டான்னு செக் பண்ணிக்கோங்க.",
        "உங்க பேரு மற்றும் விவரங்கள் எல்லாம் சரியா இருக்கா?",
    ],
    "Confirmation": [
        "இப்போ உங்க அப்பாயிண்ட்மென்ட் கன்ஃபார்ம் ஆயிடுச்சு. நீங்க இந்த குறிப்பிட்ட நேரத்திற்கு வந்துடுங்க.",
        "கன்ஃபார்ம் ஆயிடுச்சு, டாக்டர் உங்களுக்காகக் காத்திருப்பாங்க.",
    ],
}

_STATE_HEADER_RE = re.compile(r"^\s*State\s*:\s*(.+?)\s*$", re.IGNORECASE)
_TEMPLATE_BULLET_RE = re.compile(r"^\s*[*•\-]\s+(.+?)\s*$")
_SELF_BOOKING_RE = re.compile(
    r"எனக்கு(?:தான்|\s*தான்|\s|$)|என்னோட|என்னுடைய|என்\s*(?:பேரு|பேர்|பேறு|பெயர்|வயசு|name|age)|"
    r"(?:எம்பேரு|எம்பேறு|எம்பேர்)|நான்\s*தான்|நானே|"
    r"\b(?:for\s+me|myself|self|my\s+name|my\s+age|i\s+am|i'm)\b",
    re.IGNORECASE,
)
_ASKED_BOOKING_FOR_RE = re.compile(
    r"உங்களுக்கா|வேற\s*யாருக்கா|யாருக்கு\s*அப்பாயிண்ட்மென்ட்|யாருக்கு\s*book",
    re.IGNORECASE,
)


def parse_state_templates(prompt_text: Optional[str]) -> Dict[str, List[str]]:
    """Extract `State: <Name>` bullet templates from system_prompt.txt with safe defaults."""
    templates: Dict[str, List[str]] = {k: list(v) for k, v in _DEFAULT_STATE_TEMPLATES.items()}
    if not prompt_text:
        return templates

    parsed: Dict[str, List[str]] = {}
    current_state: Optional[str] = None
    canonical_map = {k.lower(): k for k in _DEFAULT_STATE_TEMPLATES}

    for line in prompt_text.splitlines():
        m_state = _STATE_HEADER_RE.match(line)
        if m_state:
            raw_name = m_state.group(1).strip()
            current_state = canonical_map.get(raw_name.lower(), raw_name)
            parsed.setdefault(current_state, [])
            continue
        if current_state:
            m_bul = _TEMPLATE_BULLET_RE.match(line)
            if m_bul:
                tmpl = m_bul.group(1).strip()
                if tmpl:
                    parsed[current_state].append(tmpl)
            elif line.strip() and not line.strip().startswith("#"):
                current_state = None

    for key, vals in parsed.items():
        if vals:
            templates[key] = vals
    return templates


@dataclass
class AppointmentMemoryState:
    turn_number: int = 1
    hospital_introduced: bool = False
    booking_for: str = "self"
    booking_for_known: bool = False
    state_name: str = "Greeting"
    patient_name: Optional[str] = None
    patient_age: Optional[str] = None
    consultation_reason: Optional[str] = None
    phone_number: Optional[str] = None
    already_verified: bool = False
    already_confirmed: bool = False
    user_confirmed: bool = False
    is_emergency: bool = False
    asked_medicine: bool = False
    asked_timings: bool = False
    is_goodbye: bool = False
    action_code: str = "ASK_NAME"
    next_action: str = ""
    fallback_reply: str = ""
    extracted_fields: Dict[str, str] = field(default_factory=dict)

    @property
    def is_third_party(self) -> bool:
        return self.booking_for != "self"

    def to_booking_dict(self) -> Dict[str, Any]:
        return {
            "booking_for": self.booking_for,
            "booking_for_known": self.booking_for_known,
            "is_third_party": self.is_third_party,
            "state_name": self.state_name,
            "patient_name": self.patient_name,
            "patient_age": self.patient_age,
            "health_issue": self.consultation_reason,
            "phone_number": self.phone_number,
            "hospital_introduced": self.hospital_introduced,
            "verified": self.already_verified,
            "confirmed": self.already_confirmed or self.user_confirmed,
        }

    def format_prompt_block(self) -> str:
        """Render a tiny, unambiguous JSON record + state-machine template guide for Gemma 4 E2B (~60 tokens)."""
        who = (
            f"{self.booking_for} (guardian calling)"
            if self.is_third_party
            else ("self" if self.booking_for_known else "UNKNOWN")
        )
        booking_json = json.dumps(
            {
                "turn": self.turn_number,
                "state": self.state_name,
                "for": who,
                "name": self.patient_name or "MISSING",
                "age": self.patient_age or "MISSING",
                "issue": self.consultation_reason or "MISSING",
                "phone": self.phone_number or "MISSING",
                "intro_done": self.hospital_introduced,
                "verified": self.already_verified,
                "confirmed": self.already_confirmed,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return (
            f"\n\n[BOOKING_JSON]\n{booking_json}\n"
            f"[STATE: {self.state_name}] [TASK: {self.action_code}] {self.next_action}\n"
            f"[GUIDE] {self.fallback_reply}"
        )


_FAMILY_RELATIONS = [
    (re.compile(r"\b(?:mother|mom|mama)\b|அம்மா", re.IGNORECASE), "அம்மா"),
    # Negative lookahead avoids matching 'அப்பா' inside 'அப்பாயிண்ட்மென்ட்' (appointment)!
    (re.compile(r"\b(?:father|dad|papa)\b|அப்பா(?!யி|யீ|இ)", re.IGNORECASE), "அப்பா"),
    (re.compile(r"\b(?:elder\s*brother|brother)\b|அண்ண", re.IGNORECASE), "அண்ணன்"),
    (re.compile(r"\b(?:younger\s*brother)\b|தம்பி", re.IGNORECASE), "தம்பி"),
    (re.compile(r"\b(?:elder\s*sister|sister)\b|அக்கா", re.IGNORECASE), "அக்கா"),
    (re.compile(r"\b(?:younger\s*sister)\b|தங்கை|தங்கச்சி", re.IGNORECASE), "தங்கை"),
    (re.compile(r"\b(?:son|boy)\b|மகன்|பையன்", re.IGNORECASE), "மகன்"),
    (re.compile(r"\b(?:daughter|girl)\b|மகள்|பொண்ணு", re.IGNORECASE), "மகள்"),
    (re.compile(r"\b(?:child|kid|baby)\b|குழந்தை|பாப்பா", re.IGNORECASE), "குழந்தை"),
    (re.compile(r"\b(?:wife|spouse)\b|மனைவி", re.IGNORECASE), "மனைவி"),
    (re.compile(r"\b(?:husband)\b|கணவர்", re.IGNORECASE), "கணவர்"),
    (re.compile(r"\b(?:grandfather|grandpa)\b|தாத்தா", re.IGNORECASE), "தாத்தா"),
    (re.compile(r"\b(?:grandmother|grandma)\b|பாட்டி", re.IGNORECASE), "பாட்டி"),
    (re.compile(r"\b(?:uncle|aunt|aunty)\b|மாமா|அத்தை|சித்தப்பா|சித்தி", re.IGNORECASE), "relative"),
    (re.compile(r"\b(?:friend|colleague|neighbor|neighbour|cousin|relative)\b|நண்பர்|பிரெண்ட்", re.IGNORECASE), "friend"),
    (re.compile(r"வேற\s*ஒருத்தர்|\b(?:someone\s+else|for\s+my\s+patient|on\s+behalf)\b", re.IGNORECASE), "patient"),
]

# Caller identifying themselves as the guardian ("பானு பேசல நான் அவங்க பையன் பேசுறேன்" -> caller is son, NOT patient!)
_CALLER_IDENTITY_RE = re.compile(
    r"(?:நான்|பேசல|i\s+am|i'm).*?(?:பையன்|மகன்|மகள்|பொண்ணு|கணவர்|மனைவி|அண்ணன்|தம்பி|அக்கா|தங்கை|friend|son|daughter|husband|wife|brother|sister|guardian).*?(?:பேசுறேன்|பேசறேன்|speaking|calling)",
    re.IGNORECASE,
)

# Third-person indicators when caller doesn't name a specific relation yet (e.g. "patient name வந்து பானு", "அவங்களுக்கு")
_THIRD_PERSON_HINT_RE = re.compile(
    r"அவங்க(?:ளுக்கு|ளோட|\s)|அவர்(?:களுக்கு|க்கு|ஓட|\s)|பேஷண்ட்(?:-?ஓட)?\s*(?:பேரு|பேர்|பேறு|பேர|வயசு|name|age)|"
    r"\b(?:patient(?:'s|-?ஓட)?\s+(?:name|age)|for\s+him|for\s+her|her\s+name|his\s+name|their\s+name)\b",
    re.IGNORECASE,
)
_SELF_PRONOUN_RE = re.compile(
    r"என்\s*(?:பேரு|பேர்|பேறு|பெயர்|name)|(?:எம்பேரு|எம்பேறு|எம்பேர்|எம்பேர)|என்னோட\s*(?:பேரு|பேர்|வயசு|age)|என்னுடைய\s*(?:பேரு|வயசு)|"
    r"எனக்கு\s+(?:கொஞ்சம்|ரொம்ப|வயசு|காய்ச்சல்|தலைவலி|தல\s*வலி|செலவலி|fever|headache|cold|cough|pain|வலி|உடம்பு)|"
    r"\b(?:my\s+name|my\s+age|for\s+myself|for\s+me)\b",
    re.IGNORECASE,
)

_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s\-]*)?(\d{10})(?!\d)")
_PHONE_GROUPED_RE = re.compile(r"(?<!\d)(\d{3,5}[\s\-]+\d{3,5}(?:[\s\-]+\d{2,4})?)(?!\d)")

_AGE_EXPLICIT_RE = re.compile(
    r"(?:வயசு|வயது|வைசு|\bage\b)\s*(?:வந்து|இக்கு|தான்|is)?\s*[:\-]?\s*(\d{1,3})\b|"
    r"(?<!\d)(\d{1,3})\s*(?:வயசு|வயது|வைசு|years?\s*old\b|yrs?\b|years?\b)",
    re.IGNORECASE,
)
_BARE_AGE_RE = re.compile(r"^\s*(\d{1,3})\s*[.,!?]*\s*$")

_NAME_EXPLICIT_PATTERNS = [
    re.compile(
        r"(?:(?:என்|என்னோட|என்னுடைய|அவங்க|அவங்களோட|அவரோட|பேஷண்ட்(?:-?ஓட)?|patient(?:'s|-?ஓட)?)\s*(?:பேரு|பேர்|பேறு|பேர|பெயர்|name)|"
        r"எம்பேரு|எம்பேறு|எம்பேர்|எம்பேர|பேரு|பேர்|பேறு|பேர|பெயர்)\s*[:\-]?\s*(?:வந்து\s+)?([^\d,.;?!\n]{2,36})",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:my\s+name\s+is|her\s+name\s+is|his\s+name\s+is|patient(?:'s)?\s+name\s+is|name\s+is|i\s+am|i'm)\s+([A-Za-z\u0B80-\u0BFF]+(?:\s+[A-Za-z\u0B80-\u0BFF]+)?)",
        re.IGNORECASE,
    ),
]

_CORRECTION_RE = re.compile(
    r"தப்பு|தப்பா|தவறு|மாத்து|மாத்த|மாற்ற|சரி\s*இல்ல|கரெக்ட்\s*இல்ல|"
    r"\b(?:wrong|incorrect|mistake|change|update|not\s+correct|not\s+right)\b",
    re.IGNORECASE,
)

_AUDIO_CHECK_RE = re.compile(
    r"கேக்குதா|கேட்குதா|கேக்குதுங்களா|\b(?:can\s+you\s+hear|are\s+you\s+there)\b",
    re.IGNORECASE,
)

_NEW_BOOKING_RE = re.compile(
    r"இன்னொரு\s*(?:அப்பாயி|புக்கிங்|பேஷண்ட்|appointment)|வேற\s*ஒரு\s*(?:அப்பாயி|புக்கிங்|பேஷண்ட்|appointment)|"
    r"புது\s*(?:அப்பாயி|appointment)|\b(?:another\s+appointment|new\s+appointment|book\s+another)\b",
    re.IGNORECASE,
)

_BOOKING_PHRASE_RE = re.compile(
    r"அப்பாயி|புக்|பண்ணோ|பண்ணணும்|பண்ணனும்|டாக்டர்|கேக்குதா|கேட்குதா|\b(?:appointment|book|doctor|device|active)\b",
    re.IGNORECASE,
)

# Direct hospital / regular-visitor intent on Turn 1 -> caller ALREADY knows they called the hospital!
_DIRECT_HOSPITAL_INTENT_RE = re.compile(
    r"அப்பாயி|டாக்டர்|செக்கப்|புக்|உடம்பு|ஏற்கனவே|பேஷண்ட்|டைமிங்|எமர்ஜென்சி|"
    r"\b(?:appointment|doctor|checkup|check[\-\s]?up|book|booking|regular|already|follow[\-\s]?up|visited|patient|timing|emergency)\b",
    re.IGNORECASE,
)

_SYMPTOM_RE = re.compile(
    r"காய்ச்சல்|ஜுரம்|தலைவலி|தல\s*வலி|தலை\s*வலி|தளவளி|தலவலி|செலவலி|சளி|இருமல்|வலி|மூட்டு|வயிறு|வயித்து|பல்|கண்|தோல்|தொண்டை|த்ரோட்|செக்கப்|சுகர்|பிபி|வாந்தி|பேதி|அலர்ஜி|காயம்|சோர்வு|தலைசுற்றல்|"
    r"\b(?:fever|headache|cold|cough|pain|stomach|knee|joint|back|tooth|dental|eye|skin|checkup|check-up|allergy|vomit|vomiting|bp|sugar|diabetes|throat|injury|dizzy|dizziness|infection|rash|ear|romatoid|rheumatoid|arthritis|thyroid|migraine|sinus|gastric|acidity|ulcer|asthma|wheezing|weakness)\b",
    re.IGNORECASE,
)

_META_NON_SYMPTOM_RE = re.compile(
    r"பேசல|பேசுறேன்|பேசறேன்|புரியல|புரியில|திருப்பி\s*திருப்பி|சொல்லிட்டேன்|வேண்டாம்னு|"
    r"\b(?:already\s+told|told\s+you|i\s+am\s+speaking|not\s+speaking)\b",
    re.IGNORECASE,
)

_GENERIC_NON_SYMPTOM_WORDS = frozenset({
    "problem", "problems", "issue", "issues", "பிரச்சனை", "சிக்கல்",
    "doctor", "டாக்டர்", "consult", "appointment", "அப்பாயிண்ட்மென்ட்",
    "book", "புக்", "பண்ணும்", "பண்ணணும்", "பண்ணனும்", "நாங்க", "அந்த", "இருக்கு",
})

_EMERGENCY_RE = re.compile(
    r"நெஞ்சு\s*வலி|நெஞ்சுவலி|மூச்சு\s*திணறல்|மூச்சுத்\s*திணறல்|ரத்தப்போக்கு|அதிக\s*ரத்தம்|மயக்கம்|மயங்கி|"
    r"\b(?:chest\s*pain|breathing\s*(?:trouble|difficulty|problem)|heavy\s*bleeding|unconscious|heart\s*attack|stroke)\b",
    re.IGNORECASE,
)

_MEDICINE_RE = re.compile(
    r"மாத்திரை|மருந்து|டேப்லெட்|சிரப்|\b(?:medicine|tablet|tablets|pills?|syrup|paracetamol|dolo|antibiotic|prescribe)\b",
    re.IGNORECASE,
)

_TIMINGS_RE = re.compile(
    r"டைமிங்|எத்தனை\s*மணி\s*வரை|எப்போ\s*திற|ஓப்பன்|\b(?:timing|timings|open|opening\s*hours|working\s*hours|close)\b",
    re.IGNORECASE,
)

_AFFIRM_RE = re.compile(
    r"^(?:ஆ|ஆஹ்|உம்|ம்|ஆமா|ஆமாம்|ஆமாங்க|ஆம்|சரி|சரிங்க|கரெக்ட்|கரெக்டு|correct[\-]?ஆ|ஓகே|ஓகேங்க|"
    r"எல்லாம்\s*சரி|எல்லாமே\s*சரி|கன்பார்ம்|கன்பார்ம்\s*பண்ணுங்க|yes|yeah|yep|ok|okay|correct|all\s*correct|confirm|sure|right|fine)[\s,!.?]*$",
    re.IGNORECASE,
)

_GOODBYE_RE = re.compile(
    r"^(?:இல்ல[\s,]*)?(?:all\s*fine[\s,]*)?(?:super\s*cool[\s,]*)?(?:நன்றி|ரொம்ப\s*நன்றி|தேங்க்ஸ்|தாங்க்ஸ்|பாய்|பை|thanks|thank\s*you|bye|goodbye|nothing\s*else|no\s*thanks)[\s,!.?]*$",
    re.IGNORECASE,
)

_NON_NAME_WORDS = frozenset({
    "ஹலோ", "ஹெல்லோ", "ஹல்லோ", "வணக்கம்", "ஹாய்", "hello", "hi", "hey", "ok", "okay", "yes", "no", "சரி", "சரிங்க",
    "சரிதான்", "சரியா", "இருக்கு", "இதெல்லாம்", "எல்லாமே", "கரெக்ட்", "கரெக்டா", "கன்பார்ம்",
    "ஆமா", "ஆமாம்", "ஆமாங்க", "ஆமாஹ்", "ஆமாஹ", "ஆம", "ஆ", "ஆ்", "ஆனா", "உம்", "ம்", "இல்ல", "இல்லை", "இல்லங்க",
    "தப்பு", "தப்பா", "தவறு", "மாத்து", "மாத்த", "மாத்தும்", "மாத்தணும்", "மாற்றணும்", "அதை", "கொஞ்சம்",
    "அப்பாயிண்ட்மென்ட்", "அப்பாயின்ட்மென்ட்", "அப்பாயிண்ட்மெண்ட்", "டாக்டர்", "வேணும்", "புக்", "பண்ணோஹ்", "பண்ணோ", "பண்ணணும்", "பண்ணனும்",
    "ஒரு", "appointment", "doctor", "book", "actually", "actual", "அக்டுஅல்ா", "wrong", "change", "update",
    "of", "the", "a", "an", "is", "my", "her", "his", "patient", "patient-ஓட", "name", "where", "for", "to", "i", "am",
    "that", "that's", "it", "again", "all", "bro", "with", "device", "active", "super", "cool", "thanks", "fine",
    "பேஷண்ட்", "பேஷண்ட்-ஓட", "படின்ட்", "படட்", "பேரு", "பேறு", "பேர்", "பேர", "பெயர்", "எம்பேறு", "எம்பேரு",
    "வந்து", "யாருன்னா", "என்", "என்னுடைய", "என்னோடைய", "என்னோட", "அவங்களோட", "அவங்க", "அவர்", "அவரோட", "உங்க",
    "அம்மா", "அப்பா", "அண்ணன்", "தம்பி", "அக்கா", "தங்கை", "பையன்", "மகன்", "மகள்", "பொண்ணு",
    "அண்ணனுக்கு", "அம்மாவுக்கு", "அம்மாக்கு", "அப்பாவுக்கு", "அக்காவுக்கு", "தம்பிக்கு",
    "பேசல", "பேசுறேன்", "பேசறேன்", "வேண்டாம்னு", "புரியிலையே", "புரியல", "already", "சொல்லிட்டேன்",
    "ஆஹ்", "ஆஹ", "ஆஹா", "ஹ", "சார்", "மேடம்",
})

_CLEAN_SYMPTOM_MAP = [
    (re.compile(r"காய்ச்சல்|ஜுரம்|\bfever\b", re.IGNORECASE), "fever"),
    (re.compile(r"தலைவலி|தலை\s*வ(?:லி|ளி|ழி)|தல\s*வ(?:லி|ளி|ழி)|தள\s*வ(?:லி|ளி|ழி)|தளவளி|தலவலி|செலவலி|\bheadache\b", re.IGNORECASE), "headache"),
    (re.compile(r"தொண்டை\s*வலி|த்ரோட்\s*பெயின்|\bthroat\s*pain\b|\bthroat\b", re.IGNORECASE), "throat pain"),
    (re.compile(r"குமட்ட|கொமட்ட|கொோமட்ட|\bnausea\b", re.IGNORECASE), "nausea"),
    (re.compile(r"சளி|\bcold\b", re.IGNORECASE), "cold"),
    (re.compile(r"இருமல்|இரும்பல்|இரும்பல|எரும்பல்|எரும்பல|\bcough\b", re.IGNORECASE), "cough"),
    (re.compile(r"rumat[a-z]*|romat[a-z]*|rheumat[a-z]*|arthritis", re.IGNORECASE), "rheumatoid problem"),
    (re.compile(r"மூட்டு\s*வலி|\bknee\s*pain\b|\bjoint\s*pain\b", re.IGNORECASE), "joint pain"),
    (re.compile(r"கை\s*வலி|கைவலி|கைவளி|கை\s*வளி|\b(?:hand|arm)\s*pain\b", re.IGNORECASE), "hand pain"),
    (re.compile(r"கால்\s*வலி|கால்வலி|கால்வளி|கால்\s*வளி|\bleg\s*pain\b", re.IGNORECASE), "leg pain"),
    (re.compile(r"வ(?:யி|ைி|ை)(?:று|த்து|ற|ரு)?\s*வலி|\bstomach\s*pain\b|\babdominal\s*pain\b", re.IGNORECASE), "stomach pain"),
    (re.compile(r"முதுகு\s*வலி|\bback\s*pain\b", re.IGNORECASE), "back pain"),
    (re.compile(r"உடம்பு\s*வ(?:லி|ளி|ழி)|\bbody\s*pain\b", re.IGNORECASE), "body pain"),
    (re.compile(r"பல்\s*வலி|\btooth\s*pain\b|\bdental\b", re.IGNORECASE), "tooth pain"),
    (re.compile(r"\bthyroid\b", re.IGNORECASE), "thyroid issue"),
    (re.compile(r"\bmigraine\b", re.IGNORECASE), "migraine"),
    (re.compile(r"\bsinus\b", re.IGNORECASE), "sinus issue"),
    (re.compile(r"\b(?:gastric|acidity|gas\s*trouble)\b", re.IGNORECASE), "gastric issue"),
    (re.compile(r"\b(?:asthma|wheezing)\b", re.IGNORECASE), "breathing issue"),
    (re.compile(r"\binfection\b", re.IGNORECASE), "infection"),
    (re.compile(r"கண்|\beye\b", re.IGNORECASE), "eye issue"),
    (re.compile(r"வாந்தி|\bvomit", re.IGNORECASE), "vomiting"),
    (re.compile(r"தோல்|அலர்ஜி|\bskin\b|\ballergy\b|\brash\b", re.IGNORECASE), "skin allergy"),
    (re.compile(r"சுகர்|\bsugar\b|\bdiabetes\b", re.IGNORECASE), "sugar checkup"),
    (re.compile(r"பிபி|\bbp\b|\bblood\s*pressure\b", re.IGNORECASE), "BP checkup"),
    (re.compile(r"செக்கப்|\bcheck[\-\s]?up\b", re.IGNORECASE), "general checkup"),
]

_FRUSTRATION_RE = re.compile(
    r"சொல்லிட்டேன்|புரிய\s*மாட்டேங்கு|அல்ரெடி|ஏற்கனவே\s*சொன்|திருப்பி\s*திருப்பி|\balready\s+told\b|\btold\s+you\b",
    re.IGNORECASE,
)

# Leading discourse fillers & pronouns to strip when cleaning free-form medical reason phrases
_REASON_FILLER_LEAD_RE = re.compile(
    r"^(?:(?:ஆஹ்|ஆஹ|ஆ|உம்|ம்|சரி|ஓகே|actual[\-]?ஆ|actually|வந்து|எனக்கு|அவங்களுக்கு|உங்களுக்கு|"
    r"என்னோட\s+\S+|என்னுடைய\s+\S+|கொஞ்சம்|ரொம்ப|இப்போ|ஒரு|just|well|so|um+|uh+)\s*)+",
    re.IGNORECASE,
)
_REASON_INTENT_SPLIT_RE = re.compile(
    r"(?:\bso\b|அதனால|doctor|டாக்டர்|appointment|அப்பாயிண்ட்மென்ட்|பாக்கணும்|பாக்கலன்னு|பார்க்கணும்|check\s*பண்ண|வரணும்|consult|என்ன\s*மாத்திரை|என்ன\s*மருந்து|what\s+medicine)",
    re.IGNORECASE,
)
_REASON_TRAIL_VERB_RE = re.compile(
    r"(?:\s+(?:இருக்குது|இருக்கு|இருக்காங்க|இருக்கோம்|இருக்கேன்|ஆகிடுச்சு|வந்திருக்கு|பண்ணணும்|பண்ணும்|இருக்குங்க|is\s+there|problem\s+irukku))+$",
    re.IGNORECASE,
)


_TAMIL_MULTI_LETTER_INITIALS: List[Tuple[str, str]] = [
    ("டபிள்யூ", "W"),
    ("ஹெச்", "H"),
    ("எஃப்", "F"),
    ("எக்ஸ்", "X"),
    ("க்யூ", "Q"),
    ("ஸெட்", "Z"),
    ("எஸ்", "S"),
    ("ஆர்", "R"),
    ("எம்", "M"),
    ("என்", "N"),
    ("எல்", "L"),
]

_TAMIL_SPACED_INITIAL_MAP: Dict[str, str] = {
    "ஏ": "A", "பீ": "B", "பி": "B", "சீ": "C", "சி": "C", "டீ": "D", "டி": "D",
    "ஈ": "E", "எஃப்": "F", "ஜீ": "G", "ஜி": "G", "ஹெச்": "H", "ஐ": "I",
    "ஜே": "J", "கே": "K", "எல்": "L", "எம்": "M", "என்": "N", "ஓ": "O",
    "க்யூ": "Q", "ஆர்": "R", "எஸ்": "S", "யூ": "U", "வீ": "V", "வி": "V",
    "டபிள்யூ": "W", "எக்ஸ்": "X", "வை": "Y", "ஸெட்": "Z",
}

# Genuine Tamil names starting with 'வீ' that must NOT be split as 'V. ...'
_VEE_NATURAL_NAME_RE = re.compile(r"^(?:வீர|வீணா|வீனா|வீம|வீழி|வீதி)")


def _normalize_person_name(name: str) -> Tuple[str, bool]:
    """Normalize South Indian names with initials ('V.Banu'/'VBanu'/'வீபானு' -> 'V. Banu'/'V. பானு').

    Returns (normalized_name, has_initial).
    """
    s = re.sub(r"\s+", " ", (name or "").strip(" ,.;:?!\"'"))
    if not s:
        return s, False

    # 1. Explicit Latin initials: 'V.Banu', 'V. Banu', 'V Banu', 'S. K. Rahul', 'V. பானு'
    m_lat = re.match(r"^([A-Za-z])\.?\s*([A-Za-z])\.?\s+([A-Za-z\u0B80-\u0BFF]{2,})$", s)
    if m_lat:
        return f"{m_lat.group(1).upper()}. {m_lat.group(2).upper()}. {m_lat.group(3)}", True

    m_lat1 = re.match(r"^([A-Za-z])\.?\s+([A-Za-z\u0B80-\u0BFF]{2,})$", s)
    if m_lat1:
        return f"{m_lat1.group(1).upper()}. {m_lat1.group(2)}", True

    m_lat_dot = re.match(r"^([A-Za-z])\.([A-Za-z\u0B80-\u0BFF]{2,})$", s)
    if m_lat_dot:
        return f"{m_lat_dot.group(1).upper()}. {m_lat_dot.group(2)}", True

    # CamelCase fused initial like 'VBanu' or 'SRahul'
    m_camel = re.match(r"^([A-Z])([A-Z][a-z]{2,})$", s)
    if m_camel:
        return f"{m_camel.group(1)}. {m_camel.group(2)}", True

    # 2. Spaced Tamil spoken initial + name: 'வீ பானு', 'வீ. பானு', 'எஸ் ராகுல்', 'கே கார்த்திக்'
    parts = s.split()
    if len(parts) == 2:
        p0 = parts[0].rstrip(".")
        if p0 in _TAMIL_SPACED_INITIAL_MAP and len(parts[1]) >= 2:
            return f"{_TAMIL_SPACED_INITIAL_MAP[p0]}. {parts[1]}", True

    # 3. Fused Tamil spoken initial + name (single word from Parakeet STT):
    #    - Unambiguous multi-letter initials: 'எஸ்ராகுல்' -> 'S. ராகுல்', 'ஆர்லட்சுமி' -> 'R. லட்சுமி'
    if len(parts) == 1:
        for tam_init, lat_init in _TAMIL_MULTI_LETTER_INITIALS:
            if s.startswith(tam_init) and len(s) - len(tam_init) >= 3:
                rest = s[len(tam_init):].lstrip(". ")
                if rest and "\u0B80" <= rest[0] <= "\u0BFF":
                    return f"{lat_init}. {rest}", True

        # 'வீபானு' -> 'V. பானு' (skip genuine Tamil names like 'வீரப்பன்', 'வீணா')
        if s.startswith("வீ") and len(s) >= 5 and not _VEE_NATURAL_NAME_RE.match(s):
            rest = s[2:].lstrip(". ")
            if rest and "\u0B80" <= rest[0] <= "\u0BFF":
                return f"V. {rest}", True

    return s, False


def _clean_extracted_name(raw: str) -> Optional[str]:
    text = re.split(
        r"(?:வயசு|வயது|வைசு|age|,|(?<![A-Za-z])\.(?![A-Za-z\u0B80-\u0BFF])|எனக்கு|அவங்களுக்கு|அவங்க|அவர்|என்னோட|என்னுடைய|என்\s+(?:அம்மா|அப்பா|அண்ணன்|தம்பி|அக்கா|தங்கை|மகன்|மகள்|மனைவி|கணவர்|friend)|போன்|phone|\d|னு\b|ன்னு\b)",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    text = re.sub(r"\s+", " ", text).strip(" ,.;:?!\"'")
    words: List[str] = []
    for w in text.split():
        wl = w.lower().strip(" ,.;:?!\"'")
        if not wl or wl in _NON_NAME_WORDS or wl.endswith("-ஓட") or wl.endswith("'s"):
            continue
        words.append(w)
    if not words or len(words) > 3:
        return None
    candidate = " ".join(words)
    if len(candidate) < 2 or _SYMPTOM_RE.search(candidate) or _META_NON_SYMPTOM_RE.search(candidate):
        return None
    normalized, _ = _normalize_person_name(candidate)
    return normalized if len(normalized) >= 2 else None


def _is_valid_phone(digits: str) -> bool:
    """Validate a clean 10-digit phone number (rejecting degenerate all-same sequences like 0000000000)."""
    return len(digits) == 10 and digits.isdigit() and len(set(digits)) >= 3


def _extract_phone(text: str) -> Optional[str]:
    for candidate in (text, convert_spoken_tamil_numbers_to_digits(text)):
        # 1. Exact 10-digit (with optional +91 prefix)
        m = _PHONE_RE.search(candidate)
        if m and _is_valid_phone(m.group(1)):
            return m.group(1)
        # 2. 12-digit Indian country code (91[6-9]XXXXXXXXX) or 11-digit trunk zero (0[6-9]XXXXXXXXX)
        m_cc = re.search(r"(?<!\d)(?:91|0)([6-9]\d{9})(?!\d)", candidate)
        if m_cc and _is_valid_phone(m_cc.group(1)):
            return m_cc.group(1)
        # 3. Spaced / hyphenated phone groups (e.g. "70106 23482", "07010-623482", "91 70106 23482")
        m2 = _PHONE_GROUPED_RE.search(candidate)
        if m2:
            digits = re.sub(r"\D", "", m2.group(1))
            if len(digits) == 12 and digits.startswith("91") and digits[2] in "6789":
                digits = digits[2:]
            elif len(digits) == 11 and digits.startswith("0") and digits[1] in "6789":
                digits = digits[1:]
            if _is_valid_phone(digits):
                return digits
    return None


def _extract_age(text: str, prev_assistant: str) -> Optional[str]:
    m = _AGE_EXPLICIT_RE.search(text)
    if m:
        val = int(m.group(1) or m.group(2))
        if 1 <= val <= 110:
            return str(val)
    asked_age = bool(re.search(r"வயசு|வயது|வைசு|ஏஜ்|\bage\b", prev_assistant, re.IGNORECASE))
    if asked_age and not _PHONE_RE.search(text):
        m_bare = _BARE_AGE_RE.match(text)
        if m_bare:
            val = int(m_bare.group(1))
            if 1 <= val <= 110:
                return str(val)
        nums = [int(x) for x in re.findall(r"(?<!\d)(\d{1,3})(?!\d)", text)]
        for val in nums:
            if 1 <= val <= 110:
                return str(val)
    return None


def _extract_name(text: str, prev_assistant: str, *, has_existing_name: bool = False) -> Optional[str]:
    if _CALLER_IDENTITY_RE.search(text):
        return None
    for pat in _NAME_EXPLICIT_PATTERNS:
        for m in pat.finditer(text):
            raw_cand = m.group(1)
            if _CORRECTION_RE.search(raw_cand):
                continue
            cleaned = _clean_extracted_name(raw_cand)
            if cleaned:
                return cleaned
    if has_existing_name:
        return None
    if re.search(r"சரியா|கரெக்டா|correct|வெரிபை|செக்\s*பண்ணிக்கலாம்|check\s*பண்ணிக்கலாம்|confirm\s*பண்ணிக்கலாம்", prev_assistant, re.IGNORECASE):
        return None
    if _AFFIRM_RE.match(text) or _CORRECTION_RE.search(text) or _BOOKING_PHRASE_RE.search(text) or _META_NON_SYMPTOM_RE.search(text):
        return None
    if len(text.split()) > 4:
        return None
    asked_name = bool(re.search(r"பேரு|பேறு|பேர்|பெயர்|டீடெயில்ஸ்|\bname\b|\bdetails\b", prev_assistant, re.IGNORECASE))
    if asked_name and not _PHONE_RE.search(text) and not _BARE_AGE_RE.match(text):
        cleaned = _clean_extracted_name(text)
        if cleaned:
            return cleaned
    return None


def _clean_reason_phrase(text: str) -> Optional[str]:
    """Distill a free-form spoken symptom reply into a crisp 1-4 word topic (never raw filler transcripts)."""
    if _META_NON_SYMPTOM_RE.search(text) or _CALLER_IDENTITY_RE.search(text):
        return None
    s = _REASON_INTENT_SPLIT_RE.split(text, maxsplit=1)[0]
    s = re.sub(r"[.?!,;]+", " ", s).strip()
    s = _REASON_FILLER_LEAD_RE.sub("", s).strip()
    s = _REASON_TRAIL_VERB_RE.sub("", s).strip()
    words = [
        w for w in s.split()
        if w.lower() not in _NON_NAME_WORDS and w.lower() not in _GENERIC_NON_SYMPTOM_WORDS
    ]
    if not words:
        return None
    cleaned = " ".join(words[:4]).strip(" ,.;:?!-")
    return cleaned if len(cleaned) >= 3 else None


def _extract_reason(text: str, prev_assistant: str) -> Optional[str]:
    matched_symptoms: List[str] = []
    for pat, label in _CLEAN_SYMPTOM_MAP:
        if pat.search(text) and label not in matched_symptoms:
            matched_symptoms.append(label)
    if matched_symptoms:
        specific = [s for s in matched_symptoms if s != "general checkup"]
        chosen = specific if specific else matched_symptoms
        return ", ".join(chosen[:4])

    if _META_NON_SYMPTOM_RE.search(text) or _CALLER_IDENTITY_RE.search(text):
        return None

    if _SYMPTOM_RE.search(text):
        cleaned = _clean_reason_phrase(text)
        if cleaned:
            return cleaned

    if re.search(r"சரியா|கரெக்டா|correct|வெரிபை|செக்\s*பண்ணிக்கலாம்|check\s*பண்ணிக்கலாம்|confirm\s*பண்ணிக்கலாம்", prev_assistant, re.IGNORECASE):
        return None
    asked_reason = bool(re.search(r"பிரச்சனை|எதுக்கு|செக்கப்|checkup|health\s*issue|\breason\b", prev_assistant, re.IGNORECASE))
    if asked_reason and not _PHONE_RE.search(text) and not _BARE_AGE_RE.match(text):
        if not _AFFIRM_RE.match(text) and not _CORRECTION_RE.search(text) and not _AUDIO_CHECK_RE.search(text):
            cleaned = _clean_reason_phrase(text)
            if cleaned and len(cleaned) <= 45:
                return cleaned
    return None


def _build_ask_fallback(
    slot_key: str,
    state: AppointmentMemoryState,
    *,
    ack: str = "சரிங்க",
    confirm_name: bool = False,
) -> str:
    has_rel = state.booking_for not in ("self", "someone else", "patient")
    if slot_key == "name":
        if state.is_third_party:
            if has_rel:
                return f"{ack}, உங்க {state.booking_for}-க்கு appointment book பண்ணிடலாம். அவங்க name என்னங்க?"
            return f"{ack}, அவங்களுக்கு appointment book பண்ணிடலாம். Patient name என்னங்க?"
        return f"{ack}, கண்டிப்பா book பண்ணிடலாம், உங்க name என்னங்க?"
    if slot_key == "age":
        if state.is_third_party:
            if state.patient_name:
                if confirm_name:
                    return f"{ack}, patient {state.patient_name} தானே? அவங்க age எத்தனைங்க?"
                return f"{ack}, patient {state.patient_name}-க்கு age எத்தனைங்க?"
            return f"{ack}, அவங்க age எத்தனைங்க?"
        if state.patient_name:
            if confirm_name:
                return f"{ack}, {state.patient_name} தானே? உங்க age எத்தனைங்க?"
            return f"{ack} {state.patient_name}, உங்க age எத்தனைங்க?"
        return f"{ack}, உங்க age எத்தனைங்க?"
    if slot_key == "reason":
        if state.is_third_party:
            return f"{ack}, அவங்களுக்கு என்ன health issue-க்காக doctor-அ பாக்கணும்?"
        if state.patient_name:
            return f"{ack} {state.patient_name}, இப்போ என்ன health issue-க்காக doctor-அ பாக்கணும்?"
        return f"{ack}, இப்போ என்ன health issue-க்காக doctor-அ பாக்கணும்?"
    # phone
    if state.is_third_party:
        return f"{ack}, appointment update-க்கு உங்க 10-digit contact phone number சொல்றீங்களா?"
    return f"{ack}, உங்க 10-digit phone number சொல்ல முடியுமா?"


def build_hospital_memory_state(
    history: Optional[List[Dict[str, str]]],
    current_user_text: str,
    *,
    prior_booking: Optional[Dict[str, Any]] = None,
    prior_last_assistant: str = "",
    system_prompt_text: Optional[str] = None,
) -> AppointmentMemoryState:
    """Parse durable session JSON + conversation history and current turn into AppointmentMemoryState."""
    state = AppointmentMemoryState()
    templates = parse_state_templates(system_prompt_text)
    prior_msgs = history or []

    assistant_turns = [m.get("content", "") for m in prior_msgs if m.get("role") == "assistant" and m.get("content")]
    state.turn_number = len(assistant_turns) + 1
    state.hospital_introduced = len(assistant_turns) > 0

    # If a durable session JSON record exists, seed from it first so slots NEVER disappear across long chats!
    if prior_booking:
        state.booking_for = str(prior_booking.get("booking_for") or "self")
        state.booking_for_known = bool(prior_booking.get("booking_for_known")) or (state.booking_for != "self")
        state.state_name = str(prior_booking.get("state_name") or "Greeting")
        state.patient_name = prior_booking.get("patient_name") or None
        state.patient_age = prior_booking.get("patient_age") or None
        state.consultation_reason = prior_booking.get("health_issue") or None
        state.phone_number = prior_booking.get("phone_number") or None
        if any((state.patient_name, state.patient_age, state.consultation_reason, state.phone_number)):
            state.booking_for_known = True
        state.hospital_introduced = bool(prior_booking.get("hospital_introduced")) or state.hospital_introduced
        state.already_verified = bool(prior_booking.get("verified"))
        state.already_confirmed = bool(prior_booking.get("confirmed"))
        # Process ONLY the latest assistant context + current user turn on top of durable JSON!
        last_hist_asst = assistant_turns[-1] if assistant_turns else prior_last_assistant
        all_msgs: List[Dict[str, str]] = []
        if last_hist_asst:
            all_msgs.append({"role": "assistant", "content": last_hist_asst})
        all_msgs.append({"role": "user", "content": current_user_text})
    else:
        all_msgs = list(prior_msgs) + [{"role": "user", "content": current_user_text}]

    last_assistant = prior_last_assistant
    corrected_field_current: Optional[str] = None
    generic_correction_current = False
    booking_for_updated_on_current = False
    caller_identity_corrected_current = False
    extracted_on_current: Dict[str, str] = {}

    for msg_idx, msg in enumerate(all_msgs):
        is_current = msg_idx == len(all_msgs) - 1
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "assistant":
            last_assistant = content
            if state.phone_number and state.phone_number in content and re.search(
                r"சரியா|கரெக்டா|கரெக்ட்டா|correct|வெரிபை|செக்\s*பண்ணிக்க|விவரங்கள்\s*எல்லாம்|check\s*பண்ணிக்கலாம்|confirm\s*பண்ணிக்கலாம்",
                content,
                re.IGNORECASE,
            ):
                state.already_verified = True
            if re.search(
                r"(?:கன்பார்ம்|கன்ஃபார்ம்|confirm)\s*(?:ஆகிடுச்சு|ஆயிடுச்சு|பண்ணிட்டேன்)|புக்\s*(?:ஆகிடுச்சு|ஆயிடுச்சு)|confirmed",
                content,
                re.IGNORECASE,
            ):
                state.already_confirmed = True
            continue
        if role != "user":
            continue

        # Allow starting a fresh appointment after an earlier one was confirmed
        if state.already_confirmed and _NEW_BOOKING_RE.search(content):
            state.booking_for = "self"
            state.booking_for_known = False
            state.patient_name = None
            state.patient_age = None
            state.consultation_reason = None
            state.phone_number = None
            state.already_verified = False
            state.already_confirmed = False
            state.user_confirmed = False

        # Handle explicit user corrections (e.g. "பேஷண்ட் பேறு தப்பு", "வயசு தப்பு", "phone number wrong")
        if _CORRECTION_RE.search(content):
            ref_name = bool(re.search(r"பேரு|பேறு|பேர்|பெயர்|\bname\b", content, re.IGNORECASE))
            ref_age = bool(re.search(r"வயசு|வயது|வைசு|\bage\b", content, re.IGNORECASE))
            ref_phone = bool(re.search(r"போன்|ஃபோன்|நம்பர்|\bphone\b|\bnumber\b", content, re.IGNORECASE))
            ref_reason = bool(re.search(r"பிரச்சனை|வலி|காய்ச்சல்|\breason\b|\bissue\b|\bproblem\b", content, re.IGNORECASE))
            cleared_any_field = False
            if ref_name:
                state.patient_name = None
                cleared_any_field = True
                if is_current:
                    corrected_field_current = "Patient Name (பேஷண்ட் பேரு)"
            if ref_age:
                state.patient_age = None
                cleared_any_field = True
                if is_current and not corrected_field_current:
                    corrected_field_current = "Patient Age (வயசு)"
            if ref_phone:
                state.phone_number = None
                cleared_any_field = True
                if is_current and not corrected_field_current:
                    corrected_field_current = "10-digit Phone Number (போன் நம்பர்)"
            if ref_reason:
                state.consultation_reason = None
                cleared_any_field = True
                if is_current and not corrected_field_current:
                    corrected_field_current = "Health Issue (என்ன பிரச்சனை)"

            if cleared_any_field:
                state.already_verified = False
                state.already_confirmed = False
            elif is_current and (state.already_verified or state.already_confirmed):
                state.already_verified = False
                state.already_confirmed = False
                generic_correction_current = True

        # Detect caller clarifying they are the guardian (e.g. "பானு பேசல நான் அவங்க பையன் பேசுறேன்")
        # -> NEVER overwrite existing booking_for (e.g. "அம்மா" stays "அம்மா"!)
        if _CALLER_IDENTITY_RE.search(content):
            state.booking_for_known = True
            if state.booking_for == "self":
                state.booking_for = "patient"
                if is_current:
                    booking_for_updated_on_current = True
                    extracted_on_current["booking_for"] = "patient"
            if is_current:
                caller_identity_corrected_current = True
        else:
            # Detect guardian / family / friend booking on behalf of patient
            matched_rel = False
            for pat, rel in _FAMILY_RELATIONS:
                if pat.search(content):
                    if is_current and (state.booking_for != rel or not state.booking_for_known):
                        booking_for_updated_on_current = True
                        extracted_on_current["booking_for"] = rel
                    state.booking_for = rel
                    state.booking_for_known = True
                    matched_rel = True
                    break
            if not matched_rel and state.booking_for == "self":
                if _THIRD_PERSON_HINT_RE.search(content) and not _SELF_PRONOUN_RE.search(content):
                    state.booking_for = "patient"
                    state.booking_for_known = True
                    if is_current:
                        booking_for_updated_on_current = True
                        extracted_on_current["booking_for"] = "patient"
                elif _SELF_BOOKING_RE.search(content) or (
                    _ASKED_BOOKING_FOR_RE.search(last_assistant) and (_AFFIRM_RE.match(content) or re.search(r"எனக்கு|நான்|\bme\b|\bself\b", content, re.IGNORECASE))
                ):
                    if is_current and not state.booking_for_known:
                        booking_for_updated_on_current = True
                        extracted_on_current["booking_for"] = "self"
                    state.booking_for_known = True

        ph = _extract_phone(content)
        if ph:
            state.phone_number = ph
            state.booking_for_known = True
            state.already_verified = False
            if is_current:
                extracted_on_current["phone_number"] = ph
                if corrected_field_current and "Phone" in corrected_field_current:
                    corrected_field_current = None

        age = _extract_age(content, last_assistant)
        if age:
            state.patient_age = age
            state.booking_for_known = True
            if is_current:
                extracted_on_current["patient_age"] = age
                if corrected_field_current and "Age" in corrected_field_current:
                    corrected_field_current = None

        name = _extract_name(content, last_assistant, has_existing_name=bool(state.patient_name))
        if name:
            state.patient_name = name
            state.booking_for_known = True
            if is_current:
                extracted_on_current["patient_name"] = name
                if corrected_field_current and "Name" in corrected_field_current:
                    corrected_field_current = None

        reason = _extract_reason(content, last_assistant)
        if reason:
            state.consultation_reason = reason
            state.booking_for_known = True
            if is_current:
                extracted_on_current["health_issue"] = reason
                if corrected_field_current and "Issue" in corrected_field_current:
                    corrected_field_current = None

    state.extracted_fields = extracted_on_current
    cur = current_user_text.strip()
    state.is_emergency = bool(_EMERGENCY_RE.search(cur))
    state.asked_medicine = bool(_MEDICINE_RE.search(cur))
    state.asked_timings = bool(_TIMINGS_RE.search(cur))
    state.is_goodbye = bool(_GOODBYE_RE.match(cur))
    is_audio_check = bool(_AUDIO_CHECK_RE.search(cur))
    state.user_confirmed = bool(
        state.already_verified
        and not state.already_confirmed
        and not _CORRECTION_RE.search(cur)
        and (
            _AFFIRM_RE.match(cur)
            or re.search(
                r"\b(?:yes|ok|okay|correct|confirm|perfect)\b|ஆமா|சரி|கரெக்ட்|கன்பார்ம்|correct[\-]?ஆ|perfect[\-]?ஆ",
                cur,
                re.IGNORECASE,
            )
        )
    )

    is_verify_prev = bool(
        re.search(
            r"சரியா|கரெக்டா|கரெக்ட்டா|correct|செக்\s*பண்ணிக்க|விவரங்கள்\s*எல்லாம்|check\s*பண்ணிக்கலாம்|confirm\s*பண்ணிக்கலாம்",
            last_assistant,
            re.IGNORECASE,
        )
    )
    asked_name_prev = bool(re.search(r"பேரு|பேறு|பேர்|பெயர்|டீடெயில்ஸ்|\bname\b|\bdetails\b", last_assistant, re.IGNORECASE)) and not is_verify_prev
    asked_age_prev = bool(re.search(r"வயசு|வயது|வைசு|ஏஜ்|\bage\b", last_assistant, re.IGNORECASE)) and not is_verify_prev
    asked_reason_prev = bool(re.search(r"பிரச்சனை|எதுக்கு|செக்கப்|checkup|health\s*issue|\breason\b", last_assistant, re.IGNORECASE)) and not is_verify_prev
    asked_phone_prev = bool(re.search(r"போன்|ஃபோன்|நம்பர்|\bphone\b|\bcontact\s*number\b", last_assistant, re.IGNORECASE)) and not is_verify_prev
    already_collecting = asked_name_prev or asked_age_prev or asked_reason_prev or asked_phone_prev

    got_any_new_slot = any(k in extracted_on_current for k in ("patient_name", "patient_age", "health_issue", "phone_number"))
    cur_digits = "".join(re.findall(r"\d", cur))

    missing: List[Tuple[str, str]] = []
    if not state.patient_name:
        missing.append(("name", "Patient Name (பேஷண்ட் பேரு)"))
    if not state.patient_age:
        missing.append(("age", "Patient Age (வயசு)"))
    if not state.consultation_reason:
        missing.append(("reason", "Health Issue (என்ன பிரச்சனை)"))
    if not state.phone_number:
        missing.append(("phone", "10-digit Phone Number (போன் நம்பர்)"))

    has_named_relation = state.booking_for not in ("self", "someone else", "patient")
    patient_possessive = f"உங்க {state.booking_for}" if has_named_relation else "patient"
    party_note = (
        f"Booking for {patient_possessive} (NOT THE PATIENT — use அவங்க/அவங்களுக்கு)."
        if state.is_third_party
        else "Self booking."
    )

    def _pick_collecting_template() -> str:
        pool = templates.get("Collecting Info") or _DEFAULT_STATE_TEMPLATES["Collecting Info"]
        if state.is_third_party:
            tp_pool = [t for t in pool if not t.startswith("உங்க பேரு")]
            return random.choice(tp_pool or pool)
        return random.choice(pool)

    def _pick_verify_reply() -> str:
        v_tmpl = random.choice(templates.get("Verification") or _DEFAULT_STATE_TEMPLATES["Verification"])
        if state.is_third_party:
            subj = f"{patient_possessive} {state.patient_name}" if has_named_relation else f"patient {state.patient_name}"
            summary = f"{subj}-க்கு, age {state.patient_age}, {state.consultation_reason}-க்காக appointment, contact number {state.phone_number}"
            if v_tmpl.startswith("உங்க பேரு"):
                v_tmpl = "விவரங்கள் எல்லாம் சரியா இருக்கா?"
        else:
            summary = f"உங்க name {state.patient_name}, age {state.patient_age}, {state.consultation_reason}-க்காக doctor-அ பாக்கணும், phone number {state.phone_number}"
        if v_tmpl.endswith("?"):
            return f"சரிங்க, {summary}. {v_tmpl}"
        return f"{v_tmpl} {summary}."

    def _pick_confirm_reply() -> str:
        c_tmpl = random.choice(templates.get("Confirmation") or _DEFAULT_STATE_TEMPLATES["Confirmation"])
        if state.is_third_party:
            subj = f"{patient_possessive} {state.patient_name}" if has_named_relation else f"patient {state.patient_name}"
            if "காத்திருப்பாங்க" in c_tmpl:
                return f"கன்ஃபார்ம் ஆயிடுச்சு, {subj}-க்காக டாக்டர் காத்திருப்பாங்க."
            return f"இப்போ {subj}-க்கு அப்பாயிண்ட்மென்ட் கன்ஃபார்ம் ஆயிடுச்சு. நீங்க இந்த குறிப்பிட்ட நேரத்திற்கு கூட்டிட்டு வந்துடுங்க."
        return c_tmpl

    if state.is_emergency:
        state.state_name = "Collecting Info"
        state.action_code = "EMERGENCY"
        state.next_action = "EMERGENCY! Advise coming to the emergency ward immediately or calling 108 ambulance."
        state.fallback_reply = "இது emergency மாதிரி இருக்குங்க, உடனே emergency ward-க்கு வாங்க இல்லனா 108 ambulance-க்கு call பண்ணுங்க."
    elif state.asked_medicine:
        state.state_name = "Collecting Info"
        state.action_code = "MEDICINE"
        next_key, next_label = missing[0] if missing else ("verify", "verify all 4 details")
        state.next_action = f"Politely say doctor must examine before medicine, then ask for {next_label}."
        tail = (
            _build_ask_fallback(next_key, state, ack="Appointment book பண்ண")
            if missing
            else "Appointment confirm பண்ண details check பண்ணிக்கலாமா?"
        )
        state.fallback_reply = f"Sorry-ங்க, நான் medicine suggest பண்ண முடியாது, doctor நேர்ல பாத்துட்டு தான் சொல்வாங்க. {tail}"
    elif state.asked_timings:
        state.state_name = "Collecting Info"
        state.action_code = "TIMINGS"
        state.next_action = "Share timings (8 AM to 9 PM daily, 24x7 emergency) and offer to continue booking."
        state.fallback_reply = "Daily morning 8 AM-ல இருந்து night 9 PM வரைக்கும் open-ஆ இருக்கும். Emergency 24 hours-உம் இருக்கும்."
    elif corrected_field_current:
        state.state_name = "Collecting Info"
        state.action_code = "CORRECTION"
        state.next_action = f"CORRECTION! Apologize and ask for the correct {corrected_field_current}."
        state.fallback_reply = f"Sorry-ங்க, தப்பா கேட்டுட்டேன். Correct-ஆன {corrected_field_current.split(' (')[0]} இன்னொரு தடவை சொல்றீங்களா?"
    elif generic_correction_current:
        state.state_name = "Collecting Info"
        state.action_code = "CORRECTION"
        state.next_action = "CORRECTION! Apologize and ask which detail to change (Name, Age, Issue, or Phone)."
        state.fallback_reply = "Sorry-ங்க, எந்த detail மாத்தணும்னு சொல்றீங்களா — name, age, health issue, இல்ல phone number-ஆ?"
    elif state.is_goodbye and state.turn_number > 1:
        state.state_name = "Confirmation" if state.already_confirmed else "Greeting"
        state.action_code = "GOODBYE"
        state.next_action = "Reply with warm casual Tanglish goodbye."
        state.fallback_reply = "ரொம்ப thanks-ங்க, take care! தேவைப்பட்டா எப்ப வேணாலும் call பண்ணுங்க."
    elif state.already_confirmed:
        state.state_name = "Confirmation"
        if is_audio_check:
            state.action_code = "AUDIO_CHECK"
            state.next_action = "AUDIO CHECK! Say yes clear-ஆ கேக்குது and ask if they need any other help."
            state.fallback_reply = "ஆமாங்க, clear-ஆ கேக்குது! வேற ஏதாவது help வேணுமா?"
        else:
            state.action_code = "ALREADY_CONFIRMED"
            state.next_action = "ALREADY CONFIRMED! Say You're welcome and ask if they need anything else. DO NOT say 'clear-ஆ கேக்குது'."
            state.fallback_reply = "You're welcome-ங்க! வேற ஏதாவது help வேணுமா?"
    elif state.user_confirmed and not missing:
        state.state_name = "Confirmation"
        state.action_code = "CONFIRM"
        if state.is_third_party:
            subj = f"{patient_possessive} {state.patient_name}" if has_named_relation else f"patient {state.patient_name}"
            state.next_action = f"State: Confirmation — CONFIRM appointment warmly for {subj} using a Confirmation template."
        else:
            state.next_action = "State: Confirmation — CONFIRM appointment warmly right now using a Confirmation template."
        state.fallback_reply = _pick_confirm_reply()
    elif not missing:
        state.state_name = "Verification"
        if state.already_verified and not got_any_new_slot:
            state.action_code = "CLARIFY_CONFIRMATION"
            state.next_action = "CLARIFY CONFIRMATION! Ask concisely if details are correct or need changes."
            state.fallback_reply = "Sorry-ங்க, clear-ஆ கேட்கல. இந்த details எல்லாம் correct-ஆ இருந்தா yes-னு சொல்றீங்களா, இல்ல எதாவது change பண்ணணுமா?"
        elif state.is_third_party:
            state.action_code = "VERIFY"
            subj = f"{patient_possessive} {state.patient_name}" if has_named_relation else f"patient {state.patient_name}"
            state.next_action = f"State: Verification — VERIFY all 4 details for {subj} using a Verification template. {party_note}"
            state.fallback_reply = _pick_verify_reply()
        else:
            state.action_code = "VERIFY"
            state.next_action = "State: Verification — VERIFY all 4 details clearly using a Verification template."
            state.fallback_reply = _pick_verify_reply()
    elif is_audio_check:
        state.state_name = "Greeting" if state.turn_number == 1 else "Collecting Info"
        state.action_code = "AUDIO_CHECK"
        if state.turn_number == 1:
            state.next_action = "AUDIO CHECK on Turn 1! Answer directly without long hospital intro."
            state.fallback_reply = "ஆமாங்க, clear-ஆ கேக்குது! சொல்லுங்க, எப்படி help பண்ணலாம்?"
        else:
            next_key, next_label = missing[0]
            state.next_action = f"AUDIO CHECK! Say clear-ஆ கேக்குது, then ask ONLY for {next_label}."
            state.fallback_reply = f"ஆமாங்க, clear-ஆ கேக்குது! {_build_ask_fallback(next_key, state, ack='இப்போ')}"
    elif state.turn_number == 1:
        direct_caller = bool(_DIRECT_HOSPITAL_INTENT_RE.search(cur) or _SYMPTOM_RE.search(cur) or got_any_new_slot)
        if direct_caller:
            state.hospital_introduced = True
            if not state.booking_for_known and len(missing) == 4:
                state.state_name = "Booking Query"
                state.action_code = "ASK_BOOKING_FOR"
                state.next_action = "Direct/regular caller — SKIP hospital intro! State: Booking Query — ask who the appointment is for."
                state.fallback_reply = random.choice(templates.get("Booking Query") or _DEFAULT_STATE_TEMPLATES["Booking Query"])
            else:
                state.state_name = "Collecting Info"
                state.action_code = "DIRECT_GREETING"
                next_key, next_label = missing[0]
                state.next_action = f"Direct/regular caller — SKIP hospital intro! State: Collecting Info — ask ONLY for {next_label}. {party_note}"
                if len(missing) == 4:
                    state.fallback_reply = _pick_collecting_template()
                else:
                    state.fallback_reply = _build_ask_fallback(next_key, state, ack="வணக்கம்!")
        else:
            state.state_name = "Greeting"
            state.action_code = "BARE_GREETING"
            state.next_action = "Bare greeting on Turn 1 -> State: Greeting — pick one Greeting template."
            state.fallback_reply = random.choice(templates.get("Greeting") or _DEFAULT_STATE_TEMPLATES["Greeting"])
    elif not state.booking_for_known and not already_collecting and len(missing) == 4:
        state.state_name = "Booking Query"
        state.action_code = "ASK_BOOKING_FOR"
        state.next_action = "State: Booking Query — pick one Booking Query template to ask if appointment is for caller or someone else."
        state.fallback_reply = random.choice(templates.get("Booking Query") or _DEFAULT_STATE_TEMPLATES["Booking Query"])
    elif caller_identity_corrected_current:
        state.state_name = "Collecting Info"
        next_key, next_label = missing[0]
        state.action_code = f"ASK_{next_key.upper()}"
        state.next_action = f"Apologize briefly for the mix-up, then ask ONLY for {next_label}. {party_note}"
        state.fallback_reply = _build_ask_fallback(next_key, state, ack="Sorry-ங்க, புரிஞ்சுது")
    elif asked_phone_prev and not state.phone_number and not (asked_name_prev and not state.patient_name):
        state.state_name = "Collecting Info"
        state.action_code = "UNCLEAR_PHONE"
        if 1 <= len(cur_digits) < 10:
            state.next_action = f"PHONE UNCLEAR (only {len(cur_digits)} digits)! Politely ask for full 10-digit number slowly."
        else:
            state.next_action = "PHONE UNCLEAR! Politely ask for 10-digit phone number clearly."
        state.fallback_reply = "Sorry-ங்க, 10-digit phone number clear-ஆ கேட்கல. 10 digits கொஞ்சம் மெதுவா சொல்றீங்களா?"
    elif not state.phone_number and missing and missing[0][0] == "phone" and len(cur_digits) >= 4:
        state.state_name = "Collecting Info"
        state.action_code = "UNCLEAR_PHONE"
        state.next_action = f"PHONE UNCLEAR (only {len(cur_digits)} digits)! Politely ask for full 10-digit number slowly."
        state.fallback_reply = "Sorry-ங்க, முழு 10-digit phone number clear-ஆ கேட்கல. கொஞ்சம் மெதுவா சொல்றீங்களா?"
    elif asked_age_prev and not state.patient_age and not got_any_new_slot and not (asked_name_prev and not state.patient_name):
        state.state_name = "Collecting Info"
        state.action_code = "UNCLEAR_AGE"
        state.next_action = f"AGE UNCLEAR! Politely ask to repeat age clearly. {party_note}"
        who_age = "அவங்க" if state.is_third_party else "உங்க"
        state.fallback_reply = f"Sorry-ங்க, age clear-ஆ கேட்கல. {who_age} age இன்னொரு தடவை சொல்றீங்களா?"
    elif asked_reason_prev and not state.consultation_reason and not got_any_new_slot and not (asked_name_prev and not state.patient_name):
        state.state_name = "Collecting Info"
        state.action_code = "UNCLEAR_ISSUE"
        state.next_action = f"ISSUE UNCLEAR! Politely ask what specific health issue to book for. {party_note}"
        who_issue = "அவங்களுக்கு" if state.is_third_party else "உங்களுக்கு"
        state.fallback_reply = f"Sorry-ங்க, {who_issue} என்ன health issue-னு clear-ஆ கேட்கல. இன்னொரு தடவை சொல்றீங்களா?"
    elif (
        asked_name_prev
        and not state.patient_name
        and not got_any_new_slot
        and not booking_for_updated_on_current
        and not _AFFIRM_RE.match(cur)
        and not _BOOKING_PHRASE_RE.search(cur)
    ):
        state.state_name = "Collecting Info"
        state.action_code = "UNCLEAR_NAME"
        state.next_action = f"NAME UNCLEAR! Politely ask to repeat patient name clearly. {party_note}"
        state.fallback_reply = "Sorry-ங்க, patient name clear-ஆ கேட்கல. இன்னொரு தடவை தெளிவா சொல்றீங்களா?"
    elif _FRUSTRATION_RE.search(cur):
        state.state_name = "Collecting Info"
        next_key, next_label = missing[0]
        state.action_code = f"ASK_{next_key.upper()}"
        state.next_action = f"Apologize gently and ask ONLY for {next_label}. {party_note}"
        state.fallback_reply = _build_ask_fallback(next_key, state, ack="Sorry-ங்க")
    else:
        state.state_name = "Collecting Info"
        next_key, next_label = missing[0]
        state.action_code = f"ASK_{next_key.upper()}"
        name_has_initial = bool(
            "patient_name" in extracted_on_current
            and state.patient_name
            and re.search(r"^[A-Z]\.\s", state.patient_name)
        )
        if len(missing) == 4:
            state.next_action = f"State: Collecting Info — pick a Collecting Info template to collect {next_label}. {party_note}"
            state.fallback_reply = _pick_collecting_template()
        elif next_key == "age" and name_has_initial:
            state.next_action = f"Confirm the initialed name ({state.patient_name} தானே?) and ask ONLY for {next_label}. {party_note}"
            state.fallback_reply = _build_ask_fallback(next_key, state, ack="சரிங்க", confirm_name=True)
        else:
            state.next_action = f"Ask ONLY for {next_label}. {party_note}"
            state.fallback_reply = _build_ask_fallback(next_key, state, ack="சரிங்க")

    return state


# ---------------------------------------------------------------------------
# Deterministic Anti-Hallucination & Anti-Repetition Guardrail
# ---------------------------------------------------------------------------

_ASKING_NAME_RE = re.compile(r"(?:name|பேரு|பேறு|பேர்|பெயர்)\s*(?:என்ன|சொல்றீங்களா|சொல்ல\s*முடியுமா|சொல்லுங்க)", re.IGNORECASE)
_COLLECTING_INFO_RE = re.compile(
    r"(?:name|பேரு|பேறு|பேர்|பெயர்|டீடெயில்ஸ்|\bdetails\b).*?(?:என்ன|சொல்றீங்களா|சொல்ல\s*முடியுமா|சொல்லுங்க)",
    re.IGNORECASE,
)
_ASKING_AGE_RE = re.compile(r"(?:age|வயசு|வயது|ஏஜ்)\s*(?:எத்தனை|என்ன|சொல்றீங்களா|சொல்ல\s*முடியுமா|சொல்லுங்க)", re.IGNORECASE)
_ASKING_REASON_RE = re.compile(r"(?:health\s*issue|பிரச்சனை|எதுக்கு\s*(?:checkup|doctor))", re.IGNORECASE)
_ASKING_PHONE_RE = re.compile(r"(?:phone\s*number|contact\s*(?:phone\s*)?number|போன்\s*நம்பர்)\s*(?:சொல்றீங்களா|சொல்ல\s*முடியுமா|சொல்லுங்க)", re.IGNORECASE)
_ASKING_BOOKING_FOR_RE = re.compile(r"உங்களுக்கா|வேற\s*யாருக்கா|யாருக்கு", re.IGNORECASE)
_HOSPITAL_NAME_RE = re.compile(r"rahul\s*multi\s*speciality|ராகுல்\s*மல்டி", re.IGNORECASE)
# Reject accidental foreign-script leaks (e.g. Hindi/Devanagari 'बुखार', Telugu, Kannada, Malayalam, Arabic, CJK)
_FOREIGN_SCRIPT_RE = re.compile(r"[\u0400-\u06FF\u0900-\u0B7F\u0C00-\u0DFF\u3040-\u9FFF]")


def validate_reply_against_state(
    reply_text: str,
    state: AppointmentMemoryState,
) -> Tuple[str, Optional[str]]:
    """Verify Gemma's reply obeys the session JSON state; fall back to clean Tanglish if violated.

    Prevents a 2B model from ever:
      - leaking non-Tamil foreign scripts (e.g. Hindi/Devanagari),
      - repeating an already-answered question (Name / Age / Issue / Phone),
      - skipping VERIFY when all 4 fields are present,
      - addressing a guardian caller as the patient,
      - repeating the hospital introduction, or
      - hallucinating 'clear-ஆ கேக்குது' on non-audio-check turns.
    """
    text = (reply_text or "").strip()
    if not text or not any("\u0B80" <= ch <= "\u0BFF" for ch in text):
        return state.fallback_reply, "empty_or_non_tamil"

    if _FOREIGN_SCRIPT_RE.search(text):
        return state.fallback_reply, "foreign_script_leak"

    code = state.action_code

    # 1. Never repeat hospital intro once done or on direct/regular caller Turn 1
    if (state.hospital_introduced or code != "BARE_GREETING") and _HOSPITAL_NAME_RE.search(text):
        return state.fallback_reply, "repeated_hospital_intro"

    # 2. Never say 'clear-ஆ கேக்குது' unless AUDIO_CHECK
    if code != "AUDIO_CHECK" and re.search(r"clear[\-]?ஆ\s*கேக்குது|தெளிவா\s*கேக்குது", text, re.IGNORECASE):
        return state.fallback_reply, "wrong_audio_check_reply"

    # 3. Never treat guardian caller as the patient
    if state.is_third_party:
        if state.patient_name and re.match(
            rf"^(?:சரிங்க|ஓகேங்க|வணக்கம்)[,\s]+{re.escape(state.patient_name)}(?=[,\s.!?]|$)",
            text,
            re.IGNORECASE,
        ):
            return state.fallback_reply, "addressed_guardian_as_patient"
        if code in ("ASK_NAME", "ASK_AGE", "ASK_REASON", "VERIFY", "CONFIRM", "DIRECT_GREETING"):
            if re.search(r"உங்க\s*(?:name|age|வயசு|பேரு)|உங்களுக்கு\s*(?:appointment|என்ன|doctor)", text, re.IGNORECASE):
                return state.fallback_reply, "used_second_person_for_third_party"

    # 4. Enforce exact task alignment & block repeating already-collected questions!
    if code == "VERIFY":
        has_phone = bool(state.phone_number and state.phone_number in re.sub(r"[\s\-]", "", text))
        has_age = bool(state.patient_age and state.patient_age in text)
        has_name = bool(state.patient_name and state.patient_name.lower() in text.lower())
        if not (has_phone and has_age and has_name):
            return state.fallback_reply, "verify_missing_collected_fields"
        if _ASKING_NAME_RE.search(text) or _ASKING_AGE_RE.search(text) or _ASKING_PHONE_RE.search(text):
            return state.fallback_reply, "reasked_slot_instead_of_verify"
    elif code == "CONFIRM":
        if not re.search(r"confirm|கன்பார்ம்|கன்ஃபார்ம்|புக்\s*(?:ஆகிடுச்சு|ஆயிடுச்சு)", text, re.IGNORECASE):
            return state.fallback_reply, "confirm_missing_confirmation"
        if _ASKING_AGE_RE.search(text) or _ASKING_PHONE_RE.search(text):
            return state.fallback_reply, "reasked_slot_instead_of_confirm"
    elif code == "ASK_BOOKING_FOR":
        if not _ASKING_BOOKING_FOR_RE.search(text):
            return state.fallback_reply, "missed_booking_query"
    elif code == "ASK_NAME":
        if not _COLLECTING_INFO_RE.search(text):
            return state.fallback_reply, "missed_ask_name"
    elif code == "ASK_AGE":
        if _ASKING_NAME_RE.search(text) or _ASKING_PHONE_RE.search(text) or not _ASKING_AGE_RE.search(text):
            return state.fallback_reply, "wrong_slot_expected_age"
    elif code == "ASK_REASON":
        if _ASKING_NAME_RE.search(text) or _ASKING_AGE_RE.search(text) or _ASKING_PHONE_RE.search(text) or not _ASKING_REASON_RE.search(text):
            return state.fallback_reply, "wrong_slot_expected_reason"
    elif code == "ASK_PHONE":
        if _ASKING_NAME_RE.search(text) or _ASKING_AGE_RE.search(text) or _ASKING_REASON_RE.search(text) or not _ASKING_PHONE_RE.search(text):
            return state.fallback_reply, "wrong_slot_expected_phone"
    elif code.startswith("UNCLEAR_"):
        if re.match(r"^(?:சரிங்க|ஓகேங்க)\b", text):
            return state.fallback_reply, "accepted_unclear_input"
        if not re.search(r"sorry|மன்னி|clear|தெளிவா|மெதுவா|இன்னொரு", text, re.IGNORECASE):
            return state.fallback_reply, "unclear_missing_reask"
    elif code == "CLARIFY_CONFIRMATION":
        if state.phone_number and state.phone_number in re.sub(r"[\s\-]", "", text):
            return state.fallback_reply, "reread_full_verify_on_clarify"
    elif code == "ALREADY_CONFIRMED":
        if _ASKING_NAME_RE.search(text) or _ASKING_AGE_RE.search(text) or _ASKING_PHONE_RE.search(text):
            return state.fallback_reply, "reasked_slot_after_confirm"

    return text, None
