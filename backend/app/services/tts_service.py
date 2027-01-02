"""Text-to-Speech service using gnumanth/ninada v5.1.2 (24 kHz ONNX Studio & Mobile Specialists).

Verified ONNX architecture (gnumanth/ninada @ 25143ee2842dd7bd9e2955b94797d43590ca676e):
  - Studio Tier (`onnx/ta_female.onnx`, `onnx/en_female.onnx`, `onnx/ta.onnx`, `onnx/en.onnx` — ~27.9 MiB):
    Full un-distilled 24,000 Hz HiFi-GAN v1 VITS specialists (~0.40x RTF on CPU).
  - Mobile Tier (`onnx_mobile/ta_female.onnx`, `onnx_mobile/en_female.onnx` — ~21.7 MiB):
    Warm-started 24,000 Hz c8c8_384 iSTFTNet specialists (~0.17x RTF — ~6x faster than real-time on CPU!).
  - Inputs : `input_ids` [1, T] int64 (native script interleaved with `<BLNK>`),
             `scales` [3] float32 = `[length_scale, noise_scale, noise_scale_duration]`.
  - Outputs: `waveform` [1, 1, N] float32 @ 24,000 Hz, `durations` [1, T] int64.

Upgraded Tamil & English Normalization for Ninada v5.1.2:
  - Pure English clauses (Latin script only) -> routed natively to Ninada Indian English (`en_female` / `en`).
  - Tamil & casual Tanglish clauses -> synthesized in a single consistent 24 kHz Tamil voice (`ta_female` / `ta`)
    with:
      1. English numbers by default (`phone_lang="en"`): phone numbers in 5+5 breath groups, ages, dates,
         ordinals, times, decimals, percentages, currency, Tamil numerals, and Tamil-attached digits—using
         Ninada-calibrated single-Aytham Tamil phonetics (avoiding double-Aytham slurs).
      2. Morphological Tamil Sandhi (புணர்ச்சி) suffix fusion (`fuse_tamil_sandhi`): seamlessly fuses
         `English-தமிழ்` and `தமிழ்-தமிழ்` hyphenations (`update-க்கு` -> `அப்டேட்டுக்கு`,
         `available-ஆ` -> `அவைலபிளா`, `slow-ஆ` -> `ஸ்லோவா`, `date-க்கு` -> `டேட்டுக்கு`,
         `OK-ங்க` -> `ஓகேங்க`, `patient ராகுல்-க்கு` -> `பேஷன்ட் ராகுலுக்கு`).
      3. Curated 260+ Ninada-tuned English-to-Tamil phonetic lexicon + English-aware syllable fallback
         transliterator so both everyday Tanglish and unseen English words pronounce crisply.
"""

from __future__ import annotations

import gc
import html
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
    _LOANWORD_DICT,
    _replace_latin_match,
    expand_initials_for_tamil_tts,
    format_phone_digits_for_tamil_tts,
    split_into_prosody_clauses,
)
from app.services.tanglish_phonetics import (
    TANGLISH_LEXICON,
    transliterate_english_word_for_ninada,
)
from app.services.tts_streaming_preprocessor import (
    NinadaTTSClause,
    SSMLMode,
    StreamingTTSPreprocessor,
)

logger = logging.getLogger(__name__)

NINADA_VOICE_PRESETS: Dict[int, str] = {
    0: "Female — Tamil & Indian English (Ninada v5.1.2 24 kHz)",
    1: "Male — Tamil & Indian English (Ninada v5.1.2 24 kHz)",
}

NINADA_TIER_PRESETS: Dict[int, str] = {
    0: "Fast Real-Time (Mobile iSTFTNet 24 kHz)",
    1: "Studio Quality (HiFi-GAN v1 24 kHz — Highest Clarity, Default)",
}

# Backwards-compatible preset aliases
INDIC_TINY_VOICE_PRESETS = NINADA_VOICE_PRESETS
INDIC_TINY_TIER_PRESETS = NINADA_TIER_PRESETS
POCKET_VOICE_PRESETS = NINADA_VOICE_PRESETS
POCKET_QUALITY_PRESETS = NINADA_TIER_PRESETS

# Tamil Unicode digits (௦..௯) -> ASCII 0..9
_TAMIL_DIGIT_TRANS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")

_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

# Ninada-calibrated Tamil-script English number words (single Aytham `ஃப` for crisp 'f', never double `ஃப...ஃப`)
_EN_DIGITS_TA: Dict[str, str] = {
    "0": "ஜீரோ",
    "1": "ஒன்",
    "2": "டூ",
    "3": "த்ரீ",
    "4": "ஃபோர்",
    "5": "ஃபைவ்",
    "6": "சிக்ஸ்",
    "7": "செவன்",
    "8": "எய்ட்",
    "9": "நைன்",
}

_EN_ONES_TA: Tuple[str, ...] = (
    "ஜீரோ", "ஒன்", "டூ", "த்ரீ", "ஃபோர்", "ஃபைவ்", "சிக்ஸ்", "செவன்", "எய்ட்", "நைன்",
    "டென்", "இலெவன்", "ட்வெல்வ்", "தேர்ட்டீன்", "ஃபோர்டீன்", "ஃபிப்டீன்", "சிக்ஸ்டீன்",
    "செவன்டீன்", "எய்ட்டீன்", "நைன்டீன்",
)

_EN_TENS_TA: Tuple[str, ...] = (
    "", "", "ட்வென்ட்டி", "தர்ட்டி", "ஃபார்ட்டி", "ஃபிப்டி", "சிக்ஸ்டி", "செவன்ட்டி", "எய்ட்டி", "நைன்ட்டி",
)

_EN_ORDINAL_ONES_TA: Dict[int, str] = {
    1: "ஃபர்ஸ்ட்",
    2: "செகண்ட்",
    3: "தேர்ட்",
    4: "ஃபோர்த்",
    5: "ஃபிப்த்",
    6: "சிக்ஸ்த்",
    7: "செவன்த்",
    8: "எய்த்",
    9: "நைன்த்",
    10: "டென்த்",
    11: "இலெவன்த்",
    12: "ட்வெல்வ்த்",
    13: "தேர்ட்டீன்த்",
    14: "ஃபோர்டீன்த்",
    15: "ஃபிப்டீன்த்",
    16: "சிக்ஸ்டீன்த்",
    17: "செவன்டீன்த்",
    18: "எய்ட்டீன்த்",
    19: "நைன்டீன்த்",
    20: "ட்வென்ட்டியத்",
    30: "தர்ட்டியத்",
}

_EN_MONTHS_TA: Dict[int, str] = {
    1: "ஜனவரி",
    2: "ஃபெப்ரவரி",
    3: "மார்ச்",
    4: "ஏப்ரல்",
    5: "மே",
    6: "ஜூன்",
    7: "ஜூலை",
    8: "ஆகஸ்ட்",
    9: "செப்டம்பர்",
    10: "அக்டோபர்",
    11: "நவம்பர்",
    12: "டிசம்பர்",
}

# Curated Ninada v5.1.2 English -> Tamil phonetic lexicon (merges _LOANWORD_DICT + Ninada Aytham & system_prompt terms)
_NINADA_EN_TO_TA: Dict[str, str] = {
    **_LOANWORD_DICT,
    # Core hospital, booking & conversation terms (tuned for Ninada `ta` acoustic clarity)
    "rahul": "ராகுல்",
    "ragul": "ராகுல்",
    "gemma": "ஜெம்மா",
    "hiranyakasipu": "இரண்யகசிபு",
    "hiranyakashipu": "இரண்யகசிபு",
    "iranyakasipu": "இரண்யகசிபு",
    "kasipu": "கசிபு",
    "kasibu": "கசிபு",
    "iranya": "இரண்ய",
    "hiranya": "இரண்ய",
    "multispeciality": "மல்டி ஸ்பெஷாலிட்டி",
    "multispecialty": "மல்டி ஸ்பெஷாலிட்டி",
    "speciality": "ஸ்பெஷாலிட்டி",
    "specialty": "ஸ்பெஷாலிட்டி",
    "hospital": "ஹாஸ்பிடல்",
    "appointment": "அப்பாயிண்ட்மென்ட்",
    "appointments": "அப்பாயிண்ட்மென்ட்ஸ்",
    "reschedule": "ரீஷெட்யூல்",
    "rescheduled": "ரீஷெட்யூல்ட்",
    "rescheduling": "ரீஷெட்யூலிங்",
    "cancel": "கேன்சல்",
    "cancelled": "கேன்சல்ட்",
    "canceled": "கேன்சல்ட்",
    "cancelling": "கேன்சலிங்",
    "cancellation": "கேன்சலேஷன்",
    "revoke": "ரிவோக்",
    "revoked": "ரிவோக்",
    "revoking": "ரிவோக்கிங்",
    "restore": "ரீஸ்டோர்",
    "restored": "ரீஸ்டோர்",
    "confirm": "கன்ஃபார்ம்",
    "confirmed": "கன்ஃபார்ம்ட்",
    "confirmation": "கன்ஃபர்மேஷன்",
    "booked": "புக்ட்",
    "booking": "புக்கிங்",
    "book": "புக்",
    "patient": "பேஷன்ட்",
    "patients": "பேஷன்ட்ஸ்",
    "doctor": "டாக்டர்",
    "doctors": "டாக்டர்ஸ்",
    "phone": "ஃபோன்",
    "number": "நம்பர்",
    "numbers": "நம்பர்ஸ்",
    "details": "டீடெயில்ஸ்",
    "detail": "டீடெயில்",
    "available": "அவைலபிள்",
    "availability": "அவைலபிலிட்டி",
    "emergency": "எமர்ஜென்சி",
    "ambulance": "ஆம்புலன்ஸ்",
    "ward": "வார்டு",
    "reception": "ரிசெப்ஷன்",
    "checkup": "செக்கப்",
    "consultation": "கன்சல்டேஷன்",
    "consult": "கன்சல்ட்",
    "registered": "ரெஜிஸ்டர்ட்",
    "register": "ரெஜிஸ்டர்",
    "active": "ஆக்டிவ்",
    "update": "அப்டேட்",
    "updated": "அப்டேட்டட்",
    "updating": "அப்டேட்டிங்",
    "add": "ஆட்",
    "added": "ஆடட்",
    "adding": "ஆடிங்",
    "additional": "அடிஷனல்",
    "additionally": "அடிஷனலி",
    "existing": "எக்ஸிஸ்டிங்",
    "exist": "எக்ஸிஸ்ட்",
    "exists": "எக்ஸிஸ்ட்ஸ்",
    "extra": "எக்ஸ்ட்ரா",
    "separate": "செப்பரேட்",
    "another": "அனதர்",
    "duplicate": "டூப்ளிகேட்",
    "replace": "ரீப்ளேஸ்",
    "modify": "மாடிஃபை",
    "modified": "மாடிஃபைட்",
    "infection": "இன்ஃபெக்ஷன்",
    "fracture": "ஃப்ராக்சர்",
    "failed": "ஃபெயில்ட்",
    "definitely": "டெஃபனிட்லி",
    "practice": "பிராக்டிஸ்",
    "practicing": "பிராக்டிசிங்",
    "sentence": "சென்டென்ஸ்",
    "sentences": "சென்டென்சஸ்",
    "super": "சூப்பர்",
    "topic": "டாபிக்",
    "word": "வேர்ட்",
    "words": "வேர்ட்ஸ்",
    "state": "ஸ்டேட்",
    "query": "குவெரி",
    "template": "டெம்ப்ளேட்",
    "templates": "டெம்ப்ளேட்ஸ்",
    "keep": "கீப்",
    "list": "லிஸ்ட்",
    "fee": "ஃபீ",
    "fees": "ஃபீஸ்",
    "front": "ஃப்ரண்ட்",
    "desk": "டெஸ்க்",
    "address": "அட்ரஸ்",
    "location": "லொகேஷன்",
    "insurance": "இன்ஷூரன்ஸ்",
    "parking": "பார்க்கிங்",
    "direct": "டைரக்ட்",
    "scan": "ஸ்கேன்",
    "report": "ரிப்போர்ட்",
    "reports": "ரிப்போர்ட்ஸ்",
    "comfortable": "கம்ஃபர்டபிள்",
    "scope": "ஸ்கோப்",
    "assist": "அசிஸ்ட்",
    "continue": "கன்டினியூ",
    "monday": "மண்டே",
    "tuesday": "ட்யூஸ்டே",
    "wednesday": "வெட்னஸ்டே",
    "thursday": "தர்ஸ்டே",
    "saturday": "சாட்டர்டே",
    "sunday": "சண்டே",
    "upset": "அப்செட்",
    "contact": "காண்டாக்ட்",
    "specific": "ஸ்பெசிஃபிக்",
    "maximum": "மேக்ஸிமம்",
    "response": "ரெஸ்பான்ஸ்",
    "respond": "ரெஸ்பாண்ட்",
    "side": "சைட்",
    "line": "லைன்",
    "voice": "வாய்ஸ்",
    "call": "கால்",
    "cut": "கட்",
    "try": "ட்ரை",
    "note": "நோட்",
    "past": "பாஸ்ட்",
    "new": "நியூ",
    "day": "டே",
    "days": "டேஸ்",
    "sir": "சார்",
    "madam": "மேடம்",
    "ma'am": "மேடம்",
    "server": "சர்வர்",
    "connect": "கனெக்ட்",
    "connected": "கனெக்டட்",
    "clear": "கிளியர்",
    "correct": "கரெக்ட்",
    "slow": "ஸ்லோ",
    "wait": "வெயிட்",
    "check": "ட்செக்",
    "help": "ஹெல்ப்",
    "change": "ட்சேஞ்ச்",
    "open": "ஓபன்",
    "daily": "டெய்லி",
    "time": "டைம்",
    "date": "டேட்",
    "digit": "டிஜிட்",
    "digits": "டிஜிட்ஸ்",
    "problem": "ப்ராப்ளம்",
    "problems": "ப்ராப்ளம்ஸ்",
    "health": "ஹெல்த்",
    "issue": "இஷ்யூ",
    "issues": "இஷ்யூஸ்",
    "suggest": "சஜஸ்ட்",
    "medicine": "மெடிசின்",
    "medicines": "மெடிசின்ஸ்",
    "take": "டேக்",
    "care": "கேர்",
    # Crisp single-Aytham 'f' English words
    "fever": "ஃபீவர்",
    "cough": "காஃப்",
    "friday": "ஃப்ரைடே",
    "february": "ஃபெப்ரவரி",
    "wifi": "வைஃபை",
    "wi-fi": "வைஃபை",
    "free": "ஃப்ரீ",
    "office": "ஆஃபீஸ்",
    "coffee": "காஃபி",
    "fast": "ஃபாஸ்ட்",
    "fine": "ஃபைன்",
    "first": "ஃபர்ஸ்ட்",
    "follow": "ஃபாலோ",
    "followup": "ஃபாலோ அப்",
    "family": "ஃபேமிலி",
    "form": "ஃபார்ம்",
    "full": "ஃபுல்",
    "after": "ஆஃப்டர்",
    "afternoon": "ஆஃப்டர்நூன்",
    "before": "பிஃபோர்",
    "pharmacy": "ஃபார்மசி",
    "physiotherapy": "ஃபிசியோதெரபி",
    "info": "இன்ஃபோ",
    "information": "இன்ஃபர்மேஷன்",
    "offline": "ஆஃப்லைன்",
    "staff": "ஸ்டாஃப்",
    "shift": "ஷிஃப்ட்",
    "left": "லெஃப்ட்",
    "safe": "சேஃப்",
    "life": "லைஃப்",
    "profile": "ப்ரொஃபைல்",
    "different": "டிஃபரன்ட்",
    # Medical symptoms & specialties (Ninada-calibrated phonetics with single Aytham where helpful)
    "cold": "கோல்ட்",
    "headache": "ஹெடேக்",
    "stomach": "ஸ்டமக்",
    "stomachache": "ஸ்டமக் ஏக்",
    "toothache": "டூத் ஏக்",
    "backache": "பேக் ஏக்",
    "dentist": "டென்டிஸ்ட்",
    "dental": "டென்டல்",
    "rheumatoid": "ருமட்டாய்ட்",
    "arthritis": "ஆர்த்ரைடிஸ்",
    "general": "ஜெனரல்",
    "internal": "இன்டர்னல்",
    "department": "டிபார்ட்மென்ட்",
    "departments": "டிபார்ட்மென்ட்ஸ்",
    "specialist": "ஸ்பெஷலிஸ்ட்",
    "specialists": "ஸ்பெஷலிஸ்ட்",
    "heart": "ஹார்ட்",
    "cardiac": "கார்டியாக்",
    "cardiology": "கார்டியாலஜி",
    "cardiologist": "கார்டியாலஜிஸ்ட்",
    "gynaecology": "கைனகாலஜி",
    "gynecology": "கைனகாலஜி",
    "gynaecologist": "கைனகாலஜிஸ்ட்",
    "gynecologist": "கைனகாலஜிஸ்ட்",
    "obstetrics": "ஆப்ஸ்டெட்ரிக்ஸ்",
    "orthopedics": "ஆர்த்தோபீடிக்ஸ்",
    "orthopaedics": "ஆர்த்தோபீடிக்ஸ்",
    "orthopedic": "ஆர்த்தோபீடிக்",
    "orthopaedic": "ஆர்த்தோபீடிக்",
    "ortho": "ஆர்த்தோ",
    "urology": "யூராலஜி",
    "urologist": "யூராலஜிஸ்ட்",
    "oncology": "ஆன்காலஜி",
    "oncologist": "ஆன்காலஜிஸ்ட்",
    "psychiatry": "சைக்கியாட்ரி",
    "psychiatrist": "சைக்கியாட்ரிஸ்ட்",
    "pulmonology": "பல்மனாலஜி",
    "pulmonologist": "பல்மனாலஜிஸ்ட்",
    "nephrology": "நெஃப்ராலஜி",
    "nephrologist": "நெஃப்ராலஜிஸ்ட்",
    "otorhinolaryngology": "ஓட்டோரைனோலாரிங்காலஜி",
    "neurology": "நியூராலஜி",
    "neurologist": "நியூராலஜிஸ்ட்",
    "neurosurgery": "நியூரோசர்ஜரி",
    "neurosurgeon": "நியூரோசர்ஜன்",
    "neuro": "நியூரோ",
    "spine": "ஸ்பைன்",
    "spinal": "ஸ்பைனல்",
    "surgeon": "சர்ஜன்",
    "physician": "ஃபிசிஷியன்",
    "dermatology": "டெர்மட்டாலஜி",
    "dermatologist": "டெர்மட்டாலஜிஸ்ட்",
    "pediatrics": "பீடியாட்ரிக்ஸ்",
    "paediatrics": "பீடியாட்ரிக்ஸ்",
    "pediatrician": "பீடியாட்ரீஷியன்",
    "paediatrician": "பீடியாட்ரீஷியன்",
    "gastroenterology": "கேஸ்ட்ரோஎன்டராலஜி",
    "gastroenterologist": "கேஸ்ட்ரோஎன்டராலஜிஸ்ட்",
    "endocrinology": "என்டோக்ரைனாலஜி",
    "endocrinologist": "என்டோக்ரைனாலஜிஸ்ட்",
    "ophthalmology": "ஆஃப்தால்மாலஜி",
    "ophthalmologist": "ஆஃப்தால்மாலஜிஸ்ட்",
    "rheumatology": "ருமட்டாலஜி",
    "rheumatologist": "ருமட்டாலஜிஸ்ட்",
    "radiology": "ரேடியாலஜி",
    "radiologist": "ரேடியாலஜிஸ்ட்",
    "pathology": "பத்தாலஜி",
    "anesthesiology": "அனஸ்தீசியாலஜி",
    "anaesthesiology": "அனஸ்தீசியாலஜி",
    "diabetology": "டயாபட்டாலஜி",
    "hematology": "ஹீமட்டாலஜி",
    "haematology": "ஹீமட்டாலஜி",
    "diabetes": "டயாபடிஸ்",
    "thyroid": "தைராய்டு",
    "allergy": "அலர்ஜி",
    "asthma": "ஆஸ்துமா",
    "migraine": "மைக்ரேன்",
    "prescription": "ப்ரிஸ்க்ரிப்ஷன்",
    "tablet": "டேப்லெட்",
    "tablets": "டேப்லெட்ஸ்",
    "paracetamol": "பாராசிட்டமால்",
    "vaccine": "வேக்சின்",
    "vaccination": "வேக்சினேஷன்",
    "surgery": "சர்ஜரி",
    "insurance": "இன்சூரன்ஸ்",
    "billing": "பில்லிங்",
    "report": "ரிப்போர்ட்",
    "reports": "ரிப்போர்ட்ஸ்",
    "scan": "ஸ்கேன்",
    "test": "டெஸ்ட்",
    "blood": "பிளட்",
    "pressure": "பிரஷர்",
    "clinic": "கிளினிக்",
    "xray": "எக்ஸ் ரே",
    "x-ray": "எக்ஸ் ரே",
    "mri": "எம் ஆர் ஐ",
    "ct": "சி டி",
    "ecg": "இ சி ஜி",
    "icu": "ஐ சி யூ",
    "opd": "ஓ பி டி",
    "ent": "இ என் டி",
    "bp": "பி பி",
    # Everyday greetings, replies & connectors
    "january": "ஜனவரி",
    "march": "மார்ச்",
    "april": "ஏப்ரல்",
    "may": "மே",
    "june": "ஜூன்",
    "july": "ஜூலை",
    "august": "ஆகஸ்ட்",
    "september": "செப்டம்பர்",
    "october": "அக்டோபர்",
    "november": "நவம்பர்",
    "december": "டிசம்பர்",
    "tomorrow": "டுமாரோ",
    "yesterday": "எஸ்டர்டே",
    "today": "டுடே",
    "am": "ஆம்",
    "ok": "ஓகே",
    "okay": "ஓகே",
    "bye": "பாய்",
    "hi": "ஹாய்",
    "hello": "ஹலோ",
    "yes": "யெஸ்",
    "no": "நோ",
    "sorry": "சாரி",
    "thanks": "தாங்க்ஸ்",
    "thank": "தாங்க்",
    "please": "ப்ளீஸ்",
    "welcome": "வெல்கம்",
    "and": "அண்ட்",
    "or": "ஆர்",
    "for": "ஃபார்",
    "from": "ஃப்ரம்",
    "to": "டு",
    "in": "இன்",
    "on": "ஆன்",
    "at": "அட்",
    "the": "த",
    "is": "இஸ்",
    "are": "ஆர்",
    "your": "யுவர்",
    "my": "மை",
    "you": "யூ",
    "we": "வீ",
    "address": "அட்ரஸ்",
    "location": "லொகேஷன்",
    "whatsapp": "வாட்ஸ்அப்",
    "youtube": "யூடியூப்",
    "google": "கூகுள்",
    "email": "இமெயில்",
    "message": "மெசேஜ்",
    "sms": "எஸ் எம் எஸ்",
    "otp": "ஓ டி பி",
    "id": "ஐ டி",
    "token": "டோக்கன்",
    "slot": "ஸ்லாட்",
    "slots": "ஸ்லாட்ஸ்",
    "timing": "டைமிங்",
    "timings": "டைமிங்ஸ்",
    "morning": "மார்னிங்",
    "evening": "ஈவினிங்",
    "night": "நைட்",
    "hour": "அவர்",
    "hours": "அவர்ஸ்",
    "minute": "மினிட்",
    "minutes": "மினிட்ஸ்",
    "second": "செகண்ட்",
    "seconds": "செகண்ட்ஸ்",
    "next": "நெக்ஸ்ட்",
    "last": "லாஸ்ட்",
    "week": "வீக்",
    "month": "மன்த்",
    "year": "இயர்",
    "thirteen": "தேர்ட்டீன்",
    "fourteen": "ஃபோர்டீன்",
    "fifteen": "ஃபிப்டீன்",
    "eighteen": "எய்ட்டீன்",
    "forty": "ஃபார்ட்டி",
    "fifty": "ஃபிப்டி",
    # General Assistant, Linux, Hardware & System Ops terms (Ninada-calibrated phonetics)
    "graphics": "கிராபிக்ஸ்",
    "card": "கார்டு",
    "cards": "கார்ட்ஸ்",
    "status": "ஸ்டேட்டஸ்",
    "nvidia": "என்விடியா",
    "geforce": "ஜீஃபோர்ஸ்",
    "gt": "ஜி டி",
    "gtx": "ஜி டி எக்ஸ்",
    "rtx": "ஆர் டி எக்ஸ்",
    "radeon": "ரேடியான்",
    "intel": "இன்டெல்",
    "amd": "ஏ எம் டி",
    "vga": "வி ஜி ஏ",
    "pci": "பி சி ஐ",
    "lspci": "எல் எஸ் பி சி ஐ",
    "usb": "யூஎஸ்பி",
    "gb": "ஜீபி",
    "mb": "எம்பி",
    "kb": "கேபி",
    "tb": "டிபி",
    "charger": "ட்சார்ஜர்",
    "chat": "ட்சாட்",
    "talk": "ட்டாக்",
    "say": "ஸே",
    "tanglish": "தாங்க்லிஷ்",
    "com": "காம்",
    "org": "ஆர்க்",
    "net": "நெட்",
    "hdmi": "எச் டி எம் ஐ",
    "ssd": "எஸ் எஸ் டி",
    "hdd": "எச் டி டி",
    "linux": "லினக்ஸ்",
    "ubuntu": "உபுண்டு",
    "debian": "டெபியன்",
    "windows": "விண்டோஸ்",
    "kernel": "கெர்னல்",
    "driver": "டிரைவர்",
    "drivers": "டிரைவர்ஸ்",
    "device": "டிவைஸ்",
    "devices": "டிவைசஸ்",
    "controller": "கன்ட்ரோலர்",
    "compatible": "கம்ப்பாட்டிபிள்",
    "corporation": "கார்ப்பரேஷன்",
    "hardware": "ஹார்ட்வேர்",
    "software": "சாஃப்ட்வேர்",
    "process": "பிராசஸ்",
    "service": "சர்வீஸ்",
    "services": "சர்வீசஸ்",
    "terminal": "டெர்மினல்",
    "shell": "ஷெல்",
    "script": "ஸ்கிரிப்ட்",
    "python": "பைத்தான்",
    "javascript": "ஜாவாஸ்கிரிப்ட்",
    "java": "ஜாவா",
    "docker": "டாக்கர்",
    "git": "கிட்",
    "github": "கிட்ஹப்",
    "database": "டேட்டாபேஸ்",
    "cloud": "கிளவுட்",
    "backup": "பேக்கப்",
    "security": "செக்யூரிட்டி",
    "password": "பாஸ்வேர்ட்",
    "login": "லாகின்",
    "logout": "லாகவுட்",
    "config": "கான்ஃபிக்",
    "settings": "செட்டிங்க்ஸ்",
    "meetings": "மீட்டிங்க்ஸ்",
    "greetings": "கிரீட்டிங்க்ஸ்",
    "model": "மாடல்",
    "version": "வெர்ஷன்",
    "port": "போர்ட்",
    "host": "ஹோஸ்ட்",
    "local": "லோக்கல்",
    "remote": "ரிமோட்",
    "user": "யூசர்",
    "home": "ஹோம்",
    "root": "ரூட்",
    "file": "ஃபைல்",
    "files": "ஃபைல்ஸ்",
    "folder": "ஃபோல்டர்",
    "folders": "ஃபோல்டர்ஸ்",
    "directory": "டைரக்டரி",
    "path": "பாத்",
    "size": "சைஸ்",
    "space": "ஸ்பேஸ்",
    "disk": "டிஸ்க்",
    "storage": "ஸ்டோரேஜ்",
    "memory": "மெமரி",
    "utilization": "யூட்டிலைசேஷன்",
    "usage": "யூசேஜ்",
    "use": "யூஸ்",
    "used": "யூஸ்டு",
    "percent": "பர்சன்ட்",
    "percentage": "பர்சன்டேஜ்",
    "core": "கோர்",
    "cores": "கோர்ஸ்",
    "load": "லோடு",
    "average": "ஆவரேஜ்",
    "speed": "ஸ்பீட்",
    "temperature": "டெம்பரேச்சர்",
    "battery": "பேட்டரி",
    "power": "பவர்",
    "display": "டிஸ்பிளே",
    "monitor": "மானிட்டர்",
    "audio": "ஆடியோ",
    "video": "வீடியோ",
    "bluetooth": "ப்ளூடூத்",
    "keyboard": "கீபோர்ட்",
    "mouse": "மவுஸ்",
    "camera": "கேமரா",
    "microphone": "மைக்ரோஃபோன்",
    "mic": "மைக்",
    "speaker": "ஸ்பீக்கர்",
    "screen": "ஸ்கிரீன்",
    "result": "ரிசல்ட்",
    "output": "அவுட்புட்",
    "input": "இன்புட்",
    "error": "எர்ரர்",
    "warning": "வார்னிங்",
    "timeout": "டைம் அவுட்",
    "exit": "எக்ஸிட்",
    "code": "கோடு",
    "log": "லாக்",
    "logs": "லாக்ஸ்",
    "action": "ஆக்ஷன்",
    "exact": "எக்ஸாக்ட்",
    "exactly": "எக்ஸாக்ட்லி",
    "work": "வர்க்",
    "working": "வர்க்கிங்",
    "works": "வர்க்ஸ்",
    "create": "கிரியேட்",
    "created": "கிரியேட்டட்",
    "creating": "கிரியேட்டிங்",
    "delete": "டெலீட்",
    "deleted": "டெலீட்டட்",
    "remove": "ரிமூவ்",
    "removed": "ரிமூவ்டு",
    "rename": "ரீநேம்",
    "move": "மூவ்",
    "copy": "காப்பி",
    "find": "ஃபைண்ட்",
    "search": "சர்ச்",
    "show": "ஷோ",
    "print": "பிரிண்ட்",
    "read": "ரீட்",
    "write": "ரைட்",
    "edit": "எடிட்",
    "save": "சேவ்",
    "saved": "சேவ்டு",
    "start": "ஸ்டார்ட்",
    "started": "ஸ்டார்ட்டட்",
    "stop": "ஸ்டாப்",
    "stopped": "ஸ்டாப்டு",
    "ready": "ரெடி",
    "current": "கரண்ட்",
    "currently": "கரண்ட்லி",
    "already": "ஆல்ரெடி",
    "still": "ஸ்டில்",
    "actually": "ஆக்சுவலி",
    "basically": "பேசிக்கலி",
    "probably": "ப்ராபப்லி",
    "maybe": "மேபி",
    "sure": "ஷ்யூர்",
    "done": "டன்",
    "finish": "ஃபினிஷ்",
    "finished": "ஃபினிஷ்டு",
    "complete": "கம்ப்ளீட்",
    "completed": "கம்ப்ளீட்டட்",
    "success": "சக்சஸ்",
    "successfully": "சக்சஸ்ஃபுல்லா",
    "permission": "பெர்மிஷன்",
    "consent": "கன்சென்ட்",
    "reject": "ரிஜெக்ட்",
    "deny": "டினை",
    "proceed": "ப்ரொசீட்",
    "approval": "அப்ரூவல்",
    "approve": "அப்ரூவ்",
    "approved": "அப்ரூவ்டு",
    "command": "கமாண்ட்",
    "commands": "கமாண்ட்ஸ்",
    "run": "ரன்",
    "running": "ரன்னிங்",
    "execute": "எக்ஸிக்யூட்",
    "executed": "எக்ஸிக்யூட்டட்",
    "package": "பேக்கேஜ்",
    "packages": "பேக்கேஜஸ்",
    "install": "இன்ஸ்டால்",
    "installed": "இன்ஸ்டால்ட்",
    "installing": "இன்ஸ்டாலிங்",
    "uninstall": "அன்இன்ஸ்டால்",
    "plan": "பிளான்",
    "idea": "ஐடியா",
    "travel": "டிராவல்",
    "weather": "வெதர்",
    "news": "நியூஸ்",
    "music": "மியூசிக்",
    "movie": "மூவி",
    "food": "ஃபுட்",
    "recipe": "ரெசிப்பி",
    "learn": "லேர்ன்",
    "study": "ஸ்டடி",
    "project": "பிராஜெக்ட்",
    "debug": "டீபக்",
    "fix": "ஃபிக்ஸ்",
    "fixed": "ஃபிக்ஸ்டு",
    "build": "பில்ட்",
    "deploy": "டிப்ளாய்",
    "tech": "டெக்",
    "technology": "டெக்னாலஜி",
    "simple": "சிம்பிள்",
    "easy": "ஈஸி",
    "quick": "குவிக்",
    "good": "குட்",
    "great": "கிரேட்",
    "nice": "நைஸ்",
    "awesome": "ஆசம்",
    "perfect": "பெர்ஃபெக்ட்",
    "total": "டோட்டல்",
    "normal": "நார்மல்",
    "high": "ஹை",
    "low": "லோ",
    "empty": "எம்டி",
    "item": "ஐட்டம்",
    "items": "ஐட்டம்ஸ்",
    "nickname": "நிக்நேம்",
    "uptime": "அப்டைம்",
    "processes": "பிராசசஸ்",
    "ports": "போர்ட்ஸ்",
    "interface": "இன்டர்ஃபேஸ்",
    "interfaces": "இன்டர்ஃபேஸஸ்",
    # Email, messaging, web notifications, brands & everyday Tanglish vocabulary
    "emails": "இமெயில்ஸ்",
    "mail": "மெயில்",
    "mails": "மெயில்ஸ்",
    "gmail": "ஜிமெயில்",
    "inbox": "இன்பாக்ஸ்",
    "unread": "அன்ரீட்",
    "sent": "சென்ட்",
    "draft": "டிராஃப்ட்",
    "drafts": "டிராஃப்ட்ஸ்",
    "spam": "ஸ்பேம்",
    "trash": "டிராஷ்",
    "sender": "செண்டர்",
    "subject": "சப்ஜெக்ட்",
    "subjects": "சப்ஜெக்ட்ஸ்",
    "messages": "மெசேஜஸ்",
    "reply": "ரிப்ளை",
    "replies": "ரிப்ளைஸ்",
    "forward": "ஃபார்வர்ட்",
    "notification": "நோட்டிஃபிகேஷன்",
    "notifications": "நோட்டிஃபிகேஷன்ஸ்",
    "alert": "அலர்ட்",
    "alerts": "அலர்ட்ஸ்",
    "notice": "நோட்டீஸ்",
    "reminder": "ரிமைண்டர்",
    "reminders": "ரிமைண்டர்ஸ்",
    "newsletter": "நியூஸ்லெட்டர்",
    "digest": "டைஜஸ்ட்",
    "summary": "சம்மரி",
    "account": "அக்கவுண்ட்",
    "accounts": "அக்கவுண்ட்ஸ்",
    "verify": "வெரிஃபை",
    "verified": "வெரிஃபைட்",
    "verification": "வெரிஃபிகேஷன்",
    "policy": "பாலிசி",
    "policies": "பாலிசீஸ்",
    "term": "டெர்ம்",
    "terms": "டெர்ம்ஸ்",
    "privacy": "பிரைவசி",
    "protection": "ப்ரொடெக்ஷன்",
    "quarterly": "குவார்ட்டர்லி",
    "monthly": "மன்த்லி",
    "weekly": "வீக்லி",
    "annual": "ஆனுவல்",
    "yearly": "இயர்லி",
    "sale": "சேல்",
    "sales": "சேல்ஸ்",
    "offer": "ஆஃபர்",
    "offers": "ஆஃபர்ஸ்",
    "discount": "டிஸ்கவுண்ட்",
    "deal": "டீல்",
    "deals": "டீல்ஸ்",
    "promo": "ப்ரோமோ",
    "promotion": "ப்ரொமோஷன்",
    "coupon": "கூப்பன்",
    "invoice": "இன்வாய்ஸ்",
    "invoices": "இன்வாய்ஸஸ்",
    "receipt": "ரிஸீப்ட்",
    "payment": "பேமென்ட்",
    "payments": "பேமென்ட்ஸ்",
    "order": "ஆர்டர்",
    "orders": "ஆர்டர்ஸ்",
    "delivery": "டெலிவரி",
    "delivered": "டெலிவர்ட்",
    "shipping": "ஷிப்பிங்",
    "shipped": "ஷிப்ட்",
    "tracking": "டிராக்கிங்",
    "refund": "ரீஃபண்ட்",
    "statement": "ஸ்டேட்மென்ட்",
    "transaction": "டிரான்சாக்ஷன்",
    "subscription": "சப்ஸ்கிரிப்ஷன்",
    "renewal": "ரினியூவல்",
    "expired": "எக்ஸ்பயர்ட்",
    "expiring": "எக்ஸ்பயரிங்",
    "bill": "பில்",
    "bank": "பேங்க்",
    "credit": "கிரெடிட்",
    "debit": "டெபிட்",
    "meeting": "மீட்டிங்",
    "invite": "இன்வைட்",
    "invitation": "இன்விடேஷன்",
    "calendar": "காலண்டர்",
    "schedule": "ஷெட்யூல்",
    "event": "ஈவென்ட்",
    "events": "ஈவென்ட்ஸ்",
    "webinar": "வெபினார்",
    "release": "ரிலீஸ்",
    "changes": "சேஞ்சஸ்",
    "effective": "எஃபெக்டிவ்",
    "retention": "ரிடென்ஷன்",
    "data": "டேட்டா",
    "inference": "இன்ஃபரன்ஸ்",
    "play": "பிளே",
    "store": "ஸ்டோர்",
    "team": "டீம்",
    "support": "சப்போர்ட்",
    "noreply": "நோ ரிப்ளை",
    "unknown": "அன்நோன்",
    "webhook": "வெப்ஹுக்",
    "webhooks": "வெப்ஹுக்ஸ்",
    "workflow": "வர்க்ஃப்ளோ",
    "workflows": "வர்க்ஃப்ளோஸ்",
    "feature": "ஃபீச்சர்",
    "features": "ஃபீச்சர்ஸ்",
    "page": "பேஜ்",
    "fail": "ஃபெயில்",
    "n8n": "என் எய்ட் என்",
    "eve": "ஈவ்",
    "holiday": "ஹாலிடே",
    "holidays": "ஹாலிடேஸ்",
    "up": "அப்",
    "our": "அவர்",
    "runs": "ரன்ஸ்",
    "through": "த்ரூ",
    "about": "அபவுட்",
    "other": "அதர்",
    "others": "அதர்ஸ்",
    "more": "மோர்",
    "all": "ஆல்",
    "some": "சம்",
    "here": "ஹியர்",
    "now": "நவ்",
    "just": "ஜஸ்ட்",
    "only": "ஒன்லி",
    "also": "ஆல்சோ",
    "with": "வித்",
    "without": "வித்தவுட்",
    "into": "இன்டு",
    "over": "ஓவர்",
    "under": "அண்டர்",
    "between": "பிட்வீன்",
    "during": "டியூரிங்",
    "since": "சின்ஸ்",
    "until": "அன்டில்",
    # Popular brands, platforms & acronyms frequently appearing as email senders
    "truecaller": "ட்ரூகாலர்",
    "livekit": "லைவ்கிட்",
    "facebook": "ஃபேஸ்புக்",
    "instagram": "இன்ஸ்டாகிராம்",
    "linkedin": "லிங்க்டின்",
    "twitter": "ட்விட்டர்",
    "telegram": "டெலிகிராம்",
    "amazon": "அமேசான்",
    "flipkart": "ஃபிளிப்கார்ட்",
    "swiggy": "ஸ்விகி",
    "zomato": "ஸொமாட்டோ",
    "netflix": "நெட்ஃபிளிக்ஸ்",
    "spotify": "ஸ்பாட்டிஃபை",
    "microsoft": "மைக்ரோசாஃப்ட்",
    "outlook": "அவுட்லுக்",
    "yahoo": "யாஹூ",
    "apple": "ஆப்பிள்",
    "openai": "ஓபன் ஏ ஐ",
    "anthropic": "ஆன்த்ரோபிக்",
    "cloudflare": "கிளவுட்ஃப்ளேர்",
    "vercel": "வெர்சல்",
    "supabase": "சூபாபேஸ்",
    "notion": "நோஷன்",
    "slack": "ஸ்லாக்",
    "discord": "டிஸ்கார்ட்",
    "zoom": "ஸூம்",
    "paypal": "பேபால்",
    "stripe": "ஸ்ட்ரைப்",
    "razorpay": "ரேசர்பே",
    "paytm": "பேடிஎம்",
    "phonepe": "ஃபோன்பே",
    "uber": "ஊபர்",
    "airtel": "ஏர்டெல்",
    "jio": "ஜியோ",
    "noip": "நோ ஐ பி",
    "hdfc": "எச் டி எஃப் சி",
    "icici": "ஐ சி ஐ சி ஐ",
    "sbi": "எஸ் பி ஐ",
    "aws": "ஏ டபிள்யூ எஸ்",
    "ssl": "எஸ் எஸ் எல்",
    "tls": "டி எல் எஸ்",
    "ssh": "எஸ் எஸ் எச்",
    "ip": "ஐ பி",
    "dns": "டி என் எஸ்",
    "http": "எச் டி டி பி",
    "https": "எச் டி டி பி எஸ்",
    "url": "யூ ஆர் எல்",
    "api": "ஏ பி ஐ",
    "pdf": "பி டி எஃப்",
    "vpn": "வி பி என்",
    "ai": "ஏ ஐ",
    "ui": "யூ ஐ",
    "os": "ஓ எஸ்",
    "upi": "யூ பி ஐ",
    "kyc": "கே ஒய் சி",
    "emi": "இ எம் ஐ",
    "gst": "ஜி எஸ் டி",
}

# Tamil-script Tanglish loanwords with denser consonant clusters that benefit from slightly gentler VITS pacing
_TANGLISH_LOANWORD_RE = re.compile(
    r"அப்பாயிண்ட்மென்ட்|அப்பாயின்ட்மெண்ட்|ரீஷெட்யூல்|கேன்சலேஷன்|கேன்சல்|ரெஜிஸ்டர்ட்|ஸ்பெஷாலிட்டி|"
    r"ஹாஸ்பிடல்|கன்ஃபார்ம்|கன்பார்ம்|அவைலபிள|டீடெயில்ஸ்|எமர்ஜென்சி|கன்சல்டேஷன்|கன்சல்ட்|"
    r"ரீஸ்டோர்|ரிவோக்|பேஷன்ட்|புக்கிங்|ஆம்புலன்|சஜஸ்ட்|அப்டேட்|அடிஷனல்|எக்ஸிஸ்டிங்|ரெக்வெஸ்ட்|ரெஸ்பான்ஸ்|"
    r"பிராசஸ்|கனெக்ட்|வெயிட்|கரெக்ட்|கிளியர|ஆக்டிவ்|காண்டாக்ட்|இஷ்யூ|ப்ராப்ளம்|"
    r"டாக்டர்|டேட்|போன்|ஃபோன்|நம்பர்|ஹெல்ப்|சர்வர்|வாய்ஸ்|லைன்ல|தாங்க்ஸ்|சாரி|"
    r"டிபார்ட்மென்ட்|ஸ்பெஷலிஸ்ட்|கார்டியாலஜி|கைனகாலஜி|ஆப்ஸ்டெட்ரிக்ஸ்|ஆர்த்தோபீடிக்|"
    r"நியூராலஜி|நியூரோசர்ஜரி|டெர்மட்டாலஜி|பல்மனாலஜி|யூராலஜி|நெஃப்ராலஜி|ஆன்காலஜி|"
    r"சைக்கியாட்ரி|ஓட்டோரைனோலாரிங்காலஜி|மெடிசின்|சர்ஜரி"
)
_LONG_TANGLISH_RE = re.compile(
    r"அப்பாயிண்ட்மென்ட்|அப்பாயின்ட்மெண்ட்|ரீஷெட்யூல்|கேன்சலேஷன்|ரெஜிஸ்டர்ட்|ஸ்பெஷாலிட்டி|"
    r"ஹாஸ்பிடல்|எமர்ஜென்சி|அவைலபிள|டீடெயில்ஸ்|காண்டாக்ட்|ரெஸ்பான்ஸ்|அடிஷனல்|எக்ஸிஸ்டிங்|"
    r"டிபார்ட்மென்ட்|ஸ்பெஷலிஸ்ட்|கன்சல்டேஷன்|கார்டியாலஜி|கைனகாலஜி|ஆப்ஸ்டெட்ரிக்ஸ்|"
    r"ஆர்த்தோபீடிக்|நியூராலஜி|நியூரோசர்ஜரி|டெர்மட்டாலஜி|பல்மனாலஜி|யூராலஜி|"
    r"நெஃப்ராலஜி|ஆன்காலஜி|சைக்கியாட்ரி|ஓட்டோரைனோலாரிங்காலஜி"
)
_NUMERIC_WORD_RE = re.compile(
    r"ஜீரோ|ஒன்|டூ|த்ரீ|ஃபோர்|ஃபைவ்|சிக்ஸ்|செவன்|எய்ட்|நைன்|டென்|இலெவன்|ட்வெல்வ்|"
    r"தேர்ட்டீன்|ஃபோர்டீன்|ஃபிப்டீன்|சிக்ஸ்டீன்|செவன்டீன்|எய்ட்டீன்|நைன்டீன்|"
    r"ட்வென்ட்டி|தர்ட்டி|ஃபார்ட்டி|ஃபிப்டி|சிக்ஸ்டி|செவன்ட்டி|எய்ட்டி|நைன்ட்டி|"
    r"ஹண்ட்ரெட்|தவுசண்ட்|பாயிண்ட்|பர்சன்ட்|ரூபீஸ்|ஏ\s*எம்|பி\s*எம்|"
    r"பூஜ்யம்|ஒன்று|இரண்டு|மூன்று|நான்கு|ஐந்து|ஆறு|ஏழு|எட்டு|ஒன்பது|பத்து"
)

_GROUPED_PHONE_RE = re.compile(r"(?<!\d)(\+91[\s\-]*)?(\d{3,5}(?:[\s\-]+\d{2,5}){1,3})(?!\d)")
_TIME_RE = re.compile(
    r"(?<!\d)(\d{1,2}):(\d{2})(?!\.\d)(?:\s*(a\.?m\.?|p\.?m\.?))?(?=-|[^\w]|$)",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"(?<!\d)(20\d{2}|19\d{2})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
_DMY_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})[-/](\d{1,2})[-/](20\d{2}|19\d{2})(?!\d)")
_ORDINAL_RE = re.compile(r"(?<!\d)(\d{1,2})(st|nd|rd|th)\b", re.IGNORECASE)
_CURRENCY_RS_RE = re.compile(r"(?:₹|Rs\.?\s*)(\d+(?:,\d+)*(?:\.\d+)?)", re.IGNORECASE)
_CURRENCY_USD_RE = re.compile(r"\$(\d+(?:,\d+)*(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)?)\s*%")
_COMMA_NUM_RE = re.compile(r"(?<!\d)\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)")
_EN_WORD_RE = re.compile(r"\b([A-Za-z]+(?:['’][A-Za-z]+)?(?:-[A-Za-z]+)?)\b")
_HYPHEN_TAMIL_SUFFIX_RE = re.compile(r"([A-Za-z\u0B80-\u0BFF]+)-([\u0B80-\u0BFF]+)")

_TA_PULLI = "\u0BCD"
_TA_INDEP_VOWEL_TO_SIGN: Dict[str, str] = {
    "அ": "",
    "ஆ": "ா",
    "இ": "ி",
    "ஈ": "ீ",
    "உ": "ு",
    "ஊ": "ூ",
    "எ": "ெ",
    "ஏ": "ே",
    "ஐ": "ை",
    "ஒ": "ொ",
    "ஓ": "ோ",
    "ஔ": "ௌ",
}
_TA_FRONT_VOWELS = frozenset({"ி", "ீ", "ெ", "ே", "ை", "இ", "ஈ", "எ", "ஏ", "ஐ"})
_TA_DOUBLING_STOPS = frozenset({"ட", "க", "ப", "த", "ற"})


def fuse_tamil_sandhi(stem_ta: str, suffix_ta: str) -> str:
    """Morphologically fuse a Tamil-script stem with a Tamil case/clitic suffix (புணர்ச்சி).

    Examples:
      - 'அப்டேட்' + 'க்கு' -> 'அப்டேட்டுக்கு'
      - 'அவைலபிள்' + 'ஆ' -> 'அவைலபிளா'
      - 'ஸ்லோ' + 'ஆ' -> 'ஸ்லோவா'
      - 'டேட்' + 'க்கு' -> 'டேட்டுக்கு'
      - 'டேட்' + 'ல' -> 'டேட்ல'
      - 'ஓகே' + 'ங்க' -> 'ஓகேங்க'
      - 'டாக்டர்' + 'அ' -> 'டாக்டர'
      - 'டிஜிட்ஸ்' + 'உம்' -> 'டிஜிட்ஸும்'
      - 'ஆம்புலன்ஸ்' + 'க்கு' -> 'ஆம்புலன்ஸுக்கு'
      - 'ராகுல்' + 'க்கு' -> 'ராகுலுக்கு'
    """
    stem = stem_ta.strip()
    suf = suffix_ta.strip()
    if not stem or not suf:
        return f"{stem}{suf}"

    first_ch = suf[0]
    # 1. Vowel-initial suffix (-ஆ, -அ, -உம், -ஆன்னு, -ஆம், -ஓட, -இல், etc.)
    if first_ch in _TA_INDEP_VOWEL_TO_SIGN:
        v_sign = _TA_INDEP_VOWEL_TO_SIGN[first_ch]
        rest = suf[1:]
        if stem.endswith(_TA_PULLI) and len(stem) >= 2:
            base_cons = stem[-2]
            # Double final stop 'ட்' after a single vowel ('டேட்'+'ஆ' -> 'டேட்டா', 'சைட்'+'ஆ' -> 'சைட்டா')
            if base_cons == "ட" and len(stem) >= 3 and stem[-3] != _TA_PULLI:
                return f"{stem}ட{v_sign}{rest}"
            return f"{stem[:-1]}{v_sign}{rest}"
        # Vowel-ending stem -> insert Tamil glide ('ய்' after front vowels, 'வ்' after back/central vowels)
        glide = "ய" if stem[-1] in _TA_FRONT_VOWELS else "வ"
        return f"{stem}{glide}{v_sign}{rest}"

    # 2. Dative suffixes (-க்கு, -க்காக)
    if suf.startswith(("க்கு", "க்காக")):
        if stem.endswith(_TA_PULLI) and len(stem) >= 2:
            base_cons = stem[-2]
            if base_cons in _TA_DOUBLING_STOPS and len(stem) >= 3 and stem[-3] != _TA_PULLI:
                return f"{stem}{base_cons}ு{suf}"
            return f"{stem[:-1]}ு{suf}"
        return f"{stem}{suf}"

    # 3. '-குள்ள' after ANY pulli-ending consonant ('டைம்'+'குள்ள' -> 'டைமுக்குள்ள', 'டேஸ்'+'குள்ள' -> 'டேஸுக்குள்ள')
    if suf.startswith("குள்ள") and stem.endswith(_TA_PULLI) and len(stem) >= 2:
        base_cons = stem[-2]
        if base_cons in _TA_DOUBLING_STOPS and len(stem) >= 3 and stem[-3] != _TA_PULLI:
            return f"{stem}{base_cons}ுக்{suf}"
        return f"{stem[:-1]}ுக்{suf}"

    # 4. All other consonant-initial suffixes (-ல, -ங்க, -னு, -கிட்ட, -தான், etc.) -> seamless join
    return f"{stem}{suf}"


_GRANTHA_EN_CLUSTER_RE = re.compile(r"[ஸஷஜஹ]|ஃப")


def _effective_clause_length_scale(clause_text: str, base_ls: float, lang: str = "ta") -> float:
    """Apply a gentle pacing cushion on Tanglish-dense, English-heavy, and numeric Tamil clauses for crisp articulation."""
    if lang != "ta":
        return max(0.55, min(1.8, base_ls + 0.04))
    hits = _TANGLISH_LOANWORD_RE.findall(clause_text)
    num_hits = _NUMERIC_WORD_RE.findall(clause_text)
    en_cluster_hits = _GRANTHA_EN_CLUSTER_RE.findall(clause_text)
    if not hits and not num_hits and len(en_cluster_hits) < 3:
        return max(0.55, min(1.8, base_ls))
    tanglish_bonus = 0.0
    if hits or len(en_cluster_hits) >= 3:
        tanglish_bonus = 0.06 if (len(hits) >= 2 or len(en_cluster_hits) >= 5 or _LONG_TANGLISH_RE.search(clause_text)) else 0.04
    num_bonus = 0.0
    if num_hits:
        # Phone numbers (4+ numeric words) get extra steady pacing; ages/dates/times get a calm cushion too
        num_bonus = 0.12 if len(num_hits) >= 4 else 0.08
    bonus = max(tanglish_bonus, num_bonus)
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


def _en_int_to_ta(n: int) -> str:
    """Convert a non-negative integer into Ninada-calibrated Tamil-script English pronunciation."""
    if n < 0:
        return "மைனஸ் " + _en_int_to_ta(-n)
    if n < 20:
        return _EN_ONES_TA[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _EN_TENS_TA[t] if r == 0 else f"{_EN_TENS_TA[t]} {_EN_ONES_TA[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_EN_ONES_TA[h]} ஹண்ட்ரெட்" if r == 0 else f"{_EN_ONES_TA[h]} ஹண்ட்ரெட் {_en_int_to_ta(r)}"
    if 1900 <= n <= 2099:
        hi, lo = divmod(n, 100)
        if lo == 0:
            return f"{_en_int_to_ta(hi // 10)} தவுசண்ட்" if hi == 20 else f"{_en_int_to_ta(hi)} ஹண்ட்ரெட்"
        if lo < 10:
            return f"{_en_int_to_ta(hi)} ஓ {_EN_ONES_TA[lo]}" if hi != 20 else f"டூ தவுசண்ட் {_EN_ONES_TA[lo]}"
        return f"{_en_int_to_ta(hi)} {_en_int_to_ta(lo)}"
    if n < 1_000_000:
        k, r = divmod(n, 1000)
        return f"{_en_int_to_ta(k)} தவுசண்ட்" if r == 0 else f"{_en_int_to_ta(k)} தவுசண்ட் {_en_int_to_ta(r)}"
    return " ".join(_EN_DIGITS_TA[d] for d in str(n))


def _en_ordinal_to_ta(n: int) -> str:
    if n in _EN_ORDINAL_ONES_TA:
        return _EN_ORDINAL_ONES_TA[n]
    if 21 <= n <= 99:
        t, r = divmod(n, 10)
        if r == 0:
            return _EN_TENS_TA[t] + "யத்"
        if r in _EN_ORDINAL_ONES_TA:
            return f"{_EN_TENS_TA[t]} {_EN_ORDINAL_ONES_TA[r]}"
    return _en_int_to_ta(n)


def _en_decimal_to_ta(token: str) -> str:
    clean = token.replace(",", "")
    if "." in clean:
        left, right = clean.split(".", 1)
        left_w = _en_int_to_ta(int(left)) if left else "ஜீரோ"
        right_w = " ".join(_EN_DIGITS_TA[d] for d in right if d.isdigit())
        return f"{left_w} பாயிண்ட் {right_w}".strip()
    return _en_int_to_ta(int(clean))


def _format_phone_english_ta(digits: str, *, include_plus91: bool = False) -> str:
    """Format a 7-12 digit phone number in crisp English digits with a calm 5+5 comma pause."""
    clean = re.sub(r"\D", "", digits)
    if not clean:
        return ""
    words = [_EN_DIGITS_TA[d] for d in clean if d in _EN_DIGITS_TA]
    if len(words) == 10:
        body = f"{' '.join(words[:5])}, {' '.join(words[5:])}"
    elif len(words) == 12 and clean.startswith("91"):
        body = f"நைன் ஒன், {' '.join(words[2:7])}, {' '.join(words[7:])}"
    elif len(words) >= 8:
        mid = len(words) // 2
        body = f"{' '.join(words[:mid])}, {' '.join(words[mid:])}"
    else:
        body = " ".join(words)
    return f"பிளஸ் நைன் ஒன், {body}" if include_plus91 else body


def expand_numbers_to_english_for_ninada(text: str, *, phone_lang: str = "en") -> str:
    """Expand ALL numbers (phones, ages, dates, times, decimals, currency, ordinals) into English speech for Ninada."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text).translate(_TAMIL_DIGIT_TRANS)

    # Separate digits glued directly to Tamil script (e.g. "30வயசு", "108க்கு", "வயசு28")
    s = re.sub(r"([\u0B80-\u0BFF])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([\u0B80-\u0BFF])", r"\1 \2", s)

    # 0. Compact storage units from `df -h` / `du -sh` (e.g. "4.2G", "512M", "120K", "1.5T")
    s = re.sub(r"(?<!\d)(\d+(?:\.\d+)?)\s*([KMGT])(?:i?B)?(?![A-Za-z])", lambda m: {
        "K": f" {m.group(1)} KB ",
        "M": f" {m.group(1)} MB ",
        "G": f" {m.group(1)} GB ",
        "T": f" {m.group(1)} TB ",
    }[m.group(2)], s)

    # 1. Currency (₹500, Rs. 500, $100)
    s = _CURRENCY_RS_RE.sub(lambda m: f" {_en_decimal_to_ta(m.group(1))} ரூபீஸ் ", s)
    s = _CURRENCY_USD_RE.sub(lambda m: f" {_en_decimal_to_ta(m.group(1))} டாலர்ஸ் ", s)

    # 2. Times (10:30 AM, 9:00 PM, 10:05)
    def _repl_time(m: re.Match[str]) -> str:
        hh = int(m.group(1))
        mm = int(m.group(2))
        ampm_raw = (m.group(3) or "").lower().replace(".", "")
        if mm == 0:
            base = _en_int_to_ta(hh) if ampm_raw else f"{_en_int_to_ta(hh)} ஓ க்ளாக்"
        elif mm < 10:
            base = f"{_en_int_to_ta(hh)} ஓ {_EN_ONES_TA[mm]}"
        else:
            base = f"{_en_int_to_ta(hh)} {_en_int_to_ta(mm)}"
        if ampm_raw == "am":
            return f" {base} ஏ எம் "
        if ampm_raw == "pm":
            return f" {base} பி எம் "
        return f" {base} "

    s = _TIME_RE.sub(_repl_time, s)

    # 2b. Hour-only AM/PM times ('8 AM', '9 PM', '8 AM-ல') — ONLY after a number so 'I am' stays 'ஐ ஆம்'!
    def _repl_hour_ampm(m: re.Match[str]) -> str:
        hh = int(m.group(1))
        ampm_raw = m.group(2).lower().replace(".", "")
        tag = "ஏ எம்" if ampm_raw == "am" else "பி எம்"
        return f" {_en_int_to_ta(hh)} {tag} "

    s = re.sub(r"(?<!\d)(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)(?=-|[^\w]|$)", _repl_hour_ampm, s, flags=re.IGNORECASE)

    # 3. Percentages (25%, 98.6%)
    s = _PERCENT_RE.sub(lambda m: f" {_en_decimal_to_ta(m.group(1))} பர்சன்ட் ", s)

    # 4. Full numeric dates (YYYY-MM-DD / DD-MM-YYYY / DD/MM/YYYY)
    def _repl_iso_date(m: re.Match[str]) -> str:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f" {_EN_MONTHS_TA[month]} {_en_int_to_ta(day)}, {_en_int_to_ta(year)} "
        return m.group(0)

    def _repl_dmy_date(m: re.Match[str]) -> str:
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f" {_EN_MONTHS_TA[month]} {_en_int_to_ta(day)}, {_en_int_to_ta(year)} "
        return m.group(0)

    s = _ISO_DATE_RE.sub(_repl_iso_date, s)
    s = _DMY_DATE_RE.sub(_repl_dmy_date, s)

    # 5. Ordinals (1st, 2nd, 12th, 14th, 21st)
    s = _ORDINAL_RE.sub(lambda m: f" {_en_ordinal_to_ta(int(m.group(1)))} ", s)

    # 6. Grouped phone numbers (+91 98765 43210, 70106-23482, 70106 23482)
    def _repl_grouped_phone(m: re.Match[str]) -> str:
        prefix = m.group(1) or ""
        body = m.group(2)
        digits = re.sub(r"\D", "", body)
        if len(digits) < 7 or len(digits) > 12:
            return m.group(0)
        if phone_lang == "ta":
            spoken = format_phone_digits_for_tamil_tts(digits, include_plus91=bool(prefix), phone_lang="ta")
            return f" {spoken.replace('|', ',')} "
        return f" {_format_phone_english_ta(digits, include_plus91=bool(prefix))} "

    s = _GROUPED_PHONE_RE.sub(_repl_grouped_phone, s)

    # 7. Comma-formatted integers/decimals (1,500, 12,000)
    s = _COMMA_NUM_RE.sub(lambda m: f" {_en_decimal_to_ta(m.group(0))} ", s)

    # 8. Remaining numbers (unspaced phones, leading-zero codes, decimals, 108 emergency, ages, dates, counts)
    def _repl_num(m: re.Match[str]) -> str:
        tok = m.group(0)
        if "." in tok:
            return f" {_en_decimal_to_ta(tok)} "
        if len(tok) >= 7:
            if phone_lang == "ta":
                spoken = format_phone_digits_for_tamil_tts(tok, phone_lang="ta")
                return f" {spoken.replace('|', ',')} "
            return f" {_format_phone_english_ta(tok)} "
        if len(tok) > 1 and tok.startswith("0"):
            return " " + " ".join(_EN_DIGITS_TA[d] for d in tok) + " "
        if tok == "108":
            return " ஒன் ஜீரோ எய்ட் "
        return f" {_en_int_to_ta(int(tok))} "

    s = re.sub(r"(?<!\d)\d+(?:\.\d+)?(?!\d)", _repl_num, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Backwards-compatible alias
expand_numbers_to_english_for_indic_tts = expand_numbers_to_english_for_ninada


_EN_INVISIBLE_RE = re.compile(r"[\u034f\u200b-\u200f\u202a-\u202e\ufeff\u00ad]+")
_EN_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE00-\U0000FE0F]+", flags=re.UNICODE)
_EN_ACRONYMS_FOR_SPEECH = frozenset({
    "SSL", "TLS", "SSH", "IP", "DNS", "HTTP", "HTTPS", "URL", "API", "AWS", "GCP",
    "OTP", "PDF", "CSV", "XML", "SMS", "VPN", "AI", "ML", "UI", "UX", "OS",
    "CPU", "RAM", "GPU", "SSD", "HDD", "USB", "HDMI", "UPI", "KYC", "GST", "EMI",
    "PAN", "ATM", "HDFC", "ICICI", "SBI", "HR", "IT", "CEO", "CTO", "CFO", "FAQ",
    "NLP", "SQL", "CDN", "MRI", "ECG", "ICU", "OPD", "ENT", "BP", "ID", "VIP",
})
_EN_BRAND_SPLIT_MAP: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bno-?ip\b", re.IGNORECASE), "No I P"),
    (re.compile(r"\bn8n\b", re.IGNORECASE), "N eight N"),
    (re.compile(r"\btruecaller\b", re.IGNORECASE), "True caller"),
    (re.compile(r"\blivekit\b", re.IGNORECASE), "Live Kit"),
    (re.compile(r"\bgithub\b", re.IGNORECASE), "Git Hub"),
    (re.compile(r"\bonedrive\b", re.IGNORECASE), "One Drive"),
    (re.compile(r"\bopenai\b", re.IGNORECASE), "Open A I"),
    (re.compile(r"\bwhatsapp\b", re.IGNORECASE), "Whats App"),
    (re.compile(r"\bphonepe\b", re.IGNORECASE), "Phone Pay"),
    (re.compile(r"\bpaytm\b", re.IGNORECASE), "Pay T M"),
    (re.compile(r"\brazorpay\b", re.IGNORECASE), "Razor pay"),
    (re.compile(r"\bcloudflare\b", re.IGNORECASE), "Cloud flare"),
    (re.compile(r"\bsupabase\b", re.IGNORECASE), "Supa base"),
)
_SHORT_EN_INTERJECTIONS = frozenset({
    "hi", "hello", "hey", "ok", "okay", "yes", "no", "sorry", "thanks", "thank you",
    "bye", "goodbye", "good bye", "take care", "welcome", "please", "sure", "done",
    "alright", "all right", "good morning", "good afternoon", "good evening", "good night",
    "one second", "one moment", "just a second", "excuse me", "no problem", "got it",
})


def _fallback_rule_transliterate_en_token(clean: str) -> str:
    """Rule-based fallback transliterator for coined words / Indian proper nouns absent from CMUdict."""
    low = clean.lower()
    ph = low
    suffix_ta = ""
    for suf, ta_suf in (
        ("tional", "ஷனல்"),
        ("sional", "ஷனல்"),
        ("tial", "ஷல்"),
        ("cial", "ஷல்"),
        ("ologist", "ஆலஜிஸ்ட்"),
        ("ology", "ஆலஜி"),
        ("iatrist", "இயாட்ரிஸ்ட்"),
        ("iatry", "இயாட்ரி"),
        ("surgery", "சர்ஜரி"),
        ("surgeon", "சர்ஜன்"),
        ("therapy", "தெரபி"),
        ("ectomy", "எக்டமி"),
        ("scopy", "ஸ்கோப்பி"),
        ("pathy", "பதி"),
        ("itis", "ஐடிஸ்"),
        ("tion", "ஷன்"),
        ("sion", "ஷன்"),
        ("ment", "மென்ட்"),
        ("able", "அபிள்"),
        ("ible", "இபிள்"),
        ("ness", "னெஸ்"),
        ("less", "லெஸ்"),
        ("ful", "ஃபுல்"),
        ("ious", "இயஸ்"),
        ("eous", "இயஸ்"),
        ("ous", "அஸ்"),
        ("ence", "என்ஸ்"),
        ("ance", "அன்ஸ்"),
        ("ies", "ீஸ்"),
        ("ing", "இங்"),
    ):
        if len(ph) > len(suf) + 2 and ph.endswith(suf):
            ph = ph[: -len(suf)]
            suffix_ta = ta_suf
            break

    if len(ph) >= 4 and ph.endswith("e") and ph[-2] not in "aeiou":
        m_magic = re.match(r"^(.*?)([aiou])([bcdfghjklmnpqrstvwxyz])e$", ph)
        if m_magic and (not m_magic.group(1) or m_magic.group(1)[-1] not in "aeiou"):
            v_map = {"a": "ee", "i": "ai", "o": "oo", "u": "uu"}
            ph = f"{m_magic.group(1)}{v_map[m_magic.group(2)]}{m_magic.group(3)}"
        else:
            ph = ph[:-1]

    if ph.startswith("ps") and len(ph) > 3:
        ph = ph[1:]
    ph = re.sub(r"c(?=[eiy])", "s", ph)
    ph = ph.replace("ck", "k").replace("igh", "ai")
    ph = ph.replace("ph", "f").replace("wh", "v").replace("qu", "kuv").replace("x", "ks")
    ph = re.sub(r"ay\b", "ee", ph)
    ph = ph.replace("ee", "ii").replace("oo", "uu")
    if len(ph) >= 3 and ph.endswith("y") and ph[-2] not in "aeiou":
        ph = ph[:-1] + "i"
    ph = re.sub(r"([bcdfghjklmnpqrstvwxyz])\1+", r"\1", ph)

    stem_ta = _replace_latin_match(re.match(r".*", ph))  # type: ignore[arg-type]
    if "ch" not in ph and "sh" not in ph:
        stem_ta = stem_ta.replace("ச", "ஸ")
    if suffix_ta == "ீஸ்" and stem_ta.endswith(_TA_PULLI) and len(stem_ta) >= 2:
        stem_ta = stem_ta[:-1]
    if low.startswith(("f", "ph")) and stem_ta.startswith("ப") and "ஃ" not in stem_ta:
        stem_ta = "ஃ" + stem_ta

    combined = f"{stem_ta}{suffix_ta}"
    if combined.count("ஃ") > 1:
        first_idx = combined.find("ஃ")
        combined = combined[: first_idx + 1] + combined[first_idx + 1 :].replace("ஃ", "")
    return combined


def _transliterate_en_token_for_ninada(word: str) -> str:
    """Convert any English/Tanglish word into natural Ninada Tamil phonetics via curated lexicon + 126K CMUdict ARPAbet."""
    return transliterate_english_word_for_ninada(
        word,
        extra_lexicon=_NINADA_EN_TO_TA,
        fallback_fn=_fallback_rule_transliterate_en_token,
    )


def _normalize_english_clause(text: str) -> str:
    """Normalize an English clause (acronyms, brands, phone numbers, numbers, symbols) for Ninada Indian English ONNX."""
    t = html.unescape(unicodedata.normalize("NFC", text or "")).strip()
    t = _EN_INVISIBLE_RE.sub("", t)
    t = _EN_EMOJI_RE.sub(" ", t)

    # Split compound tech/brand names so Indian English VITS articulates both halves cleanly
    for pat, repl in _EN_BRAND_SPLIT_MAP:
        t = pat.sub(repl, t)
    # Split unseen CamelCase words like 'MailChimp' -> 'Mail Chimp'
    t = re.sub(r"\b([A-Z][a-z]+)([A-Z][a-z]+)\b", r"\1 \2", t)

    # Expand uppercase acronyms BEFORE lowercasing so 'SSL' -> 'S S L' (not 'ssl') and 'AWS' -> 'A W S'
    def _expand_en_acronym(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in _EN_ACRONYMS_FOR_SPEECH or (2 <= len(tok) <= 4 and not re.search(r"[AEIOU]", tok)):
            return " ".join(tok)
        return tok

    t = re.sub(r"\b[A-Z]{2,5}\b", _expand_en_acronym, t)

    t = t.replace("&", " and ").replace("%", " percent ").replace("₹", " rupees ").replace("$", " dollars ")
    t = re.sub(r"\bdr\.", "doctor", t, flags=re.IGNORECASE)
    t = re.sub(r"\bmr\.", "mister", t, flags=re.IGNORECASE)
    t = re.sub(r"\bmrs\.", "missus", t, flags=re.IGNORECASE)
    t = re.sub(
        r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)",
        lambda m: f"{_en_int_to_words(int(m.group(1)))} {_en_int_to_words(int(m.group(2))) if int(m.group(2)) > 0 else 'o clock'}",
        t,
    )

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

                default_voice, default_tier, _, _ = self._resolve_voice_and_tier(None, None)
                if self._resolve_onnx_path("ta", default_voice, default_tier) is None:
                    default_tier = "studio"

                # Preload Tamil + Indian English sessions for instant bilingual switching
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

    @staticmethod
    def _preprocess_tamil_tanglish(text: str, *, phone_lang: str = "en") -> str:
        """Prepare Tamil & casual Tanglish text with English numbers, Tamil sandhi fusion & crisp English phonetics."""
        if not text:
            return ""
        s = html.unescape(unicodedata.normalize("NFC", text)).strip()
        s = _EN_INVISIBLE_RE.sub("", s)
        s = _EN_EMOJI_RE.sub(" ", s)

        # 0. Scrub any accidental Devanagari / non-Tamil Indic characters before normalization
        for hi, en in (("डायरेक्टरी", "directory"), ("फ़ोल्डर", "folder"), ("फोल्डर", "folder"), ("सिस्टम", "system"), ("कमांड", "command")):
            if hi in s:
                s = s.replace(hi, en)
        s = re.sub(r"[\u0900-\u097F\u0980-\u0B7F\u0C00-\u0D7F]+", " ", s)
        # Expand brand/tool tokens containing digits like 'n8n' before number expansion turns 8 into 'eight'
        s = re.sub(r"\bn8n\b", "என் எய்ட் என்", s, flags=re.IGNORECASE)
        # Clean home tilde paths ('~/demo' -> 'home demo'), emails ('a@b.com' -> 'a அட் b டாட் com') & filenames ('ragul.txt' -> 'ragul டாட் txt')
        s = re.sub(r"~/", "home ", s)
        s = re.sub(r"([A-Za-z0-9._%+-])@([A-Za-z0-9-])", r"\1 அட் \2", s)
        s = re.sub(r"\b([A-Za-z][A-Za-z0-9_-]{1,24})\.([A-Za-z]{2,4})\b", r"\1 டாட் \2", s)
        # Convert label colons ('Subject: ...', 'Body: ...', 'To: ...') into calm breath commas (preserving clock times like 10:30)
        s = re.sub(r"([A-Za-z\u0B80-\u0BFF])\s*:\s+", r"\1, ", s)

        # 1. Expand common honorifics/titles & person initials ('Dr. S. Kumar', 'V. பானு', 'V.Banu')
        s = re.sub(r"\bdr\.?\s+", "டாக்டர் ", s, flags=re.IGNORECASE)
        s = re.sub(r"\bmr\.?\s+", "மிஸ்டர் ", s, flags=re.IGNORECASE)
        s = re.sub(r"\bmrs\.?\s+", "மிஸஸ் ", s, flags=re.IGNORECASE)
        s = re.sub(r"\bms\.?\s+", "மிஸ் ", s, flags=re.IGNORECASE)
        s = expand_initials_for_tamil_tts(s)

        # 2. Expand symbols cleanly (including '/' and parentheses around medical departments for calm breath pauses)
        s = s.replace("&", " அண்ட் ").replace("—", ", ").replace("–", ", ")
        s = re.sub(r"\s*/\s*", ", ", s)
        s = re.sub(r"\(\s*", ", ", s)
        s = re.sub(r"\s*\)", ", ", s)

        # 3. Expand ALL numbers into Ninada-calibrated English speech (phones, ages, dates, times, decimals, %)
        #    while preserving hyphen-attached Tamil suffixes ('December 15-ல', '8 AM-ல', '10:30 AM-க்கு')
        s = expand_numbers_to_english_for_ninada(s, phone_lang=phone_lang)
        s = re.sub(r"\s+-([\u0B80-\u0BFF]+)", r"-\1", s)
        s = re.sub(r"\s*\|\s*", ", ", s)

        # 4. Morphologically fuse EVERY '<EnglishOrTamilStem>-<TamilSuffix>' using Tamil sandhi (புணர்ச்சி)
        #    so 'update-க்கு' -> 'அப்டேட்டுக்கு', 'available-ஆ' -> 'அவைலபிளா', 'OK-ங்க' -> 'ஓகேங்க',
        #    'date-ல' -> 'டேட்ல', 'slow-ஆ' -> 'ஸ்லோவா', 'ராகுல்-க்கு' -> 'ராகுலுக்கு'
        def _fuse_hyphen_suffix(match: re.Match[str]) -> str:
            raw_stem = match.group(1)
            ta_suffix = match.group(2)
            stem_ta = (
                _transliterate_en_token_for_ninada(raw_stem)
                if re.fullmatch(r"[A-Za-z]+", raw_stem)
                else raw_stem
            )
            return fuse_tamil_sandhi(stem_ta, ta_suffix)

        s = _HYPHEN_TAMIL_SUFFIX_RE.sub(_fuse_hyphen_suffix, s)

        # 5. Transliterate remaining standalone English words cleanly using curated lexicon + phonetic fallback
        s = _EN_WORD_RE.sub(lambda m: _transliterate_en_token_for_ninada(m.group(1)), s)

        # 6. Anti-slur spacing for Ninada consonant & numeric transitions:
        #    - 'டிஜிட் ஃபோன்' -> 'டிஜிட், ஃபோன்'
        #    - 'நம்பர் <digits>' -> 'நம்பர், <digits>' so phone numbers start calmly after a brief breath
        s = re.sub(r"(டிஜிட்)\s+(ஃபோன்|போன்)", r"\1, \2", s)
        s = re.sub(
            r"(நம்பர்)\s+(ஜீரோ|ஒன்|டூ|த்ரீ|ஃபோர்|ஃபைவ்|சிக்ஸ்|செவன்|எய்ட்|நைன்|பிளஸ்|ஏழு|ஒன்பது|எட்டு|ஆறு)",
            r"\1, \2",
            s,
        )

        # Clean stray whitespace/commas
        s = re.sub(r"\s*,\s*", ", ", s)
        s = re.sub(r"(?:,\s*){2,}", ", ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def normalize_clause(self, text: str, *, lang: Optional[str] = None, phone_lang: str = "en") -> str:
        """Prepare Tamil, Tanglish, or pure-English text for Ninada v5.1.2 character tokenizer."""
        if not text:
            return ""
        use_lang = lang or self._detect_clause_lang(text)
        if use_lang == "en":
            s = _normalize_english_clause(text)
            s = re.sub(r"[^A-Za-z0-9.,!?;:'\- ]+", " ", s)
            s = re.sub(r"\s+", " ", s).strip()
            return s if re.search(r"[A-Za-z]", s) else ""

        s = self._preprocess_tamil_tanglish(text, phone_lang=phone_lang)
        # Preserve terminal question/exclamation intonation for Ninada Tamil VITS (vocabs.json supports '.,!?; ')
        trailing_punct = ""
        m_end = re.search(r"([?!])\s*$", s)
        if m_end:
            trailing_punct = m_end.group(1)
        # Ninada Tamil vocab mapping (preserve natural commas & Tamil Unicode incl. Aytham `ஃ`)
        s = s.replace("\u0bd0", "ஓம்").replace("\u0bb6", "ஸ")
        s = re.sub(r"[?!।…]+", " ", s)
        s = re.sub(r"[.;:|—–()\[\]{}\"'“”‘’/\\\-]+", " ", s)
        s = "".join(ch for ch in s if ("\u0B80" <= ch <= "\u0BFF") or ch in (" ", ","))
        s = re.sub(r"\s*,\s*", ", ", s)
        s = re.sub(r"(?:,\s*){2,}", ", ", s)
        s = re.sub(r"\s+", " ", s).strip(" ,")
        if not re.search(r"[\u0B80-\u0BFF]", s):
            return ""
        if trailing_punct:
            return f"{s}{trailing_punct}"
        return s

    @staticmethod
    def _is_substantive_english_line(line: str) -> bool:
        """Return True when a standalone line is a full English phrase/subject (not Tamil or a 1-word greeting)."""
        s = (line or "").strip()
        if not s or any("\u0B80" <= ch <= "\u0BFF" for ch in s):
            return False
        en_words = re.findall(r"[A-Za-z][A-Za-z0-9'’-]*", s)
        if not en_words:
            return False
        core = " ".join(w.lower() for w in en_words)
        if core in _SHORT_EN_INTERJECTIONS:
            return False
        latin_chars = sum(1 for ch in s if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
        return len(en_words) >= 2 or latin_chars >= 12

    def _split_tamil_segment(
        self,
        segment: str,
        *,
        max_clause_chars: int,
        phone_lang: str,
        trailing_pause_override: Optional[float] = None,
    ) -> List[Tuple[str, float, str]]:
        expanded = self._preprocess_tamil_tanglish(segment, phone_lang=phone_lang)
        tokens = re.split(r"([.?!।]+|\n+)", expanded)

        raw_segments: List[Tuple[str, float]] = []
        i = 0
        while i < len(tokens):
            seg = tokens[i].strip()
            delim = tokens[i + 1] if i + 1 < len(tokens) else ""
            i += 2
            if not seg:
                continue
            # Keep '?' or '!' attached to the segment so Ninada generates natural rising question pitch
            end_mark = "?" if "?" in delim else ("!" if "!" in delim else "")
            seg_with_mark = f"{seg}{end_mark}" if end_mark else seg
            pause_s = 0.32 if delim else 0.0
            if len(seg_with_mark) <= max_clause_chars:
                raw_segments.append((seg_with_mark, pause_s))
            else:
                sub_clauses = split_into_prosody_clauses(seg_with_mark, max_chars=max_clause_chars)
                for j, (sub, sub_pause) in enumerate(sub_clauses):
                    p = pause_s if j == len(sub_clauses) - 1 else max(0.24, min(sub_pause, 0.28))
                    raw_segments.append((sub, p))

        out: List[Tuple[str, float, str]] = []
        for idx, (seg, pause_s) in enumerate(raw_segments):
            norm = self.normalize_clause(seg, lang="ta", phone_lang=phone_lang)
            if norm:
                p_out = trailing_pause_override if (trailing_pause_override is not None and idx == len(raw_segments) - 1) else pause_s
                out.append((norm, p_out, "ta"))
        return out

    def split_into_tts_clauses(
        self,
        text: str,
        *,
        max_clause_chars: int = 210,
        phone_lang: str = "en",
        force_lang: Optional[str] = None,
    ) -> List[Tuple[str, float, str]]:
        """Split text into `(normalized_clause, pause_after_s, lang)` tuples for smooth Ninada streaming.

        Keeps ALL clauses of Tamil, Tanglish, and mixed Tamil+English utterances (including email subjects,
        drafts, and code-switched replies) in ONE single consistent Tamil voice (`ta_female` / `ta`) so
        the speaker voice NEVER changes mid-reply! Pass `force_lang="ta"` in voice assistant sessions to
        lock every streamed sentence to the Tamil speaker even when an individual sentence is pure English.
        """
        if not text or not text.strip():
            return []

        stripped = text.strip()
        utterance_lang = force_lang if force_lang in ("ta", "en") else self._detect_clause_lang(stripped)

        # If input contains SSML markup, format/strip it cleanly via StreamingTTSPreprocessor for Ninada
        if "<" in stripped and re.search(
            r"</?(?:speak|break|prosody|sub|say-as|phoneme|emphasis|voice|p|s)\b",
            stripped,
            re.IGNORECASE,
        ):
            pp = self.create_streaming_preprocessor(
                force_lang=utterance_lang if utterance_lang in ("ta", "en") else "ta",
                ssml_mode="ninada",
                max_clause_chars=max_clause_chars,
            )
            return [
                (cl.ninada_text, cl.pause_after_s, cl.lang)
                for cl in pp.process_text(stripped)
                if cl.ninada_text
            ]

        if utterance_lang == "en":
            parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", stripped) if p.strip()]
            out_en: List[Tuple[str, float, str]] = []
            for p in parts:
                norm = self.normalize_clause(p, lang="en", phone_lang=phone_lang)
                if norm:
                    out_en.append((norm, 0.20, "en"))
            return out_en

        # Multi-line structured replies (e.g. emails): preserve crisp 0.22s pause after sender intro
        # and calm 0.36s pause after each item while staying 100% in ONE consistent Tamil voice (`ta`)!
        raw_lines = [ln.strip() for ln in re.split(r"\n+", stripped) if ln.strip()]
        normalized: List[Tuple[str, float, str]] = []
        if len(raw_lines) > 1:
            for idx, ln in enumerate(raw_lines):
                next_is_en = (idx + 1 < len(raw_lines)) and self._is_substantive_english_line(raw_lines[idx + 1])
                this_is_en = self._is_substantive_english_line(ln)
                trail_pause = 0.22 if next_is_en else (0.36 if this_is_en else 0.32)
                normalized.extend(
                    self._split_tamil_segment(
                        ln,
                        max_clause_chars=max_clause_chars,
                        phone_lang=phone_lang,
                        trailing_pause_override=trail_pause,
                    )
                )
        else:
            normalized = self._split_tamil_segment(
                stripped,
                max_clause_chars=max_clause_chars,
                phone_lang=phone_lang,
            )

        # Merge an ultra-short standalone Tamil opener (e.g. "வணக்கம்!") with the following Tamil clause using a
        # soft comma pause so VITS speaks the greeting as one fluid, human-sounding phrase.
        if (
            len(normalized) >= 2
            and normalized[0][2] == "ta"
            and normalized[1][2] == "ta"
            and len(normalized[0][0]) <= 14
            and not normalized[0][0].endswith("?")
            and len(normalized[0][0]) + len(normalized[1][0]) + 2 <= max_clause_chars
        ):
            head = normalized[0][0].rstrip("!., ")
            tail, tail_pause, tail_lang = normalized[1]
            normalized = [(f"{head}, {tail}", tail_pause, tail_lang), *normalized[2:]]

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
            # Preserve authentic rising pitch on questions ('?') and warm emphasis on '!' (Ninada TA vocab supports '.,!?; ')
            if t.endswith("?"):
                stem = re.sub(r"[.,!?;\s]+$", "", t).strip()
                t = f"{stem} ?" if stem else t
            elif t.endswith("!"):
                stem = re.sub(r"[.,!?;\s]+$", "", t).strip()
                t = f"{stem} !" if stem else t
            else:
                stem = re.sub(r"[.,!?;\s]+$", "", t).strip()
                t = f"{stem} ." if stem else t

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
        max_pause_s: float = 0.34,
        keep_pause_s: float = 0.20,
        rms_thresh: float = 0.008,
    ) -> np.ndarray:
        """Shorten overly long internal dead-air pauses (>340 ms) into calm ~200 ms human breaths."""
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
            gain = min(4.5, 0.20 / rms)
            w = w * gain

        w = NinadaTTSService._compress_internal_pauses(w, sample_rate)

        thresh = 0.72
        ceiling = 0.92
        abs_w = np.abs(w)
        over = abs_w > thresh
        if np.any(over):
            w = w.copy()
            w[over] = np.sign(w[over]) * (
                thresh + (ceiling - thresh) * np.tanh((abs_w[over] - thresh) / (ceiling - thresh))
            )

        fade_in_len = min(240, w.size // 4)
        fade_out_len = min(320, w.size // 4)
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
        tier = "studio" if (emo_val >= 1 and not self.settings.low_memory_mode) else "mobile"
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
        eff_ls = _effective_clause_length_scale(cleaned_clause, float(length_scale), lang)
        noise = 0.50 if lang == "en" else 0.50
        noise_dp = 0.48 if lang == "en" else 0.50
        scales = np.array([eff_ls, noise, noise_dp], dtype=np.float32)
        wav_out = sess.run(None, {"input_ids": input_ids, "scales": scales})[0]
        return np.asarray(wav_out, dtype=np.float32).reshape(-1)

    def create_streaming_preprocessor(
        self,
        *,
        force_lang: Optional[str] = "ta",
        ssml_mode: SSMLMode = "ninada",
        lexicon_overrides: Optional[Dict[str, str]] = None,
        max_clause_chars: int = 180,
    ) -> StreamingTTSPreprocessor:
        """Create a real-time `StreamingTTSPreprocessor` configured with Ninada's static lexicon."""
        merged_overrides = {**_NINADA_EN_TO_TA, **(lexicon_overrides or {})}
        fl = force_lang if force_lang in ("ta", "en") else None
        return StreamingTTSPreprocessor(
            force_lang=fl,  # type: ignore[arg-type]
            ssml_mode=ssml_mode,
            lexicon_overrides=merged_overrides,
            max_clause_chars=max_clause_chars,
        )

    def synthesize_preprocessed_clause(
        self,
        clause: NinadaTTSClause,
        *,
        speaker_id: Optional[int] = None,
        emotion_id: Optional[int] = None,
        length_scale: Optional[float] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Tuple[np.ndarray, int, float]]:
        """Synthesize a single `NinadaTTSClause`, honoring SSML rate multiplier and pause."""
        if not clause.ninada_text:
            return
        live = reload_env_settings()
        base_ls = float(length_scale) if length_scale is not None else float(live.tts_length_scale)
        eff_ls = max(0.55, min(1.8, base_ls * float(clause.length_scale_multiplier or 1.0)))
        voice, tier, _, _ = self._resolve_voice_and_tier(speaker_id, emotion_id)

        with self._lock:
            if not self.is_loaded:
                self.load(download_if_missing=True)
            if cancel_check is not None and cancel_check():
                return
            t0 = time.perf_counter()
            raw_wav = self._synthesize_single_clause(
                clause.ninada_text,
                lang=clause.lang,
                voice=voice,
                tier=tier,
                length_scale=eff_ls,
            )
            if raw_wav.size < 64:
                return
            polished = self._polish_waveform(raw_wav, self._sample_rate)
            if clause.pause_after_s > 0:
                polished = np.concatenate(
                    [polished, np.zeros(int(self._sample_rate * clause.pause_after_s), dtype=np.float32)]
                )
            gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            slice_samples = int(self._sample_rate * 0.48)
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

    def synthesize_waveform_stream(
        self,
        text: str,
        *,
        chunk_frames: int = 6,
        first_chunk_frames: int = 10,
        speaker_id: Optional[int] = None,
        emotion_id: Optional[int] = None,
        length_scale: Optional[float] = None,
        phone_lang: str = "en",
        force_lang: Optional[str] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Tuple[np.ndarray, int, float]]:
        """Stream 24 kHz float32 audio slices clause-by-clause using Ninada v5.1.2 ONNX."""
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

            clauses = self.split_into_tts_clauses(
                text.strip(),
                max_clause_chars=210,
                phone_lang=phone_lang,
                force_lang=force_lang,
            )
            if not clauses:
                raise TTSServiceError("Input text contains no synthesizable characters after normalization.")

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
                elif idx == len(clauses) - 1:
                    # Gentle trailing breath pad so the final syllable never sounds cut off or rushed
                    polished = np.concatenate(
                        [polished, np.zeros(int(self._sample_rate * 0.12), dtype=np.float32)]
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
        phone_lang: str = "en",
        force_lang: Optional[str] = None,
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
                stripped_input,
                max_clause_chars=210,
                phone_lang=phone_lang,
                force_lang=force_lang,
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
        phone_lang: str = "en",
        force_lang: Optional[str] = None,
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
            force_lang=force_lang,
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
IndicTinyTamilTTSService = NinadaTTSService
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
