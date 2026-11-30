"""Tamil Unicode text normalizer & syllable-aware phonetic transliterator for naklitechie/mms-tts-ta-ONNX.

CRITICAL MODEL FINDINGS (from inspected vocab.json & tokenizer_config.json):
- is_uroman = false (native Tamil Unicode input)
- add_blank = true (pad/blank token ID 0 is interleaved between every character)
- vocab_size = 58 (IDs 0..57); ID 0 maps to '3' (pad/blank) and '8' is absent from vocab!
- Any out-of-vocabulary character maps to <unk>=58 which exceeds embedding table bounds.

This module:
1. Preserves valid Tamil Unicode characters (NFC normalized).
2. Expands Arabic/Tamil numbers, times, dates, and percentages into spoken Tamil words.
3. Converts any stray English or Tanglish words into proper Tamil script using a curated
   dictionary + syllable-aware consonant+vowel-sign (உயிர்மெய்) transliterator so English
   letters never sound garbled.
4. Splits text into natural prosody clauses (sentences + comma clauses) so VITS gets
   realistic breath pauses and smooth intonation.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Set, Tuple

_ONES = {
    0: "பூஜ்யம்",
    1: "ஒன்று",
    2: "இரண்டு",
    3: "மூன்று",
    4: "நான்கு",
    5: "ஐந்து",
    6: "ஆறு",
    7: "ஏழு",
    8: "எட்டு",
    9: "ஒன்பது",
    10: "பத்து",
    11: "பதினொன்று",
    12: "பன்னிரண்டு",
    13: "பதிமூன்று",
    14: "பதினான்கு",
    15: "பதினைந்து",
    16: "பதினாறு",
    17: "பதினேழு",
    18: "பதினெட்டு",
    19: "பத்தொன்பது",
}

_ENGLISH_DIGITS_TAMIL = {
    "0": "ஜீரோ",
    "1": "ஒன்",
    "2": "டூ",
    "3": "த்ரீ",
    "4": "போர்",
    "5": "பைவ்",
    "6": "சிக்ஸ்",
    "7": "செவன்",
    "8": "எய்ட்",
    "9": "நைன்",
}

_TENS = {
    20: "இருபது",
    30: "முப்பது",
    40: "நாற்பது",
    50: "ஐம்பது",
    60: "அறுபது",
    70: "எழுபது",
    80: "எண்பது",
    90: "தொண்ணூறு",
}

_TENS_COMBINE = {
    20: "இருபத்தி",
    30: "முப்பத்தி",
    40: "நாற்பத்தி",
    50: "ஐம்பத்தி",
    60: "அறுபத்தி",
    70: "எழுபத்தி",
    80: "எண்பத்தி",
    90: "தொண்ணூற்றி",
}

_HUNDREDS = {
    1: "நூறு",
    2: "இருநூறு",
    3: "முன்னூறு",
    4: "நானூறு",
    5: "ஐநூறு",
    6: "அறுநூறு",
    7: "எழுநூறு",
    8: "எண்ணூறு",
    9: "தொள்ளாயிரம்",
}

_HUNDREDS_COMBINE = {
    1: "நூற்றி",
    2: "இருநூற்றி",
    3: "முன்னூற்றி",
    4: "நானூற்றி",
    5: "ஐநூற்றி",
    6: "அறுநூற்றி",
    7: "எழுநூற்றி",
    8: "எண்ணூற்றி",
    9: "தொள்ளாயிரத்தி",
}

# Curated natural Tamil phonetic renderings for common English / tech / Tanglish words
_LOANWORD_DICT: Dict[str, str] = {
    # Common Tanglish words
    "vanakkam": "வணக்கம்",
    "nandri": "நன்றி",
    "eppadi": "எப்படி",
    "irukinga": "இருக்கீங்க",
    "irukkinga": "இருக்கீங்க",
    "nalla": "நல்லா",
    "romba": "ரொம்ப",
    "inniku": "இன்னைக்கு",
    "innaiku": "இன்னைக்கு",
    "naalaiku": "நாளைக்கு",
    "sollu": "சொல்லு",
    "sollunga": "சொல்லுங்க",
    "vaanga": "வாங்க",
    "poitu": "போயிட்டு",
    "seri": "சரி",
    "sari": "சரி",
    "illa": "இல்ல",
    "aama": "ஆமா",
    "anna": "அண்ணா",
    "akka": "அக்கா",
    "thambi": "தம்பி",
    "thangachi": "தங்கச்சி",
    "chennai": "சென்னை",
    "madurai": "மதுரை",
    "coimbatore": "கோயம்புத்தூர்",
    "tamil": "தமிழ்",
    "tamilnadu": "தமிழ்நாடு",
    # Common English / tech loanwords spoken naturally in Tamil
    "ai": "ஏ ஐ",
    "cpu": "சி பி யூ",
    "gpu": "ஜி பி யூ",
    "ram": "ராம்",
    "gb": "ஜி பி",
    "mb": "எம் பி",
    "wifi": "வைபை",
    "wi-fi": "வைபை",
    "router": "ரவுட்டர்",
    "modem": "மோடம்",
    "restart": "ரீஸ்டார்ட்",
    "reset": "ரீசெட்",
    "network": "நெட்வொர்க்",
    "internet": "இன்டர்நெட்",
    "online": "ஆன்லைன்",
    "offline": "ஆப்லைன்",
    "computer": "கம்ப்யூட்டர்",
    "laptop": "லேப்டாப்",
    "desktop": "டெஸ்க்டாப்",
    "phone": "போன்",
    "smartphone": "ஸ்மார்ட்போன்",
    "mobile": "மொபைல்",
    "tablet": "டேப்லெட்",
    "screen": "ஸ்கிரீன்",
    "battery": "பேட்டரி",
    "charger": "சார்ஜர்",
    "camera": "கேமரா",
    "speaker": "ஸ்பீக்கர்",
    "email": "இமெயில்",
    "message": "மெசேஜ்",
    "whatsapp": "வாட்ஸ்அப்",
    "youtube": "யூடியூப்",
    "google": "கூகுள்",
    "gemma": "ஜெம்மா",
    "python": "பைதான்",
    "linux": "லினக்ஸ்",
    "windows": "விண்டோஸ்",
    "android": "ஆண்ட்ராய்டு",
    "iphone": "ஐபோன்",
    "chrome": "குரோம்",
    "browser": "பிரவுசர்",
    "website": "வெப்சைட்",
    "software": "சாப்ட்வேர்",
    "hardware": "ஹார்ட்வேர்",
    "update": "அப்டேட்",
    "download": "டவுன்லோட்",
    "upload": "அப்லோட்",
    "settings": "செட்டிங்ஸ்",
    "password": "பாஸ்வேர்ட்",
    "system": "சிஸ்டம்",
    "server": "சர்வர்",
    "local": "லோக்கல்",
    "model": "மாடல்",
    "language": "லாங்குவேஜ்",
    "assistant": "அசிஸ்டன்ட்",
    "voice": "வாய்ஸ்",
    "mic": "மைக்",
    "microphone": "மைக்ரோபோன்",
    "audio": "ஆடியோ",
    "video": "வீடியோ",
    "music": "மியூசிக்",
    "movie": "மூவி",
    "cricket": "கிரிக்கெட்",
    "app": "ஆப்",
    "hello": "ஹலோ",
    "hi": "ஹாய்",
    "bye": "பாய்",
    "ok": "ஓகே",
    "okay": "ஓகே",
    "yes": "யெஸ்",
    "no": "நோ",
    "thanks": "தாங்க்ஸ்",
    "thank": "தாங்க்",
    "welcome": "வெல்கம்",
    "sorry": "சாரி",
    "please": "ப்ளீஸ்",
    "problem": "பிராப்ளம்",
    "solution": "சொல்யூஷன்",
    "help": "ஹெல்ப்",
    "tip": "டிப்",
    "tips": "டிப்ஸ்",
    "idea": "ஐடியா",
    "plan": "பிளான்",
    "reminder": "ரிமைண்டர்",
    "alarm": "அலாரம்",
    "time": "டைம்",
    "date": "டேட்",
    "today": "டுடே",
    "tomorrow": "டுமாரோ",
    "weather": "வெதர்",
    "summer": "சம்மர்",
    "water": "வாட்டர்",
    "juice": "ஜூஸ்",
    "english": "இங்கிலீஷ்",
    "coffee": "காபி",
    "tea": "டீ",
    "hotel": "ஹோட்டல்",
    "bus": "பஸ்",
    "train": "டிரெயின்",
    "car": "கார்",
    "bike": "பைக்",
    "flight": "பிளைட்",
    "ticket": "டிக்கெட்",
    "office": "ஆபீஸ்",
    "meeting": "மீட்டிங்",
    "work": "வொர்க்",
    "school": "ஸ்கூல்",
    "college": "காலேஜ்",
    "exam": "எக்ஸாம்",
    "class": "கிளாஸ்",
    "hospital": "ஹாஸ்பிடல்",
    "doctor": "டாக்டர்",
    "appointment": "அப்பாயிண்ட்மென்ட்",
    "booking": "புக்கிங்",
    "book": "புக்",
    "confirm": "கன்பார்ம்",
    "confirmed": "கன்பார்ம்",
    "correct": "கரெக்ட்",
    "verify": "வெரிபை",
    "details": "டீடெயில்ஸ்",
    "patient": "பேஷண்ட்",
    "checkup": "செக்கப்",
    "emergency": "எமர்ஜென்சி",
    "ambulance": "ஆம்புலன்ஸ்",
    "fever": "பீவர்",
    "headache": "ஹெடேக்",
    "cold": "கோல்ட்",
    "cough": "காப்",
    "pain": "பெயின்",
    "stomach": "ஸ்டமக்",
    "medicine": "மெடிசின்",
    "health": "ஹெல்த்",
    "number": "நம்பர்",
    "contact": "காண்டாக்ட்",
    "zero": "ஜீரோ",
    "one": "ஒன்",
    "two": "டூ",
    "three": "த்ரீ",
    "four": "போர்",
    "five": "பைவ்",
    "six": "சிக்ஸ்",
    "seven": "செவன்",
    "eight": "எய்ட்",
    "nine": "நைன்",
    "morning": "மார்னிங்",
    "afternoon": "ஆப்டர்நூன்",
    "evening": "ஈவினிங்",
    "night": "நைட்",
    "good": "குட்",
    "best": "பெஸ்ட்",
    "simple": "சிம்பிள்",
    "fast": "பாஸ்ட்",
    "slow": "ஸ்லோ",
    "hot": "ஹாட்",
    "cool": "கூல்",
    "am": "ஏ எம்",
    "pm": "பி எம்",
}

# Syllable-aware Tamil phonetic tables (உயிர் / மெய் / உயிர்மெய்)
_VOWELS_INDEP: List[Tuple[str, str]] = [
    ("aa", "ஆ"), ("ee", "ஈ"), ("oo", "ஊ"), ("ai", "ஐ"), ("au", "ஔ"), ("ou", "ஔ"),
    ("a", "அ"), ("i", "இ"), ("u", "உ"), ("e", "எ"), ("o", "ஒ"),
]

_VOWEL_SIGNS: List[Tuple[str, str]] = [
    ("aa", "ா"), ("ee", "ீ"), ("oo", "ூ"), ("ai", "ை"), ("au", "ௌ"), ("ou", "ௌ"),
    ("a", ""), ("i", "ி"), ("u", "ு"), ("e", "ெ"), ("o", "ொ"),
]

_CONSONANTS: List[Tuple[str, str]] = [
    ("ng", "ங"), ("nj", "ஞ"), ("ny", "ஞ"), ("sh", "ஷ"), ("ch", "ச"),
    ("th", "த"), ("dh", "த"), ("kh", "க"), ("gh", "க"), ("ph", "ப"),
    ("bh", "ப"), ("zh", "ழ"), ("ck", "க"),
    ("k", "க"), ("c", "க"), ("g", "க"), ("q", "க"),
    ("s", "ச"), ("z", "ஸ"), ("j", "ஜ"),
    ("t", "ட"), ("d", "ட"), ("n", "ன"),
    ("p", "ப"), ("b", "ப"), ("f", "ப"),
    ("m", "ம"), ("y", "ய"), ("r", "ர"),
    ("l", "ல"), ("v", "வ"), ("w", "வ"), ("h", "ஹ"),
]

SUPPORTED_TAMIL_CHARS: Set[str] = set(
    " 'அஆஇஈஉஊஎஏஐஒஓகஙசஜஞடணதநனபமயரறலளழவஷஸஹாிீுூெேைொோௌ்"
)


def number_to_tamil(n: int) -> str:
    if n < 0:
        return "மைனஸ் " + number_to_tamil(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens = (n // 10) * 10
        rem = n % 10
        return _TENS[tens] if rem == 0 else f"{_TENS_COMBINE[tens]} {_ONES[rem]}"
    if n < 1000:
        h = n // 100
        rem = n % 100
        return _HUNDREDS[h] if rem == 0 else f"{_HUNDREDS_COMBINE[h]} {number_to_tamil(rem)}"
    if n < 100000:
        th = n // 1000
        rem = n % 1000
        if th == 1 and rem == 0:
            return "ஆயிரம்"
        if th == 1:
            return f"ஆயிரத்தி {number_to_tamil(rem)}"
        if rem == 0:
            return f"{number_to_tamil(th)} ஆயிரம்"
        return f"{number_to_tamil(th)} ஆயிரத்தி {number_to_tamil(rem)}"
    return " ".join(_ONES[int(d)] for d in str(n))


def transliterate_latin_word(word: str) -> str:
    """Convert any stray English/Tanglish token into syllable-correct Tamil script."""
    low = word.lower().strip("-")
    if not low:
        return ""
    if low in _LOANWORD_DICT:
        return _LOANWORD_DICT[low]

    # Simple English spelling cleanups before syllable parsing
    if low.endswith("tion"):
        low = low[:-4] + "shan"
    elif low.endswith("ing"):
        low = low[:-3] + "ing"

    out: List[str] = []
    i = 0
    n = len(low)
    while i < n:
        if low[i] == "x":
            out.append("க்ஸ்")
            i += 1
            continue

        # Try matching consonant + optional following vowel sign (உயிர்மெய்)
        cons_match = None
        for pat, ta_c in _CONSONANTS:
            if low.startswith(pat, i):
                cons_match = (pat, ta_c)
                break

        if cons_match is not None:
            pat, ta_c = cons_match
            # Use ந at word start for 'n'
            if pat == "n" and i == 0:
                ta_c = "ந"
            i += len(pat)
            # Collapse doubled consonants (e.g. 'tt', 'll', 'pp') cleanly with pulli
            if i < n and len(pat) == 1 and low[i] == pat:
                out.append(ta_c + "்")
                continue

            # Check if followed by a vowel
            vowel_match = None
            for vpat, vsign in _VOWEL_SIGNS:
                if low.startswith(vpat, i):
                    vowel_match = (vpat, vsign)
                    break

            if vowel_match is not None:
                vpat, vsign = vowel_match
                # Drop silent trailing 'e' on longer English words (e.g., "make", "time")
                if vpat == "e" and i + 1 == n and n > 3:
                    out.append(ta_c + "்")
                    i += 1
                else:
                    out.append(ta_c + vsign)
                    i += len(vpat)
            else:
                out.append(ta_c + "்")
            continue

        # Try matching independent vowel (உயிர்)
        v_indep = None
        for vpat, ta_v in _VOWELS_INDEP:
            if low.startswith(vpat, i):
                v_indep = (vpat, ta_v)
                break
        if v_indep is not None:
            out.append(v_indep[1])
            i += len(v_indep[0])
            continue

        i += 1

    return "".join(out)


def _replace_number_match(match: re.Match[str]) -> str:
    token = match.group(0)
    if "." in token:
        parts = token.split(".", 1)
        left = number_to_tamil(int(parts[0])) if parts[0].isdigit() else ""
        right = " ".join(_ONES[int(d)] for d in parts[1] if d.isdigit())
        return f"{left} புள்ளி {right}".strip()
    if token.isdigit():
        val = int(token)
        # Phone-length digit strings (7+ digits) pronounce naturally in English-style Tanglish digits
        # with a natural breath comma after the first 5 digits for 10-digit Indian mobile numbers.
        if len(token) >= 7:
            spoken = [_ENGLISH_DIGITS_TAMIL[d] for d in token]
            if len(spoken) == 10:
                return f"{' '.join(spoken[:5])}, {' '.join(spoken[5:])}"
            return " ".join(spoken)
        if (len(token) > 1 and token.startswith("0")) or len(token) > 5:
            return " ".join(_ONES[int(d)] for d in token)
        return number_to_tamil(val)
    return token


def _replace_latin_match(match: re.Match[str]) -> str:
    return transliterate_latin_word(match.group(0))


def normalize_tamil_for_mms_tts(text: str, allowed_chars: Set[str] | None = None) -> str:
    """Normalize Tamil/Tanglish/mixed text strictly into naklitechie/mms-tts-ta-ONNX vocab."""
    if not text:
        return ""

    s = unicodedata.normalize("NFC", text)
    s = s.replace("ஃப", "ப").replace("ஃஜ", "ஜ").replace("ஃ", "ஹ")
    s = s.replace("ஶ்ரீ", "ஸ்ரீ").replace("ஶ", "ஷ")

    s = re.sub(r"(\d+)\s*%", lambda m: f"{number_to_tamil(int(m.group(1)))} சதவீதம்", s)
    s = re.sub(
        r"\b(\d{1,2}):(\d{2})\b",
        lambda m: f"{number_to_tamil(int(m.group(1)))} மணி {number_to_tamil(int(m.group(2)))} நிமிடம்",
        s,
    )
    s = re.sub(r"\b\d+(?:\.\d+)?\b", _replace_number_match, s)
    s = re.sub(r"[A-Za-z]+(?:-[A-Za-z]+)*", _replace_latin_match, s)
    s = re.sub(r"[.,!?;:()\[\]{}\"'“”‘’/\\|—–\-…।]+", " ", s)

    vocab_chars = allowed_chars if allowed_chars is not None else SUPPORTED_TAMIL_CHARS
    filtered = "".join(ch for ch in s if ch in vocab_chars)
    return re.sub(r"\s+", " ", filtered).strip()


def split_into_prosody_clauses(text: str, max_chars: int = 180) -> List[Tuple[str, float]]:
    """Split Tamil text into natural speech sentences paired with trailing pause duration (seconds).

    Preserves internal commas and terminal punctuation (. ! ?) inside each sentence so VITS Rasa-13
    natively produces breathing pauses at commas and authentic rising/falling pitch contours.

    Returns list of (clause_text, pause_after_s):
      - Statement endings (. । newline) -> 0.38s natural breath pause
      - Question / exclamation endings (? !) -> 0.36s natural pause
      - Long-sentence comma splits (> max_chars) -> 0.22s breath pause
    """
    if not text or not text.strip():
        return []

    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+|\n+", text.strip()) if s.strip()]
    clauses: List[Tuple[str, float]] = []

    for sent in raw_sentences:
        sent_pause = 0.36 if sent.endswith(("?", "!")) else 0.38

        if len(sent) <= max_chars:
            clauses.append((sent, sent_pause))
            continue

        # Only split inside a single sentence when it exceeds max_chars; preserve commas when merging
        if "," in sent or ";" in sent:
            parts = [p.strip() for p in re.split(r"[,;]+", sent) if p.strip()]
            merged: List[str] = []
            for p in parts:
                if merged and len(merged[-1]) + len(p) + 2 <= max_chars:
                    merged[-1] = f"{merged[-1]}, {p}"
                else:
                    merged.append(p)
            for idx, part in enumerate(merged):
                pause = sent_pause if idx == len(merged) - 1 else 0.22
                if len(part) <= max_chars:
                    clauses.append((part, pause))
                else:
                    words = part.split()
                    buf = ""
                    for w in words:
                        if len(buf) + len(w) + 1 <= max_chars:
                            buf = f"{buf} {w}".strip()
                        else:
                            if buf:
                                clauses.append((buf, 0.16))
                            buf = w
                    if buf:
                        clauses.append((buf, pause))
        else:
            words = sent.split()
            buf = ""
            for w in words:
                if len(buf) + len(w) + 1 <= max_chars:
                    buf = f"{buf} {w}".strip()
                else:
                    if buf:
                        clauses.append((buf, 0.16))
                    buf = w
            if buf:
                clauses.append((buf, sent_pause))

    return clauses


def split_into_tts_chunks(text: str, max_chars: int = 160) -> List[str]:
    return [c for c, _ in split_into_prosody_clauses(text, max_chars=max_chars)]


_STREAM_SENTENCE_SPLIT_RE = re.compile(r"([.!?।]+\s+|\n+)")
_STREAM_CLAUSE_SPLIT_RE = re.compile(r"([,;]+\s+)")
_STREAM_WORD_RE = re.compile(r"\S+")


def extract_ready_streaming_phrases(
    buffer: str,
    *,
    is_first: bool = False,
    first_chunk_words: int = 3,
    next_chunk_words: int = 6,
    max_clause_chars: int = 80,
) -> Tuple[List[str], str]:
    """Pop real-time spoken Tamil phrases from a streaming LLM text buffer.

    - For the very first chunk (`is_first=True`), flushes as soon as 2–3 complete words
      (or early punctuation) are generated so TTS begins almost immediately.
    - For subsequent chunks, prefers natural punctuation boundaries (., ?, !, ,) and
      flushes every ~6 complete words if no punctuation arrives, never splitting a word mid-syllable.
    """
    ready: List[str] = []
    remaining = buffer
    first_pending = is_first

    while remaining:
        m_sent = _STREAM_SENTENCE_SPLIT_RE.search(remaining)
        if m_sent:
            candidate = remaining[: m_sent.end()].strip()
            rest = remaining[m_sent.end() :]
            if candidate and _STREAM_WORD_RE.search(candidate):
                ready.append(candidate)
                remaining = rest
                first_pending = False
                continue

        m_clause = _STREAM_CLAUSE_SPLIT_RE.search(remaining)
        if m_clause:
            candidate = remaining[: m_clause.end()].strip()
            if len(_STREAM_WORD_RE.findall(candidate)) >= 2:
                ready.append(candidate)
                remaining = remaining[m_clause.end() :]
                first_pending = False
                continue

        word_matches = list(_STREAM_WORD_RE.finditer(remaining))
        ends_with_space = remaining[-1].isspace()
        complete_count = len(word_matches) if ends_with_space else max(0, len(word_matches) - 1)
        target_words = first_chunk_words if first_pending else next_chunk_words

        if complete_count >= target_words:
            split_end = word_matches[target_words - 1].end()
            candidate = remaining[:split_end].strip()
            if candidate:
                ready.append(candidate)
                remaining = remaining[split_end:].lstrip()
                first_pending = False
                continue

        if len(remaining) >= max_clause_chars and complete_count >= 2:
            split_end = word_matches[complete_count - 1].end()
            candidate = remaining[:split_end].strip()
            if candidate:
                ready.append(candidate)
                remaining = remaining[split_end:].lstrip()
                first_pending = False
                continue

        break

    return ready, remaining
