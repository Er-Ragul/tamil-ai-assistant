"""Wake-word detection, standby command recognition, and respectful colloquial wake replies.

Detects when the user calls the assistant by name/nickname in English, Tanglish,
or Tamil Unicode (including Parakeet-Tamil-Kili STT phonetic variants observed in live logs):
  - "hey hiranyakashipu", "hi hiranyakashipu", "hiranyakashipu ready ya"
  - "kashipu", "hi kashipu", "hey kashipu", "kashipu ready ah"
  - "ஹே ஹிரண்யகசிபு", "ஹாய் கசிபு", "கசிபு ரெடியா", "கிருநீ கசிபோ", "கசிபோ"
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class WakeWordMatch:
    matched: bool
    matched_phrase: str = ""
    is_ready_check: bool = False
    remaining_text: str = ""


# Leading filler / greeting words often spoken before calling the AI's name
# Note: Use explicit Tamil/ASCII boundary instead of `\b` because Tamil pulli (`்`) is category Mn.
_LEAD_GREET = (
    r"(?:(?:ஆஹ்|அஹ்|ஹம்|உம்|ஹே|ஹேய்|ஹாய்|ஹலோ|ஏய்|டேய்|டே|ஐ|ஓகே|சரி|சரிங்க|"
    r"ah+|uh+|um+|hmm+|hey+|hi+|hello+|yo+|ok(?:ay)?|oi|dey|dai|bro|machan)"
    r"(?![A-Za-z0-9\u0B80-\u0BFF])[\s,!.?-]*)*"
)

# Core AI name / nickname variants (English, Tanglish, Tamil Unicode, & observed Parakeet STT slips)
# Always match complete Tamil consonant+pulli+vowel-sign clusters so no dangling combining marks remain!
_KASHIPU_TA = r"(?:க|கா)(?:சி|ஷி|ஸி)(?:ப்|ம்)?(?:பூ|போ|பு|பா|ப|மோ|மு|வு)"
_HIRANYA_TA = r"(?:ஹிரண்ய|இரண்ய|ஹிரன்ய|இரன்ய|கிரண்ய|கிருநீ|கிருணி|திருநிய|இறைய)"

_AI_NAME_CORE = (
    r"(?:"
    r"h?irany?a[\s\-]*k[aeo]sh?i[pbv][uo]?|"
    r"h?irany?a(?:n|m)?|"
    r"k[aeo]sh?i[pbv][uo]|k[aeo]sh?ip|"
    r"(?:ஹே\s*)?கரன்\s*இயக்க\s*சி(?:பூ|பு|போ)|"
    r"ஐக்?" + _KASHIPU_TA + r"|"
    + _HIRANYA_TA + r"[\s\-]*" + _KASHIPU_TA + r"|"
    + _HIRANYA_TA + r"|"
    + _KASHIPU_TA
    + r")"
)

# Optional polite/respectful or vocative suffix attached to the name (e.g. "கசிபுங்க", "kashipu-nga")
_NAME_SUFFIX = r"(?:[\s\-]*(?:ங்க|nga|ji|sir|bro))?"

# Readiness / attention check phrases that often follow the wake name
_READY_CHECK_RE = re.compile(
    r"^\s*(?:"
    r"ready[\s\-]*(?:ya+|ah+|aa+|a+|தானா|ஆ|யா)?|"
    r"are\s+you\s+(?:ready|there|listening|awake|up)|"
    r"you\s+(?:ready|there|listening|awake)|"
    r"wake[\s\-]*up|wakeup|listen(?:ing)?|"
    r"ரெடி[\s\-]*(?:யா|ஆ|தானா|யா\s*இருக்கியா)?|"
    r"இருக்கியா|இருக்கீங்களா|கேட்குதா|கேக்குதா|எழுந்திரு|முழிச்சுக்கோ|வேக்[\s\-]*அப்"
    r")[\s?!.,]*$",
    re.IGNORECASE,
)

# Trailing filler-only words (if nothing else remains after wake word -> pure wake call)
_FILLER_ONLY_RE = re.compile(
    r"^[\s,.;:?!\-]*(?:ஆஹ்|அஹ்|ஹம்|உம்|சொல்லு|சொல்லுங்க|கேளு|கேளுங்க|please|pls|bro|da|pa|nga)?[\s,.;:?!\-]*$",
    re.IGNORECASE,
)

# Pattern matching wake phrase at the START of an utterance (allowing greeting prefix + name + optional trailing text)
_WAKE_START_RE = re.compile(
    rf"^\s*{_LEAD_GREET}(?P<name>{_AI_NAME_CORE}{_NAME_SUFFIX})(?P<sep>[\s,.;:?!\-]*)(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)

# Pattern matching wake phrase ANYWHERE in a short/medium utterance (e.g., "ready ya kashipu?", "time enna kashipu")
_WAKE_ANYWHERE_RE = re.compile(
    rf"(?P<before>.*?)(?<![A-Za-z\u0B80-\u0BFF])(?P<name>{_AI_NAME_CORE}{_NAME_SUFFIX})(?![A-Za-z\u0B80-\u0BFF])(?P<after>.*)$",
    re.IGNORECASE | re.DOTALL,
)

# Explicit voice commands asking the AI to go into standby / pause listening
_STANDBY_CMD_RE = re.compile(
    r"(?:"
    r"^\s*(?:(?:go\s+to\s+|enter\s+)?stand[\s\-]*by(?:\s+mode)?|"
    r"(?:take\s+a\s+break|sleep\s+mode|go\s+to\s+sleep|pause\s+listening|be\s+quiet|mute\s+yourself)|"
    r"ஸ்டாண்ட்பை(?:ல\s*இரு)?|கொஞ்சம்\s*வெயிட்\s*பண்ணு(?:ங்க)?|வெயிட்\s*பண்ணு(?:ங்க)?|"
    r"அப்புறம்\s*கூப்பிடுறேன்|நான்\s*கூப்பிடுற\s*வரைக்கும்\s*(?:இரு|வெயிட்\s*பண்ணு)(?:ங்க)?)[\s?!.,]*$"
    r"|"
    r"stand[\s\-]*by[\s\-]*(?:ல\s*இரு|லயரு|லயே\s*இரு|ஆகு|mode)"
    r"|"
    r"(?:stand[\s\-]*by|ஸ்டாண்ட்பை).*(?:கூப்பிடு|கூப்பட்|respond)"
    r")",
    re.IGNORECASE,
)

# Respectful colloquial Tamil wake acknowledgments (NEVER re-introduce the AI's name!)
WAKE_ACK_REPLIES: Tuple[str, ...] = (
    "சொல்லுங்க, கேட்டுட்டு இருக்கேன்!",
    "ஆமாங்க, சொல்லுங்க! என்ன help வேணும்?",
    "இதோ இருக்கேங்க, சொல்லுங்க!",
)

WAKE_READY_REPLIES: Tuple[str, ...] = (
    "ஆமாங்க, எப்பவும் ரெடியா இருக்கேன்! சொல்லுங்க, என்ன பண்ணணும்?",
    "ரெடியா இருக்கேங்க! சொல்லுங்க, என்ன help வேணும்?",
)

STANDBY_ACK_REPLY = "சரிங்க, standby-ல இருக்கேன். தேவைப்பட்டா ஹிரண்யகசிபு இல்ல கசிபு-னு கூப்பிடுங்க!"


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _fuzzy_match_english_wake_token(text: str) -> Optional[str]:
    """Catch minor 1-edit STT typos on Latin wake tokens (e.g. 'kasibu', 'kaship', 'hiranyakasip')."""
    targets = ("kashipu", "kasipu", "hiranyakashipu", "iranyakashipu", "hiranya")
    for raw_tok in re.findall(r"[A-Za-z]{5,18}", text or ""):
        low = raw_tok.lower()
        for tgt in targets:
            max_dist = 2 if len(tgt) >= 10 else 1
            if abs(len(low) - len(tgt)) <= max_dist and _levenshtein(low, tgt) <= max_dist:
                return raw_tok
    return None


def is_standby_command(text: str) -> bool:
    """Return True if the user explicitly asked the AI to enter standby / wait until called."""
    s = (text or "").strip()
    if not s:
        return False
    return bool(_STANDBY_CMD_RE.search(s))


def detect_wake_word(text: str, *, ai_name: Optional[str] = None) -> WakeWordMatch:
    """Detect if the user called the assistant by name or nickname.

    Returns a `WakeWordMatch`:
      - `matched=True, remaining_text=""` for pure wake-ups ("hey hiranyakashipu", "kashipu", "hiranyakashipu ready ya")
      - `matched=True, remaining_text="<command>"` when the user wakes + asks a question in one utterance
      - `matched=False` when the utterance does not call the AI by name
    """
    raw = (text or "").strip()
    if not raw:
        return WakeWordMatch(matched=False)

    # Also match custom AI_NAME configured in .env if different from default Hiranyakashipu
    custom_name = (ai_name or "").strip()
    if custom_name and len(custom_name) >= 3:
        custom_pat = re.compile(
            rf"^\s*{_LEAD_GREET}(?P<name>{re.escape(custom_name)}{_NAME_SUFFIX})[\s,.;:?!\-]*(?P<rest>.*)$",
            re.IGNORECASE | re.DOTALL,
        )
        m_custom = custom_pat.match(raw)
        if m_custom:
            return _finalize_wake_match(m_custom.group("name").strip(), m_custom.group("rest").strip())

    # 1. Wake phrase at the start of the utterance (most common: "hey hiranyakashipu ...", "hi kashipu", "kashipu ready ya")
    m_start = _WAKE_START_RE.match(raw)
    if m_start:
        return _finalize_wake_match(m_start.group("name").strip(), m_start.group("rest").strip())

    # 2. Wake phrase anywhere in the utterance (e.g. "ready ya hiranyakashipu?", "time enna kashipu?")
    m_any = _WAKE_ANYWHERE_RE.search(raw)
    if m_any:
        before = m_any.group("before").strip(" ,.;:?!-")
        after = m_any.group("after").strip(" ,.;:?!-")
        combined_rest = " ".join(p for p in (before, after) if p).strip()
        # Strip pure greeting prefix from `before` (e.g. "hey there" -> "")
        combined_rest = re.sub(rf"^{_LEAD_GREET}", "", combined_rest, flags=re.IGNORECASE).strip(" ,.;:?!-")
        return _finalize_wake_match(m_any.group("name").strip(), combined_rest)

    # 3. Fuzzy 1-edit match for Latin STT slips (e.g. "hi kasibu", "hey kaship ready ya")
    fuzzy_tok = _fuzzy_match_english_wake_token(raw)
    if fuzzy_tok:
        rest = re.sub(re.escape(fuzzy_tok), "", raw, count=1, flags=re.IGNORECASE)
        rest = re.sub(rf"^{_LEAD_GREET}", "", rest.strip(" ,.;:?!-"), flags=re.IGNORECASE).strip(" ,.;:?!-")
        return _finalize_wake_match(fuzzy_tok, rest)

    return WakeWordMatch(matched=False)


def _finalize_wake_match(matched_name: str, rest: str) -> WakeWordMatch:
    # Strip punctuation and any stray leading Tamil combining marks (pulli/vowel signs)
    cleaned_rest = re.sub(r"^[\s,.;:?!\-\u0B82\u0BBE-\u0BCD\u0BD7]+", "", rest or "").strip(" ,.;:?!-")
    base_chars = [
        ch
        for ch in cleaned_rest
        if (("\u0B80" <= ch <= "\u0BFF" and not ("\u0BBE" <= ch <= "\u0BCD" or ch in ("\u0B82", "\u0BD7")))
            or ch.isalnum())
    ]
    if not cleaned_rest or len(base_chars) < 2 or _FILLER_ONLY_RE.match(cleaned_rest):
        return WakeWordMatch(
            matched=True,
            matched_phrase=matched_name,
            is_ready_check=False,
            remaining_text="",
        )
    if _READY_CHECK_RE.match(cleaned_rest):
        return WakeWordMatch(
            matched=True,
            matched_phrase=matched_name,
            is_ready_check=True,
            remaining_text="",
        )
    return WakeWordMatch(
        matched=True,
        matched_phrase=matched_name,
        is_ready_check=False,
        remaining_text=cleaned_rest,
    )


def pick_wake_reply(*, is_ready_check: bool = False) -> str:
    """Return a concise, respectful colloquial Tamil wake reply without self-introduction."""
    pool = WAKE_READY_REPLIES if is_ready_check else WAKE_ACK_REPLIES
    return random.choice(pool)
