"""Phoneme-accurate English & Tanglish -> Tamil Unicode converter for Ninada v5.1.2 Tamil TTS.

Eliminates voice switching AND naive letter-by-letter mispronunciations by combining:
  1. A curated Indian-English / Chennai Tanglish override lexicon (brands, contractions, tech, everyday words),
  2. Carnegie Mellon Pronouncing Dictionary (`cmudict`, 126,052+ English words with exact ARPAbet phonemes)
     mapped via a Ninada-calibrated ARPAbet -> Tamil உயிர்மெய் (consonant + vowel sign) synthesizer,
  3. Morphological suffix decomposition + CamelCase/hyphen splitting + improved phonetic fallback for
     brand-new coined words or proper nouns not yet in CMUdict.

All output is pure NFC Tamil Unicode calibrated for Ninada v5.1.2 (`ta.onnx` / `ta_female.onnx`) with
at most one Aytham (`ஃப`) per word so VITS never slurs.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_CMU_LOCK = threading.Lock()
_CMU_DICT: Optional[Dict[str, List[List[str]]]] = None


def _get_cmudict() -> Dict[str, List[List[str]]]:
    global _CMU_DICT
    if _CMU_DICT is not None:
        return _CMU_DICT
    with _CMU_LOCK:
        if _CMU_DICT is not None:
            return _CMU_DICT
        try:
            import cmudict  # type: ignore[import-untyped]

            _CMU_DICT = cmudict.dict()
            logger.info("Loaded CMUdict English phoneme lexicon (%d words) for Tamil TTS.", len(_CMU_DICT))
        except Exception as exc:
            logger.warning("cmudict unavailable (%s); falling back to rule-based English->Tamil phonetics.", exc)
            _CMU_DICT = {}
        return _CMU_DICT


# ---------------------------------------------------------------------------
# Curated Tanglish / Indian-English / Brand / Contraction Overrides
# (Takes priority over CMUdict whenever Indian-English/Chennai pronunciation
# differs from American CMUdict, or for brands/contractions/acronyms.)
# ---------------------------------------------------------------------------
TANGLISH_LEXICON: Dict[str, str] = {
    # Pronouns, verbs, contractions & high-frequency function words (Indian English cadence)
    "i": "ஐ",
    "am": "ஆம்",
    "a": "அ",
    "an": "ஆன்",
    "the": "த",
    "is": "இஸ்",
    "are": "ஆர்",
    "was": "வாஸ்",
    "were": "வேர்",
    "be": "பீ",
    "been": "பீன்",
    "being": "பீயிங்",
    "have": "ஹேவ்",
    "has": "ஹாஸ்",
    "had": "ஹாட்",
    "do": "டூ",
    "does": "டஸ்",
    "did": "டிட்",
    "will": "வில்",
    "would": "வுட்",
    "shall": "ஷால்",
    "should": "ஷுட்",
    "can": "கேன்",
    "could": "குட்",
    "may": "மே",
    "might": "மைட்",
    "must": "மஸ்ட்",
    "of": "ஆஃப்",
    "off": "ஆஃப்",
    "to": "டு",
    "too": "டூ",
    "for": "ஃபார்",
    "from": "ஃப்ரம்",
    "in": "இன்",
    "on": "ஆன்",
    "at": "அட்",
    "by": "பை",
    "with": "வித்",
    "without": "வித்தவுட்",
    "about": "அபவுட்",
    "into": "இன்டு",
    "onto": "ஆன்டு",
    "over": "ஓவர்",
    "under": "அண்டர்",
    "up": "அப்",
    "down": "டவுன்",
    "out": "அவுட்",
    "as": "ஆஸ்",
    "if": "இஃப்",
    "or": "ஆர்",
    "and": "அண்ட்",
    "but": "பட்",
    "so": "சோ",
    "not": "நாட்",
    "no": "நோ",
    "yes": "யெஸ்",
    "you": "யூ",
    "your": "யுவர்",
    "yours": "யுவர்ஸ்",
    "we": "வீ",
    "us": "அஸ்",
    "our": "அவர்",
    "ours": "அவர்ஸ்",
    "they": "தே",
    "them": "தெம்",
    "their": "தேர்",
    "he": "ஹீ",
    "him": "ஹிம்",
    "his": "ஹிஸ்",
    "she": "ஷீ",
    "her": "ஹர்",
    "it": "இட்",
    "its": "இட்ஸ்",
    "me": "மீ",
    "my": "மை",
    "mine": "மைன்",
    "this": "திஸ்",
    "that": "தட்",
    "these": "தீஸ்",
    "those": "தோஸ்",
    "who": "ஹூ",
    "what": "வாட்",
    "where": "வேர்",
    "when": "வென்",
    "why": "வை",
    "how": "ஹவ்",
    "which": "விச்",
    "here": "ஹியர்",
    "there": "தேர்",
    "then": "தென்",
    "than": "தேன்",
    "now": "நவ்",
    "just": "ஜஸ்ட்",
    "only": "ஒன்லி",
    "also": "ஆல்சோ",
    "very": "வெரி",
    "much": "மச்",
    "many": "மெனி",
    "more": "மோர்",
    "most": "மோஸ்ட்",
    "some": "சம்",
    "any": "எனி",
    "all": "ஆல்",
    "each": "ஈச்",
    "every": "எவ்ரி",
    "everyday": "எவ்ரிடே",
    "everyone": "எவ்ரிவன்",
    "everything": "எவ்ரிதிங்",
    "always": "ஆல்வேஸ்",
    "never": "நெவர்",
    "again": "அகெய்ன்",
    "still": "ஸ்டில்",
    "even": "ஈவன்",
    "well": "வெல்",
    "back": "பேக்",
    "way": "வே",
    "come": "கம்",
    "coming": "கமிங்",
    "came": "கேம்",
    "go": "கோ",
    "going": "கோயிங்",
    "gone": "கான்",
    "went": "வென்ட்",
    "get": "கெட்",
    "getting": "கெட்டிங்",
    "got": "காட்",
    "make": "மேக்",
    "making": "மேக்கிங்",
    "made": "மேட்",
    "take": "டேக்",
    "taking": "டேக்கிங்",
    "taken": "டேக்கன்",
    "give": "கிவ்",
    "giving": "கிவிங்",
    "given": "கிவன்",
    "know": "நோ",
    "known": "நோன்",
    "think": "திங்க்",
    "thinking": "திங்கிங்",
    "want": "வான்ட்",
    "wanted": "வான்டட்",
    "need": "நீட்",
    "needed": "நீடட்",
    "try": "ட்ரை",
    "trying": "ட்ரையிங்",
    "tried": "ட்ரைடு",
    "say": "ஸே",
    "saying": "சேயிங்",
    "said": "செட்",
    "doing": "டூயிங்",
    "being": "பீயிங்",
    "seeing": "சீயிங்",
    "paying": "பேயிங்",
    "buying": "பையிங்",
    "flying": "ஃப்ளையிங்",
    "casual": "கேஷுவல்",
    "usual": "யூஷுவல்",
    "visual": "விஷுவல்",
    "virtual": "வெர்ச்சுவல்",
    "manual": "மேனுவல்",
    "greeting": "கிரீட்டிங்",
    "greetings": "கிரீட்டிங்க்ஸ்",
    "things": "திங்க்ஸ்",
    "bookings": "புக்கிங்க்ஸ்",
    "feelings": "ஃபீலிங்க்ஸ்",
    "warnings": "வார்னிங்க்ஸ்",
    "chat": "ட்சாட்",
    "channel": "ட்சேனல்",
    "chart": "ட்சார்ட்",
    "choose": "ட்சூஸ்",
    "choice": "ட்சாய்ஸ்",
    "cheap": "ட்சீப்",
    "checkup": "ட்செக்கப்",
    "checklist": "ட்செக்லிஸ்ட்",
    "child": "ட்சைல்ட்",
    "children": "ட்சில்ட்ரன்",
    "chair": "ட்சேர்",
    "chain": "ட்செயின்",
    "chapter": "ட்சாப்டர்",
    "cheese": "ட்சீஸ்",
    "chicken": "ட்சிக்கன்",
    "chief": "ட்சீஃப்",
    "chip": "ட்சிப்",
    "tell": "டெல்",
    "ask": "ஆஸ்க்",
    "asked": "ஆஸ்க்டு",
    "see": "சீ",
    "look": "லுக்",
    "looking": "லுக்கிங்",
    "feel": "ஃபீல்",
    "feeling": "ஃபீலிங்",
    "call": "கால்",
    "calling": "காலிங்",
    "called": "கால்டு",
    "keep": "கீப்",
    "let": "லெட்",
    "put": "புட்",
    "set": "செட்",
    "show": "ஷோ",
    "shown": "ஷோன்",
    "turn": "டர்ன்",
    "bring": "பிரிங்",
    "hold": "ஹோல்ட்",
    "hear": "ஹியர்",
    "heard": "ஹர்ட்",
    "mean": "மீன்",
    "means": "மீன்ஸ்",
    "leave": "லீவ்",
    "leaving": "லீவிங்",
    "left": "லெஃப்ட்",
    "write": "ரைட்",
    "writing": "ரைட்டிங்",
    "written": "ரிட்டன்",
    "wrote": "ரோட்",
    "read": "ரீட்",
    "reading": "ரீடிங்",
    "send": "சென்ட்",
    "sending": "சென்டிங்",
    "sent": "சென்ட்",
    "speak": "ஸ்பீக்",
    "speaking": "ஸ்பீக்கிங்",
    "talk": "ட்டாக்",
    "talking": "ட்டாக்கிங்",
    "talked": "ட்டாக்டு",
    "wait": "வெயிட்",
    "waiting": "வெயிட்டிங்",
    "work": "வர்க்",
    "working": "வர்க்கிங்",
    "works": "வர்க்ஸ்",
    "worked": "வர்க்டு",
    "play": "பிளே",
    "playing": "பிளேயிங்",
    "run": "ரன்",
    "runs": "ரன்ஸ்",
    "running": "ரன்னிங்",
    "open": "ஓபன்",
    "opening": "ஓபனிங்",
    "opened": "ஓபன்ட்",
    "close": "குளோஸ்",
    "closed": "குளோஸ்டு",
    "closing": "குளோசிங்",
    "start": "ஸ்டார்ட்",
    "started": "ஸ்டார்ட்டட்",
    "starting": "ஸ்டார்ட்டிங்",
    "stop": "ஸ்டாப்",
    "stopped": "ஸ்டாப்டு",
    "stopping": "ஸ்டாப்பிங்",
    "change": "ட்சேஞ்ச்",
    "changed": "ட்சேஞ்ச்டு",
    "changes": "ட்சேஞ்சஸ்",
    "changing": "ட்சேஞ்சிங்",
    "check": "ட்செக்",
    "checked": "ட்செக்டு",
    "checking": "ட்செக்கிங்",
    "help": "ஹெல்ப்",
    "helpful": "ஹெல்ப்ஃபுல்",
    "helping": "ஹெல்ப்பிங்",
    "hope": "ஹோப்",
    "wish": "விஷ்",
    "thank": "தாங்க்",
    "thanks": "தாங்க்ஸ்",
    "sorry": "சாரி",
    "please": "ப்ளீஸ்",
    "welcome": "வெல்கம்",
    "hello": "ஹலோ",
    "hi": "ஹாய்",
    "hey": "ஹே",
    "ok": "ஓகே",
    "okay": "ஓகே",
    "bye": "பாய்",
    "goodbye": "குட்பை",
    "sure": "ஷ்யூர்",
    "right": "ரைட்",
    "wrong": "ராங்",
    "true": "ட்ரூ",
    "false": "ஃபால்ஸ்",
    "good": "குட்",
    "great": "கிரேட்",
    "best": "பெஸ்ட்",
    "better": "பெட்டர்",
    "nice": "நைஸ்",
    "fine": "ஃபைன்",
    "awesome": "ஆசம்",
    "super": "சூப்பர்",
    "warm": "வார்ம்",
    "cool": "கூல்",
    "hot": "ஹாட்",
    "cold": "கோல்ட்",
    "fast": "ஃபாஸ்ட்",
    "quick": "குவிக்",
    "slow": "ஸ்லோ",
    "easy": "ஈஸி",
    "simple": "சிம்பிள்",
    "clear": "கிளியர்",
    "clean": "கிளீன்",
    "smart": "ஸ்மார்ட்",
    "ready": "ரெடி",
    "busy": "பிஸி",
    "free": "ஃப்ரீ",
    "full": "ஃபுல்",
    "empty": "எம்டி",
    "new": "நியூ",
    "old": "ஓல்ட்",
    "big": "பிக்",
    "small": "ஸ்மால்",
    "short": "ஷார்ட்",
    "long": "லாங்",
    "high": "ஹை",
    "low": "லோ",
    "first": "ஃபர்ஸ்ட்",
    "second": "செகண்ட்",
    "third": "தேர்ட்",
    "next": "நெக்ஸ்ட்",
    "last": "லாஸ்ட்",
    "early": "ஏர்லி",
    "late": "லேட்",
    "same": "சேம்",
    "other": "அதர்",
    "others": "அதர்ஸ்",
    "another": "அனதர்",
    "different": "டிஃபரன்ட்",
    "important": "இம்பார்ட்டன்ட்",
    "special": "ஸ்பெஷல்",
    "general": "ஜெனரல்",
    "normal": "நார்மல்",
    "regular": "ரெகுலர்",
    "direct": "டைரக்ட்",
    "exact": "எக்ஸாக்ட்",
    "real": "ரியல்",
    "actual": "ஆக்சுவல்",
    "actually": "ஆக்சுவலி",
    "basically": "பேசிக்கலி",
    "definitely": "டெஃபனிட்லி",
    "probably": "ப்ராபப்லி",
    "maybe": "மேபி",
    "especially": "எஸ்பெஷலி",
    "currently": "கரண்ட்லி",
    "immediately": "இம்மீடியட்லி",
    "quickly": "குவிக்கிலி",
    "clearly": "கிளியர்லி",
    "easily": "ஈஸிலி",
    "simply": "சிம்பிளி",
    "directly": "டைரக்ட்லி",
    "exactly": "எக்ஸாக்ட்லி",
    "successfully": "சக்சஸ்ஃபுல்லி",
    "sudden": "சடன்",
    "unable": "அனேபிள்",
    "able": "ஏபிள்",
    "possible": "பாசிபிள்",
    "available": "அவைலபிள்",
    "unavailable": "அன் அவைலபிள்",
    "due": "ட்யூ",
    "through": "த்ரூ",
    "though": "தோ",
    "although": "ஆல்தோ",
    "because": "பிகாஸ்",
    "before": "பிஃபோர்",
    "after": "ஆஃப்டர்",
    "during": "டியூரிங்",
    "between": "பிட்வீன்",
    "since": "சின்ஸ்",
    "until": "அன்டில்",
    "while": "வைல்",
    "against": "அகெய்ன்ஸ்ட்",
    "within": "விதின்",
    "around": "அரவுண்ட்",
    "almost": "ஆல்மோஸ்ட்",
    "already": "ஆல்ரெடி",
    "enough": "இனஃப்",
    "together": "டுகெதர்",

    # English contractions
    "i'm": "ஐயம்",
    "i've": "ஐவ்",
    "i'll": "ஐல்",
    "i'd": "ஐட்",
    "you're": "யூவர்",
    "you've": "யூவ்",
    "you'll": "யூல்",
    "you'd": "யூட்",
    "we're": "வீயர்",
    "we've": "வீவ்",
    "we'll": "வீல்",
    "they're": "தேர்",
    "they've": "தேவ்",
    "they'll": "தேல்",
    "he's": "ஹீஸ்",
    "she's": "ஷீஸ்",
    "it's": "இட்ஸ்",
    "that's": "தட்ஸ்",
    "there's": "தேர்ஸ்",
    "here's": "ஹியர்ஸ்",
    "what's": "வாட்ஸ்",
    "who's": "ஹூஸ்",
    "let's": "லெட்ஸ்",
    "don't": "டோன்ட்",
    "doesn't": "டஸன்ட்",
    "didn't": "டிடன்ட்",
    "won't": "வோன்ட்",
    "can't": "கான்ட்",
    "cannot": "கேனாட்",
    "couldn't": "குடன்ட்",
    "wouldn't": "வுடன்ட்",
    "shouldn't": "ஷுடன்ட்",
    "isn't": "இஸன்ட்",
    "aren't": "ஆரன்ட்",
    "wasn't": "வாஸன்ட்",
    "weren't": "வேரன்ட்",
    "haven't": "ஹேவன்ட்",
    "hasn't": "ஹாஸன்ட்",
    "hadn't": "ஹேடன்ட்",

    # Tanglish, Tamil identity, Indian names & everyday office/email/draft vocabulary
    "tanglish": "தாங்க்லிஷ்",
    "tamil": "தமிழ்",
    "english": "இங்கிலீஷ்",
    "rahul": "ராகுல்",
    "ragul": "ராகுல்",
    "surya": "சூர்யா",
    "priya": "பிரியா",
    "karthik": "கார்த்திக்",
    "arun": "அருண்",
    "vijay": "விஜய்",
    "suresh": "சுரேஷ்",
    "ramesh": "ரமேஷ்",
    "deepak": "தீபக்",
    "anand": "ஆனந்த்",
    "lakshmi": "லக்ஷ்மி",
    "divya": "திவ்யா",
    "kavitha": "கவிதா",
    "santhosh": "சந்தோஷ்",
    "prakash": "பிரகாஷ்",
    "vikram": "விக்ரம்",
    "nithya": "நித்யா",
    "naveen": "நவீன்",
    "ganesh": "கணேஷ்",
    "mahesh": "மகேஷ்",
    "rajesh": "ராஜேஷ்",
    "dinesh": "தினேஷ்",
    "senthil": "செந்தில்",
    "murugan": "முருகன்",
    "balaji": "பாலாஜி",
    "venkatesh": "வெங்கடேஷ்",
    "praveen": "பிரவீன்",
    "ashwin": "அஸ்வின்",
    "gokul": "கோகுல்",
    "harish": "ஹரிஷ்",
    "manoj": "மனோஜ்",
    "rohit": "ரோஹித்",
    "sanjay": "சஞ்சய்",
    "varun": "வருண்",
    "vishnu": "விஷ்ணு",
    "ravi": "ரவி",
    "kumar": "குமார்",
    "shiva": "சிவா",
    "meena": "மீனா",
    "anitha": "அனிதா",
    "keerthi": "கீர்த்தி",
    "hiranyakasipu": "ஹிரண்யகசிபு",
    "hiranyakashipu": "ஹிரண்யகசிபு",
    "iranyakasipu": "இரண்யகசிபு",
    "kasipu": "கசிபு",
    "kasibu": "கசிபு",
    "iranya": "இரண்ய",
    "hiranya": "ஹிரண்ய",
    "gemma": "ஜெம்மா",
    "ninada": "நினாதா",
    "silero": "சிலெரோ",
    "parakeet": "பாரகீட்",
    "dear": "டியர்",
    "sir": "சார்",
    "madam": "மேடம்",
    "manager": "மேனேஜர்",
    "team": "டீம்",
    "colleague": "கலீக்",
    "boss": "பாஸ்",
    "client": "கிளையன்ட்",
    "customer": "கஸ்டமர்",
    "office": "ஆஃபீஸ்",
    "company": "கம்பெனி",
    "companies": "கம்பெனீஸ்",
    "sick": "சிக்",
    "fever": "ஃபீவர்",
    "illness": "இல்னெஸ்",
    "health": "ஹெல்த்",
    "letter": "லெட்டர்",
    "application": "அப்ளிகேஷன்",
    "request": "ரிக்வெஸ்ட்",
    "inform": "இன்ஃபார்ம்",
    "information": "இன்ஃபர்மேஷன்",
    "understanding": "அண்டர்ஸ்டாண்டிங்",
    "recover": "ரிகவர்",
    "recovery": "ரிகவரி",
    "urgent": "அர்ஜென்ட்",
    "task": "டாஸ்க்",
    "tasks": "டாஸ்க்ஸ்",
    "phase": "ஃபேஸ்",
    "project": "பிராஜெக்ட்",
    "projects": "பிராஜெக்ட்ஸ்",
    "meeting": "மீட்டிங்",
    "meetings": "மீட்டிங்க்ஸ்",
    "schedule": "ஷெட்யூல்",
    "scheduled": "ஷெட்யூல்ட்",
    "calendar": "காலண்டர்",
    "event": "ஈவென்ட்",
    "events": "ஈவென்ட்ஸ்",
    "invite": "இன்வைட்",
    "invitation": "இன்விடேஷன்",
    "reminder": "ரிமைண்டர்",
    "reminders": "ரிமைண்டர்ஸ்",
    "draft": "டிராஃப்ட்",
    "drafts": "டிராஃப்ட்ஸ்",
    "drafting": "டிராஃப்டிங்",
    "subject": "சப்ஜெக்ட்",
    "subjects": "சப்ஜெக்ட்ஸ்",
    "body": "பாடி",
    "regards": "ரிகார்ட்ஸ்",
    "sincerely": "சின்சியர்லி",
    "email": "இமெயில்",
    "emails": "இமெயில்ஸ்",
    "mail": "மெயில்",
    "mails": "மெயில்ஸ்",
    "gmail": "ஜிமெயில்",
    "com": "காம்",
    "org": "ஆர்க்",
    "net": "நெட்",
    "gov": "கவ்",
    "edu": "இ டி யூ",
    "inbox": "இன்பாக்ஸ்",
    "unread": "அன்ரீட்",
    "spam": "ஸ்பேம்",
    "trash": "டிராஷ்",
    "sender": "செண்டர்",
    "recipient": "ரிசிபியன்ட்",
    "reply": "ரிப்ளை",
    "replies": "ரிப்ளைஸ்",
    "forward": "ஃபார்வர்ட்",
    "attachment": "அட்டாச்மென்ட்",
    "message": "மெசேஜ்",
    "messages": "மெசேஜஸ்",
    "notification": "நோட்டிஃபிகேஷன்",
    "notifications": "நோட்டிஃபிகேஷன்ஸ்",
    "alert": "அலர்ட்",
    "alerts": "அலர்ட்ஸ்",
    "notice": "நோட்டீஸ்",
    "newsletter": "நியூஸ்லெட்டர்",
    "digest": "டைஜஸ்ட்",
    "summary": "சம்மரி",
    "policy": "பாலிசி",
    "policies": "பாலிசீஸ்",
    "term": "டெர்ம்",
    "terms": "டெர்ம்ஸ்",
    "privacy": "பிரைவசி",
    "protection": "ப்ரொடெக்ஷன்",
    "protected": "ப்ரொடெக்டட்",
    "security": "செக்யூரிட்டி",
    "authentication": "ஆதென்டிகேஷன்",
    "automatically": "ஆட்டோமேட்டிக்கலி",
    "usually": "யூஷுவலி",
    "medicine": "மெடிசின்",
    "expression": "எக்ஸ்பிரஷன்",
    "exception": "எக்ஸெப்ஷன்",
    "january": "ஜனவரி",
    "february": "ஃபெப்ரவரி",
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
    "account": "அக்கவுண்ட்",
    "accounts": "அக்கவுண்ட்ஸ்",
    "verify": "வெரிஃபை",
    "verified": "வெரிஃபைட்",
    "verification": "வெரிஃபிகேஷன்",
    "quarterly": "குவார்ட்டர்லி",
    "monthly": "மன்த்லி",
    "weekly": "வீக்லி",
    "daily": "டெய்லி",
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
    "receipt": "ரிஸீட்",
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
    "billing": "பில்லிங்",
    "bill": "பில்",
    "bank": "பேங்க்",
    "credit": "கிரெடிட்",
    "debit": "டெபிட்",
    "salary": "சாலரி",
    "budget": "பட்ஜெட்",
    "eve": "ஈவ்",
    "holiday": "ஹாலிடே",
    "holidays": "ஹாலிடேஸ்",
    "dinner": "டின்னர்",
    "lunch": "லஞ்ச்",
    "breakfast": "பிரேக்ஃபாஸ்ட்",
    "chocolate": "ட்சாக்லேட்",
    "sandwich": "சாண்ட்விச்",
    "biryani": "பிரியாணி",
    "biriyani": "பிரியாணி",
    "coffee": "காஃபி",
    "airport": "ஏர்போர்ட்",
    "railway": "ரயில்வே",
    "traffic": "டிராஃபிக்",
    "weather": "வெதர்",
    "umbrella": "அம்ப்ரெல்லா",
    "question": "கொஸ்டின்",
    "questions": "கொஸ்டின்ஸ்",
    "answer": "ஆன்சர்",
    "answers": "ஆன்சர்ஸ்",
    "daughter": "டாட்டர்",
    "congratulations": "கன்கிராஜுலேஷன்ஸ்",
    "anniversary": "அனிவர்சரி",
    "birthday": "பர்த்டே",
    "documentation": "டாக்யுமென்டேஷன்",
    "communication": "கம்யூனிகேஷன்",
    "implementation": "இம்ப்ளிமென்டேஷன்",
    "optimization": "ஆப்டிமைசேஷன்",
    "organization": "ஆர்கனைசேஷன்",
    "export": "எக்ஸ்போர்ட்",
    "import": "இம்போர்ட்",
    "port": "போர்ட்",
    "ports": "போர்ட்ஸ்",
    "today": "டுடே",
    "tomorrow": "டுமாரோ",
    "yesterday": "எஸ்டர்டே",
    "morning": "மார்னிங்",
    "afternoon": "ஆஃப்டர்நூன்",
    "evening": "ஈவினிங்",
    "night": "நைட்",
    "hour": "அவர்",
    "hours": "அவர்ஸ்",
    "minute": "மினிட்",
    "minutes": "மினிட்ஸ்",
    "day": "டே",
    "days": "டேஸ்",
    "week": "வீக்",
    "month": "மன்த்",
    "year": "இயர்",
    "years": "இயர்ஸ்",
    "time": "டைம்",
    "date": "டேட்",

    # Tech, Linux, Coding, AI, Hardware & DevOps vocabulary
    "world": "வேர்ல்ட்",
    "demo": "டெமோ",
    "content": "கன்டென்ட்",
    "contents": "கன்டென்ட்ஸ்",
    "intelligent": "இன்டெலிஜென்ட்",
    "intelligence": "இன்டெலிஜென்ஸ்",
    "concise": "கன்சைஸ்",
    "readable": "ரீடபிள்",
    "comprehension": "காம்ப்ரிஹென்ஷன்",
    "iterable": "இட்டரபிள்",
    "syntax": "சின்டாக்ஸ்",
    "variable": "வேரியபிள்",
    "variables": "வேரியபிள்ஸ்",
    "function": "ஃபங்க்ஷன்",
    "functions": "ஃபங்க்ஷன்ஸ்",
    "class": "கிளாஸ்",
    "object": "ஆப்ஜெக்ட்",
    "module": "மாட்யூல்",
    "library": "லைப்ரரி",
    "framework": "ஃப்ரேம்வர்க்",
    "decorator": "டெக்கரேட்டர்",
    "async": "ஏசிங்க்",
    "await": "அவெயிட்",
    "thread": "த்ரெட்",
    "process": "பிராசஸ்",
    "processes": "பிராசசஸ்",
    "server": "சர்வர்",
    "client": "கிளையன்ட்",
    "backend": "பேக்கெண்ட்",
    "frontend": "ஃப்ரண்டெண்ட்",
    "fullstack": "ஃபுல்ஸ்டாக்",
    "database": "டேட்டாபேஸ்",
    "query": "குவெரி",
    "queries": "குவெரீஸ்",
    "schema": "ஸ்கீமா",
    "table": "டேபிள்",
    "index": "இன்டெக்ஸ்",
    "cache": "கேஷ்",
    "token": "டோக்கன்",
    "tokens": "டோக்கன்ஸ்",
    "webhook": "வெப்ஹுக்",
    "webhooks": "வெப்ஹுக்ஸ்",
    "workflow": "வர்க்ஃப்ளோ",
    "workflows": "வர்க்ஃப்ளோஸ்",
    "endpoint": "எண்ட்பாயிண்ட்",
    "payload": "பேலோடு",
    "json": "ஜேசன்",
    "yaml": "யாமல்",
    "bash": "பாஷ்",
    "shell": "ஷெல்",
    "echo": "எக்கோ",
    "cat": "கேட்",
    "touch": "டச்",
    "grep": "கிரெப்",
    "curl": "கேர்ல்",
    "sudo": "சூடோ",
    "chmod": "சி எச் மாட்",
    "chown": "சி எச் ஓன்",
    "mkdir": "எம் கே டி ஐ ஆர்",
    "rmdir": "ஆர் எம் டி ஐ ஆர்",
    "lspci": "எல் எஸ் பி சி ஐ",
    "lsusb": "எல் எஸ் யூ எஸ் பி",
    "systemctl": "சிஸ்டம் சி டி எல்",
    "linux": "லினக்ஸ்",
    "ubuntu": "உபுண்டு",
    "debian": "டெபியன்",
    "alpine": "ஆல்பைன்",
    "windows": "விண்டோஸ்",
    "macos": "மேக் ஓ எஸ்",
    "android": "ஆண்ட்ராய்டு",
    "iphone": "ஐஃபோன்",
    "python": "பைத்தான்",
    "javascript": "ஜாவாஸ்கிரிப்ட்",
    "typescript": "டைப்ஸ்கிரிப்ட்",
    "react": "ரியாக்ட்",
    "fastapi": "ஃபாஸ்ட் ஏ பி ஐ",
    "docker": "டாக்கர்",
    "kubernetes": "கூபர்நெட்டிஸ்",
    "nginx": "என்ஜினிக்ஸ்",
    "postgres": "போஸ்ட்கிரெஸ்",
    "mongodb": "மாங்கோ டி பி",
    "redis": "ரெடிஸ்",
    "websocket": "வெப்சாக்கெட்",
    "webrtc": "வெப் ஆர் டி சி",
    "bluetooth": "ப்ளூடூத்",
    "wifi": "வைஃபை",
    "wi-fi": "வைஃபை",
    "router": "ரவுட்டர்",
    "network": "நெட்வொர்க்",
    "internet": "இன்டர்நெட்",
    "online": "ஆன்லைன்",
    "offline": "ஆஃப்லைன்",
    "local": "லோக்கல்",
    "remote": "ரிமோட்",
    "cloud": "கிளவுட்",
    "backup": "பேக்கப்",
    "config": "கான்ஃபிக்",
    "configuration": "கான்ஃபிகரேஷன்",
    "settings": "செட்டிங்க்ஸ்",
    "feature": "ஃபீச்சர்",
    "features": "ஃபீச்சர்ஸ்",
    "version": "வெர்ஷன்",
    "release": "ரிலீஸ்",
    "update": "அப்டேட்",
    "updated": "அப்டேட்டட்",
    "updates": "அப்டேட்ஸ்",
    "upgrade": "அப்கிரேட்",
    "install": "இன்ஸ்டால்",
    "installed": "இன்ஸ்டால்ட்",
    "installing": "இன்ஸ்டாலிங்",
    "uninstall": "அன் இன்ஸ்டால்",
    "download": "டவுன்லோட்",
    "upload": "அப்லோட்",
    "deploy": "டிப்ளாய்",
    "build": "பில்ட்",
    "debug": "டீபக்",
    "error": "எர்ரர்",
    "warning": "வார்னிங்",
    "status": "ஸ்டேட்டஸ்",
    "metrics": "மெட்ரிக்ஸ்",
    "utilization": "யூட்டிலைசேஷன்",
    "usage": "யூசேஜ்",
    "performance": "பெர்ஃபார்மன்ஸ்",
    "latency": "லேட்டன்சி",
    "streaming": "ஸ்ட்ரீமிங்",
    "buffer": "பஃபர்",
    "memory": "மெமரி",
    "storage": "ஸ்டோரேஜ்",
    "disk": "டிஸ்க்",
    "space": "ஸ்பேஸ்",
    "file": "ஃபைல்",
    "files": "ஃபைல்ஸ்",
    "folder": "ஃபோல்டர்",
    "folders": "ஃபோல்டர்ஸ்",
    "directory": "டைரக்டரி",
    "path": "பாத்",
    "home": "ஹோம்",
    "root": "ரூட்",
    "user": "யூசர்",
    "admin": "அட்மின்",
    "login": "லாகின்",
    "logout": "லாகவுட்",
    "password": "பாஸ்வேர்ட்",
    "permission": "பெர்மிஷன்",
    "approval": "அப்ரூவல்",
    "approve": "அப்ரூவ்",
    "approved": "அப்ரூவ்டு",
    "cancel": "கேன்சல்",
    "cancelled": "கேன்சல்ட்",
    "command": "கமாண்ட்",
    "commands": "கமாண்ட்ஸ்",
    "execute": "எக்ஸிக்யூட்",
    "executed": "எக்ஸிக்யூட்டட்",
    "terminal": "டெர்மினல்",
    "console": "கன்சோல்",
    "script": "ஸ்கிரிப்ட்",
    "output": "அவுட்புட்",
    "input": "இன்புட்",
    "display": "டிஸ்பிளே",
    "screen": "ஸ்கிரீன்",
    "monitor": "மானிட்டர்",
    "keyboard": "கீபோர்ட்",
    "mouse": "மவுஸ்",
    "laptop": "லேப்டாப்",
    "desktop": "டெஸ்க்டாப்",
    "computer": "கம்ப்யூட்டர்",
    "graphics": "கிராபிக்ஸ்",
    "nvidia": "என்விடியா",
    "geforce": "ஜீஃபோர்ஸ்",
    "intel": "இன்டெல்",
    "radeon": "ரேடியான்",
    "driver": "டிரைவர்",
    "kernel": "கெர்னல்",
    "hardware": "ஹார்ட்வேர்",
    "software": "சாஃப்ட்வேர்",
    "device": "டிவைஸ்",
    "devices": "டிவைசஸ்",
    "audio": "ஆடியோ",
    "video": "வீடியோ",
    "voice": "வாய்ஸ்",
    "assistant": "அசிஸ்டன்ட்",
    "microphone": "மைக்ரோஃபோன்",
    "mic": "மைக்",
    "speaker": "ஸ்பீக்கர்",
    "camera": "கேமரா",
    "battery": "பேட்டரி",
    "charger": "ட்சார்ஜர்",
    "browser": "பிரவுசர்",
    "chrome": "குரோம்",
    "website": "வெப்சைட்",
    "page": "பேஜ்",
    "link": "லிங்க்",
    "button": "பட்டன்",
    "click": "கிளிக்",
    "type": "டைப்",
    "copy": "காப்பி",
    "paste": "பேஸ்ட்",
    "save": "சேவ்",
    "edit": "எடிட்",
    "delete": "டெலீட்",
    "remove": "ரிமூவ்",
    "create": "கிரியேட்",
    "created": "கிரியேட்டட்",
    "rename": "ரீநேம்",
    "move": "மூவ்",
    "search": "சர்ச்",
    "find": "ஃபைண்ட்",
    "filter": "ஃபில்டர்",
    "sort": "சார்ட்",
    "list": "லிஸ்ட்",
    "data": "டேட்டா",
    "retention": "ரிடென்ஷன்",
    "inference": "இன்ஃபரன்ஸ்",
    "effective": "எஃபெக்டிவ்",
    "model": "மாடல்",
    "models": "மாடல்ஸ்",
    "prompt": "ப்ராம்ட்",
    "response": "ரெஸ்பான்ஸ்",
    "result": "ரிசல்ட்",
    "details": "டீடெயில்ஸ்",
    "detail": "டீடெயில்",
    "complete": "கம்ப்ளீட்",
    "completed": "கம்ப்ளீட்டட்",
    "success": "சக்சஸ்",
    "fail": "ஃபெயில்",
    "failed": "ஃபெயில்ட்",
    "timeout": "டைம் அவுட்",
    "exit": "எக்ஸிட்",
    "code": "கோடு",
    "log": "லாக்",
    "logs": "லாக்ஸ்",
    "line": "லைன்",
    "text": "டெக்ஸ்ட்",
    "word": "வேர்ட்",
    "words": "வேர்ட்ஸ்",
    "number": "நம்பர்",
    "numbers": "நம்பர்ஸ்",
    "percent": "பர்சன்ட்",
    "percentage": "பர்சன்டேஜ்",
    "core": "கோர்",
    "cores": "கோர்ஸ்",
    "total": "டோட்டல்",
    "average": "ஆவரேஜ்",
    "speed": "ஸ்பீட்",
    "temperature": "டெம்பரேச்சர்",
    "power": "பவர்",
    "service": "சர்வீஸ்",
    "services": "சர்வீசஸ்",
    "support": "சப்போர்ட்",
    "store": "ஸ்டோர்",
    "shop": "ஷாப்",
    "app": "ஆப்",
    "apps": "ஆப்ஸ்",
    "phone": "ஃபோன்",
    "mobile": "மொபைல்",
    "smartphone": "ஸ்மார்ட்போன்",

    # Brands, platforms & services
    "google": "கூகுள்",
    "youtube": "யூடியூப்",
    "whatsapp": "வாட்ஸ் அப்",
    "docusign": "டாக்யுசைன்",
    "sendgrid": "சென்ட்கிரிட்",
    "telegram": "டெலிகிராம்",
    "facebook": "ஃபேஸ்புக்",
    "instagram": "இன்ஸ்டாகிராம்",
    "linkedin": "லிங்க்டின்",
    "twitter": "ட்விட்டர்",
    "truecaller": "ட்ரூகாலர்",
    "livekit": "லைவ்கிட்",
    "github": "கிட்ஹப்",
    "gitlab": "கிட்லாப்",
    "git": "கிட்",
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
    "chatgpt": "ட்சாட் ஜி பி டி",
    "anthropic": "ஆன்த்ரோபிக்",
    "claude": "கிளாட்",
    "gemini": "ஜெமினி",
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
    "gpay": "ஜி பே",
    "uber": "ஊபர்",
    "ola": "ஓலா",
    "airtel": "ஏர்டெல்",
    "jio": "ஜியோ",
    "noip": "நோ ஐ பி",
    "noreply": "நோ ரிப்ளை",
    "n8n": "என் எய்ட் என்",

    # Acronyms (pronounced letter-by-letter cleanly in Tamil)
    "ai": "ஏ ஐ",
    "ml": "எம் எல்",
    "ui": "யூ ஐ",
    "ux": "யூ எக்ஸ்",
    "os": "ஓ எஸ்",
    "io": "ஐ ஓ",
    "it": "இட்",  # lowercase 'it' = pronoun; uppercase 'IT' handled by acronym rule
    "id": "ஐ டி",
    "ip": "ஐ பி",
    "cpu": "சி பி யூ",
    "gpu": "ஜி பி யூ",
    "ram": "ராம்",
    "rom": "ராம்",
    "ssd": "எஸ் எஸ் டி",
    "hdd": "எச் டி டி",
    "usb": "யூஎஸ்பி",
    "hdmi": "எச் டி எம் ஐ",
    "vga": "வி ஜி ஏ",
    "pci": "பி சி ஐ",
    "gb": "ஜீபி",
    "mb": "எம்பி",
    "kb": "கேபி",
    "tb": "டிபி",
    "ghz": "ஜிகா ஹெர்ட்ஸ்",
    "mhz": "மெகா ஹெர்ட்ஸ்",
    "khz": "கிலோ ஹெர்ட்ஸ்",
    "hz": "ஹெர்ட்ஸ்",
    "ms": "எம் எஸ்",
    "ssl": "எஸ் எஸ் எல்",
    "tls": "டி எல் எஸ்",
    "ssh": "எஸ் எஸ் எச்",
    "dns": "டி என் எஸ்",
    "vpn": "வி பி என்",
    "lan": "லேன்",
    "wan": "வேன்",
    "http": "எச் டி டி பி",
    "https": "எச் டி டி பி எஸ்",
    "url": "யூ ஆர் எல்",
    "api": "ஏ பி ஐ",
    "sdk": "எஸ் டி கே",
    "cli": "சி எல் ஐ",
    "gui": "ஜி யூ ஐ",
    "sql": "எஸ் க்யூ எல்",
    "html": "எச் டி எம் எல்",
    "css": "சி எஸ் எஸ்",
    "pdf": "பி டி எஃப்",
    "csv": "சி எஸ் வி",
    "xml": "எக்ஸ் எம் எல்",
    "png": "பி என் ஜி",
    "jpg": "ஜே பி ஜி",
    "jpeg": "ஜே பெக்",
    "mp3": "எம் பி த்ரீ",
    "mp4": "எம் பி ஃபோர்",
    "wav": "வேவ்",
    "otp": "ஓ டி பி",
    "sms": "எஸ் எம் எஸ்",
    "upi": "யூ பி ஐ",
    "kyc": "கே ஒய் சி",
    "emi": "இ எம் ஐ",
    "gst": "ஜி எஸ் டி",
    "pan": "பான்",
    "atm": "ஏ டி எம்",
    "hdfc": "எச் டி எஃப் சி",
    "icici": "ஐ சி ஐ சி ஐ",
    "sbi": "எஸ் பி ஐ",
    "aws": "ஏ டபிள்யூ எஸ்",
    "gcp": "ஜி சி பி",
    "amd": "ஏ எம் டி",
    "xd": "எக்ஸ் டி",
    "txt": "டி எக்ஸ் டி",
    "pr": "பி ஆர்",
    "hr": "எச் ஆர்",
    "ceo": "சி இ ஓ",
    "cto": "சி டி ஓ",
    "faq": "எஃப் ஏ க்யூ",
    "vip": "வி ஐ பி",
    "tts": "டி டி எஸ்",
    "stt": "எஸ் டி டி",
    "vad": "வி ஏ டி",
    "llm": "எல் எல் எம்",
    "nlp": "என் எல் பி",
    "sip": "சிப்",
    "hfp": "எச் எஃப் பி",
    "pcm": "பி சி எம்",
    "onnx": "ஆனிக்ஸ்",
}

_LETTER_NAMES_TA: Dict[str, str] = {
    "a": "ஏ", "b": "பி", "c": "சி", "d": "டி", "e": "இ", "f": "எஃப்", "g": "ஜி",
    "h": "எச்", "i": "ஐ", "j": "ஜே", "k": "கே", "l": "எல்", "m": "எம்", "n": "என்",
    "o": "ஓ", "p": "பி", "q": "க்யூ", "r": "ஆர்", "s": "எஸ்", "t": "டி", "u": "யூ",
    "v": "வி", "w": "டபிள்யூ", "x": "எக்ஸ்", "y": "ஒய்", "z": "இசட்",
}

# Acronyms that should spell letter-by-letter when written in UPPERCASE even if a lowercase word exists
_UPPERCASE_ACRONYMS = frozenset({
    "IT", "AI", "ML", "UI", "UX", "OS", "IO", "ID", "IP", "PR", "HR", "QA", "PM", "AM",
    "US", "UK", "EU", "UN", "TV", "PC", "CD", "DJ", "OK", "VP", "MD", "DR",
    "CPU", "GPU", "RAM", "SSD", "HDD", "USB", "VGA", "PCI", "SSL", "TLS", "SSH", "DNS",
    "VPN", "URL", "API", "SDK", "CLI", "GUI", "SQL", "PDF", "CSV", "XML", "PNG", "JPG",
    "OTP", "SMS", "UPI", "KYC", "EMI", "GST", "ATM", "AWS", "GCP", "AMD", "CEO", "CTO",
    "FAQ", "VIP", "TTS", "STT", "VAD", "LLM", "NLP", "MRI", "ECG", "ICU", "OPD", "ENT",
    "HDMI", "HTTP", "HTTPS", "HTML", "HDFC", "ICICI", "SBI", "XT", "XD", "TXT",
})

# ---------------------------------------------------------------------------
# ARPAbet -> Tamil Unicode Synthesizer (calibrated for Ninada v5.1.2 `ta`)
# ---------------------------------------------------------------------------
_TA_PULLI = "\u0BCD"

_ARPABET_VOWELS = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
})

# (independent_vowel, vowel_sign_attached_to_consonant)
_VOWEL_MAP: Dict[str, Tuple[str, str]] = {
    "AA": ("ஆ", "ா"),
    "AE": ("ஏ", "ே"),
    "AH": ("அ", ""),
    "AO": ("ஆ", "ா"),
    "AY": ("ஐ", "ை"),
    "EH": ("எ", "ெ"),
    "EY": ("ஏ", "ே"),
    "IH": ("இ", "ி"),
    "IY": ("ஈ", "ீ"),
    "OW": ("ஓ", "ோ"),
    "UH": ("உ", "ு"),
    "UW": ("ஊ", "ூ"),
}

# Base Tamil consonant (without pulli)
_CONSONANT_MAP: Dict[str, str] = {
    "P": "ப",
    "B": "ப",
    "T": "ட",
    "D": "ட",
    "K": "க",
    "G": "க",
    "CH": "ச",
    "JH": "ஜ",
    "F": "ஃப",
    "V": "வ",
    "TH": "த",
    "DH": "த",
    "S": "ஸ",
    "Z": "ஸ",
    "SH": "ஷ",
    "ZH": "ஷ",
    "HH": "ஹ",
    "M": "ம",
    "N": "ன",
    "NG": "ங",
    "L": "ல",
    "R": "ர",
    "W": "வ",
    "Y": "ய",
}


def _strip_stress(phone: str) -> Tuple[str, Optional[int]]:
    if phone and phone[-1] in "012":
        return phone[:-1], int(phone[-1])
    return phone, None


def _combine_cv(cons: str, vowel_sign: str) -> str:
    return f"{cons}{vowel_sign}"


def arpabet_to_tamil(phones: List[str], word: str = "") -> str:
    """Convert a CMUdict ARPAbet phoneme sequence into natural Ninada-calibrated Tamil script."""
    if not phones:
        return ""
    parsed: List[Tuple[str, Optional[int]]] = [_strip_stress(p) for p in phones]
    n = len(parsed)
    out: List[str] = []
    aytham_used = False
    i = 0

    def _cons_base(ph: str, pos: int) -> str:
        nonlocal aytham_used
        if ph == "F":
            if not aytham_used:
                aytham_used = True
                return "ஃப"
            return "ப"
        if ph == "N" and pos == 0:
            return "ந"
        # Word-initial CH (/tʃ/) must use 'ட்ச' in Ninada ta.onnx (bare initial 'ச' sounds like /s/)
        if ph == "CH" and pos == 0:
            return "ட்ச"
        return _CONSONANT_MAP.get(ph, "")

    _VOWEL_END_CHARS = frozenset("அஆஇஈஉஊஎஏஐஒஓஔாிீுூெேைொோௌ")
    _ROUND_VOWEL_CHARS = frozenset("உஊஒஓுூொோ")

    def _append_vowel_no_hiatus(indep_vowel: str) -> None:
        """Append standalone vowel with natural Tamil glide ('ய'/'வ') if previous syllable ended in a vowel."""
        if out and out[-1] and out[-1][-1] in _VOWEL_END_CHARS:
            prev_ch = out[-1][-1]
            v_sign_map = {"அ": "", "ஆ": "ா", "இ": "ி", "ஈ": "ீ", "உ": "ு", "ஊ": "ூ", "எ": "ெ", "ஏ": "ே", "ஐ": "ை", "ஒ": "ொ", "ஓ": "ோ"}
            sign = v_sign_map.get(indep_vowel)
            if sign is not None:
                glide = "வ" if (prev_ch in _ROUND_VOWEL_CHARS and indep_vowel in ("அ", "ஆ", "எ", "ஏ")) else "ய"
                out.append(glide + sign)
                return
        out.append(indep_vowel)

    while i < n:
        ph, stress = parsed[i]
        next_ph, next_stress = parsed[i + 1] if i + 1 < n else ("", None)
        next2_ph = parsed[i + 2][0] if i + 2 < n else ""

        # 1. Special coda clusters: syllabic `-ble` / `-ple` / `-tle` / `-dle` (`AH0 L` at end ONLY for `-le` spelling)
        if ph == "AH" and stress == 0 and next_ph == "L" and i + 2 == n:
            is_le_word = word.lower().endswith(("le", "les"))
            if out and out[-1].endswith(_TA_PULLI) and len(out[-1]) >= 2:
                out[-1] = out[-1][:-1] + ("ிள்" if is_le_word else "ல்")
            else:
                out.append("இள்" if is_le_word else "அல்")
            i += 2
            continue

        # 2. Consonant handling
        if ph not in _ARPABET_VOWELS:
            # Handle word-initial G/K + R before vowel (`greetings` -> `கிரீட்டிங்க்ஸ்`, `group` -> `குரூப்`)
            # so Ninada ta.onnx never drops the initial stop in bare `க்ரீ` clusters
            if i == 0 and ph in ("G", "K") and next_ph == "R" and next2_ph in _ARPABET_VOWELS:
                out.append("கு" if next2_ph in ("UW", "UH", "OW") else "கி")
                i += 1
                continue

            # Handle past-tense `-ted` / `-ded` (`wanted` -> `வான்டட்`, `connected` -> `கனெக்டட்`)
            if ph in ("T", "D") and next_ph == "IH" and next_stress == 0 and next2_ph == "D" and i + 3 == n:
                if (
                    ph == "T"
                    and i >= 1
                    and parsed[i - 1][0] in _ARPABET_VOWELS
                ):
                    out.append("ட்டட்")
                else:
                    out.append("டட்")
                i += 3
                continue

            # Handle `NG` cleanly: `ங்க்` before S/Z/L (`greetings` -> `கிரீட்டிங்க்ஸ்`, `Tanglish` -> `தாங்க்லிஷ்`)
            if ph == "NG":
                if next_ph in _ARPABET_VOWELS:
                    out.append("ங்க" + _TA_PULLI)
                elif next_ph in ("Z", "S", "L"):
                    out.append("ங்க்")
                elif next_ph in ("K", "G"):
                    out.append("ங்")
                else:
                    out.append("ங்")
                i += 1
                continue

            # Handle `CH` after a vowel as crisp `ட்ச்` (`watch` -> `வாட்ச்`, `match` -> `மேட்ச்`),
            # and after a consonant (`March`, `branch`, `bench`) as `ச்` (`மார்ச்`, `ப்ரான்ச்`)
            if ph == "CH" and i > 0 and next_ph not in _ARPABET_VOWELS:
                if parsed[i - 1][0] in _ARPABET_VOWELS:
                    out.append("ட்ச்")
                else:
                    out.append("ச்")
                i += 1
                continue

            c_base = _cons_base(ph, i)
            if not c_base:
                i += 1
                continue

            # Geminate medial voiceless stops after ANY vowel for crisp Indian-English voiceless /p/, /t/, /k/
            # (single intervocalic ட/ப/க in Tamil sounds voiced /d/, /b/, /g/ in Ninada ta.onnx!)
            # e.g. `greetings` -> `கிரீட்டிங்க்ஸ்`, `letter` -> `லெட்டர்`, `data` -> `டேட்டா`, `paper` -> `பேப்பர்`
            if (
                ph in ("P", "T", "K")
                and i >= 1
                and parsed[i - 1][0] in _ARPABET_VOWELS
                and next_ph in _ARPABET_VOWELS
            ):
                out.append(c_base + _TA_PULLI)

            # Check if followed by a vowel -> build உயிர்மெய் (CV syllable)
            if next_ph in _ARPABET_VOWELS:
                # Special `C + AW` (`about` -> `அபவுட்`, `cloud` -> `கிளவுட்`, `now` -> `நவ்`)
                if next_ph == "AW":
                    out.append(c_base + "வு" if i + 2 < n else c_base + "வ்")
                    i += 2
                    continue
                # Special `C + OY` (`voice` -> `வாய்ஸ்`, `point` -> `பாயிண்ட்`, `join` -> `ஜாய்ன்`)
                if next_ph == "OY":
                    out.append(c_base + "ாய்")
                    i += 2
                    continue
                # Special `C + ER` (`manager` -> `மேனேஜர்`, `world` -> `வேர்ல்ட்`, `anniversary` -> `அனிவர்சரி`)
                if next_ph == "ER":
                    if next2_ph in _ARPABET_VOWELS:
                        # ER followed by a vowel (e.g. `ER0 IY0` in anniversary/memory/delivery): keep 'ர' as onset of next vowel!
                        next2_sign = "ி" if (next2_ph == "IY" and parsed[i + 2][1] == 0) else _VOWEL_MAP.get(next2_ph, ("அ", ""))[1]
                        out.append(c_base + "ர" + next2_sign)
                        i += 3
                        continue
                    if next_stress == 1 and i + 2 < n and next2_ph not in _ARPABET_VOWELS:
                        # Stressed `ER1` before consonant (`world`, `term`, `learn`, `confirm`, `work`)
                        if ph == "W":
                            out.append("வேர்" if next2_ph == "L" else "வர்")
                        elif ph in ("T", "L", "S", "N", "P"):
                            out.append(c_base + "ெர்")
                        else:
                            out.append(c_base + "ர்")
                    else:
                        out.append(c_base + "ர்")
                    i += 2
                    continue
                # Special `C + IH + R` (`dear` -> `டியர்`, `clear` -> `கிளியர்`, `near` -> `நியர்`)
                if next_ph == "IH" and next2_ph == "R" and (i + 3 == n or parsed[i + 3][0] not in _ARPABET_VOWELS):
                    out.append(c_base + "ியர்")
                    i += 3
                    continue
                # Special `C + IY0` at end of word (`happy`, `daily`, `ready`, `quarterly`, `everyday` before D)
                if next_ph == "IY" and next_stress == 0 and next2_ph not in ("Z", "S"):
                    out.append(c_base + "ி")
                    i += 2
                    continue
                # Special `C + AE` in Indian English: `app`/`back`/`chat`/`plan`/`pack` -> `ஆ`/`ஏ`
                if next_ph == "AE":
                    # Before M/N/NG/K/G/S/T/D/V in multi-syllable words like `manager`, `cancel`, `bank`, `chat`
                    v_sign = "ே" if next2_ph in ("N", "M", "NG", "S", "Z", "SH", "V") else "ா"
                    out.append(_combine_cv(c_base, v_sign))
                    i += 2
                    continue
                # Special `C + AA` when unstressed or before N/M/L (`content` -> `கன்டென்ட்`, `policy` -> `பாலிசி`)
                if next_ph == "AA":
                    v_sign = "" if (next2_ph in ("N", "M") and i + 2 < n and word.lower().startswith(("con", "com"))) else "ா"
                    out.append(_combine_cv(c_base, v_sign))
                    i += 2
                    continue
                # Special `C + AH0` before `L` at word end (`readable` -> `ரீடபிள்`, `international` -> `இன்டர்னேஷனல்`)
                if next_ph == "AH" and next_stress == 0 and next2_ph == "L" and i + 3 == n:
                    is_le_word = word.lower().endswith(("le", "les"))
                    out.append(c_base + ("ிள்" if is_le_word else "ல்"))
                    i += 3
                    continue
                # Special `C + AH0` before `N/M` at word end (`button` -> `பட்டன்`, `system` -> `சிஸ்டம்`, `station` -> `ஸ்டேஷன்`)
                _, v_sign = _VOWEL_MAP.get(next_ph, ("அ", ""))
                out.append(_combine_cv(c_base, v_sign))
                i += 2
                continue

            # Consonant followed by another consonant or end of word -> add pulli (`்`)
            # Note: word-final `JH` -> `ட்ஜ்` (`knowledge` -> `நாலெட்ஜ்`, `page` -> `பேஜ்`)
            out.append(c_base + _TA_PULLI)
            i += 1
            continue

        # 3. Standalone vowel (word-initial or vowel-after-vowel hiatus)
        if ph == "AW":
            out.append("அவு" if i + 1 < n else "அவ்")
            i += 1
            continue
        if ph == "OY":
            out.append("ஆய்")
            i += 1
            continue
        if ph == "ER":
            out.append("அர்" if stress == 0 else "ஏர்")
            i += 1
            continue
        if ph == "IH" and next_ph == "R" and (i + 2 == n or next2_ph not in _ARPABET_VOWELS):
            out.append("இயர்")
            i += 2
            continue
        if ph == "IY" and stress == 0:
            _append_vowel_no_hiatus("இ")
            i += 1
            continue
        if ph == "AE":
            _append_vowel_no_hiatus("ஆ" if i == 0 and next_ph in ("P", "B", "K", "T", "D", "L", "R") else "ஏ")
            i += 1
            continue
        indep, _ = _VOWEL_MAP.get(ph, ("அ", ""))
        _append_vowel_no_hiatus(indep)
        i += 1

    result = "".join(out)
    # Clean any accidental double Aytham (slurs Ninada VITS)
    if result.count("ஃ") > 1:
        first_idx = result.find("ஃ")
        result = result[: first_idx + 1] + result[first_idx + 1 :].replace("ஃ", "")
    return result


def _lookup_cmu_phones(low: str) -> Optional[List[str]]:
    cmu = _get_cmudict()
    if not cmu:
        return None
    prons = cmu.get(low)
    if prons:
        return prons[0]
    return None


def _spell_acronym_tamil(token: str) -> str:
    return " ".join(_LETTER_NAMES_TA[ch] for ch in token.lower() if ch in _LETTER_NAMES_TA)


def transliterate_english_word_for_ninada(
    word: str,
    *,
    extra_lexicon: Optional[Dict[str, str]] = None,
    fallback_fn=None,
) -> str:
    """Convert ANY English or Tanglish word into natural, Ninada-calibrated Tamil script.

    Lookup priority:
      1. Uppercase acronym check (`IT`, `SSL`, `CPU`, `OTP`, `HTTP`, `API`, etc.)
      2. Curated Tanglish / Indian-English lexicon (`extra_lexicon` + `TANGLISH_LEXICON`)
      3. Hyphenated / possessive / CamelCase decomposition (preserving case for acronyms like `No-IP`)
      4. 126,052-word CMUdict ARPAbet -> Tamil phonetic synthesis (`arpabet_to_tamil`)
      5. Morphological suffix split (e.g. unseen `-ing`, `-ed`, `-s`, `-es`, `-ly`, `-ness`, `-able`, `-tion`)
      6. Clean fallback transliterator for coined proper nouns / non-English names
    """
    raw = (word or "").strip()
    if not raw:
        return ""
    # Normalize curly apostrophes to straight apostrophe for contraction lookup
    norm_ap = raw.replace("’", "'").replace("‘", "'")
    clean = norm_ap.strip("'")
    if not clean:
        return ""
    low = clean.lower()

    # 1. Exact uppercase acronym check BEFORE lowercase lookup (so 'IT' -> 'ஐ டி', while 'it' -> 'இட்')
    if clean.isupper() and (
        clean in _UPPERCASE_ACRONYMS
        or (2 <= len(clean) <= 4 and not re.search(r"[AEIOU]", clean))
    ):
        if low in TANGLISH_LEXICON and clean != "IT":
            return TANGLISH_LEXICON[low]
        return _spell_acronym_tamil(clean)

    # 2. Curated Indian-English / Tanglish lexicon (including contractions like "don't", "i'm", "it's")
    if extra_lexicon and low in extra_lexicon:
        return extra_lexicon[low]
    if low in TANGLISH_LEXICON:
        return TANGLISH_LEXICON[low]

    # 3. Hyphenated compounds (preserve original casing so 'No-IP' -> 'நோ ஐ பி', 'up-to-date' -> 'அப் டூ டேட்')
    if "-" in clean:
        parts = [
            transliterate_english_word_for_ninada(p, extra_lexicon=extra_lexicon, fallback_fn=fallback_fn)
            for p in clean.split("-")
            if p
        ]
        return " ".join(p for p in parts if p)

    # 4. English possessives ("Year's" -> "இயர்ஸ்", "Ragul's" -> "ராகுல்ஸ்")
    if low.endswith("'s") and len(clean) > 2:
        base = transliterate_english_word_for_ninada(clean[:-2], extra_lexicon=extra_lexicon, fallback_fn=fallback_fn)
        return f"{base}ஸ்" if base else ""

    # 5. CamelCase brand/code identifiers ('LiveKit', 'FastAPI', 'SendGrid', 'MailChimp', 'WebSocket')
    if re.search(r"[a-z][A-Z]", clean):
        camel_parts = re.sub(r"([a-z])([A-Z])", r"\1 \2", clean).split()
        if len(camel_parts) > 1:
            return " ".join(
                transliterate_english_word_for_ninada(p, extra_lexicon=extra_lexicon, fallback_fn=fallback_fn)
                for p in camel_parts
                if p
            )

    # 6. Direct 126,052-word CMUdict ARPAbet -> Tamil synthesis!
    phones = _lookup_cmu_phones(low)
    if phones:
        ta = arpabet_to_tamil(phones, word=low)
        if ta:
            return ta

    # 7. Morphological stem lookup in CMUdict for inflected/prefixed words not listed verbatim
    _INDEP_TO_SIGN = {"அ": "", "ஆ": "ா", "இ": "ி", "ஈ": "ீ", "உ": "ு", "ஊ": "ூ", "எ": "ெ", "ஏ": "ே", "ஐ": "ை", "ஒ": "ொ", "ஓ": "ோ"}
    for suf, ta_suf in (
        ("ingly", "இங்லி"),
        ("ness", "னெஸ்"),
        ("less", "லெஸ்"),
        ("ment", "மென்ட்"),
        ("able", "அபிள்"),
        ("ible", "இபிள்"),
        ("tion", "ஷன்"),
        ("sion", "ஷன்"),
        ("ing", "இங்"),
        ("ies", "ீஸ்"),
        ("ed", "ட்"),
        ("ly", "லி"),
        ("es", "ஸ்"),
        ("s", "ஸ்"),
    ):
        if len(low) > len(suf) + 2 and low.endswith(suf):
            stem = low[: -len(suf)]
            stem_phones = _lookup_cmu_phones(stem) or _lookup_cmu_phones(stem + "e")
            if stem_phones:
                stem_ta = arpabet_to_tamil(stem_phones, word=stem)
                if stem_ta:
                    if ta_suf == "ீஸ்" and stem_ta.endswith(_TA_PULLI) and len(stem_ta) >= 2:
                        stem_ta = stem_ta[:-1]
                    elif stem_ta.endswith(_TA_PULLI) and len(stem_ta) >= 2 and ta_suf and ta_suf[0] in _INDEP_TO_SIGN:
                        stem_ta = stem_ta[:-1] + _INDEP_TO_SIGN[ta_suf[0]]
                        ta_suf = ta_suf[1:]
                    return f"{stem_ta}{ta_suf}"

    # 8. Prefix split for un-/re-/pre-/auto-/micro-/multi-/non- compounds
    for pref, ta_pref in (
        ("un", "அன்"),
        ("re", "ரீ"),
        ("pre", "ப்ரீ"),
        ("auto", "ஆட்டோ"),
        ("multi", "மல்டி"),
        ("micro", "மைக்ரோ"),
        ("non", "நான்"),
        ("sub", "சப்"),
    ):
        if len(low) > len(pref) + 3 and low.startswith(pref):
            rest = low[len(pref) :]
            rest_ta = TANGLISH_LEXICON.get(rest)
            if not rest_ta:
                rest_phones = _lookup_cmu_phones(rest)
                if rest_phones:
                    rest_ta = arpabet_to_tamil(rest_phones, word=rest)
            if rest_ta:
                if ta_pref.endswith(_TA_PULLI) and rest_ta and rest_ta[0] in _INDEP_TO_SIGN:
                    return f"{ta_pref} {rest_ta}"
                return f"{ta_pref}{rest_ta}"

    # 9. Clean fallback transliterator for unseen proper nouns / Indian names
    if fallback_fn is not None:
        return str(fallback_fn(clean))
    return clean
