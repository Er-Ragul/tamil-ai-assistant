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
from typing import Dict, List, Optional, Set, Tuple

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
    "tb": "டி பி",
    "usage": "யூசேஜ்",
    "use": "யூஸ்",
    "used": "யூஸ்டு",
    "core": "கோர்",
    "cores": "கோர்ஸ்",
    "disk": "டிஸ்க்",
    "space": "ஸ்பேஸ்",
    "storage": "ஸ்டோரேஜ்",
    "memory": "மெமரி",
    "system": "சிஸ்டம்",
    "metrics": "மெட்ரிக்ஸ்",
    "approval": "அப்ரூவல்",
    "approve": "அப்ரூவ்",
    "approved": "அப்ரூவ்டு",
    "command": "கமாண்ட்",
    "commands": "கமாண்ட்ஸ்",
    "run": "ரன்",
    "execute": "எக்ஸிக்யூட்",
    "executed": "எக்ஸிக்யூட்டட்",
    "directory": "டைரக்டரி",
    "folder": "ஃபோல்டர்",
    "package": "பேக்கேஜ்",
    "install": "இன்ஸ்டால்",
    "uninstall": "அன்இன்ஸ்டால்",
    "delete": "டெலீட்",
    "output": "அவுட்புட்",
    "screen": "ஸ்கிரீன்",
    "exit": "எக்ஸிட்",
    "code": "கோடு",
    "timeout": "டைம் அவுட்",
    "fail": "ஃபெயில்",
    "failed": "ஃபெயில்டு",
    "successfully": "சக்சஸ்ஃபுல்லா",
    "complete": "கம்ப்ளீட்",
    "mkdir": "எம் கே டி ஐ ஆர்",
    "sudo": "சூடோ",
    "apt": "ஆப்ட்",
    "pip": "பிப்",
    "npm": "என் பி எம்",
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
    "modify": "மாடிபை",
    "modified": "மாடிபைட்",
    "already": "ஆல்ரெடி",
    "basically": "பேசிக்கலி",
    "definitely": "டெபனிட்லி",
    "immediately": "இம்மீடியட்லி",
    "possible": "பாசிபிள்",
    "schedule": "ஷெட்யூல்",
    "scheduled": "ஷெட்யூல்ட்",
    "original": "ஒரிஜினல்",
    "previous": "பிரீவியஸ்",
    "current": "கரண்ட்",
    "selected": "செலக்டட்",
    "select": "செலக்ட்",
    "choose": "சூஸ்",
    "option": "ஆப்ஷன்",
    "options": "ஆப்ஷன்ஸ்",
    "upset": "அப்செட்",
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
    "infection": "இன்பெக்ஷன்",
    "injection": "இன்ஜெக்ஷன்",
    "discharge": "டிஸ்சார்ஜ்",
    "admission": "அட்மிஷன்",
    "admit": "அட்மிட்",
    "urgent": "அர்ஜென்ட்",
    "normal": "நார்மல்",
    "regular": "ரெகுலர்",
    "routine": "ரூட்டீன்",
    "private": "பிரைவேட்",
    "personal": "பர்சனல்",
    "review": "ரிவியூ",
    "counter": "கவுண்டர்",
    "queue": "க்யூ",
    "waiting": "வெயிட்டிங்",
    "payment": "பேமென்ட்",
    "receipt": "ரசீட்",
    "discount": "டிஸ்கவுண்ட்",
    "package": "பேக்கேஜ்",
    "gastric": "கேஸ்ட்ரிக்",
    "acidity": "அசிடிட்டி",
    "ulcer": "அல்சர்",
    "vomiting": "வாமிட்டிங்",
    "nausea": "நாசியா",
    "dizziness": "டிசினெஸ்",
    "weakness": "வீக்னெஸ்",
    "swelling": "ஸ்வெல்லிங்",
    "fracture": "பிராக்சர்",
    "syrup": "சிரப்",
    "ointment": "ஆயின்ட்மென்ட்",
    "capsule": "கேப்சூல்",
    "dosage": "டோசேஜ்",
    "dose": "டோஸ்",
    "valid": "வேலிட்",
    "invalid": "இன்வேலிட்",
    "expired": "எக்ஸ்பயர்ட்",
    "pending": "பெண்டிங்",
    "completed": "கம்ப்ளீட்டட்",
    "failed": "பெயில்ட்",
    "success": "சக்சஸ்",
    "error": "எரர்",
    "audible": "ஆடிபிள்",
    "single": "சிங்கிள்",
    "multiple": "மல்டிபிள்",
    "both": "போத்",
    "same": "சேம்",
    "early": "ஏர்லி",
    "late": "லேட்",
    "double": "டபுள்",
    "triple": "ட்ரிபிள்",
    "remove": "ரிமூவ்",
    "delete": "டெலீட்",
    "create": "கிரியேட்",
    "postpone": "போஸ்ட்போன்",
    "prepone": "பிரீபோன்",
    "unavailable": "அன்அவைலபிள்",
    "busy": "பிஸி",
    "done": "டன்",
    "mistake": "மிஸ்டேக்",
    "incorrect": "இன்கரெக்ட்",
    "exact": "எக்ஸாக்ட்",
    "exactly": "எக்ஸாக்ட்லி",
    "really": "ரியலி",
    "later": "லேட்டர்",
    "soon": "சூன்",
    "directly": "டைரக்ட்லி",
    "together": "டுகெதர்",
    "kindly": "கைண்ட்லி",
    "goodbye": "குட்பை",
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
    "multi": "மல்டி",
    "speciality": "ஸ்பெஷாலிட்டி",
    "specialty": "ஸ்பெஷாலிட்டி",
    "multispeciality": "மல்டி ஸ்பெஷாலிட்டி",
    "multispecialty": "மல்டி ஸ்பெஷாலிட்டி",
    "rahul": "ராகுல்",
    "doctor": "டாக்டர்",
    "appointment": "அப்பாயிண்ட்மென்ட்",
    "booking": "புக்கிங்",
    "book": "புக்",
    "booked": "புக்ட்",
    "confirm": "கன்பார்ம்",
    "confirmed": "கன்பார்ம்",
    "confirmation": "கன்பர்மேஷன்",
    "cancel": "கேன்சல்",
    "cancelled": "கேன்சல்ட்",
    "canceled": "கேன்சல்ட்",
    "cancelling": "கேன்சலிங்",
    "cancellation": "கேன்சலேஷன்",
    "reschedule": "ரீஷெட்யூல்",
    "rescheduled": "ரீஷெட்யூல்ட்",
    "rescheduling": "ரீஷெட்யூலிங்",
    "revoke": "ரிவோக்",
    "revoked": "ரிவோக்",
    "revoking": "ரிவோக்கிங்",
    "restore": "ரீஸ்டோர்",
    "restored": "ரீஸ்டோர்",
    "active": "ஆக்டிவ்",
    "registered": "ரெஜிஸ்டர்ட்",
    "register": "ரெஜிஸ்டர்",
    "server": "சர்வர்",
    "connect": "கனெக்ட்",
    "connected": "கனெக்டட்",
    "technical": "டெக்னிக்கல்",
    "reception": "ரிசெப்ஷன்",
    "process": "பிராசஸ்",
    "processing": "பிராசசிங்",
    "request": "ரிக்வெஸ்ட்",
    "update": "அப்டேட்",
    "updated": "அப்டேட்டட்",
    "instead": "இன்ஸ்டெட்",
    "digit": "டிஜிட்",
    "digits": "டிஜிட்ஸ்",
    "perfect": "பெர்பெக்ட்",
    "actual": "ஆக்சுவல்",
    "actually": "ஆக்சுவலி",
    "dentist": "டென்டிஸ்ட்",
    "toothache": "டூத் ஏக்",
    "rheumatoid": "ருமட்டாய்ட்",
    "you're": "யுவர்",
    "your": "யுவர்",
    "january": "ஜனவரி",
    "february": "பிப்ரவரி",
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
    "monday": "மண்டே",
    "tuesday": "ட்யூஸ்டே",
    "wednesday": "வெட்னஸ்டே",
    "thursday": "தர்ஸ்டே",
    "friday": "ஃப்ரைடே",
    "saturday": "சாட்டர்டே",
    "sunday": "சண்டே",
    "correct": "கரெக்ட்",
    "verify": "வெரிபை",
    "check": "செக்",
    "details": "டீடெயில்ஸ்",
    "detail": "டீடெயில்",
    "patient": "பேஷண்ட்",
    "name": "நேம்",
    "age": "ஏஜ்",
    "issue": "இஷ்யூ",
    "issues": "இஷ்யூஸ்",
    "reason": "ரீசன்",
    "symptom": "சிம்டம்",
    "symptoms": "சிம்டம்ஸ்",
    "checkup": "செக்கப்",
    "emergency": "எமர்ஜென்சி",
    "ward": "வார்டு",
    "ambulance": "ஆம்புலன்ஸ்",
    "call": "கால்",
    "fever": "பீவர்",
    "headache": "ஹெடேக்",
    "cold": "கோல்ட்",
    "cough": "காப்",
    "pain": "பெயின்",
    "stomach": "ஸ்டமக்",
    "knee": "நீ",
    "joint": "ஜாயிண்ட்",
    "back": "பேக்",
    "tooth": "டூத்",
    "dental": "டென்டல்",
    "throat": "த்ரோட்",
    "skin": "ஸ்கின்",
    "allergy": "அலர்ஜி",
    "sugar": "சுகர்",
    "bp": "பி பி",
    "medicine": "மெடிசின்",
    "medicines": "மெடிசின்ஸ்",
    "general": "ஜெனரல்",
    "internal": "இன்டர்னல்",
    "department": "டிபார்ட்மென்ட்",
    "departments": "டிபார்ட்மென்ட்ஸ்",
    "specialist": "ஸ்பெஷலிஸ்ட்",
    "specialists": "ஸ்பெஷலிஸ்ட்",
    "consultation": "கன்சல்டேஷன்",
    "consult": "கன்சல்ட்",
    "heart": "ஹார்ட்",
    "cardiac": "கார்டியாக்",
    "cardiology": "கார்டியாலஜி",
    "cardiologist": "கார்டியாலஜிஸ்ட்",
    "gynaecology": "கைனகாலஜி",
    "gynecology": "கைனகாலஜி",
    "gynaecologist": "கைனகாலஜிஸ்ட்",
    "gynecologist": "கைனகாலஜிஸ்ட்",
    "gynae": "கைனி",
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
    "nephrology": "நெப்ராலஜி",
    "nephrologist": "நெப்ராலஜிஸ்ட்",
    "otorhinolaryngology": "ஓட்டோரைனோலாரிங்காலஜி",
    "ent": "இ என் டி",
    "neurology": "நியூராலஜி",
    "neurologist": "நியூராலஜிஸ்ட்",
    "neurosurgery": "நியூரோசர்ஜரி",
    "neurosurgeon": "நியூரோசர்ஜன்",
    "neuro": "நியூரோ",
    "spine": "ஸ்பைன்",
    "spinal": "ஸ்பைனல்",
    "surgery": "சர்ஜரி",
    "surgeon": "சர்ஜன்",
    "physician": "பிசிஷியன்",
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
    "ophthalmology": "ஆப்தால்மாலஜி",
    "ophthalmologist": "ஆப்தால்மாலஜிஸ்ட்",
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
    "physiotherapy": "பிசியோதெரபி",
    "menstruation": "மென்ஸ்ட்ருவேஷன்",
    "pregnancy": "பிரக்னன்சி",
    "dialysis": "டயாலிசிஸ்",
    # Hospital doctor roster names (accurate Tamil phonetics)
    "arun": "அருண்",
    "prasath": "பிரசாத்",
    "prasad": "பிரசாத்",
    "manjula": "மஞ்சுளா",
    "ananthasamy": "ஆனந்தசாமி",
    "anantha": "ஆனந்த",
    "kumar": "குமார்",
    "raghavendran": "ராகவேந்திரன்",
    "veerappan": "வீரப்பன்",
    "suresh": "சுரேஷ்",
    "sivabackiya": "சிவபாக்கியா",
    "bindu": "பிந்து",
    "bindhu": "பிந்து",
    "subramanian": "சுப்பிரமணியன்",
    "karthikeyan": "கார்த்திகேயன்",
    "rajesh": "ராஜேஷ்",
    "samuel": "சாமுவேல்",
    "ajit": "அஜித்",
    "ajith": "அஜித்",
    "george": "ஜார்ஜ்",
    "bharath": "பரத்",
    "bharat": "பரத்",
    "vishwanathan": "விஸ்வநாதன்",
    "viswanathan": "விஸ்வநாதன்",
    "siddharthan": "சித்தார்த்தன்",
    "sidharthan": "சித்தார்த்தன்",
    "nagesh": "நாகேஷ்",
    "chandra": "சந்திரா",
    "robert": "ராபர்ட்",
    "wilson": "வில்சன்",
    "lakshmanan": "லட்சுமணன்",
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
    "modify": "மாடிபை",
    "modified": "மாடிபைட்",
    "already": "ஆல்ரெடி",
    "basically": "பேசிக்கலி",
    "definitely": "டெபனிட்லி",
    "immediately": "இம்மீடியட்லி",
    "possible": "பாசிபிள்",
    "schedule": "ஷெட்யூல்",
    "scheduled": "ஷெட்யூல்ட்",
    "original": "ஒரிஜினல்",
    "previous": "பிரீவியஸ்",
    "current": "கரண்ட்",
    "selected": "செலக்டட்",
    "select": "செலக்ட்",
    "choose": "சூஸ்",
    "option": "ஆப்ஷன்",
    "options": "ஆப்ஷன்ஸ்",
    "upset": "அப்செட்",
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
    "infection": "இன்பெக்ஷன்",
    "injection": "இன்ஜெக்ஷன்",
    "discharge": "டிஸ்சார்ஜ்",
    "admission": "அட்மிஷன்",
    "admit": "அட்மிட்",
    "urgent": "அர்ஜென்ட்",
    "normal": "நார்மல்",
    "regular": "ரெகுலர்",
    "routine": "ரூட்டீன்",
    "private": "பிரைவேட்",
    "personal": "பர்சனல்",
    "review": "ரிவியூ",
    "counter": "கவுண்டர்",
    "queue": "க்யூ",
    "waiting": "வெயிட்டிங்",
    "payment": "பேமென்ட்",
    "receipt": "ரசீட்",
    "discount": "டிஸ்கவுண்ட்",
    "package": "பேக்கேஜ்",
    "gastric": "கேஸ்ட்ரிக்",
    "acidity": "அசிடிட்டி",
    "ulcer": "அல்சர்",
    "vomiting": "வாமிட்டிங்",
    "nausea": "நாசியா",
    "dizziness": "டிசினெஸ்",
    "weakness": "வீக்னெஸ்",
    "swelling": "ஸ்வெல்லிங்",
    "fracture": "பிராக்சர்",
    "syrup": "சிரப்",
    "ointment": "ஆயின்ட்மென்ட்",
    "capsule": "கேப்சூல்",
    "dosage": "டோசேஜ்",
    "dose": "டோஸ்",
    "valid": "வேலிட்",
    "invalid": "இன்வேலிட்",
    "expired": "எக்ஸ்பயர்ட்",
    "pending": "பெண்டிங்",
    "completed": "கம்ப்ளீட்டட்",
    "failed": "பெயில்ட்",
    "success": "சக்சஸ்",
    "error": "எரர்",
    "audible": "ஆடிபிள்",
    "single": "சிங்கிள்",
    "multiple": "மல்டிபிள்",
    "both": "போத்",
    "same": "சேம்",
    "early": "ஏர்லி",
    "late": "லேட்",
    "double": "டபுள்",
    "triple": "ட்ரிபிள்",
    "remove": "ரிமூவ்",
    "delete": "டெலீட்",
    "create": "கிரியேட்",
    "postpone": "போஸ்ட்போன்",
    "prepone": "பிரீபோன்",
    "unavailable": "அன்அவைலபிள்",
    "busy": "பிஸி",
    "done": "டன்",
    "mistake": "மிஸ்டேக்",
    "incorrect": "இன்கரெக்ட்",
    "exact": "எக்ஸாக்ட்",
    "exactly": "எக்ஸாக்ட்லி",
    "really": "ரியலி",
    "later": "லேட்டர்",
    "soon": "சூன்",
    "directly": "டைரக்ட்லி",
    "together": "டுகெதர்",
    "kindly": "கைண்ட்லி",
    "goodbye": "குட்பை",
    "tablet": "டேப்லெட்",
    "tablets": "டேப்லெட்ஸ்",
    "suggest": "சஜெஸ்ட்",
    "prescribe": "பிரஸ்கிரைப்",
    "health": "ஹெல்த்",
    "number": "நம்பர்",
    "contact": "காண்டாக்ட்",
    "daily": "டெய்லி",
    "open": "ஓப்பன்",
    "close": "க்ளோஸ்",
    "closed": "க்ளோஸ்",
    "timing": "டைமிங்",
    "timings": "டைமிங்ஸ்",
    "hour": "ஹவர்",
    "hours": "ஹவர்ஸ்",
    "clear": "க்ளியர்",
    "change": "சேஞ்ச்",
    "wrong": "ராங்",
    "repeat": "ரிப்பீட்",
    "slowly": "ஸ்லோவா",
    "take": "டேக்",
    "care": "கேர்",
    "sure": "ஷ்யூர்",
    "fine": "பைன்",
    "great": "கிரேட்",
    "ready": "ரெடி",
    "wait": "வெயிட்",
    "minute": "மினிட்",
    "minutes": "மினிட்ஸ்",
    "second": "செகண்ட்",
    "seconds": "செகண்ட்ஸ்",
    "free": "ஃப்ரீ",
    "slot": "ஸ்லாட்",
    "available": "அவைலபிள்",
    "availability": "அவைலபிலிட்டி",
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


def _split_phone_digits_for_tamil_tts(digits: str) -> List[str]:
    """Group phone digits into natural spoken Tamil breath chunks (5+5 for 10-digit Indian numbers).

    Also shifts/splits boundaries if a chunk ends with two identical adjacent digits (e.g. '...00', '...22')
    because Pocket TTS FlowLM occasionally echoes a clause-final repeated digit word.
    """
    if len(digits) == 10:
        groups = [digits[:5], digits[5:]]
    elif len(digits) > 5:
        mid = len(digits) // 2
        groups = [digits[:mid], digits[mid:]]
    else:
        groups = [digits]

    i = 0
    while i < len(groups):
        g = groups[i]
        if len(g) >= 2 and g[-1] == g[-2]:
            if i + 1 < len(groups):
                groups[i] = g[:-1]
                groups[i + 1] = g[-1] + groups[i + 1]
                continue
            groups[i] = g[:-1]
            groups.insert(i + 1, g[-1])
            continue
        i += 1
    return [g for g in groups if g]


def format_phone_digits_for_tamil_tts(
    digits: str,
    *,
    include_plus91: bool = False,
    phone_lang: str = "ta",
) -> str:
    """Render a 7-12 digit phone number into spoken Tamil or English-in-Tamil digit clauses separated by '|' breath markers.

    - phone_lang == "ta": natural Tamil digits ("ஏழு பூஜ்யம் ஒன்று பூஜ்யம் ஆறு | இரண்டு மூன்று நான்கு எட்டு இரண்டு")
    - phone_lang == "en": natural Indian-English digits in Tamil script ("செவன் ஜீரோ ஒன் ஜீரோ சிக்ஸ் | டூ த்ரீ போர் எய்ட் டூ")
      so the assistant matches the language in which the caller recited their phone number without a jarring voice switch!
    """
    groups = _split_phone_digits_for_tamil_tts(digits)
    if phone_lang == "en":
        spoken_groups = [" ".join(_ENGLISH_DIGITS_TAMIL[d] for d in g) for g in groups]
        if include_plus91:
            spoken_groups.insert(0, "பிளஸ் நைன் ஒன்")
    else:
        spoken_groups = [" ".join(_ONES[int(d)] for d in g) for g in groups]
        if include_plus91:
            spoken_groups.insert(0, "பிளஸ் ஒன்பது ஒன்று")
    return " | " + " | ".join(spoken_groups) + " | "


def _replace_number_match(match: re.Match[str], *, phone_lang: str = "ta") -> str:
    token = match.group(0)
    if "." in token:
        parts = token.split(".", 1)
        left = number_to_tamil(int(parts[0])) if parts[0].isdigit() else ""
        right = " ".join(_ONES[int(d)] for d in parts[1] if d.isdigit())
        return f"{left} புள்ளி {right}".strip()
    if token.isdigit():
        val = int(token)
        # Phone-length digit strings (7+ digits) pronounce digit-by-digit matching user's Tamil/English style
        if len(token) >= 7:
            return format_phone_digits_for_tamil_tts(token, phone_lang=phone_lang)
        if (len(token) > 1 and token.startswith("0")) or len(token) > 5:
            return " ".join(_ONES[int(d)] for d in token)
        return number_to_tamil(val)
    return token


def _replace_latin_match(match: re.Match[str]) -> str:
    return transliterate_latin_word(match.group(0))


_TAMIL_UNICODE_DIGITS = str.maketrans("௦௧௨௩௪௫௬௭௮௯０１２３４５６７８９", "01234567890123456789")

# Grouped phone numbers like "+91 98765 43210", "98765-43210", "987-654-3210"
_GROUPED_PHONE_RE = re.compile(r"(?<!\d)(\+91[\s\-]*)?(\d{3,5}(?:[\s\-]+\d{2,5}){1,3})(?!\d)")


def _replace_grouped_phone(match: re.Match[str], *, phone_lang: str = "ta") -> str:
    prefix = match.group(1) or ""
    body = match.group(2)
    digits = re.sub(r"\D", "", body)
    # Only treat as a grouped phone number if total digits is 7..12
    if len(digits) < 7 or len(digits) > 12:
        return match.group(0)
    # Don't mangle DD-MM-YYYY or YYYY-MM-DD dates
    if re.fullmatch(r"\d{2}-\d{2}-\d{4}|\d{4}-\d{2}-\d{2}", body.strip()):
        return match.group(0)
    return format_phone_digits_for_tamil_tts(digits, include_plus91=bool(prefix), phone_lang=phone_lang)


def expand_numbers_for_tamil_tts(text: str, *, phone_lang: str = "ta") -> str:
    """Convert ALL numeric formats (standalone, Tamil-attached like 30வயசு / 108க்கு, phone numbers,
    decimals, times, percentages, comma numbers, Tamil numerals) into spoken Tamil words for TTS."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text).translate(_TAMIL_UNICODE_DIGITS)

    # 1. Percentages (e.g. 25%, 100 %)
    s = re.sub(r"(?<!\d)(\d+)\s*%", lambda m: f" {number_to_tamil(int(m.group(1)))} சதவீதம் ", s)

    # 2. Times (e.g. 10:30, 9:00; avoid duplicating 'மணி' when text already says '10:30 மணிக்கு')
    def _replace_time(m: re.Match[str]) -> str:
        hr = int(m.group(1))
        mn = int(m.group(2))
        has_mani = bool(m.group(3))
        if has_mani:
            if mn == 0:
                return f" {number_to_tamil(hr)} {m.group(3)}"
            return f" {number_to_tamil(hr)} {number_to_tamil(mn)} {m.group(3)}"
        if mn == 0:
            return f" {number_to_tamil(hr)} மணி "
        return f" {number_to_tamil(hr)} மணி {number_to_tamil(mn)} நிமிடம் "

    s = re.sub(r"(?<!\d)(\d{1,2}):(\d{2})(?:\s*(மணி\S*))?(?!\d)", _replace_time, s)

    # 3. Grouped/spaced/hyphenated phone numbers (+91 98765 43210, 98765-43210, 987 654 3210)
    s = _GROUPED_PHONE_RE.sub(lambda m: _replace_grouped_phone(m, phone_lang=phone_lang), s)

    # 4. Comma-formatted integers (e.g. 1,500 -> 1500, 10,000 -> 10000)
    s = re.sub(r"(?<!\d)\d{1,3}(?:,\d{2,3})+(?!\d)", lambda m: m.group(0).replace(",", ""), s)

    # 5. Any remaining number — including numbers directly attached to Tamil suffixes (30வயசு, 108க்கு, 10மணிக்கு)
    s = re.sub(r"(?<!\d)\d+(?:\.\d+)?(?!\d)", lambda m: f" {_replace_number_match(m, phone_lang=phone_lang)} ", s)
    return re.sub(r"\s+", " ", s).strip()


_PURE_TAMIL_DIGIT_WORDS = frozenset({
    "பூஜ்ஜியம்", "பூஜ்யம்", "பூச்சியம்", "சைபர்",
    "ஒன்று", "ஒன்னு", "ஒண்ணு", "ஒண்னு",
    "இரண்டு", "ரெண்டு", "ரென்டு",
    "மூன்று", "மூணு", "மூனு",
    "நான்கு", "நாலு",
    "ஐந்து", "அஞ்சு", "அஞ்சி",
    "ஆறு", "ஆரு",
    "ஏழு", "ஏலு",
    "எட்டு",
    "ஒன்பது", "ஒம்போது", "ஒன்போது", "ஒம்பது",
})

_ENGLISH_OR_TANGLISH_DIGIT_WORDS = frozenset({
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "double", "triple",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "ஜீரோ", "சீரோ", "ஜிரோ", "ஜெரோ", "ஜெரொ", "ஸீரோ", "சிரோ",
    "ஒன்", "வன்", "டூ", "டு", "டூவ்", "த்ரீ", "திரீ", "திறீ", "த்ரி",
    "போர்", "ஃபோர்", "ஃபார்", "பைவ்", "ஃபைவ்", "பைப்", "ஃபைப்",
    "சிக்ஸ்", "ஸிக்ஸ்", "சிக்சு", "சிக்ஸ", "செவன்", "ஸெவன்", "செவென்", "சவன்",
    "எய்ட்", "எயிட்", "எய்டு", "ஏய்ட்", "ஏட்", "ஏஐட்", "ஏயிட்", "ஏயட்", "எயட்", "எட்", "ஏ்",
    "நைன்", "நயன்", "நைனு", "நீன்", "நய்ன்", "நாயன்", "நைன", "நன்", "நின்",
    "டபுள்", "டபில்", "டபிள்", "டபள்", "டப்ள்", "டோபள்", "ட்ரிபிள்",
    "டென்", "ட்வென்டி", "தர்டி", "பார்டி", "ஃபார்டி", "பிப்டி", "ஃபிஃப்டி", "சிக்ஸ்டி", "செவன்டி", "எய்டி", "நைன்டி",
})

ENGLISH_INITIAL_TO_TAMIL: Dict[str, str] = {
    "a": "ஏ", "b": "பீ", "c": "சீ", "d": "டீ", "e": "ஈ", "f": "எஃப்",
    "g": "ஜீ", "h": "ஹெச்", "i": "ஐ", "j": "ஜே", "k": "கே", "l": "எல்",
    "m": "எம்", "n": "என்", "o": "ஓ", "p": "பீ", "q": "க்யூ", "r": "ஆர்",
    "s": "எஸ்", "t": "டீ", "u": "யூ", "v": "வீ", "w": "டபிள்யூ",
    "x": "எக்ஸ்", "y": "வை", "z": "ஸெட்",
}

_INITIAL_PREFIX_RE = re.compile(
    r"(?<![A-Za-z\u0B80-\u0BFF])([A-Za-z])\.(?:\s*(?=[A-Za-z\u0B80-\u0BFF]))"
)
_BARE_INITIAL_BEFORE_NAME_RE = re.compile(
    r"(?<![A-Za-z\u0B80-\u0BFF])([A-Z])\s+(?=[A-Z][a-z]{2,}|[\u0B80-\u0BFF]{2,})"
)
_TAMIL_INITIAL_DOT_RE = re.compile(
    r"(?<![\u0B80-\u0BFF])(ஏ|பீ|சீ|டீ|ஈ|எஃப்|ஜீ|ஹெச்|ஐ|ஜே|கே|எல்|எம்|என்|ஓ|க்யூ|ஆர்|எஸ்|யூ|வீ|டபிள்யூ|எக்ஸ்|வை|ஸெட்)\.\s*(?=[\u0B80-\u0BFF])"
)
_TRAILING_INITIAL_RE = re.compile(
    r"(?<=[A-Za-z\u0B80-\u0BFF]{2})\s+([A-Z])\.?(?=(?:\s*(?:[,.)\]?!\d]|$|\(|[\u0B80-\u0BFF]|\b(?:doctor|டாக்டர்)\b)|-[\u0B80-\u0BFF]))"
)


def expand_initials_for_tamil_tts(text: str) -> str:
    """Convert leading and trailing person name initials ('V. பானு', 'S. K. Rahul', 'Dr. Manjula S', 'Dr. Bharath G')
    into crisp spoken Tamil with a natural short pause."""
    if not text:
        return text
    s = _INITIAL_PREFIX_RE.sub(lambda m: f"{ENGLISH_INITIAL_TO_TAMIL[m.group(1).lower()]}, ", text)
    s = _TRAILING_INITIAL_RE.sub(lambda m: f", {ENGLISH_INITIAL_TO_TAMIL[m.group(1).lower()]}", s)
    s = _BARE_INITIAL_BEFORE_NAME_RE.sub(lambda m: f"{ENGLISH_INITIAL_TO_TAMIL[m.group(1).lower()]}, ", s)
    s = _TAMIL_INITIAL_DOT_RE.sub(lambda m: f"{m.group(1)}, ", s)
    return s


def detect_spoken_phone_language(raw_stt_text: str) -> str | None:
    """Detect whether the caller recited a phone number in Tamil ('ta') or English ('en') digits.

    Inspects the raw STT transcript BEFORE spoken-number-to-digit normalization.
    Supports both single-digit Tamil ('ஏழு பூஜ்யம்...') and formal Tamil pairs ('எழுபது பத்து அறுவத்தி இரண்டு...').
    Returns 'ta', 'en', or None if the utterance does not contain a phone-length digit sequence.
    """
    if not raw_stt_text or not raw_stt_text.strip():
        return None
    s = unicodedata.normalize("NFC", raw_stt_text).translate(_TAMIL_UNICODE_DIGITS)
    s = re.sub(
        r"\b(zero|one|two|three|four|five|six|seven|eight|nine)-(zero|one|two|three|four|five|six|seven|eight|nine)\b",
        r"\1 \2",
        s,
        flags=re.IGNORECASE,
    )
    ta_count = 0
    en_word_count = 0
    raw_digit_count = 0
    for tok in s.split():
        clean = tok.strip(".,!?;:\"'()[]+").lower()
        if not clean:
            continue
        digits_only = clean.replace("-", "")
        if digits_only.isdigit():
            # Parakeet converts English digits (and occasionally spoken Tamil tens like "10", "3482") to ASCII
            raw_digit_count += len(digits_only)
        elif clean in _PURE_TAMIL_DIGIT_WORDS:
            ta_count += 1
        elif clean in _ENGLISH_OR_TANGLISH_DIGIT_WORDS:
            en_word_count += 1
        elif (
            clean in _SPOKEN_TEENS
            or clean in _SPOKEN_TENS_STANDALONE
            or clean in _SPOKEN_SANDHI_COMPOUNDS
            or clean in _SPOKEN_HUNDREDS
        ):
            ta_count += 2
        elif clean in _SPOKEN_THOUSANDS:
            ta_count += 4
        elif clean in _SPOKEN_TENS_COMBINE:
            ta_count += 1

    total = ta_count + en_word_count + raw_digit_count
    if total < 5:
        return None
    # Parakeet never emits Tamil number words when caller speaks English digits;
    # if any Tamil number words appear without spoken English digit words, caller spoke Tamil!
    if ta_count >= 2 and en_word_count == 0:
        return "ta"
    return "ta" if ta_count >= (en_word_count + raw_digit_count) else "en"


# ---------------------------------------------------------------------------
# Spoken Tamil / Tanglish / English Number -> Numeric Digit Parser (for STT -> LLM)
# ---------------------------------------------------------------------------

_SPOKEN_SINGLE_DIGITS: Dict[str, int] = {
    # Tamil (standard + colloquial)
    "பூஜ்ஜியம்": 0, "பூஜ்யம்": 0, "பூச்சியம்": 0, "சைபர்": 0,
    "ஒன்று": 1, "ஒன்னு": 1, "ஒண்ணு": 1, "ஒண்னு": 1,
    "இரண்டு": 2, "ரெண்டு": 2, "ரென்டு": 2,
    "மூன்று": 3, "மூணு": 3, "மூனு": 3,
    "நான்கு": 4, "நாலு": 4,
    "ஐந்து": 5, "அஞ்சு": 5, "அஞ்சி": 5,
    "ஆறு": 6, "ஆரு": 6,
    "ஏழு": 7, "ஏலு": 7, "ஏளு": 7,
    "எட்டு": 8,
    "ஒன்பது": 9, "ஒம்போது": 9, "ஒன்போது": 9, "ஒம்பது": 9,
    # Tanglish English digits in Tamil script (IndicConformer variants)
    "ஜீரோ": 0, "சீரோ": 0, "ஜிரோ": 0, "ஜெரோ": 0, "ஜெரொ": 0, "ஸீரோ": 0, "சிரோ": 0,
    "ஒன்": 1, "வன்": 1,
    "டூ": 2, "டு": 2, "டூவ்": 2,
    "த்ரீ": 3, "திரீ": 3, "திறீ": 3, "த்ரி": 3,
    "போர்": 4, "ஃபோர்": 4, "ஃபார்": 4,
    "பைவ்": 5, "ஃபைவ்": 5, "பைப்": 5, "ஃபைப்": 5,
    "சிக்ஸ்": 6, "ஸிக்ஸ்": 6, "சிக்சு": 6, "சிக்ஸ": 6,
    "செவன்": 7, "ஸெவன்": 7, "செவென்": 7, "சவன்": 7,
    "எய்ட்": 8, "எயிட்": 8, "எய்டு": 8, "ஏய்ட்": 8, "ஏட்": 8, "ஏஐட்": 8, "ஏயிட்": 8, "ஏயட்": 8, "எயட்": 8, "எட்": 8, "ஏ்": 8, "எய்ட்ஸ்": 8,
    "நைன்": 9, "நயன்": 9, "நைனு": 9, "நீன்": 9, "நய்ன்": 9, "நாயன்": 9, "நைன": 9, "நன்": 9, "நின்": 9,
    # English digits
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
}

_SPOKEN_TEENS: Dict[str, int] = {
    "பத்து": 10, "பது": 10, "டென்": 10, "ten": 10,
    "பதினொன்று": 11, "பதினொன்னு": 11, "பதினொண்ணு": 11, "eleven": 11,
    "பன்னிரண்டு": 12, "பன்னெண்டு": 12, "பனிரெண்டு": 12, "பன்னிரெண்டு": 12, "twelve": 12,
    "பதிமூன்று": 13, "பதிமூணு": 13, "பதின்மூன்று": 13, "thirteen": 13,
    "பதினான்கு": 14, "பதினாலு": 14, "fourteen": 14,
    "பதினைந்து": 15, "பதினஞ்சு": 15, "பதினஞ்சி": 15, "fifteen": 15,
    "பதினாறு": 16, "sixteen": 16,
    "பதினேழு": 17, "seventeen": 17,
    "பதினெட்டு": 18, "eighteen": 18,
    "பத்தொன்பது": 19, "பத்தொம்போது": 19, "பத்தொன்போது": 19, "nineteen": 19,
}

_SPOKEN_TENS_STANDALONE: Dict[str, int] = {
    "இருபது": 20, "இருவது": 20, "இருபதுவு": 20, "twenty": 20, "ட்வென்டி": 20,
    "முப்பது": 30, "முப்பதுவு": 30, "thirty": 30, "தர்டி": 30,
    "நாற்பது": 40, "நாப்பது": 40, "நாற்பதுவு": 40, "forty": 40, "பார்டி": 40, "ஃபார்டி": 40,
    "ஐம்பது": 50, "அம்பது": 50, "ஐம்பதுவு": 50, "fifty": 50, "பிப்டி": 50, "ஃபிஃப்டி": 50,
    "அறுபது": 60, "அருபது": 60, "அறுவது": 60, "அருவது": 60, "sixty": 60, "சிக்ஸ்டி": 60,
    "எழுபது": 70, "எழுவது": 70, "எலுவது": 70, "எலுபது": 70, "எளுவது": 70, "எளுபது": 70, "seventy": 70, "செவன்டி": 70,
    "எண்பது": 80, "எம்பது": 80, "eighty": 80, "எய்டி": 80,
    "தொண்ணூறு": 90, "தொன்னூறு": 90, "ninety": 90, "நைன்டி": 90,
}

_SPOKEN_TENS_COMBINE: Dict[str, int] = {
    "இருபத்தி": 20, "இருவத்தி": 20, "இருபத்து": 20, "இருவத்து": 20, "இருபத்த": 20, "இருவத்த": 20,
    "முப்பத்தி": 30, "முப்பத்து": 30, "முப்பத்த": 30,
    "நாற்பத்தி": 40, "நாப்பத்தி": 40, "நாற்பத்து": 40, "நாப்பத்து": 40, "நாற்பத்த": 40, "நாப்பத்த": 40,
    "ஐம்பத்தி": 50, "அம்பத்தி": 50, "ஐம்பத்து": 50, "அம்பத்து": 50, "ஐம்பத்த": 50, "அம்பத்த": 50,
    "அறுபத்தி": 60, "அருபத்தி": 60, "அறுவத்தி": 60, "அருவத்தி": 60,
    "அறுபத்து": 60, "அறுவத்து": 60, "அருபத்து": 60, "அருவத்து": 60,
    "அறுபத்த": 60, "அருபத்த": 60, "அறுவத்த": 60, "அருவத்த": 60,
    "எழுபத்தி": 70, "எழுவத்தி": 70, "எலுவத்தி": 70, "எலுபத்தி": 70, "எளுவத்தி": 70,
    "எழுபத்து": 70, "எழுவத்து": 70, "எலுவத்து": 70, "எலுபத்து": 70,
    "எழுபத்த": 70, "எழுவத்த": 70, "எலுவத்த": 70, "எலுபத்த": 70,
    "எண்பத்தி": 80, "எம்பத்தி": 80, "எண்பத்து": 80, "எம்பத்து": 80, "எண்பத்த": 80, "எம்பத்த": 80,
    "தொண்ணூற்றி": 90, "தொண்ணூத்தி": 90, "தொன்னூற்றி": 90, "தொன்னூத்தி": 90, "தொண்ணூற்ற": 90, "தொண்ணூத்த": 90, "தொன்னூத்த": 90,
}

_SPOKEN_HUNDREDS: Dict[str, int] = {
    "நூறு": 100, "நூற்றி": 100, "நூத்தி": 100, "நூற்று": 100, "நூத்து": 100, "நூற்ற": 100,
    "இருநூறு": 200, "இருநூற்றி": 200, "இருநூத்தி": 200, "இருநூற்று": 200, "இருநூற்ற": 200, "ரெண்டுநூறு": 200, "ரெண்டுநூத்தி": 200,
    "முன்னூறு": 300, "முன்னூற்றி": 300, "முன்னூத்தி": 300, "முன்னூற்று": 300, "முன்னூற்ற": 300, "மூணுநூறு": 300, "மூணுநூத்தி": 300,
    "முந்நூறு": 300, "முந்நூற்றி": 300, "முந்நூத்தி": 300, "முந்நூற்று": 300, "முந்நூற்ற": 300,
    "நானூறு": 400, "நானூற்றி": 400, "நானூத்தி": 400, "நானூற்று": 400, "நானூற்ற": 400, "நாலுநூறு": 400, "நாலுநூத்தி": 400,
    "ஐநூறு": 500, "ஐநூற்றி": 500, "ஐநூத்தி": 500, "ஐநூற்று": 500, "ஐநூற்ற": 500, "அஞ்சுநூறு": 500, "அஞ்சுநூத்தி": 500,
    "ஐந்நூறு": 500, "ஐந்நூற்றி": 500, "ஐந்நூத்தி": 500, "ஐந்நூற்று": 500, "ஐந்நூற்ற": 500,
    "அறுநூறு": 600, "அறுநூற்றி": 600, "அறுநூத்தி": 600, "ஆறுநூறு": 600, "ஆறுநூத்தி": 600,
    "எழுநூறு": 700, "எழுநூற்றி": 700, "எழுநூத்தி": 700, "எலுநூறு": 700, "எலுநூத்தி": 700, "ஏழுநூறு": 700, "ஏழுநூத்தி": 700,
    "எண்ணூறு": 800, "எண்ணூற்றி": 800, "எண்ணூத்தி": 800, "என்னூறு": 800, "எட்நூறு": 800, "எட்நூற்றி": 800, "எட்நூத்தி": 800, "எட்டுநூறு": 800, "எட்டுநூத்தி": 800,
    "தொள்ளாயிரம்": 900, "தொள்ளாயிரத்தி": 900, "தொள்ளாயிரத்து": 900,
}

# Build fused Tamil sandhi compounds (e.g. முப்பத்தைந்து=35, அறுவத்ரெண்டு=62, முப்பத்ரெண்டு=32, தொண்ணூற்றெட்டு=98, நூற்றெட்டு=108)
def _build_tamil_sandhi_compounds() -> Dict[str, int]:
    compounds: Dict[str, int] = {}
    t_stems = [
        ("இருபத்", 20), ("இருவத்", 20),
        ("முப்பத்", 30),
        ("நாற்பத்", 40), ("நாப்பத்", 40),
        ("ஐம்பத்", 50), ("அம்பத்", 50),
        ("அறுபத்", 60), ("அருபத்", 60), ("அறுவத்", 60), ("அருவத்", 60),
        ("எழுபத்", 70), ("எழுவத்", 70), ("எலுவத்", 70), ("எலுபத்", 70), ("எளுவத்", 70),
        ("எண்பத்", 80), ("எம்பத்", 80),
    ]
    t_tails = [
        ("தொன்று", 1), ("தொன்னு", 1), ("தொண்ணு", 1), ("ஒன்று", 1), ("ஒன்னு", 1), ("ஒண்ணு", 1),
        ("திரண்டு", 2), ("திரெண்டு", 2), ("துரண்டு", 2), ("துரெண்டு", 2), ("ரெண்டு", 2), ("ரண்டு", 2),
        ("துமூன்று", 3), ("துமூணு", 3), ("திமூன்று", 3), ("திமூணு", 3), ("மூன்று", 3), ("மூணு", 3),
        ("துநான்கு", 4), ("துநாலு", 4), ("திநான்கு", 4), ("திநாலு", 4),
        ("தினாலு", 4), ("துனாலு", 4), ("தினான்கு", 4), ("துனான்கு", 4), ("நாலு", 4), ("னாலு", 4), ("நான்கு", 4),
        ("தைந்து", 5), ("தந்து", 5), ("தஞ்சு", 5), ("தஞ்சி", 5), ("ஐந்து", 5), ("அஞ்சு", 5), ("அஞ்சி", 5),
        ("தாறு", 6), ("ஆறு", 6),
        ("தேழு", 7), ("தேலு", 7), ("ஏழு", 7), ("ஏலு", 7),
        ("தெட்டு", 8), ("எட்டு", 8),
        ("தொன்பது", 9), ("தொம்போது", 9), ("ஒன்பது", 9), ("ஒம்போது", 9),
    ]
    for stem, base in t_stems:
        for tail, d in t_tails:
            compounds[stem + tail] = base + d

    r_stems = [
        ("தொண்ணூற்", 90), ("தொன்னூற்", 90),
        ("நூற்", 100), ("இருநூற்", 200), ("முன்னூற்", 300),
        ("நானூற்", 400), ("ஐநூற்", 500), ("அறுநூற்", 600),
        ("எழுநூற்", 700), ("எண்ணூற்", 800),
    ]
    r_tails = [
        ("றொன்று", 1), ("றொன்னு", 1),
        ("றிரண்டு", 2), ("றிரெண்டு", 2),
        ("றுமூன்று", 3), ("றுமூணு", 3),
        ("றுநான்கு", 4), ("றுநாலு", 4), ("றினாலு", 4), ("றுனாலு", 4),
        ("றைந்து", 5), ("றந்து", 5), ("றஞ்சு", 5),
        ("றாறு", 6),
        ("றேழு", 7),
        ("றெட்டு", 8),
        ("றொன்பது", 9), ("றொம்போது", 9),
    ]
    for stem, base in r_stems:
        for tail, d in r_tails:
            compounds[stem + tail] = base + d
    return compounds


_SPOKEN_SANDHI_COMPOUNDS: Dict[str, int] = _build_tamil_sandhi_compounds()

_SPOKEN_THOUSANDS: Dict[str, int] = {
    "ஆயிரம்": 1000, "ஆயிரத்து": 1000, "ஆயிரத்தி": 1000,
    "இரண்டாயிரம்": 2000, "ரெண்டாயிரம்": 2000, "இரண்டாயிரத்து": 2000, "ரெண்டாயிரத்து": 2000, "இரண்டாயிரத்தி": 2000, "ரெண்டாயிரத்தி": 2000,
    "மூவாயிரம்": 3000, "மூவாயிரத்து": 3000, "மூவாயிரத்தி": 3000,
    "நாலாயிரம்": 4000, "நான்காயிரம்": 4000, "நாலாயிரத்து": 4000, "நாலாயிரத்தி": 4000, "நான்காயிரத்து": 4000,
    "ஐயாயிரம்": 5000, "அஞ்சாயிரம்": 5000, "ஐயாயிரத்து": 5000, "ஐயாயிரத்தி": 5000, "அஞ்சாயிரத்து": 5000, "அஞ்சாயிரத்தி": 5000,
    "ஆறாயிரம்": 6000, "ஆறாயிரத்து": 6000, "ஆறாயிரத்தி": 6000,
    "ஏழாயிரம்": 7000, "ஏழாயிரத்து": 7000, "ஏழாயிரத்தி": 7000, "ஏலாயிரம்": 7000, "ஏலாயிரத்து": 7000, "ஏலாயிரத்தி": 7000,
    "எட்டாயிரம்": 8000, "எட்டாயிரத்து": 8000, "எட்டாயிரத்தி": 8000,
    "ஒன்பதாயிரம்": 9000, "ஒன்பதாயிரத்து": 9000, "ஒன்பதாயிரத்தி": 9000, "ஒம்பதாயிரம்": 9000, "ஒம்பதாயிரத்து": 9000,
}

_SPOKEN_REPEAT_MULT: Dict[str, int] = {
    "டபுள்": 2, "டபில்": 2, "டபிள்": 2, "டபள்": 2, "டப்ள்": 2, "டோபள்": 2, "டோப்ல்": 2, "டோபிள்": 2, "டோபுள்": 2, "double": 2,
    "ட்ரிபிள்": 3, "திரிபிள்": 3, "ட்ரிபள்": 3, "ட்ரிப்ள்": 3, "triple": 3,
}

# Spoken hesitation fillers that callers or STT may insert mid-phone-number (e.g. "7010 அறுவத்ரெண்டு ஆஹ் 3482")
_DIGIT_RUN_SKIP = frozenset({
    "ஓ", "அ", "ஆ", "ஆஹ்", "ஆஹ", "அஹ்", "உம்", "ம்", "ஹம்",
    "um", "uh", "ah", "and",
})


def _classify_number_token(raw: str) -> Tuple[str, int | str]:
    """Classify a stripped word token into a spoken-number category or ('none', raw)."""
    clean = raw.strip(".,!?;:\"'()[]")
    low = clean.lower()
    if not clean:
        return ("none", raw)
    if clean.isdigit():
        return ("raw_digits", clean)
    # Whisper often transcribes "double 3" / "double 9" as "W3" / "W9" in Indian-English phone numbers!
    if len(clean) == 2 and clean[0] in ("W", "w") and clean[1].isdigit():
        return ("raw_digits", clean[1] * 2)
    # IndicConformer sometimes fuses "ஜெரோ" + "சிக்ஸ்" -> "ஜெரோிக்ஸ்" (06)
    if clean in ("ஜெரோிக்ஸ்", "ஜீரோிக்ஸ்", "ஜிரோிக்ஸ்"):
        return ("raw_digits", "06")
    if low in _SPOKEN_REPEAT_MULT:
        return ("repeat", _SPOKEN_REPEAT_MULT[low])
    if low in _SPOKEN_SINGLE_DIGITS:
        return ("digit", _SPOKEN_SINGLE_DIGITS[low])
    if low in _SPOKEN_TEENS:
        return ("teen", _SPOKEN_TEENS[low])
    if low in _SPOKEN_TENS_COMBINE:
        return ("tens_comb", _SPOKEN_TENS_COMBINE[low])
    if low in _SPOKEN_TENS_STANDALONE:
        return ("tens", _SPOKEN_TENS_STANDALONE[low])
    if low in _SPOKEN_HUNDREDS:
        return ("hundred", _SPOKEN_HUNDREDS[low])
    if low in _SPOKEN_THOUSANDS:
        return ("thousand", _SPOKEN_THOUSANDS[low])
    if clean in _SPOKEN_SANDHI_COMPOUNDS:
        return ("compound_val", _SPOKEN_SANDHI_COMPOUNDS[clean])
    if low in ("hundred",):
        return ("scale_100", 100)
    if low in ("thousand",):
        return ("scale_1000", 1000)
    # Check fused Tamil compound like "முப்பத்திஅஞ்சு" or "இருபத்திஐந்து" without space
    for prefix, tval in _SPOKEN_TENS_COMBINE.items():
        if clean.startswith(prefix) and len(clean) > len(prefix):
            rem = clean[len(prefix):]
            if rem in _SPOKEN_SINGLE_DIGITS and 1 <= _SPOKEN_SINGLE_DIGITS[rem] <= 9:
                return ("compound_val", tval + _SPOKEN_SINGLE_DIGITS[rem])
    for prefix, hval in _SPOKEN_HUNDREDS.items():
        if clean.startswith(prefix) and len(clean) > len(prefix):
            rem = clean[len(prefix):]
            if rem in _SPOKEN_SINGLE_DIGITS:
                return ("compound_val", hval + _SPOKEN_SINGLE_DIGITS[rem])
            if rem in _SPOKEN_TEENS:
                return ("compound_val", hval + _SPOKEN_TEENS[rem])
            if rem in _SPOKEN_TENS_STANDALONE:
                return ("compound_val", hval + _SPOKEN_TENS_STANDALONE[rem])
    return ("none", raw)


def _resolve_number_run(run: List[Tuple[str, int | str, str]]) -> str:
    """Resolve a contiguous run of spoken-number tokens into clean ASCII digits.

    Uses a 3-pass magnitude-aware folder so:
      - Genuine descending arithmetic numbers add accurately:
          * "முப்பத்தி அஞ்சு" -> "35"
          * "நானூத்தி எண்பத்தி ரெண்டு" -> "482"
          * "நூற்ற எட்டு" -> "108"
          * "இரண்டாயிரத்து இருபத்தி ஆறு" -> "2026"
          * "ஆயிரத்து ஐநூறு" -> "1500"
      - Phone / serial digit sequences concatenate independent groups EVEN when a 3-digit
        hundred appears inside the phone number (NEVER adding 70+10+62+34+400+82 = 658!):
          * "எழுபது பத்து அறுவத்தி ரெண்டு மூணு நானூத்தி எண்பத்தி ரெண்டு" -> "7010623482"
          * "எலுவது 10 அறுவத்ரெண்டு 3482" -> "7010623482"
          * "493 எண்பத்த 2" -> "49382"
          * "எட்டு இரண்டு" -> "82"
    """
    # Pass 1: Fold local (repeat + digit), (tens_comb + 1..9), and (English/Tanglish tens + 1..9)
    #         preserving leading zeros on raw_digits / single zero ("0") via ("raw", str).
    stage1: List[Tuple[str, int | str]] = []
    idx = 0
    n = len(run)
    while idx < n:
        k, v, raw_tok = run[idx]
        if k == "repeat" and idx + 1 < n:
            nk, nv, _ = run[idx + 1]
            if nk in ("digit", "raw_digits"):
                stage1.append(("raw", str(nv) * int(v)))
                idx += 2
                continue
            idx += 1
            continue
        if k == "tens_comb" and idx + 1 < n:
            nk, nv, _ = run[idx + 1]
            if nk == "digit" and 1 <= int(nv) <= 9:
                stage1.append(("num", int(v) + int(nv)))
                idx += 2
                continue
            if nk == "raw_digits" and len(str(nv)) == 1 and str(nv) != "0":
                stage1.append(("num", int(v) + int(str(nv))))
                idx += 2
                continue
        if k == "tens" and idx + 1 < n:
            nk, nv, _ = run[idx + 1]
            raw_clean = raw_tok.strip(".,!?;:\"'()[]").lower()
            is_english_ten = raw_clean.isascii() or raw_clean in _ENGLISH_OR_TANGLISH_DIGIT_WORDS
            if is_english_ten and nk == "digit" and 1 <= int(nv) <= 9:
                stage1.append(("num", int(v) + int(nv)))
                idx += 2
                continue
            if is_english_ten and nk == "raw_digits" and len(str(nv)) == 1 and str(nv) != "0":
                stage1.append(("num", int(v) + int(str(nv))))
                idx += 2
                continue

        if k in ("thousand", "hundred", "scale_1000", "scale_100"):
            stage1.append((k, int(v)))
        elif k == "raw_digits":
            stage1.append(("raw", str(v)))
        elif k == "digit" and int(v) == 0:
            stage1.append(("raw", "0"))
        elif k in ("digit", "teen", "tens", "tens_comb", "compound_val"):
            stage1.append(("num", int(v)))
        idx += 1

    # Pass 2: Fold English standalone scales ("five hundred" -> hundred(500), "two thousand" -> thousand(2000))
    stage2: List[Tuple[str, int | str]] = []
    for k, v in stage1:
        if k == "scale_100":
            if stage2 and stage2[-1][0] == "num" and 1 <= int(stage2[-1][1]) <= 9:
                mult = int(stage2.pop()[1])
                stage2.append(("hundred", mult * 100))
            else:
                stage2.append(("hundred", 100))
        elif k == "scale_1000":
            if stage2 and stage2[-1][0] == "num" and 1 <= int(stage2[-1][1]) <= 99:
                mult = int(stage2.pop()[1])
                stage2.append(("thousand", mult * 1000))
            else:
                stage2.append(("thousand", 1000))
        else:
            stage2.append((k, v))

    # Pass 3: Fold strictly descending (thousand -> [hundred] -> [<100]) and (hundred -> [<100])
    #         then concatenate all independent groups cleanly!
    out_groups: List[str] = []
    idx = 0
    m = len(stage2)
    while idx < m:
        k, v = stage2[idx]
        if k == "thousand":
            val = int(v)
            idx += 1
            if idx < m and stage2[idx][0] == "hundred":
                val += int(stage2[idx][1])
                idx += 1
            if idx < m:
                nk, nv = stage2[idx]
                if nk == "num" and 1 <= int(nv) < 100:
                    val += int(nv)
                    idx += 1
                elif nk == "raw" and 1 <= len(str(nv)) <= 2 and not str(nv).startswith("0"):
                    val += int(str(nv))
                    idx += 1
            out_groups.append(str(val))
        elif k == "hundred":
            val = int(v)
            idx += 1
            if idx < m:
                nk, nv = stage2[idx]
                # Guard Indian-English 3-digit phone chunks like "three hundred one eighty" (300 + 180 -> "300180",
                # NOT 301 + 80 = "30180"): if next is single digit 1..9 followed by tens 10..99, keep hundred intact!
                is_next_3digit_pair = bool(
                    nk == "num"
                    and 1 <= int(nv) <= 9
                    and idx + 1 < m
                    and stage2[idx + 1][0] == "num"
                    and 10 <= int(stage2[idx + 1][1]) < 100
                )
                if nk == "num" and 1 <= int(nv) < 100 and not is_next_3digit_pair:
                    val += int(nv)
                    idx += 1
                elif nk == "raw" and 1 <= len(str(nv)) <= 2 and not str(nv).startswith("0"):
                    val += int(str(nv))
                    idx += 1
            out_groups.append(str(val))
        else:
            out_groups.append(str(v))
            idx += 1

    joined = "".join(out_groups)

    # Adaptive 11-digit boundary-overlap recovery for mixed spoken phone groupings:
    # Callers often chunk a 10-digit number like 7010623482 as "70, 10, 62, 34, 482"
    # (saying '34' then '482', naturally overlapping the boundary digit '4').
    # When an 11-digit multi-group recital (not starting with trunk '0') has a single unambiguous
    # boundary overlap between multi-digit groups, deduplicate that shared boundary digit to form
    # the 10-digit candidate (always read back to caller during VERIFY for confirmation).
    if len(joined) == 11 and not joined.startswith("0") and len(out_groups) >= 3:
        overlap_indices = [
            gi
            for gi in range(len(out_groups) - 1)
            if len(out_groups[gi]) >= 2
            and len(out_groups[gi + 1]) >= 2
            and out_groups[gi][-1] == out_groups[gi + 1][0]
        ]
        # Prefer a single overlap involving a 3-digit hundred group (e.g. "34" + "482") if multiple exist
        hundred_overlaps = [gi for gi in overlap_indices if len(out_groups[gi + 1]) == 3]
        chosen_idx: Optional[int] = None
        if len(overlap_indices) == 1:
            chosen_idx = overlap_indices[0]
        elif len(hundred_overlaps) == 1:
            chosen_idx = hundred_overlaps[0]
        if chosen_idx is not None:
            fixed_groups = list(out_groups)
            fixed_groups[chosen_idx + 1] = fixed_groups[chosen_idx + 1][1:]
            return "".join(fixed_groups)

    return joined


def convert_spoken_tamil_numbers_to_digits(text: str) -> str:
    """Convert spoken Tamil, Tanglish, and English numbers in an STT transcript into clean numeric digits
    so the LLM always receives exact numbers (age, phone numbers, counts, times, etc.).

    Examples:
      - 'என் வயசு முப்பத்தி அஞ்சு' -> 'என் வயசு 35'
      - 'ஒன்பது எட்டு ஏழு ஆறு ஐந்து நான்கு மூன்று இரண்டு ஒன்று பூஜ்ஜியம்' -> '9876543210'
      - 'நைன் எயிட் செவன் சிக்ஸ் ஃபைவ் ஃபோர் த்ரீ டூ ஒன் ஜீரோ' -> '9876543210'
      - '987-654-3210' -> '9876543210'
      - 'ஒரு அப்பாயிண்ட்மென்ட் வேணும்' -> 'ஒரு அப்பாயிண்ட்மென்ட் வேணும்' (preserves article 'ஒரு')
    """
    if not text or not text.strip():
        return text

    s = unicodedata.normalize("NFC", text).translate(_TAMIL_UNICODE_DIGITS)

    # Fix Parakeet STT phone-number digit homophones strictly sandwiched between digits when total digits >= 6
    # Example: "733918 to 138" -> "7339182138", "98765 for 3210" -> "9876543210" (never touches "8 to 9"!)
    def _fix_phone_homophone(m: re.Match[str]) -> str:
        left, word, right = m.group(1), m.group(2).lower(), m.group(3)
        if len(left) + len(right) >= 6:
            digit = {"to": "2", "too": "2", "for": "4", "ate": "8", "won": "1"}[word]
            return f"{left}{digit}{right}"
        return m.group(0)

    s = re.sub(
        r"(?<!\d)(\d{1,9})\s+(to|too|for|ate|won)\s+(\d{1,9})(?!\d)",
        _fix_phone_homophone,
        s,
        flags=re.IGNORECASE,
    )

    # First normalize spaced/hyphenated phone numbers from Whisper (e.g. '987-654-3210' -> '9876543210')
    def _compact_phone(m: re.Match[str]) -> str:
        prefix = m.group(1) or ""
        body = m.group(2)
        if re.fullmatch(r"\d{2}-\d{2}-\d{4}|\d{4}-\d{2}-\d{2}", body.strip()):
            return m.group(0)
        digits = re.sub(r"\D", "", body)
        if 7 <= len(digits) <= 12:
            return f"{'+91 ' if prefix else ''}{digits}"
        return m.group(0)

    s = _GROUPED_PHONE_RE.sub(_compact_phone, s)

    # Split hyphenated English number words (e.g. Parakeet's "six-two", "twenty-eight") into separate tokens
    s = re.sub(
        r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-"
        r"(zero|one|two|three|four|five|six|seven|eight|nine)\b",
        r"\1 \2",
        s,
        flags=re.IGNORECASE,
    )

    tokens = s.split()
    out: List[str] = []
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]
        lead_p = ""
        trail_p = ""
        m_p = re.match(r"^([(\"'“‘]*)(.*?)([.,!?;:\"'”’)\]]*)$", tok)
        core = tok
        if m_p:
            lead_p, core, trail_p = m_p.group(1), m_p.group(2), m_p.group(3)

        # Handle "ஒரு" only when directly preceding a scale word (e.g. "ஒரு நூறு", "ஒரு ஆயிரம்")
        if core == "ஒரு" and i + 1 < n:
            nk, _ = _classify_number_token(tokens[i + 1])
            if nk in ("hundred", "thousand"):
                i += 1
                continue

        kind, val = _classify_number_token(core)
        tamil_suffix = ""
        if kind == "none" and core.endswith("க்கு") and len(core) > 4:
            sk, sv = _classify_number_token(core[:-4])
            if sk not in ("none", "repeat", "raw_digits"):
                kind, val, tamil_suffix = sk, sv, "க்கு"
        if kind == "none" or (kind == "repeat" and i + 1 >= n):
            out.append(tok)
            i += 1
            continue

        # Single standalone "double"/"triple" not followed by a digit is NOT a number
        if kind == "repeat":
            nk, _ = _classify_number_token(tokens[i + 1])
            if nk not in ("digit", "raw_digits"):
                out.append(tok)
                i += 1
                continue

        # Collect contiguous run of number tokens
        run: List[Tuple[str, int | str, str]] = [(kind, val, tok)]
        end_trail = f"{tamil_suffix}{trail_p}"
        j = i + 1
        while j < n and not tamil_suffix:
            if end_trail and end_trail not in (",", "-"):
                break
            nxt = tokens[j]
            nm = re.match(r"^([(\"'“‘]*)(.*?)([.,!?;:\"'”’)\]]*)$", nxt)
            n_lead, n_core, n_trail = (nm.group(1), nm.group(2), nm.group(3)) if nm else ("", nxt, "")
            if n_lead:
                break
            nk, nv = _classify_number_token(n_core)
            n_suffix = ""
            if nk == "none" and n_core.endswith("க்கு") and len(n_core) > 4:
                sk, sv = _classify_number_token(n_core[:-4])
                if sk not in ("none", "repeat", "raw_digits"):
                    nk, nv, n_suffix = sk, sv, "க்கு"
            if nk == "none":
                # Spoken English "o" / "oh" inside a phone digit run means zero ("seven oh one oh" -> 7010)
                if n_core.lower() in ("o", "oh") and j + 1 < n:
                    nnk, _ = _classify_number_token(tokens[j + 1])
                    if nnk != "none":
                        nk, nv = "digit", 0
                if nk == "none":
                    # Skip brief spoken hesitation fillers ("ஆஹ்", "உம்", "and") inside a phone number run
                    if n_core.lower() in _DIGIT_RUN_SKIP and len(run) >= 2 and j + 1 < n:
                        nnk, _ = _classify_number_token(tokens[j + 1])
                        if nnk != "none":
                            j += 1
                            continue
                    break
            # Allow comma pauses inside spoken phone sequences (digits, pairs, hundreds, thousands)
            if end_trail == "," and nk not in ("digit", "repeat", "raw_digits", "teen", "tens", "tens_comb", "compound_val", "hundred", "thousand"):
                break
            run.append((nk, nv, nxt))
            end_trail = f"{n_suffix}{n_trail}"
            j += 1
            if n_suffix:
                break

        # If a single raw digit token wasn't combined with anything else, keep original token intact
        if len(run) == 1 and run[0][0] == "raw_digits":
            out.append(tok)
        else:
            resolved = _resolve_number_run(run)
            out.append(f"{lead_p}{resolved}{end_trail}")
        i = j

    return " ".join(out)


def normalize_tamil_for_mms_tts(text: str, allowed_chars: Set[str] | None = None) -> str:
    """Normalize Tamil/Tanglish/mixed text strictly into naklitechie/mms-tts-ta-ONNX vocab."""
    if not text:
        return ""

    s = unicodedata.normalize("NFC", text)
    s = s.replace("ஃப", "ப").replace("ஃஜ", "ஜ").replace("ஃ", "ஹ")
    s = s.replace("ஶ்ரீ", "ஸ்ரீ").replace("ஶ", "ஷ")

    s = expand_numbers_for_tamil_tts(s)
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
