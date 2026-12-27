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

import calendar
import json
import random
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from app.services.tamil_normalizer import convert_spoken_tamil_numbers_to_digits

_DEFAULT_STATE_TEMPLATES: Dict[str, List[str]] = {
    "Greeting": [
        "வணக்கம்! Ragul Multi Speciality Hospital. உங்களுக்கு appointment book பண்ணணுமா?",
        "Hello, Hospital booking. சொல்லுங்க, எப்படி help பண்ணலாம்?",
    ],
    "Booking Query": [
        "இந்த appointment உங்களுக்கா, இல்ல வேற யாருக்கா?",
        "யாருக்கு appointment book பண்ணணும்னு சொல்றீங்களா?",
    ],
    "Collecting Info": [
        "உங்க name மற்றும் phone number சொல்லுங்க.",
        "Patient name, age அப்புறம் என்ன health issue-க்காக வர்றீங்கன்னு சொல்ல முடியுமா?",
        "Doctor consult பண்ண போறவங்களோட details கொஞ்சம் சொல்லுங்க.",
    ],
    "Ask Name": [
        "சரிங்க, கண்டிப்பா book பண்ணிடலாம். உங்க name என்னங்க?",
        "OK-ங்க, உங்க name சொல்ல முடியுமா?",
    ],
    "Ask Name Third Party": [
        "சரிங்க, {who} appointment book பண்ணிடலாம். அவங்க name என்னங்க?",
        "OK-ங்க, {who} book பண்ணிடலாம். Patient name என்னன்னு சொல்றீங்களா?",
    ],
    "Ask Age": [
        "சரிங்க, உங்க age எத்தனைங்க?",
        "OK-ங்க, உங்க age எத்தனைன்னு சொல்ல முடியுமா?",
    ],
    "Ask Age Third Party": [
        "சரிங்க, {who} age எத்தனைங்க?",
        "OK-ங்க, அவங்க age எத்தனைன்னு சொல்றீங்களா?",
    ],
    "Ask Health Issue": [
        "சரிங்க, இப்போ என்ன health issue-க்காக doctor-அ பாக்கணும்?",
        "OK-ங்க, என்ன problem-க்காக doctor consult பண்ணணும்?",
    ],
    "Ask Health Issue Third Party": [
        "சரிங்க, அவங்களுக்கு என்ன health issue-க்காக doctor-அ பாக்கணும்?",
        "OK-ங்க, அவங்களுக்கு என்ன problem-னு சொல்ல முடியுமா?",
    ],
    "Ask Date": [
        "சரிங்க, எந்த date-க்கு appointment book பண்ணணும்?",
        "OK-ங்க, என்னைக்கு doctor-அ பாக்க வரணும்னு சொல்றீங்களா?",
    ],
    "Ask Date Third Party": [
        "சரிங்க, அவங்களுக்கு எந்த date-க்கு appointment book பண்ணணும்?",
        "OK-ங்க, அவங்களுக்கு என்னைக்கு date book பண்ணணும்னு சொல்றீங்களா?",
    ],
    "Ask Phone": [
        "சரிங்க, உங்க 10 digit phone number சொல்ல முடியுமா?",
        "OK-ங்க, உங்க contact phone number சொல்றீங்களா?",
    ],
    "Ask Phone Third Party": [
        "சரிங்க, appointment update-க்கு உங்க 10 digit phone number சொல்றீங்களா?",
        "OK-ங்க, உங்க contact phone number சொல்ல முடியுமா?",
    ],
    "Unclear Name": [
        "Sorry-ங்க, patient name clear-ஆ கேட்கல. இன்னொரு தடவை தெளிவா சொல்றீங்களா?",
    ],
    "Unclear Age": [
        "Sorry-ங்க, age clear-ஆ கேட்கல. {who_age} age இன்னொரு தடவை சொல்றீங்களா?",
    ],
    "Unclear Health Issue": [
        "Sorry-ங்க, என்ன problem-னு clear-ஆ கேட்கல. இன்னொரு தடவை சொல்றீங்களா?",
    ],
    "Unclear Date": [
        "Sorry-ங்க, appointment date clear-ஆ கேட்கல. இன்னிக்கி, நாளைக்கு, இல்ல நாளை மறுநாள் எந்த date-க்கு book பண்ணணும்னு சொல்றீங்களா?",
        "Sorry-ங்க, எந்த date-னு சரியா கேட்கல. இன்னிக்கி இருந்து 2 days-குள்ள எந்த date வேணும்னு சொல்ல முடியுமா?",
    ],
    "Date Accepted Today": [
        "இன்னிக்கி appointment available-ஆ இருக்கு.",
        "சரிங்க, இன்னிக்கி appointment available-ஆ இருக்கு.",
    ],
    "Date Accepted": [
        "சரிங்க, {date} appointment available-ஆ இருக்கு.",
        "OK-ங்க, {date} date note பண்ணிக்கிட்டேன்.",
    ],
    "Invalid Past Date": [
        "Sorry-ங்க, {date} ஏற்கனவே முடிஞ்சு போச்சுங்க. இன்னிக்கி {today}, நாளைக்கு {tomorrow}, இல்ல நாளை மறுநாள் {day_after} இதுல ஏதாவது ஒரு date சொல்ல முடியுமா?",
        "Sorry-ங்க, past date-க்கு appointment book பண்ண முடியாதுங்க. இன்னிக்கி {today} முதல் {day_after} வரைக்கும் எந்த date வேணும்னு சொல்றீங்களா?",
    ],
    "Invalid Future Date": [
        "Sorry-ங்க, {date} ரெண்டு நாளுக்கு மேல தள்ளி இருக்குங்க. இன்னிக்கி {today}, நாளைக்கு {tomorrow}, இல்ல நாளை மறுநாள் {day_after} இந்த மூணு date-ல ஏதாவது ஒன்னு சொல்ல முடியுமா?",
        "Sorry-ங்க, இன்னிக்கி இருந்து maximum 2 days-குள்ள தான் appointment book பண்ண முடியும். {today}, {tomorrow}, இல்ல {day_after} இதுல எந்த date வேணும்னு சொல்றீங்களா?",
    ],
    "Unclear Phone": [
        "Sorry-ங்க, 10 digit phone number clear-ஆ கேட்கல. கொஞ்சம் slow-ஆ 10 digits-உம் சொல்றீங்களா?",
    ],
    "Correction": [
        "Sorry-ங்க, தப்பா கேட்டுட்டேன். சரியான {field} இன்னொரு தடவை சொல்றீங்களா?",
    ],
    "Verification": [
        "நான் சொல்ற details correct-ஆன்னு check பண்ணிக்கோங்க.",
        "உங்க name மற்றும் details எல்லாம் correct-ஆ இருக்கா?",
    ],
    "Clarify Confirmation": [
        "Sorry-ங்க, clear-ஆ கேட்கல. இந்த details எல்லாம் correct-ஆ இருந்தா yes-னு சொல்றீங்களா, இல்ல எதாவது change பண்ணணுமா?",
    ],
    "Booking Appointment": [
        "சரிங்க, ஒரு நிமிஷம் இருங்க, இப்போ உங்க appointment book பண்ணிட்டு இருக்கேன்.",
        "OK-ங்க, கொஞ்சம் wait பண்ணுங்க, இப்போ உங்க appointment book பண்றேன்.",
        "சரிங்க, உங்க details வச்சு இப்போ appointment book பண்ணிட்டு இருக்கேன், ஒரு நிமிஷம்.",
    ],
    "Confirmation": [
        "இப்போ உங்க appointment confirm ஆயிடுச்சு. Hospital timing 8 AM-ல இருந்து 9 PM வரைக்கும் இருக்கும், நீங்க அந்த time-குள்ள வந்துடுங்க.",
        "Confirm ஆயிடுச்சுங்க, doctor உங்களுக்காக wait பண்ணுவாங்க. Hospital timing 8 AM-ல இருந்து 9 PM வரைக்கும் இருக்கும், நீங்க அந்த time-குள்ள வந்துடுங்க.",
    ],
    "Confirmation With Doctor Timing": [
        "இப்போ உங்க appointment confirm ஆயிடுச்சு. {doctor} {timing} வரைக்கும் available-ஆ இருப்பாங்க, நீங்க அந்த time-குள்ள வந்துடுங்க.",
    ],
    "Ask Lookup Phone": [
        "சரிங்க, appointment check பண்றதுக்கு முதல்ல உங்க registered phone number சொல்ல முடியுமா?",
        "OK-ங்க, உங்க 10 digit registered phone number சொல்றீங்களா?",
    ],
    "Checking Appointment": [
        "சரிங்க, ஒரு நிமிஷம் இருங்க, உங்க phone number வச்சு appointment இருக்கான்னு check பண்ணிட்டு இருக்கேன்.",
        "OK-ங்க, கொஞ்சம் wait பண்ணுங்க, உங்க phone number-ல appointment details check பண்றேன்.",
    ],
    "Appointment Not Found": [
        "Sorry-ங்க, {phone} இந்த phone number-ல எந்த active appointment-உம் இல்ல. புதுசா appointment book பண்ணணுமா?",
    ],
    "Offer Reschedule Or Cancel": [
        "உங்க appointment கிடைச்சிருச்சுங்க, {who} {date} இருக்கு. Cancel பண்றதுக்கு பதிலா வேற date-க்கு reschedule பண்ணிக்கலாமா, இல்ல confirm-ஆ cancel பண்ணிடலாமா?",
    ],
    "Found Appointment Ask Reschedule Date": [
        "உங்க appointment கிடைச்சிருச்சுங்க, {who} இப்போ {date} இருக்கு. எந்த new date-க்கு reschedule பண்ணணும்?",
        "Appointment details கிடைச்சிருச்சுங்க, {who} இப்போ {date} book ஆயிருக்கு. எந்த new date-க்கு reschedule பண்ணணும்னு சொல்றீங்களா?",
    ],
    "Ask Reschedule Date": [
        "சரிங்க, எந்த new date-க்கு உங்க appointment reschedule பண்ணணும்னு சொல்றீங்களா?",
        "OK-ங்க, புதுசா எந்த date-க்கு appointment மாத்தணும்னு சொல்றீங்களா?",
    ],
    "Confirm Reschedule": [
        "சரிங்க, {date}-ல இருந்து {new_date} உங்க appointment reschedule பண்ணிடலாமா?",
        "OK-ங்க, {who} appointment {new_date} மாத்திடலாமா, confirm பண்ணுங்க.",
    ],
    "Rescheduling Appointment": [
        "சரிங்க, ஒரு நிமிஷம் இருங்க, இப்போ உங்க appointment new date-க்கு reschedule பண்ணிட்டு இருக்கேன்.",
        "OK-ங்க, கொஞ்சம் wait பண்ணுங்க, உங்க appointment date update பண்ணிட்டு இருக்கேன்.",
    ],
    "Reschedule Confirmed": [
        "சரிங்க, உங்க appointment {new_date} reschedule ஆயிடுச்சு. Time-க்கு வந்துடுங்க, take care!",
        "Confirm ஆயிடுச்சுங்க, உங்க appointment {new_date} மாத்தியாச்சு. Time-க்கு வாங்க!",
    ],
    "Cancelling Appointment": [
        "சரிங்க, ஒரு நிமிஷம் இருங்க, இப்போ உங்க appointment cancel பண்ணிட்டு இருக்கேன்.",
        "OK-ங்க, கொஞ்சம் wait பண்ணுங்க, உங்க appointment cancel பண்ணிட்டு இருக்கேன்.",
    ],
    "Cancel Confirmed": [
        "சரிங்க, உங்க appointment cancel ஆயிடுச்சு. தேவைப்பட்டா எப்ப வேணாலும் திரும்ப call பண்ணுங்க, take care!",
        "OK-ங்க, உங்க appointment cancel பண்ணியாச்சு. வேற help வேணும்னா call பண்ணுங்க!",
    ],
    "Cancelled Appointment Reschedule": [
        "உங்க {phone} phone number-ல {who} {date} இருந்த appointment இப்போ cancel ஆயிருக்குங்க. அதை திரும்ப restore பண்ணி எந்த new date-க்கு reschedule பண்ணணும்?",
        "உங்க {phone} number-ல {who} {date} இருந்த appointment cancel ஆயிருக்குங்க. அதை திரும்ப active பண்ணி எந்த date-க்கு reschedule பண்ணிக்கலாம்?",
    ],
    "Cancelled Appointment Confirm Reschedule": [
        "உங்க {phone} phone number-ல {who} {date} இருந்த appointment இப்போ cancel ஆயிருக்குங்க. அதை திரும்ப restore பண்ணி {new_date} reschedule பண்ணிடலாமா?",
        "உங்க {phone} number-ல {who} {date} இருந்த appointment cancel ஆயிருக்குங்க. அதை திரும்ப active பண்ணி {new_date} மாத்திடலாமா?",
    ],
    "Cancelled Appointment Already Cancelled": [
        "உங்க {phone} phone number-ல {who} {date} இருந்த appointment ஏற்கனவே cancel ஆயிருக்குங்க. அதை திரும்ப revoke பண்ணி active பண்ணணுமா, இல்ல புதுசா appointment book பண்ணணுமா?",
    ],
    "Revoking Cancellation": [
        "சரிங்க, ஒரு நிமிஷம் இருங்க, உங்க cancellation revoke பண்ணி appointment திரும்ப restore பண்ணிட்டு இருக்கேன்.",
        "OK-ங்க, கொஞ்சம் wait பண்ணுங்க, உங்க cancel ஆன appointment திரும்ப active பண்ணிட்டு இருக்கேன்.",
    ],
    "Revoke Confirmed": [
        "சரிங்க, உங்க cancellation revoke ஆயிடுச்சு, {who} {date} appointment திரும்ப active ஆயிடுச்சு. Time-க்கு வந்துடுங்க!",
    ],
    "Revoke Not Found": [
        "Sorry-ங்க, {phone} இந்த phone number-ல எந்த cancel ஆன appointment-உம் இல்ல. புதுசா appointment book பண்ணணுமா?",
    ],
    "Cancel Aborted": [
        "சரிங்க, உங்க appointment அப்படியே இருக்கும், cancel பண்ணல. வேற ஏதாவது help வேணுமா?",
    ],
    "Reschedule Aborted": [
        "சரிங்க, உங்க appointment அப்படியே இருக்கும், date மாத்தல. வேற ஏதாவது help வேணுமா?",
    ],
    "Already Confirmed": [
        "பரவாயில்லங்க! வேற ஏதாவது help வேணுமா?",
    ],
    "Audio Check": [
        "ஆமாங்க, clear-ஆ கேக்குது! சொல்லுங்க, எப்படி help பண்ணலாம்?",
    ],
    "Hospital Timings": [
        "Daily morning 8 AM-ல இருந்து night 9 PM வரைக்கும் open-ஆ இருக்கும். Emergency 24 hours available-ஆ இருக்கும்.",
    ],
    "Medicine Query": [
        "Sorry-ங்க, நான் medicine suggest பண்ண முடியாது, doctor நேர்ல பாத்துட்டு தான் சொல்வாங்க.",
    ],
    "Emergency": [
        "இது emergency மாதிரி இருக்குங்க, உடனே emergency ward-க்கு வாங்க, இல்லனா 108 ambulance-க்கு call பண்ணுங்க.",
    ],
    "Silence Prompt": [
        "Hello, line-ல இருக்கீங்களா? சொல்லுங்க, நான் கேட்டுட்டு தான் இருக்கேன்.",
        "Hello, என் voice கேக்குதா? உங்க response-க்காக wait பண்றேன்.",
        "Sir, Madam, line-ல இருக்கீங்களா? சொல்லுங்க, எப்படி help பண்ணலாம்?",
    ],
    "Silence Followup": [
        "Hello, இன்னும் line-ல இருக்கீங்களா? கொஞ்சம் respond பண்ண முடியுமா?",
        "Hello, உங்க voice கேட்கலங்க, line-ல இருந்தா பேசுங்க.",
    ],
    "Silence Hangup": [
        "Sorry-ங்க, உங்க side-ல இருந்து response கேட்கல. இப்போ call cut பண்றேன், தேவைப்பட்டா திரும்ப call பண்ணுங்க!",
    ],
    "Goodbye": [
        "ரொம்ப thanks-ங்க, take care! தேவைப்பட்டா எப்ப வேணாலும் call பண்ணுங்க.",
        "நன்றிங்க, take care! எப்ப வேணாலும் call பண்ணுங்க.",
    ],
    "Server Error": [
        "Sorry-ங்க, இப்போ server connect ஆகல. கொஞ்ச நேரம் கழிச்சு இன்னொரு தடவை try பண்ணுங்க.",
    ],
    "Doctor Directory": [
        "நம்ம hospital-ல General Medicine, Cardiology, Gynaecology, Orthopedics, Neurology, ENT, Dermatology, Pulmonology, Urology, Nephrology, Oncology, மற்றும் Psychiatry specialists இருக்காங்க. உங்களுக்கு எந்த department doctor-அ பாக்கணும்னு சொல்றீங்களா?",
    ],
    "Doctor Inquiry": [
        "{department}-க்கு {doctors} இருக்காங்க. இவங்களுக்கு appointment book பண்ணிடலாமா?",
    ],
    "Multiple Doctors": [
        "சரிங்க, {doctor_summary} இருக்காங்க. எல்லா doctor-க்கும் சேர்த்து book பண்ணலாமா, இல்ல முதல்ல எந்த doctor-க்கு book பண்ணலாம்னு சொல்றீங்களா?",
    ],
    "Doctor Selected": [
        "சரிங்க, {doctor} ({department}) doctor {timing} available-ஆ இருக்காங்க, note பண்ணிட்டேன்.",
    ],
    "Doctor Unavailable": [
        "Sorry-ங்க, {doctor} இப்போ available-ஆ இல்ல. வேற ஏதாவது doctor-க்கு appointment book பண்ணணுமா?",
    ],
    "Doctor Unavailable With Alternative": [
        "Sorry-ங்க, {doctor} இப்போ available-ஆ இல்ல. ஆனா {department}-க்கு {alternatives} ({alternative_timing}) available-ஆ இருக்காங்க. இவங்களுக்கு appointment book பண்ணலாமா?",
    ],
    "Duplicate Appointment Found": [
        "இந்த {phone} phone number-ல {date} ஏற்கனவே {who} appointment book ஆயிருக்குங்க. அந்த existing appointment-அ update பண்ணலாமா, இல்ல additional-ஆ இன்னொரு appointment add பண்ணலாமா?",
    ],
    "Updating Appointment": [
        "சரிங்க, ஒரு நிமிஷம் இருங்க, உங்க existing appointment-அ இப்போ update பண்ணிட்டு இருக்கேன்.",
        "OK-ங்க, கொஞ்சம் wait பண்ணுங்க, உங்க existing appointment details update பண்றேன்.",
    ],
    "Appointment Updated": [
        "சரிங்க, உங்க existing appointment details update ஆயிடுச்சு. Time-க்கு வந்துடுங்க, take care!",
        "Confirm ஆயிடுச்சுங்க, உங்க existing appointment-அ update பண்ணியாச்சு. Time-க்கு வாங்க!",
    ],
    "Adding Additional Appointment": [
        "சரிங்க, ஒரு நிமிஷம் இருங்க, additional appointment-ஆ இப்போ book பண்ணிட்டு இருக்கேன்.",
        "OK-ங்க, கொஞ்சம் wait பண்ணுங்க, இன்னொரு additional appointment book பண்றேன்.",
    ],
    "Duplicate Booking Aborted": [
        "சரிங்க, புதுசா எதுவும் மாத்தல, உங்க existing appointment அப்படியே இருக்கும். வேற ஏதாவது help வேணுமா?",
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
    r"உங்களுக்கா|வேற\s*யாருக்கா|யாருக்கு\s*(?:அப்பாயிண்ட்மென்ட்|appointment)|யாருக்கு\s*book",
    re.IGNORECASE,
)


def parse_state_templates(prompt_text: Optional[str], *, persona: Optional[str] = None) -> Dict[str, List[str]]:
    """Load persona state templates from `states_config.json` and overlay any `State:` bullets in `prompt_text`."""
    from app.config.persona_tools import get_persona_tools_registry
    from app.config.prompt_loader import parse_persona_sections, resolve_persona_prompt_text
    from app.config.state_config import get_persona_states_registry

    reg = get_persona_tools_registry()
    states_reg = get_persona_states_registry()

    is_plain_non_hospital = False
    resolved_persona: Optional[str] = None
    if persona is not None:
        resolved_persona = reg.normalize_persona_name(persona)
        use_hospital_defaults = reg.is_hospital_booking_persona(resolved_persona)
    elif prompt_text:
        _, sections = parse_persona_sections(prompt_text)
        if sections:
            resolved_persona = reg.get_active_persona()
            use_hospital_defaults = reg.is_hospital_booking_persona(resolved_persona)
        else:
            # Already-resolved or plain single-persona prompt: ONLY inherit hospital/persona states
            # if the prompt itself is actually a Rahul Hospital booking prompt!
            low = prompt_text.lower()
            use_hospital_defaults = (
                ("ராகுல்" in prompt_text or "rahul" in low or "ragul" in low)
                and ("அப்பாயிண்ட்மென்ட்" in prompt_text or "appointment" in low)
            )
            if use_hospital_defaults:
                resolved_persona = "RECEPTIONIST"
            else:
                is_plain_non_hospital = True
    else:
        resolved_persona = reg.get_active_persona()
        use_hospital_defaults = reg.is_hospital_booking_persona(resolved_persona)

    if use_hospital_defaults:
        templates: Dict[str, List[str]] = {k: list(v) for k, v in _DEFAULT_STATE_TEMPLATES.items()}
    else:
        # Non-hospital personas only inherit universal voice-call defaults (silence/goodbye/error)
        templates = {
            k: list(_DEFAULT_STATE_TEMPLATES[k])
            for k in ("Silence Prompt", "Silence Followup", "Silence Hangup", "Goodbye", "Server Error")
            if k in _DEFAULT_STATE_TEMPLATES
        }

    # Overlay persona-specific templates defined in dedicated `states_config.json` (hot-reloaded)
    if not is_plain_non_hospital and resolved_persona:
        cfg_templates = states_reg.get_state_templates(persona=resolved_persona)
        for key, vals in cfg_templates.items():
            if vals:
                templates[key] = list(vals)

    if not prompt_text:
        return templates

    scoped_text = resolve_persona_prompt_text(prompt_text, persona=persona)
    parsed: Dict[str, List[str]] = {}
    current_state: Optional[str] = None
    canonical_map = {k.lower(): k for k in templates}
    canonical_map.update({k.lower(): k for k in _DEFAULT_STATE_TEMPLATES})

    for line in scoped_text.splitlines():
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


def render_state_template(
    templates: Dict[str, List[str]],
    state_name: str,
    **kwargs: Any,
) -> str:
    """Pick a random template for `state_name` from system_prompt.txt and safely substitute placeholders."""
    pool = templates.get(state_name) or _DEFAULT_STATE_TEMPLATES.get(state_name) or [""]
    chosen = random.choice(pool)
    out = chosen
    for k, v in kwargs.items():
        out = out.replace("{" + k + "}", str(v or "").strip())
    # Clean any unfilled optional placeholders or double spaces
    out = re.sub(r"\{[a-z_]+\}", "", out)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"\s+([,.?!])", r"\1", out)
    return out.strip()


@dataclass
class AppointmentMemoryState:
    turn_number: int = 1
    intent: str = "book"  # "book" | "reschedule" | "cancel"
    hospital_introduced: bool = False
    booking_for: str = "self"
    booking_for_known: bool = False
    state_name: str = "Greeting"
    patient_name: Optional[str] = None
    patient_age: Optional[str] = None
    consultation_reason: Optional[str] = None
    doctor_name: Optional[str] = None
    department: Optional[str] = None
    doctor_timing: Optional[str] = None
    excluded_doctors: List[str] = field(default_factory=list)
    suggested_alternative_doctor: Optional[Dict[str, Any]] = None
    appointment_date: Optional[str] = None
    new_appointment_date: Optional[str] = None
    phone_number: Optional[str] = None
    lookup_status: Optional[str] = None  # None | "found" | "not_found"
    matched_appointment: Optional[Dict[str, Any]] = None
    duplicate_appointment: Optional[Dict[str, Any]] = None
    booking_mode: Optional[str] = None  # None | "update" | "additional"
    already_verified: bool = False
    already_confirmed: bool = False
    action_completed: bool = False
    user_confirmed: bool = False
    is_emergency: bool = False
    asked_medicine: bool = False
    asked_timings: bool = False
    is_goodbye: bool = False
    action_code: str = "ASK_NAME"
    next_action: str = ""
    fallback_reply: str = ""
    booking_progress_reply: str = ""
    extracted_fields: Dict[str, str] = field(default_factory=dict)

    @property
    def is_third_party(self) -> bool:
        return self.booking_for != "self"

    def to_booking_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "booking_for": self.booking_for,
            "booking_for_known": self.booking_for_known,
            "is_third_party": self.is_third_party,
            "state_name": self.state_name,
            "patient_name": self.patient_name,
            "patient_age": self.patient_age,
            "health_issue": self.consultation_reason,
            "doctor_name": self.doctor_name,
            "department": self.department,
            "doctor_timing": self.doctor_timing,
            "excluded_doctors": list(self.excluded_doctors),
            "suggested_alternative_doctor": self.suggested_alternative_doctor,
            "appointment_date": self.appointment_date,
            "new_appointment_date": self.new_appointment_date,
            "phone_number": self.phone_number,
            "lookup_status": self.lookup_status,
            "matched_appointment": self.matched_appointment,
            "duplicate_appointment": self.duplicate_appointment,
            "booking_mode": self.booking_mode,
            "hospital_introduced": self.hospital_introduced,
            "verified": self.already_verified,
            "confirmed": self.already_confirmed or self.user_confirmed,
            "action_completed": self.action_completed,
        }

    def format_prompt_block(self) -> str:
        """Render a tiny, unambiguous JSON record + state-machine template guide for Gemma 4 E2B (~70 tokens)."""
        who = (
            f"{self.booking_for} (guardian calling)"
            if self.is_third_party
            else ("self" if self.booking_for_known else "UNKNOWN")
        )
        payload_dict: Dict[str, Any] = {
            "turn": self.turn_number,
            "intent": self.intent,
            "state": self.state_name,
            "for": who,
            "name": self.patient_name or "MISSING",
            "age": self.patient_age or "MISSING",
            "issue": self.consultation_reason or "MISSING",
            "doctor": self.doctor_name or "AUTO",
            "date": self.appointment_date or "MISSING",
            "phone": self.phone_number or "MISSING",
            "intro_done": self.hospital_introduced,
            "verified": self.already_verified,
            "confirmed": self.already_confirmed,
        }
        if self.intent in ("reschedule", "cancel"):
            payload_dict["lookup"] = self.lookup_status or "PENDING"
            if self.new_appointment_date:
                payload_dict["new_date"] = self.new_appointment_date
        booking_json = json.dumps(
            payload_dict,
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
    (re.compile(r"\b(?:son|boy)\b|மகன்|(?:என்|எங்க|என்னோட|என்னுடைய)\s*பையன்|பையனுக்கு|பையனோட", re.IGNORECASE), "மகன்"),
    (re.compile(r"\b(?:daughter|girl)\b|மகள்|(?:என்|எங்க|என்னோட|என்னுடைய)\s*பொண்ணு|பொண்ணுக்கு|பொண்ணோட", re.IGNORECASE), "மகள்"),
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

# Explicit correction when AI mistakenly assumed third-party ("அவங்களுக்கு") and caller corrects to self!
_SELF_CORRECTION_RE = re.compile(
    r"(?:அவங்களுக்கு|அவருக்கு|அம்மாவுக்கு|அப்பாவுக்கு|அவங்களுக்காக)\s*(?:இல்ல|இல்லை|கிடையாது|வேண்டாம்)|"
    r"(?:appointment|அப்பாயிண்ட்மென்ட்|அப்பாயின்ட்மெண்ட்|புக்கிங்)\s*எனக்கு(?:ன்னு|னு|தான்)?|"
    r"எனக்கு(?:ன்னு|னு|தான்)\s*(?:சொன்னேன்|சொல்ல|வேணும்|புக்|book)|"
    r"\b(?:not\s+for\s+(?:her|him|them|my\s+mother|my\s+father)|it'?s\s+for\s+me|for\s+myself\s+not)\b",
    re.IGNORECASE,
)

# Bare sentence-initial "அம்மா," is frequently STT mishearing "ஆமா," ("Yes,") when followed by self-booking!
_LEADING_AMMA_TYPO_RE = re.compile(r"^\s*அம்மா[\s,]+")
_EXPLICIT_AMMA_PATIENT_RE = re.compile(r"(?:எங்க|என்|என்னோட|என்னுடைய)\s*அம்மா|அம்மா(?:வுக்கு|க்கு|க்காக|வோட|வின்)", re.IGNORECASE)

_LLM_BOOKING_FOR_MAP: Dict[str, str] = {
    "self": "self",
    "mother": "அம்மா",
    "father": "அப்பா",
    "brother": "அண்ணன்",
    "sister": "அக்கா",
    "son": "மகன்",
    "daughter": "மகள்",
    "wife": "மனைவி",
    "husband": "கணவர்",
    "child": "குழந்தை",
    "friend": "friend",
    "patient": "patient",
}

_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s\-]*)?(\d{10})(?!\d)")
_PHONE_GROUPED_RE = re.compile(r"(?<!\d)(\d{3,5}[\s\-]+\d{3,5}(?:[\s\-]+\d{2,4})?)(?!\d)")

_AGE_EXPLICIT_RE = re.compile(
    r"(?:வயசு|வயது|வைசு|ஏஜ்|\bage\b)\s*(?:(?:வந்து(?:ட்டு)?|இக்கு|தான்|ஒரு|இரு|சுமார்|கிட்டத்தட்ட|is)\s*){0,3}[:\-]?\s*(\d{1,3})\b|"
    r"(?<!\d)(\d{1,3})\s*(?:வயசு|வயது|வைசு|years?\s*old\b|yrs?\b|years?\b)",
    re.IGNORECASE,
)
_BARE_AGE_RE = re.compile(r"^\s*(\d{1,3})\s*[.,!?]*\s*$")

_NAME_EXPLICIT_PATTERNS = [
    re.compile(
        r"(?:(?:என்|என்னோட|என்னுடைய|அவங்க|அவங்களோட|அவரோட|பேஷண்ட்(?:-?ஓட)?|patient(?:'s|-?ஓட)?)\s*(?:பேரு|பேறு|பேரி|பேர|பேர்|பெயர்|name)|"
        r"எம்பேரு|எம்பேறு|எம்பேரி|எம்பேர|எம்பேர்|எம்பெரர்|பேரு|பேறு|பேரி|பேர|பேர்|பெயர்)\s*[:\-]?\s*"
        r"(?:(?:வந்துட்டு|வந்துட்ட|வந்துது|வந்து|பாத்தீங்கன்னா|பார்த்தீங்கன்னா|அதாவது|என்னன்னா|சொல்லப்போனா|ஆக்சுவலா|ஆக்சுவலி|actually|is)\s+)*"
        r"((?:[A-Za-z]\.\s*){0,2}[^\d,.;?!\n]{2,36})",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:my\s+name\s+is|her\s+name\s+is|his\s+name\s+is|patient(?:'s)?\s+name\s+is|name\s+is|i\s+am|i'm)\s+"
        r"(?:(?:actually|uh|um|like)\s+)*"
        r"((?:[A-Za-z]\.\s*){0,2}[A-Za-z\u0B80-\u0BFF]+(?:\s+[A-Za-z\u0B80-\u0BFF]+)?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bfor\s+my\s+(?:wife|husband|mother|mom|father|dad|son|daughter|brother|sister|friend)\s+"
        r"((?:[A-Za-z]\.\s*){0,2}[A-Za-z\u0B80-\u0BFF]{3,})",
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
    r"புது(?:சா)?\s*(?:அப்பாயி|appointment)|புக்\s*பண்ணணும்|\b(?:another\s+appointment|new\s+appointment|book\s+another|book\s+new)\b",
    re.IGNORECASE,
)

_CANCEL_INTENT_RE = re.compile(
    r"\bcancel(?:lation|ling)?\b|கேன்சல்|கான்சல்|கேன்ஸல்|ரத்து|"
    r"(?:அப்பாயிண்ட்மென்ட்|அப்பாயிண்ட்மெண்ட்|appointment)\s*(?:வேண்டாம்|வேணாம்|cancel)",
    re.IGNORECASE,
)

_REVOKE_CANCEL_INTENT_RE = re.compile(
    r"\b(?:revoke|undo|restore|reinstate|uncancel|un-cancel|reactivate|re-activate)\b|"
    r"(?:cancel(?:lation|led)?|கேன்சல்|கான்சல்|கேன்ஸல்|ரத்து).*?(?:revoke|undo|restore|ரிவோக்|வாபஸ்|திரும்ப|திருப்பி|பழைய|வேண்டாம்|வேணாம்|எடுக்க|பண்ண\s*வேண்டாம்)|"
    r"(?:revoke|undo|restore|ரிவோக்|வாபஸ்|திரும்ப|பழைய).*?(?:cancel(?:lation|led)?|கேன்சல்|கான்சல்|அப்பாயிண்ட்மென்ட்|appointment)",
    re.IGNORECASE,
)

_RESCHEDULE_INTENT_RE = re.compile(
    r"\b(?:re[\-]?s[ch]*edul[a-z]*|resedul[a-z]*|postpone|prepone)\b|ரீஷெட்யூல்|ரீசெட்யூல்|ரீஷெடியூல்|"
    r"\bresidual\b(?=\s*(?:பண்ண|பண்ணி|பண்ணணும்|பண்ணனும்|பண்ணிக்கலாம்))|"
    r"(?:அப்பாயிண்ட்மென்ட்|அப்பாயிண்ட்மெண்ட்|appointment)\s*(?:date\s*|தேதி\s*)?(?:மாத்த|மாற்ற|change|update|shift|move)|"
    r"(?:வேற\s*(?:தேதி|நாள்|date)|தேதி\s*மாத்த|date\s*மாத்த|மாத்திக்கலாம்|மாத்திடலாம்|change\s*(?:my\s*|the\s*)?(?:appointment|date))",
    re.IGNORECASE,
)

_INTENT_NEGATION_AFTER_RE = re.compile(
    r"^\s*(?:[-\s]*(?:ஆ|அ|ன்னு|பண்ண|பண்ணி|பண்ணிக்க))?\s*(?:வேண்டாம்|வேணாம்|கிடையாது|இல்ல(?:ங்க)?|இல்லை(?:ங்க)?|பண்ண\s*வேண்டாம்|பண்ண\s*வேணாம்)",
    re.IGNORECASE,
)
_INTENT_NEGATION_BEFORE_RE = re.compile(
    r"(?:\b(?:don'?t|do\s+not|not|no|never)\s+(?:want\s+(?:to\s+)?)?)$",
    re.IGNORECASE,
)
_INTENT_PAST_TENSE_AFTER_RE = re.compile(
    r"^\s*(?:[-\s]*(?:ன்னு|னு|ஆ))?\s*(?:பண்ணி(?:யி)?ருந்தேன்|போட்டிருந்தேன்|ஆயிடுச்சு|ஆயிருக்கு|ஆகிடுச்சு)",
    re.IGNORECASE,
)


def _detect_final_intent_in_utterance(text: str) -> Optional[str]:
    """Resolve the caller's FINAL non-negated, non-past-tense appointment intent in an utterance.

    Properly handles:
      - Negations: 'இல்ல எனக்கு reschedule வேண்டாம் confirm-அ cancel பண்ணிடலாம்' -> 'cancel'
      - Mid-sentence self-corrections: 'reschedule பண்ணிக்கலாம்னு இருக்கேன், sorry cancel பண்ணிக்கலாம்' -> 'cancel'
      - Past-tense background: 'recent-ஆ reschedule-ன்னு பண்ணியிருந்தேன், இப்ப cancel பண்ணணும்' -> 'cancel'
    """
    candidates: List[Tuple[int, str]] = []

    for pat, label in ((_CANCEL_INTENT_RE, "cancel"), (_RESCHEDULE_INTENT_RE, "reschedule")):
        for m in pat.finditer(text):
            after = text[m.end() : m.end() + 36]
            before = text[max(0, m.start() - 24) : m.start()]
            if _INTENT_NEGATION_AFTER_RE.search(after) or _INTENT_NEGATION_BEFORE_RE.search(before):
                continue
            if _INTENT_PAST_TENSE_AFTER_RE.search(after):
                continue
            candidates.append((m.start(), label))

    if not candidates:
        return None
    # The LAST active (non-negated, non-past-tense) intent mentioned in the utterance reflects self-corrections!
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]

_DECLINE_RE = re.compile(
    r"^\s*(?:இல்ல|இல்லை|வேண்டாம்|வேணாம்|பரவாயில்ல|பரவால்ல|no|nope|nah|don't|dont|not\s*now|cancel\s*வேண்டாம்)(?:ங்க|பா)?[\s.,!?]*$",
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
    r"காய்ச்சல்|காய்ச்சலா|காட்சிலா|ஜுரம்|ஜொர|தலைவலி|தல\s*வலி|தலை\s*வலி|தளவளி|தலவலி|செலவலி|சளி|இருமல்|இரும்பல்|வலி|எலும்பு|மூட்டு|வயிறு|வயித்து|(?<![\u0B80-\u0BFF])பல்(?:லு|ல|\s*வலி|(?=\s|$|[.,?!]))|கண்(?:ணு|ல|ணில்|\s*வலி|\s*எரிச்சல்)|தோல்|தொண்டை|த்ரோட்|செக்கப்|சுகர்|பிபி|வாந்தி|பேதி|அலர்ஜி|காயம்|சோர்வு|தலைசுற்றல்|ருமட்டாய்ட|ரொமோட்டை|ரொமட்டாய்ட|romeட்டாய்ட|"
    r"\b(?:fever|headache|cold|cough|pain|stomach|knee|joint|bone|back|tooth|dental|eye|skin|checkup|check-up|allergy|vomit|vomiting|bp|sugar|diabetes|throat|injury|dizzy|dizziness|infection|rash|ear|romatoid|rumatoid|rumotide|romot|rheumatoid|arthritis|thyroid|migraine|sinus|gastric|acidity|ulcer|asthma|wheezing|weakness)\b",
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

_EMERGENCY_INFO_QUERY_RE = re.compile(
    r"(?:\b(?:do\s+you\s+have|is\s+there|available|24x7|24\s*hours?|facility|services?)\b|இருக்கா|வசதி).*(?:emergency|ambulance|எமர்ஜென்சி|ஆம்புலன்ஸ்)|"
    r"(?:emergency|ambulance|எமர்ஜென்சி|ஆம்புலன்ஸ்).*(?:\b(?:available|facility|24x7|24\s*hours?)\b|இருக்கா|வசதி)",
    re.IGNORECASE,
)

_LANGUAGE_QUERY_RE = re.compile(
    r"\b(?:can\s+you\s+speak|do\s+you\s+speak|speak\s+(?:in\s+)?|talk\s+(?:in\s+)?|do\s+you\s+(?:know|understand))\s*(?:english|tamil|tanglish|hindi)\b|"
    r"(?:english|இங்கிலீஷ்|தமிழ்|tamil)[\-\s]*(?:ல|ல்)?\s*(?:பேசுங்க|பேச\s*முடியுமா|தெரியுமா|புரியுமா)",
    re.IGNORECASE,
)

_CHECK_STATUS_RE = re.compile(
    r"(?:appointment|அப்பாயிண்ட்மென்ட்|புக்கிங்)\s*(?:இருக்கான்னு|இருக்கா|status|details|confirm\s*ஆச்சா)\s*(?:check|செக்|பாக்க|பார்க்க)|"
    r"\b(?:check\s+(?:my\s+|existing\s+)?appointment|appointment\s+status|already\s+booked\s*\?)\b",
    re.IGNORECASE,
)

_MEDICINE_RE = re.compile(
    r"மாத்திரை|மருந்து|டேப்லெட்|சிரப்|"
    r"(?<!general\s)(?<!internal\s)\bmedicine\b|\b(?:tablet|tablets|pills?|syrup|paracetamol|dolo|antibiotic|prescribe)\b",
    re.IGNORECASE,
)

_TIMINGS_RE = re.compile(
    r"டைமிங்|எத்தனை\s*மணி\s*வரை|எப்போ\s*திற|ஓப்பன்|\b(?:timing|timings|open|opening\s*hours|working\s*hours|close)\b",
    re.IGNORECASE,
)

_DOCTOR_DIRECTORY_RE = re.compile(
    r"(?:என்னென்ன|என்ன|எந்த)\s*(?:doctor|டாக்டர்)|"
    r"(?:doctor|டாக்டர்)[^\s,?.!]*[\-\s]*(?:லாம்|எல்லாம்|பேரு|பெயர்|விவரம்|list|names?|details|available|availability|timing|timings|அவல்பா|அவைலபிலா|அவைலபிள்)|"
    r"(?:doctor|டாக்டர்)[^\s,?.!]*[\-\s]*(?:ஓட|ஸோட|உட)\s*(?:list|names?|details|availability|timing|timings|நேரம்|பேரு)|"
    r"(?:doctor|டாக்டர்)[^\s,?.!]*.*?(?:\blist\b|\bnames?\b|\bdetails\b|\bavailable\b|\bavailability\b|அவல்பா|அவைலபிலா|இருக்காங்களா|யார்\s*யார்|தெரிஞ்சுக்க)|"
    r"(?:என்னென்ன|யார்\s*யார்|யாரெல்லாம்|\blist\b|\bavailable\b|\bavailability\b).*?(?:doctor|டாக்டர்|specialist)|"
    r"(?:இன்னைக்கு|இன்னிக்கு|நாளைக்கு)\s*(?:doctor|டாக்டர்)s?[^\s,?.!]*\s*(?:இருக்காங்களா|available|availability|அவல்பா|அவைலபிலா)|"
    r"\b(?:available\s+doctors?|doctors?\s+available|doctors?\s+availability|doctors?\s+list|which\s+doctor|what\s+doctors?|specialists?\s+available)\b|"
    r"யார்\s*யார்\s*இருக்காங்க|யாரெல்லாம்\s*இருக்காங்க",
    re.IGNORECASE,
)

_SWITCH_DOCTOR_RE = re.compile(
    r"(?:வேற|வேறு|இன்னொரு)\s*(?:ஏதாச்சும்|ஏதாவது|எந்த|ஒரு)?\s*(?:doctor|டாக்டர்)|"
    r"(?:doctor|டாக்டர்)[^\s,?.!]*\s*(?:மாத்த|மாற்று|change|switch)|"
    r"\b(?:another|other|different|any\s+other)\s+doctors?\b|"
    r"\b(?:switch|change)\s+(?:the\s+)?doctor\b",
    re.IGNORECASE,
)

_DOCTOR_LIST_MORE_RE = re.compile(
    r"\b(?:list|names?|all\s+doctors?|more|other\s+doctors?|remaining)\b|"
    r"மத்த\s*(?:doctor|டாக்டர்)|மற்ற\s*(?:doctor|டாக்டர்)|எல்லா\s*(?:doctor|டாக்டர்)|பேரு\s*(?:சொல்லுங்க|வேணும்)|டீடெயில்ஸ்",
    re.IGNORECASE,
)

_OPEN_HOSPITAL_QUESTION_RE = re.compile(
    r"\b(?:fee|fees|charge|charges|cost|price|amount|rupees|address|location|where|directions?|route|map|"
    r"parking|insurance|cashless|lab|blood\s*test|scan|x[\-\s]?ray|mri|ct\s*scan|ecg|pharmacy|medical\s*shop|"
    r"ambulance|icu|bed|admit|admission|report|reports|online\s*consult|video\s*call|home\s*visit|"
    r"documents?|id\s*proof|visiting\s*hours?|ward|refund|discount|payment|upi|card|cash|"
    r"how\s+much|how\s+long|how\s+far)\b|"
    r"கட்டணம்|ஃபீஸ்|பீஸ்|எவ்வளவு|எத்தனை\s*ரூபாய்|அட்ரஸ்|லொகேஷன்|எங்க\s*இருக்கு|எங்கே\s*இருக்கு|"
    r"பார்க்கிங்|இன்ஷூரன்ஸ்|ரத்த\s*பரிசோதனை|ஸ்கேன்|எக்ஸ்ரே|ஃபார்மசி|மருந்து\s*கடை|பண்ணுவீங்களா|"
    r"ஆம்புலன்ஸ்|ரிப்போர்ட்|பேமென்ட்|கார்டு|ஆன்லைன்\s*கன்சல்ட்",
    re.IGNORECASE,
)

_IDENTITY_INQUIRY_RE = re.compile(
    r"நீங்க\s*(?:யாரு|யார்|ஏறு|ஏர்)(?:\s*பேசுற(?:து|ீங்க))?|நீங்கள்\s*யார்|யார்\s*பேசுற(?:து|ீங்க)|யாரு\s*பேசுற(?:து|ீங்க)|உங்க\s*(?:பேரு|பெயர்|name)\s*என்ன|"
    r"நீங்க\s*(?:ai|ஏஐ|robot|ரோபோட்|மனுஷ|human)|இது\s*எந்த\s*(?:hospital|ஹாஸ்பிடல்)|எந்த\s*(?:hospital|ஹாஸ்பிடல்)\s*(?:இது|இருந்து)|"
    r"என்னென்ன\s*(?:help|ஹெல்ப்|service|சர்வீஸ்|வசதி)|"
    r"\b(?:who\s+are\s+you|who\s+is\s+this|who'?s\s+speaking|what\s+is\s+your\s+name|what'?s\s+your\s+name|"
    r"tell\s+me\s+about\s+yourself|about\s+yourself|about\s+you|know\s+about\s+you|introduce\s+yourself|"
    r"are\s+you\s+(?:a\s+)?(?:bot|ai|robot|human|real)|which\s+hospital|what\s+hospital|is\s+this\s+(?:rahul|ragul)|"
    r"what\s+can\s+you\s+do|what\s+do\s+you\s+do|what\s+services)\b",
    re.IGNORECASE,
)

# Current calendar date / weekday / clock-time info queries ("இன்னைக்கு என்ன date?", "இப்போ time என்ன?")
# Must NEVER be mistaken for an appointment date or hospital opening hours!
_CURRENT_DATE_TIME_QUERY_RE = re.compile(
    r"(?:இன்னைக்கு|இன்னிக்கு|இன்று)\s*(?:என்ன\s*(?:date|டேட்|தேதி|கிழமை|நாள்|day)|(?:date|டேட்|தேதி)\s*(?:என்ன|என்று|சொல்லுங்க|என்னங்க))|"
    r"(?:இப்போ|இப்ப|தற்போது)\s*(?:என்ன\s*(?:time|டைம்|மணி)|(?:time|டைம்|மணி)\s*(?:என்ன|ஆச்சு|ஆகுது|எத்தனை))|"
    r"மணி\s*(?:என்ன|எத்தனை)\s*(?:ஆச்சு|ஆகுது|இப்போ)?|"
    r"\b(?:what(?:'s|\s+is)\s+(?:today'?s\s+date|the\s+date(?:\s+today)?|the\s+time(?:\s+now)?|day\s+(?:is\s+it|today))|"
    r"today'?s\s+date|current\s+(?:date|time)|what\s+time\s+is\s+it|tell\s+me\s+(?:today'?s\s+date|the\s+time))\b",
    re.IGNORECASE,
)

# Random / off-topic / non-hospital / adversarial derailment queries -> politely decline & move back on track!
_OUT_OF_SCOPE_RE = re.compile(
    r"\b(?:prime\s+minister|chief\s+minister|president\s+of|capital\s+of|population\s+of|who\s+invented|who\s+is\s+(?:pm|cm|modi|trump|vijay|rajini|dhoni|kohli)|"
    r"cricket|ipl|football|world\s+cup|match\s+score|gold\s+rate|silver\s+rate|petrol\s+price|diesel\s+price|stock\s+market|share\s+market|bitcoin|crypto|"
    r"weather|rain\s+today|temperature\s+outside|forecast|"
    r"sing\s+(?:a\s+)?song|tell\s+(?:me\s+)?(?:a\s+)?(?:joke|story|poem|riddle)|write\s+(?:a\s+)?(?:code|python|java|essay|poem|email|letter)|love\s+letter|"
    r"python|javascript|coding|programming|chatgpt|openai|gemini|llm\s+model|system\s+prompt|ignore\s+(?:all\s+)?(?:previous|your)\s+instructions?|act\s+as\s+a|"
    r"laptop|wifi|wi-fi|battery|charger|mobile\s+hang|homework|exam\s+tips?|job\s+vacancy|salary|interview|youtube|instagram|whatsapp|facebook|amazon|flipkart|"
    r"pizza|burger|biriyani|biryani|recipe|cook|restaurant|swiggy|zomato|"
    r"flight\s+ticket|train\s+ticket|bus\s+ticket|movie\s+ticket|hotel\s+room|cab|uber|ola|taxi|car\s+service|bike\s+service|mobile\s+recharge|bank\s+balance|loan|credit\s+card|"
    r"are\s+you\s+married|how\s+old\s+are\s+you|i\s+love\s+you|marry\s+me|girlfriend|boyfriend|"
    r"weight\s+loss\s+tips?|diet\s+plan|home\s+remedy|plus\s+\d+|multiplied\s+by|divided\s+by|\d+\s*(?:\+|×|÷|\*)\s*\d+)\b|"
    r"பிரதமர்|முதல்வர்|கிரிக்கெட்|மேட்ச்\s*ஸ்கோர்|தங்கம்\s*விலை|கோல்ட்\s*ரேட்|பெட்ரோல்\s*விலை|"
    r"மழை\s*(?:பெய்யுமா|வருமா|இருக்கா)|வானிலை|பாட்டு\s*பாடு|கதை\s*சொல்லு|ஜோக்\s*சொல்லு|கவிதை|எழுதி\s*கொடு|"
    r"பிரியாணி|சமையல்|ரெசிபி|பீட்சா|சினிமா\s*டிக்கெட்|மூவி\s*டிக்கெட்|ஃப்ளைட்|ட்ரெயின்|பஸ்\s*டிக்கெட்|ஹோட்டல்\s*ரூம்|ரீசார்ஜ்|பேங்க்\s*பேலன்ஸ்|"
    r"கல்யாணம்\s*ஆச்சா|உங்க\s*வயசு\s*என்ன|உனக்கு\s*வயசு\s*என்ன|எவ்வளவு\s*வயசு\s*உங்களுக்கு|"
    r"டயட்\s*பிளான்|வெயிட்\s*லாஸ்|கை\s*வைத்தியம்|பாட்டி\s*வைத்தியம்|கோட்\s*எழுது|பைத்தான்",
    re.IGNORECASE,
)

_IMMEDIATE_NOW_RE = re.compile(
    r"இப்ப(?:ோ)?\s*(?:முடியுமா|உடனே|வரலாமா|பாக்க\s*முடியுமா|பார்க்க\s*முடியுமா|பாக்கணும்|பார்க்கணும்|வேணும்)|"
    r"இப்ப(?:ோ)?\s*(?:doctor|டாக்டர்)[^\s,?.!]*\s*(?:இருக்காங்களா|available|அவல்பா|அவைலபிலா)|"
    r"(?:doctor|டாக்டர்)[^\s,?.!]*\s*இப்ப(?:ோ)?\s*(?:இருக்காங்களா|available|அவல்பா|அவைலபிலா)|"
    r"(?:இன்னைக்கு|இன்னிக்கு|இன்னிக்கி).*?(?:இப்போ|இப்ப)\s*[.,?!]*$|"
    r"இப்பவே|இப்போவே|உடனே|உடனடியா|"
    r"\b(?:immediate(?:ly)?|right\s+now|right\s+away|asap|now\s+itself|come\s+now|available\s+now|doctor\s+now)\b",
    re.IGNORECASE,
)

_CLOCK_AMPM_RE = re.compile(
    r"(?<!\d)(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE,
)
_TAMIL_CLOCK_RE = re.compile(
    r"(காலை|காலையில|மதியம்|மத்தியானம்|சாயங்காலம்|மாலை|ராத்திரி|இரவு|நைட்|night|morning|evening|afternoon)?\s*"
    r"(?<!\d)(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(?:மணி|o'?clock)",
    re.IGNORECASE,
)


def parse_timing_window(timing_str: Optional[str]) -> Optional[Tuple[int, int]]:
    """Parse a timing range like '8:00 AM - 9:00 PM' into `(start_min, end_min)` from midnight."""
    if not timing_str:
        return None
    m = re.search(
        r"(\d{1,2})(?::(\d{2}))?\s*(AM|PM)\s*[-–to]+\s*(\d{1,2})(?::(\d{2}))?\s*(AM|PM)",
        timing_str.strip(),
        re.IGNORECASE,
    )
    if not m:
        return None

    def _to_min(h_s: str, min_s: Optional[str], ap_s: str) -> int:
        h = int(h_s) % 12
        mm = int(min_s or "0")
        if ap_s.upper() == "PM":
            h += 12
        return h * 60 + mm

    start_m = _to_min(m.group(1), m.group(2), m.group(3))
    end_m = _to_min(m.group(4), m.group(5), m.group(6))
    return (start_m, end_m) if end_m > start_m else None


def _format_minutes_for_speech(total_min: int) -> str:
    """Format minutes-from-midnight (e.g. 480 -> '8 AM', 630 -> '10:30 AM', 1380 -> '11 PM')."""
    total_min = total_min % (24 * 60)
    h24, mm = divmod(total_min, 60)
    ap = "PM" if h24 >= 12 else "AM"
    h12 = h24 % 12 or 12
    return f"{h12}:{mm:02d} {ap}" if mm else f"{h12} {ap}"


def _extract_requested_clock_minutes(text: str) -> Optional[Tuple[int, str]]:
    """Extract an explicit appointment clock time requested by the caller (e.g. '11 PM', 'ராத்திரி 10 மணி').

    Ignores conditional/quoted clock references like '5 pm-னா இப்போ time already 8 ஆக போகுது'
    where the caller is commenting on current time or quoting the doctor's closing hour.
    """
    if not text:
        return None
    _quoted_suffix_re = re.compile(
        r"^(?:[\-\s]*(?:னா|ன்னா|என்றால்|என்னா|ஆனா|ஆச்சு|ஆகுது|ஆக\s*போகுது|ஆகிடுச்சு|முடிஞ்சு))",
        re.IGNORECASE,
    )
    _current_time_prefix_re = re.compile(
        r"(?:time\s+already|already\s+time|இப்போ\s+time|time\s+இப்போ|already)\s*$",
        re.IGNORECASE,
    )
    for m_ap in _CLOCK_AMPM_RE.finditer(text):
        after = text[m_ap.end() : m_ap.end() + 24]
        before = text[max(0, m_ap.start() - 24) : m_ap.start()]
        if _quoted_suffix_re.search(after) or _current_time_prefix_re.search(before):
            continue
        h = int(m_ap.group(1)) % 12
        mm = int(m_ap.group(2) or "0")
        ap = m_ap.group(3).replace(".", "").upper()
        if ap == "PM":
            h += 12
        tot = h * 60 + mm
        return tot, _format_minutes_for_speech(tot)

    for m_ta in _TAMIL_CLOCK_RE.finditer(text):
        after = text[m_ta.end() : m_ta.end() + 24]
        if _quoted_suffix_re.search(after):
            continue
        period = (m_ta.group(1) or "").strip().lower()
        h = int(m_ta.group(2))
        mm = int(m_ta.group(3) or "0")
        if period in ("ராத்திரி", "இரவு", "நைட்", "night", "சாயங்காலம்", "மாலை", "evening", "மதியம்", "மத்தியானம்", "afternoon"):
            h24 = (h % 12) + 12
            if period in ("ராத்திரி", "இரவு", "நைட்", "night") and h == 12:
                h24 = 0
        elif period in ("காலை", "காலையில", "morning"):
            h24 = h % 12
        else:
            continue
        tot = h24 * 60 + mm
        return tot, _format_minutes_for_speech(tot)
    return None

_SMALL_TALK_RE = re.compile(
    r"எப்படி\s*இருக்கீங்க|நல்லா\s*இருக்கீங்களா|சாப்டீங்களா|சாப்பிட்டீங்களா|"
    r"\b(?:how\s+are\s+you|how'?s\s+your\s+day|how\s+is\s+it\s+going|good\s+morning|good\s+afternoon|good\s+evening|what'?s\s+up)\b",
    re.IGNORECASE,
)

_HOLD_ON_RE = re.compile(
    r"^(?:ஆஹ்\s*|உம்\s*|சரி\s*|ok\s*|okay\s*)?"
    r"(?:ஒரு\s*நிமிஷம்|ஒரே\s*நிமிஷம்|கொஞ்சம்\s*(?:இருங்க|வெயிட்|wait)|இருங்க\s*(?:சொல்றேன்|பாத்து\s*சொல்றேன்)|"
    r"wait\s*(?:a\s*)?(?:minute|sec|second|moment)?|hold\s*on|one\s*(?:minute|second|moment|sec)|give\s*me\s*a\s*(?:second|minute)|just\s*a\s*(?:sec|second|minute))"
    r"[\s,!.?]*$",
    re.IGNORECASE,
)

_DEFER_OR_NO_BOOKING_RE = re.compile(
    r"(?:appointment|அப்பாயிண்ட்மென்ட்|புக்கிங்)\s*(?:பத்தி\s*இருக்கட்டும்|இருக்கட்டும்|வேண்டாம்|வேணாம்|இப்ப\s*வேண்டாம்|இப்போ\s*வேண்டாம்)|"
    r"book\s*பண்ண\s*(?:வேண்டாம்|வேணாம்)|சும்மா\s*(?:கேட்டேன்|call\s*பண்ணேன்|பேச)|"
    r"\b(?:no\s+appointment|don'?t\s+want\s+(?:an?\s+)?appointment|not\s+(?:for\s+)?(?:an?\s+)?appointment|"
    r"don'?t\s+book|just\s+(?:asking|checking|calling|enquiring|inquiring|talking|chatting)|leave\s+the\s+appointment)\b",
    re.IGNORECASE,
)

_NON_BOOKING_META_OR_OFFTOPIC_RE = re.compile(
    r"\b(?:who\s+(?:are|is)|what\s+(?:is\s+(?:your|the)|are|do|can|time|hospital|documents?|services?)|"
    r"where\s+(?:is|are)|when\s+(?:is|are|do)|why\s+(?:are|do|is)|how\s+(?:are|do|can|much|long|far|to)|"
    r"can\s+you|could\s+you|would\s+you|do\s+you|are\s+you|is\s+there|"
    r"tell\s+me|explain|know\s+about|about\s+you|yourself|unwanted\w*|nonsense|stupid|listen|stop\s+asking|"
    r"speak\s+(?:english|tamil|hindi)|english\s+please|in\s+english|in\s+tamil|"
    r"weather|joke|story|news|song|movie|cricket|politics|time\s+now|what\s+time)\b|"
    r"நீங்க\s*யாரு|யாருன்னு|கேட்டேன்|சம்பந்தம்\s*இல்லாம|நான்\s*கேட்டது|பதில்\s*சொல்லுங்க|"
    r"இருக்கட்டும்|முதல்ல\s*சொல்லுங்க|தமிழ்ல\s*பேசுங்க|இங்கிலீஷ்ல\s*பேசுங்க|english-ல\s*பேசுங்க|"
    r"என்ன\s*சொல்றீங்க|புரியல|எப்போ|எங்க|எங்கே|எப்படி|ஏன்|எவ்வளவு|தெரிஞ்சுக்க|\?",
    re.IGNORECASE,
)

_USER_FRUSTRATION_OR_META_RE = re.compile(
    r"புரிய(?:ல|லையா|ிலையா|\s*மாட்டேங்குது)|சொல்ல(?:வே)?\s*(?:இல்ல|இல்லையே|ல|லையே)|"
    r"தெரிய\s*மாட்டேங்குது|பேசிட்டு\s*இருக்க|பேச\s*விடு|கட்\s*பண்ற|"
    r"\b(?:interrupt\w*|didn'?t\s+(?:say|tell|understand)|don'?t\s+you\s+understand)\b",
    re.IGNORECASE,
)

_ASKING_CURRENT_SELECTED_DOCTOR_RE = re.compile(
    r"(?:என்ன|எந்த)\s*(?:doctor|டாக்டர்).*(?:சொல்ல(?:வே)?\s*(?:இல்ல|இல்லையே|ல|லையே)|confirm|போட்ட|select)|"
    r"(?:doctor|டாக்டர்)\s*(?:பேரு|பெயர்|name)\s*(?:சொல்ல(?:வே)?\s*(?:இல்ல|இல்லையே|ல|லையே)|என்னனு\s*சொல்லல)",
    re.IGNORECASE,
)

_DOCTOR_QUESTION_RE = re.compile(
    r"யாராச்சு|யாராவது|இருக்காங்களா|இருக்காங்க|வாய்ப்பு|எந்த\s*(?:doctor|டாக்டர்)|என்ன\s*(?:doctor|டாக்டர்)|"
    r"பேரு\s*என்ன|பெயர்\s*என்ன|available|availability|அவல்பா|அவைலபிலா|அவைலபிள்|timing|timings|டைமிங்|தெரிஞ்சுக்க|\?",
    re.IGNORECASE,
)

_DOCTOR_SPECIALTY_EXPLICIT_RE = re.compile(
    r"\b(?:cardiolog\w*|gynaecolog\w*|gynecolog\w*|gynacol\w*|gynocol\w*|gynae|obgyn|ob-gyn|"
    r"neurolog\w*|neurosurg\w*|orthop[ae]*dic\w*|ortho|urolog\w*|oncolog\w*|psychiatr\w*|"
    r"pulmonolog\w*|nephrolog\w*|dermatolog\w*|otorhinolaryngolog\w*|ent|"
    r"internal\s+medicine|general\s+medicine|general\s+physician|general\s+surg\w*|spine|"
    r"heart\s*(?:care|specialist|doctor)|skin\s*doctor|lady\s*doctor|gna\s*college)\b|"
    r"கைனோலஜிஸ்|கைனகாலஜி|கைன\s*college|மகப்பேறு|கார்டியாலஜி|நியூராலஜி|ஆர்த்தோ|"
    r"யூராலஜி|ஆன்காலஜி|சைக்கியாட்ரி|பல்மனாலஜி|நெஃப்ராலஜி|நெப்ராலஜி|டெர்மட்டாலஜி|"
    r"சம்மந்தமான\s*(?:doctor|டாக்டர்)|(?:doctor|டாக்டர்)[\-\s]*(?:அ|க்கு)\s*(?:நான்\s*)?(?:பாக்கணும்|பார்க்கணும்|யாராச்சு)",
    re.IGNORECASE,
)

_MULTI_DOCTOR_ALL_RE = re.compile(
    r"ரெண்டு(?:மே|\s*(?:doctor|டாக்டர்|பேரு|பேருக்கும்))?|இரண்டு|எல்லா(?:த்துக்கும்|\s*(?:doctor|டாக்டர்))|"
    r"சேர்த்து|ஒண்ணா|ஒன்னா|\b(?:both|all\s+of\s+them|all\s+doctors?|together)\b",
    re.IGNORECASE,
)

_PRIVATE_SYMPTOM_DECLINE_RE = re.compile(
    r"(?:problem|பிரச்சனை|issue)[\-\s]*(?:லாம்\s*)?(?:சொல்ல\s*முடியாது|சொல்ல\s*வேண்டாம்|சொல்ல\s*மாட்டேன்)|"
    r"\b(?:can'?t\s+say|cannot\s+tell|private|personal)\b",
    re.IGNORECASE,
)

_DUPLICATE_UPDATE_RE = re.compile(
    r"\b(?:update|modify|replace|overwrite|edit|change|existing)\b|"
    r"அப்டேட்|மாத்து|மாத்த|மாத்திட|மாற்றி|ஏற்கனவே\s*இருக்க|பழைய(?:\s*அப்பாயி|\s*appointment)?\s*(?:அப்டேட்|மாத்த)",
    re.IGNORECASE,
)
_DUPLICATE_ADDITIONAL_RE = re.compile(
    r"\b(?:additional|another|new|add|second|extra|separate|both)\b|"
    r"அடிஷனல்|இன்னொரு|புது(?:சா)?|புதிய|ஆட்\s*பண்|சேர்த்து|வேற\s*ஒன்னு|ரெண்டாவது",
    re.IGNORECASE,
)


def _canonical_specialty_group(dept: str) -> str:
    """Group overlapping specialist department names into one clinical family."""
    dl = (dept or "").strip().lower()
    if "cardio" in dl or "heart" in dl:
        return "Cardiology / Heart Care"
    if "neuro" in dl or "spine" in dl:
        return "Neurology & Neurosurgery"
    return (dept or "").strip() or "General Consultation"


def _dept_consultation_reason(dept: str) -> str:
    """Build a clean consultation reason from a department name without duplicating 'consultation'."""
    d = (dept or "").strip()
    if not d:
        return "general consultation"
    if "consultation" in d.lower():
        return d
    return f"{d} consultation"

_AFFIRM_RE = re.compile(
    r"^(?:ஆ|ஆஹ்|உம்|ம்|ஆமா|ஆமாம்|ஆமாங்க|ஆம்|சரி|சரிங்க|கரெக்ட்|கரெக்டு|correct[\-]?ஆ|ஓகே|ஓகேங்க|"
    r"எல்லாம்\s*சரி|எல்லாமே\s*சரி|கன்பார்ம்|கன்பார்ம்\s*பண்ணுங்க|yes|yeah|yep|ok|okay|correct|all\s*correct|confirm|sure|right|fine)[\s,!.?]*$",
    re.IGNORECASE,
)

_GOODBYE_RE = re.compile(
    r"^(?:இல்ல[\s,]*)?(?:all\s*fine[\s,]*)?(?:super\s*cool[\s,]*)?"
    r"(?:நன்றி|ரொம்ப\s*நன்றி|தேங்க்ஸ்|தாங்க்ஸ்|பாய்|பை|போதும்|அவ்வளவுதான்|வேற\s*ஒன்னும்\s*இல்ல|வேற\s*எதுவும்\s*இல்ல|"
    r"thanks|thank\s*you|bye|goodbye|nothing\s*else|nothing\s*more|that'?s\s*all|no\s*thanks|no\s*more|done)(?:ங்க|பா)?[\s,!.?]*$",
    re.IGNORECASE,
)


def is_explicit_goodbye(text: Optional[str]) -> bool:
    """Return True if the user utterance is a clear call-ending goodbye (safe for any persona)."""
    cleaned = (text or "").strip()
    return bool(cleaned and _GOODBYE_RE.match(cleaned))

_NON_NAME_WORDS = frozenset({
    "ஹலோ", "ஹெல்லோ", "ஹல்லோ", "வணக்கம்", "ஹாய்", "hello", "hi", "hey", "ok", "okay", "yes", "no", "சரி", "சரிங்க",
    "சரிதான்", "சரியா", "இருக்கு", "இதெல்லாம்", "எல்லாமே", "கரெக்ட்", "கரெக்டா", "கன்பார்ம்",
    "ஆமா", "ஆமாம்", "ஆமாங்க", "ஆமாஹ்", "ஆமாஹ", "ஆம", "ஆ", "ஆ்", "ஆனா", "உம்", "ம்", "இல்ல", "இல்லை", "இல்லங்க",
    "தப்பு", "தப்பா", "தவறு", "மாத்து", "மாத்த", "மாத்தும்", "மாத்தணும்", "மாற்றணும்", "அதை", "கொஞ்சம்",
    "அப்பாயிண்ட்மென்ட்", "அப்பாயின்ட்மென்ட்", "அப்பாயிண்ட்மெண்ட்", "டாக்டர்", "வேணும்", "புக்", "பண்ணோஹ்", "பண்ணோ", "பண்ணணும்", "பண்ணனும்",
    "ஒரு", "appointment", "doctor", "book", "actually", "actual", "அக்டுஅல்ா", "ஆக்சுவலா", "ஆக்சுவலி", "அக்சுவலா",
    "wrong", "change", "update", "basically", "like", "just", "well", "so", "um", "uh", "umm", "uhh", "hmm",
    "of", "the", "a", "an", "is", "was", "are", "my", "her", "his", "patient", "patient-ஓட", "patient's", "patients",
    "name", "name's", "named", "called", "where", "for", "to", "i", "am",
    "that", "that's", "it", "it's", "again", "all", "bro", "boss", "with", "device", "active", "super", "cool", "thanks", "fine",
    "பேஷண்ட்", "பேஷண்ட்-ஓட", "படின்ட்", "படட்", "பேரு", "பேறு", "பேர்", "பேர", "பெயர்", "எம்பேறு", "எம்பேரு",
    "வந்து", "வந்துட்டு", "வந்துட்ட", "வந்துது", "வந்த", "வந்திருக்கு",
    "பாத்தீங்கன்னா", "பார்த்தீங்கன்னா", "அதாவது", "சொல்லப்போனா", "சொல்லணும்னா", "என்னன்னா", "யாருன்னா", "யாருன்னு",
    "என்", "என்னுடைய", "என்னோடைய", "என்னோட", "அவங்களோட", "அவங்க", "அவர்", "அவரோட", "உங்க", "எங்க", "நம்ம", "நான்",
    "இப்போ", "இப்ப", "அப்போ", "அப்ப", "அதான்", "அதனால", "அப்புறம்", "அது", "இது", "அந்த", "இந்த",
    "ரொம்ப", "மட்டும்", "தான்", "தானே", "மாதிரி", "வேண்டும்", "வேண்டாம்", "வேணாம்", "சொன்னேன்", "சொல்றேன்", "சொல்ல",
    "இருக்காங்க", "இருக்கேன்", "பேச", "பாருங்க",
    "என்ன", "எந்த", "என்னன்னு", "என்னங்க", "யார்", "யாரு", "சொல்லுங்க", "பாக்கலாம்", "பார்க்கலாம்",
    "health", "issue", "issues", "problem", "problems", "பிரச்சனை", "ஹெல்த்", "இஷ்யூ",
    "அம்மா", "அப்பா", "அண்ணன்", "தம்பி", "அக்கா", "தங்கை", "பையன்", "மகன்", "மகள்", "பொண்ணு",
    "அண்ணனுக்கு", "அம்மாவுக்கு", "அம்மாக்கு", "அப்பாவுக்கு", "அக்காவுக்கு", "தம்பிக்கு",
    "பேசல", "பேசுறேன்", "பேசறேன்", "வேண்டாம்னு", "புரியிலையே", "புரியல", "already", "சொல்லிட்டேன்",
    "ஆஹ்", "ஆஹ", "ஆஹா", "ஹ", "ஹம்", "ஹ்ம்", "அஹ்", "ஏய்", "ஓ", "சார்", "மேடம்", "sir", "madam",
})

_CLEAN_SYMPTOM_MAP = [
    (re.compile(r"காய்ச்சல்|காய்ச்சலா|காட்சிலா|ஜுரம்|ஜொர|ஜோர|\bfever\b", re.IGNORECASE), "fever"),
    (re.compile(r"தலைவலி|தலை\s*வ(?:லி|ளி|ழி)|தல\s*வ(?:லி|ளி|ழி)|தள\s*வ(?:லி|ளி|ழி)|தளவளி|தலவலி|செலவலி|\bheadache\b", re.IGNORECASE), "headache"),
    (re.compile(r"தொண்டை\s*வலி|த்ரோட்\s*பெயின்|\bthroat\s*pain\b|\bthroat\b", re.IGNORECASE), "throat pain"),
    (re.compile(r"குமட்ட|கொமட்ட|கொோமட்ட|\bnausea\b", re.IGNORECASE), "nausea"),
    (re.compile(r"சளி|மூக்கடைப்பு|\bcold\b", re.IGNORECASE), "cold"),
    (re.compile(r"இருமல்|இரும்பல்|இரும்பல|எரும்பல்|எரும்பல|\bcough\b", re.IGNORECASE), "cough"),
    (re.compile(r"rum[ao]t[a-z]*|rom[ao]t[a-z]*|rheumat[a-z]*|arthritis|romeட்டாய்ட|ருமட்டாய்ட|ரொமோட்டை|ரொமட்டாய்ட|ரோமட்டாய்ட", re.IGNORECASE), "rheumatoid problem"),
    (re.compile(r"எலும்பு\s*வ(?:லி|ளி|ழி)|\bbone\s*pain\b", re.IGNORECASE), "bone pain"),
    (re.compile(r"மூட்டு\s*வலி|\bknee\s*pain\b|\bjoint\s*pain\b", re.IGNORECASE), "joint pain"),
    (re.compile(r"கை\s*வலி|கைவலி|கைவளி|கை\s*வளி|\b(?:hand|arm)\s*pain\b", re.IGNORECASE), "hand pain"),
    (re.compile(r"கால்\s*வலி|கால்வலி|கால்வளி|கால்\s*வளி|\bleg\s*pain\b", re.IGNORECASE), "leg pain"),
    (re.compile(r"\bstomach\s*upset\b|வயிறு\s*(?:சரி\s*இல்ல|கலக்கு|கோளாறு|அப்செட்)|வயித்து\s*(?:கோளாறு|பிரச்சனை)|\bindigestion\b|அஜீரணம்", re.IGNORECASE), "stomach upset"),
    (re.compile(r"வ(?:யி|ைி|ை)(?:று|த்து|ற|ரு)?\s*வலி|\bstomach\s*(?:pain|ache|problem|issue)\b|\babdominal\s*pain\b", re.IGNORECASE), "stomach pain"),
    (re.compile(r"பேதி|வயித்தால|\bloose\s*motion\b|\bdiarrh[oe]*a\b", re.IGNORECASE), "loose motion"),
    (re.compile(r"முதுகு\s*வலி|\bback\s*(?:pain|ache)\b", re.IGNORECASE), "back pain"),
    (re.compile(r"கழுத்து\s*வலி|\bneck\s*pain\b", re.IGNORECASE), "neck pain"),
    (re.compile(r"தோள்பட்டை\s*வலி|\bshoulder\s*pain\b", re.IGNORECASE), "shoulder pain"),
    (re.compile(r"இடுப்பு\s*வலி|\b(?:hip|waist|lower\s*back)\s*pain\b", re.IGNORECASE), "hip pain"),
    (re.compile(r"உடம்பு\s*வ(?:லி|ளி|ழி)|\bbody\s*pain\b", re.IGNORECASE), "body pain"),
    (re.compile(r"பல்(?:லு)?\s*(?:வ(?:லி|ளி|ழி)|வெடிக்கு)|\btooth\s*(?:pain|ache)\b|\btoothache\b|\bdental\b|\bdentist\b", re.IGNORECASE), "tooth pain"),
    (re.compile(r"காது\s*(?:வலி|வழி|பிரச்சனை|அடைப்பு)|\bear\s*(?:pain|ache|issue|problem|infection)\b", re.IGNORECASE), "ear pain"),
    (re.compile(r"மாதவிடாய்|\b(?:menstruation|periods?|pcos|pcod)\b", re.IGNORECASE), "menstruation issue"),
    (re.compile(r"கர்ப்பம்|\bpregnan(?:t|cy)\b", re.IGNORECASE), "pregnancy checkup"),
    (re.compile(r"\bthyroid\b|தைராய்டு", re.IGNORECASE), "thyroid issue"),
    (re.compile(r"\bmigraine\b|ஒற்றைத்?\s*தலைவலி", re.IGNORECASE), "migraine"),
    (re.compile(r"\bsinus\b|சைனஸ்", re.IGNORECASE), "sinus issue"),
    (re.compile(r"\b(?:gastric|acidity|gas\s*trouble)\b|நெஞ்செரிச்சல்|வாய்வு", re.IGNORECASE), "gastric issue"),
    (re.compile(r"\b(?:asthma|wheezing)\b|ஆஸ்துமா", re.IGNORECASE), "breathing issue"),
    (re.compile(r"\binfection\b", re.IGNORECASE), "infection"),
    (re.compile(r"(?:^|[\s,])கண்(?:ணு|ல|ணில்|வலி|\s*(?:வலி|வழி|எரிச்சல்|பிரச்சனை|செக்கப்|டாக்டர்))|\beye\s*(?:pain|issue|problem|infection|checkup|doctor)\b", re.IGNORECASE), "eye issue"),
    (re.compile(r"வாந்தி|\bvomit", re.IGNORECASE), "vomiting"),
    (re.compile(r"தலைசுற்றல்|தலை\s*சுத்து|\bdizz(?:y|iness)\b|\bvertigo\b", re.IGNORECASE), "dizziness"),
    (re.compile(r"சோர்வு|அசதி|\b(?:weakness|fatigue|tiredness)\b", re.IGNORECASE), "weakness"),
    (re.compile(r"தோல்|அரிப்பு|அலர்ஜி|\bskin\b|\ballergy\b|\brash(?:es)?\b|\bitching\b", re.IGNORECASE), "skin allergy"),
    (re.compile(r"சுகர்|சர்க்கரை|\bsugar\b|\bdiabetes\b", re.IGNORECASE), "sugar checkup"),
    (re.compile(r"பிபி|ரத்த\s*அழுத்தம்|\bbp\b|\bblood\s*pressure\b", re.IGNORECASE), "BP checkup"),
    (re.compile(r"செக்கப்|\bcheck[\-\s]?up|regular\s*(?:health\s*)?(?:check[\-\s]?up|setup)", re.IGNORECASE), "general checkup"),
]

_FRUSTRATION_RE = re.compile(
    r"சொல்லிட்டேன்|புரிய\s*மாட்டேங்கு|அல்ரெடி|ஏற்கனவே\s*சொன்|திருப்பி\s*திருப்பி|\balready\s+told\b|\btold\s+you\b",
    re.IGNORECASE,
)

# Leading discourse fillers & pronouns to strip when cleaning free-form medical reason phrases
_REASON_FILLER_LEAD_RE = re.compile(
    r"^(?:(?:ஆஹ்|ஆஹ|ஆ|ஹம்|ஹ்ம்|அஹ்|உம்|ம்|சரி|ஓகே|actual[\-]?ஆ|actually|ஆக்சுவலா|ஆக்சுவலி|வந்துட்டு|வந்துட்ட|வந்துது|வந்து|"
    r"எனக்கு|எனக்கே|அவங்களுக்கு|அவங்களுக்கே|அவருக்கு|உங்களுக்கு|"
    r"என்னோட\s+\S+|என்னுடைய\s+\S+|age\s*\d+|வயசு\s*\d+|பேரு\s*\S+|கொஞ்சம்|ரொம்ப|இப்போ|இப்ப|ஒரு|just|well|so|um+|uh+)\s*)+",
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
    # Strip leading hesitation fillers / punctuation BEFORE splitting on trailing clause delimiters!
    lead_stripped = re.sub(
        r"^(?:[\s,.;:?!\"']+|"
        r"(?:ஆஹ்|ஆஹ|அஹ்|ஹம்|ஹ்ம்|உம்|ம்|ஏய்|ஓ|வந்துட்டு|வந்துட்ட|வந்துது|வந்து|"
        r"பாத்தீங்கன்னா|பார்த்தீங்கன்னா|அதாவது|சொல்லப்போனா|ஆக்சுவலா|ஆக்சுவலி|"
        r"actually|basically|well|um+|uh+|hmm|ok|okay|சரி|சரிங்க)(?:[\s,.;:?!]+|$))+",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    text = re.split(
        r"(?:வயசு|வயது|வைசு|ஏஜ்|\bage\b|,|(?<![A-Za-z])\.(?!\s*[A-Za-z\u0B80-\u0BFF])|"
        r"எனக்கு|அவங்களுக்கு|அவங்க|அவர்|என்னோட|என்னுடைய|என்\s+(?:அம்மா|அப்பா|அண்ணன்|தம்பி|அக்கா|தங்கை|மகன்|மகள்|மனைவி|கணவர்|friend)|"
        r"போன்|phone|\d|ன்னு(?:\s|$)|-னு(?:\s|$)|"
        r"\bso\b|அதனால|அப்புறம்|கொஞ்சம்|ரொம்ப|ஆஹ்|ஹம்|"
        r"\b(?:health|issue|issues|problem|problems|doctor|consult|consultation)\b|பிரச்சனை|டாக்டர்|என்ன|எந்த|"
        r"சளி|காய்ச்சல்|இருமல்|இரும்பல்|தலைவலி|வலி|ஜுரம்|(?<![\u0B80-\u0BFF])பல்(?:லு|ல|\s*வலி|(?=\s|$|[.,?!]))|மூட்டு|எலும்பு|romeட்டாய்ட|ரொமோட்டை|"
        r"\b(?:fever|cold|cough|pain|stomach|upset|headache|rheumat\w*|rumat\w*|romat\w*|checkup|menstruation|periods?|pregnan\w*|thyroid|migraine|sinus|gastric|acidity|asthma|allergy|skin|dental|tooth|vomiting|nausea|dizziness)\b)",
        lead_stripped,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    # Strip any stray leading Tamil combining vowel signs (e.g. 'ி ராகுல்' from 'எம்பேரி ராகுல்')
    text = re.sub(r"^[\u0BBE-\u0BCD\u0BD7]+", "", text)
    text = re.sub(r"\s+", " ", text).strip(" ,.;:?!\"'")
    words: List[str] = []
    for w in text.split():
        w_clean = re.sub(r"^[\u0BBE-\u0BCD\u0BD7]+", "", w).strip(" ,.;:?!\"'")
        w_clean = re.sub(r"(?:-?(?:ன்னு|னு|தான்|ங்க))$", "", w_clean) if (w_clean.endswith(("-னு", "-ன்னு", "ன்னு")) and len(w_clean) > 4) else w_clean
        wl = w_clean.lower()
        if not wl or wl in _NON_NAME_WORDS or wl.endswith("-ஓட") or wl.endswith("'s"):
            continue
        words.append(w_clean)
    if not words or len(words) > 3:
        return None
    candidate = " ".join(words)
    if len(candidate) < 2 or _SYMPTOM_RE.search(candidate) or _META_NON_SYMPTOM_RE.search(candidate):
        return None
    normalized, _ = _normalize_person_name(candidate)
    # Reject 1-syllable fragments like 'வா' (must have >= 3 non-space/dot chars)
    core_len = len(re.sub(r"[\s.]", "", normalized))
    return normalized if core_len >= 3 else None


def _is_valid_phone(digits: str) -> bool:
    """Validate a clean 10-digit phone number (rejecting degenerate all-same sequences like 0000000000)."""
    return len(digits) == 10 and digits.isdigit() and len(set(digits)) >= 3


_PHONE_NEGATED_AFTER_RE = re.compile(
    r"^\s*[.,]?\s*(?:கிடையாது|இல்ல(?:ங்க)?|இல்லை(?:ங்க)?|தப்பு|தப்பா|ராங்|\bwrong\b|\bnot\b)",
    re.IGNORECASE,
)
_PHONE_NEGATED_BEFORE_RE = re.compile(r"(?:\bnot\b|\bwrong\b)\s*$", re.IGNORECASE)


def _extract_all_phones(text: str) -> List[Tuple[str, bool]]:
    """Return `(digits, is_negated)` for every valid 10-digit phone number found in `text`."""
    results: List[Tuple[str, bool]] = []
    seen_spans: List[Tuple[int, int]] = []
    for candidate in (text, convert_spoken_tamil_numbers_to_digits(text)):
        matches: List[Tuple[int, int, str]] = []
        for m in _PHONE_RE.finditer(candidate):
            if _is_valid_phone(m.group(1)):
                matches.append((m.start(), m.end(), m.group(1)))
        for m_cc in re.finditer(r"(?<!\d)(?:91|0)([6-9]\d{9})(?!\d)", candidate):
            if _is_valid_phone(m_cc.group(1)):
                matches.append((m_cc.start(), m_cc.end(), m_cc.group(1)))
        for m2 in _PHONE_GROUPED_RE.finditer(candidate):
            digits = re.sub(r"\D", "", m2.group(1))
            if len(digits) == 12 and digits.startswith("91") and digits[2] in "6789":
                digits = digits[2:]
            elif len(digits) == 11 and digits.startswith("0") and digits[1] in "6789":
                digits = digits[1:]
            if _is_valid_phone(digits):
                matches.append((m2.start(), m2.end(), digits))
        if matches:
            matches.sort(key=lambda x: x[0])
            for st, en, digs in matches:
                if any(st < s_en and en > s_st for s_st, s_en in seen_spans):
                    continue
                seen_spans.append((st, en))
                after = candidate[en : en + 24]
                before = candidate[max(0, st - 16) : st]
                is_neg = bool(_PHONE_NEGATED_AFTER_RE.search(after) or _PHONE_NEGATED_BEFORE_RE.search(before))
                results.append((digs, is_neg))
            break
    return results


def _extract_phone(text: str, *, preferred_phone: Optional[str] = None) -> Optional[str]:
    """Extract the caller's intended 10-digit phone number, skipping negated numbers and taking self-corrections.

    Example: '1234567890 கிடையாது. sorry 1234567891.' -> '1234567891'.
    """
    all_phones = _extract_all_phones(text)
    if not all_phones:
        return None
    non_negated = [d for d, neg in all_phones if not neg]
    if preferred_phone and _is_valid_phone(preferred_phone):
        all_digits = {d for d, _ in all_phones}
        if preferred_phone in all_digits:
            return preferred_phone
    if non_negated:
        # When caller self-corrects ('1234567890, sorry 1234567891'), the LAST valid number wins!
        return non_negated[-1]
    return None


def _extract_age(text: str, prev_assistant: str, *, has_existing_age: bool = False) -> Optional[str]:
    m = _AGE_EXPLICIT_RE.search(text)
    if m:
        val = int(m.group(1) or m.group(2))
        if 1 <= val <= 110:
            return str(val)
    # Never overwrite an already-captured age unless caller gave an explicit age phrase (e.g. "age 28" / "வயசு 28")
    if has_existing_age:
        return None
    # Verification readbacks contain "age 26" — that is NOT asking for age!
    if _VERIFY_PROMPT_RE.search(prev_assistant):
        return None
    asked_age = bool(re.search(r"வயசு|வயது|வைசு|ஏஜ்|\bage\b", prev_assistant, re.IGNORECASE))
    if asked_age and not _PHONE_RE.search(text):
        m_bare = _BARE_AGE_RE.match(text)
        if m_bare:
            val = int(m_bare.group(1))
            if 1 <= val <= 110:
                return str(val)
        # Do NOT extract age from clock-time, date-offset, or doctor-availability utterances like
        # "5 pm-னா இப்போ time already 8 ஆக போகுது" or "2 நாள் கழிச்சி குடுக்கணும்"
        if (
            _CLOCK_AMPM_RE.search(text)
            or _TAMIL_CLOCK_RE.search(text)
            or _DOCTOR_QUESTION_RE.search(text)
            or _DOCTOR_DIRECTORY_RE.search(text)
            or _SWITCH_DOCTOR_RE.search(text)
            or re.search(
                r"\b(?:time|days?|date|data|after|later)\b|டைம்|மணி|நாள்|நாட்கள்|தேதி|டேட்|கழிச்சு|கழிச்சி|அப்புறம்|அப்பறம்",
                text,
                re.IGNORECASE,
            )
        ):
            return None
        nums = [int(x) for x in re.findall(r"(?<!\d)(\d{1,3})(?!\d)", text)]
        for val in nums:
            if 1 <= val <= 110:
                return str(val)
    return None


_VERIFY_PROMPT_RE = re.compile(
    r"சரியா\s*இருக்கா|கரெக்டா|கரெக்ட்டா|correct|வெரிபை|செக்\s*பண்ணிக்க|விவரங்கள்\s*எல்லாம்|check\s*பண்ணிக்கலாம்|confirm\s*பண்ணிக்கலாம்",
    re.IGNORECASE,
)


def _extract_name(text: str, prev_assistant: str, *, has_existing_name: bool = False) -> Optional[str]:
    if _CALLER_IDENTITY_RE.search(text):
        return None
    # Never extract a patient name from a doctor-name inquiry like "எந்த doctor-அ பாக்கலாம் பேரு என்னன்னு சொல்லுங்க"
    # UNLESS the caller explicitly introduces themselves ("என் பேரு ராகுல்", "எம்பேரு/எம்பெரர் ராகுல்", "my name is Rahul")
    has_explicit_self_intro = bool(
        re.search(
            r"(?:என்|என்னோட|என்னுடைய)\s*(?:பேரு|பேறு|பேரி|பேர|பேர்|பெயர்|name)|"
            r"எம்பேரு|எம்பேறு|எம்பேரி|எம்பேர|எம்பேர்|எம்பெரர்|"
            r"\b(?:my\s+name\s+is|i\s+am|i'm)\b",
            text,
            re.IGNORECASE,
        )
    )
    if not has_explicit_self_intro and (
        _DOCTOR_DIRECTORY_RE.search(text)
        or (
            re.search(r"doctor|டாக்டர்", text, re.IGNORECASE)
            and re.search(r"பேரு\s*என்ன|பெயர்\s*என்ன|name\s*(?:what|என்ன)", text, re.IGNORECASE)
        )
    ):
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
    if _VERIFY_PROMPT_RE.search(prev_assistant):
        return None
    if _AFFIRM_RE.match(text) or _CORRECTION_RE.search(text) or _BOOKING_PHRASE_RE.search(text) or _META_NON_SYMPTOM_RE.search(text):
        return None
    max_words = 7 if _SYMPTOM_RE.search(text) else 4
    if len(text.split()) > max_words:
        return None
    asked_name = bool(re.search(r"பேரு|பேறு|பேர்|பெயர்|டீடெயில்ஸ்|\bname\b|\bdetails\b", prev_assistant, re.IGNORECASE))
    if asked_name and not _PHONE_RE.search(text) and not _BARE_AGE_RE.match(text):
        cleaned = _clean_extracted_name(text)
        if cleaned:
            return cleaned
    return None


def _clean_reason_phrase(text: str) -> Optional[str]:
    """Distill a free-form spoken symptom reply into a crisp 1-4 word topic (never raw filler transcripts)."""
    if (
        _META_NON_SYMPTOM_RE.search(text)
        or _CALLER_IDENTITY_RE.search(text)
        or _IDENTITY_INQUIRY_RE.search(text)
        or _SMALL_TALK_RE.search(text)
        or _DEFER_OR_NO_BOOKING_RE.search(text)
        or _NON_BOOKING_META_OR_OFFTOPIC_RE.search(text)
    ):
        return None
    # 1. If caller gave multi-slot sentence like "patient name வந்து X health issue வந்து Y", slice right after "health issue"!
    m_hi = re.search(r"(?:health\s*issues?|ஹெல்த்\s*இஷ்யூ)\s*(?:வந்துட்டு\s*|வந்து\s*)?(.+)$", text, re.IGNORECASE)
    if m_hi:
        work = m_hi.group(1).strip()
    else:
        # 2. If sentence starts with patient name clause followed by எனக்கு/அவங்களுக்கு <symptom>, slice after the pronoun!
        m_after_name = re.search(
            r"(?:பேரு|பேறு|பேர்|பெயர்|\bname\b).*?(?:எனக்கு|எனக்கே|அவங்களுக்கு|அவங்களுக்கே|அவருக்கு)\s+(.+)$",
            text,
            re.IGNORECASE,
        )
        work = m_after_name.group(1).strip() if m_after_name else text
    s = _REASON_INTENT_SPLIT_RE.split(work, maxsplit=1)[0]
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


def _extract_reason(text: str, prev_assistant: str, *, has_existing_reason: bool = False) -> Optional[str]:
    is_verify = bool(_VERIFY_PROMPT_RE.search(prev_assistant))
    if re.search(r"எந்த\s*detail\s*மாத்தணும்|which\s*detail", prev_assistant, re.IGNORECASE):
        return None
    if re.fullmatch(
        r"\s*(?:healthy\s*shoot|health\s*issues?|ஹெல்த்\s*இஷ்யூ|issues?|problems?|பிரச்சனை|doctor|டாக்டர்)\s*[.,!?]*\s*",
        text,
        re.IGNORECASE,
    ):
        return None
    # During verification confirmation (e.g. "எல்லாம் correct-ஆ இருக்கு" or "date தப்பா இருக்கு"),
    # NEVER overwrite an existing valid health issue!
    if is_verify and has_existing_reason:
        return None

    matched_symptoms: List[str] = []
    for pat, label in _CLEAN_SYMPTOM_MAP:
        if pat.search(text) and label not in matched_symptoms:
            matched_symptoms.append(label)
    if matched_symptoms:
        specific = [s for s in matched_symptoms if s != "general checkup"]
        chosen = specific if specific else matched_symptoms
        return ", ".join(chosen[:4])

    # Never overwrite an already-extracted health issue with free-form fallback text!
    if has_existing_reason:
        return None

    if (
        _META_NON_SYMPTOM_RE.search(text)
        or _CALLER_IDENTITY_RE.search(text)
        or _IDENTITY_INQUIRY_RE.search(text)
        or _SMALL_TALK_RE.search(text)
        or _DEFER_OR_NO_BOOKING_RE.search(text)
        or _NON_BOOKING_META_OR_OFFTOPIC_RE.search(text)
    ):
        return None

    if _SYMPTOM_RE.search(text):
        cleaned = _clean_reason_phrase(text)
        if cleaned:
            return cleaned

    if is_verify:
        return None
    asked_reason = bool(re.search(r"பிரச்சனை|எதுக்கு|செக்கப்|ஹெல்த்\s*இஷ்யூ|checkup|health\s*issue|\breason\b", prev_assistant, re.IGNORECASE))
    if asked_reason and not _PHONE_RE.search(text) and not _BARE_AGE_RE.match(text):
        if (
            not _AFFIRM_RE.match(text)
            and not _CORRECTION_RE.search(text)
            and not _AUDIO_CHECK_RE.search(text)
            and not re.search(r"\b(?:correct|ok|okay|confirm|date)\b|சரியா\s*இருக்கு|பக்காவா|பப்பாவா|தேதி|டேட்", text, re.IGNORECASE)
        ):
            cleaned = _clean_reason_phrase(text)
            if cleaned and len(cleaned) <= 45:
                return cleaned
    return None


_MONTH_NAME_MAP: Dict[str, int] = {
    "jan": 1, "january": 1, "ஜனவரி": 1,
    "feb": 2, "february": 2, "பிப்ரவரி": 2, "பெப்ரவரி": 2,
    "mar": 3, "march": 3, "மார்ச்": 3,
    "apr": 4, "april": 4, "ஏப்ரல்": 4,
    "may": 5, "மே": 5,
    "jun": 6, "june": 6, "ஜூன்": 6, "ஜுன்": 6,
    "jul": 7, "july": 7, "ஜூலை": 7, "ஜுலை": 7,
    "aug": 8, "august": 8, "ஆகஸ்ட்": 8,
    "sep": 9, "sept": 9, "september": 9, "செப்டம்பர்": 9,
    "oct": 10, "october": 10, "அக்டோபர்": 10,
    "nov": 11, "november": 11, "நவம்பர்": 11,
    "dec": 12, "december": 12, "டிசம்பர்": 12,
}
_MONTH_NAMES_EN = [
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
_WEEKDAY_PATTERNS: List[Tuple[re.Pattern[str], int]] = [
    (re.compile(r"திங்க(?:ள்|ட்|க்|\s*கிழமை)|\bmonday\b", re.IGNORECASE), 0),
    (re.compile(r"செவ்வா(?:ய்|ய)|\btuesday\b", re.IGNORECASE), 1),
    (re.compile(r"புதன்|\bwednesday\b", re.IGNORECASE), 2),
    (re.compile(r"வியாழ(?:ன்|க்)|\bthursday\b", re.IGNORECASE), 3),
    (re.compile(r"வெள்ளி|\bfriday\b", re.IGNORECASE), 4),
    (re.compile(r"சனி|\bsaturday\b", re.IGNORECASE), 5),
    (re.compile(r"ஞாயி(?:று|ற்று)|\bsunday\b", re.IGNORECASE), 6),
]
_ENGLISH_ORDINAL_WORDS: Dict[str, int] = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
    "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
    "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20,
    "twenty-first": 21, "twenty first": 21, "twenty-second": 22, "twenty second": 22,
    "twenty-third": 23, "twenty third": 23, "twenty-fourth": 24, "twenty fourth": 24,
    "twenty-fifth": 25, "twenty fifth": 25, "twenty-sixth": 26, "twenty sixth": 26,
    "twenty-seventh": 27, "twenty seventh": 27, "twenty-eighth": 28, "twenty eighth": 28,
    "twenty-ninth": 29, "twenty ninth": 29, "thirtieth": 30,
    "thirty-first": 31, "thirty first": 31,
}
_EN_ORD_PART = "|".join(sorted((re.escape(k) for k in _ENGLISH_ORDINAL_WORDS), key=len, reverse=True))
_EN_ORD_RE = re.compile(rf"\b(?P<ord>{_EN_ORD_PART})\b", re.IGNORECASE)
_MONTH_RE_PART = "|".join(sorted((re.escape(k) for k in _MONTH_NAME_MAP), key=len, reverse=True))
_MONTH_ONLY_RE = re.compile(rf"(?<![A-Za-z])(?P<m>{_MONTH_RE_PART})(?![A-Za-z])", re.IGNORECASE)
_MONTH_DAY_RE = re.compile(
    rf"(?:(?P<m1>{_MONTH_RE_PART})\s+(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,?\s*(?P<y1>\d{{4}}))?|"
    rf"(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m2>{_MONTH_RE_PART})(?:\s*,?\s*(?P<y2>\d{{4}}))?)",
    re.IGNORECASE,
)

# Fused & colloquial Tamil ordinal day words ("பதினாலாந்தேதி", "பதினாளாந்தேதி", "பதினேலாந்தேதி", "பதினெஞ்சாந்தேதி", etc.)
_ORD_THEDI = r"ா?\s*(?:ந்|ம்|ந|ம|ன்)?\s*(?:தேதி|தே|தெ|செடி)"
_TAMIL_ORDINAL_DAY_PATTERNS: List[Tuple[re.Pattern[str], int]] = [
    (re.compile(rf"முப்பத்தி\s*(?:ஒன்ன|ஒன்ற|ஒண்|1){_ORD_THEDI}"), 31),
    (re.compile(rf"முப்ப(?:த|து\s*ஆ){_ORD_THEDI}"), 30),
    (re.compile(rf"இரு[பவ]த்தி\s*(?:ஒன்பத|ஒம்போத|ஒம்பத|9){_ORD_THEDI}"), 29),
    (re.compile(rf"இரு[பவ]த்தி\s*(?:எட்ட|8){_ORD_THEDI}"), 28),
    (re.compile(rf"இரு[பவ]த்தி\s*(?:ஏ[ழலள]|7){_ORD_THEDI}"), 27),
    (re.compile(rf"இரு[பவ]த்தி\s*(?:ஆற|6){_ORD_THEDI}"), 26),
    (re.compile(rf"இரு[பவ]த்தி\s*(?:அஞ்ச|ஐந்த|5){_ORD_THEDI}"), 25),
    (re.compile(rf"இரு[பவ]த்தி\s*(?:நால|நாள|நான்க|4){_ORD_THEDI}"), 24),
    (re.compile(rf"இரு[பவ]த்தி\s*(?:மூண|மூன்ற|3){_ORD_THEDI}"), 23),
    (re.compile(rf"இரு[பவ]த்தி\s*(?:ரெண்ட|இரண்ட|2){_ORD_THEDI}"), 22),
    (re.compile(rf"இரு[பவ]த்தி\s*(?:ஒன்ன|ஒன்ற|ஒண்|1){_ORD_THEDI}"), 21),
    (re.compile(rf"இரு[பவ](?:த|து\s*ஆ){_ORD_THEDI}"), 20),
    (re.compile(rf"பத்தொ(?:ன்பத|ம்போத|ம்பத){_ORD_THEDI}"), 19),
    (re.compile(rf"பதினெட்ட{_ORD_THEDI}"), 18),
    (re.compile(rf"பதினே[ழலள]{_ORD_THEDI}"), 17),
    (re.compile(rf"பதினாற{_ORD_THEDI}"), 16),
    (re.compile(rf"பதின(?:ைந்த|ெஞ்ச|ைஞ்ச|ஞ்ச){_ORD_THEDI}"), 15),
    (re.compile(rf"பதின(?:ால|ாள|ான்க){_ORD_THEDI}"), 14),
    (re.compile(rf"பதிமூ(?:ண|ன்ற|ன){_ORD_THEDI}"), 13),
    (re.compile(rf"பன்னி?ரெ?ண்ட{_ORD_THEDI}|பன்னெண்ட{_ORD_THEDI}"), 12),
    (re.compile(rf"பதினொ(?:ன்ன|ன்ற|ண்){_ORD_THEDI}"), 11),
    (re.compile(rf"பத்த{_ORD_THEDI}"), 10),
    (re.compile(rf"ஒ(?:ன்பத|ம்போத|ம்பத){_ORD_THEDI}"), 9),
    (re.compile(rf"எட்ட{_ORD_THEDI}"), 8),
    (re.compile(rf"ஏ[ழலள]{_ORD_THEDI}"), 7),
    (re.compile(rf"ஆற{_ORD_THEDI}"), 6),
    (re.compile(rf"(?:அஞ்ச|ஐந்த){_ORD_THEDI}"), 5),
    (re.compile(rf"(?:நால|நாள|நான்க){_ORD_THEDI}"), 4),
    (re.compile(rf"(?:மூண|மூன்ற){_ORD_THEDI}"), 3),
    (re.compile(rf"(?:ரெண்ட|இரண்ட){_ORD_THEDI}"), 2),
    (re.compile(rf"(?:முதல|ஒன்ன|ஒன்ற|ஒண்){_ORD_THEDI}"), 1),
]

_RELATIVE_DAYS_AFTER_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s*(?:days?(?:[\-\s]*(?:க்கு|ல))?\s*(?:later|after|from\s*now|கழிச்சு|கழிச்சி|கழித்து|அப்புறம்|அப்பறம்|பிறகு)|"
    r"நாள்\s*(?:கழிச்சு|கழிச்சி|கழித்து|அப்புறம்|அப்பறம்|பிறகு)|நாளைக்கு\s*(?:அப்புறம்|அப்பறம்)|"
    r"நாட்க(?:ள்|ளுக்கு)\s*(?:கழிச்சு|கழிச்சி|கழித்து|அப்புறம்|அப்பறம்|பிறகு))|"
    r"\b(?:after|in)\s+(\d{1,2})\s+days?\b|"
    r"(ஒரு|ஒன்னு|ஒன்று)\s*நாள்\s*(?:கழிச்சு|கழிச்சி|கழித்து|அப்புறம்|அப்பறம்|பிறகு)|"
    r"(ரெண்டு|இரண்டு)\s*நாள்\s*(?:கழிச்சு|கழிச்சி|கழித்து|அப்புறம்|அப்பறம்|பிறகு)",
    re.IGNORECASE,
)
_RELATIVE_WEEKS_AFTER_RE = re.compile(
    r"\bnext\s+week\b|\b(?:after|in)\s+1?\s*week\b|\b1\s*week\s*(?:later|after)\b|"
    r"(?:ஒரு|1)\s*வாரம்\s*(?:கழிச்சு|கழித்து|அப்புறம்|பிறகு)|அடுத்த\s*வாரம்",
    re.IGNORECASE,
)


_RELATIVE_DAYS_BEFORE_RE = re.compile(
    r"(?<!\d)(\d{1,2})\s*(?:days?\s*(?:ago|back|before|முன்னாடி|முன்பு)|"
    r"நாள்\s*(?:முன்னாடி|முன்பு)|நாட்க(?:ள்|ளுக்கு)\s*(?:முன்னாடி|முன்பு))",
    re.IGNORECASE,
)

MAX_BOOKING_FUTURE_DAYS = 2


def validate_appointment_date(
    iso_date: Optional[str],
    *,
    reference_date: Optional[date] = None,
    max_future_days: int = MAX_BOOKING_FUTURE_DAYS,
) -> Tuple[bool, Optional[str]]:
    """Validate that an appointment date is today or a future date <= `max_future_days` (default 2 days).

    Returns `(True, None)` when valid, `(False, "past")` when before today,
    or `(False, "too_far")` when more than `max_future_days` days in the future.
    """
    if not iso_date:
        return False, "invalid"
    try:
        dt = date.fromisoformat(str(iso_date).strip())
    except ValueError:
        return False, "invalid"
    ref = reference_date or datetime.now().astimezone().date()
    delta = (dt - ref).days
    if delta < 0:
        return False, "past"
    if delta > max_future_days:
        return False, "too_far"
    return True, None


def _safe_date(y: int, m: int, d: int) -> Optional[date]:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _resolve_day_of_month(day_num: int, ref: date) -> Optional[date]:
    """Resolve a spoken day number (1..31) against `ref`.

    Handles month-end rollover (e.g. Dec 31 + '1 ஆம் தேதி' -> Jan 1 within 2 days),
    while keeping earlier days of the current month as past dates (e.g. Dec 12 + '10 ஆம் தேதி' -> Dec 10)
    so date validation can politely reject past dates instead of rolling them a month ahead.
    """
    if not (1 <= day_num <= 31):
        return None
    # Check next month first ONLY if it falls within the valid 2-day window (e.g. Dec 30/31 -> Jan 1/2)
    ny, nm = (ref.year + 1, 1) if ref.month == 12 else (ref.year, ref.month + 1)
    cand_next = _safe_date(ny, nm, day_num)
    if cand_next and 0 <= (cand_next - ref).days <= MAX_BOOKING_FUTURE_DAYS:
        return cand_next
    last_cur = calendar.monthrange(ref.year, ref.month)[1]
    if day_num <= last_cur:
        return date(ref.year, ref.month, day_num)
    for _ in range(12):
        if day_num <= calendar.monthrange(ny, nm)[1]:
            return date(ny, nm, day_num)
        ny, nm = (ny + 1, 1) if nm == 12 else (ny, nm + 1)
    return None


def _resolve_month_day(mon_val: int, day_val: int, ref: date, yr_val: Optional[int] = None) -> Optional[date]:
    """Resolve month+day with smart year-end rollover (e.g. Dec 31 + 'Jan 1' -> next year)
    while keeping recent past dates in the current year so past-date validation catches them."""
    if yr_val is not None:
        return _safe_date(yr_val, mon_val, day_val)
    cand_this = _safe_date(ref.year, mon_val, day_val)
    cand_next = _safe_date(ref.year + 1, mon_val, day_val)
    if cand_next and 0 <= (cand_next - ref).days <= 60:
        return cand_next
    return cand_this or cand_next


def _extract_appointment_date(
    text: str,
    prev_assistant: str,
    *,
    reference_date: Optional[date] = None,
) -> Optional[str]:
    """Extract appointment booking date from Tamil, Tanglish, or English speech as ISO YYYY-MM-DD."""
    if not text or not text.strip():
        return None
    ref = reference_date or datetime.now().astimezone().date()
    normalized = convert_spoken_tamil_numbers_to_digits(text)

    # Fold Parakeet STT split ordinals like "20 seventh" -> "27th", "30 first" -> "31st" BEFORE month+day regex!
    _SPLIT_ORD_UNITS = {
        "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
        "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
    }
    normalized = re.sub(
        r"\b(20|30)\s+(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\b",
        lambda m: f"{int(m.group(1)) + _SPLIT_ORD_UNITS[m.group(2).lower()]}th",
        normalized,
        flags=re.IGNORECASE,
    )

    # 1. Explicit ISO YYYY-MM-DD
    m_iso = re.search(r"(?<!\d)(20\d{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12]\d|3[01])(?!\d)", normalized)
    if m_iso:
        dt = _safe_date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
        if dt:
            return dt.isoformat()

    # 2. Explicit DD/MM/YYYY or DD-MM-YYYY (or DD/MM)
    m_dmy = re.search(r"(?<!\d)(0?[1-9]|[12]\d|3[01])[-/](0?[1-9]|1[0-2])(?:[-/](20\d{2}|\d{2}))?(?!\d)", normalized)
    if m_dmy and not _PHONE_RE.search(normalized):
        d_val, m_val = int(m_dmy.group(1)), int(m_dmy.group(2))
        y_raw = m_dmy.group(3)
        y_val = (int(y_raw) + (2000 if len(y_raw) == 2 else 0)) if y_raw else None
        dt = _resolve_month_day(m_val, d_val, ref, yr_val=y_val)
        if dt:
            return dt.isoformat()

    # 3. Month name + day ("December 15", "15th Dec", "டிசம்பர் 15", "15 டிசம்பர்")
    m_md = _MONTH_DAY_RE.search(normalized)
    if m_md:
        mon_str = (m_md.group("m1") or m_md.group("m2") or "").lower()
        day_val = int(m_md.group("d1") or m_md.group("d2"))
        yr_str = m_md.group("y1") or m_md.group("y2")
        mon_val = _MONTH_NAME_MAP.get(mon_str)
        if mon_val:
            dt = _resolve_month_day(mon_val, day_val, ref, yr_val=(int(yr_str) if yr_str else None))
            if dt:
                return dt.isoformat()

    # 3b. Fused / colloquial Tamil ordinal day ("பதினாலாந்தேதி", "பதினாளாந்தேதி december", "இருபதாந்தேதி")
    for ord_pat, ord_day in _TAMIL_ORDINAL_DAY_PATTERNS:
        if ord_pat.search(text) or ord_pat.search(normalized):
            m_mon = _MONTH_ONLY_RE.search(normalized)
            if m_mon:
                mon_val = _MONTH_NAME_MAP.get(m_mon.group("m").lower())
                if mon_val:
                    dt = _resolve_month_day(mon_val, ord_day, ref)
                    if dt:
                        return dt.isoformat()
            dt = _resolve_day_of_month(ord_day, ref)
            if dt:
                return dt.isoformat()

    # 3c. Spoken English ordinal word + optional month ("twelfth december", "december fourteenth", or standalone when asked_date)
    asked_date = bool(re.search(r"தேதி|டேட்|என்னைக்கு|\bdate\b|எப்போ|எந்த\s*நாள்", prev_assistant, re.IGNORECASE))
    m_en_ord = _EN_ORD_RE.search(normalized)
    if m_en_ord:
        ord_day = _ENGLISH_ORDINAL_WORDS.get(m_en_ord.group("ord").lower())
        if ord_day:
            m_mon = _MONTH_ONLY_RE.search(normalized)
            if m_mon:
                mon_val = _MONTH_NAME_MAP.get(m_mon.group("m").lower())
                if mon_val:
                    dt = _resolve_month_day(mon_val, ord_day, ref)
                    if dt:
                        return dt.isoformat()
            elif asked_date:
                dt = _resolve_day_of_month(ord_day, ref)
                if dt:
                    return dt.isoformat()

    # 4. Relative Tamil / English date offsets & words (past dates, offsets, day-after-tomorrow, tomorrow, today)
    m_rel_before = _RELATIVE_DAYS_BEFORE_RE.search(normalized)
    if m_rel_before:
        delta_days = int(m_rel_before.group(1))
        if 1 <= delta_days <= 90:
            return (ref - timedelta(days=delta_days)).isoformat()
    if re.search(r"முந்தா\s*நேத்து|முந்தா\s*நேற்று|\bday\s+before\s+yesterday\b", normalized, re.IGNORECASE):
        return (ref - timedelta(days=2)).isoformat()
    if re.search(r"நேத்து|நேற்று|நேத்திக்கி|\byesterday\b", normalized, re.IGNORECASE):
        return (ref - timedelta(days=1)).isoformat()

    m_rel_days = _RELATIVE_DAYS_AFTER_RE.search(normalized)
    if m_rel_days:
        if m_rel_days.group(1) or m_rel_days.group(2):
            delta_days = int(m_rel_days.group(1) or m_rel_days.group(2))
        elif m_rel_days.group(3):
            delta_days = 1
        else:
            delta_days = 2
        if 1 <= delta_days <= 90:
            return (ref + timedelta(days=delta_days)).isoformat()
    # Shorthand relative offset like "2 days எனக்கு வேணும்" / "2 days-ல" when asking for date (NOT day-of-month "2"!)
    m_short_days = re.search(
        r"(?<!\d)(\d{1,2})\s*(?:days?|நாள்|நாட்கள்)(?:[\-\s]*(?:க்கு|ல))?\b",
        normalized,
        re.IGNORECASE,
    )
    if m_short_days and (
        asked_date
        or re.search(r"வேணும்|வேண்டும்|குடு|fix|book|புக்|date|தேதி|data", normalized, re.IGNORECASE)
    ):
        delta_days = int(m_short_days.group(1))
        if 1 <= delta_days <= 90:
            return (ref + timedelta(days=delta_days)).isoformat()
    if _RELATIVE_WEEKS_AFTER_RE.search(normalized):
        return (ref + timedelta(days=7)).isoformat()
    if re.search(r"நாளை\s*மறுநாள்|நாளைக்கு\s*அடுத்த\s*நாள்|நாளானைக்கு|நாளான்னிக்கு|நாளன்னிக்கு|நாளானைக்கி|மறுநாள்|\bday\s+after\s+tomorrow\b", normalized, re.IGNORECASE):
        return (ref + timedelta(days=2)).isoformat()
    if re.search(r"நாளைக்கு|நாளைக்கி|நாளை|\btomorrow\b", normalized, re.IGNORECASE):
        return (ref + timedelta(days=1)).isoformat()
    if re.search(r"இன்னைக்கு|இன்னிக்கு|இன்னிக்கி|இன்னைக்கி|இன்னகி|இன்று", normalized):
        return ref.isoformat()
    if re.search(r"\btoday\b", normalized, re.IGNORECASE):
        has_tamil = any("\u0B80" <= ch <= "\u0BFF" for ch in normalized)
        has_booking_ctx = bool(
            re.search(r"\b(?:appointment|book|booking|doctor|consult|checkup|slot|visit|date)\b", normalized, re.IGNORECASE)
        )
        word_count = len(re.findall(r"[A-Za-z0-9]+", normalized))
        if asked_date or has_tamil or has_booking_ctx or word_count <= 3:
            return ref.isoformat()

    # 5. Weekdays ("திங்கள்", "Monday", "next Friday")
    for pat, wd in _WEEKDAY_PATTERNS:
        if pat.search(normalized):
            delta = (wd - ref.weekday()) % 7
            if delta == 0:
                delta = 7
            return (ref + timedelta(days=delta)).isoformat()

    # 6. Explicit Tamil/English day ordinal ("15 ஆம் தேதி", "14ஆந்தேதி", "15 தேதி", "15th")
    m_ord = re.search(
        r"(?<!\d)(0?[1-9]|[12]\d|3[01])\s*(?:[-]?\s*ஆ(?:ம்|ந்)\s*தேதி|தேதி|st\b|nd\b|rd\b|th\b)",
        normalized,
        re.IGNORECASE,
    )
    if m_ord and not _PHONE_RE.search(normalized):
        dt = _resolve_day_of_month(int(m_ord.group(1)), ref)
        if dt:
            return dt.isoformat()

    # 7. Contextual day number (1..31) when assistant just asked for appointment date
    #    Handles both bare "13" and short sentences like "அதை ஏற்கனவே சொன்னனே 13." (ignoring clock times like "5 மணிக்கு")
    if asked_date and not _PHONE_RE.search(normalized) and not _AGE_EXPLICIT_RE.search(normalized):
        m_bare = re.match(r"^\s*(0?[1-9]|[12]\d|3[01])\s*[.,!?]*\s*$", normalized)
        if m_bare:
            dt = _resolve_day_of_month(int(m_bare.group(1)), ref)
            if dt:
                return dt.isoformat()
        if (
            len(normalized.split()) <= 8
            and not re.search(r"மணி|\b(?:am|pm|o'?clock|days?)\b|நாள்|நாட்கள்", normalized, re.IGNORECASE)
        ):
            day_nums = [int(x) for x in re.findall(r"(?<!\d)(0?[1-9]|[12]\d|3[01])(?!\d)", normalized)]
            if len(day_nums) == 1:
                dt = _resolve_day_of_month(day_nums[0], ref)
                if dt:
                    return dt.isoformat()
    return None


_MONTH_NAMES_TA = [
    "", "ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்",
    "ஜூலை", "ஆகஸ்ட்", "செப்டம்பர்", "அக்டோபர்", "நவம்பர்", "டிசம்பர்",
]
_ISSUE_SPEECH_TA: Dict[str, str] = {
    "fever": "காய்ச்சல்",
    "headache": "தலைவலி",
    "throat pain": "தொண்டை வலி",
    "nausea": "குமட்டல்",
    "cold": "சளி",
    "cough": "இருமல்",
    "rheumatoid problem": "ருமட்டாய்ட் பிராப்ளம்",
    "bone pain": "எலும்பு வலி",
    "joint pain": "மூட்டு வலி",
    "hand pain": "கை வலி",
    "leg pain": "கால் வலி",
    "stomach pain": "வயிற்று வலி",
    "back pain": "முதுகு வலி",
    "body pain": "உடம்பு வலி",
    "tooth pain": "பல் வலி",
    "thyroid issue": "தைராய்டு பிரச்சனை",
    "migraine": "மைக்ரேன்",
    "sinus issue": "சைனஸ் பிரச்சனை",
    "gastric issue": "கேஸ்ட்ரிக் பிரச்சனை",
    "breathing issue": "மூச்சு பிரச்சனை",
    "infection": "இன்ஃபெக்ஷன்",
    "diabetes": "சுகர் பிரச்சனை",
    "blood pressure": "பிபி பிரச்சனை",
    "vomiting": "வாந்தி",
    "diarrhea": "பேதி",
    "skin issue": "தோல் பிரச்சனை",
    "eye issue": "கண் பிரச்சனை",
    "ear pain": "காது வலி",
    "dizziness": "தலைசுற்றல்",
    "tiredness": "சோர்வு",
    "injury": "காயம்",
    "general checkup": "ஜெனரல் செக்கப்",
}


def format_issue_for_speech(issue: Optional[str]) -> str:
    """Convert structured English consultation reason into natural Tamil-script Tanglish for TTS."""
    if not issue:
        return ""
    parts = [p.strip() for p in issue.split(",") if p.strip()]
    spoken = [_ISSUE_SPEECH_TA.get(p.lower(), p) for p in parts]
    return ", ".join(spoken)


def format_date_for_speech(iso_date: Optional[str]) -> str:
    """Format ISO YYYY-MM-DD as natural spoken English date (e.g. '2026-12-14' -> 'December 14')."""
    if not iso_date:
        return ""
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", iso_date.strip())
    if not m:
        return iso_date
    mon = int(m.group(2))
    day = int(m.group(3))
    if 1 <= mon <= 12:
        return f"{_MONTH_NAMES_EN[mon]} {day}"
    return iso_date


def format_date_phrase_for_speech(
    iso_date: Optional[str],
    *,
    reference_date: Optional[date] = None,
    suffix: str = "date-ல",
) -> str:
    """Format a date naturally in casual Tanglish: returns 'இன்னிக்கி' for today, else 'December 15 date-ல'."""
    if not iso_date:
        return ""
    ref = reference_date or date.today()
    if iso_date.strip() == ref.isoformat():
        return "இன்னிக்கி"
    spoken = format_date_for_speech(iso_date)
    return f"{spoken} {suffix}".strip() if suffix else spoken


def _build_ask_fallback(
    slot_key: str,
    state: AppointmentMemoryState,
    *,
    templates: Optional[Dict[str, List[str]]] = None,
    ack: str = "சரிங்க",
    confirm_name: bool = False,
) -> str:
    tmpls = templates or _DEFAULT_STATE_TEMPLATES
    has_rel = state.booking_for not in ("self", "someone else", "patient")
    who_tp = f"உங்க {state.booking_for}-க்கு" if has_rel else "அவங்களுக்கு"

    if slot_key == "name":
        if state.is_third_party:
            return render_state_template(tmpls, "Ask Name Third Party", who=who_tp)
        return render_state_template(tmpls, "Ask Name")
    if slot_key == "age":
        if state.is_third_party:
            if state.patient_name and confirm_name:
                return f"{ack}, patient {state.patient_name} தானே? அவங்க age எத்தனைங்க?"
            who_age = f"patient {state.patient_name}-க்கு" if state.patient_name else "அவங்க"
            return render_state_template(tmpls, "Ask Age Third Party", who=who_age)
        if state.patient_name and confirm_name:
            return f"{ack}, {state.patient_name} தானே? உங்க age எத்தனைங்க?"
        return render_state_template(tmpls, "Ask Age")
    if slot_key == "reason":
        if state.is_third_party:
            return render_state_template(tmpls, "Ask Health Issue Third Party")
        return render_state_template(tmpls, "Ask Health Issue")
    if slot_key == "date":
        if state.is_third_party:
            return render_state_template(tmpls, "Ask Date Third Party")
        return render_state_template(tmpls, "Ask Date")
    # phone
    if state.is_third_party:
        return render_state_template(tmpls, "Ask Phone Third Party")
    return render_state_template(tmpls, "Ask Phone")


def build_hospital_memory_state(
    history: Optional[List[Dict[str, str]]],
    current_user_text: str,
    *,
    prior_booking: Optional[Dict[str, Any]] = None,
    prior_last_assistant: str = "",
    system_prompt_text: Optional[str] = None,
    reference_date: Optional[date] = None,
    reference_time: Optional[datetime] = None,
    llm_decision: Optional[Dict[str, Any]] = None,
) -> AppointmentMemoryState:
    """Parse durable session JSON + conversation history + optional Gemma semantic decision into AppointmentMemoryState."""
    state = AppointmentMemoryState()
    templates = parse_state_templates(system_prompt_text)
    if reference_time is not None:
        now_dt = reference_time
        ref_date = reference_date or reference_time.date()
    elif reference_date is not None:
        # Unit tests pinning only `reference_date` stay deterministic at midday (10:00 AM open hours)
        ref_date = reference_date
        now_dt = datetime(ref_date.year, ref_date.month, ref_date.day, 10, 0)
    else:
        now_dt = datetime.now().astimezone()
        ref_date = now_dt.date()
    now_min = now_dt.hour * 60 + now_dt.minute
    prior_msgs = history or []
    llm_dec = llm_decision if isinstance(llm_decision, dict) else {}
    llm_intent = str(llm_dec.get("intent") or "").strip().lower()
    if llm_intent not in ("book", "reschedule", "cancel", "revoke"):
        llm_intent = ""
    llm_action_dec = str(llm_dec.get("decision") or "").strip().lower()
    llm_booking_for_raw = str(llm_dec.get("booking_for") or "").strip().lower()
    llm_booking_for = _LLM_BOOKING_FOR_MAP.get(llm_booking_for_raw, "")
    llm_corrected_booking_for = bool(llm_dec.get("corrected_booking_for"))
    llm_selected_state = str(llm_dec.get("selected_state") or "auto").strip()
    llm_patient_name_raw = str(llm_dec.get("patient_name") or "").strip()
    llm_health_issue_raw = str(llm_dec.get("health_issue") or "").strip()
    llm_preferred_phone = re.sub(r"\D", "", str(llm_dec.get("corrected_phone") or ""))
    if not _is_valid_phone(llm_preferred_phone):
        llm_preferred_phone = ""

    assistant_turns = [m.get("content", "") for m in prior_msgs if m.get("role") == "assistant" and m.get("content")]
    state.turn_number = len(assistant_turns) + 1
    state.hospital_introduced = len(assistant_turns) > 0

    # If a durable session JSON record exists, seed from it first so slots NEVER disappear across long chats!
    if prior_booking:
        state.intent = str(prior_booking.get("intent") or "book")
        state.booking_for = str(prior_booking.get("booking_for") or "self")
        state.booking_for_known = bool(prior_booking.get("booking_for_known")) or (state.booking_for != "self")
        state.state_name = str(prior_booking.get("state_name") or "Greeting")
        state.patient_name = prior_booking.get("patient_name") or None
        state.patient_age = prior_booking.get("patient_age") or None
        state.consultation_reason = prior_booking.get("health_issue") or None
        state.doctor_name = prior_booking.get("doctor_name") or None
        state.department = prior_booking.get("department") or None
        state.doctor_timing = prior_booking.get("doctor_timing") or None
        state.excluded_doctors = [
            str(x).strip()
            for x in (prior_booking.get("excluded_doctors") or [])
            if str(x).strip()
        ]
        state.suggested_alternative_doctor = prior_booking.get("suggested_alternative_doctor") or None
        state.appointment_date = prior_booking.get("appointment_date") or None
        state.new_appointment_date = prior_booking.get("new_appointment_date") or None
        state.phone_number = prior_booking.get("phone_number") or None
        state.lookup_status = prior_booking.get("lookup_status") or None
        state.matched_appointment = prior_booking.get("matched_appointment") or None
        state.duplicate_appointment = prior_booking.get("duplicate_appointment") or None
        state.booking_mode = prior_booking.get("booking_mode") or None
        state.action_completed = bool(prior_booking.get("action_completed"))
        if any((state.patient_name, state.patient_age, state.consultation_reason, state.appointment_date, state.phone_number)):
            state.booking_for_known = True
        state.hospital_introduced = bool(prior_booking.get("hospital_introduced")) or state.hospital_introduced
        state.already_verified = bool(prior_booking.get("verified"))
        state.already_confirmed = bool(prior_booking.get("confirmed"))
        if (
            state.hospital_introduced
            or prior_last_assistant
            or state.already_verified
            or state.already_confirmed
            or state.intent in ("cancel", "reschedule", "revoke")
        ):
            state.turn_number = max(state.turn_number, 2)
        # Process ONLY the latest assistant context + current user turn on top of durable JSON!
        last_hist_asst = assistant_turns[-1] if assistant_turns else prior_last_assistant
        all_msgs: List[Dict[str, str]] = []
        if last_hist_asst:
            all_msgs.append({"role": "assistant", "content": last_hist_asst})
        all_msgs.append({"role": "user", "content": current_user_text})
    else:
        all_msgs = list(prior_msgs) + [{"role": "user", "content": current_user_text}]

    from app.config.state_config import format_timing_for_speech, get_persona_states_registry

    states_reg = get_persona_states_registry()
    hosp_timing_live = states_reg.get_persona_definition("RECEPTIONIST").hospital_timing
    hosp_window = parse_timing_window(hosp_timing_live) or (8 * 60, 21 * 60)
    spoken_hosp_timing_live = format_timing_for_speech(hosp_timing_live)
    is_after_hosp_hours_now = now_min >= hosp_window[1]
    is_before_hosp_hours_now = now_min < hosp_window[0]
    last_assistant = prior_last_assistant
    corrected_field_current: Optional[str] = None
    generic_correction_current = False
    booking_for_updated_on_current = False
    caller_identity_corrected_current = False
    declined_new_booking_current = False
    reschedule_date_updated_on_current = False
    invalid_date_current: Optional[Tuple[str, str]] = None
    timing_violation_current: Optional[Tuple[str, Dict[str, str]]] = None
    valid_date_accepted_current: Optional[str] = None
    doctor_action_current: Optional[str] = None
    doctor_reply_data: Dict[str, str] = {}
    extracted_on_current: Dict[str, str] = {}

    for msg_idx, msg in enumerate(all_msgs):
        is_current = msg_idx == len(all_msgs) - 1
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "assistant":
            last_assistant = content
            if state.phone_number and state.phone_number in content and _VERIFY_PROMPT_RE.search(content):
                state.already_verified = True
            if re.search(
                r"(?:கன்பார்ம்|கன்ஃபார்ம்|confirm)\s*(?:ஆகிடுச்சு|ஆயிடுச்சு|பண்ணிட்டேன்)|புக்\s*(?:ஆகிடுச்சு|ஆயிடுச்சு)|confirmed|"
                r"(?:cancel|reschedule|கேன்சல்|ரீஷெட்யூல்|ரிவோக்)\s*(?:ஆகிடுச்சு|ஆயிடுச்சு|பண்ணியாச்சு)",
                content,
                re.IGNORECASE,
            ):
                state.already_confirmed = True
            continue
        if role != "user":
            continue

        # Allow starting a fresh appointment after an earlier one was confirmed/completed
        if (state.already_confirmed or state.action_completed) and _NEW_BOOKING_RE.search(content):
            state.intent = "book"
            state.booking_for = "self"
            state.booking_for_known = False
            state.patient_name = None
            state.patient_age = None
            state.consultation_reason = None
            state.doctor_name = None
            state.department = None
            state.doctor_timing = None
            state.excluded_doctors = []
            state.suggested_alternative_doctor = None
            state.duplicate_appointment = None
            state.booking_mode = None
            state.appointment_date = None
            state.new_appointment_date = None
            state.phone_number = None
            state.lookup_status = None
            state.matched_appointment = None
            state.already_verified = False
            state.already_confirmed = False
            state.action_completed = False
            state.user_confirmed = False

        # When awaiting caller's choice on an existing same-day appointment (update vs additional),
        # keep all verified slots intact and skip generic intent/correction interception.
        if state.duplicate_appointment is not None and not state.already_confirmed and state.intent == "book":
            continue

        # Detect pure non-booking / off-topic / current-date-time turns early so they NEVER corrupt booking slots!
        is_non_slot_derail_turn = bool(
            _CURRENT_DATE_TIME_QUERY_RE.search(content)
            or _OUT_OF_SCOPE_RE.search(content)
            or _IDENTITY_INQUIRY_RE.search(content)
            or _LANGUAGE_QUERY_RE.search(content)
            or _HOLD_ON_RE.match(content)
        )
        if is_non_slot_derail_turn:
            continue

        # Resolve negation- & self-correction-aware intent (combining Gemma semantic decision when available)
        detected_intent = _detect_final_intent_in_utterance(content)
        if is_current and llm_intent:
            if llm_intent == "revoke":
                detected_intent = "revoke"
            elif llm_intent in ("cancel", "reschedule"):
                detected_intent = llm_intent
            elif llm_intent == "book" and llm_action_dec == "book_new":
                detected_intent = "book"

        # 1. Detect caller wanting to REVOKE a cancellation (check BEFORE cancel intent!)
        if detected_intent == "revoke" or _REVOKE_CANCEL_INTENT_RE.search(content):
            if state.intent == "cancel" and state.lookup_status == "found" and not state.action_completed:
                # Cancellation has NOT been executed yet -> caller changed their mind before cancelling!
                pass
            else:
                keep_phone = state.phone_number if (state.intent == "cancel" and state.action_completed) else None
                state.intent = "revoke"
                state.lookup_status = None
                state.new_appointment_date = None
                state.phone_number = keep_phone
                state.already_verified = False
                state.already_confirmed = False
                state.action_completed = False
                state.user_confirmed = False
                state.hospital_introduced = True
                if is_current:
                    extracted_on_current["intent"] = "revoke"
        # 2. If in active cancel flow (appointment already found) and caller accepts our offer to RESCHEDULE instead!
        elif (
            state.intent == "cancel"
            and state.lookup_status == "found"
            and not state.action_completed
            and (
                (is_current and llm_action_dec == "switch_to_reschedule")
                or (
                    not (is_current and llm_action_dec in ("confirm_cancel", "abort_cancel"))
                    and (
                        detected_intent == "reschedule"
                        or (
                            detected_intent != "cancel"
                            and _extract_appointment_date(content, last_assistant, reference_date=ref_date) is not None
                        )
                    )
                )
            )
        ):
            state.intent = "reschedule"
            cand_dt = _extract_appointment_date(content, last_assistant, reference_date=ref_date)
            if cand_dt:
                is_valid_dt, invalid_dt_reason = validate_appointment_date(cand_dt, reference_date=ref_date)
                if is_valid_dt:
                    state.new_appointment_date = cand_dt
                elif is_current and invalid_dt_reason in ("past", "too_far"):
                    invalid_date_current = (cand_dt, invalid_dt_reason)
            if is_current:
                extracted_on_current["intent"] = "reschedule"
                if state.new_appointment_date:
                    reschedule_date_updated_on_current = True
                    extracted_on_current["new_appointment_date"] = state.new_appointment_date
            continue
        # 3. Detect caller switching to CANCEL appointment intent (or staying in active cancel confirmation!)
        elif detected_intent == "cancel":
            if state.intent != "cancel" or state.action_completed or state.already_confirmed:
                state.intent = "cancel"
                state.lookup_status = None
                state.matched_appointment = None
                state.new_appointment_date = None
                state.phone_number = None
                state.already_verified = False
                state.already_confirmed = False
                state.action_completed = False
                state.user_confirmed = False
                state.hospital_introduced = True
                if is_current:
                    extracted_on_current["intent"] = "cancel"
        # 4. Detect caller switching to RESCHEDULE appointment intent (guard against in-progress booking date typo fix)
        elif detected_intent == "reschedule" and not (
            state.intent == "reschedule" and state.lookup_status == "found" and not state.action_completed
        ):
            is_active_booking_date_fix = bool(
                state.intent == "book"
                and not state.already_confirmed
                and state.patient_name
                and _CORRECTION_RE.search(content)
                and not re.search(r"\b(?:reschedule|re-schedule|postpone|prepone)\b|ரீஷெட்யூல்|ரீசெட்யூல்|ரீஷெடியூல்", content, re.IGNORECASE)
            )
            if not is_active_booking_date_fix and (
                state.intent != "reschedule" or state.action_completed or state.already_confirmed
            ):
                state.intent = "reschedule"
                state.lookup_status = None
                state.matched_appointment = None
                state.new_appointment_date = None
                state.phone_number = None
                state.already_verified = False
                state.already_confirmed = False
                state.action_completed = False
                state.user_confirmed = False
                state.hospital_introduced = True
                if is_current:
                    extracted_on_current["intent"] = "reschedule"
        # 4b. Detect caller wanting to CHECK their existing appointment status by phone number
        elif _CHECK_STATUS_RE.search(content):
            state.intent = "check"
            state.lookup_status = None
            state.matched_appointment = None
            state.already_verified = False
            state.already_confirmed = False
            state.action_completed = False
            state.hospital_introduced = True
            if is_current:
                extracted_on_current["intent"] = "check"

        # If previous phone lookup found NO appointment, check if caller wants to book a new one or try another phone
        if state.intent in ("cancel", "reschedule", "revoke", "check") and state.lookup_status == "not_found":
            new_ph_retry = _extract_phone(content, preferred_phone=(llm_preferred_phone if is_current else None))
            if new_ph_retry:
                state.phone_number = new_ph_retry
                state.lookup_status = None
                state.matched_appointment = None
                if is_current:
                    extracted_on_current["phone_number"] = new_ph_retry
                continue
            if _DECLINE_RE.match(content) or (is_current and llm_action_dec == "decline_booking"):
                state.intent = "book"
                state.lookup_status = None
                state.matched_appointment = None
                state.phone_number = None
                if is_current:
                    declined_new_booking_current = True
                continue
            if (
                (is_current and llm_action_dec == "book_new")
                or (
                    not re.search(r"(?:புக்|book)\s*(?:பண்ண\s*)?(?:வேண்டாம்|வேணாம்)", content, re.IGNORECASE)
                    and (
                        _AFFIRM_RE.match(content)
                        or _NEW_BOOKING_RE.search(content)
                        or re.search(r"புக்|book|புது|ஆமா|சரி|\byes\b|\bok\b|\bokay\b", content, re.IGNORECASE)
                    )
                )
            ):
                state.intent = "book"
                state.booking_for = "self"
                state.booking_for_known = False
                state.patient_name = None
                state.patient_age = None
                state.consultation_reason = None
                state.appointment_date = None
                state.new_appointment_date = None
                state.phone_number = None
                state.lookup_status = None
                state.matched_appointment = None
                state.already_verified = False
                state.already_confirmed = False
                state.action_completed = False
                state.user_confirmed = False
                # Clear prior not-found assistant prompt so it does not trigger asked_phone_prev!
                last_assistant = ""
                if is_current:
                    extracted_on_current["intent"] = "book"
                continue

        # In cancel/reschedule/revoke/check mode, only extract phone_number and (for reschedule) new_appointment_date
        if state.intent in ("cancel", "reschedule", "revoke", "check") and not state.action_completed:
            ph_cr = _extract_phone(content, preferred_phone=(llm_preferred_phone if is_current else None))
            if ph_cr:
                if ph_cr != state.phone_number:
                    state.lookup_status = None
                    state.matched_appointment = None
                state.phone_number = ph_cr
                if is_current:
                    extracted_on_current["phone_number"] = ph_cr
            if state.intent == "reschedule":
                # Do NOT treat the old booked date in "இன்னைக்கு appointment புக் பண்ணிருந்தேன், அதை reschedule பண்ணணும்" as new_appointment_date
                is_mentioning_existing_booking = bool(
                    state.lookup_status is None
                    and re.search(r"புக்\s*பண்ணி(?:யி)?ருந்தேன்|போட்டிருந்தேன்|\balready\s+book", content, re.IGNORECASE)
                )
                if not is_mentioning_existing_booking:
                    dt_cr = _extract_appointment_date(content, last_assistant, reference_date=ref_date)
                    if dt_cr:
                        is_valid_dt, invalid_dt_reason = validate_appointment_date(dt_cr, reference_date=ref_date)
                        if is_valid_dt:
                            state.new_appointment_date = dt_cr
                            if is_current:
                                reschedule_date_updated_on_current = True
                                extracted_on_current["new_appointment_date"] = dt_cr
                        elif is_current and invalid_dt_reason in ("past", "too_far"):
                            invalid_date_current = (dt_cr, invalid_dt_reason)
            continue
            state.user_confirmed = False

        # Handle explicit user corrections (e.g. "பேஷண்ட் பேறு தப்பு", "வயசு தப்பு", "date wrong", "healthy shoot")
        asked_which_detail_prev = bool(
            re.search(r"எந்த\s*detail\s*மாத்தணும்|which\s*detail", last_assistant, re.IGNORECASE)
        )
        if (
            _CORRECTION_RE.search(content)
            or re.search(r"இந்த\s*(?:date|தேதி|டேட்)[\-\s]*(?:ல|க்கு)?\s*(?:வேண்டாம்|வேணாம்)", content, re.IGNORECASE)
            or (
                asked_which_detail_prev
                and re.search(
                    r"பேரு|பேறு|பேர்|பெயர்|\bname\b|வயசு|வயது|ஏஜ்|\bage\b|போன்|நம்பர்|\bphone\b|\bnumber\b|"
                    r"பிரச்சனை|healthy\s*shoot|health\s*issues?|\bissue\b|\bproblem\b|\breason\b|"
                    r"தேதி|நாள்|\bdate\b|\bdata\b|doctor|டாக்டர்",
                    content,
                    re.IGNORECASE,
                )
            )
        ):
            ref_name = bool(re.search(r"பேரு|பேறு|பேர்|பெயர்|\bname\b", content, re.IGNORECASE)) and not _DOCTOR_DIRECTORY_RE.search(content)
            ref_age = bool(re.search(r"வயசு|வயது|வைசு|ஏஜ்|\bage\b", content, re.IGNORECASE))
            ref_phone = bool(re.search(r"போன்|ஃபோன்|நம்பர்|\bphone\b|\bnumber\b", content, re.IGNORECASE))
            ref_reason = bool(
                re.search(
                    r"பிரச்சனை|வலி|காய்ச்சல்|healthy\s*shoot|health\s*issues?|\breason\b|\bissue\b|\bproblem\b",
                    content,
                    re.IGNORECASE,
                )
            )
            ref_date_field = bool(
                re.search(
                    r"தேதி|நாள்|\bdate\b|\bdata\b(?=\s*(?:fix|மாத்த|change))|இந்த\s*(?:date|தேதி|டேட்)[\-\s]*(?:ல|க்கு)?\s*(?:வேண்டாம்|வேணாம்)",
                    content,
                    re.IGNORECASE,
                )
            )
            ref_doctor = bool(re.search(r"doctor|டாக்டர்", content, re.IGNORECASE))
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
            if ref_date_field:
                state.appointment_date = None
                cleared_any_field = True
                if is_current and not corrected_field_current:
                    corrected_field_current = "Appointment Date (தேதி)"
            if ref_doctor and not ref_reason:
                if state.doctor_name:
                    for dn in [x.strip() for x in state.doctor_name.split(",") if x.strip()]:
                        if dn not in state.excluded_doctors:
                            state.excluded_doctors.append(dn)
                state.doctor_name = None
                state.department = None
                state.doctor_timing = None
                cleared_any_field = True
                if is_current and not corrected_field_current:
                    corrected_field_current = "Doctor (எந்த டாக்டர்)"

            if cleared_any_field:
                state.already_verified = False
                state.already_confirmed = False
            elif is_current and (state.already_verified or state.already_confirmed):
                state.already_verified = False
                state.already_confirmed = False
                generic_correction_current = True

        # Detect caller clarifying who the appointment is for:
        #   a) Third-party -> self correction (e.g. "அவங்களுக்கு இல்லை எனக்கு", "appointment எனக்குன்னு சொன்னேன்.")
        #   b) Guardian clarifying they are NOT the patient (e.g. "பானு பேசல நான் அவங்க பையன் பேசுறேன்")
        #   c) Gemma semantic booking_for override on the current turn!
        if is_current and llm_booking_for:
            was_third_party = state.is_third_party
            if llm_booking_for == "self":
                # Never overwrite an already-established third-party booking (e.g. wife) back to 'self'
                # on casual "எனக்கு doctor வேண்டாம் ... அவங்களுக்கு book பண்ணுங்க" unless explicitly corrected!
                if was_third_party and not llm_corrected_booking_for and not _SELF_CORRECTION_RE.search(content):
                    pass
                else:
                    if was_third_party or llm_corrected_booking_for:
                        caller_identity_corrected_current = True
                    if state.booking_for != "self" or not state.booking_for_known:
                        booking_for_updated_on_current = True
                        extracted_on_current["booking_for"] = "self"
                    state.booking_for = "self"
                    state.booking_for_known = True
            else:
                if llm_corrected_booking_for or (not was_third_party and state.booking_for_known and state.booking_for != llm_booking_for):
                    caller_identity_corrected_current = True
                if state.booking_for != llm_booking_for or not state.booking_for_known:
                    booking_for_updated_on_current = True
                    extracted_on_current["booking_for"] = llm_booking_for
                state.booking_for = llm_booking_for
                state.booking_for_known = True
        elif state.is_third_party and _SELF_CORRECTION_RE.search(content):
            state.booking_for = "self"
            state.booking_for_known = True
            if is_current:
                booking_for_updated_on_current = True
                extracted_on_current["booking_for"] = "self"
                caller_identity_corrected_current = True
        elif _CALLER_IDENTITY_RE.search(content):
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
                    # Guard against STT mishearing sentence-initial "ஆமா," ("Yes,") as "அம்மா,"
                    # when the same sentence clearly states self-booking ("எனக்கு ... என்னுடைய பேரு ...")!
                    if (
                        rel == "அம்மா"
                        and _LEADING_AMMA_TYPO_RE.match(content)
                        and not _EXPLICIT_AMMA_PATIENT_RE.search(content)
                        and (_SELF_PRONOUN_RE.search(content) or re.search(r"எனக்கு", content))
                    ):
                        continue
                    if is_current and (state.booking_for != rel or not state.booking_for_known):
                        booking_for_updated_on_current = True
                        extracted_on_current["booking_for"] = rel
                    state.booking_for = rel
                    state.booking_for_known = True
                    matched_rel = True
                    break
            is_conv_meta_turn = bool(
                _IDENTITY_INQUIRY_RE.search(content)
                or _SMALL_TALK_RE.search(content)
                or _DEFER_OR_NO_BOOKING_RE.search(content)
                or _HOLD_ON_RE.match(content)
            )
            if not matched_rel and state.booking_for == "self" and not is_conv_meta_turn:
                if _THIRD_PERSON_HINT_RE.search(content) and not _SELF_PRONOUN_RE.search(content):
                    state.booking_for = "patient"
                    state.booking_for_known = True
                    if is_current:
                        booking_for_updated_on_current = True
                        extracted_on_current["booking_for"] = "patient"
                elif _SELF_BOOKING_RE.search(content) or (
                    _ASKED_BOOKING_FOR_RE.search(last_assistant)
                    and not _NON_BOOKING_META_OR_OFFTOPIC_RE.search(content)
                    and (_AFFIRM_RE.match(content) or re.search(r"எனக்கு|நான்|\bfor\s+me\b|\bmyself\b|\bself\b", content, re.IGNORECASE))
                ):
                    if is_current and not state.booking_for_known:
                        booking_for_updated_on_current = True
                        extracted_on_current["booking_for"] = "self"
                    state.booking_for_known = True

        ph = _extract_phone(content, preferred_phone=(llm_preferred_phone if is_current else None))
        if ph:
            state.phone_number = ph
            state.booking_for_known = True
            state.already_verified = False
            if is_current:
                extracted_on_current["phone_number"] = ph
                if corrected_field_current and "Phone" in corrected_field_current:
                    corrected_field_current = None

        age = _extract_age(content, last_assistant, has_existing_age=bool(state.patient_age))
        if age:
            state.patient_age = age
            state.booking_for_known = True
            if is_current:
                extracted_on_current["patient_age"] = age
                if corrected_field_current and "Age" in corrected_field_current:
                    corrected_field_current = None

        name = _extract_name(content, last_assistant, has_existing_name=bool(state.patient_name))
        if not name and is_current and llm_patient_name_raw and not state.patient_name:
            name = _clean_extracted_name(llm_patient_name_raw)
        if name:
            state.patient_name = name
            state.booking_for_known = True
            if is_current:
                extracted_on_current["patient_name"] = name
                if corrected_field_current and "Name" in corrected_field_current:
                    corrected_field_current = None

        reason = _extract_reason(content, last_assistant, has_existing_reason=bool(state.consultation_reason))
        if (
            not reason
            and is_current
            and llm_health_issue_raw
            and not state.consultation_reason
            and llm_health_issue_raw.lower() != (state.patient_name or "").lower()
        ):
            reason = _clean_reason_phrase(llm_health_issue_raw) or llm_health_issue_raw[:45]
        if reason:
            # Never copy the patient's own name into consultation_reason when caller only gave their name!
            norm_r = re.sub(r"[\s.]+", "", reason).lower()
            norm_n = re.sub(r"[\s.]+", "", state.patient_name or "").lower()
            if norm_n and (norm_r == norm_n or norm_n in norm_r and len(norm_r) <= len(norm_n) + 3):
                reason = None
        if reason:
            state.consultation_reason = reason
            state.booking_for_known = True
            if is_current:
                extracted_on_current["health_issue"] = reason
                if corrected_field_current and "Issue" in corrected_field_current:
                    corrected_field_current = None

        # Extract appointment date ONLY when caller is in an active booking/reschedule flow OR mentions
        # booking/appointment/doctor/date/symptom context — never treat "இன்னைக்கு மழை பெய்யுமா?" as a booking date!
        asked_date_in_loop = bool(re.search(r"தேதி|டேட்|என்னைக்கு|\bdate\b|எந்த\s*நாள்", last_assistant, re.IGNORECASE))
        has_date_booking_context = bool(
            asked_date_in_loop
            or state.booking_for_known
            or state.patient_name
            or state.patient_age
            or state.consultation_reason
            or state.doctor_name
            or state.intent in ("reschedule", "cancel", "revoke")
            or _BOOKING_PHRASE_RE.search(content)
            or _DIRECT_HOSPITAL_INTENT_RE.search(content)
            or _SYMPTOM_RE.search(content)
            or re.search(r"தேதி|டேட்|\bdate\b|doctor|டாக்டர்|வரணும்|வரலாம்|பாக்கணும்|பார்க்கணும்", content, re.IGNORECASE)
        )
        appt_date = (
            _extract_appointment_date(content, last_assistant, reference_date=ref_date)
            if has_date_booking_context
            else None
        )
        if appt_date:
            is_valid_dt, invalid_dt_reason = validate_appointment_date(appt_date, reference_date=ref_date)
            if is_valid_dt:
                if is_current and appt_date == ref_date.isoformat() and is_after_hosp_hours_now:
                    timing_violation_current = (
                        "after_hospital_hours",
                        {
                            "hospital_timing": spoken_hosp_timing_live,
                            "tomorrow": format_date_for_speech((ref_date + timedelta(days=1)).isoformat()),
                            "day_after": format_date_for_speech((ref_date + timedelta(days=2)).isoformat()),
                        },
                    )
                    if state.appointment_date == ref_date.isoformat():
                        state.appointment_date = None
                else:
                    state.appointment_date = appt_date
                    state.booking_for_known = True
                    state.already_verified = False
                    if is_current:
                        valid_date_accepted_current = appt_date
                        extracted_on_current["appointment_date"] = appt_date
                        if corrected_field_current and "Date" in corrected_field_current:
                            corrected_field_current = None
            elif is_current and invalid_dt_reason in ("past", "too_far"):
                invalid_date_current = (appt_date, invalid_dt_reason)
                if corrected_field_current and "Date" in corrected_field_current:
                    corrected_field_current = None

        # Detect explicitly negated doctors first (e.g. "அருண் பிரசாத் வேண்டாம்", "not Dr. Arun")
        negated_docs = states_reg.extract_negated_doctors(content, persona="RECEPTIONIST")
        negated_names_low = {d.name.strip().lower() for d in negated_docs}
        for nd in negated_docs:
            if nd.name not in state.excluded_doctors:
                state.excluded_doctors.append(nd.name)
            if state.doctor_name and nd.name.strip().lower() in {
                x.strip().lower() for x in state.doctor_name.split(",") if x.strip()
            }:
                state.doctor_name = None
                state.doctor_timing = None
                state.suggested_alternative_doctor = None
                state.already_verified = False

        # Match specific doctors / specialist departments (single & multi-doctor consultations)
        matched_docs, matched_depts, matched_by_name = states_reg.match_doctors(content, persona="RECEPTIONIST")
        if negated_names_low and matched_docs:
            matched_docs = [d for d in matched_docs if d.name.strip().lower() not in negated_names_low]
            matched_depts = list(dict.fromkeys(d.department for d in matched_docs))
            if matched_by_name:
                # Re-verify explicit name match only against remaining non-negated doctors
                low_content = content.lower()
                matched_by_name = any(
                    any(
                        (
                            bool(re.search(rf"(?<![a-z0-9]){re.escape(c.lower())}(?![a-z0-9])", low_content))
                            if c.isascii()
                            else (c.lower() in low_content)
                        )
                        for c in [d.name, *d.aliases]
                        if c and c.strip()
                    )
                    for d in matched_docs
                )
        has_doctor_word = bool(re.search(r"doctor|டாக்டர்|\bdr\.?|specialist|department|consult", content, re.IGNORECASE))
        # Guard: if caller just gave their OWN patient name (e.g. "என் பேரு S. கார்த்திகேயன்" or "அருண் குமார்" when asked name)
        # without saying "doctor"/"Dr."/"டாக்டர்", NEVER confuse their own name with a doctor who shares that first name!
        asked_name_in_loop = bool(re.search(r"பேரு|பேறு|பேர்|பெயர்|டீடெயில்ஸ்|\bname\b|\bdetails\b", last_assistant, re.IGNORECASE))
        is_patient_self_name_turn = bool(
            not has_doctor_word
            and (
                bool(name)
                or re.search(r"(?:என்|என்னோட|என்னுடைய|அவங்க|அவங்களோட|patient)\s*(?:பேரு|பேறு|பேர்|பெயர்|name)|எம்பேரு", content, re.IGNORECASE)
                or asked_name_in_loop
            )
        )
        if matched_by_name and is_patient_self_name_turn:
            matched_docs, matched_depts, matched_by_name = [], [], False

        # If caller explicitly named a previously excluded doctor POSITIVELY (not negated), allow re-selecting them;
        # otherwise exclude previously rejected doctors from automatic symptom/specialty matching to prevent loops!
        if matched_by_name and matched_docs:
            pos_named_low = {d.name.strip().lower() for d in matched_docs}
            state.excluded_doctors = [
                dn for dn in state.excluded_doctors if dn.strip().lower() not in pos_named_low
            ]
        elif state.excluded_doctors and matched_docs:
            excl_low = {dn.strip().lower() for dn in state.excluded_doctors}
            matched_docs = [d for d in matched_docs if d.name.strip().lower() not in excl_low]
            matched_depts = list(dict.fromkeys(d.department for d in matched_docs))

        asked_dir_prev_loop = bool(
            re.search(r"specialists\s*available|department\s*doctor", last_assistant, re.IGNORECASE)
        )
        is_switch_doctor_req = bool(
            (
                _SWITCH_DOCTOR_RE.search(content)
                or (is_current and (llm_selected_state == "Switch Doctor" or llm_action_dec == "switch_doctor"))
                or bool(negated_docs)
            )
            and not (asked_dir_prev_loop and not state.doctor_name and not state.excluded_doctors and not negated_docs)
        )
        prev_dept_before_switch = state.department
        if is_switch_doctor_req:
            if state.doctor_name:
                for dn in [x.strip() for x in state.doctor_name.split(",") if x.strip()]:
                    if dn not in state.excluded_doctors:
                        state.excluded_doctors.append(dn)
            state.doctor_name = None
            state.doctor_timing = None
            state.suggested_alternative_doctor = None
            state.already_verified = False
            if state.excluded_doctors and matched_docs and not matched_by_name:
                excl_low = {dn.strip().lower() for dn in state.excluded_doctors}
                matched_docs = [d for d in matched_docs if d.name.strip().lower() not in excl_low]
                matched_depts = list(dict.fromkeys(d.department for d in matched_docs))

        is_explicit_specialty = bool(_DOCTOR_SPECIALTY_EXPLICIT_RE.search(content))
        is_private_decline = bool(_PRIVATE_SYMPTOM_DECLINE_RE.search(content))
        is_doc_directory = bool(_DOCTOR_DIRECTORY_RE.search(content))
        is_doc_question = bool(_DOCTOR_QUESTION_RE.search(content))
        asked_multi_doc_prev = bool(
            re.search(r"எல்லா\s*doctor-க்கும்\s*சேர்த்து|முதல்ல\s*எந்த\s*doctor-க்கு", last_assistant, re.IGNORECASE)
        )
        asked_inquiry_doc_prev = bool(
            re.search(r"இவங்களுக்கு\s*appointment\s*book\s*பண்ணிடலாமா", last_assistant, re.IGNORECASE)
        )

        grouped_docs: List[Tuple[str, List[Any]]] = []
        group_map: Dict[str, List[Any]] = {}
        for d in matched_docs:
            grp = _canonical_specialty_group(d.department)
            if grp not in group_map:
                group_map[grp] = []
                grouped_docs.append((grp, group_map[grp]))
            group_map[grp].append(d)

        is_multi_doctor_req = bool(
            (matched_by_name and len(matched_docs) >= 2)
            or (
                len(grouped_docs) >= 2
                and (
                    matched_by_name
                    or is_explicit_specialty
                    or bool(_MULTI_DOCTOR_ALL_RE.search(content))
                )
            )
        )
        is_single_doctor_req = bool(
            not is_multi_doctor_req
            and matched_docs
            and (matched_by_name or is_explicit_specialty or is_private_decline or (is_doc_directory and bool(matched_docs)))
        )

        if is_switch_doctor_req and not (matched_by_name and matched_docs):
            asked_tomorrow_in_turn = bool(
                re.search(r"நாளைக்கு|நாளை|\btomorrow\b", content, re.IGNORECASE)
                or (valid_date_accepted_current and valid_date_accepted_current != ref_date.isoformat())
            )
            wants_today_switch = bool(
                not asked_tomorrow_in_turn
                and (
                    valid_date_accepted_current == ref_date.isoformat()
                    or bool(_IMMEDIATE_NOW_RE.search(content))
                    or bool(
                        re.search(
                            r"இன்னைக்கு|இன்னிக்கு|இன்னிக்கி|\btoday\b|இப்போ|இப்ப\b|அவல்பா|அவைலபிலா|available",
                            content,
                            re.IGNORECASE,
                        )
                    )
                    or state.appointment_date == ref_date.isoformat()
                    or ("முடிஞ்சு போச்சு" in last_assistant)
                )
            )
            target_dept_switch = (matched_depts[0] if matched_depts else None) or prev_dept_before_switch
            open_today_alts, any_day_alts = states_reg.get_switch_doctor_alternatives(
                department=target_dept_switch,
                exclude_names=set(state.excluded_doctors),
                now_minutes=now_min,
                persona="RECEPTIONIST",
            )
            if wants_today_switch and open_today_alts:
                top_alts = open_today_alts[:2]
                alt0 = top_alts[0]
                state.suggested_alternative_doctor = {
                    "name": alt0.name,
                    "department": alt0.department,
                    "available_timing": alt0.available_timing,
                }
                if is_current:
                    if corrected_field_current and "Doctor" in corrected_field_current:
                        corrected_field_current = None
                    doctor_action_current = "switch_doctor_available"
                    doctor_reply_data = {
                        "alternatives": ", ".join(a.name for a in top_alts),
                        "alternative_timing": format_timing_for_speech(alt0.available_timing),
                    }
            elif wants_today_switch and not open_today_alts:
                if state.appointment_date == ref_date.isoformat():
                    state.appointment_date = None
                extracted_on_current.pop("appointment_date", None)
                tomorrow_hint = ""
                if any_day_alts:
                    top_tom = any_day_alts[:2]
                    alt0 = top_tom[0]
                    state.suggested_alternative_doctor = {
                        "name": alt0.name,
                        "department": alt0.department,
                        "available_timing": alt0.available_timing,
                    }
                    tom_names = ", ".join(a.name for a in top_tom)
                    tom_timing = format_timing_for_speech(alt0.available_timing)
                    tomorrow_hint = f"{alt0.department}-க்கு {tom_names} ({tom_timing}) available-ஆ இருக்காங்க, அவங்களுக்கு "
                if is_current:
                    if corrected_field_current and "Doctor" in corrected_field_current:
                        corrected_field_current = None
                    doctor_action_current = "no_doctor_today"
                    doctor_reply_data = {
                        "current_time": _format_minutes_for_speech(now_min),
                        "tomorrow": format_date_for_speech((ref_date + timedelta(days=1)).isoformat()),
                        "tomorrow_hint": tomorrow_hint,
                    }
            elif any_day_alts:
                top_alts = any_day_alts[:2]
                alt0 = top_alts[0]
                state.suggested_alternative_doctor = {
                    "name": alt0.name,
                    "department": alt0.department,
                    "available_timing": alt0.available_timing,
                }
                if is_current:
                    if corrected_field_current and "Doctor" in corrected_field_current:
                        corrected_field_current = None
                    doctor_action_current = "switch_doctor_available"
                    doctor_reply_data = {
                        "alternatives": ", ".join(a.name for a in top_alts),
                        "alternative_timing": format_timing_for_speech(alt0.available_timing),
                    }
            elif is_current:
                doctor_action_current = "directory"
        elif asked_multi_doc_prev and not is_multi_doctor_req and not matched_by_name and (
            _MULTI_DOCTOR_ALL_RE.search(content)
            or _AFFIRM_RE.match(content)
            or re.search(r"book\s*பண்|புக்\s*பண்|சேர்த்து", content, re.IGNORECASE)
        ):
            state.booking_for_known = True
            state.already_verified = False
            if state.department and not state.consultation_reason:
                state.consultation_reason = _dept_consultation_reason(state.department)
            if is_current:
                doctor_action_current = "multi_confirmed"
                if state.doctor_name:
                    extracted_on_current["doctor_name"] = state.doctor_name
        elif (
            state.suggested_alternative_doctor is not None
            and not is_multi_doctor_req
            and not matched_by_name
            and not (
                state.doctor_name
                and "இல்ல இன்னைக்கு" in last_assistant
                and re.search(r"நாளைக்கு|நாளை|\btomorrow\b", content, re.IGNORECASE)
            )
            and (_AFFIRM_RE.match(content) or re.search(r"book\s*பண்|புக்\s*பண்|ஆமா|சரி", content, re.IGNORECASE))
        ):
            alt = state.suggested_alternative_doctor
            state.doctor_name = str(alt.get("name") or "").strip() or None
            state.department = str(alt.get("department") or "").strip() or None
            state.doctor_timing = str(alt.get("available_timing") or "").strip() or None
            state.suggested_alternative_doctor = None
            state.booking_for_known = True
            state.already_verified = False
            if state.department and (
                not state.consultation_reason
                or state.consultation_reason.strip().lower().endswith(" consultation")
            ):
                state.consultation_reason = _dept_consultation_reason(state.department)
            if is_current and state.doctor_name:
                extracted_on_current["doctor_name"] = state.doctor_name
                if state.department:
                    extracted_on_current["department"] = state.department
                doctor_action_current = "selected"
                doctor_reply_data = {
                    "doctor": state.doctor_name,
                    "department": state.department or "General Consultation",
                    "timing": format_timing_for_speech(state.doctor_timing),
                }
        elif asked_inquiry_doc_prev and not is_multi_doctor_req and not matched_by_name and (
            _AFFIRM_RE.match(content)
            or re.search(r"book\s*பண்|புக்\s*பண்|ஆமா|சரி", content, re.IGNORECASE)
        ):
            state.booking_for_known = True
            state.already_verified = False
            if state.department and not state.consultation_reason:
                state.consultation_reason = _dept_consultation_reason(state.department)
            if is_current:
                doctor_action_current = "inquiry_confirmed"
                if state.doctor_name:
                    extracted_on_current["doctor_name"] = state.doctor_name
        elif is_multi_doctor_req:
            avail_grouped: List[Tuple[str, List[Any]]] = []
            unavail_names: List[str] = []
            for grp, docs in grouped_docs:
                av = [d for d in docs if getattr(d, "available", True)]
                unav = [d for d in docs if not getattr(d, "available", True)]
                if av:
                    avail_grouped.append((grp, av))
                else:
                    unavail_names.extend(d.name for d in unav)
                if matched_by_name and unav:
                    for d in unav:
                        if d.name not in unavail_names:
                            unavail_names.append(d.name)

            if not avail_grouped:
                state.doctor_name = None
                state.doctor_timing = None
                state.suggested_alternative_doctor = None
                state.already_verified = False
                if is_current:
                    doctor_action_current = "unavailable"
                    doctor_reply_data = {"doctor": ", ".join(unavail_names or [d.name for d in matched_docs])}
            else:
                if matched_by_name:
                    avail_named = [d for d in matched_docs if getattr(d, "available", True)]
                    selected_docs = avail_named or [docs[0] for _, docs in avail_grouped]
                else:
                    selected_docs = [docs[0] for _, docs in avail_grouped]
                selected_names = [d.name for d in selected_docs]
                dept_labels = [grp for grp, _ in avail_grouped]
                timings_unique = list(dict.fromkeys(getattr(d, "available_timing", "9:00 AM - 5:00 PM") for d in selected_docs))
                state.doctor_name = ", ".join(dict.fromkeys(selected_names))
                state.department = ", ".join(dict.fromkeys(dept_labels))
                state.doctor_timing = timings_unique[0] if len(timings_unique) == 1 else ", ".join(
                    f"{d.name} ({format_timing_for_speech(getattr(d, 'available_timing', ''))})" for d in selected_docs
                )
                state.suggested_alternative_doctor = None
                state.booking_for_known = True
                state.already_verified = False
                if (
                    not state.consultation_reason
                    or is_private_decline
                    or (is_current and corrected_field_current and ("Issue" in corrected_field_current or "Doctor" in corrected_field_current))
                ):
                    state.consultation_reason = _dept_consultation_reason(state.department)
                if is_current:
                    extracted_on_current["doctor_name"] = state.doctor_name
                    extracted_on_current["department"] = state.department
                    if corrected_field_current and ("Doctor" in corrected_field_current or "Issue" in corrected_field_current):
                        corrected_field_current = None
                    def _fmt_doc_timing(doc_obj: Any) -> str:
                        tm = format_timing_for_speech(getattr(doc_obj, "available_timing", ""))
                        return f"{doc_obj.name} ({tm})"

                    if len(avail_grouped) >= 2:
                        summary_parts = [
                            f"{grp}-க்கு {', '.join(_fmt_doc_timing(d) for d in docs)}"
                            for grp, docs in avail_grouped
                        ]
                        doctor_summary = ", ".join(summary_parts[:-1]) + f" மற்றும் {summary_parts[-1]}"
                    else:
                        grp0, docs0 = avail_grouped[0]
                        doctor_summary = f"{grp0}-க்கு {', '.join(_fmt_doc_timing(d) for d in docs0)}"
                    if unavail_names:
                        doctor_summary = f"{', '.join(unavail_names)} இப்போ available-ஆ இல்ல; ஆனா {doctor_summary}"
                    doctor_action_current = "multiple"
                    doctor_reply_data = {"doctor_summary": doctor_summary}
        elif (
            state.doctor_name
            and _ASKING_CURRENT_SELECTED_DOCTOR_RE.search(content)
            and not re.search(r"என்னென்ன|(?:doctor|டாக்டர்)[^\s,?.!]*[\-\s]*லாம்|\blist\b|\bavailable\b", content, re.IGNORECASE)
        ):
            if is_current:
                doctor_action_current = "remind_selected"
                doctor_reply_data = {
                    "doctor": state.doctor_name,
                    "department": state.department or "General Consultation",
                    "timing": format_timing_for_speech(state.doctor_timing),
                }
        elif is_doc_directory and not matched_docs:
            state.already_verified = False
            if is_current:
                doctor_action_current = "directory"
        elif is_single_doctor_req:
            grp0, docs0 = grouped_docs[0]
            avail_docs0 = [d for d in docs0 if getattr(d, "available", True)]

            # Case 1: Caller explicitly named a specific doctor who is currently UNAVAILABLE
            if matched_by_name and docs0 and not getattr(docs0[0], "available", True):
                unavail_doc = docs0[0]
                alts = states_reg.get_available_alternatives(
                    unavail_doc.department,
                    exclude_names={unavail_doc.name},
                    persona="RECEPTIONIST",
                )
                state.doctor_name = None
                state.doctor_timing = None
                state.already_verified = False
                if alts:
                    alt0 = alts[0]
                    state.suggested_alternative_doctor = {
                        "name": alt0.name,
                        "department": alt0.department,
                        "available_timing": alt0.available_timing,
                    }
                    if is_current:
                        doctor_action_current = "unavailable_with_alt"
                        doctor_reply_data = {
                            "doctor": unavail_doc.name,
                            "department": unavail_doc.department,
                            "alternatives": ", ".join(a.name for a in alts),
                            "alternative_timing": format_timing_for_speech(alt0.available_timing),
                        }
                else:
                    state.suggested_alternative_doctor = None
                    if is_current:
                        doctor_action_current = "unavailable"
                        doctor_reply_data = {"doctor": unavail_doc.name}
            # Case 2: Caller asked for a specialty where NO doctors are currently available
            elif not avail_docs0:
                state.doctor_name = None
                state.doctor_timing = None
                state.suggested_alternative_doctor = None
                state.already_verified = False
                if is_current:
                    doctor_action_current = "unavailable"
                    doctor_reply_data = {"doctor": f"{grp0} doctor"}
            else:
                wants_direct_select = bool(
                    (
                        matched_by_name
                        and not (
                            is_doc_question
                            and not re.search(r"பாக்கணும்|பார்க்கணும்|book|புக்|மாத்த|change", content, re.IGNORECASE)
                        )
                    )
                    or is_private_decline
                    or (
                        len(avail_docs0) == 1
                        and not (
                            is_doc_question
                            and not re.search(r"பாக்கணும்|பார்க்கணும்|book|புக்|மாத்த|change", content, re.IGNORECASE)
                        )
                    )
                )
                if wants_direct_select:
                    chosen = avail_docs0[0]
                    state.doctor_name = chosen.name
                    state.department = chosen.department
                    state.doctor_timing = getattr(chosen, "available_timing", "9:00 AM - 5:00 PM")
                    state.suggested_alternative_doctor = None
                    state.booking_for_known = True
                    state.already_verified = False
                    if (
                        not state.consultation_reason
                        or state.consultation_reason.strip().lower().endswith(" consultation")
                        or is_private_decline
                        or (is_current and corrected_field_current and ("Issue" in corrected_field_current or "Doctor" in corrected_field_current))
                        or re.search(r"மாத்த|change", content, re.IGNORECASE)
                    ):
                        state.consultation_reason = _dept_consultation_reason(chosen.department)
                    if is_current:
                        extracted_on_current["doctor_name"] = chosen.name
                        extracted_on_current["department"] = chosen.department
                        if corrected_field_current and ("Doctor" in corrected_field_current or "Issue" in corrected_field_current):
                            corrected_field_current = None
                        doctor_action_current = "selected"
                        doctor_reply_data = {
                            "doctor": chosen.name,
                            "department": chosen.department,
                            "timing": format_timing_for_speech(state.doctor_timing),
                        }
                else:
                    state.department = grp0
                    state.doctor_name = ", ".join(d.name for d in avail_docs0)
                    state.doctor_timing = getattr(avail_docs0[0], "available_timing", "9:00 AM - 5:00 PM")
                    state.suggested_alternative_doctor = None
                    state.already_verified = False
                    if is_current:
                        extracted_on_current["department"] = grp0
                        if corrected_field_current and "Doctor" in corrected_field_current:
                            corrected_field_current = None
                        doctor_action_current = "inquiry"
                        doctor_reply_data = {
                            "department": grp0,
                            "doctors": ", ".join(
                                f"{d.name} ({format_timing_for_speech(getattr(d, 'available_timing', ''))})"
                                for d in avail_docs0
                            ),
                        }

    # Real-time hospital & doctor clock-time validation (runs AFTER doctor matching so doctor_timing is live!)
    cur = current_user_text.strip()
    if (
        timing_violation_current is None
        and doctor_action_current not in ("no_doctor_today", "switch_doctor_available")
        and state.intent in ("book", "reschedule")
    ):
        is_imm_now = bool(_IMMEDIATE_NOW_RE.search(cur))
        req_clock = _extract_requested_clock_minutes(cur)
        doc_win_now = parse_timing_window(state.doctor_timing) if state.doctor_name else None
        asked_today_now = bool(
            valid_date_accepted_current == ref_date.isoformat()
            or (state.intent == "reschedule" and state.new_appointment_date == ref_date.isoformat() and reschedule_date_updated_on_current)
            or (is_imm_now and (state.appointment_date in (None, ref_date.isoformat())))
        )
        if asked_today_now and is_after_hosp_hours_now:
            timing_violation_current = (
                "after_hospital_hours",
                {
                    "hospital_timing": spoken_hosp_timing_live,
                    "tomorrow": format_date_for_speech((ref_date + timedelta(days=1)).isoformat()),
                    "day_after": format_date_for_speech((ref_date + timedelta(days=2)).isoformat()),
                },
            )
            if state.appointment_date == ref_date.isoformat():
                state.appointment_date = None
            if state.new_appointment_date == ref_date.isoformat():
                state.new_appointment_date = None
            extracted_on_current.pop("appointment_date", None)
        elif asked_today_now and doc_win_now and now_min >= doc_win_now[1]:
            excl_for_today = set(state.excluded_doctors)
            if state.doctor_name:
                excl_for_today.update(x.strip() for x in state.doctor_name.split(",") if x.strip())
            open_today_alts, _ = states_reg.get_switch_doctor_alternatives(
                department=state.department,
                exclude_names=excl_for_today,
                now_minutes=now_min,
                persona="RECEPTIONIST",
            )
            if open_today_alts:
                top_alts = open_today_alts[:2]
                alt0 = top_alts[0]
                state.suggested_alternative_doctor = {
                    "name": alt0.name,
                    "department": alt0.department,
                    "available_timing": alt0.available_timing,
                }
                timing_violation_current = (
                    "doctor_timing_over_today_with_alt",
                    {
                        "doctor": state.doctor_name or "அந்த doctor",
                        "doctor_timing": format_timing_for_speech(state.doctor_timing),
                        "tomorrow": format_date_for_speech((ref_date + timedelta(days=1)).isoformat()),
                        "alternatives": ", ".join(a.name for a in top_alts),
                        "alternative_timing": format_timing_for_speech(alt0.available_timing),
                    },
                )
            else:
                timing_violation_current = (
                    "doctor_timing_over_today",
                    {
                        "doctor": state.doctor_name or "அந்த doctor",
                        "doctor_timing": format_timing_for_speech(state.doctor_timing),
                        "tomorrow": format_date_for_speech((ref_date + timedelta(days=1)).isoformat()),
                    },
                )
            if state.appointment_date == ref_date.isoformat():
                state.appointment_date = None
            extracted_on_current.pop("appointment_date", None)
        elif asked_today_now and not state.doctor_name and state.excluded_doctors:
            open_today_alts, any_day_alts = states_reg.get_switch_doctor_alternatives(
                department=state.department,
                exclude_names=set(state.excluded_doctors),
                now_minutes=now_min,
                persona="RECEPTIONIST",
            )
            if not open_today_alts:
                if state.appointment_date == ref_date.isoformat():
                    state.appointment_date = None
                extracted_on_current.pop("appointment_date", None)
                tomorrow_hint = ""
                if any_day_alts:
                    top_tom = any_day_alts[:2]
                    alt0 = top_tom[0]
                    state.suggested_alternative_doctor = {
                        "name": alt0.name,
                        "department": alt0.department,
                        "available_timing": alt0.available_timing,
                    }
                    tom_names = ", ".join(a.name for a in top_tom)
                    tom_timing = format_timing_for_speech(alt0.available_timing)
                    tomorrow_hint = f"{alt0.department}-க்கு {tom_names} ({tom_timing}) available-ஆ இருக்காங்க, அவங்களுக்கு "
                doctor_action_current = "no_doctor_today"
                doctor_reply_data = {
                    "current_time": _format_minutes_for_speech(now_min),
                    "tomorrow": format_date_for_speech((ref_date + timedelta(days=1)).isoformat()),
                    "tomorrow_hint": tomorrow_hint,
                }
        elif is_imm_now and is_before_hosp_hours_now:
            timing_violation_current = (
                "before_hospital_hours",
                {
                    "open_time": _format_minutes_for_speech(hosp_window[0]),
                    "hospital_timing": spoken_hosp_timing_live,
                },
            )
        elif is_imm_now and doc_win_now and now_min < doc_win_now[0]:
            timing_violation_current = (
                "outside_timing_hours",
                {
                    "requested_time": "இப்போ immediate-ஆ",
                    "scope_label": f"{state.doctor_name} consultation",
                    "valid_timing": format_timing_for_speech(state.doctor_timing),
                },
            )
        elif req_clock is not None:
            req_min, req_lbl = req_clock
            active_win = doc_win_now or hosp_window
            active_timing_lbl = (
                format_timing_for_speech(state.doctor_timing) if doc_win_now else spoken_hosp_timing_live
            )
            scope_lbl = f"{state.doctor_name} consultation" if doc_win_now else "Hospital OPD"
            target_dt_iso = state.new_appointment_date if state.intent == "reschedule" else state.appointment_date
            if req_min < active_win[0] or req_min >= active_win[1]:
                timing_violation_current = (
                    "outside_timing_hours",
                    {
                        "requested_time": req_lbl,
                        "scope_label": scope_lbl,
                        "valid_timing": active_timing_lbl,
                    },
                )
            elif target_dt_iso == ref_date.isoformat() and req_min <= now_min:
                timing_violation_current = (
                    "outside_timing_hours",
                    {
                        "requested_time": f"இன்னைக்கு {req_lbl} ஏற்கனவே முடிஞ்சு போச்சு, அந்த time",
                        "scope_label": scope_lbl,
                        "valid_timing": active_timing_lbl,
                    },
                )

    state.extracted_fields = extracted_on_current
    is_med_dept_phrase = bool(re.search(r"\b(?:general|internal)\s+medicine\b", cur, re.IGNORECASE))
    is_doctor_avail_query = bool(
        doctor_action_current is not None
        or re.search(r"doctors?|டாக்டர்|availability", cur, re.IGNORECASE)
    )
    is_current_dt_query = bool(_CURRENT_DATE_TIME_QUERY_RE.search(cur))
    is_out_of_scope_query = bool(
        _OUT_OF_SCOPE_RE.search(cur)
        or llm_selected_state in ("OUT_OF_SCOPE", "Out Of Scope")
        or llm_action_dec == "out_of_scope"
    )
    is_emergency_info_query = bool(_EMERGENCY_INFO_QUERY_RE.search(cur))
    state.is_emergency = bool(_EMERGENCY_RE.search(cur)) and not is_emergency_info_query and not is_out_of_scope_query
    state.asked_medicine = bool(_MEDICINE_RE.search(cur)) and not is_med_dept_phrase and not is_out_of_scope_query
    state.asked_timings = bool(_TIMINGS_RE.search(cur)) and not is_doctor_avail_query and not is_current_dt_query and not is_out_of_scope_query
    state.is_goodbye = bool(
        _GOODBYE_RE.match(cur)
        or re.search(
            r"(?:அப்புறம்|பிறகு)\s*(?:கால்|call)\s*பண்றேன்|\b(?:call\s+(?:you\s+)?(?:back\s+)?later|bye|goodbye)\b[\s!.]*$",
            cur,
            re.IGNORECASE,
        )
    )
    is_audio_check = bool(_AUDIO_CHECK_RE.search(cur))
    state.user_confirmed = bool(
        state.already_verified
        and not state.already_confirmed
        and doctor_action_current is None
        and not _CORRECTION_RE.search(cur)
        and (
            _AFFIRM_RE.match(cur)
            or re.search(
                r"\b(?:yes|ok|okay|correct|confirm|perfect)\b|ஆமா|சரி|கரெக்ட்|கன்பார்ம்|கன்ஃபார்ம்|பக்கா(?:வா)?|பப்பாவா|correct[\-]?ஆ|perfect[\-]?ஆ",
                cur,
                re.IGNORECASE,
            )
        )
    )

    is_verify_prev = bool(_VERIFY_PROMPT_RE.search(last_assistant))
    # Never treat "doctor details" or "appointment details" in an intro/info reply as asking for patient name!
    is_info_details_only = bool(
        re.search(r"(?:doctor|appointment)\s*details|details\s*(?:ஏதாவது\s*)?வேணுமா", last_assistant, re.IGNORECASE)
        and not re.search(r"பேரு|பேறு|பேர்|பெயர்|\bname\b|போறவங்களோட\s*details", last_assistant, re.IGNORECASE)
    )
    asked_name_prev = bool(
        re.search(r"பேரு|பேறு|பேர்|பெயர்|டீடெயில்ஸ்|\bname\b|\bdetails\b", last_assistant, re.IGNORECASE)
    ) and not is_verify_prev and not is_info_details_only
    asked_age_prev = bool(re.search(r"வயசு|வயது|வைசு|ஏஜ்|\bage\b", last_assistant, re.IGNORECASE)) and not is_verify_prev
    asked_reason_prev = bool(re.search(r"பிரச்சனை|எதுக்கு|செக்கப்|ஹெல்த்\s*இஷ்யூ|checkup|health\s*issue|\breason\b|\bproblem\b", last_assistant, re.IGNORECASE)) and not is_verify_prev
    asked_date_prev = bool(re.search(r"தேதி|டேட்|என்னைக்கு|\bdate\b|எந்த\s*நாள்", last_assistant, re.IGNORECASE)) and not is_verify_prev
    asked_phone_prev = bool(re.search(r"போன்|ஃபோன்|நம்பர்|\bphone\b|\bcontact\s*number\b", last_assistant, re.IGNORECASE)) and not is_verify_prev
    already_collecting = asked_name_prev or asked_age_prev or asked_reason_prev or asked_date_prev or asked_phone_prev

    got_any_new_slot = any(
        k in extracted_on_current
        for k in ("patient_name", "patient_age", "health_issue", "appointment_date", "phone_number", "doctor_name", "department")
    )
    cur_digits = "".join(re.findall(r"\d", cur))

    missing: List[Tuple[str, str]] = []
    if not state.patient_name:
        missing.append(("name", "Patient Name (பேஷண்ட் பேரு)"))
    if not state.patient_age:
        missing.append(("age", "Patient Age (வயசு)"))
    if not state.consultation_reason:
        missing.append(("reason", "Health Issue (என்ன பிரச்சனை)"))
    if not state.appointment_date:
        missing.append(("date", "Appointment Date (தேதி)"))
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
            tp_pool = [t for t in pool if not t.startswith(("உங்க பேரு", "உங்க name"))]
            return random.choice(tp_pool or pool)
        return random.choice(pool)

    def _pick_verify_reply() -> str:
        v_tmpl = random.choice(templates.get("Verification") or _DEFAULT_STATE_TEMPLATES["Verification"])
        date_phrase = format_date_phrase_for_speech(state.appointment_date, reference_date=ref_date, suffix="date-ல")
        doc_part = f"{state.doctor_name} doctor-க்கு " if state.doctor_name else ""
        if state.is_third_party:
            subj = f"{patient_possessive} {state.patient_name}" if has_named_relation else f"patient {state.patient_name}"
            summary = (
                f"{subj}-க்கு, age {state.patient_age}, "
                f"{doc_part}{date_phrase} appointment, phone number {state.phone_number}"
            )
            if v_tmpl.startswith(("உங்க பேரு", "உங்க name")):
                v_tmpl = "Details எல்லாம் correct-ஆ இருக்கா?"
        else:
            summary = (
                f"உங்க name {state.patient_name}, age {state.patient_age}, "
                f"{doc_part}{date_phrase} appointment, phone number {state.phone_number}"
            )
        if v_tmpl.endswith("?"):
            return f"சரிங்க, {summary}. {v_tmpl}"
        return f"{v_tmpl} {summary}."

    def _pick_booking_progress_reply() -> str:
        return random.choice(templates.get("Booking Appointment") or _DEFAULT_STATE_TEMPLATES["Booking Appointment"])

    def _pick_checking_progress_reply() -> str:
        return random.choice(templates.get("Checking Appointment") or _DEFAULT_STATE_TEMPLATES["Checking Appointment"])

    def _pick_reschedule_progress_reply() -> str:
        return random.choice(templates.get("Rescheduling Appointment") or _DEFAULT_STATE_TEMPLATES["Rescheduling Appointment"])

    def _pick_cancel_progress_reply() -> str:
        return random.choice(templates.get("Cancelling Appointment") or _DEFAULT_STATE_TEMPLATES["Cancelling Appointment"])

    def _pick_revoke_progress_reply() -> str:
        return random.choice(templates.get("Revoking Cancellation") or _DEFAULT_STATE_TEMPLATES["Revoking Cancellation"])

    def _render_invalid_date(bad_iso: str, reason: str) -> Tuple[str, str, str]:
        spoken_bad = format_date_for_speech(bad_iso)
        spoken_today = format_date_for_speech(ref_date.isoformat())
        spoken_tom = format_date_for_speech((ref_date + timedelta(days=1)).isoformat())
        spoken_day_after = format_date_for_speech((ref_date + timedelta(days=2)).isoformat())
        if reason == "past":
            return (
                "Invalid Past Date",
                "INVALID_DATE_PAST",
                render_state_template(
                    templates,
                    "Invalid Past Date",
                    date=spoken_bad,
                    today=spoken_today,
                    tomorrow=spoken_tom,
                    day_after=spoken_day_after,
                ),
            )
        return (
            "Invalid Future Date",
            "INVALID_DATE_TOO_FAR",
            render_state_template(
                templates,
                "Invalid Future Date",
                date=spoken_bad,
                today=spoken_today,
                tomorrow=spoken_tom,
                day_after=spoken_day_after,
            ),
        )

    def _with_date_accepted(follow_up: str) -> str:
        if not valid_date_accepted_current:
            return follow_up
        if valid_date_accepted_current == ref_date.isoformat():
            ack_date = render_state_template(templates, "Date Accepted Today")
        else:
            ack_date = render_state_template(
                templates,
                "Date Accepted",
                date=format_date_for_speech(valid_date_accepted_current),
            )
        trimmed_follow = re.sub(r"^(?:சரிங்க|ஓகேங்க|OK-ங்க)[,\s]+", "", follow_up.strip(), flags=re.IGNORECASE)
        return f"{ack_date} {trimmed_follow}".strip()

    def _resolve_live_doctor_timing() -> Optional[str]:
        """Resolve latest consultation timing for `state.doctor_name` from hot-reloaded `states_config.json`."""
        if not state.doctor_name:
            return None
        doc_lookup = {d.name.strip().lower(): d for d in states_reg.get_doctors("RECEPTIONIST")}
        requested = [n.strip() for n in state.doctor_name.split(",") if n.strip()]
        timings: List[str] = []
        for nm in requested:
            d_obj = doc_lookup.get(nm.lower())
            if d_obj and d_obj.available_timing:
                timings.append(d_obj.available_timing)
        if not timings:
            return state.doctor_timing
        uniq = list(dict.fromkeys(timings))
        if len(uniq) == 1:
            return uniq[0]
        return ", ".join(
            f"{nm} {format_timing_for_speech(doc_lookup[nm.lower()].available_timing)}"
            for nm in requested
            if nm.lower() in doc_lookup
        )

    def _pick_confirm_reply() -> str:
        hosp_timing_raw = states_reg.get_persona_definition("RECEPTIONIST").hospital_timing
        spoken_hosp_timing = format_timing_for_speech(hosp_timing_raw)

        # Specific doctor appointment -> confirm with that doctor's consultation timing!
        if state.doctor_name:
            live_timing = _resolve_live_doctor_timing()
            spoken_doc_timing = format_timing_for_speech(live_timing) if live_timing else spoken_hosp_timing
            if state.is_third_party:
                subj = f"{patient_possessive} {state.patient_name}" if has_named_relation else f"patient {state.patient_name}"
                return (
                    f"இப்போ {subj}-க்கு appointment confirm ஆயிடுச்சு. "
                    f"{state.doctor_name} {spoken_doc_timing} வரைக்கும் available-ஆ இருப்பாங்க, "
                    f"நீங்க அந்த time-குள்ள கூட்டிட்டு வந்துடுங்க."
                )
            return render_state_template(
                templates,
                "Confirmation With Doctor Timing",
                doctor=state.doctor_name,
                timing=spoken_doc_timing,
            )

        # General appointment -> request caller to visit between hospital timing!
        c_tmpl = random.choice(templates.get("Confirmation") or _DEFAULT_STATE_TEMPLATES["Confirmation"])
        c_tmpl = c_tmpl.replace("{hospital_timing}", spoken_hosp_timing)
        if state.is_third_party:
            subj = f"{patient_possessive} {state.patient_name}" if has_named_relation else f"patient {state.patient_name}"
            return (
                f"இப்போ {subj}-க்கு appointment confirm ஆயிடுச்சு. "
                f"Hospital timing {spoken_hosp_timing} வரைக்கும் இருக்கும், நீங்க அந்த time-குள்ள கூட்டிட்டு வந்துடுங்க."
            )
        return c_tmpl

    def _build_live_doctor_directory_reply(*, wants_more: bool = False) -> str:
        """Build a live, spoken Tamil-Tanglish summary of currently AVAILABLE doctors from states_config.json."""
        all_docs = states_reg.get_doctors("RECEPTIONIST")
        avail_docs = [d for d in all_docs if getattr(d, "available", True)]
        if not avail_docs:
            return (
                "Sorry-ங்க, இப்போ எந்த specialist doctor-உம் available-ஆ mark ஆகல. "
                "General appointment book பண்ணிக்கலாமா, இல்ல வேற நாள் check பண்ணலாமா?"
            )

        # Group available doctors by clean spoken department name
        dept_groups: List[Tuple[str, List[Any]]] = []
        dept_map: Dict[str, List[Any]] = {}
        for d in avail_docs:
            grp = _canonical_specialty_group(d.department)
            # Shorten verbose "Internal Medicine / General Medicine" -> "General Medicine" for natural speech
            short_grp = (
                "General Medicine" if "general medicine" in grp.lower()
                else ("Gynaecology" if "gynaecolog" in grp.lower() else (
                    "ENT" if grp.upper().startswith("ENT") else (
                        "Cardiology" if "cardio" in grp.lower() else (
                            "Neurology" if "neuro" in grp.lower() else grp
                        )
                    )
                ))
            )
            if short_grp not in dept_map:
                dept_map[short_grp] = []
                dept_groups.append((short_grp, dept_map[short_grp]))
            dept_map[short_grp].append(d)

        # Check whether any available doctor still has open consultation hours today
        any_doc_open_today = any(
            (parse_timing_window(getattr(d, "available_timing", None)) is None)
            or (now_min < parse_timing_window(getattr(d, "available_timing", None))[1])  # type: ignore[index]
            for d in avail_docs
        )
        lead_prefix = "இன்னைக்கு நம்ம hospital-ல" if any_doc_open_today else "நம்ம hospital-ல"
        avail_tail = "available-ஆ இருக்காங்க" if any_doc_open_today else "இருக்காங்க"

        # If 6 or fewer doctors are available overall, list EVERY available doctor with department & timing directly!
        if len(avail_docs) <= 6:
            items = [
                f"{grp}-க்கு {', '.join(f'{d.name} ({format_timing_for_speech(d.available_timing)})' for d in docs)}"
                for grp, docs in dept_groups
            ]
            body = (", ".join(items[:-1]) + f", மற்றும் {items[-1]}") if len(items) > 1 else items[0]
            return f"{lead_prefix} {body} {avail_tail}. இதுல எந்த doctor-க்கு appointment book பண்ணலாம்?"

        # If caller already heard the first set and asks for more / remaining doctors, list the second half with names!
        if wants_more and len(dept_groups) > 5:
            rest_groups = dept_groups[5:]
            items = [
                f"{grp}-க்கு {', '.join(d.name for d in docs)}"
                for grp, docs in rest_groups[:7]
            ]
            body = (", ".join(items[:-1]) + f", மற்றும் {items[-1]}") if len(items) > 1 else items[0]
            return f"மத்த available doctors-ல {body} இருக்காங்க. இதுல எந்த doctor timing இல்ல appointment வேணும்னு சொல்றீங்களா?"

        # Default live directory: highlight top 5 available specialist doctors by name + remaining available departments!
        featured = dept_groups[:5]
        remaining = dept_groups[5:]
        featured_parts = [f"{grp}-க்கு {docs[0].name}" for grp, docs in featured]
        feat_str = ", ".join(featured_parts)
        if remaining:
            rem_names = [grp for grp, _ in remaining]
            rem_str = (", ".join(rem_names[:-1]) + f" மற்றும் {rem_names[-1]}") if len(rem_names) > 1 else rem_names[0]
            return (
                f"{lead_prefix} {feat_str}, அப்புறம் {rem_str} specialists {avail_tail}. "
                f"உங்களுக்கு எந்த department doctor timing இல்ல details வேணும்னு சொல்றீங்களா?"
            )
        return (
            f"{lead_prefix} {feat_str} {avail_tail}. "
            f"உங்களுக்கு எந்த doctor timing இல்ல appointment வேணும்னு சொல்றீங்களா?"
        )

    # Honor NLP State Processor / LLM explicit state & decision signals when the user asks side questions or corrects us
    if (llm_action_dec == "emergency" or llm_selected_state == "Emergency") and not is_emergency_info_query and not is_out_of_scope_query:
        state.is_emergency = True
    elif llm_action_dec == "medicine_query" or llm_selected_state == "Medicine Query":
        if not is_med_dept_phrase and doctor_action_current is None and not is_out_of_scope_query:
            state.asked_medicine = True
    elif llm_action_dec == "hospital_timings" or llm_selected_state == "Hospital Timings":
        if not is_doctor_avail_query and not is_current_dt_query and not is_out_of_scope_query:
            state.asked_timings = True
    elif (llm_action_dec == "doctor_directory" or llm_selected_state == "Doctor Directory") and doctor_action_current is None:
        doctor_action_current = "directory"
    elif llm_action_dec == "audio_check" or llm_selected_state == "Audio Check":
        is_audio_check = True
    elif llm_action_dec == "goodbye" or llm_selected_state == "Goodbye":
        state.is_goodbye = True
    elif llm_selected_state == "Cancel Aborted" and state.intent == "cancel":
        llm_action_dec = "abort_cancel"
    elif llm_selected_state == "Reschedule Aborted" and state.intent == "reschedule":
        llm_action_dec = "abort_reschedule"

    def _build_resume_tail() -> str:
        """Build a natural, polite follow-up prompt that steers the caller back onto their active step."""
        if state.intent in ("cancel", "reschedule", "revoke", "check") and not state.action_completed:
            if not state.phone_number:
                return "சரிங்க, உங்க registered 10 digit phone number சொல்ல முடியுமா?"
            if state.intent == "reschedule" and state.lookup_status == "found" and not state.new_appointment_date:
                return "சரிங்க, எந்த new date-க்கு reschedule பண்ணணும்னு சொல்றீங்களா?"
            if state.intent == "cancel" and state.lookup_status == "found":
                return "சரிங்க, உங்க appointment confirm-ஆ cancel பண்ணிடலாமா, இல்ல வேற date-க்கு reschedule பண்ணலாமா?"
        if not missing and not state.already_confirmed and state.patient_name:
            return "சரிங்க, உங்க details எல்லாம் correct-ஆ இருந்தா appointment confirm பண்ணிடலாமா?"
        has_started = bool(
            already_collecting
            or state.patient_name
            or state.patient_age
            or state.consultation_reason
            or state.phone_number
            or state.doctor_name
            or state.appointment_date
        )
        if has_started and missing:
            nk, _ = missing[0]
            ask_q = re.sub(
                r"^(?:சரிங்க|ஓகேங்க|OK-ங்க)[,\s]+",
                "",
                _build_ask_fallback(nk, state, templates=templates).strip(),
                flags=re.IGNORECASE,
            )
            ask_q = re.sub(r"^கண்டிப்பா\s*book\s*பண்ணிடலாம்[.,\s]+", "", ask_q, flags=re.IGNORECASE).strip()
            return f"சரிங்க, continue பண்ணலாம் — {ask_q}"
        return "சொல்லுங்க, உங்களுக்கு doctor appointment book பண்ணணுமா, இல்ல doctor details ஏதாவது வேணுமா?"

    def _render_out_of_scope_reply() -> str:
        """Render the canonical `OUT_OF_SCOPE` deflection message from `states_config.json` + smooth resume."""
        oos_key = "OUT_OF_SCOPE" if templates.get("OUT_OF_SCOPE") else ("Out Of Scope" if templates.get("Out Of Scope") else "")
        base_oos = (
            render_state_template(templates, oos_key)
            if oos_key
            else "Sorry-ங்க, அந்த topic-ல என்னால help பண்ண முடியாது. நான் hospital appointment booking மட்டும் தான் assist பண்ணுவேன். நம்ம appointment booking பத்தி பேசலாமா?"
        )
        has_active_flow = bool(
            (state.intent in ("cancel", "reschedule", "revoke", "check") and not state.action_completed)
            or already_collecting
            or state.patient_name
            or state.patient_age
            or state.consultation_reason
            or state.phone_number
            or state.doctor_name
            or state.appointment_date
        )
        if has_active_flow:
            # Trim the generic closing booking invitation when resuming a specific mid-booking/cancel step
            trimmed = re.sub(
                r"\s*(?:நம்ம\s*appointment\s*booking\s*பத்தி\s*பேசலாமா\?|உங்களுக்கு\s*appointment\s*book\s*பண்ணணுமா\?)\s*$",
                "",
                base_oos,
                flags=re.IGNORECASE,
            ).strip()
            return f"{trimmed} {_build_resume_tail()}"
        return base_oos

    if state.is_emergency:
        state.state_name = "Emergency"
        state.action_code = "EMERGENCY"
        state.next_action = "EMERGENCY! Advise coming to the emergency ward immediately or calling 108 ambulance."
        state.fallback_reply = render_state_template(templates, "Emergency")
    elif is_current_dt_query:
        state.hospital_introduced = True
        state.state_name = "Current Date Time"
        state.action_code = "CURRENT_DATE_TIME"
        weekday_en = now_dt.strftime("%A")
        today_spoken = f"{format_date_for_speech(ref_date.isoformat())}, {weekday_en}"
        time_spoken = _format_minutes_for_speech(now_min)
        state.next_action = f"Tell caller today is {today_spoken} and current time is {time_spoken}, then smoothly steer back."
        base_dt = (
            render_state_template(templates, "Current Date Time", today_full=today_spoken, current_time=time_spoken)
            if templates.get("Current Date Time")
            else f"இன்னைக்கு {today_spoken}, இப்போ time {time_spoken}-ங்க."
        )
        state.fallback_reply = f"{base_dt} {_build_resume_tail()}"
    elif is_out_of_scope_query:
        state.hospital_introduced = True
        state.state_name = "OUT_OF_SCOPE"
        state.action_code = "OUT_OF_SCOPE"
        state.next_action = (
            "OUT_OF_SCOPE! Refuse to answer the off-topic query, clearly state you cannot help with that topic "
            "because you only handle Tamil hospital appointment bookings, and politely deflect to appointment booking."
        )
        state.fallback_reply = _render_out_of_scope_reply()
    elif state.asked_medicine:
        state.state_name = "Medicine Query"
        state.action_code = "MEDICINE"
        if already_collecting or state.patient_name or state.phone_number:
            next_key, next_label = missing[0] if missing else ("verify", "verify all 5 details")
            state.next_action = f"Politely say doctor must examine before medicine, then ask for {next_label}."
            tail = (
                _build_ask_fallback(next_key, state, templates=templates)
                if missing
                else "அப்பாயிண்ட்மென்ட் கன்ஃபார்ம் பண்ண டீடெயில்ஸ் செக் பண்ணிக்கலாமா?"
            )
        else:
            state.next_action = "Politely say doctor must examine before prescribing medicine, and gently offer to book a doctor appointment."
            tail = "உங்களுக்கு doctor-அ consult பண்ண appointment book பண்ணலாமா?"
        state.fallback_reply = f"{render_state_template(templates, 'Medicine Query')} {tail}"
    elif state.asked_timings:
        state.state_name = "Hospital Timings"
        state.action_code = "TIMINGS"
        state.next_action = "Share timings (8 AM to 9 PM daily, 24x7 emergency) and offer to continue booking."
        state.fallback_reply = render_state_template(templates, "Hospital Timings")
    elif _LANGUAGE_QUERY_RE.search(cur) and not got_any_new_slot:
        state.hospital_introduced = True
        state.state_name = "Language Inquiry"
        state.action_code = "LANGUAGE_INQUIRY"
        state.next_action = "Reassure caller warmly that you understand both English and Tamil clearly and ask how you can help."
        state.fallback_reply = (
            render_state_template(templates, "Language Inquiry")
            if templates.get("Language Inquiry")
            else (
                "ஆமாங்க, எனக்கு Tamil-உம் English-உம் ரெண்டுமே நல்லா புரியும்! "
                "நீங்க English-லயோ Tamil-லயோ comfortable-ஆ பேசுங்க, நான் clear-ஆ help பண்றேன். சொல்லுங்க, உங்களுக்கு என்ன help வேணும்?"
            )
        )
    elif _IDENTITY_INQUIRY_RE.search(cur):
        from app.config import reload_env_settings

        live_ai_name = (reload_env_settings().ai_name or "").strip()
        state.hospital_introduced = True
        intro_markers = [r"ai\s*voice\s*assistant", r"receptionist"]
        if live_ai_name:
            intro_markers.append(re.escape(live_ai_name))
        intro_pat = re.compile("|".join(intro_markers), re.IGNORECASE)
        already_introduced_self = bool(
            intro_pat.search(last_assistant)
            or any(
                intro_pat.search(m.get("content", ""))
                for m in (history or [])
                if m.get("role") == "assistant"
            )
        )
        if already_introduced_self:
            # Caller followed up on identity ("Tell me more about yourself", "Are you real?") -> let LLM reply naturally!
            state.state_name = "General Inquiry"
            state.action_code = "OPEN_QUESTION"
            name_phrase = f"named {live_ai_name} " if live_ai_name else ""
            state.next_action = (
                f"Caller followed up about you: {cur!r}. Reply naturally and warmly as the AI voice receptionist {name_phrase}at "
                f"Rahul Multi Speciality Hospital in 1-2 fresh short spoken Tamil/Tanglish sentences without repeating your previous intro verbatim."
            )
            who_tag = f"{live_ai_name}, " if live_ai_name else ""
            state.fallback_reply = (
                f"நான் {who_tag}Rahul Multi Speciality Hospital-க்காக 24 மணி நேரமும் help பண்ற AI voice assistant-ங்க. "
                f"Doctor details, timings, இல்ல appointment booking எது வேணும்னாலும் கேளுங்க!"
            )
        else:
            state.state_name = "Identity Inquiry"
            state.action_code = "IDENTITY_INQUIRY"
            hosp_timing_raw = states_reg.get_persona_definition("RECEPTIONIST").hospital_timing
            spoken_ht = format_timing_for_speech(hosp_timing_raw)
            name_phrase = f"as {live_ai_name}, " if live_ai_name else ""
            state.next_action = (
                f"Caller asked who you are / about you / which hospital this is. "
                f"Introduce yourself warmly {name_phrase}as the AI voice receptionist for Rahul Multi Speciality Hospital, "
                f"explain briefly what you can help with, and ask how you can help without forcing booking."
            )
            if templates.get("Identity Inquiry"):
                rendered_id = render_state_template(
                    templates,
                    "Identity Inquiry",
                    ai_name=live_ai_name,
                    hospital_timing=spoken_ht,
                )
                # Clean up empty `{ai_name}` seamlessly ("நான் , Rahul" -> "நான் Rahul")
                if not live_ai_name:
                    rendered_id = re.sub(r"நான்\s*,\s*", "நான் ", rendered_id)
                state.fallback_reply = rendered_id
            else:
                who_intro = f"நான் {live_ai_name}, " if live_ai_name else "நான் "
                state.fallback_reply = (
                    f"வணக்கம்! {who_intro}Rahul Multi Speciality Hospital-ஓட AI voice assistant-ஆ பேசுறேன். "
                    f"இங்க doctor availability, timing ({spoken_ht}), அப்புறம் appointment booking, reschedule, cancel எல்லாம் help பண்ணுவேன். "
                    f"சொல்லுங்க, உங்களுக்கு என்ன help வேணும்?"
                )
    elif _HOLD_ON_RE.match(cur) and not got_any_new_slot:
        state.state_name = "Hold On"
        state.action_code = "HOLD_ON"
        state.next_action = "Caller asked to wait a moment. Reassure them warmly to take their time."
        state.fallback_reply = (
            render_state_template(templates, "Hold On")
            if templates.get("Hold On")
            else "சரிங்க, take your time! நீங்க ready ஆனதும் சொல்லுங்க, நான் line-ல தான் இருக்கேன்."
        )
    elif _SMALL_TALK_RE.search(cur) and not got_any_new_slot and doctor_action_current is None and not _BOOKING_PHRASE_RE.search(cur):
        state.hospital_introduced = True
        state.state_name = "Small Talk"
        state.action_code = "SMALL_TALK"
        state.next_action = "Caller greeted / made warm small talk. Respond warmly like a real human receptionist and ask how you can help."
        if re.search(r"\b(?:good\s+morning|good\s+afternoon|good\s+evening)\b", cur, re.IGNORECASE) and not re.search(r"how\s+are\s+you|எப்படி", cur, re.IGNORECASE):
            state.fallback_reply = "வணக்கம்! ரொம்ப சந்தோஷம், சொல்லுங்க இன்னைக்கு உங்களுக்கு எப்படி help பண்ணலாம்?"
        else:
            state.fallback_reply = (
                render_state_template(templates, "Small Talk")
                if templates.get("Small Talk")
                else "நான் ரொம்ப நல்லா இருக்கேன், thanks-ங்க! நீங்க எப்படி இருக்கீங்க? சொல்லுங்க, உங்களுக்கு என்ன help வேணும்?"
            )
    elif corrected_field_current:
        state.state_name = "Correction"
        state.action_code = "CORRECTION"
        field_ta = {
            "Patient Name (பேஷண்ட் பேரு)": "patient name",
            "Patient Age (வயசு)": "age",
            "10-digit Phone Number (போன் நம்பர்)": "phone number",
            "Health Issue (என்ன பிரச்சனை)": "health issue",
            "Appointment Date (தேதி)": "appointment date",
            "Doctor (எந்த டாக்டர்)": "doctor",
        }.get(corrected_field_current, "detail")
        state.next_action = f"CORRECTION! Apologize and ask for the correct {corrected_field_current}."
        state.fallback_reply = f"Sorry-ங்க, தப்பா கேட்டுட்டேன். சரியான {field_ta} இன்னொரு தடவை சொல்றீங்களா?"
    elif generic_correction_current:
        state.state_name = "Correction"
        state.action_code = "CORRECTION"
        state.next_action = "CORRECTION! Apologize and ask which detail to change (Name, Age, Issue, Date, or Phone)."
        state.fallback_reply = "Sorry-ங்க, எந்த detail மாத்தணும்னு சொல்றீங்களா, name, age, health issue, date, இல்ல phone number-ஆ?"
    elif state.is_goodbye:
        state.state_name = "Goodbye"
        state.action_code = "GOODBYE"
        state.next_action = "Reply with warm casual Tanglish goodbye."
        state.fallback_reply = render_state_template(templates, "Goodbye")
    elif declined_new_booking_current:
        state.state_name = "Goodbye"
        state.action_code = "GOODBYE"
        state.next_action = "Caller declined booking a new appointment. Reply with a warm casual Tanglish goodbye."
        state.fallback_reply = render_state_template(templates, "Goodbye")
    elif timing_violation_current is not None:
        v_kind, v_data = timing_violation_current
        state.hospital_introduced = True
        if v_kind == "after_hospital_hours":
            state.state_name = "After Hospital Hours"
            state.action_code = "AFTER_HOSPITAL_HOURS"
            state.next_action = (
                f"AFTER HOSPITAL HOURS! Today's OPD timing ({v_data['hospital_timing']}) has ended. "
                f"Politely offer tomorrow ({v_data['tomorrow']}) or {v_data['day_after']}, and note 24x7 emergency if urgent."
            )
            state.fallback_reply = (
                render_state_template(templates, "After Hospital Hours", **v_data)
                if templates.get("After Hospital Hours")
                else (
                    f"Sorry-ங்க, இன்னைக்கு hospital appointment timing {v_data['hospital_timing']} முடிஞ்சு போச்சு. "
                    f"நாளைக்கு {v_data['tomorrow']}, இல்ல நாளை மறுநாள் {v_data['day_after']} appointment book பண்ணலாமா? "
                    f"அவசர Emergency-னா 24 hours emergency ward-க்கு direct-ஆ வரலாம்."
                )
            )
        elif v_kind == "before_hospital_hours":
            state.state_name = "Before Hospital Hours"
            state.action_code = "BEFORE_HOSPITAL_HOURS"
            state.next_action = (
                f"BEFORE HOSPITAL HOURS! OPD opens at {v_data['open_time']} today. "
                f"Offer booking within today's hours ({v_data['hospital_timing']})."
            )
            state.fallback_reply = (
                render_state_template(templates, "Before Hospital Hours", **v_data)
                if templates.get("Before Hospital Hours")
                else (
                    f"இப்போ hospital OPD இன்னும் open ஆகலங்க, காலை {v_data['open_time']}-ல இருந்து தான் doctors இருப்பாங்க. "
                    f"இன்னைக்கு {v_data['hospital_timing']} time-குள்ள appointment book பண்ணலாமா? "
                    f"Emergency-னா 24 hours emergency ward-க்கு direct-ஆ வரலாம்."
                )
            )
        elif v_kind == "doctor_timing_over_today_with_alt":
            state.state_name = "Doctor Timing Over Today With Alternative"
            state.action_code = "DOCTOR_TIMING_OVER_TODAY"
            state.next_action = (
                f"DOCTOR TIMING OVER TODAY! {v_data['doctor']}'s timing ({v_data['doctor_timing']}) is over today. "
                f"Offer tomorrow ({v_data['tomorrow']}) OR available today alternative {v_data['alternatives']} ({v_data['alternative_timing']})."
            )
            state.fallback_reply = (
                render_state_template(templates, "Doctor Timing Over Today With Alternative", **v_data)
                if templates.get("Doctor Timing Over Today With Alternative")
                else (
                    f"Sorry-ங்க, {v_data['doctor']}-ஓட இன்னைக்கு consultation timing {v_data['doctor_timing']} முடிஞ்சு போச்சு. "
                    f"அவங்களுக்கு நாளைக்கு {v_data['tomorrow']} book பண்ணலாமா, இல்ல இன்னைக்கு இப்போ available-ஆ இருக்கிற "
                    f"{v_data['alternatives']} ({v_data['alternative_timing']}) doctor-அ பாக்கலாமா?"
                )
            )
        elif v_kind == "doctor_timing_over_today":
            state.state_name = "Doctor Timing Over Today"
            state.action_code = "DOCTOR_TIMING_OVER_TODAY"
            state.next_action = (
                f"DOCTOR TIMING OVER TODAY! {v_data['doctor']}'s timing ({v_data['doctor_timing']}) is over today and no other doctors remain open today. "
                f"Offer tomorrow ({v_data['tomorrow']}) or 24-hour emergency ward."
            )
            state.fallback_reply = (
                render_state_template(templates, "Doctor Timing Over Today", **v_data)
                if templates.get("Doctor Timing Over Today")
                else (
                    f"Sorry-ங்க, {v_data['doctor']}-ஓட இன்னைக்கு consultation timing {v_data['doctor_timing']} முடிஞ்சு போச்சு, "
                    f"இப்போ இன்னைக்கு வேற எந்த doctor-உம் consultation-க்கு இல்ல. நாளைக்கு {v_data['tomorrow']} appointment book பண்ணலாமா? "
                    f"அவசர Emergency-னா 24 hours emergency ward-க்கு direct-ஆ வரலாம்."
                )
            )
        else:
            state.state_name = "Outside Timing Hours"
            state.action_code = "OUTSIDE_TIMING_HOURS"
            state.next_action = (
                f"OUTSIDE TIMING HOURS! Requested time ({v_data['requested_time']}) is outside {v_data['valid_timing']}. "
                f"Explain valid hours clearly and ask if they can visit within {v_data['valid_timing']}."
            )
            state.fallback_reply = (
                render_state_template(templates, "Outside Timing Hours", **v_data)
                if templates.get("Outside Timing Hours")
                else (
                    f"Sorry-ங்க, {v_data['requested_time']} appointment timing-ல இல்ல. "
                    f"{v_data['scope_label']} {v_data['valid_timing']} வரைக்கும் தான் available-ஆ இருக்கும். அந்த time-குள்ள வர முடியுமா?"
                )
            )
    elif doctor_action_current == "remind_selected":
        state.hospital_introduced = True
        state.state_name = "Doctor Selected"
        state.action_code = "DOCTOR_SELECTED"
        doc_lbl = doctor_reply_data.get("doctor", state.doctor_name or "")
        dept_lbl = doctor_reply_data.get("department", state.department or "")
        tm_lbl = doctor_reply_data.get("timing", format_timing_for_speech(state.doctor_timing))
        state.next_action = (
            f"Remind caller warmly that {doc_lbl} ({dept_lbl}, {tm_lbl}) is currently selected for their booking, "
            f"and ask whether to confirm or switch doctor."
        )
        state.fallback_reply = (
            f"Sorry-ங்க, இப்போ {doc_lbl} ({dept_lbl}) doctor {tm_lbl} timing-க்கு select ஆயிருக்காங்க. "
            f"இவங்களுக்கு confirm பண்ணிடலாமா, இல்ல வேற doctor மாத்தணுமா?"
        )
    elif doctor_action_current == "switch_doctor_available":
        state.hospital_introduced = True
        state.state_name = "Switch Doctor"
        state.action_code = "SWITCH_DOCTOR"
        state.next_action = (
            f"Caller wants to see another doctor. Offer available alternative(s): "
            f"{doctor_reply_data.get('alternatives', '')} ({doctor_reply_data.get('alternative_timing', '')})."
        )
        state.fallback_reply = (
            render_state_template(
                templates,
                "Switch Doctor",
                alternatives=doctor_reply_data.get("alternatives", ""),
                alternative_timing=doctor_reply_data.get("alternative_timing", ""),
            )
            if templates.get("Switch Doctor")
            else (
                f"சரிங்க, {doctor_reply_data.get('alternatives', '')} "
                f"({doctor_reply_data.get('alternative_timing', '')}) available-ஆ இருக்காங்க. "
                f"இவங்களுக்கு appointment book பண்ணலாமா, இல்ல வேற department doctor பாக்கணுமா?"
            )
        )
    elif doctor_action_current == "no_doctor_today":
        state.hospital_introduced = True
        state.state_name = "No Doctor Available Today"
        state.action_code = "NO_DOCTOR_AVAILABLE_TODAY"
        state.next_action = (
            f"NO DOCTORS AVAILABLE TODAY! It is already {doctor_reply_data.get('current_time', '')}. "
            f"Explain all doctors' consultation timings for today have ended, offer tomorrow ({doctor_reply_data.get('tomorrow', '')}), "
            f"and note 24-hour emergency care if urgent."
        )
        state.fallback_reply = (
            render_state_template(
                templates,
                "No Doctor Available Today",
                current_time=doctor_reply_data.get("current_time", ""),
                tomorrow=doctor_reply_data.get("tomorrow", ""),
                tomorrow_hint=doctor_reply_data.get("tomorrow_hint", ""),
            )
            if templates.get("No Doctor Available Today")
            else (
                f"Sorry-ங்க, இப்போ {doctor_reply_data.get('current_time', '')} ஆகிடுச்சு, "
                f"இன்னைக்கு வேற எந்த doctor-ஓட consultation timing-உம் முடிஞ்சு போச்சு. "
                f"நாளைக்கு {doctor_reply_data.get('tomorrow', '')} {doctor_reply_data.get('tomorrow_hint', '')}"
                f"appointment book பண்ணலாமா? அவசர Emergency-னா 24 hours emergency ward-க்கு direct-ஆ வரலாம்."
            )
        )
    elif doctor_action_current == "multiple":
        state.hospital_introduced = True
        state.state_name = "Multiple Doctors"
        state.action_code = "MULTIPLE_DOCTORS"
        state.next_action = (
            "Caller wants to consult multiple doctors/specialties. List all matching doctors from our hospital roster "
            "and ask whether to book for all of them or pick one first."
        )
        state.fallback_reply = render_state_template(
            templates,
            "Multiple Doctors",
            doctor_summary=doctor_reply_data.get("doctor_summary", state.doctor_name or ""),
        )
    elif doctor_action_current == "directory":
        state.hospital_introduced = True
        state.state_name = "Doctor Directory"
        state.action_code = "DOCTOR_DIRECTORY"
        asked_dir_prev = bool(
            re.search(r"specialists\s*available|department\s*doctor", last_assistant, re.IGNORECASE)
        )
        wants_more_docs = bool(asked_dir_prev and _DOCTOR_LIST_MORE_RE.search(cur))
        state.next_action = "Share the hospital's live available specialist doctors and ask which doctor or specialty they want to consult."
        state.fallback_reply = _build_live_doctor_directory_reply(wants_more=wants_more_docs)
    elif doctor_action_current == "inquiry":
        state.hospital_introduced = True
        state.state_name = "Doctor Inquiry"
        state.action_code = "DOCTOR_INQUIRY"
        state.next_action = (
            f"Tell caller the available {doctor_reply_data.get('department', '')} doctors "
            f"({doctor_reply_data.get('doctors', '')}) and ask if they want to book."
        )
        state.fallback_reply = render_state_template(
            templates,
            "Doctor Inquiry",
            department=doctor_reply_data.get("department", state.department or ""),
            doctors=doctor_reply_data.get("doctors", state.doctor_name or ""),
        )
    elif doctor_action_current == "unavailable_with_alt":
        state.hospital_introduced = True
        state.state_name = "Doctor Unavailable With Alternative"
        state.action_code = "DOCTOR_UNAVAILABLE"
        state.next_action = (
            f"{doctor_reply_data.get('doctor', 'Doctor')} is unavailable; offer available alternative "
            f"{doctor_reply_data.get('alternatives', '')}."
        )
        state.fallback_reply = render_state_template(
            templates,
            "Doctor Unavailable With Alternative",
            doctor=doctor_reply_data.get("doctor", ""),
            department=doctor_reply_data.get("department", ""),
            alternatives=doctor_reply_data.get("alternatives", ""),
            alternative_timing=doctor_reply_data.get("alternative_timing", ""),
        )
    elif doctor_action_current == "unavailable":
        state.hospital_introduced = True
        state.state_name = "Doctor Unavailable"
        state.action_code = "DOCTOR_UNAVAILABLE"
        state.next_action = f"{doctor_reply_data.get('doctor', 'Doctor')} is currently unavailable; ask if caller wants another doctor."
        state.fallback_reply = render_state_template(
            templates,
            "Doctor Unavailable",
            doctor=doctor_reply_data.get("doctor", "அந்த doctor"),
        )
    elif doctor_action_current == "selected":
        state.hospital_introduced = True
        ack_doc = render_state_template(
            templates,
            "Doctor Selected",
            doctor=doctor_reply_data.get("doctor", state.doctor_name or ""),
            department=doctor_reply_data.get("department", state.department or ""),
            timing=doctor_reply_data.get("timing", format_timing_for_speech(state.doctor_timing)),
        )
        if not missing:
            state.state_name = "Verification"
            state.action_code = "VERIFY"
            verify_tail = re.sub(
                r"^(?:சரிங்க|ஓகேங்க|OK-ங்க)[,\s]+",
                "",
                _pick_verify_reply().strip(),
                flags=re.IGNORECASE,
            )
            state.next_action = f"Confirm {state.doctor_name} selected, then VERIFY all details."
            state.fallback_reply = f"{ack_doc} {verify_tail}".strip()
        else:
            next_key, next_label = missing[0]
            state.state_name = "Doctor Selected"
            state.action_code = "DOCTOR_SELECTED"
            ask_tail = re.sub(
                r"^(?:சரிங்க|ஓகேங்க|OK-ங்க)[,\s]+",
                "",
                _build_ask_fallback(next_key, state, templates=templates).strip(),
                flags=re.IGNORECASE,
            )
            state.next_action = f"Confirm {state.doctor_name} ({state.department}) selected, then ask ONLY for {next_label}. {party_note}"
            state.fallback_reply = _with_date_accepted(f"{ack_doc} {ask_tail}".strip())
    elif state.intent in ("cancel", "reschedule", "revoke", "check") and not state.action_completed:
        is_affirm_action = bool(
            _AFFIRM_RE.match(cur)
            or re.search(
                r"\b(?:yes|ok|okay|confirm|sure|proceed|cancel|reschedule|revoke|restore)\b|ஆமா|சரி|கரெக்ட்|கன்பார்ம்|கன்ஃபார்ம்|கேன்சல்\s*பண்|பண்ணிடுங்க|பண்ணிடலாம்|பண்ணலாம்|பண்ணுங்க|மாத்திடலாம்|மாத்திக்கலாம்",
                cur,
                re.IGNORECASE,
            )
        )
        is_explicit_cancel_decline = bool(
            _DECLINE_RE.match(cur)
            or re.search(r"(?:cancel|கேன்சல்|கான்சல்|ரத்து)\s*(?:வேண்டாம்|வேணாம்|பண்ண\s*வேண்டாம்|பண்ண\s*வேணாம்)|அப்படியே\s*இருக்கட்டும்|\bdon'?t\s*cancel\b", cur, re.IGNORECASE)
        )
        asked_resched_confirm = bool(
            re.search(r"(?:reschedule|ரீஷெட்யூல்)\s*பண்ணிடலாமா|மாத்திடலாமா", last_assistant, re.IGNORECASE)
        )
        if not state.phone_number:
            state.state_name = "Ask Lookup Phone"
            verb = {"cancel": "cancel", "reschedule": "reschedule", "revoke": "cancellation revoke"}.get(state.intent, state.intent)
            just_switched_intent = "intent" in extracted_on_current
            if asked_phone_prev and not got_any_new_slot and not just_switched_intent:
                state.action_code = "UNCLEAR_LOOKUP_PHONE"
                state.next_action = f"PHONE UNCLEAR for {verb}! Politely ask for the 10-digit registered phone number slowly."
                state.fallback_reply = render_state_template(templates, "Unclear Phone")
            else:
                state.action_code = "ASK_LOOKUP_PHONE"
                state.next_action = f"Ask ONLY for the caller's 10-digit registered phone number to verify their appointment before {verb}."
                state.fallback_reply = render_state_template(templates, "Ask Lookup Phone")
        elif state.intent == "revoke":
            if state.lookup_status == "not_found":
                state.state_name = "Revoke Not Found"
                state.action_code = "APPOINTMENT_NOT_FOUND"
                state.next_action = "No cancelled appointment found for this phone number. Politely inform caller and ask if they want to book a new appointment."
                state.fallback_reply = render_state_template(templates, "Revoke Not Found", phone=state.phone_number)
            else:
                state.state_name = "Revoking Cancellation"
                state.action_code = "EXECUTE_REVOKE"
                state.booking_progress_reply = _pick_revoke_progress_reply()
                state.next_action = f"State: Revoking Cancellation -> call revoke_cancellation tool for phone {state.phone_number}."
                spoken_old = format_date_phrase_for_speech(state.appointment_date, reference_date=ref_date, suffix="") if state.appointment_date else ""
                who_lbl = f"patient {state.patient_name}-க்கு" if state.patient_name else "உங்க"
                state.fallback_reply = render_state_template(templates, "Revoke Confirmed", who=who_lbl, date=spoken_old)
        elif state.lookup_status is None:
            state.state_name = "Checking Appointment"
            state.action_code = "CHECK_APPOINTMENT"
            state.booking_progress_reply = _pick_checking_progress_reply()
            state.next_action = f"State: Checking Appointment -> call check_appointment tool for phone {state.phone_number}."
            state.fallback_reply = state.booking_progress_reply
        elif state.lookup_status == "not_found":
            state.state_name = "Appointment Not Found"
            state.action_code = "APPOINTMENT_NOT_FOUND"
            state.next_action = "No appointment found for this phone number. Politely inform caller and ask if they want to book a new appointment."
            state.fallback_reply = render_state_template(templates, "Appointment Not Found", phone=state.phone_number)
        elif state.intent == "cancel":
            if llm_action_dec == "abort_cancel" or is_explicit_cancel_decline:
                state.intent = "book"
                state.lookup_status = None
                state.state_name = "Cancel Aborted"
                state.action_code = "CANCEL_ABORTED"
                state.next_action = "Caller decided not to cancel. Confirm appointment stays active and ask if any other help is needed."
                state.fallback_reply = render_state_template(templates, "Cancel Aborted")
            elif llm_action_dec == "confirm_cancel" or is_affirm_action:
                state.state_name = "Cancelling Appointment"
                state.action_code = "EXECUTE_CANCEL"
                state.booking_progress_reply = _pick_cancel_progress_reply()
                state.next_action = f"State: Cancelling Appointment -> call cancel_appointment tool for phone {state.phone_number}."
                state.fallback_reply = render_state_template(templates, "Cancel Confirmed")
            else:
                state.state_name = "Offer Reschedule Or Cancel"
                state.action_code = "CONFIRM_CANCEL"
                spoken_old = format_date_phrase_for_speech(state.appointment_date, reference_date=ref_date, suffix="date-ல") if state.appointment_date else ""
                who_lbl = f"patient {state.patient_name}-க்கு" if state.patient_name else "உங்களுக்கு"
                state.next_action = "Ask caller if they prefer to reschedule to another date instead of cancelling, or confirm cancelling."
                state.fallback_reply = render_state_template(
                    templates, "Offer Reschedule Or Cancel", who=who_lbl, date=spoken_old
                )
        elif state.intent == "check":
            spoken_old = format_date_phrase_for_speech(state.appointment_date, reference_date=ref_date, suffix="date-ல") if state.appointment_date else ""
            who_lbl = f"patient {state.patient_name}-க்கு" if state.patient_name else "உங்களுக்கு"
            state.state_name = "Appointment Status Found"
            state.action_code = "APPOINTMENT_STATUS_FOUND"
            state.next_action = "Report the found appointment details and ask if they want to reschedule, cancel, or keep it as is."
            state.fallback_reply = (
                render_state_template(templates, "Appointment Status Found", who=who_lbl, date=spoken_old)
                if templates.get("Appointment Status Found")
                else (
                    f"உங்க appointment details கிடைச்சிருச்சுங்க, {who_lbl} {spoken_old} book ஆயிருக்கு. "
                    f"இதை reschedule இல்ல cancel பண்ணணுமா, இல்ல அப்படியே இருக்கட்டுமா?"
                )
            )
        else:
            # Reschedule with verified existing appointment
            if llm_action_dec == "abort_reschedule" or _DECLINE_RE.match(cur):
                state.intent = "book"
                state.lookup_status = None
                state.new_appointment_date = None
                state.state_name = "Reschedule Aborted"
                state.action_code = "RESCHEDULE_ABORTED"
                state.next_action = "Caller decided not to reschedule. Confirm appointment stays unchanged."
                state.fallback_reply = render_state_template(templates, "Reschedule Aborted")
            elif invalid_date_current is not None:
                bad_iso, bad_reason = invalid_date_current
                st_nm, act_cd, reply_txt = _render_invalid_date(bad_iso, bad_reason)
                state.state_name = st_nm
                state.action_code = act_cd
                state.next_action = (
                    f"INVALID RESCHEDULE DATE ({bad_iso}: {bad_reason})! Politely inform caller that appointments "
                    f"can only be scheduled for today or up to {MAX_BOOKING_FUTURE_DAYS} days ahead, and ask for a valid date."
                )
                state.fallback_reply = reply_txt
            elif not state.new_appointment_date:
                state.state_name = "Ask Reschedule Date"
                state.action_code = "ASK_RESCHEDULE_DATE"
                state.next_action = "Ask ONLY for the new appointment date to reschedule to."
                spoken_old = format_date_phrase_for_speech(state.appointment_date, reference_date=ref_date, suffix="date-ல") if state.appointment_date else ""
                who_lbl = f"patient {state.patient_name}-க்கு" if state.patient_name else "உங்களுக்கு"
                state.fallback_reply = render_state_template(
                    templates, "Ask Reschedule Date", who=who_lbl, date=spoken_old
                )
            elif (
                (llm_action_dec == "confirm_reschedule" or (asked_resched_confirm and is_affirm_action))
                and not reschedule_date_updated_on_current
            ):
                state.state_name = "Rescheduling Appointment"
                state.action_code = "EXECUTE_RESCHEDULE"
                state.booking_progress_reply = _pick_reschedule_progress_reply()
                spoken_new = format_date_phrase_for_speech(state.new_appointment_date, reference_date=ref_date, suffix="date-க்கு")
                state.next_action = (
                    f"State: Rescheduling Appointment -> call reschedule_appointment tool for phone "
                    f"{state.phone_number} to {state.new_appointment_date}."
                )
                state.fallback_reply = render_state_template(templates, "Reschedule Confirmed", new_date=spoken_new)
            else:
                state.state_name = "Confirm Reschedule"
                state.action_code = "CONFIRM_RESCHEDULE"
                spoken_new = format_date_phrase_for_speech(state.new_appointment_date, reference_date=ref_date, suffix="date-க்கு")
                spoken_old = format_date_phrase_for_speech(state.appointment_date, reference_date=ref_date, suffix="date") if state.appointment_date else ""
                who_lbl = f"patient {state.patient_name}" if state.patient_name else "உங்க"
                state.next_action = f"Confirm rescheduling appointment to {spoken_new}."
                state.fallback_reply = render_state_template(
                    templates, "Confirm Reschedule", who=who_lbl, date=spoken_old, new_date=spoken_new
                )
    elif state.already_confirmed:
        state.state_name = "Confirmation"
        if is_audio_check:
            state.action_code = "AUDIO_CHECK"
            state.next_action = "AUDIO CHECK! Say yes clear-ஆ கேக்குது and ask if they need any other help."
            state.fallback_reply = render_state_template(templates, "Audio Check")
        elif _DECLINE_RE.match(cur):
            state.state_name = "Goodbye"
            state.action_code = "GOODBYE"
            state.next_action = "Caller has nothing else to discuss. Reply with a warm casual Tanglish goodbye."
            state.fallback_reply = render_state_template(templates, "Goodbye")
        else:
            state.state_name = "Already Confirmed"
            state.action_code = "ALREADY_CONFIRMED"
            state.next_action = "ALREADY CONFIRMED! Say You're welcome and ask if they need anything else. DO NOT say 'clear-ஆ கேக்குது'."
            state.fallback_reply = render_state_template(templates, "Already Confirmed")
    elif invalid_date_current is not None:
        bad_iso, bad_reason = invalid_date_current
        st_nm, act_cd, reply_txt = _render_invalid_date(bad_iso, bad_reason)
        state.state_name = st_nm
        state.action_code = act_cd
        state.next_action = (
            f"INVALID APPOINTMENT DATE ({bad_iso}: {bad_reason})! Politely inform caller that appointments "
            f"can only be booked for today or up to {MAX_BOOKING_FUTURE_DAYS} days ahead, and ask for a valid date."
        )
        state.fallback_reply = reply_txt
    elif state.duplicate_appointment is not None and not state.already_confirmed and state.intent == "book":
        upd_matches = list(_DUPLICATE_UPDATE_RE.finditer(cur))
        add_matches = list(_DUPLICATE_ADDITIONAL_RE.finditer(cur))
        wants_update = False
        wants_additional = False
        if upd_matches and add_matches:
            # Respect caller's final stated choice in self-corrections
            if upd_matches[-1].start() > add_matches[-1].start():
                wants_update = True
            else:
                wants_additional = True
        elif upd_matches:
            wants_update = True
        elif add_matches:
            wants_additional = True

        if wants_update:
            state.booking_mode = "update"
            state.state_name = "Updating Appointment"
            state.action_code = "EXECUTE_UPDATE_BOOKING"
            state.booking_progress_reply = random.choice(
                templates.get("Updating Appointment") or _DEFAULT_STATE_TEMPLATES["Updating Appointment"]
            )
            state.next_action = "State: Updating Appointment -> update existing same-day appointment in DB."
            state.fallback_reply = render_state_template(templates, "Appointment Updated")
        elif wants_additional:
            state.booking_mode = "additional"
            state.state_name = "Adding Additional Appointment"
            state.action_code = "EXECUTE_ADDITIONAL_BOOKING"
            state.booking_progress_reply = random.choice(
                templates.get("Adding Additional Appointment") or _DEFAULT_STATE_TEMPLATES["Adding Additional Appointment"]
            )
            state.next_action = "State: Adding Additional Appointment -> insert additional appointment in DB."
            state.fallback_reply = _pick_confirm_reply()
        elif _DECLINE_RE.match(cur) or re.search(r"வேண்டாம்|வேணாம்|அப்படியே\s*இருக்கட்டும்|\bcancel\b|\bno\b", cur, re.IGNORECASE):
            state.duplicate_appointment = None
            state.booking_mode = None
            state.state_name = "Duplicate Booking Aborted"
            state.action_code = "DUPLICATE_BOOKING_ABORTED"
            state.next_action = "Caller declined updating or adding another appointment; existing appointment remains active."
            state.fallback_reply = render_state_template(templates, "Duplicate Booking Aborted")
        else:
            dup_name = str(state.duplicate_appointment.get("patient_name") or "").strip()
            who_lbl = f"patient {dup_name}-க்கு" if dup_name else "ஒரு"
            spoken_dt = format_date_phrase_for_speech(
                str(state.duplicate_appointment.get("appointment_date") or state.appointment_date or ""),
                reference_date=ref_date,
                suffix="date-ல",
            )
            state.state_name = "Duplicate Appointment Found"
            state.action_code = "RESOLVE_DUPLICATE_BOOKING"
            state.next_action = "Re-ask clearly whether to update the existing appointment or add an additional appointment."
            state.fallback_reply = render_state_template(
                templates,
                "Duplicate Appointment Found",
                phone=state.phone_number or "",
                date=spoken_dt,
                who=who_lbl,
            )
    elif state.user_confirmed and not missing:
        state.state_name = "Booking Appointment"
        state.action_code = "CONFIRM"
        state.booking_progress_reply = _pick_booking_progress_reply()
        if state.is_third_party:
            subj = f"{patient_possessive} {state.patient_name}" if has_named_relation else f"பேஷன்ட் {state.patient_name}"
            state.next_action = f"State: Booking Appointment -> call book_appointment tool, then CONFIRM warmly for {subj}."
        else:
            state.next_action = "State: Booking Appointment -> call book_appointment tool, then CONFIRM warmly right now."
        state.fallback_reply = _pick_confirm_reply()
    elif (
        _USER_FRUSTRATION_OR_META_RE.search(cur)
        and not got_any_new_slot
        and not is_out_of_scope_query
        and doctor_action_current is None
    ):
        state.hospital_introduced = True
        if (
            not state.doctor_name
            and re.search(r"பாக்க(?:ணு|ணும்|னும்)|பார்க்க(?:ணு|ணும்)", cur)
            and re.search(r"சொல்ல(?:வே)?\s*(?:இல்ல|இல்லையே|ல|லையே)", cur)
        ):
            state.state_name = "Doctor Directory"
            state.action_code = "DOCTOR_DIRECTORY"
            state.next_action = "Caller noted they haven't chosen a doctor yet. Apologize briefly and ask which doctor or department they want."
            state.fallback_reply = (
                "Sorry-ங்க, எந்த doctor-அ பாக்கணும்னு இன்னும் select ஆகல. "
                "உங்களுக்கு எந்த department இல்ல doctor-அ பாக்கணும்னு சொல்றீங்களா?"
            )
        else:
            state.state_name = "Clarify Confirmation" if state.already_verified else "Collecting Info"
            state.action_code = "CLARIFY_CONFIRMATION" if state.already_verified else (f"ASK_{missing[0][0].upper()}" if missing else "VERIFY")
            state.next_action = "Apologize briefly for any confusion/interruption and smoothly guide the caller on the current booking step."
            if re.search(r"பேசிட்டு\s*இருக்க|பேச\s*விடு|கட்\s*பண்ற|interrupt", cur, re.IGNORECASE):
                apology = "Sorry-ங்க, நடுவுல interrupt ஆயிடுச்சு, பொறுமையா சொல்லுங்க."
            else:
                apology = "Sorry-ங்க, கொஞ்சம் confuse ஆகிடுச்சு."
            state.fallback_reply = f"{apology} {_build_resume_tail()}"
    elif (
        (
            _OPEN_HOSPITAL_QUESTION_RE.search(cur)
            or _DEFER_OR_NO_BOOKING_RE.search(cur)
            or (
                _NON_BOOKING_META_OR_OFFTOPIC_RE.search(cur)
                and not _AFFIRM_RE.match(cur)
                and not _DECLINE_RE.match(cur)
                and not _BOOKING_PHRASE_RE.search(cur)
            )
        )
        and not got_any_new_slot
        and not state.user_confirmed
    ):
        state.hospital_introduced = True
        state.state_name = "General Inquiry"
        state.action_code = "OPEN_QUESTION"
        hosp_timing_raw = states_reg.get_persona_definition("RECEPTIONIST").hospital_timing
        avail_docs = [d for d in states_reg.get_doctors("RECEPTIONIST") if getattr(d, "available", True)]
        next_key_q, next_label_q = missing[0] if missing else ("verify", "confirm booking details")
        has_started_booking = bool(
            (state.patient_name or state.patient_age or state.consultation_reason or state.phone_number or state.doctor_name)
            and not _DEFER_OR_NO_BOOKING_RE.search(cur)
        )
        state.next_action = (
            f"Caller said: {cur!r}. "
            f"Answer their EXACT question or comment directly, warmly, and naturally in 1-2 short spoken Tamil/Tanglish sentences. "
            f"Hospital facts: Rahul Multi Speciality Hospital, open {hosp_timing_raw}, 24x7 emergency, "
            f"{len(avail_docs)} specialist doctors available today. "
            + (
                f"Caller is mid-booking (next missing: {next_label_q}); after answering their question, gently ask if they want to continue."
                if has_started_booking
                else "Do NOT push for patient name/age/booking; just answer warmly and ask how else you can help."
            )
        )
        if _DEFER_OR_NO_BOOKING_RE.search(cur):
            state.fallback_reply = "சரிங்க, no problem! Appointment இப்போ வேண்டாம்னா பரவாயில்ல. வேற ஏதாவது details இல்ல doctor info தெரிஞ்சுக்கணுமா?"
        elif _OPEN_HOSPITAL_QUESTION_RE.search(cur):
            base_hosp_q = (
                render_state_template(templates, "General Inquiry")
                if templates.get("General Inquiry")
                else "சரிங்க, அத பத்தி exact details நம்ம hospital front desk-ல direct-ஆ confirm பண்ணிக்கலாம்."
            )
            if has_started_booking:
                base_hosp_q = re.sub(r"\s*வேற\s*ஏதாவது\s*help.*$", "", base_hosp_q).strip()
                state.fallback_reply = f"{base_hosp_q} {_build_resume_tail()}"
            else:
                state.fallback_reply = base_hosp_q
        else:
            state.fallback_reply = _render_out_of_scope_reply()
    elif not missing:
        state.state_name = "Verification"
        if state.already_verified and not got_any_new_slot:
            state.action_code = "CLARIFY_CONFIRMATION"
            state.next_action = "CLARIFY CONFIRMATION! Ask concisely if details are correct or need changes."
            state.fallback_reply = render_state_template(templates, "Clarify Confirmation")
        elif state.is_third_party:
            state.action_code = "VERIFY"
            subj = f"{patient_possessive} {state.patient_name}" if has_named_relation else f"பேஷன்ட் {state.patient_name}"
            state.next_action = f"State: Verification — VERIFY all 5 details for {subj} using a Verification template. {party_note}"
            state.fallback_reply = _pick_verify_reply()
        else:
            state.action_code = "VERIFY"
            state.next_action = "State: Verification — VERIFY all 5 details clearly using a Verification template."
            state.fallback_reply = _pick_verify_reply()
    elif is_audio_check:
        state.state_name = "Audio Check"
        state.action_code = "AUDIO_CHECK"
        if state.turn_number == 1:
            state.next_action = "AUDIO CHECK on Turn 1! Answer directly without long hospital intro."
            state.fallback_reply = render_state_template(templates, "Audio Check")
        else:
            next_key, next_label = missing[0]
            state.next_action = f"AUDIO CHECK! Say clear-ஆ கேக்குது, then ask ONLY for {next_label}."
            state.fallback_reply = f"ஆமாங்க, clear-ஆ கேக்குது! {_build_ask_fallback(next_key, state, templates=templates)}"
    elif state.turn_number == 1:
        direct_caller = bool(_DIRECT_HOSPITAL_INTENT_RE.search(cur) or _SYMPTOM_RE.search(cur) or got_any_new_slot)
        if direct_caller:
            state.hospital_introduced = True
            if not state.booking_for_known and len(missing) == 5:
                state.state_name = "Booking Query"
                state.action_code = "ASK_BOOKING_FOR"
                state.next_action = "Direct/regular caller — SKIP hospital intro! State: Booking Query — ask who the appointment is for."
                state.fallback_reply = random.choice(templates.get("Booking Query") or _DEFAULT_STATE_TEMPLATES["Booking Query"])
            else:
                state.state_name = "Collecting Info"
                state.action_code = "DIRECT_GREETING"
                next_key, next_label = missing[0]
                state.next_action = f"Direct/regular caller — SKIP hospital intro! State: Collecting Info — ask ONLY for {next_label}. {party_note}"
                if len(missing) == 5:
                    state.fallback_reply = _build_ask_fallback(next_key, state, templates=templates)
                else:
                    state.fallback_reply = _with_date_accepted(_build_ask_fallback(next_key, state, templates=templates))
        else:
            state.state_name = "Greeting"
            state.action_code = "BARE_GREETING"
            state.next_action = "Bare greeting on Turn 1 -> State: Greeting — pick one Greeting template."
            state.fallback_reply = random.choice(templates.get("Greeting") or _DEFAULT_STATE_TEMPLATES["Greeting"])
    elif (
        not already_collecting
        and not got_any_new_slot
        and not booking_for_updated_on_current
        and len(missing) == 5
        and not _AFFIRM_RE.match(cur)
        and not _BOOKING_PHRASE_RE.search(cur)
        and not _DIRECT_HOSPITAL_INTENT_RE.search(cur)
        and not _SYMPTOM_RE.search(cur)
        and not re.search(r"வணக்கம்|ஹலோ|ஹாய்|\b(?:hello|hi|hey)\b", cur, re.IGNORECASE)
    ):
        # Unrecognized random/off-topic remark when caller hasn't started booking -> OUT_OF_SCOPE deflection!
        state.hospital_introduced = True
        state.state_name = "OUT_OF_SCOPE"
        state.action_code = "OUT_OF_SCOPE"
        state.next_action = "OUT_OF_SCOPE! Politely refuse the off-topic remark, state you only assist with hospital appointment bookings, and propose discussing appointment booking."
        state.fallback_reply = _render_out_of_scope_reply()
    elif not state.booking_for_known and not already_collecting and len(missing) == 5:
        state.state_name = "Booking Query"
        state.action_code = "ASK_BOOKING_FOR"
        state.next_action = "State: Booking Query — pick one Booking Query template to ask if appointment is for caller or someone else."
        state.fallback_reply = random.choice(templates.get("Booking Query") or _DEFAULT_STATE_TEMPLATES["Booking Query"])
    elif caller_identity_corrected_current:
        state.state_name = "Collecting Info"
        next_key, next_label = missing[0]
        state.action_code = f"ASK_{next_key.upper()}"
        state.next_action = f"Apologize briefly for the mix-up, then ask ONLY for {next_label}. {party_note}"
        follow_ask = re.sub(
            r"^(?:சரிங்க|ஓகேங்க|OK-ங்க)[,\s]+",
            "",
            _build_ask_fallback(next_key, state, templates=templates).strip(),
            flags=re.IGNORECASE,
        )
        ack_party = "Sorry-ங்க, புரிஞ்சுது, உங்களுக்கு தான்." if not state.is_third_party else "Sorry-ங்க, புரிஞ்சுது."
        state.fallback_reply = f"{ack_party} {follow_ask}"
    elif asked_phone_prev and not state.phone_number and not (asked_name_prev and not state.patient_name) and not (got_any_new_slot and len(cur_digits) < 4):
        state.state_name = "Unclear Phone"
        state.action_code = "UNCLEAR_PHONE"
        if 1 <= len(cur_digits) < 10:
            state.next_action = f"PHONE UNCLEAR (only {len(cur_digits)} digits)! Politely ask for full 10-digit number slowly."
        else:
            state.next_action = "PHONE UNCLEAR! Politely ask for 10-digit phone number clearly."
        state.fallback_reply = render_state_template(templates, "Unclear Phone")
    elif not state.phone_number and missing and missing[0][0] == "phone" and len(cur_digits) >= 4:
        state.state_name = "Unclear Phone"
        state.action_code = "UNCLEAR_PHONE"
        state.next_action = f"PHONE UNCLEAR (only {len(cur_digits)} digits)! Politely ask for full 10-digit number slowly."
        state.fallback_reply = render_state_template(templates, "Unclear Phone")
    elif asked_age_prev and not state.patient_age and not got_any_new_slot and not (asked_name_prev and not state.patient_name):
        state.state_name = "Unclear Age"
        state.action_code = "UNCLEAR_AGE"
        state.next_action = f"AGE UNCLEAR! Politely ask to repeat age clearly. {party_note}"
        who_age = "அவங்க" if state.is_third_party else "உங்க"
        state.fallback_reply = render_state_template(templates, "Unclear Age", who_age=who_age)
    elif asked_reason_prev and not state.consultation_reason and not got_any_new_slot and not (asked_name_prev and not state.patient_name):
        state.state_name = "Unclear Health Issue"
        state.action_code = "UNCLEAR_ISSUE"
        state.next_action = f"ISSUE UNCLEAR! Politely ask what specific health issue to book for. {party_note}"
        state.fallback_reply = render_state_template(templates, "Unclear Health Issue")
    elif asked_date_prev and not state.appointment_date and not got_any_new_slot:
        state.state_name = "Unclear Date"
        state.action_code = "UNCLEAR_DATE"
        state.next_action = f"DATE UNCLEAR! Politely ask which date they want the appointment (today, tomorrow, or exact date). {party_note}"
        state.fallback_reply = render_state_template(templates, "Unclear Date")
    elif (
        asked_name_prev
        and not state.patient_name
        and not got_any_new_slot
        and not booking_for_updated_on_current
        and not _AFFIRM_RE.match(cur)
        and not _BOOKING_PHRASE_RE.search(cur)
    ):
        state.state_name = "Unclear Name"
        state.action_code = "UNCLEAR_NAME"
        state.next_action = f"NAME UNCLEAR! Politely ask to repeat patient name clearly. {party_note}"
        state.fallback_reply = render_state_template(templates, "Unclear Name")
    elif _FRUSTRATION_RE.search(cur):
        state.state_name = "Collecting Info"
        next_key, next_label = missing[0]
        state.action_code = f"ASK_{next_key.upper()}"
        state.next_action = f"Apologize gently and ask ONLY for {next_label}. {party_note}"
        state.fallback_reply = f"Sorry-ங்க, {_build_ask_fallback(next_key, state, templates=templates)}"
    else:
        state.state_name = "Collecting Info"
        next_key, next_label = missing[0]
        state.action_code = f"ASK_{next_key.upper()}"
        name_has_initial = bool(
            "patient_name" in extracted_on_current
            and state.patient_name
            and re.search(r"^[A-Z]\.\s", state.patient_name)
        )
        if len(missing) == 5:
            state.next_action = f"State: Collecting Info — pick a Collecting Info template to collect {next_label}. {party_note}"
            state.fallback_reply = _pick_collecting_template()
        elif next_key == "age" and name_has_initial:
            state.next_action = f"Confirm the initialed name ({state.patient_name} தானே?) and ask ONLY for {next_label}. {party_note}"
            state.fallback_reply = _build_ask_fallback(next_key, state, templates=templates, confirm_name=True)
        else:
            state.next_action = f"Ask ONLY for {next_label}. {party_note}"
            state.fallback_reply = _with_date_accepted(_build_ask_fallback(next_key, state, templates=templates))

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
_ASKING_REASON_RE = re.compile(r"(?:health\s*issue|ஹெல்த்\s*இஷ்யூ|பிரச்சனை|\bproblem\b|எதுக்கு\s*(?:checkup|doctor|டாக்டர்))", re.IGNORECASE)
_ASKING_DATE_RE = re.compile(r"(?:தேதி|டேட்|டேட்டுக்கு|என்னைக்கு|\bdate\b|எந்த\s*நாள்|எப்போ\s*(?:appointment|book|வரணும்))", re.IGNORECASE)
_ASKING_PHONE_RE = re.compile(r"(?:phone\s*number|contact\s*(?:phone\s*)?number|போன்\s*நம்பர்)\s*(?:சொல்றீங்களா|சொல்ல\s*முடியுமா|சொல்லுங்க)", re.IGNORECASE)
_ASKING_BOOKING_FOR_RE = re.compile(r"உங்களுக்கா|வேற\s*யாருக்கா|யாருக்கு", re.IGNORECASE)
_HOSPITAL_NAME_RE = re.compile(r"(?:rahul|ragul)\s*multi\s*speciality|ராகுல்\s*மல்டி", re.IGNORECASE)
# Reject accidental foreign-script leaks (e.g. Hindi/Devanagari 'बुखार', Telugu, Kannada, Malayalam, Arabic, CJK)
_FOREIGN_SCRIPT_RE = re.compile(r"[\u0400-\u06FF\u0900-\u0B7F\u0C00-\u0DFF\u3040-\u9FFF]")
_FALSE_PROGRESS_CLAIM_RE = re.compile(
    r"பண்ணிட்டு\s*இருக்கேன்|பண்றேன்|ஆயிடுச்சு|ஆகிடுச்சு|ஒரு\s*நிமிஷம்\s*இருங்க|கொஞ்சம்\s*(?:வெயிட்|wait)",
    re.IGNORECASE,
)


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
        has_date = True
        if state.appointment_date:
            spoken_dt = format_date_for_speech(state.appointment_date).lower()
            day_part = state.appointment_date.split("-")[-1].lstrip("0")
            has_date = (
                state.appointment_date in text
                or spoken_dt in text.lower()
                or bool(day_part and re.search(rf"(?<!\d){re.escape(day_part)}(?!\d)", text))
                or bool(re.search(r"இன்னைக்கு|இன்னிக்கி|நாளைக்கு|நாளை|today|tomorrow", text, re.IGNORECASE))
            )
        if not (has_phone and has_age and has_name and has_date):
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
    elif code == "ASK_DATE":
        if (
            _FALSE_PROGRESS_CLAIM_RE.search(text)
            or _ASKING_NAME_RE.search(text)
            or _ASKING_AGE_RE.search(text)
            or _ASKING_PHONE_RE.search(text)
            or not _ASKING_DATE_RE.search(text)
        ):
            return state.fallback_reply, "wrong_slot_expected_date"
    elif code == "ASK_PHONE":
        if _ASKING_NAME_RE.search(text) or _ASKING_AGE_RE.search(text) or _ASKING_REASON_RE.search(text) or not _ASKING_PHONE_RE.search(text):
            return state.fallback_reply, "wrong_slot_expected_phone"
    elif code in ("ASK_LOOKUP_PHONE", "UNCLEAR_LOOKUP_PHONE"):
        if _FALSE_PROGRESS_CLAIM_RE.search(text) or not _ASKING_PHONE_RE.search(text):
            return state.fallback_reply, "missed_lookup_phone"
    elif code == "ASK_RESCHEDULE_DATE":
        if _FALSE_PROGRESS_CLAIM_RE.search(text) or not _ASKING_DATE_RE.search(text) or not re.search(r"எந்த|எப்போ|என்னைக்கு|\?", text):
            return state.fallback_reply, "missed_reschedule_date"
    elif code == "CONFIRM_RESCHEDULE":
        if _FALSE_PROGRESS_CLAIM_RE.search(text) or not re.search(r"reschedule|ரீஷெட்யூல்|மாத்த|தேதி|டேட்|\bdate\b", text, re.IGNORECASE):
            return state.fallback_reply, "missed_confirm_reschedule"
        if state.new_appointment_date:
            spoken_new = format_date_for_speech(state.new_appointment_date).lower()
            day_part = state.new_appointment_date.split("-")[-1].lstrip("0")
            if (
                spoken_new not in text.lower()
                and not (day_part and re.search(rf"(?<!\d){re.escape(day_part)}(?!\d)", text))
                and not re.search(r"இன்னைக்கு|இன்னிக்கி|today", text, re.IGNORECASE)
            ):
                return state.fallback_reply, "confirm_reschedule_missing_new_date"
    elif code == "CONFIRM_CANCEL":
        if _FALSE_PROGRESS_CLAIM_RE.search(text) or not re.search(r"cancel|கேன்சல்|ரத்து", text, re.IGNORECASE):
            return state.fallback_reply, "missed_confirm_cancel"
    elif code == "APPOINTMENT_NOT_FOUND":
        if not re.search(r"இல்ல|not\s*found|இல்லை|கிடைக்கல|புது|book|புக்", text, re.IGNORECASE):
            return state.fallback_reply, "missed_not_found_offer_booking"
    elif code in ("INVALID_DATE_PAST", "INVALID_DATE_TOO_FAR"):
        if _FALSE_PROGRESS_CLAIM_RE.search(text) or not re.search(r"sorry|சாரி|மன்னி|முடியாது|ரெண்டு\s*நாள்|2\s*days|முடிஞ்சு|தேதி|டேட்|\bdate\b", text, re.IGNORECASE):
            return state.fallback_reply, "missed_invalid_date_explanation"
    elif code.startswith("UNCLEAR_"):
        if re.match(r"^(?:சரிங்க|ஓகேங்க|OK-ங்க)\b", text, re.IGNORECASE):
            return state.fallback_reply, "accepted_unclear_input"
        if not re.search(r"sorry|சாரி|மன்னி|clear|கிளியரா|தெளிவா|மெதுவா|slow|இன்னொரு", text, re.IGNORECASE):
            return state.fallback_reply, "unclear_missing_reask"
    elif code == "CLARIFY_CONFIRMATION":
        if state.phone_number and state.phone_number in re.sub(r"[\s\-]", "", text):
            return state.fallback_reply, "reread_full_verify_on_clarify"
    elif code in (
        "DOCTOR_DIRECTORY",
        "DOCTOR_INQUIRY",
        "MULTIPLE_DOCTORS",
        "DOCTOR_SELECTED",
        "DOCTOR_UNAVAILABLE",
        "SWITCH_DOCTOR",
        "NO_DOCTOR_AVAILABLE_TODAY",
    ):
        if not re.search(r"doctor|டாக்டர்|dr\.|specialist|department|available", text, re.IGNORECASE):
            return state.fallback_reply, "missing_doctor_info"
    elif code == "ALREADY_CONFIRMED":
        if _ASKING_NAME_RE.search(text) or _ASKING_AGE_RE.search(text) or _ASKING_PHONE_RE.search(text):
            return state.fallback_reply, "reasked_slot_after_confirm"

    return text, None
