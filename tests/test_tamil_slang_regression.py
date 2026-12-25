"""Exhaustive regression suite for colloquial Tamil/Tanglish slang understanding,
Parakeet STT artifact recovery, full multi-turn booking flows, and 100% TTS
pronunciation coverage across every template and doctor roster entry."""

from __future__ import annotations

import io
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.config import Settings
from app.services.conversation_memory import (
    _DEFAULT_STATE_TEMPLATES,
    build_hospital_memory_state,
    validate_reply_against_state,
)
from app.services.tamil_normalizer import convert_spoken_tamil_numbers_to_digits
from app.services.tts_service import _NINADA_EN_TO_TA, NinadaTTSService


def test_every_english_word_in_all_templates_and_doctors_is_curated_for_tts() -> None:
    """Guarantee ZERO template/prompt/doctor English words ever hit the crude fallback transliterator."""
    root = Settings().project_root
    texts = []

    sc = json.loads((root / "states_config.json").read_text(encoding="utf-8"))
    for pdata in sc.get("personas", {}).values():
        for sdata in pdata.get("states", {}).values():
            texts.extend(sdata.get("templates", []))
        for doc in pdata.get("doctors", []):
            texts.append(doc.get("name", ""))
            texts.append(doc.get("department", ""))

    for tlist in _DEFAULT_STATE_TEMPLATES.values():
        texts.extend(tlist)

    sp_path = root / "prompts" / "system_prompt.txt"
    if sp_path.is_file():
        for line in sp_path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(("*", "•", "-")):
                texts.append(line)

    missing = set()
    for t in texts:
        cleaned = re.sub(r"\{[a-z_]+\}", " ", t)
        for w in re.findall(r"\b[A-Za-z]{2,}\b", cleaned):
            wl = w.lower()
            if wl in ("dr", "mr", "mrs", "ms"):
                continue
            if wl not in _NINADA_EN_TO_TA:
                missing.add(wl)

    assert not missing, f"Uncurated English words found in templates/doctors: {sorted(missing)}"

    # Explicitly verify pronunciation of 'additional', 'existing', 'add', and suffix-fused forms
    tts = NinadaTTSService()
    dup_prompt = (
        "இந்த 7339182138 phone number-ல December 27 date-ல ஏற்கனவே patient சூர்யா-க்கு "
        "appointment book ஆயிருக்குங்க. அந்த existing appointment-அ update பண்ணலாமா, "
        "இல்ல additional-ஆ இன்னொரு appointment add பண்ணலாமா?"
    )
    norm = tts.normalize_clause(dup_prompt, lang="ta")
    assert "எக்ஸிஸ்டிங்" in norm
    assert "அடிஷனலா" in norm
    assert "ஆட்" in norm
    assert "அடிடிஒனல்" not in norm
    assert "எக்சிச்ட்இங்" not in norm
    assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in norm)

    add_prog = tts.normalize_clause(
        "OK-ங்க, கொஞ்சம் wait பண்ணுங்க, இன்னொரு additional appointment book பண்றேன்.",
        lang="ta",
    )
    assert "அடிஷனல்" in add_prog
    assert "அடிடிஒனல்" not in add_prog


@pytest.mark.parametrize(
    ("utterance", "expected_name"),
    [
        (
            "ஆஹ் patient name வந்துட்டு சூர்யா ஆஹ் எனக்கு கொஞ்சம் stomach upset-ஆ இருக்கு. so அதனால வந்துட்டு நான் doctor-அ பாக்கணும், ஆஹ் age வந்து 28.",
            "சூர்யா",
        ),
        ("பேரு வந்துட்டு கார்த்திக்", "கார்த்திக்"),
        ("என் பேரு பாத்தீங்கன்னா ராகுல்", "ராகுல்"),
        ("அவங்க பேரு அதாவது பிரியா", "பிரியா"),
        ("patient name சொல்லப்போனா வினோத் குமார்", "வினோத் குமார்"),
        ("எம்பேரு ஆக்சுவலா அருண்", "அருண்"),
        ("ஹம் என் பேரு வந்துட்டு சூர்யா-னு சொல்லுங்க", "சூர்யா"),
        ("வந்துட்டு, என் பேரு S. கார்த்திகேயன்", "S. கார்த்திகேயன்"),
        ("my name is actually Divya", "Divya"),
        ("அவங்களோட பேரு என்னன்னா லட்சுமி, age வந்துட்டு 62", "லட்சுமி"),
        ("பேரு ரமேஷ், கொஞ்சம் காய்ச்சல் இருக்கு", "ரமேஷ்"),
        ("பேரு சரவணன், எனக்கு stomach upset", "சரவணன்"),
        ("எங்க அம்மாவுக்கு book பண்ணணும், அவங்க பேரு வந்துட்டு V. பானு", "V. பானு"),
    ],
)
def test_colloquial_tamil_slang_name_extraction_never_includes_fillers(
    utterance: str,
    expected_name: str,
) -> None:
    st = build_hospital_memory_state(
        [{"role": "assistant", "content": "Patient name, age அப்புறம் என்ன health issue-க்காக வர்றீங்கன்னு சொல்ல முடியுமா?"}],
        utterance,
        reference_date=date(2026, 12, 25),
    )
    assert st.patient_name == expected_name, f"Got {st.patient_name!r} for {utterance!r}"


@pytest.mark.parametrize(
    ("bare_reply", "expected_name"),
    [
        ("வந்துட்டு சூர்யா", "சூர்யா"),
        ("ஆஹ், பிரியா தான்", "பிரியா"),
        ("பாத்தீங்கன்னா தினேஷ்", "தினேஷ்"),
        ("ஹம் அருண் குமார்", "அருண் குமார்"),
        ("actually Karthik", "Karthik"),
    ],
)
def test_bare_name_reply_strips_tamil_slang_fillers(bare_reply: str, expected_name: str) -> None:
    st = build_hospital_memory_state(
        [{"role": "assistant", "content": "சரிங்க, கண்டிப்பா book பண்ணிடலாம். உங்க name என்னங்க?"}],
        bare_reply,
        reference_date=date(2026, 12, 25),
    )
    assert st.patient_name == expected_name


@pytest.mark.parametrize(
    ("utterance", "expected_date", "expected_action_prefix"),
    [
        ("இன்னிக்கி book பண்ணணும்", "2026-12-25", "ASK_"),
        ("இன்னகி கிடைக்குமா", "2026-12-25", "ASK_"),
        ("நாளைக்கி வேணும்", "2026-12-26", "ASK_"),
        ("நாளானைக்கு appointment கிடைக்குமா", "2026-12-27", "ASK_"),
        ("நாளன்னிக்கு book பண்ணணும்", "2026-12-27", "ASK_"),
        ("நாளை மறுநாள்", "2026-12-27", "ASK_"),
        ("ஆஹ் december 20 seventh அன்னைக்கு account கிடைக்குமா?", "2026-12-27", "ASK_"),
        ("december 20 sixth வேணும்", "2026-12-26", "ASK_"),
        ("இருபத்தி ஏழாம் தேதி", "2026-12-27", "ASK_"),
        ("ஆஹ், எனக்கு வந்து 5 நாள் கழிச்சு கிடைக்குமா?", None, "INVALID_DATE_TOO_FAR"),
        ("அடுத்த வாரம் கிடைக்குமா?", None, "INVALID_DATE_TOO_FAR"),
        ("நேத்திக்கி date", None, "INVALID_DATE_PAST"),
    ],
)
def test_colloquial_tamil_slang_dates_and_stt_split_ordinals(
    utterance: str,
    expected_date: str | None,
    expected_action_prefix: str,
) -> None:
    prior = {
        "intent": "book",
        "booking_for": "self",
        "booking_for_known": True,
        "patient_name": "சூர்யா",
        "patient_age": "28",
        "health_issue": "stomach upset",
        "hospital_introduced": True,
    }
    st = build_hospital_memory_state(
        [],
        utterance,
        prior_booking=prior,
        prior_last_assistant="சரிங்க, எந்த date-க்கு appointment book பண்ணணும்?",
        reference_date=date(2026, 12, 25),
    )
    assert st.appointment_date == expected_date
    assert st.action_code.startswith(expected_action_prefix)


def test_stt_phone_homophones_and_tamil_slang_numbers() -> None:
    # Exact Parakeet STT failure from ws-270b7742451a Turn 6: "733918 to 138"
    assert "7339182138" in convert_spoken_tamil_numbers_to_digits("733918 to 138")
    assert "9876543210" in convert_spoken_tamil_numbers_to_digits("98765 for 3210")
    assert "9876543210" in convert_spoken_tamil_numbers_to_digits("9 ate 76543210")
    assert "7010623482" in convert_spoken_tamil_numbers_to_digits(
        "எழுபது பத்து அறுவத்தி ரெண்டு மூணு நானூத்தி எண்பத்தி ரெண்டு"
    )
    assert "7739182138" in convert_spoken_tamil_numbers_to_digits(
        "டபுள் செவன் த்ரீ நைன் ஒன் எய்ட் டூ ஒன் த்ரீ எய்ட்"
    )
    # Must NOT mangle short time ranges like "8 to 9"
    assert convert_spoken_tamil_numbers_to_digits("8 to 9 open") == "8 to 9 open"


def test_full_replay_of_ws_270b7742451a_clean_end_to_end() -> None:
    """Replay the exact user conversation from ws-270b7742451a and assert every turn behaves naturally."""
    tts = NinadaTTSService()
    ref = date(2026, 12, 25)
    booking: dict = {}
    last_asst = ""

    # Turn 1
    st1 = build_hospital_memory_state([], "ஆமாங்க எனக்கு appointment புக் பண்ணணும்.", reference_date=ref)
    assert st1.booking_for == "self" and st1.booking_for_known is True
    booking, last_asst = st1.to_booking_dict(), st1.fallback_reply

    # Turn 2 (multi-slot with heavy Tamil fillers "ஆஹ்", "வந்துட்டு", "so அதனால வந்துட்டு")
    st2 = build_hospital_memory_state(
        [],
        "ஆஹ் patient name வந்துட்டு சூர்யா ஆஹ் எனக்கு கொஞ்சம் stomach upset-ஆ இருக்கு. so அதனால வந்துட்டு நான் doctor-அ பாக்கணும், ஆஹ் age வந்து 28.",
        prior_booking=booking,
        prior_last_assistant=last_asst,
        reference_date=ref,
    )
    assert st2.patient_name == "சூர்யா"
    assert st2.patient_age == "28"
    assert st2.consultation_reason == "stomach upset"
    assert st2.action_code == "ASK_DATE"
    booking, last_asst = st2.to_booking_dict(), st2.fallback_reply

    # Turn 3 ("5 நாள் கழிச்சு" -> politely rejected as >2 days)
    st3 = build_hospital_memory_state(
        [],
        "ஆஹ், எனக்கு வந்து 5 நாள் கழிச்சு கிடைக்குமா?",
        prior_booking=booking,
        prior_last_assistant=last_asst,
        reference_date=ref,
    )
    assert st3.action_code == "INVALID_DATE_TOO_FAR"
    assert st3.appointment_date is None
    booking, last_asst = st3.to_booking_dict(), st3.fallback_reply

    # Turn 4 ("december 20 seventh" -> cleanly accepted as 2026-12-27!)
    st4 = build_hospital_memory_state(
        [],
        "ஆஹ் december 20 seventh அன்னைக்கு account கிடைக்குமா?",
        prior_booking=booking,
        prior_last_assistant=last_asst,
        reference_date=ref,
    )
    assert st4.appointment_date == "2026-12-27"
    assert st4.action_code == "ASK_PHONE"
    booking, last_asst = st4.to_booking_dict(), st4.fallback_reply

    # Turn 5 ("733918 to 138" -> cleanly extracted as 7339182138 and jumps straight to VERIFY!)
    st5 = build_hospital_memory_state(
        [],
        "733918 to 138",
        prior_booking=booking,
        prior_last_assistant=last_asst,
        reference_date=ref,
    )
    assert st5.phone_number == "7339182138"
    assert st5.action_code == "VERIFY"
    assert "சூர்யா" in st5.fallback_reply
    assert "வந்துட்டு" not in st5.fallback_reply
    assert "28" in st5.fallback_reply
    assert "December 27" in st5.fallback_reply
    assert "stomach" not in st5.fallback_reply.lower()
    assert validate_reply_against_state(st5.fallback_reply, st5)[1] is None

    # Turn 6 (confirm)
    st6 = build_hospital_memory_state(
        [],
        "ஆ எல்லா details-உம் correct-ஆ இருக்கு, confirm பண்ணிக்கலாம்.",
        prior_booking={**st5.to_booking_dict(), "verified": True},
        prior_last_assistant=st5.fallback_reply,
        reference_date=ref,
    )
    assert st6.action_code == "CONFIRM"

    # Turn 7 (duplicate prompt -> additional)
    st7 = build_hospital_memory_state(
        [],
        "ஹம் additional-ஆ இந்த appointment add பண்ணு.",
        prior_booking={
            **st6.to_booking_dict(),
            "verified": True,
            "confirmed": False,
            "duplicate_appointment": {"appointment_id": "APT-OLD-1", "patient_name": "சூர்யா", "appointment_date": "2026-12-27"},
        },
        prior_last_assistant="அந்த existing appointment-அ update பண்ணலாமா, இல்ல additional-ஆ இன்னொரு appointment add பண்ணலாமா?",
        reference_date=ref,
    )
    assert st7.action_code == "EXECUTE_ADDITIONAL_BOOKING"
    assert st7.booking_mode == "additional"

    # Every single spoken reply across the entire conversation normalizes with ZERO Latin characters!
    for reply in (st1.fallback_reply, st2.fallback_reply, st3.fallback_reply, st4.fallback_reply, st5.fallback_reply, st6.booking_progress_reply, st7.booking_progress_reply, st7.fallback_reply):
        norm = tts.normalize_clause(reply, lang="ta")
        assert norm
        assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in norm), f"Latin leaked in {norm!r}"


def test_ninada_tts_synthesizes_duplicate_and_numeric_prompts_cleanly() -> None:
    tts = NinadaTTSService()
    sentences = [
        "இந்த 7339182138 phone number-ல December 27 date-ல ஏற்கனவே patient சூர்யா-க்கு appointment book ஆயிருக்குங்க. அந்த existing appointment-அ update பண்ணலாமா, இல்ல additional-ஆ இன்னொரு appointment add பண்ணலாமா?",
        "OK-ங்க, கொஞ்சம் wait பண்ணுங்க, இன்னொரு additional appointment book பண்றேன்.",
        "சரிங்க, உங்க name சூர்யா, age 28, December 27 date-ல appointment, phone number 7339182138. Details எல்லாம் correct-ஆ இருக்கா?",
    ]
    for s in sentences:
        res = tts.synthesize_wav(s)
        assert res.sample_rate == 24000
        assert res.duration_s > 1.5
        audio, sr = sf.read(io.BytesIO(res.wav_bytes), dtype="float32")
        rms = float(np.sqrt(np.mean(np.square(audio))))
        assert rms > 0.05, f"Audio too quiet (rms={rms}) for {s!r}"
