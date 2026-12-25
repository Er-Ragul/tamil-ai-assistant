"""Automated tests for local Gemma 4 E2B (gemma4:e2b) via llama.cpp."""

from __future__ import annotations

import asyncio
import pytest

from app.config.settings import Settings
from app.services.llm_service import LlamaCppLLMService, LLMServiceError
from tests.test_sentences import TAMIL_TEST_SENTENCES


@pytest.mark.asyncio
async def test_llm_rejects_non_local_cloud_endpoint() -> None:
    bad_cfg = Settings(llama_cpp_base_url="https://api.openai.com")
    with pytest.raises(LLMServiceError):
        LlamaCppLLMService(settings=bad_cfg)


@pytest.mark.asyncio
async def test_gemma4_e2b_tamil_and_tanglish_and_context() -> None:
    llm = LlamaCppLLMService()
    health = await llm.check_health()
    if not health["reachable"]:
        pytest.skip("Local llama-server is not running on 127.0.0.1:8080")

    assert health["model_available"], f"gemma4:e2b not loaded in llama-server: {health}"

    # 1. Tamil greeting
    r1 = await llm.generate(TAMIL_TEST_SENTENCES["greetings"][0], max_tokens=80)
    assert r1.text.strip()
    assert any("\u0B80" <= ch <= "\u0BFF" for ch in r1.text), f"Expected Tamil reply, got: {r1.text!r}"
    assert r1.first_token_ms > 0

    # 2. Tanglish understanding & Tamil reply with conversation history
    history = [
        {"role": "user", "content": TAMIL_TEST_SENTENCES["greetings"][0]},
        {"role": "assistant", "content": r1.text},
    ]
    r2 = await llm.generate(TAMIL_TEST_SENTENCES["tanglish"][1], history=history, max_tokens=80)
    assert r2.text.strip()
    assert any("\u0B80" <= ch <= "\u0BFF" for ch in r2.text)


@pytest.mark.asyncio
async def test_gemma4_e2b_supports_mid_stream_interruption() -> None:
    llm = LlamaCppLLMService()
    health = await llm.check_health()
    if not health["reachable"]:
        pytest.skip("Local llama-server is not running on 127.0.0.1:8080")

    cancel_event = asyncio.Event()
    deltas = 0
    done_ev = None

    async for ev in llm.stream_chat(
        "தமிழ் மொழியின் சிறப்பைப் பற்றி விரிவாக சொல்லுங்கள்.",
        max_tokens=150,
        cancel_event=cancel_event,
    ):
        if ev["type"] == "delta":
            deltas += 1
            if deltas >= 3:
                cancel_event.set()
        elif ev["type"] == "done":
            done_ev = ev

    assert deltas >= 3
    assert done_ev is not None
    assert done_ev["cancelled"] is True


def test_system_prompt_playbook_role_alternation_and_tamil_punctuation() -> None:
    from app.services.llm_service import normalize_tamil_punctuation

    llm = LlamaCppLLMService(settings=Settings(persona="RECEPTIONIST"))
    assert llm.prompt_manager.prompt_path.name == "system_prompt.txt"
    prompt_text = llm.prompt_manager.get_system_prompt(persona="RECEPTIONIST")
    assert "hospital booking receptionist" in prompt_text.lower() or "Rahul Multi Speciality Hospital" in prompt_text
    assert "BOOKING_JSON" in prompt_text
    assert "appointment" in prompt_text.lower()

    # Role alternation: leading assistant stripped, consecutive user turns merged, no duplicate final user turn
    messy_history = [
        {"role": "assistant", "content": "வணக்கம்."},
        {"role": "user", "content": "ஹலோ"},
        {"role": "user", "content": "அப்பாயிண்ட்மென்ட் வேணும்"},
        {"role": "assistant", "content": "பேரு என்னங்க?"},
        {"role": "user", "content": "ரவி"},
    ]
    msgs = llm.build_messages("ரவி", history=messy_history)
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "user"]
    assert "ஹலோ அப்பாயிண்ட்மென்ட் வேணும்" in msgs[1]["content"]
    assert msgs[-1]["content"].startswith("ரவி")
    assert "[BOOKING_JSON]" in msgs[-1]["content"]
    assert '"name":"ரவி"' in msgs[-1]["content"]
    assert '"age":"MISSING"' in msgs[-1]["content"]

    # Deterministic memory tracker retains all 5 slots across turns and advances to VERIFY -> CONFIRM
    from app.services.conversation_memory import build_hospital_memory_state

    full_hist = [
        {"role": "user", "content": "Hello, appointment for my mother"},
        {"role": "assistant", "content": "வணக்கம், ராகுல் மல்டி ஸ்பெஷாலிட்டி ஹாஸ்பிடல்ல இருந்து பேசுறேன். பேஷண்ட் பேரு என்னங்க?"},
        {"role": "user", "content": "லட்சுமி"},
        {"role": "assistant", "content": "சரிங்க லட்சுமி, வயசு எத்தனைங்க?"},
        {"role": "user", "content": "62"},
        {"role": "assistant", "content": "சரிங்க, என்ன பிரச்சனைக்காக டாக்டர பாக்கணும்?"},
        {"role": "user", "content": "மூட்டு வலி இருக்கு"},
        {"role": "assistant", "content": "சரிங்க, அவங்களுக்கு எந்த date-க்கு appointment book பண்ணணும்?"},
        {"role": "user", "content": "நாளைக்கு"},
        {"role": "assistant", "content": "சரிங்க, உங்க போன் நம்பர் சொல்ல முடியுமா?"},
    ]
    st_verify = build_hospital_memory_state(full_hist, "9940556677")
    assert st_verify.hospital_introduced is True
    assert st_verify.booking_for == "அம்மா"
    assert st_verify.is_third_party is True
    assert st_verify.patient_name == "லட்சுமி"
    assert st_verify.patient_age == "62"
    assert "joint pain" in (st_verify.consultation_reason or "")
    assert st_verify.appointment_date is not None
    assert st_verify.phone_number == "9940556677"
    assert st_verify.action_code == "VERIFY"
    assert "VERIFY" in st_verify.next_action
    assert "NOT THE PATIENT" in st_verify.next_action

    full_hist.extend([
        {"role": "user", "content": "9940556677"},
        {"role": "assistant", "content": "சரிங்க, செக் பண்ணிக்கலாம். பேரு லட்சுமி, வயசு 62, மூட்டு வலி, நாளைக்கு date-ல appointment, போன் நம்பர் 9940556677. இதெல்லாம் சரியா இருக்காங்க?"},
    ])
    st_confirm = build_hospital_memory_state(full_hist, "ஆமா சரி")
    assert st_confirm.already_verified is True
    assert st_confirm.user_confirmed is True
    assert st_confirm.patient_name == "லட்சுமி"  # Confirmation must NEVER overwrite patient name
    assert st_confirm.state_name == "Booking Appointment"
    assert st_confirm.booking_progress_reply
    assert "CONFIRM" in st_confirm.next_action

    # Regression: "அவங்க பேர் வந்து பானு", confirmation "ஆமா இதெல்லாம் சரிதான்", and STT typo "வைிற வலிக்குது"
    st_banu = build_hospital_memory_state(
        [{"role": "assistant", "content": "வணக்கம், பேஷண்ட் பேரு என்னங்க?"}],
        "அவங்க பேர் வந்து பானு",
    )
    assert st_banu.patient_name == "பானு"

    st_banu_confirm = build_hospital_memory_state(
        [
            {"role": "user", "content": "அவங்க பேர் வந்து பானு"},
            {"role": "user", "content": "52"},
            {"role": "user", "content": "காய்ச்சல்"},
            {"role": "user", "content": "7339182138"},
            {
                "role": "assistant",
                "content": "சரிங்க, ஒரு தடவை செக் பண்ணிக்கலாம். பேரு பானு, வயசு 52, பிரச்சனை காய்ச்சல், போன் நம்பர் 7339182138. இதெல்லாம் சரியா இருக்காங்க?",
            },
        ],
        "ஆமா இதெல்லாம் சரிதான்",
    )
    assert st_banu_confirm.patient_name == "பானு"
    assert st_banu_confirm.user_confirmed is True

    st_rahul = build_hospital_memory_state(
        [],
        "ஆஹ என் பேரு ராகுல் எனக்கு கொஞ்சம் வைிற வலிக்குது இன்னைக்கு டாக்டர் ந பாக்க முடியுமா",
    )
    assert st_rahul.patient_name == "ராகுல்"
    assert st_rahul.consultation_reason == "stomach pain"

    # Regression (lines 44-48):
    # 1. Post-confirmation audio check ("ஹலோ நான் பேசுறது கேக்குதா") must NOT re-trigger VERIFY
    full_hist.extend([
        {"role": "user", "content": "ஆ எல்லாமே சரியா இருக்கு"},
        {"role": "assistant", "content": "ரொம்ப நன்றிங்க, உங்க அப்பாயிண்ட்மென்ட் கன்பார்ம் ஆகிடுச்சு. நேரத்துக்கு வாங்க, உடம்பை பாத்துக்கோங்க."},
    ])
    st_post_confirm = build_hospital_memory_state(full_hist, "ஹலோ நான் பேசுறது கேக்குதா")
    assert st_post_confirm.already_confirmed is True
    assert "AUDIO CHECK" in st_post_confirm.next_action
    assert "VERIFY" not in st_post_confirm.next_action

    # 2. "அப்பாயிண்ட்மெண்ட்" must NEVER match "அப்பா" (father); "அண்ணனுக்கு" -> "அண்ணன்"; "ஆமாஹ்" must NOT become patient_name
    st_bro = build_hospital_memory_state(
        [{"role": "assistant", "content": "வணக்கம், ராகுல் மல்டி ஸ்பெஷாலிட்டி ஹாஸ்பிடல்ல இருந்து பேசுறேன். உங்களுக்கு அப்பாயிண்ட்மென்ட் புக் பண்ணணுமா, பேஷண்ட் பேரு என்னங்க?"}],
        "ஆமாஹ் எனக்கு ஒரு அப்பாயிண்ட்மெண்ட் புக் பண்ணோஹ் என்னோடைய அண்ணனுக்கு புக் பண்ணோ அக்டுஅல்ா",
    )
    assert st_bro.booking_for == "அண்ணன்"
    assert st_bro.patient_name is None
    assert "Name" in st_bro.next_action

    # 3. Explicit user correction ("பேஷண்ட் பேறு தப்பு" / "இல்ல படட் பேரு தப்பு அதை கொஞ்சம் மாத்தும்") clears wrong name & apologizes
    wrong_name_hist = [
        {"role": "user", "content": "என் பேரு ரமேஷ்"},
        {"role": "assistant", "content": "சரிங்க ரமேஷ், வயசு எத்தனைங்க?"},
    ]
    st_fix1 = build_hospital_memory_state(wrong_name_hist, "பேஷண்ட் பேறு தப்பு")
    assert st_fix1.patient_name is None
    assert "CORRECTION" in st_fix1.next_action and "Name" in st_fix1.next_action

    st_fix2 = build_hospital_memory_state(wrong_name_hist, "இல்ல படட் பேரு தப்பு அதை கொஞ்சம் மாத்தும்")
    assert st_fix2.patient_name is None
    assert "CORRECTION" in st_fix2.next_action and "Name" in st_fix2.next_action

    # 4. Inline correction supplying the right name immediately updates patient_name
    st_fix3 = build_hospital_memory_state(wrong_name_hist, "இல்ல பேரு தப்பு, பேரு கார்த்திக்")
    assert st_fix3.patient_name == "கார்த்திக்"
    assert "Age" in st_fix3.next_action

    # Tamil punctuation enforcement & Gemma 4 thought-channel stripping
    assert normalize_tamil_punctuation("வணக்கம் பேஷண்ட் பேரு என்னங்க") == "வணக்கம், பேஷண்ட் பேரு என்னங்க?"
    assert normalize_tamil_punctuation("சரிங்க உங்க அப்பாயிண்ட்மென்ட் கன்பார்ம் ஆகிடுச்சு") == "சரிங்க, உங்க அப்பாயிண்ட்மென்ட் கன்பார்ம் ஆகிடுச்சு."
    assert (
        normalize_tamil_punctuation("<|channel>thought\nreasoning\n<channel|>சரிங்க , போன் நம்பர் சொல்ல முடியுமா")
        == "சரிங்க, போன் நம்பர் சொல்ல முடியுமா?"
    )


def test_conversation_memory_log_regressions_guardian_regular_caller_clean_reason_and_clarity() -> None:
    from app.services.conversation_memory import build_hospital_memory_state

    # 1. Clean reason extraction — NEVER echo raw spoken fillers/clauses
    st_rheum = build_hospital_memory_state(
        [
            {"role": "user", "content": "என்னோட அம்மாக்கு ஒரு appointment book பண்ணனும்."},
            {"role": "assistant", "content": "வணக்கம்! உங்க அம்மாக்கு கண்டிப்பா book பண்ணிடலாம், அவங்க name என்னங்க?"},
            {"role": "user", "content": "ஆ, patient name வந்து பானு அவங்க என்னோட அம்மா."},
            {"role": "assistant", "content": "சரிங்க, patient பானு-க்கு age எத்தனைங்க?"},
            {"role": "user", "content": "56"},
            {"role": "assistant", "content": "ஓகேங்க, அவங்களுக்கு என்ன health issue-க்காக doctor-அ பாக்கணும்?"},
        ],
        "ஆஹ் actual-ஆ உங்களுக்கு romatoid problem இருக்கு. so அதனால doctor-அ பாக்கறதுக்கு ஒரு appointment book பண்ணனும்.",
    )
    assert st_rheum.booking_for == "அம்மா"
    assert st_rheum.is_third_party is True
    assert st_rheum.patient_name == "பானு"
    assert st_rheum.patient_age == "56"
    assert st_rheum.consultation_reason == "rheumatoid problem"
    assert "actual" not in st_rheum.consultation_reason.lower()
    assert "NOT THE PATIENT" in st_rheum.next_action

    # Multiple symptoms including colloquial STT spelling தளவளி -> headache
    st_fever = build_hospital_memory_state(
        [{"role": "assistant", "content": "இப்போ என்ன health issue-க்காக doctor-அ பாக்கணும்?"}],
        "fever-ஆ இருக்கு. and தளவளி இருக்கு.",
    )
    assert st_fever.consultation_reason == "fever, headache"

    # 2. Guardian / third-party booking via "patient name வந்து பானு" without naming relation
    st_third = build_hospital_memory_state(
        [{"role": "assistant", "content": "Patient name என்னங்க?"}],
        "patient name வந்து பானு",
    )
    assert st_third.patient_name == "பானு"
    assert st_third.is_third_party is True
    assert "NOT THE PATIENT" in st_third.next_action
    assert "someone else" not in st_third.next_action

    # 3. Direct / regular caller skips hospital intro on Turn 1; bare greeting still introduces once
    st_direct = build_hospital_memory_state([], "என்னோட அம்மாக்கு ஒரு appointment book பண்ணனும்.")
    assert st_direct.booking_for == "அம்மா"
    assert st_direct.is_third_party is True
    assert "SKIP hospital intro" in st_direct.next_action

    st_bare = build_hospital_memory_state([], "ஹலோ")
    assert "Bare greeting on Turn 1" in st_bare.next_action

    st_t1_audio = build_hospital_memory_state([], "ஹலோ நான் பேசுறது கேக்குதா?")
    assert "AUDIO CHECK on Turn 1" in st_t1_audio.next_action

    # 4. Unclear Name / Age / Phone triggers polite re-ask until clear
    st_bad_age = build_hospital_memory_state(
        [
            {"role": "user", "content": "என் பேரு ராகுல்"},
            {"role": "assistant", "content": "சரிங்க ராகுல், உங்க age எத்தனைங்க?"},
        ],
        "patient device is with the active.",
    )
    assert st_bad_age.patient_age is None
    assert "AGE UNCLEAR" in st_bad_age.next_action

    st_bad_phone = build_hospital_memory_state(
        [
            {"role": "user", "content": "ராகுல்"},
            {"role": "user", "content": "30 வயசு"},
            {"role": "user", "content": "fever"},
            {"role": "assistant", "content": "சரிங்க, உங்க 10-digit phone number சொல்ல முடியுமா?"},
        ],
        "701062",
    )
    assert st_bad_phone.phone_number is None
    assert "PHONE UNCLEAR" in st_bad_phone.next_action

    st_bad_name = build_hospital_memory_state(
        [{"role": "assistant", "content": "வணக்கம்! உங்க name என்னங்க?"}],
        "what is this noise here today",
    )
    assert st_bad_name.patient_name is None
    assert "NAME UNCLEAR" in st_bad_name.next_action

    # 5. Ambiguous post-verification reply triggers concise CLARIFY CONFIRMATION (not full re-read)
    verified_hist = [
        {"role": "user", "content": "என் பேரு ராகுல், 30 வயசு, fever, நாளைக்கு, 7010623482"},
        {
            "role": "assistant",
            "content": "சரிங்க, ஒரு தடவை confirm பண்ணிக்கலாம் — உங்க name ராகுல், age 30, fever-க்காக நாளைக்கு doctor-அ பாக்கணும், phone number 7010623482. எல்லாம் correct-ஆ இருக்காங்க?",
        },
    ]
    st_ambig = build_hospital_memory_state(verified_hist, "That's it again.")
    assert st_ambig.already_verified is True
    assert st_ambig.user_confirmed is False
    assert "CLARIFY CONFIRMATION" in st_ambig.next_action

    # 6. Post-confirmation thanks / follow-up must NEVER answer "clear-ஆ கேக்குது!" or re-verify
    confirmed_hist = verified_hist + [
        {"role": "user", "content": "ஆமா correct"},
        {"role": "assistant", "content": "ரொம்ப thanks-ங்க, உங்க appointment confirm ஆகிடுச்சு. Time-க்கு வாங்க, take care!"},
    ]
    st_thanks = build_hospital_memory_state(confirmed_hist, "super cool thanks.")
    assert st_thanks.already_confirmed is True
    assert "goodbye" in st_thanks.next_action.lower()
    assert "AUDIO CHECK" not in st_thanks.next_action
    assert "VERIFY" not in st_thanks.next_action

    st_followup = build_hospital_memory_state(confirmed_hist, "சரி ஓகே")
    assert st_followup.already_confirmed is True
    assert "ALREADY CONFIRMED" in st_followup.next_action
    assert "DO NOT say 'clear-ஆ கேக்குது'" in st_followup.next_action


def test_session_json_store_and_anti_repetition_guardrail(tmp_path) -> None:
    import json
    from app.services.conversation_memory import build_hospital_memory_state, validate_reply_against_state
    from app.services.session_store import SessionBookingStore

    # 1. All live-log extraction bugs from lines 78-109 fixed
    s1 = build_hospital_memory_state(
        [{"role": "assistant", "content": "அவங்க name என்னங்க?"}],
        "அவங்க name பாணு.",
    )
    assert s1.patient_name == "பாணு"

    s2 = build_hospital_memory_state(
        [{"role": "assistant", "content": "Patient name என்னங்க?"}],
        "Patient-ஓட name Banu.",
    )
    assert s2.patient_name == "Banu"

    s3 = build_hospital_memory_state(
        [{"role": "assistant", "content": "அவங்களுக்கு என்ன health issue-க்காக doctor-அ பாக்கணும்?"}],
        "problem இருக்கு. so அந்த doctor consult பண்ணும்.",
    )
    assert s3.consultation_reason is None
    assert s3.action_code == "UNCLEAR_ISSUE"

    s4 = build_hospital_memory_state(
        [{"role": "assistant", "content": "என்ன health issue?"}],
        "எனக்கு கொஞ்சம் செலவலிக்குது. நாங்க.",
    )
    assert s4.consultation_reason == "headache"

    s5 = build_hospital_memory_state(
        [{"role": "assistant", "content": "என்ன health issue?"}],
        "எனக்கு கொஞ்சம் தல வலிக்குது vomit sensation-ஆ இருக்கு. so அதனால doctor-அ பாக்கணும்.",
    )
    assert s5.consultation_reason == "headache, vomiting"

    s6 = build_hospital_memory_state(
        [{"role": "assistant", "content": "உங்களுக்கு appointment book பண்ணணுமா?"}],
        "ஆமா புக் பண்ணணும். ஆஹ் patient யாருன்னா என்னுடைய அம்மா அவங்களோட பேர பானு.",
    )
    assert s6.booking_for == "அம்மா"
    assert s6.patient_name == "பானு"

    s7 = build_hospital_memory_state([], "எம்பேறு ராகுல்")
    assert s7.patient_name == "ராகுல்"

    # Caller saying "பானு பேசல நான் உங்களோட பையன் பேசுறேன்." must NOT overwrite booking_for="அம்மா" or set health_issue!
    s8 = build_hospital_memory_state(
        [
            {"role": "user", "content": "என்னோட அம்மாக்கு book பண்ணனும், அவங்களோட பேர பானு"},
            {"role": "user", "content": "age 52"},
            {"role": "assistant", "content": "சரிங்க, பானு, இப்போ என்ன health issue-க்காக doctor-அ பாக்கணும்?"},
        ],
        "பானு பேசல நான் உங்களோட பையன் பேசுறேன்.",
    )
    assert s8.booking_for == "அம்மா"
    assert s8.patient_name == "பானு"
    assert s8.consultation_reason is None
    assert s8.action_code == "ASK_REASON"

    # 2. Persistent JSON session store preserves all fields even across truncated history
    store = SessionBookingStore(sessions_dir=tmp_path)
    sid = "peer-test-json"
    rec = store.load_session(sid, reset=True)
    turns = [
        ("hello, நான் என்னோட அம்மாக்கு doctor appointment book பண்ணும்.", "ta"),
        ("அவங்களோட பேர பானு.", "ta"),
        ("age 52", "ta"),
        ("அவங்களுக்கு romatoid problem இருக்கு.", "ta"),
        ("நாளைக்கு book பண்ணணும்.", "ta"),
        ("7010623482", "en"),
    ]
    last_state = None
    for idx, (u_txt, p_style) in enumerate(turns):
        # Pass empty sliced history after turn 2 to prove durable JSON retains Turn 1 ("அம்மா") & Turn 2 ("பானு")!
        rec = store.load_session(sid, reset=False)
        st = build_hospital_memory_state(
            [],
            u_txt,
            prior_booking=rec["booking"],
            prior_last_assistant=rec.get("last_assistant_text", ""),
        )
        store.save_user_turn(
            sid,
            user_text=u_txt,
            booking_updates=st.to_booking_dict(),
            extracted_fields=st.extracted_fields,
            action_code=st.action_code,
            phone_digit_style=p_style,
        )
        store.save_assistant_turn(
            sid,
            assistant_text=st.fallback_reply,
            action_code=st.action_code,
            hospital_introduced=(st.hospital_introduced or st.action_code in ("BARE_GREETING", "DIRECT_GREETING")),
            verified=(st.already_verified or st.action_code == "VERIFY"),
            confirmed=(st.already_confirmed or st.action_code == "CONFIRM"),
        )
        last_state = st

    assert last_state is not None
    assert last_state.action_code == "VERIFY"
    assert last_state.booking_for == "அம்மா"
    assert last_state.patient_name == "பானு"
    assert last_state.patient_age == "52"
    assert last_state.consultation_reason == "rheumatoid problem"
    assert last_state.phone_number == "7010623482"

    saved_path = store.session_file_path(sid)
    assert saved_path.is_file()
    saved_json = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved_json["booking"]["booking_for"] == "அம்மா"
    assert saved_json["booking"]["patient_name"] == "பானு"
    assert saved_json["booking"]["appointment_date"] is not None
    assert saved_json["booking"]["phone_digit_style"] == "en"
    assert len(saved_json["user_inputs"]) == 6

    # 3. Anti-hallucination & anti-repetition guardrail catches Gemma looping questions or mis-addressing guardian
    fixed_verify, reason1 = validate_reply_against_state(
        "சரிங்க, அவங்களுக்கு patient name என்னன்னு சொல்ல முடியுமா?",
        last_state,
    )
    assert reason1 == "verify_missing_collected_fields"
    assert "பானு" in fixed_verify and "52" in fixed_verify and "7010623482" in fixed_verify

    ok_verify, reason_ok = validate_reply_against_state(last_state.fallback_reply, last_state)
    assert reason_ok is None
    assert ok_verify == last_state.fallback_reply

    fixed_guardian, reason2 = validate_reply_against_state(
        "சரிங்க, பானு, இப்போ என்ன health issue-க்காக doctor-அ பாக்கணும்?",
        s8,
    )
    assert reason2 == "addressed_guardian_as_patient"
    assert "அவங்களுக்கு" in fixed_guardian

    # 4. peer-e120371b3f7a.json regressions: initialed names ('வீபானு' -> 'V. பானு', 'V.Banu' -> 'V. Banu'),
    #    name confirmation prompt, 'இரும்பல்'/'rumato'/'கைவளி', and Hindi/Devanagari leak guardrail
    st_vbanu = build_hospital_memory_state(
        [{"role": "assistant", "content": "சரிங்க, உங்க பேஷன்ட் பேரு என்னன்னு சொல்லுங்க?"}],
        "வீபானு",
    )
    assert st_vbanu.patient_name == "V. பானு"
    assert "V. பானு தானே?" in st_vbanu.fallback_reply

    assert build_hospital_memory_state([{"role": "assistant", "content": "Name?"}], "V.Banu").patient_name == "V. Banu"
    assert build_hospital_memory_state([{"role": "assistant", "content": "Name?"}], "VBanu").patient_name == "V. Banu"
    assert build_hospital_memory_state([{"role": "assistant", "content": "Name?"}], "எஸ்ராகுல்").patient_name == "S. ராகுல்"
    # Genuine Tamil names starting with வீ must NOT be split as 'V. ...'
    assert build_hospital_memory_state([{"role": "assistant", "content": "Name?"}], "வீரப்பன்").patient_name == "வீரப்பன்"
    assert build_hospital_memory_state([{"role": "assistant", "content": "Name?"}], "வீணா").patient_name == "வீணா"

    st_four_sym = build_hospital_memory_state(
        [{"role": "assistant", "content": "என்ன health issue?"}],
        "சளி இரும்பல் காய்ச்சல் தளவளி",
    )
    assert st_four_sym.consultation_reason == "fever, headache, cold, cough"

    st_rumato = build_hospital_memory_state(
        [{"role": "assistant", "content": "என்ன health issue?"}],
        "ஆஹ் அவங்களுக்கு rumato problem இருக்கு. இப்ப கொஞ்சம் கைவளி அதிகமா இருக்குன்னு சொல்றாங்க",
    )
    assert st_rumato.consultation_reason == "rheumatoid problem, hand pain"

    fixed_hindi, reason_hindi = validate_reply_against_state(
        "சரிங்க, உங்க பெயர் பானு, வயது 52, बुखार, போன் நம்பர் 7010623482.",
        last_state,
    )
    assert reason_hindi == "foreign_script_leak"
    assert "बुखार" not in fixed_hindi

    # 5. peer-1403f95c1900.json Turn 5: formal/syncopated Tamil phone + 'perfect-ஆ இருக்கு' confirmation + 'எரும்பலா'
    st_formal_ph = build_hospital_memory_state(
        [
            {"role": "user", "content": "என்னோட பேரு ராகுல், age 28, சளி புடிச்சிருக்கு, நாளைக்கு"},
            {"role": "assistant", "content": "சரிங்க, உங்க 10-digit phone number சொல்ல முடியுமா?"},
        ],
        "எஸ், ஆஹ், phone number வந்து எலுவது 10 அறுவத்ரெண்டு 3482.",
    )
    assert st_formal_ph.phone_number == "7010623482"
    assert st_formal_ph.action_code == "VERIFY"

    st_perf = build_hospital_memory_state(
        [
            {"role": "user", "content": "என் பேரு ராகுல், 28 வயசு, சளி, நாளைக்கு, 7010623482"},
            {
                "role": "assistant",
                "content": "சரிங்க, உங்க name ராகுல், age 28, cold-க்காக நாளைக்கு doctor-அ பாக்கணும், phone number 7010623482. எல்லாம் correct-ஆ இருக்கா?",
            },
        ],
        "ஹம், எல்லாமே perfect-ஆ இருக்கு.",
    )
    assert st_perf.user_confirmed is True
    assert st_perf.action_code == "CONFIRM"
    assert st_perf.state_name == "Booking Appointment"

    st_dry_cough = build_hospital_memory_state(
        [{"role": "assistant", "content": "என்ன health issue?"}],
        "ஆஹ் எனக்கு கொஞ்சம் சளி புடிச்சிருக்கு அப்புறம் வரட்டு எரும்பலா இருக்கு.",
    )
    assert st_dry_cough.consultation_reason == "cold, cough"

    st_thala_vazhi = build_hospital_memory_state(
        [{"role": "assistant", "content": "என்ன health issue?"}],
        "தள வழியா இருக்கு.",
    )
    assert st_thala_vazhi.consultation_reason == "headache"

    # Trunk '0' (11 digits) and country code '91' (12 digits) + overlapping formal Tamil phone all extract cleanly
    assert build_hospital_memory_state([], "07010623482").phone_number == "7010623482"
    assert build_hospital_memory_state([], "917010623482").phone_number == "7010623482"
    assert (
        build_hospital_memory_state([], "எழுவது பத்து அறுவத்ரெண்டு முப்பத்தி நாலு நானூத்தி எண்பத்தி ரெண்டு.").phone_number
        == "7010623482"
    )


def test_five_state_machine_templates_from_system_prompt() -> None:
    from app.services.conversation_memory import (
        build_hospital_memory_state,
        parse_state_templates,
        validate_reply_against_state,
    )

    llm = LlamaCppLLMService(settings=Settings(persona="RECEPTIONIST"))
    prompt_text = llm.prompt_manager.get_system_prompt(persona="RECEPTIONIST")
    tmpls = parse_state_templates(prompt_text, persona="RECEPTIONIST")

    assert len(tmpls["Greeting"]) == 2
    assert len(tmpls["Booking Query"]) == 2
    assert len(tmpls["Collecting Info"]) == 3
    assert len(tmpls["Verification"]) == 2
    assert len(tmpls["Booking Appointment"]) == 3
    assert len(tmpls["Confirmation"]) == 2

    # 1. State: Greeting
    st_greet = build_hospital_memory_state([], "hello", system_prompt_text=prompt_text)
    assert st_greet.state_name == "Greeting"
    assert st_greet.action_code == "BARE_GREETING"
    assert st_greet.fallback_reply in tmpls["Greeting"]

    # 2. State: Booking Query (caller wants appointment but hasn't said for whom yet)
    hist_q = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": tmpls["Greeting"][0]},
    ]
    st_bq = build_hospital_memory_state(hist_q, "ஆமா, appointment புக் பண்ணணும்.", system_prompt_text=prompt_text)
    assert st_bq.state_name == "Booking Query"
    assert st_bq.action_code == "ASK_BOOKING_FOR"
    assert st_bq.fallback_reply in tmpls["Booking Query"]
    assert validate_reply_against_state(tmpls["Booking Query"][0], st_bq)[1] is None
    assert validate_reply_against_state("உங்க age எத்தனைங்க?", st_bq)[1] == "missed_booking_query"

    # 3. State: Collecting Info (caller answers 'எனக்கு தான்' -> self, picks a Collecting Info template)
    hist_ci = hist_q + [
        {"role": "user", "content": "ஆமா, appointment புக் பண்ணணும்."},
        {"role": "assistant", "content": tmpls["Booking Query"][0]},
    ]
    st_ci = build_hospital_memory_state(hist_ci, "எனக்கு தான்.", system_prompt_text=prompt_text)
    assert st_ci.state_name == "Collecting Info"
    assert st_ci.booking_for == "self"
    assert st_ci.booking_for_known is True
    assert st_ci.fallback_reply in tmpls["Collecting Info"]
    for t in tmpls["Collecting Info"]:
        assert validate_reply_against_state(t, st_ci)[1] is None

    # Third-party Collecting Info must NOT pick "உங்க பேரு..."
    st_ci_mom = build_hospital_memory_state(hist_ci, "என்னோட அம்மாக்கு.", system_prompt_text=prompt_text)
    assert st_ci_mom.state_name == "Collecting Info"
    assert st_ci_mom.booking_for == "அம்மா"
    assert not st_ci_mom.fallback_reply.startswith("உங்க பேரு")

    # 4. State: Verification -> uses Verification template + all 5 slots cleanly
    hist_v = hist_ci + [
        {"role": "user", "content": "எனக்கு தான்."},
        {"role": "assistant", "content": tmpls["Collecting Info"][1]},
        {"role": "user", "content": "என் பேரு ராகுல், age 28, headache"},
        {"role": "assistant", "content": "சரிங்க, எந்த date-க்கு appointment book பண்ணணும்?"},
        {"role": "user", "content": "நாளைக்கு"},
        {"role": "assistant", "content": "சரிங்க, உங்க 10-digit phone number சொல்ல முடியுமா?"},
    ]
    st_v = build_hospital_memory_state(hist_v, "7010623482", system_prompt_text=prompt_text)
    assert st_v.state_name == "Verification"
    assert st_v.action_code == "VERIFY"
    assert st_v.appointment_date is not None
    assert "ராகுல்" in st_v.fallback_reply and "28" in st_v.fallback_reply and "7010623482" in st_v.fallback_reply
    assert validate_reply_against_state(st_v.fallback_reply, st_v)[1] is None

    # 5. State: Booking Appointment -> Confirmation
    hist_c = hist_v + [
        {"role": "user", "content": "7010623482"},
        {"role": "assistant", "content": st_v.fallback_reply},
    ]
    st_c = build_hospital_memory_state(hist_c, "ஆமா சரி", system_prompt_text=prompt_text)
    assert st_c.state_name == "Booking Appointment"
    assert st_c.action_code == "CONFIRM"
    assert st_c.booking_progress_reply in tmpls["Booking Appointment"]
    assert st_c.fallback_reply in tmpls["Confirmation"]
    for t in tmpls["Confirmation"]:
        assert validate_reply_against_state(t, st_c)[1] is None

    # After Confirmation template ('கன்ஃபார்ம் ஆயிடுச்சு'), already_confirmed must be True!
    hist_after = hist_c + [
        {"role": "user", "content": "ஆமா சரி"},
        {"role": "assistant", "content": tmpls["Confirmation"][0]},
    ]
    st_after = build_hospital_memory_state(hist_after, "சரி ஓகே", system_prompt_text=prompt_text)
    assert st_after.already_confirmed is True
    assert st_after.action_code == "ALREADY_CONFIRMED"


def test_llm_model_switching_presets_custom_hf_and_qwen_compatibility(tmp_path) -> None:
    """Verify `.env` LLM_MODEL switching between Qwen 3.5 2B (default), Gemma 4 E2B, and custom HF GGUF."""
    import asyncio
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from app.models.manager import ModelManager, _select_gguf_from_candidates
    from app.models.registry import normalize_llm_model_name, resolve_llm_model_spec
    from app.services.booking_tool_service import parse_gemma_tool_call
    from app.services.llm_service import normalize_tamil_punctuation

    # 1. Default model (without .env override) is Qwen 3.5 2B; aliases switch cleanly between Qwen and Gemma
    assert Settings(_env_file=None).llama_cpp_model == "qwen3.5:2b"
    assert Settings(llm_model="qwen").llama_cpp_model == "qwen3.5:2b"
    assert Settings(llm_model="qwen3.5:2b").llama_cpp_model == "qwen3.5:2b"
    assert Settings(llm_model="gemma").llama_cpp_model == "gemma4:e2b"
    assert Settings(llm_model="gemma4:e2b").llama_cpp_model == "gemma4:e2b"
    assert normalize_llm_model_name("unsloth/Qwen3.5-2B-GGUF:Q5_K_M") == "unsloth/Qwen3.5-2B-GGUF:Q5_K_M"

    q_alias, q_spec = resolve_llm_model_spec("qwen")
    assert q_alias == "qwen3.5:2b"
    assert q_spec.repo_id == "unsloth/Qwen3.5-2B-GGUF"
    assert q_spec.files[0].filename == "Qwen3.5-2B-Q4_K_M.gguf"

    g_alias, g_spec = resolve_llm_model_spec("gemma")
    assert g_alias == "gemma4:e2b"
    assert g_spec.repo_id == "ggml-org/gemma-4-E2B-it-GGUF"
    assert g_spec.files[0].filename == "gemma-4-E2B-it-Q4_0.gguf"

    c_alias, c_spec = resolve_llm_model_spec("unsloth/Qwen3.5-2B-GGUF:Qwen3.5-2B-Q5_K_M.gguf")
    assert c_alias == "unsloth/Qwen3.5-2B-GGUF:Qwen3.5-2B-Q5_K_M.gguf"
    assert c_spec.repo_id == "unsloth/Qwen3.5-2B-GGUF"
    assert c_spec.files[0].filename == "Qwen3.5-2B-Q5_K_M.gguf"

    # mmproj GGUFs must NEVER be selected as the main LLM model
    picked = _select_gguf_from_candidates(
        ["mmproj-BF16.gguf", "mmproj-F16.gguf", "Qwen3.5-2B-Q4_K_M.gguf", "Qwen3.5-2B-Q5_K_M.gguf"],
        quant_hint="Q5_K_M",
    )
    assert picked == "Qwen3.5-2B-Q5_K_M.gguf"

    # ModelManager respects explicit llm_model, caches in per-model dir, and ignores mmproj files
    cache_dir = tmp_path / "models_cache"
    qwen_dir = cache_dir / "Qwen3.5-2B-GGUF"
    qwen_dir.mkdir(parents=True)
    (qwen_dir / "mmproj-F16.gguf").write_bytes(b"mmproj")
    mgr_qwen = ModelManager(settings=Settings(model_cache_dir=str(cache_dir), llm_model="qwen"))
    assert mgr_qwen.verify_files("llm")[0] is False  # mmproj alone does NOT count!

    (qwen_dir / "Qwen3.5-2B-Q4_K_M.gguf").write_bytes(b"fake-qwen-gguf")
    assert mgr_qwen.verify_files("llm")[0] is True
    assert mgr_qwen.canonical_model_id("gemma_llm") == "llm"
    resolved = mgr_qwen.resolve_and_ensure_active_llm(download=False)
    assert resolved["alias"] == "qwen3.5:2b"
    assert resolved["gguf_path"].endswith("Qwen3.5-2B-Q4_K_M.gguf")

    # 2. Qwen <think>...</think> blocks are stripped before TTS
    cleaned = normalize_tamil_punctuation("<think>User asked for booking.</think> வணக்கம்! உங்களுக்கு appointment book பண்ணணுமா")
    assert "<think>" not in cleaned
    assert "User asked" not in cleaned
    assert cleaned == "வணக்கம்! உங்களுக்கு appointment book பண்ணணுமா?"

    # 3. Qwen <tool_call>...</tool_call> fallback is parsed cleanly
    fn_name, fn_args, src = parse_gemma_tool_call(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": '<tool_call>{"name": "check_appointment", "arguments": {"phone_number": "7010623482"}}</tool_call>',
                    }
                }
            ]
        }
    )
    assert fn_name == "check_appointment"
    assert fn_args == {"phone_number": "7010623482"}
    assert src == "qwen_tool_call"

    # 4. Health check dynamically matches Qwen 3.5 2B vs Gemma 4 E2B
    class MockHealthHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
            else:
                body = json.dumps({"data": [{"id": "qwen3.5:2b"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), MockHealthHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        llm_q = LlamaCppLLMService(settings=Settings(llama_cpp_base_url=f"http://127.0.0.1:{port}", llm_model="qwen"))
        h_q = asyncio.run(llm_q.check_health())
        assert h_q["reachable"] is True
        assert h_q["expected_model"] == "qwen3.5:2b"
        assert h_q["model_available"] is True

        llm_g = LlamaCppLLMService(settings=Settings(llama_cpp_base_url=f"http://127.0.0.1:{port}", llm_model="gemma"))
        h_g = asyncio.run(llm_g.check_health())
        assert h_g["reachable"] is True
        assert h_g["expected_model"] == "gemma4:e2b"
        assert h_g["model_available"] is False
    finally:
        srv.shutdown()
        srv.server_close()
