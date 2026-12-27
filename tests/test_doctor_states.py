"""Regression tests for the 19-doctor directory, multi-doctor consultation routing,
and conversation log bug fixes (ws-85ac68ed8fe2 & ws-d3312dbcb663)."""

from __future__ import annotations

from datetime import date

import pytest

from app.config.state_config import get_persona_states_registry
from app.services.booking_tool_service import build_verified_booking_payload
from app.services.conversation_memory import (
    build_hospital_memory_state,
    validate_reply_against_state,
)
from app.services.state_processor import NLPStateProcessor

EXPECTED_19_DOCTORS = {
    "Dr. Arun Prasath": "Internal Medicine / General Medicine",
    "Dr. Manjula S": "Obstetrics & Gynaecology",
    "Dr. Ananthasamy": "General Surgery",
    "Dr. Anantha Kumar": "Orthopedics",
    "Dr. Raghavendran": "Urology",
    "Dr. Suresh Kumar": "Oncology",
    "Dr. Sivabackiya C": "Psychiatry",
    "Dr. Bindu": "Pulmonology",
    "Dr. Karthikeyan": "Nephrology",
    "Dr. Rajesh Samuel Ajit George": "ENT (Otorhinolaryngology)",
    "Dr. Bharath G": "Cardiology",
    "Dr. N. Vishwanathan": "General / Heart Care",
    "Dr. Siddharthan": "Neurology & Neurosurgery",
    "Dr. S. Robert Wilson": "General Consultation",
    "Dr. Lakshmanan": "General Consultation",
    "Dr. Nagesh Chandra": "Neurosurgery & Spine Surgery",
    "Dr. Veerappan R": "Urology",
    "Dr. Subramanian": "Pulmonology",
    "Dr. Ajith Kumar": "Dermatology",
}


def test_all_19_doctors_loaded_and_individually_matchable() -> None:
    reg = get_persona_states_registry()
    doctors = reg.get_doctors("RECEPTIONIST")
    assert len(doctors) == 19

    by_name = {d.name: d.department for d in doctors}
    assert by_name == EXPECTED_19_DOCTORS

    for doc_name, dept in EXPECTED_19_DOCTORS.items():
        matched, depts, by_explicit = reg.match_doctors(f"{doc_name}-க்கு appointment book பண்ணணும்", persona="RECEPTIONIST")
        assert by_explicit is True, f"Failed explicit name match for {doc_name}"
        assert any(d.name == doc_name for d in matched), f"{doc_name} not in matched list"
        assert dept in depts


def test_doctor_directory_and_never_overwrites_patient_name_from_log_ws_85ac68ed8fe2() -> None:
    prior = {
        "intent": "book",
        "booking_for": "patient",
        "is_third_party": True,
        "booking_for_known": True,
        "patient_name": "சாறுப்ரியா",
        "patient_age": "30",
        "health_issue": "fever",
        "appointment_date": "2026-12-25",
        "phone_number": "9025797160",
        "hospital_introduced": True,
        "verified": True,
        "confirmed": False,
    }

    # Turn 20: asking what doctors are available while previously verified -> Doctor Directory, NOT CLARIFY_CONFIRMATION
    st1 = build_hospital_memory_state(
        [],
        "என்ன doctor-லாம் available-ஆ இருக்காங்க",
        prior_booking=prior,
        prior_last_assistant="சரிங்க, patient சாறுப்ரியா-க்கு details எல்லாம் correct-ஆ இருக்கா?",
        reference_date=date(2026, 12, 25),
    )
    assert st1.state_name == "Doctor Directory"
    assert st1.action_code == "DOCTOR_DIRECTORY"
    assert st1.patient_name == "சாறுப்ரியா"
    assert "Cardiology" in st1.fallback_reply
    assert "Gynaecology" in st1.fallback_reply

    # Turn 22: "எந்த doctor-அ பாக்கலாம் பேரு என்னன்னு சொல்லுங்க" -> must NOT overwrite patient_name with "என்ன"
    st2 = build_hospital_memory_state(
        [],
        "எந்த doctor-அ பாக்கலாம் பேரு என்னன்னு சொல்லுங்க",
        prior_booking=prior,
        prior_last_assistant=st1.fallback_reply,
        reference_date=date(2026, 12, 25),
    )
    assert st2.state_name == "Doctor Directory"
    assert st2.patient_name == "சாறுப்ரியா"


def test_multiple_doctors_cardiologist_and_gynaecologist_and_follow_up_booking() -> None:
    prior = {
        "intent": "book",
        "booking_for": "patient",
        "is_third_party": True,
        "booking_for_known": True,
        "patient_name": "சாறுப்ரியா",
        "patient_age": "30",
        "health_issue": "fever",
        "appointment_date": "2026-12-25",
        "phone_number": "9025797160",
        "hospital_introduced": True,
        "verified": True,
        "confirmed": False,
    }

    # Turn 24 from log: STT rendered gynaecologist as "gna college"
    st_multi = build_hospital_memory_state(
        [],
        "cardiologist doctor-அ பாக்கணும் அப்புறம் gna college-அ பாக்கணும்",
        prior_booking=prior,
        prior_last_assistant="சரிங்க, எந்த department doctor-அ பாக்கணும்னு சொல்றீங்களா?",
        reference_date=date(2026, 12, 25),
    )
    assert st_multi.state_name == "Multiple Doctors"
    assert st_multi.action_code == "MULTIPLE_DOCTORS"
    assert "Dr. Bharath G" in st_multi.fallback_reply
    assert "Dr. Manjula S" in st_multi.fallback_reply
    assert st_multi.doctor_name is not None
    assert "Dr. Bharath G" in st_multi.doctor_name
    assert "Dr. Manjula S" in st_multi.doctor_name
    assert st_multi.already_verified is False

    # Follow-up: caller confirms booking for both doctors
    st_both = build_hospital_memory_state(
        [],
        "ரெண்டு doctor-க்கும் சேர்த்து book பண்ணிடுங்க",
        prior_booking=st_multi.to_booking_dict(),
        prior_last_assistant=st_multi.fallback_reply,
        reference_date=date(2026, 12, 25),
    )
    assert st_both.action_code == "VERIFY"
    assert "Dr. Bharath G" in st_both.fallback_reply
    assert "Dr. Manjula S" in st_both.fallback_reply


def test_multiple_doctors_heart_and_hand_leg_pain_from_log_turn_28() -> None:
    # Turn 28 from ws-85ac68ed8fe2: STT heard "heart-க்கு" as "ஆட்டுக்கு" and "கை கால் வலி" as "கை கால் வழி"
    st = build_hospital_memory_state(
        [],
        "ஆட்டுக்கு சம்மந்தமானது கை கால் வழி அதுக்குச் சம்மந்தமான doctor-அ நான் பாக்கணும்",
        prior_booking={
            "intent": "book",
            "booking_for": "self",
            "booking_for_known": True,
            "patient_name": "சாறுப்ரியா",
            "patient_age": "30",
            "appointment_date": "2026-12-25",
            "phone_number": "9025797160",
            "hospital_introduced": True,
        },
        prior_last_assistant="என்ன health issue-க்காக doctor-அ பாக்கணும்?",
        reference_date=date(2026, 12, 25),
    )
    assert st.state_name == "Multiple Doctors"
    assert st.action_code == "MULTIPLE_DOCTORS"
    assert "Dr. Bharath G" in st.fallback_reply
    assert "Dr. Anantha Kumar" in st.fallback_reply


def test_private_symptom_gynaecologist_selection_does_not_force_symptom_disclosure() -> None:
    # Turn 30 from ws-85ac68ed8fe2: "gynacolist-அ நான் பாக்கணும். என்ன problem-லாம் சொல்ல முடியாது"
    prior = {
        "intent": "book",
        "booking_for": "patient",
        "is_third_party": True,
        "booking_for_known": True,
        "patient_name": "சாறுப்ரியா",
        "patient_age": "30",
        "health_issue": None,
        "appointment_date": "2026-12-25",
        "phone_number": "9025797160",
        "hospital_introduced": True,
    }
    st = build_hospital_memory_state(
        [],
        "gynacolist-அ நான் பாக்கணும். என்ன problem-லாம் சொல்ல முடியாது",
        prior_booking=prior,
        prior_last_assistant="என்ன health issue-க்காக doctor-அ பாக்கணும்?",
        reference_date=date(2026, 12, 25),
    )
    assert st.doctor_name == "Dr. Manjula S"
    assert st.department == "Obstetrics & Gynaecology"
    assert st.consultation_reason == "Obstetrics & Gynaecology consultation"
    assert st.action_code == "VERIFY"
    assert "Dr. Manjula S" in st.fallback_reply

    # Next turn confirmation immediately triggers CONFIRM
    st_confirm = build_hospital_memory_state(
        [],
        "ஆமா confirm பண்ணிடுங்க",
        prior_booking={**st.to_booking_dict(), "verified": True},
        prior_last_assistant=st.fallback_reply,
        reference_date=date(2026, 12, 25),
    )
    assert st_confirm.action_code == "CONFIRM"

    payload = build_verified_booking_payload(
        patient_name=st_confirm.patient_name or "",
        patient_age=st_confirm.patient_age or "",
        phone_number=st_confirm.phone_number or "",
        reason_for_consultation=st_confirm.consultation_reason or "",
        appointment_date=st_confirm.appointment_date or "",
        doctor_name=st_confirm.doctor_name,
        department=st_confirm.department,
        booking_for=st_confirm.booking_for,
        is_third_party=st_confirm.is_third_party,
    )
    assert payload["doctor_name"] == "Dr. Manjula S"
    assert payload["department"] == "Obstetrics & Gynaecology"


def test_single_specialty_two_doctors_triggers_doctor_inquiry_not_multiple() -> None:
    st = build_hospital_memory_state(
        [],
        "cardiologist doctor யாராச்சு இருக்காங்களா?",
        reference_date=date(2026, 12, 25),
    )
    assert st.state_name == "Doctor Inquiry"
    assert st.action_code == "DOCTOR_INQUIRY"
    assert "Dr. Bharath G" in st.fallback_reply
    assert "Dr. N. Vishwanathan" in st.fallback_reply

    # Caller chooses one specific doctor
    st_pick = build_hospital_memory_state(
        [],
        "Dr. Bharath-க்கு appointment book பண்ணுங்க",
        prior_booking=st.to_booking_dict(),
        prior_last_assistant=st.fallback_reply,
        reference_date=date(2026, 12, 25),
    )
    assert st_pick.doctor_name == "Dr. Bharath G"
    assert st_pick.department == "Cardiology"
    assert st_pick.action_code == "DOCTOR_SELECTED"
    assert "Dr. Bharath G" in st_pick.fallback_reply


def test_direct_doctor_selection_by_name_including_general_consultants() -> None:
    for query, expected_name in (
        ("Dr. S. Robert Wilson-க்கு appointment book பண்ணணும்", "Dr. S. Robert Wilson"),
        ("Dr. Lakshmanan-அ பாக்கணும்", "Dr. Lakshmanan"),
        ("Dr. Ajith Kumar skin doctor-க்கு book பண்ணணும்", "Dr. Ajith Kumar"),
    ):
        st = build_hospital_memory_state([], query, reference_date=date(2026, 12, 25))
        assert st.doctor_name == expected_name
        assert st.action_code == "DOCTOR_SELECTED"
        assert expected_name in st.fallback_reply
        checked, reason = validate_reply_against_state(st.fallback_reply, st)
        assert reason is None
        assert expected_name in checked


def test_healthy_shoot_stt_correction_clears_health_issue() -> None:
    prior = {
        "intent": "book",
        "booking_for": "patient",
        "is_third_party": True,
        "booking_for_known": True,
        "patient_name": "சாறுப்ரியா",
        "patient_age": "30",
        "health_issue": "fever",
        "appointment_date": "2026-12-25",
        "phone_number": "9025797160",
        "hospital_introduced": True,
        "verified": False,
        "confirmed": False,
    }
    st = build_hospital_memory_state(
        [],
        "healthy shoot",
        prior_booking=prior,
        prior_last_assistant="Sorry-ங்க, எந்த detail மாத்தணும்னு சொல்றீங்களா, name, age, health issue, date, இல்ல phone number-ஆ?",
        reference_date=date(2026, 12, 25),
    )
    assert st.action_code == "CORRECTION"
    assert st.consultation_reason is None
    assert "health issue" in st.fallback_reply


def test_multi_slot_name_and_health_issue_no_spillover_ws_d3312dbcb663() -> None:
    st = build_hospital_memory_state(
        [
            {"role": "assistant", "content": "Patient name, age அப்புறம் என்ன health issue-க்காக வர்றீங்கன்னு சொல்ல முடியுமா?"},
        ],
        "patient name வந்து சாருப்ரியா health issue வந்து அவங்களுக்கு menstruation problem",
        reference_date=date(2026, 12, 25),
    )
    assert st.patient_name == "சாருப்ரியா"
    assert st.consultation_reason is not None
    assert "சாருப்ரியா" not in st.consultation_reason
    assert "menstruation" in st.consultation_reason.lower()


def test_ordinary_symptoms_do_not_falsely_trigger_doctor_states() -> None:
    st_fever = build_hospital_memory_state(
        [{"role": "assistant", "content": "என்ன health issue-க்காக doctor-அ பாக்கணும்?"}],
        "எனக்கு காய்ச்சல் இருக்கு",
        reference_date=date(2026, 12, 25),
    )
    assert st_fever.action_code not in ("DOCTOR_DIRECTORY", "DOCTOR_INQUIRY", "MULTIPLE_DOCTORS", "DOCTOR_SELECTED")
    assert st_fever.consultation_reason == "fever"

    st_combo = build_hospital_memory_state(
        [{"role": "assistant", "content": "என்ன health issue-க்காக doctor-அ பாக்கணும்?"}],
        "fever and cough இருக்கு",
        reference_date=date(2026, 12, 25),
    )
    assert st_combo.action_code != "MULTIPLE_DOCTORS"


def test_nlp_state_processor_detects_doctor_directory_and_multiple_doctors() -> None:
    proc = NLPStateProcessor()
    c_dir = proc.process_turn("என்ன doctor-லாம் available-ஆ இருக்காங்க", persona="RECEPTIONIST")
    assert c_dir.detected_state == "Doctor Directory"
    assert c_dir.latency_ms < 25.0

    c_multi = proc.process_turn("ரெண்டு doctor-அ பாக்கணும்", persona="RECEPTIONIST")
    assert c_multi.detected_state == "Multiple Doctors"
    assert c_multi.latency_ms < 25.0


def test_verification_only_reads_mandatory_details_and_omits_booking_reason() -> None:
    st = build_hospital_memory_state(
        [
            {"role": "user", "content": "எனக்கு தான். என் பேரு ராகுல், age 28, fever இருக்கு, December 26 date-க்கு book பண்ணணும்."},
            {"role": "assistant", "content": "சரிங்க, உங்க 10 digit phone number சொல்ல முடியுமா?"},
        ],
        "9025797160",
        reference_date=date(2026, 12, 25),
    )
    assert st.action_code == "VERIFY"
    assert st.consultation_reason == "fever"
    # Mandatory details must be present
    assert "ராகுல்" in st.fallback_reply
    assert "28" in st.fallback_reply
    assert "December 26" in st.fallback_reply
    assert "9025797160" in st.fallback_reply
    # Reason / health issue must NOT be repeated back during verification
    assert "fever" not in st.fallback_reply.lower()
    assert "problem-க்காக" not in st.fallback_reply


@pytest.mark.asyncio
async def test_duplicate_same_phone_same_date_prompts_update_or_additional_and_updates_db() -> None:
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from app.config import Settings
    from app.services.llm_service import LlamaCppLLMService

    db_rows = [
        {
            "appointment_id": "APT-EXIST-001",
            "patient_name": "சாருப்ரியா",
            "patient_age": "30",
            "phone_number": "9025797160",
            "reason_for_consultation": "fever",
            "appointment_date": "2026-12-25",
            "status": "booked",
        }
    ]
    book_calls = []

    class MockN8N(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            if self.path.endswith("/check-appointment"):
                ph = str(body.get("phone_number") or "")
                dt = str(body.get("appointment_date") or "")
                match = next(
                    (
                        r for r in db_rows
                        if r["phone_number"] == ph and r["status"] != "cancelled" and (not dt or r["appointment_date"] == dt)
                    ),
                    None,
                )
                resp = (
                    {"ok": True, "found": True, "status": match["status"], "appointment": match}
                    if match
                    else {"ok": False, "found": False, "status": "not_found"}
                )
            elif self.path.endswith("/book-appointment"):
                book_calls.append(body)
                mode = str(body.get("booking_mode") or "create").lower()
                if mode == "update":
                    target = next((r for r in db_rows if r["appointment_id"] == body.get("existing_appointment_id")), db_rows[0])
                    target.update(
                        {
                            "patient_name": body["patient_name"],
                            "patient_age": str(body["patient_age"]),
                            "reason_for_consultation": body["reason_for_consultation"],
                            "status": "updated",
                        }
                    )
                    resp = {"ok": True, "status": "updated", "appointment_id": target["appointment_id"], **target}
                else:
                    new_doc = {
                        "appointment_id": f"APT-NEW-{len(db_rows) + 1}",
                        "patient_name": body["patient_name"],
                        "patient_age": str(body["patient_age"]),
                        "phone_number": body["phone_number"],
                        "reason_for_consultation": body["reason_for_consultation"],
                        "appointment_date": body["appointment_date"],
                        "booking_mode": mode,
                        "status": "booked",
                    }
                    db_rows.append(new_doc)
                    resp = {"ok": True, "status": "booked", **new_doc}
            else:
                resp = {"ok": False}

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), MockN8N)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        cfg = Settings(
            _env_file=None,
            persona="RECEPTIONIST",
            booking_api_url=f"http://127.0.0.1:{port}/webhook/book-appointment",
            check_appointment_api_url=f"http://127.0.0.1:{port}/webhook/check-appointment",
            tool_api_token="",
            tool_api_secret="",
        )
        llm = LlamaCppLLMService(settings=cfg)

        # 1. Caller confirms booking on SAME phone + SAME date -> AI detects duplicate and asks Update vs Additional
        prior_verified = {
            "intent": "book",
            "booking_for": "self",
            "booking_for_known": True,
            "patient_name": "கார்த்திக்",
            "patient_age": "32",
            "health_issue": "headache",
            "appointment_date": "2026-12-25",
            "phone_number": "9025797160",
            "hospital_introduced": True,
            "verified": True,
            "confirmed": False,
        }
        st_confirm = build_hospital_memory_state(
            [],
            "ஆமா confirm பண்ணிடுங்க",
            prior_booking=prior_verified,
            prior_last_assistant="Details எல்லாம் correct-ஆ இருக்கா?",
            reference_date=date(2026, 12, 25),
        )
        assert st_confirm.action_code == "CONFIRM"

        res_dup, msg_dup, upd_dup = await llm.run_appointment_tool_action(
            st_confirm,
            session_id="dup-test-1",
            user_text="ஆமா confirm பண்ணிடுங்க",
        )
        assert upd_dup["action_code_next"] == "RESOLVE_DUPLICATE_BOOKING"
        assert upd_dup["confirmed"] is False
        assert upd_dup["action_completed"] is False
        assert upd_dup["duplicate_appointment"]["appointment_id"] == "APT-EXIST-001"
        assert "update" in msg_dup.lower() and "additional" in msg_dup.lower()
        assert len(book_calls) == 0  # did NOT double-book!

        # 2a. Caller chooses UPDATE -> updates existing appointment in DB
        prior_dup = {**st_confirm.to_booking_dict(), **upd_dup}
        st_upd = build_hospital_memory_state(
            [],
            "existing appointment-அ update பண்ணிடுங்க",
            prior_booking=prior_dup,
            prior_last_assistant=msg_dup,
            reference_date=date(2026, 12, 25),
        )
        assert st_upd.action_code == "EXECUTE_UPDATE_BOOKING"
        res_upd, msg_upd, upd_done = await llm.run_appointment_tool_action(
            st_upd,
            session_id="dup-test-1",
            user_text="existing appointment-அ update பண்ணிடுங்க",
        )
        assert res_upd.ok is True
        assert upd_done["confirmed"] is True
        assert upd_done["action_completed"] is True
        assert "update" in msg_upd.lower()
        assert book_calls[-1]["booking_mode"] == "update"
        assert book_calls[-1]["existing_appointment_id"] == "APT-EXIST-001"
        assert len(db_rows) == 1
        assert db_rows[0]["patient_name"] == "கார்த்திக்"
        assert db_rows[0]["status"] == "updated"

        # 2b. Caller chooses ADDITIONAL -> adds a second appointment in DB
        st_add = build_hospital_memory_state(
            [],
            "இல்ல additional-ஆ இன்னொரு appointment add பண்ணிடுங்க",
            prior_booking=prior_dup,
            prior_last_assistant=msg_dup,
            reference_date=date(2026, 12, 25),
        )
        assert st_add.action_code == "EXECUTE_ADDITIONAL_BOOKING"
        res_add, msg_add, add_done = await llm.run_appointment_tool_action(
            st_add,
            session_id="dup-test-2",
            user_text="இல்ல additional-ஆ இன்னொரு appointment add பண்ணிடுங்க",
        )
        assert res_add.ok is True
        assert add_done["confirmed"] is True
        assert book_calls[-1]["booking_mode"] == "additional"
        assert len(db_rows) == 2

        # 2c. Caller declines -> aborts cleanly without modifying DB
        st_abort = build_hospital_memory_state(
            [],
            "வேண்டாம் அப்படியே இருக்கட்டும்",
            prior_booking=prior_dup,
            prior_last_assistant=msg_dup,
            reference_date=date(2026, 12, 25),
        )
        assert st_abort.action_code == "DUPLICATE_BOOKING_ABORTED"
        assert st_abort.duplicate_appointment is None
    finally:
        server.shutdown()
        server.server_close()


def test_doctor_availability_check_alternative_and_timing_confirmations(tmp_path) -> None:
    import json
    from unittest.mock import patch
    from app.config import Settings
    from app.config.state_config import PersonaStatesRegistry

    real_cfg = Settings().project_root / "states_config.json"
    cfg_data = json.loads(real_cfg.read_text(encoding="utf-8"))
    cfg_data["personas"]["RECEPTIONIST"]["hospital_timing"] = "8:00 AM - 9:00 PM"

    for d in cfg_data["personas"]["RECEPTIONIST"]["doctors"]:
        if d["name"] == "Dr. Bharath G":
            d["available"] = False
            d["available_timing"] = "10:00 AM - 2:00 PM"
        elif d["name"] == "Dr. N. Vishwanathan":
            d["available"] = True
            d["available_timing"] = "11:00 AM - 4:00 PM"
        elif d["name"] == "Dr. Ajith Kumar":
            d["available"] = False
            d["available_timing"] = "2:00 PM - 6:00 PM"
        elif d["name"] == "Dr. Manjula S":
            d["available"] = True
            d["available_timing"] = "10:30 AM - 1:30 PM"

    tmp_cfg = tmp_path / "states_config.json"
    tmp_cfg.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_reg = PersonaStatesRegistry(settings=Settings(_env_file=None, states_config_file=str(tmp_cfg)))

    with patch("app.config.state_config.get_persona_states_registry", return_value=tmp_reg):
        # 1. Unavailable doctor WITH available same-department alternative (Dr. Bharath G -> Dr. N. Vishwanathan)
        st_unav_alt = build_hospital_memory_state(
            [],
            "Dr. Bharath-க்கு appointment book பண்ணணும்",
            reference_date=date(2026, 12, 26),
        )
        assert st_unav_alt.action_code == "DOCTOR_UNAVAILABLE"
        assert st_unav_alt.doctor_name is None
        assert "Dr. Bharath G" in st_unav_alt.fallback_reply
        assert "Dr. N. Vishwanathan" in st_unav_alt.fallback_reply
        assert "11 AM-ல இருந்து 4 PM" in st_unav_alt.fallback_reply
        assert st_unav_alt.suggested_alternative_doctor is not None

        # Caller accepts suggested alternative -> selects Dr. N. Vishwanathan with timing!
        st_accept_alt = build_hospital_memory_state(
            [],
            "ஆமா அவங்களுக்கு book பண்ணிடுங்க",
            prior_booking=st_unav_alt.to_booking_dict(),
            prior_last_assistant=st_unav_alt.fallback_reply,
            reference_date=date(2026, 12, 26),
        )
        assert st_accept_alt.doctor_name == "Dr. N. Vishwanathan"
        assert st_accept_alt.doctor_timing == "11:00 AM - 4:00 PM"
        assert "11 AM-ல இருந்து 4 PM" in st_accept_alt.fallback_reply

        # 2. Unavailable doctor with NO backup in Dermatology (Dr. Ajith Kumar)
        st_unav_none = build_hospital_memory_state(
            [],
            "Dr. Ajith Kumar-அ பாக்கணும்",
            reference_date=date(2026, 12, 26),
        )
        assert st_unav_none.action_code == "DOCTOR_UNAVAILABLE"
        assert st_unav_none.doctor_name is None
        assert "Dr. Ajith Kumar" in st_unav_none.fallback_reply
        assert "available-ஆ இல்ல" in st_unav_none.fallback_reply

        # 3. Specific available doctor confirmation uses doctor's available timing (Dr. Manjula S -> 10:30 AM - 1:30 PM)
        st_doc_confirm = build_hospital_memory_state(
            [],
            "ஆமா confirm பண்ணிடுங்க",
            prior_booking={
                "intent": "book",
                "booking_for": "self",
                "booking_for_known": True,
                "patient_name": "சாருப்ரியா",
                "patient_age": "30",
                "health_issue": "Obstetrics & Gynaecology consultation",
                "doctor_name": "Dr. Manjula S",
                "department": "Obstetrics & Gynaecology",
                "doctor_timing": "10:30 AM - 1:30 PM",
                "appointment_date": "2026-12-26",
                "phone_number": "9025797160",
                "hospital_introduced": True,
                "verified": True,
                "confirmed": False,
            },
            prior_last_assistant="Details எல்லாம் correct-ஆ இருக்கா?",
            reference_date=date(2026, 12, 26),
        )
        assert st_doc_confirm.action_code == "CONFIRM"
        assert "Dr. Manjula S" in st_doc_confirm.fallback_reply
        assert "10:30 AM-ல இருந்து 1:30 PM" in st_doc_confirm.fallback_reply

        # 4. General appointment confirmation (no specific doctor) requests visiting between hospital timing (8 AM - 9 PM)
        st_gen_confirm = build_hospital_memory_state(
            [],
            "ஆமா confirm பண்ணிடுங்க",
            prior_booking={
                "intent": "book",
                "booking_for": "self",
                "booking_for_known": True,
                "patient_name": "ராகுல்",
                "patient_age": "28",
                "health_issue": "fever",
                "appointment_date": "2026-12-26",
                "phone_number": "7010623482",
                "hospital_introduced": True,
                "verified": True,
                "confirmed": False,
            },
            prior_last_assistant="Details எல்லாம் correct-ஆ இருக்கா?",
            reference_date=date(2026, 12, 26),
        )
        assert st_gen_confirm.action_code == "CONFIRM"
        assert "8 AM-ல இருந்து 9 PM" in st_gen_confirm.fallback_reply
        assert "hospital" in st_gen_confirm.fallback_reply.lower()


def test_replay_ws_324edc3fc29c_doctor_availability_and_general_medicine_timing(tmp_path) -> None:
    """Exact replay of logs/sessions/ws-324edc3fc29c.json + unavailable doctor check."""
    import json
    from unittest.mock import patch
    from app.config import Settings
    from app.config.state_config import PersonaStatesRegistry

    # Turn 1: Caller asks for today's doctors availability timing (with STT 'எம்பெரர்' for 'எம்பேரு')
    st1 = build_hospital_memory_state(
        [],
        "ஆஹ் எம்பெரர் ராகுல் ஆஹ் இன்னைக்கு doctors availability timing பத்தி நான் தெரிஞ்சுக்கலாமா?",
        reference_date=date(2026, 12, 26),
    )
    assert st1.action_code == "DOCTOR_DIRECTORY"
    assert st1.patient_name == "ராகுல்"
    assert "ஜெனரல்" in st1.fallback_reply or "General Medicine" in st1.fallback_reply
    assert "8 AM" not in st1.fallback_reply  # Must NOT mistakenly reply with Hospital Timings

    # Turn 2: Caller asks for General Medicine doctor's timing (must NOT trigger Medicine Query!)
    st2 = build_hospital_memory_state(
        [],
        "okay, இப்போ general medicine doctor-ஓட timing.",
        prior_booking=st1.to_booking_dict(),
        prior_last_assistant=st1.fallback_reply,
        reference_date=date(2026, 12, 26),
    )
    assert st2.action_code == "DOCTOR_INQUIRY"
    assert "Dr. Arun Prasath" in st2.fallback_reply
    assert "suggest" not in st2.fallback_reply.lower()
    assert "AM" in st2.fallback_reply and "PM" in st2.fallback_reply

    # Turn 3: Caller explicitly asks General Medicine doctor's availability today
    st3 = build_hospital_memory_state(
        [],
        "இல்ல actual-ஆ எனக்கு general medicine பாக்குற doctor-ஓட availability பத்தி தெரிஞ்சுக்கணும். இன்னைக்கு doctor இருக்காங்களா?",
        prior_booking=st2.to_booking_dict(),
        prior_last_assistant=st2.fallback_reply,
        reference_date=date(2026, 12, 26),
    )
    assert st3.action_code == "DOCTOR_INQUIRY"
    assert "Dr. Arun Prasath" in st3.fallback_reply
    assert "suggest" not in st3.fallback_reply.lower()

    # Same Turn 3 when Dr. Arun Prasath is marked unavailable in Ledger -> DOCTOR_UNAVAILABLE!
    real_cfg = Settings().project_root / "states_config.json"
    cfg_data = json.loads(real_cfg.read_text(encoding="utf-8"))
    for d in cfg_data["personas"]["RECEPTIONIST"]["doctors"]:
        if d["name"] == "Dr. Arun Prasath":
            d["available"] = False
    tmp_cfg = tmp_path / "states_config.json"
    tmp_cfg.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_reg = PersonaStatesRegistry(settings=Settings(_env_file=None, states_config_file=str(tmp_cfg)))

    with patch("app.config.state_config.get_persona_states_registry", return_value=tmp_reg):
        st3_unav = build_hospital_memory_state(
            [],
            "இல்ல actual-ஆ எனக்கு general medicine பாக்குற doctor-ஓட availability பத்தி தெரிஞ்சுக்கணும். இன்னைக்கு doctor இருக்காங்களா?",
            reference_date=date(2026, 12, 26),
        )
        assert st3_unav.action_code == "DOCTOR_UNAVAILABLE"
        assert "General Medicine" in st3_unav.fallback_reply
        assert "available-ஆ இல்ல" in st3_unav.fallback_reply


def test_replay_ws_0e453774d368_common_cold_fever_symptoms_do_not_trigger_multiple_doctors() -> None:
    """Exact replay of ws-0e453774d368 Turn 4: 'fever + மூக்கு அடைச்சிருக்கு + doctor-அ பாக்கலான்னுட்டு' must stay normal booking."""
    st = build_hospital_memory_state(
        [],
        "ஆஹ் எனக்கு கொஞ்சம் fever-ஆ இருக்கு. மூக்கு அடைச்சிருக்கு. so அதனால வந்து doctor-அ பாக்கலான்னுட்டு.",
        prior_booking={
            "intent": "book",
            "booking_for": "self",
            "booking_for_known": True,
            "patient_name": "ராகுல்",
            "patient_age": "30",
            "hospital_introduced": True,
        },
        prior_last_assistant="என்ன health issue-க்காக doctor-அ பாக்கணும்?",
        reference_date=date(2026, 12, 26),
    )
    assert st.action_code != "MULTIPLE_DOCTORS"
    assert st.action_code == "ASK_DATE"
    assert st.consultation_reason is not None


def test_replay_ws_039037f60a40_no_doctor_loop_and_no_false_age_from_clock() -> None:
    """Exact replay of logs/sessions/ws-039037f60a40.json (7:47 PM – 7:49 PM).

    Verifies:
      1. Clock-time question ('5 pm-னா இப்போ time already 8 ஆக போகுது. இப்ப doctor இருக்காங்களா?')
         does NOT falsely extract patient_age='5' or misread '5 pm' as a requested slot.
      2. Asking for another doctor ('வேற ஏதாச்சும் doctor அவல்பா இருக்காங்களா? fever-க்கு',
         'வேற doctor-அ பாக்கலாம்', 'அருண் பிரசாத் வேண்டாம், ஆனா இன்னைக்கு appointment வேணும்')
         NEVER loops back into Dr. Arun Prasath.
      3. When no doctors remain open today at 7:48 PM, AI honestly informs caller and suggests
         tomorrow's General Consultation alternatives (Dr. S. Robert Wilson, Dr. Lakshmanan).
      4. Accepting tomorrow's suggestion smoothly switches to Dr. S. Robert Wilson for tomorrow.
    """
    from datetime import datetime

    evening_748 = datetime(2026, 12, 27, 19, 48)
    proc = NLPStateProcessor()

    # NLP classifier directly identifies switch-doctor & negated-doctor requests
    for utt in (
        "வேற doctor-அ பாக்கலாம்.",
        "ஆஹ், வேற ஏதாச்சும் doctor அவல்பா இருக்காங்களா? எனக்கு fever-க்கு பாக்கணும்.",
        "okay எனக்கு வேற doctor-அ பாக்கலாம். அருண் பிரசாத் வேண்டாம், ஆனா இன்னைக்கு appointment வேணும்.",
    ):
        nlp_ctx = proc.process_turn(utt, persona="RECEPTIONIST")
        assert nlp_ctx.detected_state == "Switch Doctor", f"{utt!r} -> {nlp_ctx.detected_state}"
        assert nlp_ctx.decision == "switch_doctor"

    # Turn 3: Caller names Surya, fever, general doctor -> selects Dr. Arun Prasath & asks age
    st3 = build_hospital_memory_state(
        [],
        "appointment-தான் புக் பண்ணணும். என் பேரு வந்து சூர்யா so எனக்கு fever இருக்கு. அதனால நான் வந்து general doctor-அ பாக்கணும்.",
        prior_booking={"intent": "book", "booking_for": "self", "booking_for_known": True, "health_issue": "fever", "hospital_introduced": True},
        prior_last_assistant="சரிங்க, கண்டிப்பா book பண்ணிடலாம். உங்க name என்னங்க?",
        reference_time=evening_748,
    )
    assert st3.patient_name == "சூர்யா"
    assert st3.doctor_name == "Dr. Arun Prasath"
    assert st3.patient_age is None

    # Turn 4: Caller questions 5 PM closing time at ~8 PM ("5 pm-னா இப்போ time already 8 ஆக போகுது. இப்ப doctor இருக்காங்களா?")
    st4 = build_hospital_memory_state(
        [],
        "5 pm-னா இப்போ time already 8 ஆக போகுது. இப்ப doctor இருக்காங்களா?",
        prior_booking=st3.to_booking_dict(),
        prior_last_assistant=st3.fallback_reply,
        reference_time=evening_748,
    )
    assert st4.patient_age is None, f"Must NOT falsely extract age from '5 pm': got {st4.patient_age!r}"
    assert st4.action_code == "DOCTOR_TIMING_OVER_TODAY"
    assert "5 PM appointment timing-ல இல்ல" not in st4.fallback_reply
    assert "Dr. Arun Prasath" in st4.fallback_reply
    assert "December 28" in st4.fallback_reply

    # Turn 6: Caller asks for another available doctor for fever ("வேற ஏதாச்சும் doctor அவல்பா இருக்காங்களா? எனக்கு fever-க்கு பாக்கணும்.")
    st6 = build_hospital_memory_state(
        [],
        "ஆஹ், வேற ஏதாச்சும் doctor அவல்பா இருக்காங்களா? எனக்கு fever-க்கு பாக்கணும்.",
        prior_booking=st4.to_booking_dict(),
        prior_last_assistant=st4.fallback_reply,
        llm_decision=proc.process_turn(
            "ஆஹ், வேற ஏதாச்சும் doctor அவல்பா இருக்காங்களா? எனக்கு fever-க்கு பாக்கணும்.",
            persona="RECEPTIONIST",
        ).to_decision_dict(),
        reference_time=evening_748,
    )
    assert st6.doctor_name is None, f"Must NOT re-select Dr. Arun Prasath: got {st6.doctor_name!r}"
    assert "Dr. Arun Prasath" in st6.excluded_doctors
    assert st6.action_code == "NO_DOCTOR_AVAILABLE_TODAY"
    assert "Dr. Arun Prasath" not in st6.fallback_reply
    assert "December 28" in st6.fallback_reply
    assert "Dr. S. Robert Wilson" in st6.fallback_reply

    # Turn 8 & 9: Caller says "வேற doctor-அ பாக்கலாம்." then "இன்னிக்கு." -> NEVER loops back to Dr. Arun Prasath!
    st8 = build_hospital_memory_state(
        [],
        "வேற doctor-அ பாக்கலாம்.",
        prior_booking=st6.to_booking_dict(),
        prior_last_assistant=st6.fallback_reply,
        llm_decision=proc.process_turn("வேற doctor-அ பாக்கலாம்.", persona="RECEPTIONIST").to_decision_dict(),
        reference_time=evening_748,
    )
    assert st8.doctor_name is None
    assert "Dr. Arun Prasath" not in st8.fallback_reply

    st9 = build_hospital_memory_state(
        [],
        "இன்னிக்கு.",
        prior_booking=st8.to_booking_dict(),
        prior_last_assistant=st8.fallback_reply,
        reference_time=evening_748,
    )
    assert st9.doctor_name is None
    assert st9.action_code == "NO_DOCTOR_AVAILABLE_TODAY"
    assert "Dr. Arun Prasath" not in st9.fallback_reply

    # Turn 10: Caller explicitly negates Arun Prasath ("வேற doctor-அ பாக்கலாம். அருண் பிரசாத் வேண்டாம், ஆனா இன்னைக்கு appointment வேணும்.")
    st10 = build_hospital_memory_state(
        [],
        "okay எனக்கு வேற doctor-அ பாக்கலாம். அருண் பிரசாத் வேண்டாம், ஆனா இன்னைக்கு appointment வேணும்.",
        prior_booking=st9.to_booking_dict(),
        prior_last_assistant=st9.fallback_reply,
        llm_decision=proc.process_turn(
            "okay எனக்கு வேற doctor-அ பாக்கலாம். அருண் பிரசாத் வேண்டாம், ஆனா இன்னைக்கு appointment வேணும்.",
            persona="RECEPTIONIST",
        ).to_decision_dict(),
        reference_time=evening_748,
    )
    assert st10.doctor_name is None
    assert "Dr. Arun Prasath" in st10.excluded_doctors
    assert st10.action_code == "NO_DOCTOR_AVAILABLE_TODAY"
    assert "Dr. Arun Prasath" not in st10.fallback_reply

    # Turn 11: Caller agrees to book tomorrow with the suggested alternative doctor!
    st11 = build_hospital_memory_state(
        [],
        "சரி அவங்களுக்கு நாளைக்கு book பண்ணலாம்",
        prior_booking=st10.to_booking_dict(),
        prior_last_assistant=st10.fallback_reply,
        reference_time=evening_748,
    )
    assert st11.doctor_name == "Dr. S. Robert Wilson"
    assert st11.appointment_date == "2026-12-28"
    assert st11.action_code == "DOCTOR_SELECTED"
    assert "Dr. S. Robert Wilson" in st11.fallback_reply
    assert st11.patient_age is None


def test_switch_doctor_with_evening_alternative_and_explicit_negation_replacement(tmp_path) -> None:
    """When an evening doctor IS open today (5 PM - 9 PM), offer & switch to them without looping;
    also verify 'Dr. A வேண்டாம், Dr. B-அ பாக்கணும்' switches directly to Dr. B."""
    import json
    from datetime import datetime
    from unittest.mock import patch
    from app.config import Settings
    from app.config.state_config import PersonaStatesRegistry

    real_cfg = Settings().project_root / "states_config.json"
    cfg_data = json.loads(real_cfg.read_text(encoding="utf-8"))
    for d in cfg_data["personas"]["RECEPTIONIST"]["doctors"]:
        if d["name"] == "Dr. Lakshmanan":
            d["available"] = True
            d["available_timing"] = "5:00 PM - 9:00 PM"

    tmp_cfg = tmp_path / "states_config.json"
    tmp_cfg.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_reg = PersonaStatesRegistry(settings=Settings(_env_file=None, states_config_file=str(tmp_cfg)))

    evening_730 = datetime(2026, 12, 27, 19, 30)
    midday_11 = datetime(2026, 12, 27, 11, 0)

    with patch("app.config.state_config.get_persona_states_registry", return_value=tmp_reg):
        # 1. At 7:30 PM, Dr. Arun Prasath (9 AM - 5 PM) is over, but Dr. Lakshmanan (5 PM - 9 PM) IS open today!
        st_over_alt = build_hospital_memory_state(
            [],
            "இன்னைக்கு Dr. Arun Prasath-அ பாக்கணும்",
            prior_booking={"intent": "book", "booking_for": "self", "booking_for_known": True, "patient_name": "சூர்யா"},
            reference_time=evening_730,
        )
        assert st_over_alt.action_code == "DOCTOR_TIMING_OVER_TODAY"
        assert "Dr. Arun Prasath" in st_over_alt.fallback_reply
        assert "Dr. Lakshmanan" in st_over_alt.fallback_reply
        assert "5 PM-ல இருந்து 9 PM" in st_over_alt.fallback_reply
        assert st_over_alt.suggested_alternative_doctor is not None
        assert st_over_alt.suggested_alternative_doctor["name"] == "Dr. Lakshmanan"

        # 1a. Caller says "வேற doctor-அ பாக்கலாம். அருண் பிரசாத் வேண்டாம், இன்னைக்கு appointment வேணும்." -> offers Dr. Lakshmanan!
        st_sw = build_hospital_memory_state(
            [],
            "வேற doctor-அ பாக்கலாம். அருண் பிரசாத் வேண்டாம், இன்னைக்கு appointment வேணும்.",
            prior_booking=st_over_alt.to_booking_dict(),
            prior_last_assistant=st_over_alt.fallback_reply,
            reference_time=evening_730,
        )
        assert st_sw.action_code == "SWITCH_DOCTOR"
        assert "Dr. Lakshmanan" in st_sw.fallback_reply
        assert "Dr. Arun Prasath" in st_sw.excluded_doctors

        # 1b. Caller instead picks tomorrow for Dr. Arun Prasath -> keeps Dr. Arun Prasath for tomorrow!
        st_tom = build_hospital_memory_state(
            [],
            "இல்ல நாளைக்கு book பண்ணலாம்",
            prior_booking=st_over_alt.to_booking_dict(),
            prior_last_assistant=st_over_alt.fallback_reply,
            reference_time=evening_730,
        )
        assert st_tom.doctor_name == "Dr. Arun Prasath"
        assert st_tom.appointment_date == "2026-12-28"

        # 2. Negation + explicit replacement in one utterance ("அருண் பிரசாத் வேண்டாம், Dr. Lakshmanan-அ book பண்ணுங்க")
        st_direct_swap = build_hospital_memory_state(
            [],
            "அருண் பிரசாத் வேண்டாம், Dr. Lakshmanan-அ book பண்ணுங்க",
            prior_booking={
                "intent": "book",
                "booking_for": "self",
                "booking_for_known": True,
                "patient_name": "சூர்யா",
                "doctor_name": "Dr. Arun Prasath",
                "department": "Internal Medicine / General Medicine",
            },
            reference_time=midday_11,
        )
        assert st_direct_swap.doctor_name == "Dr. Lakshmanan"
        assert "Dr. Arun Prasath" in st_direct_swap.excluded_doctors
        assert st_direct_swap.action_code == "DOCTOR_SELECTED"


def test_replay_ws_10bcbf4d9ead_third_party_switch_doctor_and_selected_doctor_reminder() -> None:
    """Exact replay of logs/sessions/ws-10bcbf4d9ead.json (8:01 PM – 8:06 PM).

    Verifies:
      1. Switching doctor from Dr. Arun Prasath to Gynaecologist (Dr. Manjula S) keeps
         booking_for='மனைவி' (third-party wife) intact — NEVER reverts to 'self'!
      2. Auto-generated consultation_reason updates from General Medicine to Obstetrics & Gynaecology!
      3. Noisy 1-word STT ('வெயில்.') mid-verification clarifies politely instead of OUT_OF_SCOPE lecture!
      4. Asking 'doctor confirm பண்ணலாம், ஆனா என்ன doctor என்ன சொல்லவே இல்லையே, நீ?' reminds caller
         of Dr. Manjula S instead of dumping the full 19-doctor directory!
      5. STT 'மஞ்சள் madam' matches Dr. Manjula S and 'arene college' matches Obstetrics & Gynaecology.
    """
    from datetime import datetime

    evening_802 = datetime(2026, 12, 27, 20, 2)
    proc = NLPStateProcessor()
    reg = get_persona_states_registry()

    # STT aliases for Dr. Manjula S / Gynaecologist
    docs_manjal, _, by_name_m = reg.match_doctors("மஞ்சள் madam-க்கு appointment book பண்ணிடலாம்", persona="RECEPTIONIST")
    assert by_name_m is True and any(d.name == "Dr. Manjula S" for d in docs_manjal)
    docs_arene, _, _ = reg.match_doctors("appointment வந்து arene college-கிட்ட வேணும்", persona="RECEPTIONIST")
    assert any(d.name == "Dr. Manjula S" for d in docs_arene)

    # Prior verified state: husband booking for wife சாறுப்பரியா with Dr. Arun Prasath on Dec 28
    prior_wife_verified = {
        "intent": "book",
        "booking_for": "மனைவி",
        "booking_for_known": True,
        "is_third_party": True,
        "patient_name": "சாறுப்பரியா",
        "patient_age": "25",
        "health_issue": "Internal Medicine / General Medicine consultation",
        "doctor_name": "Dr. Arun Prasath",
        "department": "Internal Medicine / General Medicine",
        "doctor_timing": "9:00 AM - 5:00 PM",
        "appointment_date": "2026-12-28",
        "phone_number": "7339182138",
        "hospital_introduced": True,
        "verified": True,
        "confirmed": False,
    }

    # Turn 7: "okay but-ஆனா வந்து எனக்கு அருண் பிரசாத் doctor வேண்டாம், gynecologist doctor ஏதாச்சும் இருந்து அவங்களுக்கு appointment book பண்ணுங்க."
    t7_text = "okay but-ஆனா வந்து எனக்கு அருண் பிரசாத் doctor வேண்டாம், gynecologist doctor ஏதாச்சும் இருந்து அவங்களுக்கு appointment book பண்ணுங்க."
    nlp7 = proc.process_turn(t7_text, persona="RECEPTIONIST", prior_booking=prior_wife_verified)
    assert nlp7.booking_for == "keep", f"Must NOT flip wife -> self: got {nlp7.booking_for!r}"
    st7 = build_hospital_memory_state(
        [],
        t7_text,
        prior_booking=prior_wife_verified,
        prior_last_assistant="சரிங்க, உங்க மனைவி சாறுப்பரியா-க்கு, age 25, Dr. Arun Prasath doctor-க்கு December 28 date-ல appointment, phone number 7339182138. Details எல்லாம் correct-ஆ இருக்கா?",
        llm_decision=nlp7.to_decision_dict(),
        reference_time=evening_802,
    )
    assert st7.booking_for == "மனைவி" and st7.is_third_party is True
    assert st7.action_code == "SWITCH_DOCTOR"
    assert "Dr. Manjula S" in st7.fallback_reply
    assert "Dr. Arun Prasath" in st7.excluded_doctors

    # Turn 8: "இல்ல, அவங்களுக்கே book பண்ணிடலாம்." -> selects Dr. Manjula S, keeps wife, updates health_issue!
    st8 = build_hospital_memory_state(
        [],
        "இல்ல, அவங்களுக்கே book பண்ணிடலாம்.",
        prior_booking=st7.to_booking_dict(),
        prior_last_assistant=st7.fallback_reply,
        reference_time=evening_802,
    )
    assert st8.booking_for == "மனைவி" and st8.is_third_party is True
    assert st8.doctor_name == "Dr. Manjula S"
    assert st8.department == "Obstetrics & Gynaecology"
    assert st8.consultation_reason == "Obstetrics & Gynaecology consultation"
    assert "மனைவி" in st8.fallback_reply
    assert "Dr. Manjula S" in st8.fallback_reply

    # Turn 11: Noisy 1-word STT "வெயில்." during verification -> polite CLARIFY_CONFIRMATION, NOT OUT_OF_SCOPE!
    nlp11 = proc.process_turn("வெயில்.", persona="RECEPTIONIST", prior_booking={**st8.to_booking_dict(), "verified": True}, prior_last_assistant=st8.fallback_reply)
    assert nlp11.detected_state != "OUT_OF_SCOPE"
    st11 = build_hospital_memory_state(
        [],
        "வெயில்.",
        prior_booking={**st8.to_booking_dict(), "verified": True},
        prior_last_assistant=st8.fallback_reply,
        llm_decision=nlp11.to_decision_dict(),
        reference_time=evening_802,
    )
    assert st11.action_code == "CLARIFY_CONFIRMATION"
    assert "OUT_OF_SCOPE" != st11.action_code

    # Turn 12: "doctor confirm பண்ணலாம், ஆனா என்ன doctor என்ன சொல்லவே இல்லையே, நீ?" -> reminds Dr. Manjula S!
    st12 = build_hospital_memory_state(
        [],
        "doctor confirm பண்ணலாம், ஆனா என்ன doctor என்ன சொல்லவே இல்லையே, நீ?",
        prior_booking={**st8.to_booking_dict(), "verified": True},
        prior_last_assistant=st11.fallback_reply,
        reference_time=evening_802,
    )
    assert st12.action_code == "DOCTOR_SELECTED"
    assert "Dr. Manjula S" in st12.fallback_reply
    assert "Dr. Arun Prasath" not in st12.fallback_reply


def test_replay_ws_eaa73c055f85_relative_dates_age_protection_stt_ponnu_and_frustration() -> None:
    """Exact replay of logs/sessions/ws-eaa73c055f85.json (8:09 PM – 8:15 PM).

    Verifies:
      1. '2 days-க்கு அப்பறம் குடுங்க', '2 நாள் கழிச்சி குடுக்கணும்', '2 days எனக்கு வேணும்' -> Dec 29 (+2 days), NOT Dec 2!
      2. 'ஒரு நாள் கழிச்சு இன்னிலே இருந்து ஒரு நாள் கழிச்சு எனக்கு ஒரு data fix பண்ணு' -> Dec 28 (+1 day)!
      3. '2 நாள் கழிச்சி குடுக்கணும்' during VERIFY NEVER overwrites patient_age='26' with '2'!
      4. STT garble 'மூக்கு பொண்ணு' (for 'book பண்ணு') NEVER flips booking_for to 'மகள்' (daughter)!
      5. 'date-அ மாத்தணும்' during unconfirmed booking stays intent='book' correction (NOT 'reschedule')!
      6. Frustration/meta turns ('இருக்கு உனக்கு புரியிலையா?', 'பாக்கணுன்னு சொல்லலையே.',
         'பேசிட்டு இருக்கப்போ அப்படித்தான்...') NEVER trigger rude OUT_OF_SCOPE lectures!
    """
    from datetime import datetime

    evening_810 = datetime(2026, 12, 27, 20, 10)
    proc = NLPStateProcessor()

    base_booking = {
        "intent": "book",
        "booking_for": "self",
        "booking_for_known": True,
        "is_third_party": False,
        "patient_name": "சாறுப்ரியா",
        "patient_age": "26",
        "health_issue": "நரம்புல அப்படியே வலிக்கிற மாரி",
        "phone_number": "8754561133",
        "hospital_introduced": True,
    }

    # 1. "2 days-க்கு அப்பறம் குடுங்க." -> December 29 (2026-12-29), NOT December 2!
    st_2days = build_hospital_memory_state(
        [],
        "2 days-க்கு அப்பறம் குடுங்க.",
        prior_booking=base_booking,
        prior_last_assistant="சரிங்க, எந்த date-க்கு appointment book பண்ணணும்?",
        reference_time=evening_810,
    )
    assert st_2days.appointment_date == "2026-12-29"
    assert st_2days.action_code == "VERIFY"
    assert st_2days.patient_age == "26"

    # 2. "ஒரு நாள் கழிச்சு இன்னிலே இருந்து ஒரு நாள் கழிச்சு எனக்கு ஒரு data fix பண்ணு." -> December 28 (2026-12-28)!
    st_1day = build_hospital_memory_state(
        [],
        "சரி ஒரு நாள் கழிச்சு இன்னிலே இருந்து ஒரு நாள் கழிச்சு எனக்கு ஒரு data fix பண்ணு.",
        prior_booking=base_booking,
        prior_last_assistant="சரிங்க, எந்த date-க்கு appointment book பண்ணணும்?",
        reference_time=evening_810,
    )
    assert st_1day.appointment_date == "2026-12-28"
    assert st_1day.action_code == "VERIFY"

    # 3. "2 days எனக்கு வேணும்." -> December 29 (+2 days), NOT December 2!
    st_2days_short = build_hospital_memory_state(
        [],
        "2 days எனக்கு வேணும்.",
        prior_booking=base_booking,
        prior_last_assistant="சரிங்க, எந்த date-க்கு appointment book பண்ணணும்?",
        reference_time=evening_810,
    )
    assert st_2days_short.appointment_date == "2026-12-29"
    assert st_2days_short.action_code == "VERIFY"

    # 4. Turn 16 during VERIFY: "ஆனா எனக்கு இந்த date-ல வேண்டாம். எனக்கு 2 நாள் கழிச்சி குடுக்கணும்."
    #    MUST keep patient_age="26" (NEVER overwrite to "2"!) and set date=2026-12-29!
    verified_booking = {**base_booking, "appointment_date": "2026-12-28", "doctor_name": "Dr. Siddharthan", "department": "Neurology & Neurosurgery", "verified": True}
    st_t16 = build_hospital_memory_state(
        [],
        "ஆனா எனக்கு இந்த date-ல வேண்டாம். எனக்கு 2 நாள் கழிச்சி குடுக்கணும்.",
        prior_booking=verified_booking,
        prior_last_assistant="உங்க name சாறுப்ரியா, age 26, Dr. Siddharthan doctor-க்கு December 28 date-ல appointment, phone number 8754561133. Details எல்லாம் correct-ஆ இருக்கா?",
        reference_time=evening_810,
    )
    assert st_t16.patient_age == "26", f"Age corrupted from 26 to {st_t16.patient_age!r}!"
    assert st_t16.appointment_date == "2026-12-29"

    # 5. Turn 20: "date-அ மாத்தணும்" during unconfirmed booking stays intent='book' correction (NOT 'reschedule'!)
    nlp_date_corr = proc.process_turn(
        "date-அ மாத்தணும், date-அ date date மாத்தணும்.",
        persona="RECEPTIONIST",
        prior_booking=verified_booking,
    )
    assert nlp_date_corr.intent == "book"
    assert nlp_date_corr.decision == "correction"

    # 6. Turn 23: STT garble "december இருபத்தனாந்ததே மூக்கு பொண்ணு." NEVER flips booking_for to 'மகள்' (daughter)!
    st_ponnu = build_hospital_memory_state(
        [],
        "december இருபத்தனாந்ததே மூக்கு பொண்ணு.",
        prior_booking=base_booking,
        prior_last_assistant="சரிங்க, எந்த date-க்கு appointment book பண்ணணும்?",
        reference_time=evening_810,
    )
    assert st_ponnu.booking_for == "self" and st_ponnu.is_third_party is False

    # 7. Frustration / meta utterances NEVER trigger OUT_OF_SCOPE!
    for utt, p_book, p_asst in (
        (
            "இருக்கு உனக்கு புரியிலையா?",
            {**base_booking, "appointment_date": "2026-12-29", "verified": True},
            "சரிங்க, உங்க name சாறுப்ரியா, age 26, December 29 date-ல appointment, phone number 8754561133. உங்க name மற்றும் details எல்லாம் correct-ஆ இருக்கா?",
        ),
        (
            "பாக்கணுன்னு சொல்லலையே.",
            {**base_booking, "appointment_date": "2026-12-29", "verified": True},
            "சரிங்க, உங்க details எல்லாம் correct-ஆ இருந்தா appointment confirm பண்ணிடலாமா?",
        ),
        (
            "பேசிட்டு இருக்கப்போ அப்படித்தான் பாதி நான் என்ன பண்ணி பேசுவீங்க.",
            base_booking,
            "சரிங்க, எந்த date-க்கு appointment book பண்ணணும்?",
        ),
    ):
        nlp_f = proc.process_turn(utt, persona="RECEPTIONIST", prior_booking=p_book, prior_last_assistant=p_asst)
        assert nlp_f.detected_state != "OUT_OF_SCOPE", f"False OUT_OF_SCOPE in NLP for {utt!r}"
        st_f = build_hospital_memory_state(
            [],
            utt,
            prior_booking=p_book,
            prior_last_assistant=p_asst,
            llm_decision=nlp_f.to_decision_dict(),
            reference_time=evening_810,
        )
        assert st_f.action_code != "OUT_OF_SCOPE", f"False OUT_OF_SCOPE in memory for {utt!r}"
        assert "அந்த topic-ல என்னால help பண்ண முடியாது" not in st_f.fallback_reply





