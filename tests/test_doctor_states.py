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



