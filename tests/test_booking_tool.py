"""Tests for appointment date extraction, Booking Appointment state, Gemma tool calling, and n8n POST."""

from __future__ import annotations

import json
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List

import httpx
import pytest

from app.config.settings import Settings
from app.services.booking_tool_service import (
    BOOK_APPOINTMENT_TOOL,
    build_verified_booking_payload,
    execute_booking_post,
    parse_gemma_tool_call,
    resolve_booking_api_config,
)
from app.services.conversation_memory import (
    _extract_appointment_date,
    build_hospital_memory_state,
    format_date_for_speech,
)
from app.services.llm_service import LlamaCppLLMService


def test_extract_appointment_date_tamil_tanglish_and_english() -> None:
    ref = date(2026, 12, 11)  # Friday

    assert _extract_appointment_date("இன்னைக்கு வேணும்", "", reference_date=ref) == "2026-12-11"
    assert _extract_appointment_date("today", "", reference_date=ref) == "2026-12-11"
    assert _extract_appointment_date("நாளைக்கு book பண்ணணும்", "", reference_date=ref) == "2026-12-12"
    assert _extract_appointment_date("tomorrow", "", reference_date=ref) == "2026-12-12"
    assert _extract_appointment_date("நாளை மறுநாள்", "", reference_date=ref) == "2026-12-13"
    assert _extract_appointment_date("day after tomorrow", "", reference_date=ref) == "2026-12-13"

    # Explicit ISO, DD/MM/YYYY, month names (Tamil & English), ordinals, and bare day when asked
    assert _extract_appointment_date("2026-12-20", "", reference_date=ref) == "2026-12-20"
    assert _extract_appointment_date("18/12/2026", "", reference_date=ref) == "2026-12-18"
    assert _extract_appointment_date("December 15", "", reference_date=ref) == "2026-12-15"
    assert _extract_appointment_date("டிசம்பர் 19", "", reference_date=ref) == "2026-12-19"
    assert _extract_appointment_date("15 ஆம் தேதி", "", reference_date=ref) == "2026-12-15"
    assert _extract_appointment_date("Monday", "", reference_date=ref) == "2026-12-14"
    assert _extract_appointment_date("திங்கட்கிழமை", "", reference_date=ref) == "2026-12-14"
    assert (
        _extract_appointment_date("22", "எந்த date-க்கு appointment book பண்ணணும்?", reference_date=ref)
        == "2026-12-22"
    )
    # Noise sentence with 'today' when asking for Name must NOT hijack appointment date
    assert _extract_appointment_date("what is this noise here today", "உங்க name என்னங்க?", reference_date=ref) is None

    assert format_date_for_speech("2026-12-15") == "December 15"


def test_parse_gemma_tool_call_openai_and_raw_gemma4_format() -> None:
    # 1. Standard OpenAI tool_calls format returned by llama-server --jinja
    openai_resp = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "book_appointment",
                                "arguments": json.dumps(
                                    {
                                        "patient_name": "V. பானு",
                                        "patient_age": "56",
                                        "phone_number": "7010623482",
                                        "reason_for_consultation": "rheumatoid problem",
                                        "appointment_date": "2026-12-12",
                                        "booking_for": "அம்மா",
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                }
            }
        ]
    }
    name1, args1, src1 = parse_gemma_tool_call(openai_resp)
    assert name1 == "book_appointment"
    assert src1 == "gemma_tool_call"
    assert args1 is not None
    assert args1["patient_name"] == "V. பானு"
    assert args1["appointment_date"] == "2026-12-12"

    # 2. Raw Gemma 4 native <|tool_call>call:book_appointment{...}<tool_call|> tag fallback
    raw_gemma_resp = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": (
                        '<|tool_call>call:book_appointment{appointment_date:<|"|>2026-12-15<|"|>,'
                        'patient_age:<|"|>30<|"|>,patient_name:<|"|>ராகுல்<|"|>,'
                        'phone_number:<|"|>7339182138<|"|>,'
                        'reason_for_consultation:<|"|>fever<|"|>}<tool_call|>'
                    ),
                }
            }
        ]
    }
    name2, args2, src2 = parse_gemma_tool_call(raw_gemma_resp)
    assert name2 == "book_appointment"
    assert src2 == "gemma_raw_tag"
    assert args2 is not None
    assert args2["patient_name"] == "ராகுல்"
    assert args2["phone_number"] == "7339182138"
    assert args2["appointment_date"] == "2026-12-15"


def test_settings_and_env_provide_booking_api_url() -> None:
    cfg = Settings(booking_api_url="http://127.0.0.1:5678/webhook/test")
    assert hasattr(cfg, "booking_api_url")
    assert BOOK_APPOINTMENT_TOOL["function"]["name"] == "book_appointment"
    required = set(BOOK_APPOINTMENT_TOOL["function"]["parameters"]["required"])
    assert required == {
        "patient_name",
        "patient_age",
        "phone_number",
        "reason_for_consultation",
        "appointment_date",
    }
    url, timeout_s, _auth = resolve_booking_api_config(settings=cfg)
    assert url == "http://127.0.0.1:5678/webhook/test"
    assert timeout_s > 0


@pytest.mark.asyncio
async def test_execute_booking_post_against_local_mock_n8n_server() -> None:
    received: List[Dict[str, Any]] = []
    status_to_return = {"code": 200}

    class MockN8NHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            received.append(
                {
                    "path": self.path,
                    "content_type": self.headers.get("Content-Type", ""),
                    "authorization": self.headers.get("Authorization", ""),
                    "body": json.loads(raw),
                }
            )
            code = status_to_return["code"]
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if code == 200:
                self.wfile.write(json.dumps({"booking_id": "N8N-1001", "status": "confirmed"}).encode("utf-8"))
            else:
                self.wfile.write(json.dumps({"error": "n8n workflow failed"}).encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), MockN8NHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        webhook_url = f"http://127.0.0.1:{port}/webhook/book-appointment"
        payload = build_verified_booking_payload(
            session_id="peer-n8n-test",
            booking_for="அம்மா",
            is_third_party=True,
            patient_name="V. பானு",
            patient_age="56",
            phone_number="7010623482",
            reason_for_consultation="rheumatoid problem",
            appointment_date="2026-12-12",
            phone_digit_style="en",
        )

        # 1. Success (HTTP 200)
        res_ok = await execute_booking_post(
            payload,
            api_url=webhook_url,
            auth_header="Bearer n8n-secret-token",
            tool_call_source="gemma_tool_call",
        )
        assert res_ok.ok is True
        assert res_ok.status == "success"
        assert res_ok.http_status == 200
        assert res_ok.response_data == {"booking_id": "N8N-1001", "status": "confirmed"}
        assert len(received) == 1
        assert received[0]["path"] == "/webhook/book-appointment"
        assert "application/json" in received[0]["content_type"]
        assert received[0]["authorization"] == "Bearer n8n-secret-token"
        body = received[0]["body"]
        assert body["patient_name"] == "V. பானு"
        assert body["patient_age"] == 56
        assert body["phone_number"] == "7010623482"
        assert body["reason_for_consultation"] == "rheumatoid problem"
        assert body["appointment_date"] == "2026-12-12"
        assert body["booking_for"] == "அம்மா"
        assert body["is_third_party"] is True

        # 2. n8n HTTP 500 error handled cleanly
        status_to_return["code"] = 500
        res_err = await execute_booking_post(payload, api_url=webhook_url)
        assert res_err.ok is False
        assert res_err.status == "http_error"
        assert res_err.http_status == 500

        # 3. Empty BOOKING_API_URL returns not_configured (never crashes)
        res_none = await execute_booking_post(payload, api_url="")
        assert res_none.ok is False
        assert res_none.status == "not_configured"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_llm_invoke_booking_tool_e2e_with_mocked_gemma_and_n8n(monkeypatch) -> None:
    posted: List[Dict[str, Any]] = []

    class MockN8NHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8")
            posted.append(json.loads(raw))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True, "appointment_id": "APT-77"}).encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), MockN8NHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        webhook_url = f"http://127.0.0.1:{port}/webhook/book-appointment"
        llm = LlamaCppLLMService(settings=Settings(persona="RECEPTIONIST"))
        prompt_text = llm.prompt_manager.get_system_prompt(persona="RECEPTIONIST")

        from datetime import timedelta
        valid_book_iso = (date.today() + timedelta(days=2)).isoformat()
        spoken_book = format_date_for_speech(valid_book_iso)
        history = [
            {"role": "user", "content": f"என் பேரு ராகுல், age 28, fever, {valid_book_iso}, 7339182138"},
            {
                "role": "assistant",
                "content": (
                    f"சரிங்க, உங்க பேரு ராகுல், வயசு 28, காய்ச்சல் பிரச்சனைக்காக {spoken_book} தேதியில டாக்டர பாக்கணும், "
                    "போன் நம்பர் 7339182138. உங்க பேரு மற்றும் விவரங்கள் எல்லாம் சரியா இருக்கா?"
                ),
            },
        ]
        mem_state = build_hospital_memory_state(history, "ஆமா சரி", system_prompt_text=prompt_text)
        assert mem_state.action_code == "CONFIRM"
        assert mem_state.state_name == "Booking Appointment"
        assert mem_state.booking_progress_reply

        # Mock local llama-server returning a Gemma book_appointment tool call while letting n8n POST run live
        orig_post = httpx.AsyncClient.post

        async def fake_post(self, url, *args, **kwargs):
            if "/v1/chat/completions" in str(url):
                req_json = kwargs.get("json") or {}
                assert "tools" in req_json
                assert req_json["tools"][0]["function"]["name"] == "book_appointment"
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_gemma_1",
                                            "type": "function",
                                            "function": {
                                                "name": "book_appointment",
                                                "arguments": json.dumps(
                                                    {
                                                        "patient_name": "ராகுல்",
                                                        "patient_age": "28",
                                                        "phone_number": "7339182138",
                                                        "reason_for_consultation": "fever",
                                                        "appointment_date": valid_book_iso,
                                                        "booking_for": "self",
                                                    },
                                                    ensure_ascii=False,
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                    request=httpx.Request("POST", url),
                )
            return await orig_post(self, url, *args, **kwargs)

        monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

        result = await llm.invoke_booking_tool(
            mem_state,
            session_id="peer-e2e-tool",
            phone_digit_style="en",
            history=history,
            user_text="ஆமா சரி",
            api_url_override=webhook_url,
        )
        assert result.ok is True
        assert result.status == "success"
        assert result.tool_call_source == "gemma_tool_call"
        assert result.response_data == {"ok": True, "appointment_id": "APT-77"}
        assert len(posted) == 1
        assert posted[0]["patient_name"] == "ராகுல்"
        assert posted[0]["patient_age"] == 28
        assert posted[0]["phone_number"] == "7339182138"
        assert posted[0]["reason_for_consultation"] == "fever"
        assert posted[0]["appointment_date"] == valid_book_iso
    finally:
        server.shutdown()
        server.server_close()


def test_n8n_ai_middleware_json_uses_builtin_nodes_and_all_four_routes() -> None:
    workflow_path = Settings().project_root / "n8n_api" / "ai-middleware.json"
    assert workflow_path.is_file()
    wf = json.loads(workflow_path.read_text(encoding="utf-8"))

    nodes = wf["nodes"]
    node_names = {n["name"] for n in nodes}
    allowed_types = {
        "n8n-nodes-base.webhook",
        "n8n-nodes-base.code",
        "n8n-nodes-base.set",
        "n8n-nodes-base.mongoDb",
        "n8n-nodes-base.if",
        "n8n-nodes-base.respondToWebhook",
    }
    for node in nodes:
        assert node["type"] in allowed_types, f"Unexpected non-standard node type: {node['type']}"

    # Verify all 5 POST webhook paths exist
    webhook_paths = {
        n["parameters"]["path"]
        for n in nodes
        if n["type"] == "n8n-nodes-base.webhook" and n["parameters"].get("httpMethod") == "POST"
    }
    assert webhook_paths == {
        "book-appointment",
        "check-appointment",
        "reschedule-appointment",
        "cancel-appointment",
        "revoke-cancellation",
    }

    # Verify every MongoDB find node sets alwaysOutputData=True and update nodes match on string appointment_id
    mongo_nodes = [n for n in nodes if n["type"] == "n8n-nodes-base.mongoDb"]
    ops = [n["parameters"]["operation"] for n in mongo_nodes]
    assert ops.count("insert") == 1
    assert ops.count("find") == 6
    assert ops.count("findOneAndUpdate") == 4
    for mn in mongo_nodes:
        assert mn["parameters"]["collection"] == "appointments"
        if mn["parameters"]["operation"] == "find":
            assert mn.get("alwaysOutputData") is True
        if mn["parameters"]["operation"] == "findOneAndUpdate":
            assert mn["parameters"]["updateKey"] == "appointment_id"
            assert "appointment_id" in mn["parameters"]["fields"]
            assert mn["parameters"].get("upsert") is False

    # Verify every connection source and target refers to an existing node
    for src, conn in wf["connections"].items():
        assert src in node_names, f"Unknown source node in connections: {src}"
        for branch in conn.get("main", []):
            for edge in branch:
                assert edge["node"] in node_names, f"Unknown target node in connections: {edge['node']}"


@pytest.mark.asyncio
async def test_cancel_and_reschedule_phone_validation_flows_with_mock_n8n_mongodb(tmp_path, monkeypatch) -> None:
    from app.services.session_store import SessionBookingStore

    # In-memory MongoDB mock behind the 4 n8n webhook endpoints
    db: List[Dict[str, Any]] = [
        {
            "appointment_id": "APT-1001",
            "patient_name": "V. பானு",
            "patient_age": 56,
            "phone_number": "7010623482",
            "reason_for_consultation": "rheumatoid problem",
            "appointment_date": "2026-12-15",
            "booking_for": "அம்மா",
            "is_third_party": True,
            "status": "booked",
        }
    ]

    class MockN8NMongoHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            phone = str(body.get("phone_number") or "")
            active = next((d for d in db if d["phone_number"] == phone and d["status"] != "cancelled"), None)

            if self.path == "/webhook/check-appointment":
                resp = (
                    {"ok": True, "found": True, "status": active["status"], "appointment": active}
                    if active
                    else {"ok": False, "found": False, "status": "not_found", "message": "No active appointment found."}
                )
            elif self.path == "/webhook/reschedule-appointment":
                if active:
                    active["previous_appointment_date"] = active["appointment_date"]
                    active["appointment_date"] = body.get("new_appointment_date") or body.get("appointment_date")
                    active["status"] = "rescheduled"
                    resp = {"ok": True, "found": True, "status": "rescheduled", "appointment": active}
                else:
                    resp = {"ok": False, "found": False, "status": "not_found", "message": "No active appointment found."}
            elif self.path == "/webhook/cancel-appointment":
                if active:
                    active["status"] = "cancelled"
                    resp = {"ok": True, "found": True, "status": "cancelled", "appointment": active}
                else:
                    resp = {"ok": False, "found": False, "status": "not_found", "message": "No active appointment found."}
            elif self.path == "/webhook/revoke-cancellation":
                cancelled = next((d for d in db if d["phone_number"] == phone and d["status"] == "cancelled"), None)
                if cancelled:
                    cancelled["status"] = "booked"
                    resp = {"ok": True, "found": True, "status": "booked", "appointment": cancelled}
                else:
                    resp = {"ok": False, "found": False, "status": "not_found", "message": "No cancelled appointment found."}
            else:
                resp = {"ok": False, "error": "unknown path"}

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp, ensure_ascii=False).encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), MockN8NMongoHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        cfg = Settings(
            persona="RECEPTIONIST",
            check_appointment_api_url=f"http://127.0.0.1:{port}/webhook/check-appointment",
            reschedule_appointment_api_url=f"http://127.0.0.1:{port}/webhook/reschedule-appointment",
            cancel_appointment_api_url=f"http://127.0.0.1:{port}/webhook/cancel-appointment",
            revoke_cancellation_api_url=f"http://127.0.0.1:{port}/webhook/revoke-cancellation",
        )
        llm = LlamaCppLLMService(settings=cfg)
        prompt_text = llm.prompt_manager.get_system_prompt(persona="RECEPTIONIST")
        store = SessionBookingStore(sessions_dir=tmp_path)

        # Mock llama-server tool calls while letting local mock n8n HTTP POST run live
        orig_post = httpx.AsyncClient.post

        async def fake_post(self, url, *args, **kwargs):
            if "/v1/chat/completions" in str(url):
                req_json = kwargs.get("json") or {}
                tool_name = req_json["tools"][0]["function"]["name"]
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": f"call_{tool_name}",
                                            "type": "function",
                                            "function": {"name": tool_name, "arguments": "{}"},
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                    request=httpx.Request("POST", url),
                )
            return await orig_post(self, url, *args, **kwargs)

        monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

        # --- FLOW 1: Phone NOT found -> politely inform & offer new booking -> caller accepts -> new booking ---
        sid1 = "peer-not-found"
        store.load_session(sid1, reset=True)
        st1 = build_hospital_memory_state([], "எனக்கு appointment cancel பண்ணணும்.", system_prompt_text=prompt_text)
        assert st1.intent == "cancel"
        assert st1.action_code == "ASK_LOOKUP_PHONE"
        store.save_user_turn(sid1, user_text="cancel", booking_updates=st1.to_booking_dict(), extracted_fields=st1.extracted_fields, action_code=st1.action_code)
        store.save_assistant_turn(sid1, assistant_text=st1.fallback_reply, action_code=st1.action_code, state_name=st1.state_name)

        rec = store.load_session(sid1)
        st2 = build_hospital_memory_state([], "9876543210", prior_booking=rec["booking"], prior_last_assistant=rec["last_assistant_text"], system_prompt_text=prompt_text)
        assert st2.action_code == "CHECK_APPOINTMENT"
        assert st2.phone_number == "9876543210"
        store.save_user_turn(sid1, user_text="9876543210", booking_updates=st2.to_booking_dict(), extracted_fields=st2.extracted_fields, action_code=st2.action_code)

        res_nf, msg_nf, upd_nf = await llm.run_appointment_tool_action(st2, session_id=sid1, user_text="9876543210")
        assert res_nf.status == "not_found"
        assert res_nf.found is False
        assert ("appointment" in msg_nf.lower() or "அப்பாயிண்ட்மென்ட்" in msg_nf) and ("இல்ல" in msg_nf or "கிடைக்கல" in msg_nf)
        assert "புதுசா appointment book" in msg_nf or "புதுசா அப்பாயிண்ட்மென்ட் புக்" in msg_nf
        next_code = upd_nf.pop("action_code_next")
        store.save_assistant_turn(sid1, assistant_text=msg_nf, action_code=next_code, booking_updates=upd_nf)

        # Caller says "ஆமா, புதுசா book பண்ணணும்" -> switches cleanly to new booking flow!
        rec = store.load_session(sid1)
        st3 = build_hospital_memory_state([], "ஆமா, புதுசா book பண்ணணும்", prior_booking=rec["booking"], prior_last_assistant=rec["last_assistant_text"], system_prompt_text=prompt_text)
        assert st3.intent == "book"
        assert st3.state_name == "Booking Query"
        assert st3.action_code == "ASK_BOOKING_FOR"

        # --- FLOW 2: Reschedule existing appointment -> phone verified -> new date -> confirm -> MongoDB updated ---
        sid2 = "peer-reschedule"
        store.load_session(sid2, reset=True)
        r1 = build_hospital_memory_state([], "என்னோட appointment reschedule பண்ணணும்", system_prompt_text=prompt_text)
        assert r1.intent == "reschedule"
        assert r1.action_code == "ASK_LOOKUP_PHONE"
        store.save_user_turn(sid2, user_text="reschedule", booking_updates=r1.to_booking_dict(), extracted_fields=r1.extracted_fields, action_code=r1.action_code)
        store.save_assistant_turn(sid2, assistant_text=r1.fallback_reply, action_code=r1.action_code, state_name=r1.state_name)

        rec2 = store.load_session(sid2)
        r2 = build_hospital_memory_state([], "7010623482", prior_booking=rec2["booking"], prior_last_assistant=rec2["last_assistant_text"], system_prompt_text=prompt_text)
        assert r2.action_code == "CHECK_APPOINTMENT"
        store.save_user_turn(sid2, user_text="7010623482", booking_updates=r2.to_booking_dict(), extracted_fields=r2.extracted_fields, action_code=r2.action_code)
        res_f, msg_f, upd_f = await llm.run_appointment_tool_action(r2, session_id=sid2, user_text="7010623482")
        assert res_f.ok is True and res_f.found is True
        assert "V. பானு" in msg_f and "December 15" in msg_f
        next_c = upd_f.pop("action_code_next")
        store.save_assistant_turn(sid2, assistant_text=msg_f, action_code=next_c, booking_updates=upd_f)

        from datetime import timedelta
        valid_resched_iso = (date.today() + timedelta(days=2)).isoformat()
        spoken_resched = format_date_for_speech(valid_resched_iso)
        rec2 = store.load_session(sid2)
        r3 = build_hospital_memory_state([], valid_resched_iso, prior_booking=rec2["booking"], prior_last_assistant=rec2["last_assistant_text"], system_prompt_text=prompt_text)
        assert r3.action_code == "CONFIRM_RESCHEDULE"
        assert r3.new_appointment_date == valid_resched_iso
        store.save_user_turn(sid2, user_text=valid_resched_iso, booking_updates=r3.to_booking_dict(), extracted_fields=r3.extracted_fields, action_code=r3.action_code)
        store.save_assistant_turn(sid2, assistant_text=r3.fallback_reply, action_code=r3.action_code, state_name=r3.state_name)

        rec2 = store.load_session(sid2)
        r4 = build_hospital_memory_state([], "ஆமா சரி", prior_booking=rec2["booking"], prior_last_assistant=rec2["last_assistant_text"], system_prompt_text=prompt_text)
        assert r4.action_code == "EXECUTE_RESCHEDULE"
        res_rs, msg_rs, _ = await llm.run_appointment_tool_action(r4, session_id=sid2, user_text="ஆமா சரி")
        assert res_rs.ok is True
        assert spoken_resched in msg_rs
        assert db[0]["appointment_date"] == valid_resched_iso
        assert db[0]["status"] == "rescheduled"

        # --- FLOW 3: Cancel offers reschedule first; caller accepts reschedule instead OR insists on cancel -> revoke! ---
        sid3 = "peer-cancel"
        store.load_session(sid3, reset=True)
        c1 = build_hospital_memory_state([], "7010623482 appointment cancel பண்ணணும்", system_prompt_text=prompt_text)
        assert c1.intent == "cancel"
        assert c1.action_code == "CHECK_APPOINTMENT"
        store.save_user_turn(sid3, user_text="7010623482 cancel", booking_updates=c1.to_booking_dict(), extracted_fields=c1.extracted_fields, action_code=c1.action_code)
        res_cf, msg_cf, upd_cf = await llm.run_appointment_tool_action(c1, session_id=sid3, user_text="7010623482 cancel")
        assert res_cf.ok is True and res_cf.found is True
        # Must ask whether user prefers to reschedule instead of cancelling (in casual Tanglish)!
        assert ("reschedule" in msg_cf.lower() or "வேற date-க்கு" in msg_cf) and "cancel பண்ணிடலாமா" in msg_cf.lower()
        next_cc = upd_cf.pop("action_code_next")
        store.save_assistant_turn(sid3, assistant_text=msg_cf, action_code=next_cc, booking_updates=upd_cf)

        # Sub-check 3a: If caller accepts reschedule offer instead of cancel -> switches cleanly without re-asking phone!
        rec3_preview = store.load_session(sid3)
        c_switch = build_hospital_memory_state(
            [],
            "சரிங்க, வேற date-க்கு reschedule பண்ணிக்கலாம்",
            prior_booking=rec3_preview["booking"],
            prior_last_assistant=rec3_preview["last_assistant_text"],
            system_prompt_text=prompt_text,
        )
        assert c_switch.intent == "reschedule"
        assert c_switch.lookup_status == "found"
        assert c_switch.action_code == "ASK_RESCHEDULE_DATE"

        # Sub-check 3b: Caller insists on cancelling -> MongoDB marked cancelled
        rec3 = store.load_session(sid3)
        c2 = build_hospital_memory_state([], "இல்ல cancel பண்ணிடுங்க", prior_booking=rec3["booking"], prior_last_assistant=rec3["last_assistant_text"], system_prompt_text=prompt_text)
        assert c2.action_code == "EXECUTE_CANCEL"
        store.save_user_turn(sid3, user_text="இல்ல cancel பண்ணிடுங்க", booking_updates=c2.to_booking_dict(), extracted_fields=c2.extracted_fields, action_code=c2.action_code)
        res_cx, msg_cx, upd_cx = await llm.run_appointment_tool_action(c2, session_id=sid3, user_text="இல்ல cancel பண்ணிடுங்க")
        assert res_cx.ok is True
        assert "cancel" in msg_cx.lower() or "கேன்சல்" in msg_cx
        assert db[0]["status"] == "cancelled"
        next_cx = upd_cx.pop("action_code_next")
        store.save_assistant_turn(sid3, assistant_text=msg_cx, action_code=next_cx, booking_updates=upd_cx)

        # --- FLOW 4: Caller revokes the cancellation -> MongoDB status restored back to 'booked'! ---
        rec4 = store.load_session(sid3)
        rv1 = build_hospital_memory_state(
            [],
            "இல்ல என் cancellation-அ revoke பண்ணிடுங்க",
            prior_booking=rec4["booking"],
            prior_last_assistant=rec4["last_assistant_text"],
            system_prompt_text=prompt_text,
        )
        assert rv1.intent == "revoke"
        assert rv1.action_code == "EXECUTE_REVOKE"
        assert rv1.phone_number == "7010623482"
        res_rv, msg_rv, _ = await llm.run_appointment_tool_action(rv1, session_id=sid3, user_text="revoke cancellation")
        assert res_rv.ok is True
        assert "revoke" in msg_rv.lower() or "ரிவோக்" in msg_rv
        assert db[0]["status"] == "booked"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_n8n_404_not_registered_automatically_falls_back_between_webhook_and_webhook_test() -> None:
    """Verify 404 'not registered' on /webhook-test/ auto-retries /webhook/ (and vice versa)."""
    hits: List[str] = []

    class DualModeN8NHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            hits.append(self.path)
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if self.path == "/webhook-test/check-appointment":
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "code": 404,
                            "message": 'The requested webhook "check-appointment" is not registered.',
                        }
                    ).encode("utf-8")
                )
                return
            if self.path == "/webhook/check-appointment":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "ok": True,
                            "found": True,
                            "status": "booked",
                            "appointment": {
                                "appointment_id": "APT-1797057113185-3482",
                                "patient_name": "ராகுல்",
                                "phone_number": "7010623482",
                                "appointment_date": "2026-12-12",
                            },
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                )
                return

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), DualModeN8NHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        res = await execute_booking_post(
            {"phone_number": "7010623482"},
            action="check",
            api_url=f"http://127.0.0.1:{port}/webhook-test/check-appointment",
        )
        assert hits == ["/webhook-test/check-appointment", "/webhook/check-appointment"]
        assert res.ok is True
        assert res.found is True
        assert res.api_url == f"http://127.0.0.1:{port}/webhook/check-appointment"
        assert res.appointment is not None
        assert res.appointment["patient_name"] == "ராகுல்"
    finally:
        server.shutdown()
        server.server_close()

    # Also verify colloquial toothache STT spelling ('பல்லு வழியா' + 'dentist') extracts cleanly
    st_tooth = build_hospital_memory_state(
        [{"role": "assistant", "content": "என்ன health issue-க்காக doctor-அ பாக்கணும்?"}],
        "ஹம் எனக்கு கொஞ்சம் பல்லு வழியா இருக்கு. அதனால நான் dentist-க்கு appointment வேணும்.",
    )
    assert st_tooth.consultation_reason == "tooth pain"


def test_reschedule_spoken_tamil_ordinal_relative_dates_stt_typos_and_guardrail() -> None:
    from app.services.conversation_memory import validate_reply_against_state

    ref = date(2026, 12, 12)  # Saturday (matching peer-d4377be05da0.json)

    # 1. All 3 date phrases from peer-d4377be05da0.json must parse to 2026-12-14
    assert (
        _extract_appointment_date(
            "இல்ல, வேற date-க்கு reset பண்ணிக்கிறேன். எனக்கு வந்து 2 days கழிச்சு appointment வேணும்.",
            "",
            reference_date=ref,
        )
        == "2026-12-14"
    )
    assert (
        _extract_appointment_date(
            "ஆ எனக்கு வந்து 2 days later அதாவது சரியா சொன்னனா பதினாலாந்தேதி எனக்கு appointment வேணும்.",
            "",
            reference_date=ref,
        )
        == "2026-12-14"
    )
    assert (
        _extract_appointment_date("பதினாளாந்தேதி december.", "", reference_date=ref)
        == "2026-12-14"
    )
    assert _extract_appointment_date("ஒரு வாரம் கழிச்சு", "", reference_date=ref) == "2026-12-19"
    assert _extract_appointment_date("இருபத்தி அஞ்சாந்தேதி", "", reference_date=ref) == "2026-12-25"

    # 2. Parakeet STT typo 'resedule பண்ணிக்கலாம்.' switches cancel -> reschedule immediately
    st_switch = build_hospital_memory_state(
        [],
        "resedule பண்ணிக்கலாம்.",
        prior_booking={
            "intent": "cancel",
            "phone_number": "7339182138",
            "lookup_status": "found",
            "patient_name": "ராகுல்",
            "appointment_date": "2026-12-12",
            "hospital_introduced": True,
        },
        prior_last_assistant="Cancel பண்றதுக்கு பதிலா வேற date-க்கு reschedule பண்ணிக்கலாமா, இல்ல confirm-ஆ cancel பண்ணிடலாமா?",
    )
    assert st_switch.intent == "reschedule"
    assert st_switch.lookup_status == "found"
    assert st_switch.action_code == "ASK_RESCHEDULE_DATE"

    # 3. Guardrail MUST block Gemma from falsely claiming "reschedule பண்ணிட்டு இருக்கேன்" during ASK_RESCHEDULE_DATE
    fixed, reason = validate_reply_against_state(
        "சரிங்க, ஒரு நிமிஷம் இருங்க — இப்போ உங்க அப்பாயிண்ட்மென்ட்ட புது date-க்கு reschedule பண்ணிட்டு இருக்கேன்.",
        st_switch,
    )
    assert reason == "missed_reschedule_date"
    assert "எந்த new date" in fixed or "எந்த date-க்கு" in fixed or "எந்த புது தேதிக்கு" in fixed or "எந்த டேட்டுக்கு" in fixed

    # 4. Once caller says 'பதினாளாந்தேதி december.', state advances to CONFIRM_RESCHEDULE (not stuck in ASK_RESCHEDULE_DATE!)
    st_date = build_hospital_memory_state(
        [],
        "பதினாளாந்தேதி december.",
        prior_booking=st_switch.to_booking_dict(),
        prior_last_assistant=st_switch.fallback_reply,
        reference_date=ref,
    )
    assert st_date.new_appointment_date is not None
    assert st_date.new_appointment_date.endswith("-14")
    assert st_date.action_code == "CONFIRM_RESCHEDULE"

    # 5. Caller confirms -> EXECUTE_RESCHEDULE triggers the n8n reschedule API call!
    st_exec = build_hospital_memory_state(
        [],
        "ஆமா சரி",
        prior_booking=st_date.to_booking_dict(),
        prior_last_assistant=st_date.fallback_reply,
    )
    assert st_exec.action_code == "EXECUTE_RESCHEDULE"


@pytest.mark.asyncio
async def test_reschedule_finds_cancelled_appointment_and_restores_on_reschedule(tmp_path, monkeypatch) -> None:
    from app.services.session_store import SessionBookingStore

    db: List[Dict[str, Any]] = [
        {
            "appointment_id": "APT-1797057730796-3482",
            "patient_name": "ராகுல்",
            "patient_age": "28",
            "phone_number": "7010623482",
            "reason_for_consultation": "tooth pain",
            "appointment_date": "2026-12-12",
            "status": "cancelled",
        }
    ]
    reschedule_payloads: List[Dict[str, Any]] = []

    class CancelledFallbackHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            phone = str(body.get("phone_number") or "")
            active = next((d for d in db if d["phone_number"] == phone and d["status"] != "cancelled"), None)
            cancelled = next((d for d in db if d["phone_number"] == phone and d["status"] == "cancelled"), None)

            if self.path == "/webhook/check-appointment":
                if active:
                    resp = {"ok": True, "found": True, "status": active["status"], "appointment": active}
                elif cancelled:
                    resp = {
                        "ok": True,
                        "found": True,
                        "is_cancelled": True,
                        "status": "cancelled",
                        "appointment": cancelled,
                    }
                else:
                    resp = {"ok": False, "found": False, "status": "not_found"}
            elif self.path == "/webhook/reschedule-appointment":
                reschedule_payloads.append(body)
                target = active or (cancelled if body.get("include_cancelled") else None)
                if target:
                    target["appointment_date"] = body.get("new_appointment_date")
                    target["status"] = "rescheduled"
                    resp = {"ok": True, "found": True, "status": "rescheduled", "appointment": target}
                else:
                    resp = {"ok": False, "found": False, "status": "not_found"}
            else:
                resp = {"ok": False}

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp, ensure_ascii=False).encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), CancelledFallbackHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        cfg = Settings(
            persona="RECEPTIONIST",
            check_appointment_api_url=f"http://127.0.0.1:{port}/webhook/check-appointment",
            reschedule_appointment_api_url=f"http://127.0.0.1:{port}/webhook/reschedule-appointment",
        )
        llm = LlamaCppLLMService(settings=cfg)
        store = SessionBookingStore(sessions_dir=tmp_path)
        orig_post = httpx.AsyncClient.post

        async def fake_post(self, url, *args, **kwargs):
            if "/v1/chat/completions" in str(url):
                req_json = kwargs.get("json") or {}
                tool_name = req_json["tools"][0]["function"]["name"]
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": f"call_{tool_name}",
                                            "type": "function",
                                            "function": {"name": tool_name, "arguments": "{}"},
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                    request=httpx.Request("POST", url),
                )
            return await orig_post(self, url, *args, **kwargs)

        monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

        # Polish checks: "என்னங்கண்ணா?" must NOT extract eye issue; mentioning old date in "இன்னைக்கு புக் பண்ணிருந்தேன்" must NOT set new_appointment_date
        assert build_hospital_memory_state([], "என்னங்கண்ணா?").consultation_reason is None
        st_old = build_hospital_memory_state([], "hello, நான் வந்து இன்னைக்கு ஒரு appointment புக் பண்ணிருந்தேன், அத resedule பண்ணனும்.")
        assert st_old.intent == "reschedule"
        assert st_old.new_appointment_date is None

        sid = "peer-cancelled-reschedule"
        store.load_session(sid, reset=True)
        store.save_user_turn(sid, user_text="reschedule", booking_updates=st_old.to_booking_dict(), extracted_fields=st_old.extracted_fields, action_code=st_old.action_code)
        store.save_assistant_turn(sid, assistant_text=st_old.fallback_reply, action_code=st_old.action_code)

        # User gives 7010623482 -> check finds cancelled appointment and offers restore + reschedule!
        rec = store.load_session(sid)
        st2 = build_hospital_memory_state([], "7010623482", prior_booking=rec["booking"], prior_last_assistant=rec["last_assistant_text"])
        assert st2.action_code == "CHECK_APPOINTMENT"
        store.save_user_turn(sid, user_text="7010623482", booking_updates=st2.to_booking_dict(), extracted_fields=st2.extracted_fields, action_code=st2.action_code)
        res_ck, msg_ck, upd_ck = await llm.run_appointment_tool_action(st2, session_id=sid, user_text="7010623482")
        assert res_ck.ok is True and res_ck.found is True
        assert ("cancel ஆயிருக்குங்க" in msg_ck or "கேன்சல் ஆயிருக்குங்க" in msg_ck) and ("restore" in msg_ck.lower() or "active" in msg_ck.lower() or "ரீஸ்டோர்" in msg_ck or "ஆக்டிவ்" in msg_ck)
        next_c = upd_ck.pop("action_code_next")
        store.save_assistant_turn(sid, assistant_text=msg_ck, action_code=next_c, booking_updates=upd_ck)

        # User gives valid new date within 2 days -> confirms with "ம், பண்ணிடலாம்." -> reschedules with include_cancelled=True!
        from datetime import timedelta
        valid_cancelled_resched = (date.today() + timedelta(days=2)).isoformat()
        spoken_cancelled_resched = format_date_for_speech(valid_cancelled_resched)
        rec = store.load_session(sid)
        st3 = build_hospital_memory_state([], valid_cancelled_resched, prior_booking=rec["booking"], prior_last_assistant=rec["last_assistant_text"])
        assert st3.action_code == "CONFIRM_RESCHEDULE"
        store.save_user_turn(sid, user_text=valid_cancelled_resched, booking_updates=st3.to_booking_dict(), extracted_fields=st3.extracted_fields, action_code=st3.action_code)
        store.save_assistant_turn(sid, assistant_text=st3.fallback_reply, action_code=st3.action_code)

        rec = store.load_session(sid)
        st4 = build_hospital_memory_state([], "ம், பண்ணிடலாம்.", prior_booking=rec["booking"], prior_last_assistant=rec["last_assistant_text"])
        assert st4.action_code == "EXECUTE_RESCHEDULE"
        res_rs, msg_rs, _ = await llm.run_appointment_tool_action(st4, session_id=sid, user_text="ம், பண்ணிடலாம்.")
        assert res_rs.ok is True
        assert spoken_cancelled_resched in msg_rs
        assert reschedule_payloads[0]["include_cancelled"] is True
        assert db[0]["status"] == "rescheduled"
        assert db[0]["appointment_date"] == valid_cancelled_resched
    finally:
        server.shutdown()
        server.server_close()


def test_ai_title_env_health_and_goodbye_end_session_detection() -> None:
    from fastapi.testclient import TestClient
    from app.main import create_app

    cfg = Settings()
    assert cfg.ai_title.strip() != ""

    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ai_title"] == cfg.ai_title

    # Nothing-more-to-discuss phrases and post-confirmation decline trigger GOODBYE (auto-end session)
    confirmed_hist = [
        {"role": "user", "content": "என் பேரு ராகுல், 28 வயசு, fever, 2026-12-15, 7339182138"},
        {"role": "assistant", "content": "இப்போ உங்க அப்பாயிண்ட்மென்ட் கன்ஃபார்ம் ஆயிடுச்சு. நீங்க இந்த குறிப்பிட்ட நேரத்திற்கு வந்துடுங்க."},
    ]
    for phrase in ("அவ்வளவுதான்", "வேற ஒன்னும் இல்ல", "போதும்", "nothing else", "இல்ல"):
        st = build_hospital_memory_state(confirmed_hist, phrase)
        assert st.action_code == "GOODBYE", f"Expected GOODBYE for {phrase!r}, got {st.action_code!r}"


@pytest.mark.asyncio
async def test_ws_start_greeting_greets_and_marks_hospital_introduced(monkeypatch) -> None:
    import asyncio
    import app.services.ws_voice_service as ws_mod
    from app.services.session_store import get_session_store
    from app.services.ws_voice_service import WsVoiceSession

    class _FakeWs:
        async def send_text(self, _data: str) -> None: ...
        async def send_bytes(self, _data: bytes) -> None: ...
        async def close(self) -> None: ...

    rec_cfg = Settings(persona="RECEPTIONIST")
    rec_llm = LlamaCppLLMService(settings=rec_cfg)
    monkeypatch.setattr(ws_mod, "reload_env_settings", lambda: rec_cfg)
    monkeypatch.setattr(ws_mod, "get_llm_service", lambda: rec_llm)

    events: List[Dict[str, Any]] = []
    sess = WsVoiceSession(session_id="ws-greet-test", websocket=_FakeWs(), settings=rec_cfg)  # type: ignore[arg-type]

    async def _capture(payload: Dict[str, Any]) -> bool:
        events.append(payload)
        return True

    sess.send_event = _capture  # type: ignore[method-assign]

    try:
        await sess._run_greeting_turn(
            {"type": "start_greeting", "turn_id": "greet-1", "settings": {"voice_playback": True}},
            asyncio.Event(),
        )

        llm_done = next((e for e in events if e.get("type") == "llm_done"), None)
        tts_chunks = [e for e in events if e.get("type") == "tts_stream_chunk"]
        turn_done = next((e for e in events if e.get("type") == "turn_complete"), None)
        assert llm_done is not None
        assert llm_done.get("is_greeting") is True
        assert "வணக்கம்" in llm_done["text"] or "Hello" in llm_done["text"] or "ஹலோ" in llm_done["text"]
        assert len(tts_chunks) >= 1
        assert turn_done is not None
        assert turn_done.get("is_greeting") is True
        assert turn_done.get("audio_via_ws") is True
        assert turn_done.get("end_session") is False

        store = get_session_store()
        booking = store.get_booking_dict("ws-greet-test")
        assert booking is not None
        assert booking["hospital_introduced"] is True
        store.session_file_path("ws-greet-test").unlink(missing_ok=True)
    finally:
        await sess.close()


def test_all_system_prompt_state_templates_are_casual_tanglish_with_english_words() -> None:
    """Verify every State template in prompts/system_prompt.txt uses natural casual Tanglish with direct English words."""
    import re
    from pathlib import Path
    from app.services.conversation_memory import (
        format_date_phrase_for_speech,
        format_issue_for_speech,
        parse_state_templates,
        render_state_template,
    )

    prompt_text = Path("prompts/system_prompt.txt").read_text(encoding="utf-8")
    templates = parse_state_templates(prompt_text, persona="RECEPTIONIST")

    required_states = [
        "Greeting",
        "Booking Query",
        "Collecting Info",
        "Ask Name",
        "Ask Age",
        "Ask Health Issue",
        "Ask Date",
        "Ask Phone",
        "Unclear Name",
        "Unclear Age",
        "Unclear Health Issue",
        "Unclear Date",
        "Date Accepted Today",
        "Date Accepted",
        "Invalid Past Date",
        "Invalid Future Date",
        "Unclear Phone",
        "Verification",
        "Booking Appointment",
        "Confirmation",
        "Ask Lookup Phone",
        "Checking Appointment",
        "Appointment Not Found",
        "Offer Reschedule Or Cancel",
        "Found Appointment Ask Reschedule Date",
        "Ask Reschedule Date",
        "Confirm Reschedule",
        "Rescheduling Appointment",
        "Reschedule Confirmed",
        "Cancelling Appointment",
        "Cancel Confirmed",
        "Cancelled Appointment Reschedule",
        "Cancelled Appointment Confirm Reschedule",
        "Cancelled Appointment Already Cancelled",
        "Revoking Cancellation",
        "Revoke Confirmed",
        "Revoke Not Found",
        "Silence Prompt",
        "Silence Followup",
        "Silence Hangup",
        "Goodbye",
        "Server Error",
    ]
    for st_name in required_states:
        assert st_name in templates and len(templates[st_name]) >= 1, f"Missing State: {st_name}"

    # Verify zero foreign scripts (e.g. Hindi/Devanagari) and direct English Tanglish words in templates
    for st_name, variants in templates.items():
        for tmpl in variants:
            assert not re.search(r"[\u0900-\u0B7F]", tmpl), f"Foreign script leak in State '{st_name}': {tmpl}"
            assert any("\u0B80" <= ch <= "\u0BFF" for ch in tmpl), f"Missing Tamil script in State '{st_name}': {tmpl}"

    all_tmpl_text = "\n".join(line for lines in templates.values() for line in lines)
    for expected_en in ("appointment", "phone number", "reschedule", "cancel", "doctor", "patient", "available"):
        assert expected_en in all_tmpl_text.lower(), f"Expected direct English word {expected_en!r} in system_prompt.txt"
    # Verify legacy Tamil-script Tanglish spellings were converted to direct English words
    for legacy_ta in ("அப்பாயிண்ட்மென்ட்", "ரீஷெட்யூல்", "கேன்சல்", "அவைலபிளா", "ஹாஸ்பிடல்", "போன் நம்பர்"):
        assert legacy_ta not in all_tmpl_text, f"Legacy Tamil-script Tanglish word {legacy_ta!r} still in templates!"

    # Verify cancel lookup reply renders cleanly in casual Tanglish (with 'இன்னிக்கி' for today, 'December 15 date-ல' for future)
    checking = render_state_template(templates, "Checking Appointment")
    offer_future = render_state_template(
        templates,
        "Offer Reschedule Or Cancel",
        who="patient ராகுல்-க்கு",
        date=format_date_phrase_for_speech("2026-12-15", reference_date=date(2026, 12, 14), suffix="date-ல"),
    )
    combined = f"{checking} {offer_future}"
    assert "ராகுல்" in combined
    assert "December 15 date-ல" in combined
    assert ("reschedule" in combined.lower() or "மாத்திக்கலாமா" in combined) and "cancel" in combined.lower()
    offer_today = render_state_template(
        templates,
        "Offer Reschedule Or Cancel",
        who="patient ராகுல்-க்கு",
        date=format_date_phrase_for_speech("2026-12-14", reference_date=date(2026, 12, 14), suffix="date-ல"),
    )
    assert "இன்னிக்கி" in offer_today and "December 14" not in offer_today
    assert format_issue_for_speech("tooth pain") == "பல் வலி"
    assert format_issue_for_speech("fever") == "காய்ச்சல்"


def test_date_validation_enforces_today_through_two_days_future_for_booking_and_reschedule() -> None:
    """Dates must be today <= date <= today + 2 days for both new bookings and rescheduling."""
    import re
    from pathlib import Path
    from app.services.conversation_memory import validate_appointment_date

    ref = date(2026, 12, 12)  # Today = Dec 12; valid window = Dec 12, Dec 13, Dec 14
    prompt_text = Path("prompts/system_prompt.txt").read_text(encoding="utf-8")

    # 1. Direct validator boundary checks
    assert validate_appointment_date("2026-12-12", reference_date=ref) == (True, None)
    assert validate_appointment_date("2026-12-13", reference_date=ref) == (True, None)
    assert validate_appointment_date("2026-12-14", reference_date=ref) == (True, None)
    assert validate_appointment_date("2026-12-11", reference_date=ref) == (False, "past")
    assert validate_appointment_date("2026-12-10", reference_date=ref) == (False, "past")
    assert validate_appointment_date("2026-12-15", reference_date=ref) == (False, "too_far")
    assert validate_appointment_date("2026-12-20", reference_date=ref) == (False, "too_far")

    # 2. Month-end / year-end smart rollover (Dec 31 + '1 ஆம் தேதி' / 'January 1' -> 2027-01-01 valid!)
    ref_yearend = date(2026, 12, 31)
    assert _extract_appointment_date("1 ஆம் தேதி", "", reference_date=ref_yearend) == "2027-01-01"
    assert _extract_appointment_date("January 2", "", reference_date=ref_yearend) == "2027-01-02"
    # While same-month past days stay past (Dec 12 + '10 ஆம் தேதி' / 'December 10' / 'நேத்து' -> past!)
    assert _extract_appointment_date("10 ஆம் தேதி", "", reference_date=ref) == "2026-12-10"
    assert _extract_appointment_date("December 10", "", reference_date=ref) == "2026-12-10"
    assert _extract_appointment_date("நேத்து", "", reference_date=ref) == "2026-12-11"
    assert _extract_appointment_date("முந்தாநேத்து", "", reference_date=ref) == "2026-12-10"

    # 3. Booking flow: reject past date politely without storing it
    booking_prior = {
        "intent": "book",
        "booking_for": "self",
        "booking_for_known": True,
        "patient_name": "ராகுல்",
        "patient_age": "28",
        "health_issue": "tooth pain",
        "hospital_introduced": True,
    }
    st_past = build_hospital_memory_state(
        [],
        "நேத்து",
        prior_booking=booking_prior,
        prior_last_assistant="சரிங்க, எந்த டேட்டுக்கு அப்பாயிண்ட்மென்ட் புக் பண்ணணும்?",
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert st_past.appointment_date is None
    assert st_past.action_code == "INVALID_DATE_PAST"
    assert st_past.state_name == "Invalid Past Date"
    assert "December 12" in st_past.fallback_reply and "December 14" in st_past.fallback_reply

    # 4. Booking flow: reject future date > 2 days politely without storing it
    st_far = build_hospital_memory_state(
        [],
        "டிசம்பர் 18",
        prior_booking=booking_prior,
        prior_last_assistant="சரிங்க, எந்த date-க்கு appointment book பண்ணணும்?",
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert st_far.appointment_date is None
    assert st_far.action_code == "INVALID_DATE_TOO_FAR"
    assert st_far.state_name == "Invalid Future Date"
    assert "December 12" in st_far.fallback_reply and "December 14" in st_far.fallback_reply

    # 5a. Booking flow: when caller says TODAY's calendar date (e.g. 'டிசம்பர் 14' when today is Dec 14),
    # AI must respond naturally with 'இன்னிக்கி appointment available-ஆ இருக்கு' instead of repeating 'December 14'!
    st_today = build_hospital_memory_state(
        [],
        "டிசம்பர் 14",
        prior_booking=booking_prior,
        prior_last_assistant="சரிங்க, எந்த date-க்கு appointment book பண்ணணும்?",
        system_prompt_text=prompt_text,
        reference_date=date(2026, 12, 14),
    )
    assert st_today.appointment_date == "2026-12-14"
    assert st_today.action_code == "ASK_PHONE"
    assert "இன்னிக்கி appointment available-ஆ இருக்கு" in st_today.fallback_reply
    assert "December 14" not in st_today.fallback_reply
    assert "phone number" in st_today.fallback_reply.lower()

    # 5b. Booking flow: accept valid future date within 2 days, acknowledge via Date Accepted, and ask phone!
    st_ok = build_hospital_memory_state(
        [],
        "நாளை மறுநாள்",
        prior_booking=booking_prior,
        prior_last_assistant=st_far.fallback_reply,
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert st_ok.appointment_date == "2026-12-14"
    assert st_ok.action_code == "ASK_PHONE"
    assert "December 14" in st_ok.fallback_reply
    assert "phone number" in st_ok.fallback_reply.lower()

    # 6. Reschedule flow: reject > 2 days and past dates, then accept valid 2-day date
    resched_prior = {
        "intent": "reschedule",
        "phone_number": "7010623482",
        "lookup_status": "found",
        "patient_name": "ராகுல்",
        "appointment_date": "2026-12-12",
        "hospital_introduced": True,
    }
    rs_far = build_hospital_memory_state(
        [],
        "அடுத்த வாரம்",
        prior_booking=resched_prior,
        prior_last_assistant="சரிங்க, எந்த புது தேதிக்கு உங்க அப்பாயிண்ட்மென்ட்ட ரீஷெட்யூல் பண்ணணும்னு சொல்றீங்களா?",
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert rs_far.new_appointment_date is None
    assert rs_far.action_code == "INVALID_DATE_TOO_FAR"
    assert rs_far.state_name == "Invalid Future Date"

    rs_past = build_hospital_memory_state(
        [],
        "December 10",
        prior_booking=resched_prior,
        prior_last_assistant=rs_far.fallback_reply,
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert rs_past.new_appointment_date is None
    assert rs_past.action_code == "INVALID_DATE_PAST"
    assert rs_past.state_name == "Invalid Past Date"

    rs_ok = build_hospital_memory_state(
        [],
        "பதினாலாந்தேதி",
        prior_booking=resched_prior,
        prior_last_assistant=rs_past.fallback_reply,
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert rs_ok.new_appointment_date == "2026-12-14"
    assert rs_ok.action_code == "CONFIRM_RESCHEDULE"
    assert "December 14" in rs_ok.fallback_reply


@pytest.mark.asyncio
async def test_user_response_wait_time_env_health_and_ws_silence_prompt() -> None:
    import asyncio
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.services.session_store import get_session_store
    from app.services.ws_voice_service import WsVoiceSession

    class _FakeWs:
        async def send_text(self, _data: str) -> None: ...
        async def send_bytes(self, _data: bytes) -> None: ...
        async def close(self) -> None: ...

    # 1. Verify live .env USER_RESPONSE_WAIT_SECONDS, TTS_SPEAKER_ID, TTS_EMOTION_ID & TTS_VOICE_SPEED match /api/health
    from app.config import reload_env_settings

    cfg = reload_env_settings()
    assert cfg.user_response_wait_seconds >= 0.0
    assert cfg.tts_speaker_id in (0, 1)
    assert cfg.tts_emotion_id in (0, 1)
    assert 0.5 <= cfg.tts_voice_speed <= 2.0
    assert 0.5 <= cfg.tts_length_scale <= 2.0

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["user_response_wait_seconds"] == cfg.user_response_wait_seconds
        assert health["tts_speaker_id"] == cfg.tts_speaker_id
        assert health["tts_emotion_id"] == cfg.tts_emotion_id
        assert health["tts_voice_speed"] == cfg.tts_voice_speed
        assert health["tts_length_scale"] == cfg.tts_length_scale

    # 2. Verify WS user_silence_timeout speaks Silence Prompt without clobbering active booking slot context,
    #    and gracefully ends session on 3rd unanswered silence check!
    events: List[Dict[str, Any]] = []
    sess = WsVoiceSession(session_id="ws-silence-test", websocket=_FakeWs(), settings=cfg)  # type: ignore[arg-type]

    async def _capture(payload: Dict[str, Any]) -> bool:
        events.append(payload)
        return True

    sess.send_event = _capture  # type: ignore[method-assign]
    store = get_session_store()

    try:
        store.load_session("ws-silence-test", reset=True)
        store.save_assistant_turn(
            "ws-silence-test",
            assistant_text="சரிங்க, உங்க பத்து இலக்க போன் நம்பர் சொல்ல முடியுமா?",
            action_code="ASK_PHONE",
            hospital_introduced=True,
            state_name="Ask Phone",
        )

        # Nudge #1 after 5s silence -> polite check-in, keeps session open, preserves ASK_PHONE context
        await sess._run_silence_prompt_turn(
            {
                "type": "user_silence_timeout",
                "turn_id": "silence-1",
                "silence_count": 1,
                "wait_seconds": 5,
                "settings": {"voice_playback": True},
            },
            asyncio.Event(),
        )
        llm_done_1 = next((e for e in events if e.get("type") == "llm_done" and e.get("turn_id") == "silence-1"), None)
        turn_done_1 = next((e for e in events if e.get("type") == "turn_complete" and e.get("turn_id") == "silence-1"), None)
        assert llm_done_1 is not None
        assert llm_done_1.get("is_silence_prompt") is True
        assert llm_done_1.get("clarification") is True
        assert turn_done_1 is not None
        assert turn_done_1.get("audio_via_ws") is True
        assert turn_done_1.get("end_session") is False
        # Session memory must still remember it was asking for phone number!
        rec = store.load_session("ws-silence-test")
        assert rec["last_action_code"] == "ASK_PHONE"

        # Nudge #3 -> polite hangup with end_session=True
        await sess._run_silence_prompt_turn(
            {
                "type": "user_silence_timeout",
                "turn_id": "silence-3",
                "silence_count": 3,
                "wait_seconds": 5,
                "settings": {"voice_playback": True},
            },
            asyncio.Event(),
        )
        turn_done_3 = next((e for e in events if e.get("type") == "turn_complete" and e.get("turn_id") == "silence-3"), None)
        assert turn_done_3 is not None
        assert turn_done_3.get("end_session") is True
        store.session_file_path("ws-silence-test").unlink(missing_ok=True)
    finally:
        await sess.close()


def test_reload_env_settings_hot_reads_env_file_over_stale_os_environ(tmp_path, monkeypatch) -> None:
    """Verify reload_env_settings() always reads updated .env values even if stale os.environ vars exist."""
    from app.config import reload_env_settings

    # Simulate stale exported shell vars from a startup script
    monkeypatch.setenv("TTS_SPEAKER_ID", "0")
    monkeypatch.setenv("TTS_EMOTION_ID", "0")
    monkeypatch.setenv("TTS_VOICE_SPEED", "1.0")
    monkeypatch.setenv("USER_RESPONSE_WAIT_SECONDS", "5")
    monkeypatch.setenv("AI_TITLE", "Old Stale Title")

    temp_env = tmp_path / ".env"
    temp_env.write_text(
        "AI_TITLE=\"Live Hospital AI\"\n"
        "TTS_SPEAKER_ID=1\n"
        "TTS_EMOTION_ID=1\n"
        "TTS_VOICE_SPEED=0.80\n"
        "USER_RESPONSE_WAIT_SECONDS=8\n",
        encoding="utf-8",
    )
    live = reload_env_settings(env_path=temp_env)
    assert live.ai_title == "Live Hospital AI"
    assert live.tts_speaker_id == 1
    assert live.tts_emotion_id == 1
    assert live.tts_voice_speed == 0.80
    assert live.tts_length_scale == 1.25
    assert live.user_response_wait_seconds == 8.0


def test_conversation_log_audit_regressions_all_fixes() -> None:
    """Reproduce and verify every real bug found in logs/conversations.jsonl and logs/sessions/*.json."""
    from pathlib import Path
    from app.services.conversation_memory import format_issue_for_speech
    from app.services.tamil_normalizer import convert_spoken_tamil_numbers_to_digits

    ref = date(2026, 12, 12)
    prompt_text = Path("prompts/system_prompt.txt").read_text(encoding="utf-8")

    # 1. Spoken phone numbers with 'முந்நூறு' (300) and 'three hundred one eighty' (300180)
    assert "6381300180" in convert_spoken_tamil_numbers_to_digits(
        "phone number வந்து அறுவத்தி மூணு எண்பத்தி ஒன்னு முந்நூறு நூத்தி எண்பது."
    )
    assert "6381300180" in convert_spoken_tamil_numbers_to_digits(
        "ஹம் registered phone number வந்து six three eight one three hundred one eighty."
    )

    # 2. 'இன்னிக்கி' & 'twelfth december' must extract today (2026-12-12)
    assert _extract_appointment_date("இன்னிக்கி evening 5 மணிக்கு.", "", reference_date=ref) == "2026-12-12"
    assert _extract_appointment_date("இன்னிக்கி", "", reference_date=ref) == "2026-12-12"
    assert _extract_appointment_date("twelfth december.", "", reference_date=ref) == "2026-12-12"
    assert _extract_appointment_date("என் திங்கக் களம் மிக்க வேண்டும்.", "", reference_date=ref) == "2026-12-14"

    # 3. Parakeet Tamil ordinal STT variants & contextual day in short sentence
    assert _extract_appointment_date("ஆஹ், நான் வந்து பதினேலாந்தேதி december doctor பாக்கணும்.", "", reference_date=ref) == "2026-12-17"
    assert _extract_appointment_date("பதினெஞ்சாந்தேதி", "", reference_date=ref) == "2026-12-15"
    assert _extract_appointment_date("எனக்கு december பதினெஞ்சந்தே.", "", reference_date=ref) == "2026-12-15"
    assert (
        _extract_appointment_date(
            "அதை ஏற்கனவே சொன்னனே 13.",
            "ஓகேங்க, புதுசா எந்த டேட்டுக்கு அப்பாயிண்ட்மென்ட்ட மாத்தணும்னு சொல்றீங்களா?",
            reference_date=ref,
        )
        == "2026-12-13"
    )

    # 4. Verification confirmation ('ஆ, எல்லாம் correct-ஆ இருக்கு.' / 'எல்லாமே பப்பாவா இருக்கு.')
    #    must NEVER overwrite existing health_issue and must confirm cleanly!
    prior_verify = {
        "intent": "book",
        "booking_for": "self",
        "booking_for_known": True,
        "patient_name": "ராகுல்",
        "patient_age": "28",
        "health_issue": "tooth pain",
        "appointment_date": "2026-12-14",
        "phone_number": "7010623482",
        "hospital_introduced": True,
        "verified": True,
    }
    verify_asst = (
        "நான் சொல்ற டீடெயில்ஸ் கரெக்ட்டான்னு செக் பண்ணிக்கோங்க. "
        "உங்க பேரு ராகுல், வயசு 28, பல் வலி பிரச்சனைக்காக டிசம்பர் 14 தேதியில டாக்டர பாக்கணும், போன் நம்பர் 7010623482."
    )
    st_conf1 = build_hospital_memory_state(
        [], "ஆ, எல்லாம் correct-ஆ இருக்கு.", prior_booking=prior_verify, prior_last_assistant=verify_asst,
        system_prompt_text=prompt_text, reference_date=ref,
    )
    assert st_conf1.consultation_reason == "tooth pain"
    assert st_conf1.action_code == "CONFIRM"

    st_conf2 = build_hospital_memory_state(
        [], "எல்லாமே பப்பாவா இருக்கு.", prior_booking=prior_verify, prior_last_assistant=verify_asst,
        system_prompt_text=prompt_text, reference_date=ref,
    )
    assert st_conf2.consultation_reason == "tooth pain"
    assert st_conf2.action_code == "CONFIRM"

    # 5. Rheumatoid, bone pain, fever STT variants + no garbage symptom extraction
    for utter in (
        "அவங்களுக்கு வந்து rumotide problem இருக்கு. so அதனால வந்து regular setup-க்கு வரணும்.",
        "அவங்களுக்கு romot problem இருக்கு. அதனால வந்து regular health checkupக்காக வரணும்.",
        "ரொமோட்டை problem",
        "age 52 பேரு வானும் romeட்டாய்டு.",
    ):
        st_r = build_hospital_memory_state([], utter, system_prompt_text=prompt_text, reference_date=ref)
        assert st_r.consultation_reason == "rheumatoid problem", f"Failed for {utter!r}: got {st_r.consultation_reason!r}"

    st_bone = build_hospital_memory_state([], "அவங்களுக்கே எலும்பு வலிக்குதான்.", system_prompt_text=prompt_text, reference_date=ref)
    assert st_bone.consultation_reason == "bone pain"
    assert format_issue_for_speech("bone pain") == "எலும்பு வலி"

    st_fev1 = build_hospital_memory_state([], "எனக்கு இரும்பல் சளியாக இருக்குது, ஜொர நடிக்கிது.", system_prompt_text=prompt_text, reference_date=ref)
    assert "fever" in (st_fev1.consultation_reason or "") and "cold" in (st_fev1.consultation_reason or "")

    st_fev2 = build_hospital_memory_state([], "எனக்கு கொஞ்சம் காட்சிலா இருக்கு, சளியா இருக்கு.", system_prompt_text=prompt_text, reference_date=ref)
    assert "fever" in (st_fev2.consultation_reason or "") and "cold" in (st_fev2.consultation_reason or "")

    # 6. Name & age extraction regressions ('எம்பேரி ராகுல்', 'வயசு வந்து இரு 52', 'வி பானோ சளி இரும்பல் காய்ச்சல்')
    st_n1 = build_hospital_memory_state([], "எம்பேரி ராகுல் phone number 7010623482.", system_prompt_text=prompt_text, reference_date=ref)
    assert st_n1.patient_name == "ராகுல்"
    assert st_n1.phone_number == "7010623482"

    st_n2 = build_hospital_memory_state([], "அவங்க பேரு பானோ வயசு வந்து இரு 52.", system_prompt_text=prompt_text, reference_date=ref)
    assert st_n2.patient_name == "பானோ"
    assert st_n2.patient_age == "52"

    st_n3 = build_hospital_memory_state(
        [],
        "வி பானோ சளி இரும்பல் காய்ச்சல்.",
        prior_booking={"intent": "book", "booking_for": "self", "booking_for_known": True, "hospital_introduced": True},
        prior_last_assistant="டாக்டர் கன்சல்ட் பண்ண போறவங்களோட டீடெயில்ஸ் கொஞ்சம் சொல்லுங்க.",
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert st_n3.patient_name == "V. பானோ"
    assert "fever" in (st_n3.consultation_reason or "")

    # 7. 'சாரிங்க, எந்த டேட்னு சரியா கேட்கல' must NOT false-trigger is_verify_prev!
    st_unc = build_hospital_memory_state(
        [],
        "ஹலோ",
        prior_booking={"intent": "book", "booking_for": "self", "booking_for_known": True, "patient_name": "ராகுல்", "patient_age": "28", "health_issue": "fever", "hospital_introduced": True},
        prior_last_assistant="சாரிங்க, எந்த டேட்னு சரியா கேட்கல. இன்னைக்கு இருந்து ரெண்டு நாளுக்குள்ள எந்த தேதி வேணும்னு சொல்ல முடியுமா?",
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert st_unc.action_code == "UNCLEAR_DATE"


@pytest.mark.asyncio
async def test_gemma_semantic_intent_self_correction_negation_and_phone_correction(monkeypatch) -> None:
    """Reproduce peer-d7400b1a88b2 & peer-9235986f818e: reschedule->cancel self-correction,
    'reschedule வேண்டாம் confirm-அ cancel', negated wrong phone number, and Gemma JSON NLU."""
    from pathlib import Path

    ref = date(2026, 12, 12)
    prompt_text = Path("prompts/system_prompt.txt").read_text(encoding="utf-8")

    # 1. peer-d7400b1a88b2 Turn 1: mid-sentence self-correction reschedule -> sorry cancel
    u_self_corr = (
        "ஆஹ் actually-ஆ emperor ராகுல் நான் வந்து already ஒரு appointment போட்டிருந்தேன். "
        "fever-க்காக but இப்ப எனக்கு அது better-ஆ fever ஆஹ் feel ஆகுது. "
        "so என்னோட appointment-அ நான் வந்துட்டு reschedule பண்ணிக்கலாம்னு இருக்கேன், sorry ஆஹ் cancel பண்ணிக்கலாம்னு இருக்கேன்."
    )
    st1 = build_hospital_memory_state([], u_self_corr, system_prompt_text=prompt_text, reference_date=ref)
    assert st1.intent == "cancel"
    assert st1.action_code == "ASK_LOOKUP_PHONE"

    # 2. peer-9235986f818e Turn 1: past-tense 'recent-ஆ reschedule-ன்னு பண்ணியிருந்தேன்' + present 'இப்ப cancel பண்ணணும்'
    u_past_resched = (
        "ஆஹ் என் பேரு ராகுல் நான் வந்து fever-க்காக appointment போட்டிருந்தேன் and recent-ஆ வந்து நான் "
        "reschedule-ன்னு பண்ணியிருந்தேன். but எனக்கு வந்து இப்ப இந்த appointment-அ cancel பண்ணணும்"
    )
    st2 = build_hospital_memory_state([], u_past_resched, system_prompt_text=prompt_text, reference_date=ref)
    assert st2.intent == "cancel"
    assert st2.action_code == "ASK_LOOKUP_PHONE"

    # 3. peer-9235986f818e Turn 3: negated wrong phone '1234567890 கிடையாது. sorry 1234567891.' -> MUST pick 1234567891!
    st_ph = build_hospital_memory_state(
        [],
        "ஆஹ் sorry actual-ஆ நான் தான் வந்து மாத்தி number-அ சொல்லிட்டேன். அப்படின்னா 1234567890 கிடையாது. sorry 1234567891.",
        prior_booking={"intent": "cancel", "phone_number": "1234567890", "lookup_status": "not_found", "hospital_introduced": True},
        prior_last_assistant="சாரிங்க, 1234567890 இந்த போன் நம்பர்ல எந்த ஆக்டிவ் அப்பாயிண்ட்மென்ட்டும் இல்ல. புதுசா அப்பாயிண்ட்மென்ட் புக் பண்ணணுமா?",
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert st_ph.intent == "cancel"
    assert st_ph.phone_number == "1234567891"
    assert st_ph.action_code == "CHECK_APPOINTMENT"

    # 4. peer-9235986f818e Turn 5: 'இல்ல எனக்கு reschedule வேண்டாம் confirm-அ cancel பண்ணிடலாம்.'
    #    MUST NOT switch to reschedule or wipe phone! Must immediately EXECUTE_CANCEL!
    found_cancel_prior = {
        "intent": "cancel",
        "phone_number": "1234567891",
        "lookup_status": "found",
        "patient_name": "ராகுள்",
        "appointment_date": "2026-12-13",
        "hospital_introduced": True,
    }
    offer_asst = (
        "உங்க அப்பாயிண்ட்மென்ட் கிடைச்சிருச்சுங்க, பேஷன்ட் ராகுள்-க்கு டிசம்பர் 13 தேதியில இருக்கு. "
        "கேன்சல் பண்றதுக்கு பதிலா வேற டேட்டுக்கு ரீஷெட்யூல் பண்ணிக்கலாமா, இல்ல கன்ஃபார்மா கேன்சல் பண்ணிடலாமா?"
    )
    st_no_resched = build_hospital_memory_state(
        [],
        "ஆஹ், இல்ல எனக்கு reschedule வேண்டாம் confirm-அ cancel பண்ணிடலாம்.",
        prior_booking=found_cancel_prior,
        prior_last_assistant=offer_asst,
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert st_no_resched.intent == "cancel"
    assert st_no_resched.phone_number == "1234567891"
    assert st_no_resched.action_code == "EXECUTE_CANCEL"

    # 5. Gemma semantic intent analyzer trigger & mocked JSON integration
    llm = LlamaCppLLMService()
    assert llm.should_analyze_turn_with_gemma(u_self_corr) is True
    assert llm.should_analyze_turn_with_gemma("ஆஹ், இல்ல எனக்கு reschedule வேண்டாம் confirm-அ cancel பண்ணிடலாம்.") is True
    assert llm.should_analyze_turn_with_gemma("52") is False
    assert llm.should_analyze_turn_with_gemma("7010623482") is False

    async def fake_gemma_intent_post(self, url, *args, **kwargs):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "intent": "cancel",
                                    "decision": "confirm_cancel",
                                    "corrected_phone": "9999999999",  # Not in utterance -> must be safely ignored!
                                }
                            ),
                        }
                    }
                ]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_gemma_intent_post)
    dec = await llm.analyze_user_turn_intent(
        "ஆஹ், இல்ல எனக்கு reschedule வேண்டாம் confirm-அ cancel பண்ணிடலாம்.",
        prior_booking=found_cancel_prior,
        prior_last_assistant=offer_asst,
    )
    assert dec is not None
    assert dec["intent"] == "cancel"
    assert dec["decision"] == "confirm_cancel"

    st_with_gemma = build_hospital_memory_state(
        [],
        "ஆஹ், இல்ல எனக்கு reschedule வேண்டாம் confirm-அ cancel பண்ணிடலாம்.",
        prior_booking=found_cancel_prior,
        prior_last_assistant=offer_asst,
        system_prompt_text=prompt_text,
        reference_date=ref,
        llm_decision=dec,
    )
    assert st_with_gemma.intent == "cancel"
    assert st_with_gemma.action_code == "EXECUTE_CANCEL"
    # Hallucinated 9999999999 must NEVER overwrite verified 1234567891!
    assert st_with_gemma.phone_number == "1234567891"


@pytest.mark.asyncio
async def test_continuous_conversation_gemma_turn_routing_and_session_log_regressions(monkeypatch) -> None:
    """Reproduce exact bugs from peer-738bf33eeb2b.json and peer-53edb5cafec4.json + verify Gemma runs on every spoken turn."""
    from pathlib import Path
    from app.config.prompt_loader import resolve_persona_prompt_text

    prompt_text = resolve_persona_prompt_text(
        Path("prompts/system_prompt.txt").read_text(encoding="utf-8"),
        persona="RECEPTIONIST",
    )
    ref = date(2026, 12, 14)

    # 1. peer-738bf33eeb2b Turn 1: STT heard "ஆமா," as "அம்மா," before "எனக்கு ... என்னுடைய பேரு ராகுல்." -> self, NOT mother!
    st_t1 = build_hospital_memory_state(
        [],
        "அம்மா, எனக்கு அப்பறம் புக் பண்ணும், என்னுடைய பேரு ராகுல்.",
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert st_t1.booking_for == "self"
    assert st_t1.is_third_party is False
    assert st_t1.patient_name == "ராகுல்"

    # 2. peer-738bf33eeb2b Turn 4 & 5: Even if prior state wrongly had booking_for="அம்மா",
    #    saying "அவங்களுக்கு இல்லை எனக்கு" or "appointment எனக்குன்னு சொன்னேன்." MUST flip back to self
    #    and acknowledge the correction instead of blindly repeating Unclear Date!
    wrong_third_party_prior = {
        "intent": "book",
        "booking_for": "அம்மா",
        "booking_for_known": True,
        "is_third_party": True,
        "patient_name": "ராகுல்",
        "patient_age": "28",
        "health_issue": "fever",
        "hospital_introduced": True,
    }
    prev_ask_date_tp = "OK-ங்க, அவங்களுக்கு என்னைக்கு date book பண்ணணும்னு சொல்றீங்களா?"

    st_fix1 = build_hospital_memory_state(
        [],
        "அவங்களுக்கு இல்லை எனக்கு",
        prior_booking=wrong_third_party_prior,
        prior_last_assistant=prev_ask_date_tp,
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert st_fix1.booking_for == "self"
    assert st_fix1.is_third_party is False
    assert st_fix1.action_code == "ASK_DATE"
    assert st_fix1.state_name != "Unclear Date"
    assert "உங்களுக்கு தான்" in st_fix1.fallback_reply
    assert "அவங்களுக்கு" not in st_fix1.fallback_reply

    st_fix2 = build_hospital_memory_state(
        [],
        "appointment எனக்குன்னு சொன்னேன்.",
        prior_booking=wrong_third_party_prior,
        prior_last_assistant=prev_ask_date_tp,
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert st_fix2.booking_for == "self"
    assert st_fix2.is_third_party is False
    assert st_fix2.action_code == "ASK_DATE"
    assert st_fix2.state_name != "Unclear Date"

    # 3. peer-53edb5cafec4 Turn 1: "ஆஹ், என் பேரு ராபல் எனக்கு ஒரு appointment வேணும்."
    #    Name ending in 'பல்' ('ராபல்') must NEVER falsely match 'பல்' (tooth) symptom!
    st_rabal = build_hospital_memory_state(
        [],
        "ஆஹ், என் பேரு ராபல் எனக்கு ஒரு appointment வேணும்.",
        system_prompt_text=prompt_text,
        reference_date=ref,
    )
    assert st_rabal.patient_name == "ராபல்"
    assert st_rabal.consultation_reason is None
    assert st_rabal.action_code in ("DIRECT_GREETING", "ASK_AGE")
    assert "age" in st_rabal.fallback_reply.lower()

    # 4. Gemma turn analyzer must run on EVERY spoken turn (including short 2-3 word replies!)
    #    and send enable_thinking=False + cache_prompt=True + AVAILABLE_STATES from system_prompt.txt!
    assert LlamaCppLLMService.should_analyze_turn_with_gemma("appointment எனக்குன்னு சொன்னேன்.") is True
    assert LlamaCppLLMService.should_analyze_turn_with_gemma("அவங்களுக்கு இல்லை எனக்கு") is True
    assert LlamaCppLLMService.should_analyze_turn_with_gemma("28") is False

    captured_payloads: List[Dict[str, Any]] = []

    async def fake_gemma_turn_post(self, url, *args, **kwargs):
        captured_payloads.append(kwargs.get("json") or {})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "intent": "book",
                                    "booking_for": "self",
                                    "corrected_booking_for": True,
                                    "decision": "correction",
                                    "selected_state": "auto",
                                    "patient_name": None,
                                    "health_issue": None,
                                    "corrected_phone": None,
                                }
                            ),
                        }
                    }
                ]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_gemma_turn_post)
    llm = LlamaCppLLMService()
    dec = await llm.analyze_user_turn_intent(
        "அவங்களுக்கு இல்லை எனக்கு",
        prior_booking=wrong_third_party_prior,
        prior_last_assistant=prev_ask_date_tp,
        system_prompt_text=prompt_text,
    )
    assert dec is not None
    assert dec["booking_for"] == "self"
    assert dec["corrected_booking_for"] is True
    assert captured_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured_payloads[0]["cache_prompt"] is True
    assert "AVAILABLE_STATES:" in captured_payloads[0]["messages"][1]["content"]
    assert "Date Accepted Today" in captured_payloads[0]["messages"][1]["content"]

    # 5. Gemma explicit selected_state from system_prompt.txt (e.g. Hospital Timings) is honored cleanly!
    st_timings = build_hospital_memory_state(
        [],
        "எத்தனை மணி வரைக்கும் இருப்பீங்க?",
        prior_booking=wrong_third_party_prior,
        prior_last_assistant=prev_ask_date_tp,
        system_prompt_text=prompt_text,
        reference_date=ref,
        llm_decision={"intent": "keep", "booking_for": "keep", "decision": "hospital_timings", "selected_state": "Hospital Timings"},
    )
    assert st_timings.state_name == "Hospital Timings"
    assert st_timings.action_code == "TIMINGS"







