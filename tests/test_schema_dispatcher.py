"""Tests for Schema-Driven Tool Dispatch, Session State Management, and Self-Verification."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.config.persona_tools import PersonaToolsRegistry
from app.config.prompt_loader import PromptManager
from app.config.settings import Settings
from app.main import create_app
from app.services.dual_memory import DualMemoryManager
from app.services.llm_service import LlamaCppLLMService
from app.services.system_ops_service import (
    EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
    EXECUTION_MODE_HUMAN_IN_THE_LOOP,
)
from app.services.tool_dispatcher import validate_tool_arguments


def _make_llm(tmp_path: Path) -> LlamaCppLLMService:
    real_tools = Settings().project_root / "tools_config.json"
    tmp_tools = tmp_path / "tools_config.json"
    tmp_tools.write_text(real_tools.read_text(encoding="utf-8"), encoding="utf-8")

    settings = Settings(
        _env_file=None,
        persona="GENERAL_ASSISTANT",
        tools_config_file=str(tmp_tools),
        memory_store_dir=str(tmp_path / "memory"),
        dual_memory_enabled=True,
    )
    dm = DualMemoryManager(settings=settings, store_dir=tmp_path / "memory")
    return LlamaCppLLMService(
        settings,
        PromptManager(settings),
        tools_registry=PersonaToolsRegistry(settings=settings, config_path=tmp_tools),
        dual_memory=dm,
    )


def _mock_draft_llm_response(subject: str, body: str) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "choices": [{"message": {"content": f"Subject: {subject}\nBody:\n{body}"}}]
    }
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    client.post = AsyncMock(return_value=resp)
    return client


def test_json_schema_capabilities_and_argument_validator(tmp_path: Path) -> None:
    llm = _make_llm(tmp_path)
    caps = {c["name"]: c for c in llm.dispatcher.get_capabilities_schema("GENERAL_ASSISTANT")}
    assert {
        "get_system_metrics",
        "request_command_execution",
        "draft_email",
        "recall_email_draft",
        "check_email",
        "send_email",
    }.issubset(set(caps.keys()))

    # Each capability exposes JSON Schema parameters, output_schema, state_keys, and handler
    assert caps["draft_email"]["handler"] == "local_email_draft"
    assert "draft_id" in caps["draft_email"]["output_schema"]["properties"]
    assert "active_draft_id" in caps["draft_email"]["state_keys"]["writes"]
    assert "active_draft_id" in caps["recall_email_draft"]["state_keys"]["reads"]
    assert "draft_id" in caps["send_email"]["parameters_schema"]["properties"]

    # JSON Schema validator: coercions, required fields, enums
    v_ok = validate_tool_arguments(
        caps["recall_email_draft"]["parameters_schema"],
        {"draft_id": "42", "action": "RECALL", "query": "planned leave"},
    )
    assert v_ok.ok is True
    assert v_ok.normalized_args["draft_id"] == 42
    assert v_ok.normalized_args["action"] == "recall"

    v_missing = validate_tool_arguments(caps["draft_email"]["parameters_schema"], {})
    assert v_missing.ok is False
    assert any("topic" in err for err in v_missing.errors)

    v_bad_enum = validate_tool_arguments(
        caps["recall_email_draft"]["parameters_schema"],
        {"action": "destroy_everything"},
    )
    assert v_bad_enum.ok is False


@pytest.mark.asyncio
async def test_session_state_stores_draft_id_revises_in_place_and_hydrates_send(tmp_path: Path) -> None:
    llm = _make_llm(tmp_path)
    sid = "schema-draft-lifecycle"

    # 1. Dispatch `draft_email` -> stores `draft_id` in SessionStateManager
    c1 = _mock_draft_llm_response(
        "Planned Leave Request - Feb 5 & 6",
        "Dear Manager,\nI would like to request planned leave for February 5th and 6th.\nThank you.",
    )
    with patch("app.services.llm_service.httpx.AsyncClient", return_value=c1):
        d1 = await llm.dispatcher.dispatch_tool_call(
            "draft_email",
            {"topic": "planned leave for Feb 5 and 6 to manager"},
            user_text="next month Feb 5 and 6 planned leave email draft பண்ணு",
            session_id=sid,
        )
    assert d1 is not None
    assert d1.kind == "email_draft_created"
    draft_id_1 = d1.output_metadata["draft_id"]
    assert isinstance(draft_id_1, int)
    assert d1.verification is not None and d1.verification.passed is True

    st = llm.session_state_manager.get_state(sid)
    assert st.active_draft_id == draft_id_1
    assert st.draft_flow_status == "drafted"
    assert draft_id_1 in st.drafts_by_id
    assert f"saved_draft_id={draft_id_1}" in llm.session_state_manager.format_state_summary_for_llm(sid)

    # 2. Revise existing draft -> Self-Verification binds existing `draft_id` & updates IN-PLACE (zero duplicate!)
    c2 = _mock_draft_llm_response(
        "Planned Leave Request - Feb 5 & 6 (Short)",
        "Dear Manager,\nRequesting planned leave on Feb 5 and 6. Handover will be complete.\nRegards.",
    )
    with patch("app.services.llm_service.httpx.AsyncClient", return_value=c2):
        d2 = await llm.dispatcher.dispatch_tool_call(
            "draft_email",
            {"topic": "make the planned leave email shorter"},
            user_text="இன்னும் கொஞ்சம் shorter-ஆ மாத்தி draft பண்ணு",
            session_id=sid,
        )
    assert d2 is not None
    assert d2.output_metadata["draft_id"] == draft_id_1
    assert "in_place_revision_draft_id_bound" in (d2.verification.checks_run if d2.verification else [])

    # 3. Hold draft -> status becomes 'held', draft_id preserved in state
    held = await llm.dispatcher.dispatch_tool_call(
        "recall_email_draft",
        {"action": "hold"},
        user_text="இப்போதைக்கு அப்படியே வச்சிரு",
        session_id=sid,
    )
    assert held is not None and held.kind == "saved_email_draft_held"
    assert llm.session_state_manager.get_state(sid).draft_flow_status == "held"
    assert llm.session_state_manager.get_state(sid).active_draft_id == draft_id_1

    # 4. Send via `send_email` passing ONLY `draft_id` + `to` (omitting subject/body!) ->
    #    Self-Verification hydrates full Subject + Body from Session State before n8n dispatch!
    mock_send_resp = MagicMock()
    mock_send_resp.status_code = 200
    mock_send_resp.json.return_value = {
        "schema_version": "1.0",
        "ok": True,
        "tool": "send_email",
        "channel": "email",
        "action": "send",
        "status": "sent",
        "summary": "Sent cleanly",
        "count": 1,
        "items": [],
        "data": {"to": "rahulonline4@gmail.com"},
        "error": None,
    }
    send_client = MagicMock()
    send_client.__aenter__ = AsyncMock(return_value=send_client)
    send_client.__aexit__ = AsyncMock(return_value=False)
    send_client.request = AsyncMock(return_value=mock_send_resp)

    with patch("app.services.n8n_webhook_service.httpx.AsyncClient", return_value=send_client):
        sent = await llm.dispatcher.dispatch_tool_call(
            "send_email",
            {"draft_id": draft_id_1, "to": "Rahul online 4 gmail dot come"},
            user_text="ஓகே Rahul online 4 gmail dot come",
            session_id=sid,
        )
    assert sent is not None and sent.kind == "n8n_webhook_result"
    assert sent.event_payload["ok"] is True
    assert sent.verification is not None and "hydrated_full_draft_from_state" in sent.verification.checks_run
    sent_params = send_client.request.call_args.kwargs["json"]["params"]
    assert sent_params["to"] == "rahulonline4@gmail.com"
    assert sent_params["subject"] == "Planned Leave Request - Feb 5 & 6 (Short)"
    assert "Handover will be complete" in sent_params["body"]
    assert llm.session_state_manager.get_state(sid).draft_flow_status == "sent"


@pytest.mark.asyncio
async def test_self_verification_reroutes_duplicate_draft_and_check_email_misroutes(tmp_path: Path) -> None:
    llm = _make_llm(tmp_path)
    sid = "self-verify-reroute-session"

    # Seed one saved draft in session state
    saved = llm.dual_memory.episodic.save_email_draft(
        session_id=sid,
        subject="Planned Leave Request - Feb 5th and 6th",
        body="Dear Manager,\nI would like to formally request planned leave for Feb 5th and 6th.\nThank you.",
        topic_hint="planned leave manager",
    )
    llm.session_state_manager.record_draft(sid, saved, status="held")

    # 1. If LLM mistakenly calls `draft_email` on a recall utterance -> Self-Verification REROUTES to `recall_email_draft`!
    res = await llm.dispatcher.dispatch_tool_call(
        "draft_email",
        {"topic": "email 1 send request"},
        user_text="ஓகே நான் already draft பண்ணி வச்ச email ஞாபகம் இருக்கா அதை இப்போ send பண்ணணும்.",
        session_id=sid,
    )
    assert res is not None
    assert res.tool_name == "recall_email_draft"
    assert res.kind == "saved_email_draft_recalled"
    assert res.output_metadata["draft_id"] == saved.draft_id
    assert "Planned Leave Request - Feb 5th and 6th" in res.reply_text

    # 2. If LLM mistakenly calls `check_email` on a saved-draft recall query -> Self-Verification REROUTES to `recall_email_draft`!
    res2 = await llm.dispatcher.dispatch_tool_call(
        "check_email",
        {"unread_only": True},
        user_text="கொஞ்ச நேரத்துக்கு முன்னாடி draft பண்ண சொன்ன email ஞாபகம் இருக்கா?",
        session_id=sid,
    )
    assert res2 is not None
    assert res2.tool_name == "recall_email_draft"
    assert res2.kind == "saved_email_draft_recalled"
    assert res2.output_metadata["draft_id"] == saved.draft_id

    # 3. Post-generation Self-Verification rejects off-topic hallucinated draft and replaces with aligned fallback!
    bad_client = _mock_draft_llm_response(
        "Weekend Cycling Meetup",
        "Hey buddy, let us go cycling around the park this Sunday morning!",
    )
    with patch("app.services.llm_service.httpx.AsyncClient", return_value=bad_client):
        fixed_draft = await llm.generate_email_draft(
            "என் manager-க்கு sick leave email draft பண்ணி வை",
            history=[],
            session_id="drift-check-session",
        )
    assert "Cycling" not in fixed_draft.text
    assert "Sick Leave Request" in fixed_draft.text

    # 4. Command permission Self-Verification enforces read-only autonomous vs. write HITL
    ro_res = await llm.dispatcher.dispatch_tool_call(
        "request_command_execution",
        {"command": "uname -s", "action_summary": "Check OS kernel", "category": "system_command"},
        user_text="what OS am I running?",
        session_id=sid,
    )
    assert ro_res is not None
    assert ro_res.execution_mode == EXECUTION_MODE_AUTONOMOUS_READ_ONLY
    assert ro_res.verification is not None and "verified_readonly_autonomous" in ro_res.verification.checks_run

    w_dir = tmp_path / "verify_hitl_only"
    w_res = await llm.dispatcher.dispatch_tool_call(
        "request_command_execution",
        {"command": f"mkdir -p {w_dir}", "action_summary": "Create folder", "category": "directory_operation"},
        user_text=f"create folder {w_dir}",
        session_id=sid,
    )
    assert w_res is not None
    assert w_res.execution_mode == EXECUTION_MODE_HUMAN_IN_THE_LOOP
    assert w_res.kind == "command_approval_request"
    assert not w_dir.exists()
    assert w_res.verification is not None and "verified_write_requires_hitl_approval" in w_res.verification.checks_run


def test_tool_capabilities_and_session_state_rest_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        caps_resp = client.get("/api/tools/capabilities")
        assert caps_resp.status_code == 200
        caps_data = caps_resp.json()
        assert caps_data["ok"] is True
        cap_names = {c["name"] for c in caps_data["capabilities"]}
        assert {"get_system_metrics", "request_command_execution", "draft_email", "recall_email_draft", "check_email", "send_email"}.issubset(cap_names)

        st_resp = client.get("/api/tools/state/demo-state-session")
        assert st_resp.status_code == 200
        st_data = st_resp.json()
        assert st_data["ok"] is True
        assert st_data["state"]["session_id"] == "demo-state-session"
        assert st_data["state"]["draft_flow_status"] == "idle"


@pytest.mark.asyncio
async def test_live_log_277_294_exact_draft_sent_numeric_dates_and_subject_only_recall(tmp_path: Path) -> None:
    """Reproduces the exact live log [277]-[294]:
    1. Draft -> Tamil 'அப்டேட் பண்ணிக்கோ' updates IN-PLACE (no duplicate).
    2. Tamil 'வச்சுக்கோ கொஞ்சம் நேரம் கழிச்சு' holds cleanly (no duplicate).
    3. Even with an unrelated older 'default' draft containing 'ragul' + 'fifth and sixth' in SQLite:
       - Recall reads ONLY the subject line aloud (not full body) while displaying full draft on screen.
       - Asking to read the whole draft reads the FULL body aloud.
       - Giving 'Ragul official inbox gmail dot com' sends the EXACT recalled February 6th to February 10th draft
         with numerical dates (NEVER the stale 'fifth and sixth' draft!).
    """
    from app.services.llm_service import normalize_email_numbers_to_digits

    assert normalize_email_numbers_to_digits("Planned Leave Request - February fifth to tenth") == (
        "Planned Leave Request - February 5th to 10th"
    )
    assert normalize_email_numbers_to_digits("Planned Leave Request - fifth and sixth") == (
        "Planned Leave Request - 5th and 6th"
    )

    llm = _make_llm(tmp_path)
    sid = "ws-live-277-294"

    # Seed an unrelated stale draft from another session mentioning 'ragul' and 'fifth and sixth'
    stale = llm.dual_memory.episodic.save_email_draft(
        session_id="default",
        subject="Planned Leave Request - fifth and sixth",
        body="Dear Manager, I would like to request planned leave for fifth and sixth.",
        to_addr="ragulonline4@gmail.com",
        topic_hint="ragul official inbox fifth and sixth planned leave",
    )
    assert stale.draft_id >= 1

    # [277] Create initial Planned Leave draft in active session
    c1 = _mock_draft_llm_response(
        "Planned Leave Request",
        "Dear Manager,\nI would like to formally request a planned leave for [Start Date] to [End Date].\nThank you.",
    )
    with patch("app.services.llm_service.httpx.AsyncClient", return_value=c1):
        r1 = await llm.dispatch_preflight_turn(
            "Planned Leave எடுக்கணும். சோ அதனால அதுக்காக ஒரு planned leave request email வந்து draft பண்ணி வை.",
            session_id=sid,
            history=[],
        )
    assert r1 is not None and r1["kind"] == "email_draft_created"
    active_id = r1["output_metadata"]["draft_id"]

    # [279] Update dates with Tamil 'அப்டேட் பண்ணிக்கோ' -> updates SAME draft_id IN-PLACE (zero duplicate!)
    c2 = _mock_draft_llm_response(
        "Planned Leave Request - February sixth to February tenth",
        "Dear Manager,\nI would like to formally request a planned leave from February sixth to February tenth. "
        "I will ensure all my urgent tasks are completed before my leave begins.\nThank you.",
    )
    with patch("app.services.llm_service.httpx.AsyncClient", return_value=c2):
        r2 = await llm.dispatch_preflight_turn(
            "ஓகே சோ நீ draft பண்ண Email இல்லை Start date endate இருக்குல்ல, so அதில் வந்து Start date வந்து February 6th endate வந்து February 10th அதை அப்டேட் பண்ணிக்கோ.",
            session_id=sid,
            history=[{"role": "assistant", "content": r1["reply_text"]}],
        )
    assert r2 is not None and r2["kind"] == "email_draft_created"
    assert r2["output_metadata"]["draft_id"] == active_id
    # Ordinal words converted to consistent numerical format!
    assert "February 6th to February 10th" in r2["output_metadata"]["subject"]
    assert "February 6th to February 10th" in r2["output_metadata"]["body"]

    # [280] Hold with 'வச்சுக்கோ கொஞ்சம் நேரம் கழிச்சு' -> holds cleanly WITHOUT creating duplicate!
    r3 = await llm.dispatch_preflight_turn(
        "ஓகே இந்த email draft ஓகே சோ இப்போதைக்கு இது அப்படியே வச்சுக்கோ கொஞ்சம் நேரம் கழிச்சு நம்ம send பண்ணிக்கலாம்.",
        session_id=sid,
        history=[{"role": "assistant", "content": r2["reply_text"]}],
    )
    assert r3 is not None and r3["kind"] == "saved_email_draft_held"
    assert r3["output_metadata"]["draft_id"] == active_id

    # [293] Normal recall -> screen shows full Subject + Body, but SPOKEN output reads ONLY the Subject line!
    r4 = await llm.dispatch_preflight_turn(
        "ஓகே சோ நான் already draft பண்ண சொன்ன email உனக்கு ஞாபகம் இருக்கா.",
        session_id=sid,
        history=[],
    )
    assert r4 is not None and r4["kind"] == "saved_email_draft_recalled"
    assert r4["output_metadata"]["draft_id"] == active_id
    assert r4["output_metadata"]["read_full_content"] is False
    # Screen display has full body
    assert "February 6th to February 10th" in r4["reply_text"]
    assert "urgent tasks are completed" in r4["reply_text"]
    # Spoken TTS reads ONLY the subject line (NOT the whole body!)
    assert "Planned Leave Request - February 6th to February 10th" in r4["spoken_text"]
    assert "urgent tasks are completed" not in r4["spoken_text"]

    # Explicit full-draft read request -> NOW spoken TTS reads the full body!
    r4_full = await llm.dispatch_preflight_turn(
        "அந்த draft email-ஐ முழுசா படிச்சு காமி.",
        session_id=sid,
        history=[{"role": "assistant", "content": r4["reply_text"]}],
    )
    assert r4_full is not None and r4_full["kind"] == "saved_email_draft_recalled"
    assert r4_full["output_metadata"]["draft_id"] == active_id
    assert r4_full["output_metadata"]["read_full_content"] is True
    assert "urgent tasks are completed" in r4_full["spoken_text"]

    # [294] User speaks recipient address -> MUST send exact recalled draft (February 6th to February 10th),
    #       NEVER the stale 'default' draft ('fifth and sixth')!
    mock_send_resp = MagicMock()
    mock_send_resp.status_code = 200
    mock_send_resp.json.return_value = {
        "schema_version": "1.0",
        "ok": True,
        "tool": "send_email",
        "channel": "email",
        "action": "send",
        "status": "sent",
        "summary": 'Email sent to ragulofficialinbox@gmail.com with subject "Planned Leave Request - February 6th to February 10th".',
        "count": 1,
        "items": [],
        "data": {"to": "ragulofficialinbox@gmail.com", "subject": "Planned Leave Request - February 6th to February 10th"},
        "error": None,
    }
    send_client = MagicMock()
    send_client.__aenter__ = AsyncMock(return_value=send_client)
    send_client.__aexit__ = AsyncMock(return_value=False)
    send_client.request = AsyncMock(return_value=mock_send_resp)

    with patch("app.services.n8n_webhook_service.httpx.AsyncClient", return_value=send_client):
        r5 = await llm.dispatch_preflight_turn(
            "ஓகே அன்பு email address வந்து Ragul official inbox gmail dot com.",
            session_id=sid,
            history=[{"role": "assistant", "content": r4_full["reply_text"]}],
        )
    assert r5 is not None and r5["kind"] == "n8n_webhook_result"
    assert r5["event_payload"]["ok"] is True
    sent_params = send_client.request.call_args.kwargs["json"]["params"]
    assert sent_params["to"] == "ragulofficialinbox@gmail.com"
    assert sent_params["subject"] == "Planned Leave Request - February 6th to February 10th"
    assert "February 6th to February 10th" in sent_params["body"]
    assert "fifth and sixth" not in sent_params["subject"]
    assert "fifth and sixth" not in sent_params["body"]


def test_pure_nlp_intent_entity_parser_and_schema_intent_mapping(tmp_path: Path) -> None:
    """Verify NLP is strictly used for intent parsing & entity extraction, and maps via JSON Schema."""
    from app.services.intent_entity_parser import IntentEntityParser

    llm = _make_llm(tmp_path)
    parser = IntentEntityParser()

    # 1. System metrics intent + entities -> maps to `get_system_metrics`
    p_time = parser.parse("ஆ இப்ப டைம் என்ன?")
    assert p_time.intent == "system_metrics"
    assert p_time.entities["metrics"] == ["time"]
    assert llm.tools_registry.resolve_tool_by_intent(p_time.intent)["name"] == "get_system_metrics"  # type: ignore[index]

    # 2. Check email with Tamil sender phrasing ('Google-ல இருந்து') -> maps to `check_email`
    p_chk = parser.parse("ஆமா Google-ல இருந்து ஏதாச்சும் மெயில் வந்திருக்கான்னு எனக்கு செக் பண்ணி சொல்லு.")
    assert p_chk.intent == "check_email"
    assert p_chk.entities["sender"] == "Google"
    assert llm.tools_registry.resolve_tool_by_intent(p_chk.intent)["name"] == "check_email"  # type: ignore[index]

    # 3. Draft / Hold / Recall / Read / Recipient / Confirm intents map via JSON Schema `intents`
    p_draft = parser.parse("Planned Leave எடுக்கணும். என் manager-க்கு ஒரு email draft பண்ணி வை.")
    assert p_draft.intent == "draft_email"
    assert p_draft.entities["recipient_hint"] == "manager"
    assert llm.tools_registry.resolve_tool_by_intent(p_draft.intent)["name"] == "draft_email"  # type: ignore[index]

    p_hold = parser.parse("இப்போதைக்கு இது அப்படியே வச்சுக்கோ.", has_active_draft=True)
    assert p_hold.intent == "hold_email_draft"
    assert llm.tools_registry.resolve_tool_by_intent(p_hold.intent)["name"] == "recall_email_draft"  # type: ignore[index]

    p_read = parser.parse("அந்த draft-ஐ முழுசா படிச்சு காமி", has_active_draft=True)
    assert p_read.intent == "read_email_draft"
    assert p_read.entities["read_full_content"] is True
    assert llm.tools_registry.resolve_tool_by_intent(p_read.intent)["name"] == "recall_email_draft"  # type: ignore[index]

    p_rec = parser.parse("ஓகே email address வந்து Ragul official inbox gmail dot com.", has_active_draft=True)
    assert p_rec.intent == "provide_email_recipient"
    assert p_rec.entities["to"] == "ragulofficialinbox@gmail.com"
    assert llm.tools_registry.resolve_tool_by_intent(p_rec.intent)["name"] == "send_email"  # type: ignore[index]

    p_appr = parser.parse("எஸ்.", has_pending_approval=True)
    assert p_appr.intent == "approval_response"
    assert p_appr.entities["decision"] == "approve"

    p_chat = parser.parse("Python-ல decorator எப்படி work ஆகுது?")
    assert p_chat.intent == "general_chat"
    assert p_chat.entities == {}

    # 4. Dry-run REST endpoint `/api/tools/parse` parses without mutating state
    app = create_app()
    with TestClient(app) as client:
        resp = client.post("/api/tools/parse", json={"message": "Google-ல இருந்து மெயில் வந்திருக்கா செக் பண்ணு", "session_id": "dry-parse-1"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["parsed"]["intent"] == "check_email"
        assert data["parsed"]["entities"]["sender"] == "Google"
        assert data["matched_tool"] == "check_email"


