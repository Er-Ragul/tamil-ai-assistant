"""Tests for standardized n8n Email workflow, voice function calling, and /api/features webhooks CRUD."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.config.persona_tools import PersonaToolsRegistry
from app.config.prompt_loader import PromptManager
from app.config.settings import Settings
from app.main import create_app
from app.services.ledger_auth import hash_ledger_password
from app.services.llm_service import LlamaCppLLMService
from app.services.n8n_webhook_service import (
    N8N_CONTRACT_VERSION,
    build_standard_n8n_request,
    execute_n8n_webhook,
    extract_email_params_from_text,
    get_n8n_approval_manager,
    match_n8n_webhook_for_text,
)


def test_email_n8n_workflow_json_is_valid_and_complete() -> None:
    wf_path = Settings().project_root / "n8n_api" / "email-check-workflow.json"
    assert wf_path.is_file()
    wf = json.loads(wf_path.read_text(encoding="utf-8"))
    node_names = {n["name"] for n in wf["nodes"]}
    assert {
        "Webhook - Check Email",
        "Parse Standard Request",
        "Auth Failed?",
        "Gmail - Get Messages",
        "Format Standard Response",
        "Respond Standard JSON",
        "Webhook - Send Email",
        "Parse Send Email Request",
        "Send Validation Failed?",
        "Gmail - Send Message",
        "Format Send Email Response",
        "Respond Send Email JSON",
    }.issubset(node_names)


def test_standard_contract_request_and_email_param_extraction() -> None:
    wh = {
        "tool_name": "check_email",
        "display_name": "Check Email",
        "channel": "email",
        "action": "check",
        "default_params": {"folder": "INBOX", "unread_only": True, "limit": 5},
    }
    params = extract_email_params_from_text("Check my last 3 unread emails from Ragul about invoice")
    assert params["limit"] == 3
    assert params["unread_only"] is True
    assert params["sender"].lower() == "ragul"
    assert "invoice" in params["query"].lower()

    req = build_standard_n8n_request(wh, user_text="check mail", params=params, session_id="ws-1")
    assert req["schema_version"] == N8N_CONTRACT_VERSION
    assert req["tool"] == "check_email"
    assert req["channel"] == "email"
    assert req["action"] == "check"
    assert req["params"]["limit"] == 3
    assert req["meta"]["locale"] == "ta-IN"


@pytest.mark.asyncio
async def test_voice_check_email_and_hitl_whatsapp_webhook(tmp_path: Path) -> None:
    real_tools = Settings().project_root / "tools_config.json"
    tmp_tools = tmp_path / "tools_config.json"
    tmp_tools.write_text(real_tools.read_text(encoding="utf-8"), encoding="utf-8")

    settings = Settings(_env_file=None, persona="GENERAL_ASSISTANT", tools_config_file=str(tmp_tools))
    reg = PersonaToolsRegistry(settings=settings, config_path=tmp_tools)
    llm = LlamaCppLLMService(settings, PromptManager(settings), tools_registry=reg)

    # 1. Add a Human-in-the-Loop WhatsApp webhook using the same Standard Contract
    reg.upsert_n8n_webhook(
        {
            "tool_name": "send_whatsapp",
            "display_name": "Send WhatsApp Message",
            "channel": "whatsapp",
            "action": "send",
            "endpoint_url": "http://127.0.0.1:5678/webhook/ai-whatsapp-send",
            "execution_mode": "human_in_the_loop",
            "trigger_keywords": ["whatsapp", "வாட்ஸ்அப்"],
            "default_params": {"recipient": "", "message": ""},
        },
        persona="GENERAL_ASSISTANT",
    )

    mock_email_resp = MagicMock()
    mock_email_resp.status_code = 200
    mock_email_resp.json.return_value = {
        "schema_version": "1.0",
        "ok": True,
        "tool": "check_email",
        "channel": "email",
        "action": "check",
        "status": "success",
        "count": 2,
        "items": [
            {"id": "1", "from": "AWS Billing <billing@aws.com>", "subject": "Monthly Invoice", "unread": True},
            {"id": "2", "from": "Ragul <ragul@example.com>", "subject": "Project Update", "unread": True},
        ],
    }

    mock_wa_resp = MagicMock()
    mock_wa_resp.status_code = 200
    mock_wa_resp.json.return_value = {
        "schema_version": "1.0",
        "ok": True,
        "tool": "send_whatsapp",
        "channel": "whatsapp",
        "action": "send",
        "status": "sent",
        "summary": "WhatsApp message delivered.",
        "count": 1,
        "items": [],
    }

    client_ctx = MagicMock()
    client_ctx.__aenter__ = AsyncMock(return_value=client_ctx)
    client_ctx.__aexit__ = AsyncMock(return_value=False)
    client_ctx.request = AsyncMock(side_effect=[mock_email_resp, mock_wa_resp])

    sid = "n8n-voice-test"
    get_n8n_approval_manager().clear_session(sid)

    with patch("app.services.n8n_webhook_service.httpx.AsyncClient", return_value=client_ctx):
        # A. Autonomous Read-Only `check_email` executes immediately without approval!
        email_turn = await llm.handle_system_ops_turn("இன்னைக்கு ஏதாச்சும் unread email வந்துருக்கா?", session_id=sid)
        assert email_turn is not None
        assert email_turn["kind"] == "n8n_webhook_result"
        assert email_turn["execution_mode"] == "autonomous_read_only"
        assert email_turn["event_payload"]["count"] == 2
        assert "AWS Billing" in email_turn["spoken_text"]
        assert "Monthly Invoice" in email_turn["spoken_text"]
        assert client_ctx.request.call_count == 1

        # B. Human-in-the-Loop `send_whatsapp` MUST stage approval and NOT call n8n yet!
        wa_propose = await llm.handle_system_ops_turn("Ragul-க்கு WhatsApp message அனுப்பு", session_id=sid)
        assert wa_propose is not None
        assert wa_propose["kind"] == "command_approval_request"
        assert wa_propose["execution_mode"] == "human_in_the_loop"
        assert client_ctx.request.call_count == 1  # Still NOT called!

        # C. Explicit consent executes the staged WhatsApp webhook!
        wa_exec = await llm.handle_system_ops_turn("ஆமா, run பண்ணுங்க", session_id=sid)
        assert wa_exec is not None
        assert wa_exec["kind"] == "n8n_webhook_result"
        assert wa_exec["event_payload"]["ok"] is True
        assert client_ctx.request.call_count == 2


def test_features_webhooks_crud_api_and_auth_gate(tmp_path: Path) -> None:
    real_tools = Settings().project_root / "tools_config.json"
    tmp_tools = tmp_path / "tools_config.json"
    tmp_tools.write_text(real_tools.read_text(encoding="utf-8"), encoding="utf-8")

    pw_hash = hash_ledger_password("FeaturesPass123", iterations=50_000)
    tmp_settings = Settings(_env_file=None, tools_config_file=str(tmp_tools), ledger_password_hash=pw_hash)
    tmp_reg = PersonaToolsRegistry(settings=tmp_settings, config_path=tmp_tools)

    app = create_app()
    with (
        patch("app.api.routes._get_live_ledger_auth_config", return_value=(pw_hash, "test-secret", 3600)),
        patch("app.api.routes.get_persona_tools_registry", return_value=tmp_reg),
        TestClient(app) as client,
    ):
        # 1. Unauthenticated rejected
        assert client.get("/api/features/webhooks").status_code == 401

        # 2. Login via /api/features/login
        login = client.post("/api/features/login", json={"password": "FeaturesPass123"})
        assert login.status_code == 200 and login.json()["authenticated"] is True

        # 3. List includes default `check_email` + standard contract examples
        listed = client.get("/api/features/webhooks").json()
        assert listed["ok"] is True
        assert listed["contract_version"] == N8N_CONTRACT_VERSION
        assert any(w["tool_name"] == "check_email" for w in listed["webhooks"])

        # 4. Add Telegram webhook
        created = client.post(
            "/api/features/webhooks",
            json={
                "tool_name": "send_telegram",
                "display_name": "Send Telegram",
                "channel": "telegram",
                "action": "send",
                "endpoint_url": "http://127.0.0.1:5678/webhook/ai-telegram",
                "execution_mode": "human_in_the_loop",
                "trigger_keywords": ["telegram", "டெலிகிராம்"],
                "default_params": {"chat_id": "", "message": ""},
            },
        )
        assert created.status_code == 200
        assert any(w["tool_name"] == "send_telegram" for w in created.json()["webhooks"])

        # 5. Modify Telegram webhook URL
        updated = client.put(
            "/api/features/webhooks/send_telegram",
            json={
                "tool_name": "send_telegram",
                "display_name": "Send Telegram Updated",
                "channel": "telegram",
                "action": "send",
                "endpoint_url": "http://192.168.1.8:5678/webhook/ai-telegram-v2",
                "execution_mode": "human_in_the_loop",
                "trigger_keywords": ["telegram", "டெலிகிராம்"],
                "default_params": {"chat_id": "123", "message": ""},
            },
        )
        assert updated.status_code == 200
        assert updated.json()["webhook"]["endpoint_url"] == "http://192.168.1.8:5678/webhook/ai-telegram-v2"

        # 6. Delete Telegram webhook
        deleted = client.delete("/api/features/webhooks/send_telegram")
        assert deleted.status_code == 200
        assert not any(w["tool_name"] == "send_telegram" for w in deleted.json()["webhooks"])


def test_email_speech_sanitization_and_date_edge_case() -> None:
    from app.services.n8n_webhook_service import N8nWebhookResult, format_n8n_result_for_speech
    from app.services.system_ops_service import detect_readonly_metric_request

    res = N8nWebhookResult(
        ok=True,
        request_id="req-clean",
        tool="check_email",
        display_name="Check Email",
        channel="email",
        action="check",
        status="success",
        summary="",
        count=2,
        items=[
            {"id": "1", "from": "noreply@github.com", "subject": "Re: [URGENT] 🔥 PR #42 &amp; Security Alert — https://github.com/a/b"},
            {"id": "2", "from": "\"HDFC Bank\" <alerts@hdfcbank.net>", "subject": "YOUR UPI OTP &amp; STATEMENT READY!!!"},
        ],
    )
    _, spoken = format_n8n_result_for_speech(res)
    assert "Github" in spoken
    assert "PR 42 & Security Alert" in spoken
    assert "https://" not in spoken
    assert "&amp;" not in spoken
    assert "🔥" not in spoken
    assert "Your UPI OTP & statement ready" in spoken

    # Verify live-log Tanglish date phrasing triggers autonomous read-only date metric
    detected = detect_readonly_metric_request("இப்போ date-ன்னு?")
    assert detected is not None and "date" in detected[0]


@pytest.mark.asyncio
async def test_email_drafting_never_hijacked_by_check_email_or_nlp(tmp_path: Path) -> None:
    real_tools = Settings().project_root / "tools_config.json"
    tmp_tools = tmp_path / "tools_config.json"
    tmp_tools.write_text(real_tools.read_text(encoding="utf-8"), encoding="utf-8")

    settings = Settings(_env_file=None, persona="GENERAL_ASSISTANT", tools_config_file=str(tmp_tools))
    reg = PersonaToolsRegistry(settings=settings, config_path=tmp_tools)
    llm = LlamaCppLLMService(settings, PromptManager(settings), tools_registry=reg)

    # Even if a user manually adds bare "email"/"mail" keywords in /features, drafting MUST NEVER trigger check_email!
    webhooks = reg.list_n8n_webhooks("GENERAL_ASSISTANT")
    webhooks_with_bare = [{**w, "trigger_keywords": ["email", "mail", "மெயில்", *(w.get("trigger_keywords") or [])]} for w in webhooks]

    drafting_utterances = [
        "ஆஹ் எனக்கு வந்து ஒரு email draft பண்ணி தெரியாது. actual-ஆ எனக்கு வந்து சிக்லிவ் எடுக்கணும். நாளைக்கு so அதுக்கு வந்து ஒரு email short-ஆ draft பண்ணி குடு.",
        "இல்ல நான் வந்து email எழுத சொன்னேன். உனக்கு check பண்ண சொல்ல எனக்கு வந்து ஜோரம் அடிக்குது, so அதுக்காக ஒரு email எழுதி கொடு அப்படின்னு சொன்னேன்.",
        "Project update பத்தி ஒரு short email draft பண்ணி குடு",
        "Formal email எப்படி எழுதணும்?",
        "Client-க்கு ஒரு apology email உருவாக்கி குடு",
        "Don't check my email, write a leave email instead",
    ]
    for utt in drafting_utterances:
        assert match_n8n_webhook_for_text(utt, webhooks) is None, f"Unexpected webhook match for {utt!r}"
        assert match_n8n_webhook_for_text(utt, webhooks_with_bare) is None, f"Bare-keyword webhook hijacked {utt!r}"
        sys_res = await llm.handle_system_ops_turn(utt, session_id="draft-check")
        assert sys_res is None, f"handle_system_ops_turn hijacked drafting utterance {utt!r}: {sys_res}"
        nlp_ctx = llm.state_processor.process_turn(utt, persona="GENERAL_ASSISTANT")
        assert nlp_ctx.detected_state == "General Chat", f"NLP misclassified drafting as {nlp_ctx.detected_state!r}"
        msgs = llm.build_messages(utt, state_context=nlp_ctx)
        assert "[NLP_STATE_CONTEXT" not in msgs[-1]["content"], "General Chat should not inject restrictive NLP context"

    # Genuine email check requests MUST still trigger check_email!
    check_utterances = [
        "ஆஹ் எனக்கு என்னென்ன emails இன்னைக்கு வந்திருக்குன்னு கொஞ்சம் check பண்ணி சொல்ல முடியுமா?",
        "இன்னைக்கு ஏதாச்சும் unread email வந்துருக்கா?",
        "Check my last 3 emails from Ragul",
        "inbox-ல புது mail இருக்கா?",
        "last 5 emails சொல்லு",
    ]
    for utt in check_utterances:
        wh = match_n8n_webhook_for_text(utt, webhooks)
        assert wh is not None and wh["tool_name"] == "check_email", f"Failed to match check_email for {utt!r}"

    # Multi-word questions starting with "Hello" must NOT be hijacked as Greeting
    nlp_hi_q = llm.state_processor.process_turn("Hello, Python-ல decorator எப்படி work ஆகுது?", persona="GENERAL_ASSISTANT")
    assert nlp_hi_q.detected_state == "General Chat"
    assert nlp_hi_q.focused_llm_context == ""


@pytest.mark.asyncio
async def test_single_pass_native_tool_parser_and_hitl_gate(tmp_path: Path) -> None:
    from app.services.llm_service import _could_be_tool_call_prefix, parse_native_llm_tool_call

    allowed = {"get_system_metrics", "request_command_execution", "check_email", "send_whatsapp"}

    # 1. Zero-delay flush for Tamil/normal chat; clean detection for all 3 Gemma/Python/JSON tool formats
    assert _could_be_tool_call_prefix("நிச்சயமாக", allowed) is False
    assert _could_be_tool_call_prefix("Subject: Sick Leave", allowed) is False
    assert _could_be_tool_call_prefix("get_system", allowed) is True
    assert _could_be_tool_call_prefix("check_email{", allowed) is True

    assert parse_native_llm_tool_call('get_system_metrics{metrics:[<|"|>time<|"|>]}', allowed) == (
        "get_system_metrics",
        {"metrics": ["time"]},
    )
    assert parse_native_llm_tool_call("get_system_metrics(metrics=['cpu', 'ram'])", allowed) == (
        "get_system_metrics",
        {"metrics": ["cpu", "ram"]},
    )
    assert parse_native_llm_tool_call(
        'request_command_execution{command: "mkdir ~/hello", action_summary: "Create hello", category: "directory_operation"}',
        allowed,
    ) == (
        "request_command_execution",
        {"command": "mkdir ~/hello", "action_summary": "Create hello", "category": "directory_operation"},
    )
    assert parse_native_llm_tool_call("unknown_tool(x=1)", allowed) is None

    # 2. Native `execute_llm_tool_call` + deterministic Python HITL gate (zero NLP middleware!)
    real_tools = Settings().project_root / "tools_config.json"
    tmp_tools = tmp_path / "tools_config.json"
    tmp_tools.write_text(real_tools.read_text(encoding="utf-8"), encoding="utf-8")

    settings = Settings(_env_file=None, persona="GENERAL_ASSISTANT", tools_config_file=str(tmp_tools), nlp_state_processor_enabled=False)
    reg = PersonaToolsRegistry(settings=settings, config_path=tmp_tools)
    llm = LlamaCppLLMService(settings, PromptManager(settings), tools_registry=reg)
    sid = "native-tool-hitl-test"

    # Build messages has ZERO [NLP_STATE_CONTEXT] injection
    msgs = llm.build_messages("நாளைக்கு sick leave எடுக்க ஒரு email draft பண்ணி குடு")
    assert "[NLP_STATE_CONTEXT" not in msgs[-1]["content"]

    # Autonomous metrics via native tool call
    m_res = await llm.execute_llm_tool_call("get_system_metrics", {"metrics": ["time"]}, user_text="time?", session_id=sid)
    assert m_res is not None and m_res["kind"] == "system_metrics"

    # HITL command staged (NEVER executed) -> then approved deterministically via Python HITL gate
    target_dir = tmp_path / "native_approved_dir"
    stage_res = await llm.execute_llm_tool_call(
        "request_command_execution",
        {"command": f"mkdir {target_dir}", "action_summary": "Create dir", "category": "directory_operation"},
        user_text="create dir",
        session_id=sid,
    )
    assert stage_res is not None and stage_res["kind"] == "command_approval_request"
    assert f"mkdir -p {target_dir}" in stage_res["event_payload"]["command"]
    assert not target_dir.exists()

    # Unrelated turn passes straight through Python HITL gate (does NOT execute!)
    assert await llm.handle_pending_hitl_approval_turn("Python-னா என்ன?", session_id=sid) is None
    assert not target_dir.exists()

    # Explicit consent executes deterministically
    exec_res = await llm.handle_pending_hitl_approval_turn("ஆமா run பண்ணுங்க", session_id=sid)
    assert exec_res is not None and exec_res["kind"] == "command_executed"
    assert target_dir.is_dir()

    # 3. Native few-shot demos MUST NEVER contain fake "count: 0" / "no unread emails" replies
    demos = llm._build_native_tool_few_shot({"get_system_metrics", "check_email", "request_command_execution"})
    demo_blob = json.dumps(demos, ensure_ascii=False)
    assert '"count":0' not in demo_blob
    assert "புது unread emails எதுவும் இல்லைங்க" not in demo_blob

    # 4. Silence-prompt filler is stripped from history so multi-turn context stays crisp
    noisy_hist = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "வணக்கம்!"},
        {"role": "assistant", "content": "ஹலோ, லைன்ல இருக்கீங்களா? சொல்லுங்க, நான் கேட்டுட்டு தான் இருக்கேன்."},
    ]
    built = llm.build_messages("இப்போ time என்ன?", history=noisy_hist)
    assert not any("லைன்ல இருக்கீங்களா" in m["content"] for m in built)


@pytest.mark.asyncio
async def test_send_email_normalization_validation_and_n8n_dispatch(tmp_path: Path) -> None:
    from app.services.n8n_webhook_service import normalize_spoken_email_addresses

    # 1. Spoken & Tamil email address normalization
    assert normalize_spoken_email_addresses("ragul at gmail dot com") == ("ragul@gmail.com", [])
    assert normalize_spoken_email_addresses("ragul அட் ஜிமெயில் டாட் காம்") == ("ragul@gmail.com", [])
    assert normalize_spoken_email_addresses("alice@acme.io, bob at acme dot io") == ("alice@acme.io, bob@acme.io", [])
    assert normalize_spoken_email_addresses("யாருக்கும் இல்ல") == ("", [])
    assert normalize_spoken_email_addresses("none") == ("", [])
    assert normalize_spoken_email_addresses("not_an_email") == ("", ["not_an_email"])

    # 2. Validation guard & n8n Standard v1.0 dispatch via `execute_llm_tool_call("send_email", ...)`
    real_tools = Settings().project_root / "tools_config.json"
    tmp_tools = tmp_path / "tools_config.json"
    tmp_tools.write_text(real_tools.read_text(encoding="utf-8"), encoding="utf-8")

    settings = Settings(_env_file=None, persona="GENERAL_ASSISTANT", tools_config_file=str(tmp_tools), nlp_state_processor_enabled=False)
    reg = PersonaToolsRegistry(settings=settings, config_path=tmp_tools)
    llm = LlamaCppLLMService(settings, PromptManager(settings), tools_registry=reg)
    assert reg.is_tool_permitted("send_email", "GENERAL_ASSISTANT")

    mock_send_resp = MagicMock()
    mock_send_resp.status_code = 200
    mock_send_resp.json.return_value = {
        "schema_version": "1.0",
        "ok": True,
        "tool": "send_email",
        "channel": "email",
        "action": "send",
        "status": "sent",
        "summary": 'Email sent to manager@company.com (CC: hr@company.com) with subject "Sick Leave Request".',
        "count": 1,
        "items": [{"id": "msg-99", "to": "manager@company.com", "cc": "hr@company.com", "bcc": "", "subject": "Sick Leave Request"}],
        "data": {"id": "msg-99", "to": "manager@company.com", "cc": "hr@company.com", "bcc": "", "subject": "Sick Leave Request"},
        "error": None,
    }
    client_ctx = MagicMock()
    client_ctx.__aenter__ = AsyncMock(return_value=client_ctx)
    client_ctx.__aexit__ = AsyncMock(return_value=False)
    client_ctx.request = AsyncMock(return_value=mock_send_resp)

    with patch("app.services.n8n_webhook_service.httpx.AsyncClient", return_value=client_ctx):
        # Missing To MUST NOT call n8n — must ask for To, Cc, Bcc
        missing_to = await llm.execute_llm_tool_call(
            "send_email",
            {"to": "", "cc": "", "bcc": "", "subject": "Sick Leave Request", "body": "Dear Manager, I have fever."},
            user_text="send it",
            session_id="mail-send-1",
        )
        assert missing_to is not None and missing_to["kind"] == "command_clarification"
        assert "To" in missing_to["spoken_text"] and "Cc" in missing_to["spoken_text"]
        assert client_ctx.request.call_count == 0

        # Hallucinated/unverified To address NOT spoken by user MUST be blocked and ask for To, Cc, Bcc!
        hallucinated = await llm.execute_llm_tool_call(
            "send_email",
            {"to": "user@example.com", "cc": "team@example.com", "bcc": "", "subject": "Sick Leave Request", "body": "Dear Manager, I have fever."},
            user_text="ஆமா, இந்த content சூப்பரா இருக்கு. இத அனுப்பிடு",
            session_id="mail-send-1",
            history=[
                {"role": "user", "content": "நாளைக்கு sick leave-க்கு email draft பண்ணி குடு"},
                {"role": "assistant", "content": "Subject: Sick Leave Request. Dear Manager, I have fever. இந்த draft ஓகேவா?"},
            ],
        )
        assert hallucinated is not None and hallucinated["kind"] == "command_clarification"
        assert "To" in hallucinated["spoken_text"] and "Cc" in hallucinated["spoken_text"] and "Bcc" in hallucinated["spoken_text"]
        assert client_ctx.request.call_count == 0

        # Valid spoken To + Cc + Tamil "none" Bcc dispatches cleanly to n8n!
        sent = await llm.execute_llm_tool_call(
            "send_email",
            {
                "to": "manager at company dot com",
                "cc": "hr@company.com",
                "bcc": "யாருக்கும் இல்ல",
                "subject": "Sick Leave Request",
                "body": "Dear Manager, I have fever today. Please approve my leave.",
            },
            user_text="To manager at company dot com, Cc hr@company.com, Bcc யாரும் இல்ல",
            session_id="mail-send-1",
        )
        assert sent is not None and sent["kind"] == "n8n_webhook_result"
        assert sent["event_payload"]["ok"] is True
        assert sent["event_payload"]["status"] == "sent"
        assert client_ctx.request.call_count == 1
        sent_json = client_ctx.request.call_args.kwargs["json"]
        assert sent_json["tool"] == "send_email"
        assert sent_json["params"]["to"] == "manager@company.com"
        assert sent_json["params"]["cc"] == "hr@company.com"
        assert sent_json["params"]["bcc"] == ""
        assert sent_json["params"]["subject"] == "Sick Leave Request"

        # Exact live-log regression: Parakeet Tamil STT writes "2" for "To" and Tamil script for name
        # ("okay 2 வந்துட்டு ஆஹ் ராகுல் online 4 at gmail dot com. so cc and bcc எதுவும் இல்ல only 2 மட்டும் தான்.")
        # -> MUST NOT be blocked by anti-hallucination guard, and sends immediately with To only (cc="", bcc="")!
        sent_to_only = await llm.execute_llm_tool_call(
            "send_email",
            {
                "to": "ragulonline4@gmail. com",
                "cc": "",
                "bcc": "",
                "subject": "Hi சூரியன்",
                "body": "Hi சூரியன், எப்படி இருக்க? எல்லாம் நல்லா போகுதா? விரைவில் பேசலாம்.",
            },
            user_text="okay 2 வந்துட்டு ஆஹ் ராகுல் online 4 at gmail dot com. so cc and bcc எதுவும் இல்ல only 2 மட்டும் தான்.",
            session_id="mail-send-live-log",
            history=[
                {"role": "user", "content": "ஆஹ் இல்ல, hi friend-க்கு பதிலா hi சூரியன் போட்டுக்கோ மத்த mail content-எல்லாம் correct-ஆ இருக்கு."},
                {"role": "assistant", "content": "Subject: Hi சூரியன், எப்படி இருக்க? எல்லாம் நல்லா போகுதா? விரைவில் பேசலாம்."},
                {"role": "user", "content": "ஹம் ok, correct-ஆ இருக்கு."},
                {"role": "assistant", "content": "To email address சொல்லுங்க; Cc இல்ல Bcc தேவைப்பட்டா அதையும் சொல்லுங்க."},
            ],
        )
        assert sent_to_only is not None and sent_to_only["kind"] == "n8n_webhook_result"
        assert sent_to_only["event_payload"]["ok"] is True
        assert client_ctx.request.call_count == 2
        sent_to_only_params = client_ctx.request.call_args.kwargs["json"]["params"]
        assert sent_to_only_params["to"] == "ragulonline4@gmail.com"
        assert sent_to_only_params["cc"] == ""
        assert sent_to_only_params["bcc"] == ""





