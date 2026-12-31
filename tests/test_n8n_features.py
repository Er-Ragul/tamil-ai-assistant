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

