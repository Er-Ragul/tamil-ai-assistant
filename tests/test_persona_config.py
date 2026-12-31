"""Tests for dynamic `.env` PERSONA switching, unified `system_prompt.txt`, and `tools_config.json`."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient

from app.config.persona_tools import PersonaToolsRegistry
from app.config.prompt_loader import PromptManager, parse_persona_sections, resolve_persona_prompt_text
from app.config.settings import PROJECT_ROOT, Settings
from app.main import create_app
from app.services.booking_tool_service import execute_persona_tool
from app.services.conversation_memory import parse_state_templates
from app.services.llm_service import LlamaCppLLMService


def test_persona_env_alias_and_settings_validation() -> None:
    assert Settings(persona="REPTIONIST").persona == "RECEPTIONIST"
    assert Settings(persona="receptionist").persona == "RECEPTIONIST"
    assert Settings(persona="hospital_receptionist").persona == "RECEPTIONIST"
    assert Settings(persona="assistant").persona == "GENERAL_ASSISTANT"
    assert Settings(persona="tutor").persona == "TAMIL_TUTOR"
    assert Settings(persona="lab_desk").persona == "LAB_DESK"
    assert Settings(persona="").persona == "RECEPTIONIST"


def test_unified_system_prompt_adapts_dynamically_by_persona() -> None:
    raw = (PROJECT_ROOT / "prompts" / "system_prompt.txt").read_text(encoding="utf-8")
    common, sections = parse_persona_sections(raw)

    assert "Tamil" in common or "தமிழ்" in common
    assert "RECEPTIONIST" in sections
    assert "GENERAL_ASSISTANT" in sections
    assert "TAMIL_TUTOR" in sections

    rec_prompt = resolve_persona_prompt_text(raw, persona="REPTIONIST")
    gen_prompt = resolve_persona_prompt_text(raw, persona="GENERAL_ASSISTANT")
    tutor_prompt = resolve_persona_prompt_text(raw, persona="TAMIL_TUTOR")

    # Receptionist stays lean in system_prompt.txt while its 40+ state templates live in dedicated states_config.json
    assert "hospital booking receptionist" in rec_prompt.lower() or "Rahul Multi Speciality Hospital" in rec_prompt
    assert "book_appointment" in rec_prompt
    assert "ROLE: Friendly, encouraging spoken Tamil & Tanglish language tutor" not in rec_prompt

    # Non-hospital personas inherit [COMMON] Tamil standard and NEVER hospital booking instructions
    assert "Tamil" in gen_prompt or "தமிழ்" in gen_prompt
    assert "book_appointment" not in gen_prompt

    assert "Tamil" in tutor_prompt or "தமிழ்" in tutor_prompt
    assert "book_appointment" not in tutor_prompt

    # Template parser reads dedicated states_config.json scoped strictly to the active persona
    rec_templates = parse_state_templates(raw, persona="RECEPTIONIST")
    gen_templates = parse_state_templates(raw, persona="GENERAL_ASSISTANT")
    assert "Booking Appointment" in rec_templates
    assert "Date Accepted Today" in rec_templates
    assert "Booking Appointment" not in gen_templates
    assert "Greeting" in gen_templates
    assert any("Hospital" in g for g in rec_templates.get("Greeting", []))
    assert all("Hospital" not in g for g in gen_templates.get("Greeting", []))

    # Plain single-persona prompt (no [PERSONA: ...] headers) passes through verbatim
    plain = "நீங்கள் ஒரு நூலக உதவியாளர்."
    assert resolve_persona_prompt_text(plain, persona="RECEPTIONIST") == plain

    # PromptManager + LLM service honor explicit Settings(persona=...)
    rec_llm = LlamaCppLLMService(
        settings=Settings(persona="RECEPTIONIST"),
        prompt_manager=PromptManager(settings=Settings(persona="RECEPTIONIST")),
        tools_registry=PersonaToolsRegistry(settings=Settings(persona="RECEPTIONIST")),
    )
    gen_llm = LlamaCppLLMService(
        settings=Settings(persona="GENERAL_ASSISTANT"),
        prompt_manager=PromptManager(settings=Settings(persona="GENERAL_ASSISTANT")),
        tools_registry=PersonaToolsRegistry(settings=Settings(persona="GENERAL_ASSISTANT")),
    )
    assert rec_llm.is_hospital_booking_prompt() is True
    assert gen_llm.is_hospital_booking_prompt() is False


def test_persona_tools_registry_permissions_and_authorization() -> None:
    registry = PersonaToolsRegistry(
        settings=Settings(
            persona="RECEPTIONIST",
            booking_api_url="http://127.0.0.1:5678/webhook/book-appointment",
            cancel_appointment_api_url="http://127.0.0.1:5678/webhook/cancel-appointment",
        )
    )

    rec_tools = registry.get_permitted_tool_names("REPTIONIST")
    assert set(rec_tools) == {
        "book_appointment",
        "check_appointment",
        "reschedule_appointment",
        "cancel_appointment",
        "revoke_cancellation",
    }
    assert registry.is_hospital_booking_persona("REPTIONIST") is True
    assert registry.is_tool_permitted("book_appointment", "RECEPTIONIST") is True
    assert (
        registry.resolve_tool_endpoint(
            "book_appointment",
            persona="RECEPTIONIST",
            settings=registry.settings,
        )
        == "http://127.0.0.1:5678/webhook/book-appointment"
    )

    # Non-hospital personas have zero appointment tools permitted
    assert registry.get_permitted_tool_names("GENERAL_ASSISTANT") == []
    assert registry.get_permitted_tools("GENERAL_ASSISTANT") == []
    assert registry.is_hospital_booking_persona("GENERAL_ASSISTANT") is False
    assert registry.is_tool_permitted("book_appointment", "GENERAL_ASSISTANT") is False
    assert registry.get_tool_spec("book_appointment", "GENERAL_ASSISTANT") is None

    assert registry.get_permitted_tool_names("TAMIL_TUTOR") == []
    assert registry.is_hospital_booking_persona("TAMIL_TUTOR") is False

    # Direct execution of an unauthorized tool is blocked before any HTTP call
    blocked_res = asyncio.run(
        execute_persona_tool(
            "book_appointment",
            {"patient_name": "ரவி", "phone_number": "7010623482"},
            persona="GENERAL_ASSISTANT",
            registry=registry,
        )
    )
    assert blocked_res.ok is False
    assert blocked_res.status == "unauthorized_tool"

    # LLM wrapper also blocks unauthorized tool invocation cleanly
    gen_settings = Settings(persona="GENERAL_ASSISTANT")
    gen_llm = LlamaCppLLMService(
        settings=gen_settings,
        prompt_manager=PromptManager(settings=gen_settings),
        tools_registry=PersonaToolsRegistry(settings=gen_settings),
    )
    llm_blocked = asyncio.run(
        gen_llm.invoke_booking_tool({"patient_name": "ரவி", "phone_number": "7010623482"})
    )
    assert llm_blocked.ok is False
    assert llm_blocked.status == "unauthorized_tool"


def test_custom_persona_dynamic_n8n_tool_calling_end_to_end(tmp_path: Path) -> None:
    n8n_received: List[Dict[str, Any]] = []
    llm_requests: List[Dict[str, Any]] = []
    llm_turn_counter = {"n": 0}

    class MockN8nHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            n8n_received.append({"path": self.path, "body": json.loads(raw)})
            body = json.dumps(
                {"status": "ready", "report_name": "Blood Sugar", "result": "Normal"}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    class MockLlamaHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            req_json = json.loads(raw)
            llm_requests.append(req_json)
            llm_turn_counter["n"] += 1

            if llm_turn_counter["n"] == 1:
                # 1st call: return tool call for permitted tool `check_lab_report`
                resp = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_lab_1",
                                        "type": "function",
                                        "function": {
                                            "name": "check_lab_report",
                                            "arguments": json.dumps(
                                                {"phone_number": "7010623482", "test_type": "Blood Sugar"}
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            elif llm_turn_counter["n"] == 2:
                # 2nd call: natural Tanglish confirmation after tool output
                resp = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "உங்க Blood Sugar report ready-ஆ இருக்குங்க, result normal-ஆ வந்திருக்கு.",
                            }
                        }
                    ]
                }
            else:
                # 3rd call (test unauthorized tool attempt by LLM)
                resp = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_forbidden_1",
                                        "type": "function",
                                        "function": {
                                            "name": "book_appointment",
                                            "arguments": json.dumps({"phone_number": "7010623482"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }

            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    n8n_srv = HTTPServer(("127.0.0.1", 0), MockN8nHandler)
    llama_srv = HTTPServer(("127.0.0.1", 0), MockLlamaHandler)
    n8n_port = n8n_srv.server_address[1]
    llama_port = llama_srv.server_address[1]

    t_n8n = threading.Thread(target=n8n_srv.serve_forever, daemon=True)
    t_llama = threading.Thread(target=llama_srv.serve_forever, daemon=True)
    t_n8n.start()
    t_llama.start()

    try:
        tools_cfg_path = tmp_path / "tools_config.json"
        tools_cfg_path.write_text(
            json.dumps(
                {
                    "version": "1.0",
                    "default_persona": "LAB_DESK",
                    "personas": {
                        "LAB_DESK": {
                            "display_name": "Lab Report Desk",
                            "hospital_booking_mode": False,
                            "enabled_tools": ["check_lab_report"],
                            "tools": {
                                "check_lab_report": {
                                    "action": "check_lab_report",
                                    "endpoint_url": f"http://127.0.0.1:{n8n_port}/webhook/check-lab-report",
                                    "schema": {
                                        "type": "function",
                                        "function": {
                                            "name": "check_lab_report",
                                            "description": "Check patient lab report status via n8n webhook.",
                                            "parameters": {
                                                "type": "object",
                                                "properties": {
                                                    "phone_number": {"type": "string"},
                                                    "test_type": {"type": "string"},
                                                },
                                                "required": ["phone_number"],
                                            },
                                        },
                                    },
                                }
                            },
                        }
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        cfg = Settings(
            persona="LAB_DESK",
            tools_config_file=str(tools_cfg_path),
            llama_cpp_base_url=f"http://127.0.0.1:{llama_port}",
        )
        registry = PersonaToolsRegistry(settings=cfg, config_path=tools_cfg_path)
        llm = LlamaCppLLMService(
            settings=cfg,
            prompt_manager=PromptManager(settings=cfg),
            tools_registry=registry,
        )

        assert llm.is_hospital_booking_prompt() is False
        assert registry.get_permitted_tool_names() == ["check_lab_report"]

        # 1) Permitted tool call succeeds end-to-end
        result = asyncio.run(
            llm.run_dynamic_persona_tool_turn(
                "என்னோட Blood Sugar report ready-ஆ? நம்பர் 7010623482",
                session_id="lab-sess-1",
            )
        )
        assert result is not None
        reply, tool_res = result
        assert "Blood Sugar" in reply
        assert tool_res is not None
        assert tool_res.ok is True
        assert tool_res.action == "check_lab_report"

        # Verify Gemma received ONLY `check_lab_report` in its `tools` array
        sent_tool_names = [t["function"]["name"] for t in llm_requests[0]["tools"]]
        assert sent_tool_names == ["check_lab_report"]

        # Verify n8n webhook received the exact payload with persona metadata
        assert len(n8n_received) == 1
        assert n8n_received[0]["path"] == "/webhook/check-lab-report"
        assert n8n_received[0]["body"]["phone_number"] == "7010623482"
        assert n8n_received[0]["body"]["persona"] == "LAB_DESK"
        assert n8n_received[0]["body"]["tool_name"] == "check_lab_report"

        # 2) Unauthorized tool call attempted by LLM is strictly blocked (0 extra n8n hits!)
        blocked = asyncio.run(
            llm.run_dynamic_persona_tool_turn(
                "appointment book பண்ணுங்க",
                session_id="lab-sess-2",
            )
        )
        assert blocked is not None
        _blocked_reply, blocked_tool = blocked
        assert blocked_tool is not None
        assert blocked_tool.ok is False
        assert blocked_tool.status == "unauthorized_tool"
        assert len(n8n_received) == 1  # No HTTP call was made to n8n!
    finally:
        n8n_srv.shutdown()
        llama_srv.shutdown()
        n8n_srv.server_close()
        llama_srv.server_close()


def test_rest_api_personas_health_and_prompt_metadata() -> None:
    from app.config.persona_tools import get_persona_tools_registry

    app = create_app()
    client = TestClient(app)
    expected_persona = get_persona_tools_registry().get_active_persona()
    expected_tools = get_persona_tools_registry().get_permitted_tool_names(expected_persona)

    personas_res = client.get("/api/personas")
    assert personas_res.status_code == 200
    pdata = personas_res.json()
    assert pdata["active_persona"] == expected_persona
    assert pdata["permitted_tools"] == expected_tools
    assert "RECEPTIONIST" in pdata["prompt_personas"]
    assert "GENERAL_ASSISTANT" in pdata["prompt_personas"]
    assert "TAMIL_TUTOR" in pdata["prompt_personas"]

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    hdata = health_res.json()
    assert hdata["persona"] == expected_persona
    assert "RECEPTIONIST" in hdata["available_personas"]
    assert hdata["permitted_tools"] == expected_tools

    prompt_res = client.get("/api/prompt")
    assert prompt_res.status_code == 200
    prdata = prompt_res.json()
    assert prdata["active_persona"] == expected_persona
    assert "RECEPTIONIST" in prdata["available_personas"]
    assert prdata["permitted_tools"] == expected_tools


def test_ws_greeting_and_silence_obey_general_assistant_and_plain_prompt(tmp_path, monkeypatch) -> None:
    """Regression test: PERSONA=GENERAL_ASSISTANT (with unified OR plain prompt) MUST NEVER greet as Rahul Hospital."""
    import app.services.ws_voice_service as ws_mod
    from app.services.session_store import SessionBookingStore
    from app.services.ws_voice_service import WsVoiceSession

    class _FakeWs:
        async def send_text(self, _data: str) -> None: ...
        async def send_bytes(self, _data: bytes) -> None: ...
        async def close(self) -> None: ...

    async def _run() -> None:
        # 1. Unified system_prompt.txt with PERSONA=GENERAL_ASSISTANT and AI_TITLE="TONY"
        gen_cfg = Settings(persona="GENERAL_ASSISTANT", ai_title="TONY")
        gen_llm = LlamaCppLLMService(
            settings=gen_cfg,
            prompt_manager=PromptManager(settings=gen_cfg),
            tools_registry=PersonaToolsRegistry(settings=gen_cfg),
        )
        store = SessionBookingStore(sessions_dir=tmp_path)

        monkeypatch.setattr(ws_mod, "reload_env_settings", lambda: gen_cfg)
        monkeypatch.setattr(ws_mod, "get_llm_service", lambda: gen_llm)
        monkeypatch.setattr(ws_mod, "get_session_store", lambda: store)

        events: List[Dict[str, Any]] = []
        sess = WsVoiceSession(session_id="ws-gen-greet", websocket=_FakeWs(), settings=gen_cfg)  # type: ignore[arg-type]

        async def _capture(payload: Dict[str, Any]) -> bool:
            events.append(payload)
            return True

        sess.send_event = _capture  # type: ignore[method-assign]
        try:
            await sess._run_greeting_turn(
                {"type": "start_greeting", "turn_id": "g-gen-1", "settings": {"voice_playback": False}},
                asyncio.Event(),
            )
            llm_done = next(e for e in events if e.get("type") == "llm_done")
            assert "TONY" in llm_done["text"]
            assert "Rahul" not in llm_done["text"]
            assert "Hospital" not in llm_done["text"]
            assert "appointment" not in llm_done["text"].lower()
            # Must NOT create a hospital booking session file for GENERAL_ASSISTANT
            assert not store.session_file_path("ws-gen-greet").exists()

            # Silence prompt also stays cleanly within GENERAL_ASSISTANT (no hospital templates)
            events.clear()
            await sess._run_silence_prompt_turn(
                {"type": "user_silence", "turn_id": "s-gen-1", "silence_count": 1, "settings": {"voice_playback": False}},
                asyncio.Event(),
            )
            sil_done = next(e for e in events if e.get("type") == "llm_done")
            assert "Hospital" not in sil_done["text"]
            assert "appointment" not in sil_done["text"].lower()
        finally:
            await sess.close()

        # 2. Plain single-persona prompt (like default_assistant.txt with NO State: Greeting)
        plain_file = tmp_path / "plain_general.txt"
        plain_file.write_text(
            "You are a friendly Tamil conversational assistant. Answer everyday questions warmly.",
            encoding="utf-8",
        )
        plain_cfg = Settings(persona="GENERAL_ASSISTANT", ai_title="TONY", system_prompt_file=str(plain_file))
        plain_llm = LlamaCppLLMService(
            settings=plain_cfg,
            prompt_manager=PromptManager(settings=plain_cfg),
            tools_registry=PersonaToolsRegistry(settings=plain_cfg),
        )
        # parse_state_templates MUST NOT inherit hospital Greeting defaults for plain non-hospital prompts!
        assert "Greeting" not in parse_state_templates(plain_file.read_text(encoding="utf-8"))

        monkeypatch.setattr(ws_mod, "reload_env_settings", lambda: plain_cfg)
        monkeypatch.setattr(ws_mod, "get_llm_service", lambda: plain_llm)

        events2: List[Dict[str, Any]] = []
        sess2 = WsVoiceSession(session_id="ws-plain-greet", websocket=_FakeWs(), settings=plain_cfg)  # type: ignore[arg-type]

        async def _capture2(payload: Dict[str, Any]) -> bool:
            events2.append(payload)
            return True

        sess2.send_event = _capture2  # type: ignore[method-assign]
        try:
            await sess2._run_greeting_turn(
                {"type": "start_greeting", "turn_id": "g-plain-1", "settings": {"voice_playback": False}},
                asyncio.Event(),
            )
            llm_done2 = next(e for e in events2 if e.get("type") == "llm_done")
            assert "TONY" in llm_done2["text"]
            assert "Rahul" not in llm_done2["text"]
            assert "Hospital" not in llm_done2["text"]
            assert "ராகுல்" not in llm_done2["text"]
            assert "அப்பாயிண்ட்மென்ட்" not in llm_done2["text"]
        finally:
            await sess2.close()

    asyncio.run(_run())
