"""Tests for Autonomous Read-Only system metrics and Human-in-the-Loop command execution."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.config.persona_tools import PersonaToolsRegistry
from app.config.prompt_loader import PromptManager
from app.config.settings import Settings
from app.main import create_app
from app.services.llm_service import LlamaCppLLMService
from app.services.system_ops_service import (
    EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
    EXECUTION_MODE_HUMAN_IN_THE_LOOP,
    SystemOpsManager,
    classify_approval_response,
    detect_command_execution_intent,
    detect_readonly_metric_request,
    fetch_system_metrics,
    formulate_command_heuristically,
    get_system_ops_manager,
)


def test_autonomous_readonly_metrics_fetch_all_and_subsets() -> None:
    res_all = fetch_system_metrics(["all"])
    assert res_all.ok is True
    assert res_all.execution_mode == EXECUTION_MODE_AUTONOMOUS_READ_ONLY
    assert res_all.requires_approval is False
    assert set(res_all.data.keys()) == {"datetime", "cpu", "ram", "disk"}
    assert res_all.data["cpu"]["cores_logical"] >= 1
    assert res_all.data["ram"]["total_gb"] > 0
    assert res_all.data["disk"]["total_gb"] > 0
    assert res_all.spoken_summary

    res_time = fetch_system_metrics(["time"])
    assert res_time.ok is True
    assert "datetime" in res_time.data
    assert "cpu" not in res_time.data
    assert "இப்போ நேரம்" in res_time.spoken_summary


def test_intent_detection_separates_readonly_hitl_and_general_chat() -> None:
    # Autonomous Read-Only queries (Tamil, Tanglish, English)
    assert detect_readonly_metric_request("What is the current time?") == (["time"], "/")
    assert detect_readonly_metric_request("இன்னைக்கு தேதி என்ன?") == (["date"], "/")
    assert detect_readonly_metric_request("CPU and RAM usage சொல்லு") == (["cpu", "ram"], "/")
    assert detect_readonly_metric_request("Disk space எவ்வளவு free-ஆ இருக்கு?") == (["disk"], "/")
    assert detect_readonly_metric_request("System status சொல்லு") == (["date", "time", "cpu", "ram", "disk"], "/")

    # Explanatory chat must NOT trigger read-only metrics or command execution
    assert detect_readonly_metric_request("What is RAM?") is None
    assert detect_readonly_metric_request("Explain how CPU works") is None
    assert detect_command_execution_intent("What is pip install?") is False

    # Command / Directory / Package operations MUST trigger HITL and NEVER read-only
    for cmd_q in [
        "Create a folder called demo in /tmp",
        "Install htop package",
        "pip install requests",
        "Run ls -la /tmp",
        "Delete folder /tmp/demo",
        "htop package install பண்ணுங்க",
    ]:
        assert detect_command_execution_intent(cmd_q) is True
        assert detect_readonly_metric_request(cmd_q) is None


def test_approval_classifier_strict_negation_and_consent() -> None:
    # Explicit approvals (English, Tanglish, Tamil)
    for ok_txt in ["yes", "Approve", "run it", "go ahead", "ஆமா", "சரி பண்ணுங்க", "ஓகே பண்ணுங்க", "run பண்ணுங்க"]:
        assert classify_approval_response(ok_txt) == "approve", ok_txt

    # Negation MUST ALWAYS win over affirmation
    for no_txt in ["no", "cancel", "stop", "ok no", "வேண்டாம்", "சரி வேண்டாம்", "run பண்ண வேண்டாம்", "இல்லை"]:
        assert classify_approval_response(no_txt) == "reject", no_txt

    # Ambiguous or unrelated utterances MUST NEVER approve
    for amb_txt in ["hmm", "wait a second", "what is python?", "CPU usage எவ்வளவு?"]:
        assert classify_approval_response(amb_txt) == "unrelated", amb_txt


def test_heuristic_command_formulation_categories() -> None:
    c1, _, cat1 = formulate_command_heuristically("Create a folder called demo_dir in /tmp") or ("", "", "system_command")
    assert c1 == "mkdir -p /tmp/demo_dir"
    assert cat1 == "directory_operation"

    c2, _, cat2 = formulate_command_heuristically("Install htop package") or ("", "", "system_command")
    assert c2 == "sudo apt-get install -y htop"
    assert cat2 == "package_installation"

    c3, _, cat3 = formulate_command_heuristically("pip install requests") or ("", "", "system_command")
    assert c3 == "pip install requests"
    assert cat3 == "package_installation"

    c4, _, cat4 = formulate_command_heuristically("Run echo hello_world") or ("", "", "system_command")
    assert c4 == "echo hello_world"
    assert cat4 == "system_command"


@pytest.mark.asyncio
async def test_hitl_two_phase_lifecycle_never_executes_without_consent(tmp_path: Path) -> None:
    mgr = SystemOpsManager(approval_ttl_seconds=120.0)
    target_dir = tmp_path / "hitl_created_dir"
    sid = "test-hitl-session"

    # Phase 1: Stage command — directory MUST NOT exist yet
    staged = mgr.stage_command_approval(
        sid,
        command=f"mkdir -p {target_dir}",
        action_summary=f"Create directory {target_dir}",
        category="directory_operation",
    )
    assert staged.status == "pending"
    assert staged.requires_approval is True
    assert not target_dir.exists()

    # Rejecting must discard without creating directory
    rejected = mgr.reject_pending_command(sid, approval_id=staged.approval_id)
    assert rejected is not None and rejected.status == "rejected"
    assert not target_dir.exists()
    assert mgr.get_pending_approval(sid) is None

    # Re-stage and execute ONLY after explicit approval
    staged2 = mgr.stage_command_approval(
        sid,
        command=f"mkdir -p {target_dir}",
        action_summary=f"Create directory {target_dir}",
        category="directory_operation",
    )
    assert not target_dir.exists()

    exec_res = await mgr.execute_approved_command(sid, approval_id=staged2.approval_id)
    assert exec_res.ok is True
    assert exec_res.exit_code == 0
    assert target_dir.is_dir()

    # Consumed approval cannot be executed a second time
    with pytest.raises(LookupError):
        await mgr.execute_approved_command(sid, approval_id=staged2.approval_id)


@pytest.mark.asyncio
async def test_llm_handle_system_ops_turn_distinct_modes(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, persona="GENERAL_ASSISTANT")
    pm = PromptManager(settings)
    reg = PersonaToolsRegistry(settings=settings)
    llm = LlamaCppLLMService(settings, pm, tools_registry=reg)
    sid = "ops-turn-unit-test"
    get_system_ops_manager().clear_session(sid)

    # 1. Autonomous Read-Only executes directly with zero confirmation
    m_res = await llm.handle_system_ops_turn("CPU and disk space சொல்லு", session_id=sid)
    assert m_res is not None
    assert m_res["kind"] == "system_metrics"
    assert m_res["execution_mode"] == EXECUTION_MODE_AUTONOMOUS_READ_ONLY
    assert m_res["event_payload"]["requires_approval"] is False
    assert "cpu" in m_res["event_payload"]["data"]
    assert "disk" in m_res["event_payload"]["data"]

    # 2. Human-in-the-Loop proposes command and DOES NOT execute
    target_dir = tmp_path / "voice_approved_dir"
    with patch.object(
        llm,
        "formulate_system_command",
        new=AsyncMock(return_value=(f"mkdir -p {target_dir}", f"Create directory {target_dir}", "directory_operation")),
    ):
        p_res = await llm.handle_system_ops_turn(f"Create folder {target_dir}", session_id=sid)
    assert p_res is not None
    assert p_res["kind"] == "command_approval_request"
    assert p_res["execution_mode"] == EXECUTION_MODE_HUMAN_IN_THE_LOOP
    assert p_res["event_payload"]["requires_approval"] is True
    assert f"mkdir -p {target_dir}" in p_res["reply_text"]
    assert not target_dir.exists()

    # 3. Unrelated question while pending MUST NOT execute the staged command
    u_res = await llm.handle_system_ops_turn("இப்போ மணி என்ன?", session_id=sid)
    assert u_res is not None and u_res["kind"] == "system_metrics"
    assert not target_dir.exists()

    # 4. Explicit voice consent executes the exact staged command
    e_res = await llm.handle_system_ops_turn("ஆமா, run பண்ணுங்க", session_id=sid)
    assert e_res is not None
    assert e_res["kind"] == "command_executed"
    assert e_res["execution_mode"] == EXECUTION_MODE_HUMAN_IN_THE_LOOP
    assert e_res["execution_result"].exit_code == 0
    assert target_dir.is_dir()


def test_websocket_autonomous_metrics_and_hitl_approval_flow(tmp_path: Path) -> None:
    app = create_app()
    target_dir = tmp_path / "ws_hitl_dir"

    async def _fake_stream_chat_with_tools(self, user_text: str, **kwargs):
        if "CPU" in user_text:
            yield {
                "type": "tool_call",
                "name": "get_system_metrics",
                "arguments": {"metrics": ["cpu", "ram", "disk"]},
                "first_token_ms": 12.0,
                "completion_ms": 15.0,
            }
        else:
            yield {
                "type": "tool_call",
                "name": "request_command_execution",
                "arguments": {
                    "command": f"mkdir -p {target_dir}",
                    "action_summary": f"Create directory {target_dir}",
                    "category": "directory_operation",
                },
                "first_token_ms": 12.0,
                "completion_ms": 18.0,
            }

    with (
        patch(
            "app.services.llm_service.LlamaCppLLMService.stream_chat_with_tools",
            new=_fake_stream_chat_with_tools,
        ),
        TestClient(app) as client,
        client.websocket_connect("/ws/conversation") as ws,
    ):
        ready = ws.receive_json()
        assert ready["type"] == "ws_ready"

        # 1. Autonomous Read-Only metrics via WebSocket (voice_playback=False for fast unit test)
        ws.send_json({
            "type": "text_message",
            "turn_id": "t-metrics",
            "text": "CPU, RAM, and disk space சொல்லு",
            "history": [],
            "settings": {"voice_playback": False},
        })
        events = []
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev.get("type") == "turn_complete":
                break
        tool_evs = [e for e in events if e.get("type") == "system_tool_result"]
        assert len(tool_evs) == 1
        assert tool_evs[0]["result"]["execution_mode"] == EXECUTION_MODE_AUTONOMOUS_READ_ONLY
        assert tool_evs[0]["result"]["requires_approval"] is False
        assert {"cpu", "ram", "disk"}.issubset(set(tool_evs[0]["result"]["data"].keys()))

        # 2. Human-in-the-Loop command proposal via WebSocket — MUST NOT create directory yet
        ws.send_json({
            "type": "text_message",
            "turn_id": "t-propose",
            "text": f"Create a folder named ws_hitl_dir in {tmp_path}",
            "history": [],
            "settings": {"voice_playback": False},
        })
        prop_events = []
        while True:
            ev = ws.receive_json()
            prop_events.append(ev)
            if ev.get("type") == "turn_complete":
                break
        appr_evs = [e for e in prop_events if e.get("type") == "command_approval_request"]
        assert len(appr_evs) == 1
        approval_id = appr_evs[0]["approval"]["approval_id"]
        assert appr_evs[0]["approval"]["command"] == f"mkdir -p {target_dir}"
        assert appr_evs[0]["approval"]["status"] == "pending"
        assert not target_dir.exists()

        # 3. Explicit UI Approve via `command_approval` control frame -> executes exact command
        ws.send_json({
            "type": "command_approval",
            "turn_id": "t-approve",
            "approval_id": approval_id,
            "decision": "approve",
            "settings": {"voice_playback": False},
        })
        exec_events = []
        while True:
            ev = ws.receive_json()
            exec_events.append(ev)
            if ev.get("type") == "turn_complete":
                break
        resolved = [e for e in exec_events if e.get("type") == "command_approval_resolved"]
        cmd_res = [e for e in exec_events if e.get("type") == "system_command_result"]
        assert len(resolved) == 1 and resolved[0]["approval"]["status"] == "executed"
        assert len(cmd_res) == 1 and cmd_res[0]["result"]["exit_code"] == 0
        assert target_dir.is_dir()


def test_conversation_logging_writes_jsonl_on_ws_and_http_chat(tmp_path: Path) -> None:
    import json
    from app.services import conversation_logger

    async def _fake_metrics_stream(self, user_text: str, **kwargs):
        metrics = ["time"] if "time" in user_text.lower() else ["cpu"]
        yield {
            "type": "tool_call",
            "name": "get_system_metrics",
            "arguments": {"metrics": metrics},
            "first_token_ms": 10.0,
            "completion_ms": 12.0,
        }

    fake_settings = Settings(_env_file=None, log_conversation_text=True)
    with (
        patch.object(type(fake_settings), "project_root", new=tmp_path),
        patch.object(conversation_logger, "_live_settings", return_value=fake_settings),
        patch("app.services.llm_service.LlamaCppLLMService.stream_chat_with_tools", new=_fake_metrics_stream),
    ):
        app = create_app()
        with TestClient(app) as client:
            h = client.get("/api/health").json()
            assert h["log_conversation_text"] is True
            assert h["conversation_log_file"] == str(tmp_path / "logs" / "conversations.jsonl")

            # 1. HTTP /api/chat (autonomous metrics via native tool call)
            r = client.post("/api/chat", json={"message": "What is the current time?", "stream": False})
            assert r.status_code == 200

            # 2. WebSocket turn with voice_playback=False (previously skipped logging!)
            with client.websocket_connect("/ws/conversation") as ws:
                ws.receive_json()
                ws.send_json({
                    "type": "text_message",
                    "turn_id": "t-log-check",
                    "text": "CPU usage சொல்லு",
                    "history": [],
                    "settings": {"voice_playback": False},
                })
                while ws.receive_json().get("type") != "turn_complete":
                    pass

        log_file = tmp_path / "logs" / "conversations.jsonl"
        assert log_file.is_file()
        lines = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        events = [row["event"] for row in lines]
        assert "http_chat" in events
        assert "turn_complete" in events
        ws_row = next(row for row in lines if row["event"] == "turn_complete")
        assert ws_row["user_text"] == "CPU usage சொல்லு"
        assert ws_row["assistant_text"]


def test_real_live_log_regression_routing_and_tts_normalization() -> None:
    from app.services.system_ops_service import clean_cli_output_for_speech, format_approval_spoken_message
    from app.services.tts_service import NinadaTTSService

    # 1. STT mishearing "CP utilization" -> autonomous CPU metric (not hallucinated by LLM)
    assert detect_readonly_metric_request("சரி okay இப்ப CP utilization current-ஆ எவ்ளோ இருக்கு.") == (["cpu"], "/")

    # 2. Folder existence checks in super's home directory -> HITL `ls -ld /home/super/jar`
    q_jar_1 = "super user-ஓட home directory-ல jar-உன்னு சொல்லி ஒரு folder create பண்ணியிருந்தேன். அது இருக்கா?"
    q_jar_2 = "ஜேஏஆர்வி jar அப்படிங்கிற ஒரு folder-அ நான் super அப்படிங்கிற home directory-ல create பண்ண சொல்லிருந்தேன். அந்த directory இன்னும் available-ஆ இருக்கா?"
    for q in (q_jar_1, q_jar_2):
        assert detect_command_execution_intent(q) is True
        cmd, _, cat = formulate_command_heuristically(q) or ("", "", "system_command")
        assert cmd in ("ls -ld /home/super/jar", "ls -ld /home/super/jarv")
        assert cat == "directory_operation"

    # 3. Directory utilization ("டெப் directory-ஓட utilization") -> HITL `df -h /dev`
    q_dev = "okay ஆஹ், இப்ப வந்து எனக்கு டெப் directory-ஓட utilization வேணும்."
    assert detect_command_execution_intent(q_dev) is True
    assert formulate_command_heuristically(q_dev)[0] == "df -h /dev"  # type: ignore[index]

    # 4. GPU queries -> HITL `lspci` (never hallucinated!)
    q_gpu = "okay இப்ப என் system-ஓட GPU ஏதாச்சு connect ஆயிருக்கா? graphics card மாதிரி ஏதாவது?"
    assert detect_command_execution_intent(q_gpu) is True
    assert "lspci" in formulate_command_heuristically(q_gpu)[0]  # type: ignore[index]

    # 5. Clean spoken output for `lspci` (zero PCI slot/hex gibberish!)
    spoken_gpu = clean_cli_output_for_speech(
        "01:00.0 VGA compatible controller [0300]: NVIDIA Corporation GK208B [GeForce GT 730] [10de:1287] (rev a1)",
        "",
        "lspci -nnk | grep -iE 'vga|3d|display'",
        0,
    )
    assert "NVIDIA GeForce GT 730" in spoken_gpu
    assert "01:00" not in spoken_gpu and "10de" not in spoken_gpu
    nin_gpu = NinadaTTSService._preprocess_tamil_tanglish(spoken_gpu)
    assert "என்விடியா" in nin_gpu and "ஜீஃபோர்ஸ்" in nin_gpu and "கிராபிக்ஸ் கார்டு" in nin_gpu

    # 6. Clean spoken approval request (no raw `-nnk | grep -i` flags read aloud!)
    mgr = SystemOpsManager()
    staged = mgr.stage_command_approval(
        "tts-check",
        command="lspci -nnk | grep -iE 'vga|3d|display'",
        action_summary="Check connected GPU and graphics card details",
        category="system_command",
    )
    spoken_appr = format_approval_spoken_message(staged, has_screen=True)
    assert "-nnk" not in spoken_appr and "grep" not in spoken_appr
    nin_appr = NinadaTTSService._preprocess_tamil_tanglish(spoken_appr)
    assert "அப்ரூவல்" in nin_appr and "ஸ்கிரீன்ல" in nin_appr

    # 7. Devanagari / Hindi script scrubbing in LLM output
    scrubbed = LlamaCppLLMService.clean_response_text("டெப் डायरेक्टरी யூஸ்சேஷன் இப்போ 45% இருக்கு.")
    assert "डायरेक्टरी" not in scrubbed
    assert "directory" in scrubbed

    # 8. Colloquial Tamil time queries MUST return ONLY ["time"] (NEVER all 5 metrics!)
    for tq in [
        "ஆஹ், இப்ப time எத்தனைய?",
        "இப்ப time என்ன?",
        "மணி எத்தன ஆச்சு?",
        "டைம் சொல்லுங்க",
        "what time is it?",
    ]:
        assert detect_readonly_metric_request(tq) == (["time"], "/"), tq

    # 9. Meta-complaint mentioning "time" MUST NOT trigger metrics dump (routes to conversational LLM!)
    assert (
        detect_readonly_metric_request("okay but நான் time கேட்ட time மட்டும் இல்லாம என் full information சொல்ற.")
        is None
    )


@pytest.mark.asyncio
async def test_voice_automation_session_memory_stt_corrections_and_nickname(tmp_path: Path) -> None:
    from app.services.stt_service import normalize_stt_tech_terms

    # 1. STT tech corrections
    assert "CPU utilization" in normalize_stt_tech_terms("okay, so இப்ப என்னுடைய cp utilize சொன்னீங்களா.")
    assert "folder-ல" in normalize_stt_tech_terms("ஆமா, jar அப்படிங்கிற fold-ல ஏதாச்சு files இருக்கா?")
    assert "utilization" in normalize_stt_tech_terms("okay, இப்ப என்னுடைய current system utilise sன்னு எவ்ளோ?")

    settings = Settings(_env_file=None, persona="GENERAL_ASSISTANT")
    llm = LlamaCppLLMService(settings, PromptManager(settings), tools_registry=PersonaToolsRegistry(settings=settings))
    sid = "voice-auto-memory-test"
    mgr = get_system_ops_manager()
    mgr.clear_session(sid)
    ctx = mgr.get_context(sid)
    ctx.home_dir = str(tmp_path)
    ctx.cwd = str(tmp_path)

    # 2. Nickname & Creator inquiries
    nick = await llm.handle_system_ops_turn("உம், உன்னோட nickname என்ன?", session_id=sid)
    assert nick is not None and nick["kind"] == "nickname_inquiry"
    assert "கசிபு" in nick["reply_text"] and "இரண்ய" in nick["reply_text"]

    # 3. System utilization + processor usage -> autonomous read-only metrics (never hallucinated!)
    sys_u = await llm.handle_system_ops_turn(
        normalize_stt_tech_terms("okay, இப்ப என்னுடைய current system utilise sன்னு எவ்ளோ?"),
        session_id=sid,
    )
    assert sys_u is not None and sys_u["kind"] == "system_metrics"
    assert set(sys_u["event_payload"]["requested_metrics"]) == {"cpu", "ram", "disk"}

    proc_u = await llm.handle_system_ops_turn("okay, இப்போ processor-ஓட usage எவ்ளோ?", session_id=sid)
    assert proc_u is not None and proc_u["kind"] == "system_metrics"
    assert proc_u["event_payload"]["requested_metrics"] == ["cpu"]

    # 4. Stateful folder automation:
    #    - Write command (`mkdir -p`) MUST require HITL approval
    #    - Read-only inspection (`ls -la`) executes AUTONOMOUSLY without confirmation!
    r1 = await llm.handle_system_ops_turn(
        "home directory-ல hello அப்படின்னு சொல்லி ஒரு folder create பண்ணு.",
        session_id=sid,
    )
    assert r1 is not None and r1["kind"] == "command_approval_request"
    assert r1["event_payload"]["command"] == f"mkdir -p {tmp_path}/hello"
    assert not (tmp_path / "hello").exists()

    r2 = await llm.handle_system_ops_turn("ஆஹ், approved, create பண்ணு.", session_id=sid)
    assert r2 is not None and r2["kind"] == "command_executed"
    assert (tmp_path / "hello").is_dir()

    r3 = await llm.handle_system_ops_turn(
        "okay இப்போ நீ இப்ப recent-ஆ create பண்ண aloneற folder-ல ஏதாச்சும் files இருக்கான்னு check பண்ணி சொல்லு.",
        session_id=sid,
    )
    assert r3 is not None and r3["kind"] == "command_executed"
    assert r3["execution_mode"] == EXECUTION_MODE_AUTONOMOUS_READ_ONLY
    assert r3["event_payload"]["command"] == f"ls -la {tmp_path}/hello"
    assert r3["event_payload"]["requires_approval"] is False
    assert "empty" in r3["spoken_text"].lower()


def test_latest_log_stt_fixes_and_no_self_addressing_hallucination() -> None:
    from app.services.stt_service import normalize_stt_tech_terms

    # 1. Parakeet live-log STT mishearings fixed cleanly before reaching Gemma
    assert "system current utilisation" in normalize_stt_tech_terms(
        "ok, எனக்கு என்னுடைய sister current utilisation status சொல்ல முடியுமா?"
    )
    assert "system utilization level" in normalize_stt_tech_terms(
        "எனக்கு வந்து system utrilization level அப்படின்னு check பண்ணி சொல்ல முடியுமா?"
    )
    assert "இன்னைக்கு என்ன தேதி" in normalize_stt_tech_terms("இன்னைக்கு என்ன baby?")
    assert "mail draft பண்ணி குடு" in normalize_stt_tech_terms(
        "ஸோ எனக்கு ஒரு casual greeting mail drop பண்ணி கூட."
    )
    assert "இரண்யகசிபு" in normalize_stt_tech_terms("ஆயிரக்கசிகு எப்படி இருக்க?")
    assert "கசிபு" in normalize_stt_tech_terms("hi கசிபூ, இப்ப time என்ன?")
    # Genuine mention of "sister" (not followed by utilization/metrics) stays untouched
    assert "sister" in normalize_stt_tech_terms("My sister is coming tomorrow")

    # 2. AI NEVER addresses the user by its own nickname ('கசிபு'), while preserving self-intros
    assert "கசிபு" not in LlamaCppLLMService.clean_response_text("சரி கசிபு நான் உங்க friend-க்கு mail draft பண்றேன்.")
    assert "கசிபு" not in LlamaCppLLMService.clean_response_text("நான் நல்லா இருக்கேன். உங்களுக்கு என்ன உதவி வேணும் கசிபு?")
    assert "கசிபு" not in LlamaCppLLMService.clean_response_text("நீங்க என்ன உதவி செய்யணும் சொல்லுங்க கசிபு.")
    intro = LlamaCppLLMService.clean_response_text(
        "என் பேர் ஹிரண்யகசிபுங்க, ஆனா நீங்க என்ன கசிபு இல்ல ஹிரண்ய-ன்னு கூப்பிடலாம்."
    )
    assert "ஹிரண்யகசிபுங்க" in intro and "கசிபு" in intro





