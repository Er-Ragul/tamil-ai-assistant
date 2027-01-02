"""Regression tests for:
1. Saved email draft recall & send across >10 interrupting turns (exact live-log scenario)
2. TinyASR Tamil/Tanglish voice approval classification ("எஸ்.", "ஆ execute பண்ண", "அப்ரூல் கொடுத்துட்டேன்")
3. Autonomous read-only Linux command execution vs. strict HITL approval for write/mutating commands
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.config.persona_tools import PersonaToolsRegistry
from app.config.prompt_loader import PromptManager
from app.config.settings import Settings
from app.services.dual_memory import DualMemoryManager
from app.services.llm_service import (
    LlamaCppLLMService,
    is_email_draft_recall_request,
    is_email_draft_request,
)
from app.services.n8n_webhook_service import normalize_spoken_email_addresses
from app.services.system_ops_service import (
    EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
    EXECUTION_MODE_HUMAN_IN_THE_LOOP,
    classify_approval_response,
    clean_cli_output_for_speech,
    get_system_ops_manager,
    is_readonly_shell_command,
)


def _make_llm(tmp_path: Path) -> LlamaCppLLMService:
    real_tools = Settings().project_root / "tools_config.json"
    tmp_tools = tmp_path / "tools_config.json"
    tmp_tools.write_text(real_tools.read_text(encoding="utf-8"), encoding="utf-8")

    settings = Settings(
        _env_file=None,
        persona="GENERAL_ASSISTANT",
        tools_config_file=str(tmp_tools),
        memory_store_dir=str(tmp_path / "memory"),
        working_memory_max_turns=10,
        dual_memory_enabled=True,
    )
    dm = DualMemoryManager(settings=settings, store_dir=tmp_path / "memory")
    return LlamaCppLLMService(
        settings,
        PromptManager(settings),
        tools_registry=PersonaToolsRegistry(settings=settings, config_path=tmp_tools),
        dual_memory=dm,
    )


def test_tinyasr_voice_approval_classification_and_negation_safety() -> None:
    # Live-log TinyASR Tamil transcriptions for "Yes" / "Approve" / "Execute"
    for phrase in [
        "எஸ்.",
        "எஸ்",
        "யெஸ்.",
        "எஸ்ங்க",
        "ஆ execute பண்ண",
        "அப்ரூல் கொடுத்துட்டேன்.",
        "அப்ரூவ் பண்ணிட்டேன்",
        "ஆமா run பண்ண",
        "execute பண்ணலாம்",
        "சரி பண்ணிடுங்க",
    ]:
        assert classify_approval_response(phrase) == "approve", f"Expected approve for {phrase!r}"

    # Negation MUST ALWAYS win over affirmation
    for phrase in [
        "எஸ் வேண்டாம்",
        "execute பண்ண வேண்டாம்",
        "அப்ரூவ் வேண்டாம்",
        "no cancel",
        "இல்லை வேண்டாம்",
    ]:
        assert classify_approval_response(phrase) == "reject", f"Expected reject for {phrase!r}"

    # Unrelated utterances MUST NEVER accidentally approve
    for phrase in [
        "உங்க OS என்ன?",
        "சரி, இப்போ time என்ன?",
        "சிஎஸ்எஸ் எப்படி work ஆகுது?",
    ]:
        assert classify_approval_response(phrase) == "unrelated", f"Expected unrelated for {phrase!r}"


def test_strict_readonly_vs_write_shell_command_classifier() -> None:
    # Provably read-only inspection commands -> execute autonomously without asking confirmation
    for cmd in [
        "ls -d /boot",
        "ls -ld /home/super",
        "ls -la /home/super/hello",
        "cat /etc/os-release",
        "uname -a",
        "lspci -nnk | grep -iE 'vga|3d|display'",
        "df -h /dev",
        "du -sh /home/super",
        "ps aux | grep python | head -n 5",
        "ip -br addr",
        "systemctl status ssh",
        "git status",
        "git log -n 5 --oneline",
        "docker ps",
        "dpkg -l | grep nginx",
        "find /home/super -maxdepth 2 -name '*.py'",
    ]:
        assert is_readonly_shell_command(cmd) is True, f"Expected read-only: {cmd!r}"

    # Write / mutating / privileged / redirection / chained commands -> MUST require HITL approval
    for cmd in [
        "mkdir -p /home/super/demo",
        "rm -rf /tmp/demo",
        "rmdir /tmp/demo",
        "mv /tmp/a /tmp/b",
        "cp /etc/hosts /tmp/hosts",
        "touch /tmp/test.txt",
        "chmod 777 /tmp/test.txt",
        "sudo ls /root",
        "sudo apt-get install -y htop",
        "pip install requests",
        "cat /etc/os-release > /tmp/out.txt",
        "ls -la /boot >> /tmp/out.txt",
        "ls /boot && rm -rf /tmp/x",
        "ls /boot; mkdir /tmp/x",
        "ls $(rm -rf /tmp/x)",
        "ls `whoami`",
        "find /tmp -name '*.tmp' -delete",
        "find /tmp -exec rm {} \\;",
        "sort /etc/hosts -o /tmp/sorted",
        "systemctl restart nginx",
        "ip link set eth0 down",
        "git branch -D feature",
        "docker rm -f abc",
        "python3 -c 'import os; os.remove(\"x\")'",
        "ls /boot | tee /tmp/out.txt",
    ]:
        assert is_readonly_shell_command(cmd) is False, f"Expected HITL approval for write/unsafe cmd: {cmd!r}"


def test_clean_os_release_speech_and_tinyasr_spoken_email_normalization() -> None:
    spoken = clean_cli_output_for_speech(
        'PRETTY_NAME="Debian GNU/Linux 12 (bookworm)"\nNAME="Debian GNU/Linux"\nVERSION_ID="12"\n',
        "",
        "cat /etc/os-release",
        0,
    )
    assert "Debian GNU/Linux 12 (bookworm)" in spoken

    # Exact live-log TinyASR spoken email ("ஓகே Rahul online 4 gmail dot come.")
    assert normalize_spoken_email_addresses("ஓகே Rahul online 4 gmail dot come.") == (
        "rahulonline4@gmail.com",
        [],
    )
    assert normalize_spoken_email_addresses("to ragul online 4 gmail dot come") == (
        "ragulonline4@gmail.com",
        [],
    )


@pytest.mark.asyncio
async def test_readonly_commands_execute_autonomously_while_write_commands_require_approval(tmp_path: Path) -> None:
    llm = _make_llm(tmp_path)
    sid = "ro-vs-write-session"
    mgr = get_system_ops_manager()
    mgr.clear_session(sid)

    # 1. Read-only `ls -ld <tmp_path>` executes IMMEDIATELY without staging approval
    ro_res = await llm.execute_llm_tool_call(
        "request_command_execution",
        {"command": f"ls -ld {tmp_path}", "action_summary": "Check directory exists", "category": "directory_operation"},
        user_text=f"check if {tmp_path} exists",
        session_id=sid,
    )
    assert ro_res is not None
    assert ro_res["kind"] == "command_executed"
    assert ro_res["execution_mode"] == EXECUTION_MODE_AUTONOMOUS_READ_ONLY
    assert ro_res["event_payload"]["requires_approval"] is False
    assert ro_res["event_payload"]["exit_code"] == 0
    assert mgr.get_pending_approval(sid) is None

    # 2. Write command `mkdir -p <target>` MUST stage approval and NOT create directory yet
    target_dir = tmp_path / "needs_permission_dir"
    w_res = await llm.execute_llm_tool_call(
        "request_command_execution",
        {"command": f"mkdir -p {target_dir}", "action_summary": "Create folder", "category": "directory_operation"},
        user_text=f"create folder {target_dir}",
        session_id=sid,
    )
    assert w_res is not None
    assert w_res["kind"] == "command_approval_request"
    assert w_res["execution_mode"] == EXECUTION_MODE_HUMAN_IN_THE_LOOP
    assert w_res["event_payload"]["requires_approval"] is True
    assert not target_dir.exists()

    # 3. Saying TinyASR "எஸ்." executes the staged write command!
    appr_res = await llm.handle_pending_hitl_approval_turn("எஸ்.", session_id=sid)
    assert appr_res is not None
    assert appr_res["kind"] == "command_executed"
    assert appr_res["event_payload"]["exit_code"] == 0
    assert target_dir.is_dir()


@pytest.mark.asyncio
async def test_email_draft_persists_and_recalls_after_interruptions_then_sends_cleanly(tmp_path: Path) -> None:
    """Reproduces the exact live-log sequence [14] -> [15] -> 13 interrupting turns -> [29] -> [31] -> [33]."""
    llm = _make_llm(tmp_path)
    sid = "planned-leave-memory-session"

    # Mock llama-server returning the exact planned leave draft on turn [14]
    draft_resp = MagicMock()
    draft_resp.status_code = 200
    draft_resp.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": (
                        "Subject: Planned Leave Request - February 5th and 6th\n"
                        "Body:\n"
                        "Dear Manager,\n"
                        "I would like to formally request planned leave for February 5th and 6th next month. "
                        "I will ensure all my tasks are properly handed over before my leave. "
                        "Please let me know if this is approved.\n"
                        "Thank you."
                    )
                }
            }
        ]
    }
    draft_client = MagicMock()
    draft_client.__aenter__ = AsyncMock(return_value=draft_client)
    draft_client.__aexit__ = AsyncMock(return_value=False)
    draft_client.post = AsyncMock(return_value=draft_resp)

    # [14] Draft planned leave email
    with patch("app.services.llm_service.httpx.AsyncClient", return_value=draft_client):
        gen = await llm.generate_email_draft(
            "அடுத்த மாசம் 5th and 6th planned leave எடுக்கணும். என் manager-க்கு short-ஆ ஒரு email draft பண்ணி வை.",
            history=[],
            session_id=sid,
        )
    assert "Subject: Planned Leave Request - February 5th and 6th" in gen.text
    assert "properly handed over before my leave" in gen.text
    llm.dual_memory.record_turn(sid, "planned leave email draft பண்ணி வை", gen.text)

    # [15] User says "keep it for now, I'll tell you when to send" -> MUST NOT be hijacked as new draft or send!
    hold_utt = "ஓகே பர்ஃபெக்டா இருக்கே இப்போதைக்கு email நீ அப்படியே வச்சிரு நான் சொல்லும் போது அனுப்பிக்கலாம்."
    assert is_email_draft_request(hold_utt, [{"role": "assistant", "content": gen.text}]) is False
    hold_res = await llm.handle_saved_email_draft_turn(hold_utt, session_id=sid)
    assert hold_res is not None
    assert hold_res["kind"] == "saved_email_draft_held"

    # [16]-[28] 13 unrelated interrupting turns push [14] completely out of the 10-turn Active Working Memory
    filler_history = []
    for i in range(13):
        u_txt = f"Interrupting topic {i}: system check {i}"
        a_txt = f"System check {i} completed successfully."
        llm.dual_memory.record_turn(sid, u_txt, a_txt)
        filler_history.append({"role": "user", "content": u_txt})
        filler_history.append({"role": "assistant", "content": a_txt})

    # Verify [14] is genuinely evicted from Active Working Memory
    active_msgs = llm.dual_memory.working.get_messages(sid)
    assert not any("February 5th and 6th" in m["content"] for m in active_msgs)

    # [29] User asks to recall & send earlier draft -> MUST NOT hijack into generating a bogus new draft!
    recall_utt = "ஓகே நான் already draft பண்ணி வச்ச email 1க்கு ஞாபகம் இருக்கா அதை இப்போ send பண்ணணும்."
    assert is_email_draft_recall_request(recall_utt) is True
    assert is_email_draft_request(recall_utt, filler_history) is False

    recall_res = await llm.handle_saved_email_draft_turn(recall_utt, session_id=sid, history=filler_history)
    assert recall_res is not None
    assert recall_res["kind"] == "saved_email_draft_recalled"
    assert "Subject: Planned Leave Request - February 5th and 6th" in recall_res["reply_text"]
    assert "properly handed over before my leave" in recall_res["reply_text"]
    assert "To email address" in recall_res["reply_text"]

    # Also verify [34] and [35] live-log phrasings are classified as recall (NOT new draft!)
    assert is_email_draft_request(
        "அது நான் ஏற்கனவே draft பண்ண சொன்ன அந்த planned leave request email தான் சோ அதை அனுப்பிடு",
        filler_history,
    ) is False
    assert is_email_draft_request(
        "கொஞ்ச நேரத்துக்கு முன்னாடி நான் ஒன்னு draft பண்ண சொல்லி சொல்லியிருந்தேன் அது என்னன்னு உனக்கு ஞாபகம் இருக்கா இல்லையா",
        filler_history,
    ) is False

    # [31] User says "ஆ அனுப்பலாம்." (without giving recipient yet) -> MUST ask for To email, NEVER hallucinate sent!
    confirm_res = await llm.handle_saved_email_draft_turn("ஆ அனுப்பலாம்.", session_id=sid, history=filler_history)
    assert confirm_res is not None
    assert confirm_res["kind"] == "command_clarification"
    assert "To email address" in confirm_res["reply_text"]
    assert "execute பண்ணிட்டேன்" not in confirm_res["reply_text"]

    # [33] User speaks "ஓகே Rahul online 4 gmail dot come." -> normalizes & dispatches n8n send_email with exact saved Subject+Body!
    mock_send_resp = MagicMock()
    mock_send_resp.status_code = 200
    mock_send_resp.json.return_value = {
        "schema_version": "1.0",
        "ok": True,
        "tool": "send_email",
        "channel": "email",
        "action": "send",
        "status": "sent",
        "summary": "Email sent to rahulonline4@gmail.com",
        "count": 1,
        "items": [],
        "data": {"to": "rahulonline4@gmail.com", "subject": "Planned Leave Request - February 5th and 6th"},
        "error": None,
    }
    send_client = MagicMock()
    send_client.__aenter__ = AsyncMock(return_value=send_client)
    send_client.__aexit__ = AsyncMock(return_value=False)
    send_client.request = AsyncMock(return_value=mock_send_resp)

    with patch("app.services.n8n_webhook_service.httpx.AsyncClient", return_value=send_client):
        send_res = await llm.handle_saved_email_draft_turn(
            "ஓகே Rahul online 4 gmail dot come.",
            session_id=sid,
            history=filler_history,
        )

    assert send_res is not None
    assert send_res["kind"] == "n8n_webhook_result"
    assert send_res["event_payload"]["ok"] is True
    assert send_client.request.call_count == 1
    sent_params = send_client.request.call_args.kwargs["json"]["params"]
    assert sent_params["to"] == "rahulonline4@gmail.com"
    assert sent_params["subject"] == "Planned Leave Request - February 5th and 6th"
    assert "properly handed over before my leave" in sent_params["body"]

    # Draft is now marked sent in SQLite (no longer returned as unsent)
    assert llm.dual_memory.episodic.get_latest_email_draft(session_id=sid, include_sent=False) is None
