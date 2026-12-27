"""Automated tests for the dedicated hot-reloading system prompt file and presets."""

from __future__ import annotations

import os
import pytest
from fastapi.testclient import TestClient

from app.config.prompt_loader import PromptManager
from app.config.settings import Settings
from app.main import create_app
from app.services.llm_service import LlamaCppLLMService


def test_prompt_manager_hot_reloads_from_disk(tmp_path) -> None:
    prompt_file = tmp_path / "system_prompt.txt"
    prompt_file.write_text("You are Assistant Version One.", encoding="utf-8")

    cfg = Settings(system_prompt_file=str(prompt_file))
    pm = PromptManager(settings=cfg)
    llm = LlamaCppLLMService(settings=cfg, prompt_manager=pm)

    msgs1 = llm.build_messages("வணக்கம்")
    assert msgs1[0]["role"] == "system"
    assert "Version One" in msgs1[0]["content"]

    # Edit file directly on disk (bump mtime explicitly for fast filesystems)
    prompt_file.write_text("You are a Hospital Receptionist at Nalam Hospital.", encoding="utf-8")
    new_mtime = prompt_file.stat().st_mtime + 2.0
    os.utime(prompt_file, (new_mtime, new_mtime))

    msgs2 = llm.build_messages("வணக்கம்")
    assert "Hospital Receptionist" in msgs2[0]["content"]


@pytest.mark.asyncio
async def test_hospital_receptionist_prompt_controls_live_gemma_behavior(tmp_path) -> None:
    hospital_preset = (
        Settings().project_root / "prompts" / "examples" / "hospital_receptionist.txt"
    )
    assert hospital_preset.is_file()

    prompt_file = tmp_path / "hospital_prompt.txt"
    prompt_file.write_text(hospital_preset.read_text(encoding="utf-8"), encoding="utf-8")

    cfg = Settings(system_prompt_file=str(prompt_file))
    pm = PromptManager(settings=cfg)
    llm = LlamaCppLLMService(settings=cfg, prompt_manager=pm)

    health = await llm.check_health()
    if not health["reachable"]:
        pytest.skip("Local llama-server not running on 127.0.0.1:8080")

    res = await llm.generate("வணக்கம், எனக்கு டாக்டர் அப்பாயிண்ட்மென்ட் வேணும்.", max_tokens=100)
    print("HOSPITAL RECEPTIONIST REPLY:", res.text)
    assert res.text.strip()
    assert any("\u0B80" <= ch <= "\u0BFF" for ch in res.text)
    # Must never output Hindi/Devanagari or markdown
    assert not any("\u0900" <= ch <= "\u097F" for ch in res.text), f"Unexpected Devanagari in reply: {res.text!r}"
    # Should behave like a hospital receptionist (mentioning hospital, appointment, doctor, or patient details)
    hospital_markers = (
        "ஹாஸ்பிடல்",
        "hospital",
        "சாரா",
        "ராகுல்ஸ்",
        "மருத்துவமனை",
        "அப்பாயிண்ட்மென்ட்",
        "appointment",
        "டாக்டர்",
        "doctor",
        "பேரு",
        "பெயர்",
        "name",
        "வயசு",
        "age",
        "போன்",
        "phone",
    )
    assert any(m in res.text.lower() for m in hospital_markers), f"Reply did not reflect hospital receptionist role: {res.text!r}"


def test_prompt_rest_api_endpoints_and_restore() -> None:
    app = create_app()
    with TestClient(app) as client:
        orig = client.get("/api/prompt")
        assert orig.status_code == 200
        orig_data = orig.json()
        orig_raw_content = orig_data.get("raw_content") or orig_data["content"]
        preset_ids = [p["id"] for p in orig_data["presets"]]
        assert preset_ids == ["hospital_receptionist"]

        try:
            applied = client.post("/api/prompt/preset/hospital_receptionist")
            assert applied.status_code == 200
            assert "Rahul Multi Speciality Hospital" in applied.json()["content"]
            assert "State: Booking Appointment" in applied.json()["content"]

            custom = client.put("/api/prompt", json={"content": "நீங்கள் ஒரு நூலக உதவியாளர்."})
            assert custom.status_code == 200
            assert "நூலக உதவியாளர்" in custom.json()["content"]
        finally:
            # Restore original unified multi-persona prompt file cleanly
            client.put("/api/prompt", json={"content": orig_raw_content})
