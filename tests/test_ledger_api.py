"""Tests for State Ledger encrypted password auth (/login) and persistent states_config.json editor (/ledger)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings, state_config
from app.main import create_app
from app.services.ledger_auth import (
    hash_ledger_password,
    mint_ledger_session_token,
    verify_ledger_password,
    verify_ledger_session_token,
)


def test_ledger_password_pbkdf2_hashing_and_session_token_lifecycle() -> None:
    h1 = hash_ledger_password("SuperSecret#2026", iterations=50_000)
    h2 = hash_ledger_password("SuperSecret#2026", iterations=50_000)
    assert h1.startswith("pbkdf2_sha256$50000$")
    assert h1 != h2  # unique random salt every time
    assert verify_ledger_password("SuperSecret#2026", h1) is True
    assert verify_ledger_password("SuperSecret#2026", h2) is True
    assert verify_ledger_password("WrongPassword", h1) is False
    assert verify_ledger_password("", h1) is False
    assert verify_ledger_password("SuperSecret#2026", "plaintext_not_allowed") is False

    token, exp = mint_ledger_session_token(password_hash=h1, tool_secret="abc123", ttl_seconds=600)
    assert exp > 0
    ok, code, payload = verify_ledger_session_token(token, password_hash=h1, tool_secret="abc123")
    assert ok is True and code == "OK" and payload is not None

    # Rotating password hash immediately invalidates prior session tokens
    ok_rot, code_rot, _ = verify_ledger_session_token(token, password_hash=h2, tool_secret="abc123")
    assert ok_rot is False and code_rot == "INVALID_SIGNATURE"

    # Tampered token rejected
    parts = token.split(".")
    tampered = f"{parts[0]}.{parts[1]}.{'A' * len(parts[2])}"
    ok_t, code_t, _ = verify_ledger_session_token(tampered, password_hash=h1, tool_secret="abc123")
    assert ok_t is False and code_t == "INVALID_SIGNATURE"


def test_ledger_api_auth_gate_and_persistent_states_config_save(tmp_path: Path) -> None:
    # Copy real states_config.json into isolated tmp_path so tests never mutate workspace config
    real_cfg = Settings().project_root / "states_config.json"
    tmp_cfg = tmp_path / "states_config.json"
    tmp_cfg.write_text(real_cfg.read_text(encoding="utf-8"), encoding="utf-8")

    pw_hash = hash_ledger_password("ClinicPass99", iterations=50_000)
    tmp_settings = Settings(_env_file=None, states_config_file=str(tmp_cfg), ledger_password_hash=pw_hash)
    tmp_reg = state_config.PersonaStatesRegistry(settings=tmp_settings)

    app = create_app()
    with (
        patch("app.api.routes._get_live_ledger_auth_config", return_value=(pw_hash, "test-secret", 3600)),
        patch("app.api.routes.get_persona_states_registry", return_value=tmp_reg),
        TestClient(app) as client,
    ):
        # 1. Unauthenticated requests to /api/ledger/config must be rejected with 401
        assert client.get("/api/ledger/config").status_code == 401
        assert client.put("/api/ledger/config", json={"config": {}}).status_code == 401
        sess0 = client.get("/api/ledger/session").json()
        assert sess0["authenticated"] is False
        assert sess0["configured"] is True

        # 2. Wrong password returns 401
        bad = client.post("/api/ledger/login", json={"password": "WrongPassword"})
        assert bad.status_code == 401

        # 3. Correct password logs in, sets HttpOnly cookie, and unlocks /api/ledger/config
        good = client.post("/api/ledger/login", json={"password": "ClinicPass99"})
        assert good.status_code == 200
        body = good.json()
        assert body["ok"] is True and body["authenticated"] is True and body["token"]

        sess1 = client.get("/api/ledger/session").json()
        assert sess1["authenticated"] is True

        # 4. Read full states_config.json
        get_res = client.get("/api/ledger/config")
        assert get_res.status_code == 200
        cfg_data = get_res.json()["config"]
        assert "GENERAL_ASSISTANT" in cfg_data["personas"]

        # 5. Modify a state + save persistently to disk
        cfg_data["personas"]["GENERAL_ASSISTANT"]["states"]["Weather Inquiry"] = {
            "description": "User asks about today's weather.",
            "intent": "chat",
            "decision": "keep",
            "priority": 60,
            "keywords": ["weather", "rain", "மழை", "வானிலை"],
            "llm_context": "Respond helpfully about weather in concise spoken Tanglish.",
            "templates": ["இன்னைக்கு வானிலை பத்தி என்ன தெரிஞ்சுக்கணும் சொல்லுங்க."],
        }

        put_res = client.put("/api/ledger/config", json={"config": cfg_data})
        assert put_res.status_code == 200
        assert put_res.json()["ok"] is True

        # Verify persisted on disk AND hot-reloaded into PersonaStatesRegistry
        on_disk = json.loads(tmp_cfg.read_text(encoding="utf-8"))
        assert "Weather Inquiry" in on_disk["personas"]["GENERAL_ASSISTANT"]["states"]
        assert tmp_reg.get_state_definition("Weather Inquiry", "GENERAL_ASSISTANT") is not None

        # 6. Invalid schema is cleanly rejected with 400
        bad_save = client.put("/api/ledger/config", json={"config": {"personas": {}}})
        assert bad_save.status_code == 400

        # 7. SPA routes /login and /ledger serve index.html
        for spa_path in ("/", "/login", "/ledger"):
            r_spa = client.get(spa_path)
            assert r_spa.status_code == 200
            assert "text/html" in r_spa.headers.get("content-type", "")

        # 8. Logout clears session cookie
        out = client.post("/api/ledger/logout")
        assert out.status_code == 200
        assert client.get("/api/ledger/config").status_code == 401
