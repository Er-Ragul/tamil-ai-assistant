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
        assert "RECEPTIONIST" in cfg_data["personas"]
        assert len(cfg_data["personas"]["RECEPTIONIST"]["doctors"]) == 19

        # 5. Modify a state + add a custom doctor + save persistently to disk
        cfg_data["personas"]["RECEPTIONIST"]["states"]["Lab Test Inquiry"] = {
            "description": "Caller asks about blood or lab tests.",
            "intent": "keep",
            "decision": "lab_inquiry",
            "priority": 75,
            "keywords": ["lab test", "blood test", "ரத்த பரிசோதனை"],
            "llm_context": "Share lab timings (7 AM to 8 PM).",
            "templates": ["நம்ம hospital lab morning 7 AM-ல இருந்து 8 PM வரைக்கும் open-ஆ இருக்கும்."],
        }
        cfg_data["personas"]["RECEPTIONIST"]["hospital_timing"] = "7:30 AM - 9:30 PM"
        cfg_data["personas"]["RECEPTIONIST"]["doctors"][0]["available"] = False
        cfg_data["personas"]["RECEPTIONIST"]["doctors"][0]["available_timing"] = "10:00 AM - 1:00 PM"
        cfg_data["personas"]["RECEPTIONIST"]["doctors"].append(
            {
                "name": "Dr. Kavitha R",
                "department": "Pediatrics",
                "available": True,
                "available_timing": "9:30 AM - 4:30 PM",
                "aliases": ["dr kavitha", "கவிதா"],
                "specialty_keywords": ["pediatrics", "child doctor", "குழந்தை"],
            }
        )

        put_res = client.put("/api/ledger/config", json={"config": cfg_data})
        assert put_res.status_code == 200
        assert put_res.json()["ok"] is True

        # Verify persisted on disk AND hot-reloaded into PersonaStatesRegistry
        on_disk = json.loads(tmp_cfg.read_text(encoding="utf-8"))
        assert "Lab Test Inquiry" in on_disk["personas"]["RECEPTIONIST"]["states"]
        assert on_disk["personas"]["RECEPTIONIST"]["hospital_timing"] == "7:30 AM - 9:30 PM"
        assert on_disk["personas"]["RECEPTIONIST"]["doctors"][0]["available"] is False
        assert on_disk["personas"]["RECEPTIONIST"]["doctors"][0]["available_timing"] == "10:00 AM - 1:00 PM"
        assert len(on_disk["personas"]["RECEPTIONIST"]["doctors"]) == 20
        assert tmp_reg.get_state_definition("Lab Test Inquiry", "RECEPTIONIST") is not None
        assert len(tmp_reg.get_doctors("RECEPTIONIST")) == 20
        assert tmp_reg.get_doctors("RECEPTIONIST")[0].available is False
        assert tmp_reg.get_doctors("RECEPTIONIST")[0].available_timing == "10:00 AM - 1:00 PM"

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


def test_ledger_appointment_endpoints_auth_validation_and_env_persistence(tmp_path: Path) -> None:
    """Verify /api/ledger/endpoints reads, validates, and atomically updates appointment URLs in `.env`."""
    from app.config.settings import reload_env_settings

    tmp_env = tmp_path / ".env"
    tmp_env.write_text(
        "# Hospital Voice AI config\n"
        'AI_TITLE="Ragul Multi Speciality Hospital"\n'
        "BOOKING_API_URL=http://127.0.0.1:5678/webhook/book-appointment\n"
        "CHECK_APPOINTMENT_API_URL=http://127.0.0.1:5678/webhook/check-appointment\n"
        "RESCHEDULE_APPOINTMENT_API_URL=http://127.0.0.1:5678/webhook/reschedule-appointment\n"
        "CANCEL_APPOINTMENT_API_URL=http://127.0.0.1:5678/webhook/cancel-appointment\n"
        "REVOKE_CANCELLATION_API_URL=http://127.0.0.1:5678/webhook/revoke-cancellation\n"
        "TOOL_API_SECRET=keep_this_secret_intact\n",
        encoding="utf-8",
    )

    pw_hash = hash_ledger_password("EndpointPass#2026", iterations=50_000)
    app = create_app()
    with (
        patch("app.api.routes._get_live_ledger_auth_config", return_value=(pw_hash, "test-secret", 3600)),
        patch("app.api.routes._get_ledger_env_file", return_value=tmp_env),
        TestClient(app) as client,
    ):
        # 1. Unauthenticated requests rejected with 401
        assert client.get("/api/ledger/endpoints").status_code == 401
        assert client.put("/api/ledger/endpoints", json={"endpoints": {"BOOKING_API_URL": ""}}).status_code == 401

        # 2. Authenticate
        login = client.post("/api/ledger/login", json={"password": "EndpointPass#2026"})
        assert login.status_code == 200

        # 3. Read current 5 appointment endpoints
        r_get = client.get("/api/ledger/endpoints")
        assert r_get.status_code == 200
        body = r_get.json()
        assert body["ok"] is True
        assert len(body["specs"]) == 5
        assert body["endpoints"]["BOOKING_API_URL"] == "http://127.0.0.1:5678/webhook/book-appointment"
        assert body["endpoints"]["REVOKE_CANCELLATION_API_URL"] == "http://127.0.0.1:5678/webhook/revoke-cancellation"

        # 4. Update all 5 appointment URLs -> persisted cleanly in .env while preserving comments & secrets
        new_urls = {
            "BOOKING_API_URL": "https://clinic.local:8443/webhook/book-appointment",
            "CHECK_APPOINTMENT_API_URL": "https://clinic.local:8443/webhook/check-appointment",
            "RESCHEDULE_APPOINTMENT_API_URL": "https://clinic.local:8443/webhook/reschedule-appointment",
            "CANCEL_APPOINTMENT_API_URL": "https://clinic.local:8443/webhook/cancel-appointment",
            "REVOKE_CANCELLATION_API_URL": "",
        }
        r_put = client.put("/api/ledger/endpoints", json={"endpoints": new_urls})
        assert r_put.status_code == 200
        assert r_put.json()["endpoints"] == new_urls

        raw_disk = tmp_env.read_text(encoding="utf-8")
        assert "# Hospital Voice AI config" in raw_disk
        assert 'AI_TITLE="Ragul Multi Speciality Hospital"' in raw_disk
        assert "TOOL_API_SECRET=keep_this_secret_intact" in raw_disk
        assert "BOOKING_API_URL=https://clinic.local:8443/webhook/book-appointment" in raw_disk
        assert "REVOKE_CANCELLATION_API_URL=\n" in raw_disk

        # Hot-reload verification from updated .env
        reloaded = reload_env_settings(tmp_env)
        assert reloaded.booking_api_url == "https://clinic.local:8443/webhook/book-appointment"
        assert reloaded.check_appointment_api_url == "https://clinic.local:8443/webhook/check-appointment"
        assert reloaded.revoke_cancellation_api_url == ""

        # 5. Reject non-allowlisted keys, invalid URL schemes, and newline injection with 400
        assert (
            client.put(
                "/api/ledger/endpoints",
                json={"endpoints": {"TOOL_API_SECRET": "hacked"}},
            ).status_code
            == 400
        )
        assert (
            client.put(
                "/api/ledger/endpoints",
                json={"endpoints": {"BOOKING_API_URL": "ftp://invalid.local/book"}},
            ).status_code
            == 400
        )
        assert (
            client.put(
                "/api/ledger/endpoints",
                json={"endpoints": {"BOOKING_API_URL": "http://127.0.0.1:5678/book\nTOOL_API_SECRET=evil"}},
            ).status_code
            == 400
        )

