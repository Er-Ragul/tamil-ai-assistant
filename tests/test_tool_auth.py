"""Automated security tests for HS256 JWT tool-calling authentication & n8n ai-middleware.json."""

from __future__ import annotations

import base64
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict

import pytest

from app.config.settings import Settings
from app.services.booking_tool_service import execute_booking_post
from app.services.tool_auth import (
    compute_body_sha256,
    generate_secret,
    generate_tool_jwt,
    inspect_jwt_expiry,
    verify_tool_jwt,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
N8N_WORKFLOW_PATH = PROJECT_ROOT / "n8n_api" / "ai-middleware.json"


def test_hs256_jwt_generate_verify_expiry_tamper_and_mitm_body_binding() -> None:
    secret = generate_secret(32)
    assert len(secret) == 64

    body = json.dumps(
        {"patient_name": "V. பானு", "phone_number": "7010623482", "appointment_date": "2026-12-26"},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    body_hash = compute_body_sha256(body)

    # 1. Valid token with body hash passes
    tok = generate_tool_jwt(secret, ttl_seconds=3600, body_sha256=body_hash)
    ok, code, payload = verify_tool_jwt(tok, secret, raw_body=body)
    assert ok is True
    assert code == "OK"
    assert payload is not None
    assert payload["iss"] == "tamil-voice-ai"
    assert payload["aud"] == "n8n-ai-middleware"

    # 2. MITM body manipulation (changed 1 digit in phone_number) is caught immediately!
    tampered_body = body.replace(b"7010623482", b"7010623489")
    ok_mitm, code_mitm, _ = verify_tool_jwt(tok, secret, raw_body=tampered_body)
    assert ok_mitm is False
    assert code_mitm == "BODY_TAMPERED"

    # 3. Payload tampering fails signature verification
    h, p, s = tok.split(".")
    p_bytes = json.loads(base64.urlsafe_b64decode(p + "=" * ((4 - len(p) % 4) % 4)))
    p_bytes["exp"] = int(time.time()) + 99999999
    tampered_p = base64.urlsafe_b64encode(json.dumps(p_bytes, separators=(",", ":")).encode()).rstrip(b"=").decode()
    ok_sig, code_sig, _ = verify_tool_jwt(f"{h}.{tampered_p}.{s}", secret)
    assert ok_sig is False
    assert code_sig == "INVALID_SIGNATURE"

    # 4. alg="none" attack is strictly blocked
    none_hdr = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').rstrip(b"=").decode()
    ok_none, code_none, _ = verify_tool_jwt(f"{none_hdr}.{p}.", secret)
    assert ok_none is False
    assert code_none == "UNSUPPORTED_ALG"

    # 5. Expired token is rejected
    expired_tok = generate_tool_jwt(secret, ttl_seconds=60, now_ts=int(time.time()) - 500)
    ok_exp, code_exp, _ = verify_tool_jwt(expired_tok, secret)
    assert ok_exp is False
    assert code_exp == "TOKEN_EXPIRED"
    is_exp, _ = inspect_jwt_expiry(expired_tok)
    assert is_exp is True

    # 6. Wrong secret is rejected
    ok_wrong, code_wrong, _ = verify_tool_jwt(tok, generate_secret(32))
    assert ok_wrong is False
    assert code_wrong == "INVALID_SIGNATURE"


def test_n8n_ai_middleware_workflow_validates_all_5_routes_and_js_matches_python() -> None:
    wf = json.loads(N8N_WORKFLOW_PATH.read_text(encoding="utf-8"))
    nodes_by_name = {n["name"]: n for n in wf["nodes"]}
    conns = wf["connections"]

    expected_routes = [
        ("book-appointment", "book", "is-update-booking-mode"),
        ("check-appointment", "check", "mongodb-find-appointment"),
        ("reschedule-appointment", "reschedule", "mongodb-find-for-reschedule"),
        ("cancel-appointment", "cancel", "mongodb-find-for-cancel"),
        ("revoke-cancellation", "revoke", "mongodb-find-for-revoke"),
    ]

    for wh_name, slug, downstream in expected_routes:
        val_name = f"validate-token-{slug}"
        if_name = f"auth-valid-{slug}"
        unauth_name = f"unauthorized-{slug}"
        assert val_name in nodes_by_name
        assert if_name in nodes_by_name
        assert unauth_name in nodes_by_name
        assert nodes_by_name[unauth_name]["parameters"]["options"]["responseCode"] == 401

        assert conns[wh_name]["main"][0][0]["node"] == val_name
        assert conns[val_name]["main"][0][0]["node"] == if_name
        assert conns[if_name]["main"][0][0]["node"] == downstream
        assert conns[if_name]["main"][1][0]["node"] == unauth_name

    # Execute the EXACT embedded JavaScript validator from n8n_api/ai-middleware.json in Node.js!
    js_code = nodes_by_name["validate-token-book"]["parameters"]["jsCode"]
    secret = generate_secret(32)
    sample_body = {
        "session_id": "ws-test-1",
        "patient_name": "V. பானு",
        "patient_age": 34,
        "phone_number": "7010623482",
        "reason_for_consultation": "காய்ச்சல்",
        "appointment_date": "2026-12-26",
    }
    raw_body = json.dumps(sample_body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    valid_tok = generate_tool_jwt(secret, ttl_seconds=3600)
    bound_tok = generate_tool_jwt(secret, ttl_seconds=300, body_sha256=compute_body_sha256(raw_body))
    expired_tok = generate_tool_jwt(secret, ttl_seconds=60, now_ts=int(time.time()) - 500)
    h, p, s = valid_tok.split(".")
    tampered_tok = f"{h}.{p}.{'A' * len(s)}"
    none_hdr = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').rstrip(b"=").decode()
    none_tok = f"{none_hdr}.{p}."

    cases = [
        ("valid_bearer", {"Authorization": f"Bearer {valid_tok}"}, sample_body, True, "OK"),
        ("valid_x_api_token", {"x-api-token": valid_tok}, sample_body, True, "OK"),
        ("valid_body_bound_tamil", {"Authorization": f"Bearer {bound_tok}"}, sample_body, True, "OK"),
        (
            "mitm_body_tampered",
            {"Authorization": f"Bearer {bound_tok}"},
            {**sample_body, "phone_number": "9999999999"},
            False,
            "BODY_TAMPERED",
        ),
        ("missing_token", {}, sample_body, False, "MISSING_TOKEN"),
        ("expired_token", {"Authorization": f"Bearer {expired_tok}"}, sample_body, False, "TOKEN_EXPIRED"),
        ("tampered_sig", {"Authorization": f"Bearer {tampered_tok}"}, sample_body, False, "INVALID_SIGNATURE"),
        ("alg_none_attack", {"Authorization": f"Bearer {none_tok}"}, sample_body, False, "UNSUPPORTED_ALG"),
    ]

    runner = (
        "const fn = new Function('$json', '$env', process.env.JS_CODE);\n"
        "const cases = JSON.parse(process.env.TEST_CASES);\n"
        "const envObj = { TOOL_API_SECRET: process.env.TEST_SECRET };\n"
        "const out = cases.map(([name, headers, body]) => {\n"
        "  const res = fn({ headers, body }, envObj);\n"
        "  return { name, valid: res._auth.valid, code: res._auth.code };\n"
        "});\n"
        "// Also simulate n8n v2 N8N_BLOCK_ENV_ACCESS_IN_NODE=true throwing Proxy on $env!\n"
        "const blockedEnv = new Proxy({}, { get() { throw new Error('access to env vars denied'); } });\n"
        "const jsWithFallback = process.env.JS_CODE.replace('CHANGE_ME_SET_TOOL_API_SECRET', process.env.TEST_SECRET);\n"
        "const fnBlocked = new Function('$json', '$env', jsWithFallback);\n"
        "const blockedRes = fnBlocked({ headers: cases[0][1], body: cases[0][2] }, blockedEnv);\n"
        "out.push({ name: 'env_blocked_fallback', valid: blockedRes._auth.valid, code: blockedRes._auth.code });\n"
        "console.log(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        ["node", "-e", runner],
        env={
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "JS_CODE": js_code,
            "TEST_SECRET": secret,
            "TEST_CASES": json.dumps([[n, hd, bd] for n, hd, bd, _, _ in cases], ensure_ascii=False),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    results = {r["name"]: r for r in json.loads(proc.stdout)}
    for name, _, _, exp_valid, exp_code in cases:
        assert results[name]["valid"] is exp_valid, f"{name}: got {results[name]}"
        assert results[name]["code"] == exp_code, f"{name}: got {results[name]}"
    assert results["env_blocked_fallback"]["valid"] is True
    assert results["env_blocked_fallback"]["code"] == "OK"


@pytest.mark.asyncio
async def test_execute_booking_post_enforces_token_and_auto_signs_with_secret() -> None:
    secret = generate_secret(32)
    received: Dict[str, Any] = {}

    class _AuthWebhookHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            auth = self.headers.get("Authorization", "")
            tok = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("X-API-Token", "")
            ok, code, payload = verify_tool_jwt(tok, secret, raw_body=raw)
            received["last_code"] = code
            received["last_auth"] = auth
            if not ok:
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"ok": False, "status": "unauthorized", "error_code": code}).encode())
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True, "status": "booked", "sub": payload.get("sub")}).encode())

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    srv = HTTPServer(("127.0.0.1", 0), _AuthWebhookHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{port}/webhook/book-appointment"
    sample = {"patient_name": "ராகுல்", "phone_number": "7010623482", "appointment_date": "2026-12-26"}

    try:
        # 1. No token -> HTTP 401 unauthorized
        res_unauth = await execute_booking_post(sample, api_url=url, settings=Settings(tool_api_token="", tool_api_secret=""))
        assert res_unauth.ok is False
        assert res_unauth.status == "unauthorized"
        assert res_unauth.http_status == 401

        # 2. Valid static TOOL_API_TOKEN -> HTTP 200 OK
        tok = generate_tool_jwt(secret, ttl_seconds=3600)
        res_tok = await execute_booking_post(sample, api_url=url, settings=Settings(tool_api_token=tok))
        assert res_tok.ok is True
        assert res_tok.status == "success"
        assert received["last_code"] == "OK"

        # 3. Expired TOOL_API_TOKEN -> blocked client-side before network call!
        exp_tok = generate_tool_jwt(secret, ttl_seconds=60, now_ts=int(time.time()) - 500)
        res_exp = await execute_booking_post(sample, api_url=url, settings=Settings(tool_api_token=exp_tok))
        assert res_exp.ok is False
        assert res_exp.status == "token_expired"

        # 4. TOOL_API_SECRET auto-mints body-bound short-lived JWT -> HTTP 200 OK
        res_auto = await execute_booking_post(
            sample,
            api_url=url,
            settings=Settings(tool_api_token="", tool_api_secret=secret, tool_api_token_ttl_seconds=120),
        )
        assert res_auto.ok is True
        assert res_auto.status == "success"
        assert received["last_code"] == "OK"
    finally:
        srv.shutdown()
        srv.server_close()


def test_generate_tool_token_cli_end_to_end() -> None:
    proc = subprocess.run(
        ["python3", str(PROJECT_ROOT / "scripts" / "generate_tool_token.py"), "--new-secret", "--expires-in", "24h"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    secret_line = next(l.strip() for l in out.splitlines() if l.strip().startswith("TOOL_API_SECRET="))
    token_line = next(l.strip() for l in out.splitlines() if l.strip().startswith("TOOL_API_TOKEN="))
    secret = secret_line.split("=", 1)[1].strip()
    token = token_line.split("=", 1)[1].strip()

    verify_proc = subprocess.run(
        [
            "python3",
            str(PROJECT_ROOT / "scripts" / "generate_tool_token.py"),
            "--verify",
            token,
            "--secret",
            secret,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "VALID (OK)" in verify_proc.stdout
