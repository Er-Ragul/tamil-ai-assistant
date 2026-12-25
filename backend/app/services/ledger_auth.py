"""Encrypted password authentication & signed session tokens for the `/ledger` config UI.

Passwords are stored in `.env` as salted PBKDF2-HMAC-SHA256 hashes:
    LEDGER_PASSWORD_HASH=pbkdf2_sha256$<iterations>$<salt_b64url>$<derived_key_b64url>

Sessions use HS256 signed JWTs (stored in an HttpOnly cookie AND optionally passed as
`Authorization: Bearer <token>`) keyed from the active password hash + `TOOL_API_SECRET`
so changing the password hash in `.env` immediately invalidates all prior sessions.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Dict, Optional, Tuple

LEDGER_COOKIE_NAME = "ledger_session"
LEDGER_HASH_PREFIX = "pbkdf2_sha256"
DEFAULT_PBKDF2_ITERATIONS = 200_000
LEDGER_JWT_ISS = "tamil-voice-ai-ledger"
LEDGER_JWT_AUD = "ledger-ui"


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    pad = "=" * ((4 - (len(val) % 4)) % 4)
    return base64.urlsafe_b64decode((val + pad).encode("ascii"))


def hash_ledger_password(
    password: str,
    *,
    iterations: int = DEFAULT_PBKDF2_ITERATIONS,
    salt: Optional[bytes] = None,
) -> str:
    """Encrypt a plaintext password into a salted PBKDF2-HMAC-SHA256 hash for `.env`."""
    if not password:
        raise ValueError("Password cannot be empty.")
    salt_bytes = salt if salt is not None else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_bytes,
        int(iterations),
        dklen=32,
    )
    return f"{LEDGER_HASH_PREFIX}${int(iterations)}${_b64url_encode(salt_bytes)}${_b64url_encode(dk)}"


def verify_ledger_password(password: str, stored_hash: str) -> bool:
    """Verify a submitted plaintext password against `.env`'s encrypted `LEDGER_PASSWORD_HASH`."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.strip().split("$")
    if len(parts) != 4 or parts[0] != LEDGER_HASH_PREFIX:
        return False
    try:
        iterations = int(parts[1])
        if iterations < 10_000 or iterations > 5_000_000:
            return False
        salt_bytes = _b64url_decode(parts[2])
        expected_dk = _b64url_decode(parts[3])
    except Exception:
        return False
    computed_dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_bytes,
        iterations,
        dklen=len(expected_dk),
    )
    return hmac.compare_digest(computed_dk, expected_dk)


def derive_ledger_signing_key(password_hash: str, tool_secret: str = "") -> str:
    """Derive a deterministic HS256 signing secret tied to the active password hash."""
    material = f"ledger-session-v1:{password_hash.strip()}:{tool_secret.strip()}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def mint_ledger_session_token(
    *,
    password_hash: str,
    tool_secret: str = "",
    ttl_seconds: int = 3600,
) -> Tuple[str, int]:
    """Mint a short-lived HS256 session JWT for `/ledger` access. Returns `(token, exp_unix)`."""
    now = int(time.time())
    exp = now + max(60, int(ttl_seconds))
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "iss": LEDGER_JWT_ISS,
        "aud": LEDGER_JWT_AUD,
        "sub": "ledger-admin",
        "iat": now,
        "nbf": now,
        "exp": exp,
        "jti": secrets.token_hex(12),
    }
    signing_key = derive_ledger_signing_key(password_hash, tool_secret)
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(signing_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}", exp


def verify_ledger_session_token(
    token: str,
    *,
    password_hash: str,
    tool_secret: str = "",
    leeway_seconds: int = 15,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Verify an HS256 ledger session token. Returns `(is_valid, reason_code, payload)`."""
    if not token or not password_hash:
        return False, "MISSING_TOKEN", None
    parts = token.strip().split(".")
    if len(parts) != 3:
        return False, "MALFORMED_TOKEN", None
    try:
        header = json.loads(_b64url_decode(parts[0]).decode("utf-8"))
        payload = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
    except Exception:
        return False, "MALFORMED_TOKEN", None
    if not isinstance(header, dict) or header.get("alg") != "HS256":
        return False, "UNSUPPORTED_ALG", None
    if not isinstance(payload, dict):
        return False, "MALFORMED_TOKEN", None

    signing_key = derive_ledger_signing_key(password_hash, tool_secret)
    expected_sig = _b64url_encode(
        hmac.new(signing_key.encode("utf-8"), f"{parts[0]}.{parts[1]}".encode("ascii"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(parts[2], expected_sig):
        return False, "INVALID_SIGNATURE", None

    now = int(time.time())
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or now >= int(exp) + leeway_seconds:
        return False, "SESSION_EXPIRED", None
    if payload.get("iss") != LEDGER_JWT_ISS or payload.get("aud") != LEDGER_JWT_AUD:
        return False, "INVALID_CLAIMS", None
    return True, "OK", payload
