"""Tamper-proof, expiry-enforced HS256 JWT authentication for AI -> n8n tool calling.

Zero external dependencies (Python stdlib `hmac`, `hashlib`, `base64`, `json`, `secrets`).
Fully compatible with the pure-JS HS256 JWT verifier embedded inside `n8n_api/ai-middleware.json`.

Security properties:
  - Cryptographic integrity: HMAC-SHA256 signature (`alg: "HS256"` strictly enforced; blocks `alg: "none"`).
  - Constant-time comparison (`hmac.compare_digest`) to prevent timing side-channels.
  - Mandatory expiry (`exp`) + issued-at (`iat`) + unique token ID (`jti`) to limit replay window.
  - Optional request-body binding (`body_sha256`) when auto-minting per-request tokens via `TOOL_API_SECRET`
    so a man-in-the-middle attacker cannot tamper with the JSON body even if intercepting traffic.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Dict, Optional, Tuple

DEFAULT_ISSUER = "tamil-voice-ai"
DEFAULT_AUDIENCE = "n8n-ai-middleware"


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * ((4 - (len(segment) % 4)) % 4)
    return base64.urlsafe_b64decode((segment + padding).encode("ascii"))


def generate_secret(num_bytes: int = 32) -> str:
    """Generate a cryptographically secure random signing secret (default: 256-bit hex)."""
    return secrets.token_hex(max(16, int(num_bytes)))


def compute_body_sha256(raw_body: bytes) -> str:
    """Return lowercase SHA-256 hex digest of the exact HTTP JSON request bytes."""
    return hashlib.sha256(raw_body).hexdigest()


def generate_tool_jwt(
    secret: str,
    *,
    ttl_seconds: int = 86400,
    subject: str = "tamil-voice-ai-agent",
    scope: str = "appointments:rw",
    issuer: str = DEFAULT_ISSUER,
    audience: str = DEFAULT_AUDIENCE,
    body_sha256: Optional[str] = None,
    now_ts: Optional[int] = None,
) -> str:
    """Create a signed RFC 7519 HS256 JWT with mandatory expiry (`exp`)."""
    secret_clean = (secret or "").strip()
    if len(secret_clean) < 16:
        raise ValueError("Signing secret must be at least 16 characters (recommended: 64 hex chars / 256 bits).")
    ttl = int(ttl_seconds)
    if ttl <= 0:
        raise ValueError("ttl_seconds must be a positive integer.")

    iat = int(now_ts if now_ts is not None else time.time())
    exp = iat + ttl

    header = {"alg": "HS256", "typ": "JWT"}
    payload: Dict[str, Any] = {
        "iss": issuer,
        "aud": audience,
        "sub": subject,
        "scope": scope,
        "iat": iat,
        "nbf": iat,
        "exp": exp,
        "jti": secrets.token_hex(16),
    }
    if body_sha256:
        payload["body_sha256"] = body_sha256

    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret_clean.encode("utf-8"), signing_input, hashlib.sha256).digest()
    sig_b64 = _b64url_encode(sig)
    return f"{header_b64}.{payload_b64}.{sig_b64}"


def verify_tool_jwt(
    token: str,
    secret: str,
    *,
    expected_issuer: str = DEFAULT_ISSUER,
    expected_audience: str = DEFAULT_AUDIENCE,
    raw_body: Optional[bytes] = None,
    leeway_seconds: int = 30,
    now_ts: Optional[int] = None,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Verify an HS256 JWT signature, expiry, issuer/audience, and optional body SHA-256."""
    raw = (token or "").strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    if not raw:
        return False, "MISSING_TOKEN", None

    secret_clean = (secret or "").strip()
    if not secret_clean:
        return False, "SERVER_SECRET_NOT_CONFIGURED", None

    parts = raw.split(".")
    if len(parts) != 3:
        return False, "MALFORMED_TOKEN", None
    header_b64, payload_b64, sig_b64 = parts

    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return False, "MALFORMED_TOKEN", None

    if not isinstance(header, dict) or not isinstance(payload, dict):
        return False, "MALFORMED_TOKEN", None

    # Strictly enforce HS256 (blocks `alg: none` and asymmetric downgrade attacks)
    if header.get("alg") != "HS256" or header.get("typ") not in (None, "JWT"):
        return False, "UNSUPPORTED_ALG", None

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(secret_clean.encode("utf-8"), signing_input, hashlib.sha256).digest()
    expected_sig_b64 = _b64url_encode(expected_sig)
    if not hmac.compare_digest(sig_b64, expected_sig_b64):
        return False, "INVALID_SIGNATURE", None

    now = int(now_ts if now_ts is not None else time.time())
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or isinstance(exp, bool):
        return False, "MISSING_EXPIRY", None
    if now >= int(exp) + max(0, int(leeway_seconds)):
        return False, "TOKEN_EXPIRED", None

    nbf = payload.get("nbf")
    if isinstance(nbf, (int, float)) and not isinstance(nbf, bool):
        if now + max(0, int(leeway_seconds)) < int(nbf):
            return False, "TOKEN_NOT_YET_VALID", None

    if expected_issuer and payload.get("iss") != expected_issuer:
        return False, "INVALID_ISSUER", None
    if expected_audience and payload.get("aud") != expected_audience:
        return False, "INVALID_AUDIENCE", None

    bound_hash = payload.get("body_sha256")
    if bound_hash is not None and raw_body is not None:
        actual_hash = compute_body_sha256(raw_body)
        if not hmac.compare_digest(str(bound_hash), actual_hash):
            return False, "BODY_TAMPERED", None

    return True, "OK", payload


def inspect_jwt_expiry(token: str, *, now_ts: Optional[int] = None) -> Tuple[bool, Optional[int]]:
    """Lightweight client-side inspection of a JWT's `exp` claim.

    Returns `(is_expired, exp_unix_ts)`. Non-JWT opaque tokens return `(False, None)`.
    """
    raw = (token or "").strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    parts = raw.split(".")
    if len(parts) != 3:
        return False, None
    try:
        payload = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
        if not isinstance(payload, dict):
            return False, None
        exp = payload.get("exp")
        if isinstance(exp, (int, float)) and not isinstance(exp, bool):
            now = int(now_ts if now_ts is not None else time.time())
            return (now >= int(exp)), int(exp)
    except Exception:
        return False, None
    return False, None
