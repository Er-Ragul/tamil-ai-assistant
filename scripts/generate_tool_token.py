#!/usr/bin/env python3
"""CLI utility to generate & verify tamper-proof HS256 JWT tokens with expiry for n8n tool calling.

Examples:
  # 1. Generate a brand-new 256-bit secret + a 24-hour signed token:
  python3 scripts/generate_tool_token.py --new-secret --expires-in 24h

  # 2. Mint a 7-day token using your existing TOOL_API_SECRET:
  python3 scripts/generate_tool_token.py --secret "$TOOL_API_SECRET" --expires-in 7d

  # 3. Verify an existing token and inspect its expiry:
  python3 scripts/generate_tool_token.py --verify "<JWT_TOKEN>" --secret "$TOOL_API_SECRET"
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.tool_auth import generate_secret, generate_tool_jwt, verify_tool_jwt


def parse_duration_seconds(spec: str) -> int:
    s = (spec or "").strip().lower()
    m = re.fullmatch(r"(\d+)\s*([smhd]?)", s)
    if not m:
        raise ValueError(f"Invalid duration {spec!r}. Use e.g. 30m, 12h, 24h, 7d, or 3600s.")
    val = int(m.group(1))
    unit = m.group(2) or "s"
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
    return val * mult


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify HS256 JWT tokens for Tamil Voice AI -> n8n webhooks.")
    parser.add_argument("--secret", default="", help="Shared 256-bit HMAC signing secret (same secret configured in n8n).")
    parser.add_argument("--new-secret", action="store_true", help="Generate a new cryptographically random 256-bit secret.")
    parser.add_argument("--expires-in", default="24h", help="Token lifetime (e.g. 15m, 12h, 24h, 7d, 3600s). Default: 24h.")
    parser.add_argument("--subject", default="tamil-voice-ai-agent", help="JWT subject (`sub`) claim.")
    parser.add_argument("--scope", default="appointments:rw", help="JWT scope claim.")
    parser.add_argument("--verify", default="", help="Verify an existing JWT token against --secret.")
    args = parser.parse_args()

    if args.verify:
        if not args.secret:
            print("ERROR: --secret is required with --verify.", file=sys.stderr)
            return 2
        ok, code, payload = verify_tool_jwt(args.verify, args.secret)
        if ok and payload is not None:
            exp_iso = datetime.fromtimestamp(int(payload["exp"]), tz=timezone.utc).isoformat()
            print(f"VALID ({code}) | sub={payload.get('sub')} | scope={payload.get('scope')} | exp={exp_iso}")
            return 0
        print(f"INVALID ({code})", file=sys.stderr)
        return 1

    secret = args.secret.strip()
    if args.new_secret or not secret:
        secret = generate_secret(32)

    ttl_s = parse_duration_seconds(args.expires_in)
    token = generate_tool_jwt(secret, ttl_seconds=ttl_s, subject=args.subject, scope=args.scope)
    ok, _, payload = verify_tool_jwt(token, secret)
    assert ok and payload is not None
    exp_iso = datetime.fromtimestamp(int(payload["exp"]), tz=timezone.utc).isoformat()

    print("=" * 72)
    print("  Tamil Voice AI <-> n8n HS256 Signed Tool Token")
    print("=" * 72)
    print(f"  Expires (UTC) : {exp_iso} ({args.expires_in} / {ttl_s}s)")
    print(f"  Token ID (jti): {payload['jti']}")
    print("")
    print("  1) Set this shared secret in n8n (env var TOOL_API_SECRET or validate-auth node):")
    print(f"     TOOL_API_SECRET={secret}")
    print("")
    print("  2) Add ONE of the following to Tamil Voice AI's .env:")
    print("     # Option A — Static expiry-bound JWT token:")
    print(f"     TOOL_API_TOKEN={token}")
    print("")
    print("     # Option B — Auto-mint fresh 5-minute body-bound JWT per request (strongest MITM protection):")
    print(f"     TOOL_API_SECRET={secret}")
    print("     TOOL_API_TOKEN_TTL_SECONDS=300")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
