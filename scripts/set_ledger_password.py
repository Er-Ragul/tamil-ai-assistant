#!/usr/bin/env python3
"""Generate or update the encrypted LEDGER_PASSWORD_HASH in `.env` for `/ledger` access.

Usage:
  python3 scripts/set_ledger_password.py --password "YourStrongPassword" --write-env
  python3 scripts/set_ledger_password.py   # prompts interactively & prints hash
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.ledger_auth import hash_ledger_password  # noqa: E402


def _upsert_env_key(env_path: Path, key: str, value: str) -> None:
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.is_file() else []
    prefix = f"{key}="
    replaced = False
    out = []
    for line in lines:
        if line.startswith(prefix):
            # Use single quotes so bash `source .env` (set -u) never expands `$200000` / `$salt`
            out.append(f"{key}='{value}'")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        if out and out[-1].strip():
            out.append("")
        out.append("# Encrypted PBKDF2-HMAC-SHA256 password hash for /login -> /ledger state config editor")
        out.append(f"{key}='{value}'")
    env_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Encrypt a password for LEDGER_PASSWORD_HASH in .env")
    parser.add_argument("--password", type=str, default=None, help="Plaintext password to encrypt")
    parser.add_argument("--write-env", action="store_true", help="Write LEDGER_PASSWORD_HASH directly into .env")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env", help="Target .env file path")
    args = parser.parse_args()

    pw = args.password
    if pw is None:
        pw = getpass.getpass("Enter new Ledger password: ")
        confirm = getpass.getpass("Confirm Ledger password: ")
        if pw != confirm:
            print("Error: passwords do not match.", file=sys.stderr)
            return 1
    if len(pw) < 4:
        print("Error: password must be at least 4 characters.", file=sys.stderr)
        return 1

    hashed = hash_ledger_password(pw)
    if args.write_env:
        _upsert_env_key(args.env_file, "LEDGER_PASSWORD_HASH", hashed)
        print(f"Updated LEDGER_PASSWORD_HASH in {args.env_file}")
    else:
        print(f"LEDGER_PASSWORD_HASH='{hashed}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
