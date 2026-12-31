"""Structured JSONL conversation & latency logger for live voice pipeline analysis.

Active whenever `LOG_CONVERSATION_TEXT=true` in `.env` (hot-reloaded dynamically).
Writes UTF-8 JSONL entries to `<project_root>/logs/conversations.jsonl` and emits
a concise readable summary line to the backend console log.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from app.config import get_settings, reload_env_settings

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()


def _live_settings():
    try:
        return reload_env_settings()
    except Exception:
        return get_settings()


def is_conversation_logging_enabled() -> bool:
    """Return live `LOG_CONVERSATION_TEXT` flag from `.env` (hot-reloaded)."""
    return bool(_live_settings().log_conversation_text)


def get_conversation_log_path() -> Path:
    """Return `<project_root>/logs/conversations.jsonl`."""
    return _live_settings().project_root / "logs" / "conversations.jsonl"


def _emit_console_summary(record: Dict[str, Any]) -> None:
    event_name = str(record.get("event") or "event")
    sid = str(record.get("session_id") or record.get("peer_id") or "-")
    user_txt = str(record.get("user_text") or "").strip()
    asst_txt = str(record.get("assistant_text") or "").strip()
    if user_txt or asst_txt:
        logger.info(
            "[CONV %s | %s] user=%r | assistant=%r",
            event_name,
            sid,
            user_txt,
            asst_txt,
        )
    else:
        logger.info("[CONV %s | %s]", event_name, sid)


def log_conversation_event(event: Dict[str, Any]) -> bool:
    """Append a structured UTF-8 JSONL record to `logs/conversations.jsonl` when enabled.

    Returns `True` if written, `False` if disabled or write failed.
    """
    settings = _live_settings()
    if not settings.log_conversation_text:
        return False

    record = {
        "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds"),
        **event,
    }
    log_dir = settings.project_root / "logs"
    log_file = log_dir / "conversations.jsonl"
    try:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _log_lock:
            log_dir.mkdir(parents=True, exist_ok=True)
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
        _emit_console_summary(record)
        return True
    except Exception as exc:
        logger.warning("Failed writing conversation log to %s: %s", log_file, exc)
        return False
