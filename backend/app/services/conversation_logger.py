"""Structured JSONL conversation & latency logger for live voice pipeline analysis.

Active ONLY when LOG_CONVERSATION_TEXT=true in .env.
Writes UTF-8 JSONL entries to <project_root>/logs/conversations.jsonl.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from typing import Any, Dict

from app.config import get_settings

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()


def log_conversation_event(event: Dict[str, Any]) -> None:
    """Append a structured UTF-8 JSONL record to logs/conversations.jsonl when enabled."""
    settings = get_settings()
    if not settings.log_conversation_text:
        return

    record = {
        "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds"),
        **event,
    }
    log_dir = settings.project_root / "logs"
    log_file = log_dir / "conversations.jsonl"
    try:
        with _log_lock:
            log_dir.mkdir(parents=True, exist_ok=True)
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.warning("Failed writing conversation log: %s", exc)
