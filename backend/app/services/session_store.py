"""Persistent per-session JSON booking store for Tamil Voice AI.

Records every user input and extracted appointment detail in a structured JSON file
under `logs/sessions/<session_id>.json` so the LLM always refers to durable session
state before responding and never forgets or repeats already-answered questions —
even across long multi-turn calls.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.\-]+")


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _sanitize_session_id(session_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", (session_id or "default").strip()).strip("._-")
    return (cleaned or "default")[:80]


def _default_booking_dict() -> Dict[str, Any]:
    return {
        "intent": "book",
        "booking_for": "self",
        "booking_for_known": False,
        "is_third_party": False,
        "state_name": "Greeting",
        "patient_name": None,
        "patient_age": None,
        "health_issue": None,
        "doctor_name": None,
        "department": None,
        "doctor_timing": None,
        "excluded_doctors": [],
        "suggested_alternative_doctor": None,
        "appointment_date": None,
        "new_appointment_date": None,
        "phone_number": None,
        "phone_digit_style": "ta",
        "lookup_status": None,
        "matched_appointment": None,
        "duplicate_appointment": None,
        "booking_mode": None,
        "hospital_introduced": False,
        "verified": False,
        "confirmed": False,
        "action_completed": False,
        "booking_api_status": None,
        "booking_api_response": None,
    }


class SessionBookingStore:
    """Thread-safe JSON-backed session memory store (`logs/sessions/<session_id>.json`)."""

    def __init__(self, sessions_dir: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self._sessions_dir = sessions_dir

    @property
    def sessions_dir(self) -> Path:
        if self._sessions_dir is not None:
            d = self._sessions_dir
        else:
            d = get_settings().project_root / "logs" / "sessions"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def session_file_path(self, session_id: str) -> Path:
        return self.sessions_dir / f"{_sanitize_session_id(session_id)}.json"

    def _new_record(self, session_id: str) -> Dict[str, Any]:
        now = _now_iso()
        return {
            "session_id": _sanitize_session_id(session_id),
            "created_at": now,
            "updated_at": now,
            "turn_count": 0,
            "booking": _default_booking_dict(),
            "last_action_code": None,
            "last_assistant_text": "",
            "user_inputs": [],
        }

    def _read_unlocked(self, session_id: str) -> Optional[Dict[str, Any]]:
        path = self.session_file_path(session_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("booking"), dict):
                # Backfill any missing keys cleanly
                merged_booking = _default_booking_dict()
                merged_booking.update(data["booking"])
                data["booking"] = merged_booking
                data.setdefault("user_inputs", [])
                data.setdefault("turn_count", 0)
                data.setdefault("last_assistant_text", "")
                return data
        except Exception as exc:
            logger.warning("Failed to read session JSON %s: %s", path, exc)
        return None

    def _write_unlocked(self, session_id: str, record: Dict[str, Any]) -> Path:
        path = self.session_file_path(session_id)
        record["updated_at"] = _now_iso()
        tmp_path = path.with_suffix(".json.tmp")
        payload = json.dumps(record, ensure_ascii=False, indent=2)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, path)
        return path

    def load_session(self, session_id: str, *, reset: bool = False) -> Dict[str, Any]:
        """Load session JSON from disk (or initialize a fresh record if missing or reset=True)."""
        with self._lock:
            if not reset:
                existing = self._read_unlocked(session_id)
                if existing is not None:
                    return existing
            fresh = self._new_record(session_id)
            self._write_unlocked(session_id, fresh)
            return fresh

    def save_user_turn(
        self,
        session_id: str,
        *,
        user_text: str,
        booking_updates: Dict[str, Any],
        extracted_fields: Dict[str, Any],
        action_code: str,
        phone_digit_style: Optional[str] = None,
        reset: bool = False,
    ) -> Dict[str, Any]:
        """Persist the latest user input and updated booking fields to JSON BEFORE LLM responds."""
        with self._lock:
            record = None if reset else self._read_unlocked(session_id)
            if record is None:
                record = self._new_record(session_id)

            record["turn_count"] = int(record.get("turn_count", 0)) + 1
            booking = record["booking"]
            booking.update(booking_updates)
            booking["is_third_party"] = booking.get("booking_for", "self") != "self"
            if phone_digit_style in ("ta", "en"):
                booking["phone_digit_style"] = phone_digit_style

            record["last_action_code"] = action_code
            entry: Dict[str, Any] = {
                "turn": record["turn_count"],
                "ts": _now_iso(),
                "text": user_text,
            }
            non_empty_extracted = {k: v for k, v in extracted_fields.items() if v}
            if non_empty_extracted:
                entry["extracted"] = non_empty_extracted
            record["user_inputs"].append(entry)

            # Cap raw input log per session to last 100 turns while keeping booking dict intact forever
            if len(record["user_inputs"]) > 100:
                record["user_inputs"] = record["user_inputs"][-100:]

            self._write_unlocked(session_id, record)
            return record

    def save_assistant_turn(
        self,
        session_id: str,
        *,
        assistant_text: str,
        action_code: str,
        hospital_introduced: bool = False,
        verified: bool = False,
        confirmed: bool = False,
        state_name: Optional[str] = None,
        booking_api_result: Optional[Dict[str, Any]] = None,
        booking_updates: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record the assistant's delivered reply and state milestones into the session JSON."""
        with self._lock:
            record = self._read_unlocked(session_id)
            if record is None:
                record = self._new_record(session_id)

            booking = record["booking"]
            if booking_updates:
                booking.update(booking_updates)
            if hospital_introduced:
                booking["hospital_introduced"] = True
            if verified:
                booking["verified"] = True
            if confirmed:
                booking["confirmed"] = True
                booking["verified"] = True
            if state_name:
                booking["state_name"] = state_name
            if booking_api_result is not None:
                booking["booking_api_status"] = booking_api_result.get("status")
                booking["booking_api_response"] = booking_api_result.get("response_data")
                record["booking_api_call"] = booking_api_result

            record["last_action_code"] = action_code
            record["last_assistant_text"] = assistant_text
            self._write_unlocked(session_id, record)
            return record

    def get_booking_dict(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Read only the structured booking dict directly from the session JSON file."""
        with self._lock:
            rec = self._read_unlocked(session_id)
            return dict(rec["booking"]) if rec is not None else None


_session_store: Optional[SessionBookingStore] = None


def get_session_store() -> SessionBookingStore:
    global _session_store
    if _session_store is None:
        _session_store = SessionBookingStore()
    return _session_store
