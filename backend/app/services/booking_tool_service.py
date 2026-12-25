"""Gemma LLM tool-calling schemas & n8n HTTP POST webhook clients.

Supports all 4 MongoDB-backed hospital appointment workflows in n8n:
  1. `book_appointment`       -> POST BOOKING_API_URL
  2. `check_appointment`      -> POST CHECK_APPOINTMENT_API_URL (phone validation before update/cancel)
  3. `reschedule_appointment` -> POST RESCHEDULE_APPOINTMENT_API_URL
  4. `cancel_appointment`     -> POST CANCEL_APPOINTMENT_API_URL
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.config.persona_tools import PersonaToolsRegistry, get_persona_tools_registry
from app.config.settings import Settings, get_settings, reload_env_settings
from app.services.tool_auth import compute_body_sha256, generate_tool_jwt, inspect_jwt_expiry

logger = logging.getLogger(__name__)


BOOK_APPOINTMENT_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "book_appointment",
        "description": (
            "Submit a verified hospital appointment booking via HTTP POST to the n8n "
            "webhook configured in BOOKING_API_URL (.env). Call this ONLY after all 5 "
            "required fields (patient_name, patient_age, phone_number, "
            "reason_for_consultation, appointment_date) are collected and confirmed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "patient_name": {
                    "type": "string",
                    "description": "Patient name (including initial if provided, e.g. 'V. பானு' or 'ராகுல்').",
                },
                "patient_age": {
                    "type": "string",
                    "description": "Patient age in years (e.g. '28').",
                },
                "phone_number": {
                    "type": "string",
                    "description": "Verified 10-digit contact phone number (e.g. '7010623482').",
                },
                "reason_for_consultation": {
                    "type": "string",
                    "description": "Clean reason / health issue for doctor consultation (e.g. 'fever, headache').",
                },
                "appointment_date": {
                    "type": "string",
                    "description": "Appointment booking date in YYYY-MM-DD format (e.g. '2026-12-12').",
                },
                "doctor_name": {
                    "type": "string",
                    "description": "Optional preferred doctor name(s) from hospital roster (e.g. 'Dr. Manjula S' or 'Dr. Bharath G, Dr. Manjula S').",
                },
                "department": {
                    "type": "string",
                    "description": "Optional consulting specialty/department (e.g. 'Cardiology', 'Obstetrics & Gynaecology').",
                },
                "booking_for": {
                    "type": "string",
                    "description": "Who the appointment is for ('self' or family/guardian relation like 'அம்மா').",
                },
            },
            "required": [
                "patient_name",
                "patient_age",
                "phone_number",
                "reason_for_consultation",
                "appointment_date",
            ],
        },
    },
}

CHECK_APPOINTMENT_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "check_appointment",
        "description": (
            "Cross-check MongoDB via CHECK_APPOINTMENT_API_URL (.env) using the caller's "
            "10-digit phone number to verify whether an active appointment exists before "
            "rescheduling or cancelling."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "phone_number": {
                    "type": "string",
                    "description": "Caller's 10-digit registered phone number (e.g. '7010623482').",
                },
            },
            "required": ["phone_number"],
        },
    },
}

RESCHEDULE_APPOINTMENT_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "reschedule_appointment",
        "description": (
            "Reschedule an existing verified appointment in MongoDB via "
            "RESCHEDULE_APPOINTMENT_API_URL (.env) to a new appointment date."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "phone_number": {
                    "type": "string",
                    "description": "Verified 10-digit registered phone number.",
                },
                "new_appointment_date": {
                    "type": "string",
                    "description": "New appointment date in YYYY-MM-DD format (e.g. '2026-12-16').",
                },
            },
            "required": ["phone_number", "new_appointment_date"],
        },
    },
}

CANCEL_APPOINTMENT_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "cancel_appointment",
        "description": (
            "Cancel an existing verified appointment in MongoDB via "
            "CANCEL_APPOINTMENT_API_URL (.env) using the caller's 10-digit phone number."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "phone_number": {
                    "type": "string",
                    "description": "Verified 10-digit registered phone number.",
                },
                "cancellation_reason": {
                    "type": "string",
                    "description": "Optional reason for cancellation.",
                },
            },
            "required": ["phone_number"],
        },
    },
}

REVOKE_CANCELLATION_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "revoke_cancellation",
        "description": (
            "Revoke a cancelled appointment and restore its status back to 'booked' in MongoDB "
            "via REVOKE_CANCELLATION_API_URL (.env) using the caller's 10-digit phone number."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "phone_number": {
                    "type": "string",
                    "description": "Verified 10-digit registered phone number of the cancelled appointment.",
                },
            },
            "required": ["phone_number"],
        },
    },
}

ALL_APPOINTMENT_TOOLS: List[Dict[str, Any]] = [
    BOOK_APPOINTMENT_TOOL,
    CHECK_APPOINTMENT_TOOL,
    RESCHEDULE_APPOINTMENT_TOOL,
    CANCEL_APPOINTMENT_TOOL,
    REVOKE_CANCELLATION_TOOL,
]

_GEMMA_RAW_TOOL_RE = re.compile(
    r"<\|tool_call>call:([A-Za-z0-9_]+)\s*(\{.*?\})\s*<tool_call\|>",
    re.DOTALL,
)


@dataclass
class BookingToolResult:
    ok: bool
    status: str  # "success" | "not_found" | "not_configured" | "http_error" | "network_error"
    api_url: str
    payload: Dict[str, Any]
    action: str = "book"  # "book" | "check" | "reschedule" | "cancel"
    found: Optional[bool] = None
    appointment: Optional[Dict[str, Any]] = None
    http_status: Optional[int] = None
    response_data: Any = None
    error: Optional[str] = None
    duration_ms: float = 0.0
    tool_call_source: str = "gemma_tool_call"
    tool_arguments: Dict[str, Any] = field(default_factory=dict)

    def to_log_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "ok": self.ok,
            "status": self.status,
            "found": self.found,
            "api_url": self.api_url,
            "http_status": self.http_status,
            "duration_ms": round(self.duration_ms, 2),
            "tool_call_source": self.tool_call_source,
            "payload": self.payload,
            "appointment": self.appointment,
            "response_data": self.response_data,
            "error": self.error,
        }


def _parse_loose_gemma_object(raw_obj: str) -> Optional[Dict[str, Any]]:
    """Parse either standard JSON or Gemma 4 `<|\"|>...<|\"|>` key/value objects."""
    cleaned = raw_obj.replace('<|"|>', '"').strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    quoted_keys = re.sub(r'([{\s,])([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', cleaned)
    try:
        parsed = json.loads(quoted_keys)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return None


def parse_gemma_tool_call(
    response_json: Dict[str, Any],
) -> Tuple[Optional[str], Optional[Dict[str, Any]], str]:
    """Extract (tool_name, arguments_dict, source) from a llama.cpp chat completion response."""
    choices = response_json.get("choices") or []
    if not choices:
        return None, None, "none"
    message = choices[0].get("message") or {}

    # 1. Standard OpenAI-compatible `tool_calls` emitted by `llama-server --jinja`
    tool_calls = message.get("tool_calls") or []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name")
        raw_args = fn.get("arguments")
        if not name:
            continue
        if isinstance(raw_args, dict):
            return str(name), raw_args, "gemma_tool_call"
        if isinstance(raw_args, str):
            parsed = _parse_loose_gemma_object(raw_args)
            if parsed is not None:
                return str(name), parsed, "gemma_tool_call"

    # 2. Fallback: raw Qwen `<tool_call>{...}</tool_call>` or Gemma 4 tool tag inside message.content
    content = (message.get("content") or "").strip()
    if content:
        m_qwen = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, re.DOTALL | re.IGNORECASE)
        if m_qwen:
            parsed_q = _parse_loose_gemma_object(m_qwen.group(1))
            if isinstance(parsed_q, dict) and parsed_q.get("name"):
                q_args = parsed_q.get("arguments") or parsed_q.get("parameters") or {}
                if isinstance(q_args, str):
                    q_args = _parse_loose_gemma_object(q_args) or {}
                if isinstance(q_args, dict):
                    return str(parsed_q["name"]), q_args, "qwen_tool_call"
        m_raw = _GEMMA_RAW_TOOL_RE.search(content)
        if m_raw:
            parsed = _parse_loose_gemma_object(m_raw.group(2))
            if parsed is not None:
                return m_raw.group(1), parsed, "gemma_raw_tag"
        for known in (
            "book_appointment",
            "check_appointment",
            "reschedule_appointment",
            "cancel_appointment",
            "revoke_cancellation",
        ):
            if content.startswith("{") and known in content:
                parsed = _parse_loose_gemma_object(content)
                if isinstance(parsed, dict):
                    args = parsed.get("arguments") or parsed.get("parameters") or parsed
                    if isinstance(args, dict):
                        return known, args, "gemma_raw_tag"

    return None, None, "none"


def build_verified_booking_payload(
    *,
    patient_name: str,
    patient_age: str,
    phone_number: str,
    reason_for_consultation: str,
    appointment_date: str,
    doctor_name: Optional[str] = None,
    department: Optional[str] = None,
    booking_mode: Optional[str] = None,
    existing_appointment_id: Optional[str] = None,
    booking_for: str = "self",
    is_third_party: bool = False,
    phone_digit_style: str = "ta",
    session_id: Optional[str] = None,
    llm_tool_args: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the exact JSON body sent to n8n `/book-appointment`."""
    args = llm_tool_args or {}
    final_name = (patient_name or str(args.get("patient_name") or "")).strip()
    final_age_str = str(patient_age or args.get("patient_age") or "").strip()
    final_age: Any = int(final_age_str) if final_age_str.isdigit() else final_age_str
    final_phone = (phone_number or str(args.get("phone_number") or "")).strip()
    final_reason = (reason_for_consultation or str(args.get("reason_for_consultation") or "")).strip()
    final_date = (appointment_date or str(args.get("appointment_date") or "")).strip()
    final_for = (booking_for or str(args.get("booking_for") or "self")).strip()
    final_doctor = (doctor_name or str(args.get("doctor_name") or "")).strip()
    final_dept = (department or str(args.get("department") or "")).strip()
    final_mode = (booking_mode or str(args.get("booking_mode") or "")).strip().lower()
    final_existing_id = (existing_appointment_id or str(args.get("existing_appointment_id") or "")).strip()

    payload: Dict[str, Any] = {
        "session_id": session_id or "",
        "hospital": "Rahul Multi Speciality Hospital",
        "booking_for": final_for,
        "is_third_party": bool(is_third_party),
        "patient_name": final_name,
        "patient_age": final_age,
        "phone_number": final_phone,
        "reason_for_consultation": final_reason,
        "appointment_date": final_date,
        "phone_digit_style": phone_digit_style,
        "requested_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if final_doctor:
        payload["doctor_name"] = final_doctor
    if final_dept:
        payload["department"] = final_dept
    if final_mode:
        payload["booking_mode"] = final_mode
    if final_existing_id:
        payload["existing_appointment_id"] = final_existing_id
    return payload


def build_check_appointment_payload(
    *,
    phone_number: str,
    appointment_date: Optional[str] = None,
    session_id: Optional[str] = None,
    llm_tool_args: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the JSON body sent to n8n `/check-appointment`."""
    args = llm_tool_args or {}
    final_phone = re.sub(r"\D", "", str(phone_number or args.get("phone_number") or ""))
    final_date = (appointment_date or str(args.get("appointment_date") or "")).strip()
    payload: Dict[str, Any] = {
        "session_id": session_id or "",
        "hospital": "Rahul Multi Speciality Hospital",
        "phone_number": final_phone,
        "requested_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if final_date:
        payload["appointment_date"] = final_date
    return payload


def build_reschedule_appointment_payload(
    *,
    phone_number: str,
    new_appointment_date: str,
    previous_appointment_date: Optional[str] = None,
    patient_name: Optional[str] = None,
    include_cancelled: bool = False,
    session_id: Optional[str] = None,
    llm_tool_args: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the JSON body sent to n8n `/reschedule-appointment`."""
    args = llm_tool_args or {}
    final_phone = re.sub(r"\D", "", str(phone_number or args.get("phone_number") or ""))
    final_new_date = (
        new_appointment_date
        or str(args.get("new_appointment_date") or args.get("appointment_date") or "")
    ).strip()
    return {
        "session_id": session_id or "",
        "hospital": "Rahul Multi Speciality Hospital",
        "phone_number": final_phone,
        "patient_name": (patient_name or "").strip(),
        "previous_appointment_date": (previous_appointment_date or "").strip(),
        "new_appointment_date": final_new_date,
        "appointment_date": final_new_date,
        "include_cancelled": bool(include_cancelled),
        "requested_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def build_cancel_appointment_payload(
    *,
    phone_number: str,
    cancellation_reason: Optional[str] = None,
    patient_name: Optional[str] = None,
    appointment_date: Optional[str] = None,
    session_id: Optional[str] = None,
    llm_tool_args: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the JSON body sent to n8n `/cancel-appointment`."""
    args = llm_tool_args or {}
    final_phone = re.sub(r"\D", "", str(phone_number or args.get("phone_number") or ""))
    final_reason = (cancellation_reason or str(args.get("cancellation_reason") or "Requested by caller")).strip()
    return {
        "session_id": session_id or "",
        "hospital": "Rahul Multi Speciality Hospital",
        "phone_number": final_phone,
        "patient_name": (patient_name or "").strip(),
        "appointment_date": (appointment_date or "").strip(),
        "cancellation_reason": final_reason,
        "requested_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def build_revoke_cancellation_payload(
    *,
    phone_number: str,
    patient_name: Optional[str] = None,
    appointment_date: Optional[str] = None,
    session_id: Optional[str] = None,
    llm_tool_args: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the JSON body sent to n8n `/revoke-cancellation`."""
    args = llm_tool_args or {}
    final_phone = re.sub(r"\D", "", str(phone_number or args.get("phone_number") or ""))
    return {
        "session_id": session_id or "",
        "hospital": "Rahul Multi Speciality Hospital",
        "phone_number": final_phone,
        "patient_name": (patient_name or "").strip(),
        "appointment_date": (appointment_date or "").strip(),
        "requested_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def _url_field_for_action(cfg: Settings, action: str) -> str:
    if action == "check":
        return cfg.check_appointment_api_url.strip()
    if action == "reschedule":
        return cfg.reschedule_appointment_api_url.strip()
    if action == "cancel":
        return cfg.cancel_appointment_api_url.strip()
    if action == "revoke":
        return cfg.revoke_cancellation_api_url.strip()
    return cfg.booking_api_url.strip()


def resolve_appointment_endpoint_config(
    action: str = "book",
    settings: Optional[Settings] = None,
) -> Tuple[str, float, str]:
    """Read the n8n URL, timeout, and optional auth header for `book|check|reschedule|cancel|revoke`."""
    default_settings = get_settings()
    if settings is not None and settings is not default_settings:
        explicit_url = _url_field_for_action(settings, action)
        if explicit_url:
            return (
                explicit_url,
                float(settings.booking_api_timeout_seconds),
                settings.booking_api_auth_header.strip(),
            )
    try:
        fresh = reload_env_settings()
        fresh_url = _url_field_for_action(fresh, action)
        if fresh_url:
            return (
                fresh_url,
                float(fresh.booking_api_timeout_seconds),
                fresh.booking_api_auth_header.strip(),
            )
    except Exception:
        pass
    cfg = settings or default_settings
    return (
        _url_field_for_action(cfg, action),
        float(cfg.booking_api_timeout_seconds),
        cfg.booking_api_auth_header.strip(),
    )


def resolve_booking_api_config(settings: Optional[Settings] = None) -> Tuple[str, float, str]:
    """Backwards-compatible helper reading BOOKING_API_URL from Settings/.env."""
    return resolve_appointment_endpoint_config("book", settings=settings)


def _extract_n8n_body(resp_data: Any) -> Dict[str, Any]:
    """Unwrap n8n JSON responses (either dict or single-element list of dicts)."""
    if isinstance(resp_data, dict):
        return resp_data
    if isinstance(resp_data, list) and resp_data and isinstance(resp_data[0], dict):
        return resp_data[0]
    return {}


def _swap_n8n_webhook_mode(url: str) -> Optional[str]:
    """Swap n8n `/webhook-test/` <-> `/webhook/` when a webhook returns 404 not-registered."""
    if "/webhook-test/" in url:
        return url.replace("/webhook-test/", "/webhook/", 1)
    if "/webhook/" in url:
        return url.replace("/webhook/", "/webhook-test/", 1)
    return None


def resolve_tool_auth_config(
    settings: Optional[Settings] = None,
) -> Tuple[str, str, int, str]:
    """Return `(tool_api_token, tool_api_secret, ttl_seconds, legacy_auth_header)` from explicit Settings or live `.env`."""
    default_settings = get_settings()
    if settings is not None and settings is not default_settings:
        return (
            settings.tool_api_token.strip(),
            settings.tool_api_secret.strip(),
            int(settings.tool_api_token_ttl_seconds),
            settings.booking_api_auth_header.strip(),
        )
    try:
        fresh = reload_env_settings()
        return (
            fresh.tool_api_token.strip(),
            fresh.tool_api_secret.strip(),
            int(fresh.tool_api_token_ttl_seconds),
            fresh.booking_api_auth_header.strip(),
        )
    except Exception:
        pass
    cfg = settings or default_settings
    return (
        cfg.tool_api_token.strip(),
        cfg.tool_api_secret.strip(),
        int(cfg.tool_api_token_ttl_seconds),
        cfg.booking_api_auth_header.strip(),
    )


async def execute_booking_post(
    payload: Dict[str, Any],
    *,
    action: str = "book",
    api_url: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
    auth_header: Optional[str] = None,
    api_token: Optional[str] = None,
    api_secret: Optional[str] = None,
    settings: Optional[Settings] = None,
    tool_call_source: str = "gemma_tool_call",
    tool_arguments: Optional[Dict[str, Any]] = None,
) -> BookingToolResult:
    """Send an authenticated HTTP POST request with the JSON body to the configured n8n webhook."""
    cfg_url, cfg_timeout, cfg_auth = resolve_appointment_endpoint_config(action, settings=settings)
    cfg_token, cfg_secret, cfg_ttl, cfg_legacy_auth = resolve_tool_auth_config(settings=settings)
    url = (api_url if api_url is not None else cfg_url).strip()
    timeout_s = float(timeout_seconds if timeout_seconds is not None else cfg_timeout)
    if auth_header is not None and api_token is None and api_secret is None:
        token = ""
        secret = ""
    else:
        token = (api_token if api_token is not None else cfg_token).strip()
        secret = (api_secret if api_secret is not None else cfg_secret).strip()
    auth = (auth_header if auth_header is not None else (cfg_auth or cfg_legacy_auth)).strip()

    env_var_name = {
        "book": "BOOKING_API_URL",
        "check": "CHECK_APPOINTMENT_API_URL",
        "reschedule": "RESCHEDULE_APPOINTMENT_API_URL",
        "cancel": "CANCEL_APPOINTMENT_API_URL",
        "revoke": "REVOKE_CANCELLATION_API_URL",
    }.get(action, "BOOKING_API_URL")

    if not url:
        logger.warning("%s is empty in .env — skipping n8n POST call.", env_var_name)
        return BookingToolResult(
            ok=False,
            status="not_configured",
            action=action,
            api_url="",
            payload=payload,
            error=f"{env_var_name} is not configured in .env",
            tool_call_source=tool_call_source,
            tool_arguments=tool_arguments or {},
        )

    if not (url.startswith("http://") or url.startswith("https://")):
        return BookingToolResult(
            ok=False,
            status="network_error",
            action=action,
            api_url=url,
            payload=payload,
            error=f"Invalid {env_var_name} scheme: {url!r}",
            tool_call_source=tool_call_source,
            tool_arguments=tool_arguments or {},
        )

    # Canonical JSON bytes so optional HS256 body_sha256 binding matches exact bytes on the wire
    raw_body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    body_sha256 = compute_body_sha256(raw_body)

    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "TamilVoiceAI-BookingAgent/1.0",
    }
    if token:
        is_expired, exp_ts = inspect_jwt_expiry(token)
        if is_expired:
            logger.error("TOOL_API_TOKEN is expired (exp=%s); refusing to call n8n %s webhook.", exp_ts, action)
            return BookingToolResult(
                ok=False,
                status="token_expired",
                action=action,
                api_url=url,
                payload=payload,
                error="TOOL_API_TOKEN has expired. Generate a fresh token with scripts/generate_tool_token.py.",
                tool_call_source=tool_call_source,
                tool_arguments=tool_arguments or {},
            )
        clean_tok = token[7:].strip() if token.lower().startswith("bearer ") else token
        headers["Authorization"] = f"Bearer {clean_tok}"
        headers["X-API-Token"] = clean_tok
    elif secret:
        # Auto-mint a fresh short-lived HS256 JWT bound to the exact SHA-256 hash of this JSON request body
        minted = generate_tool_jwt(
            secret,
            ttl_seconds=cfg_ttl,
            body_sha256=body_sha256,
        )
        headers["Authorization"] = f"Bearer {minted}"
        headers["X-API-Token"] = minted
        headers["X-Payload-SHA256"] = body_sha256
    elif auth:
        headers["Authorization"] = auth

    t0 = time.perf_counter()
    try:
        timeout = httpx.Timeout(timeout_s, connect=min(5.0, timeout_s))
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, content=raw_body, headers=headers)
            # If n8n returns 404 "not registered" (e.g. workflow is Active on /webhook/ while .env has
            # /webhook-test/, or vice versa), transparently retry the alternate n8n webhook prefix once.
            if resp.status_code == 404 and "not registered" in (resp.text or "").lower():
                alt_url = _swap_n8n_webhook_mode(url)
                if alt_url:
                    logger.info(
                        "n8n %s returned 404 not-registered at %s; retrying alternate URL %s",
                        action,
                        url,
                        alt_url,
                    )
                    alt_resp = await client.post(alt_url, content=raw_body, headers=headers)
                    if alt_resp.status_code != 404 or "not registered" not in (alt_resp.text or "").lower():
                        resp = alt_resp
                        url = alt_url
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        try:
            resp_data: Any = resp.json()
        except Exception:
            resp_data = resp.text[:500] if resp.text else None

        body_obj = _extract_n8n_body(resp_data)

        if resp.status_code in (401, 403):
            err_msg = str(body_obj.get("message") or f"Unauthorized tool call ({resp.status_code})")
            logger.warning(
                "n8n %s POST rejected with HTTP %d (%s) in %.1f ms -> %s",
                action,
                resp.status_code,
                body_obj.get("error_code") or "UNAUTHORIZED",
                elapsed_ms,
                url,
            )
            return BookingToolResult(
                ok=False,
                status="unauthorized",
                action=action,
                api_url=url,
                payload=payload,
                http_status=resp.status_code,
                response_data=resp_data,
                error=err_msg,
                duration_ms=elapsed_ms,
                tool_call_source=tool_call_source,
                tool_arguments=tool_arguments or {},
            )

        if 200 <= resp.status_code < 300:
            # Handle explicit n8n "not_found" responses cleanly (HTTP 200 with found=false)
            if body_obj.get("found") is False or str(body_obj.get("status") or "").lower() == "not_found":
                logger.info(
                    "n8n %s POST returned not_found in %.1f ms -> %s",
                    action,
                    elapsed_ms,
                    url,
                )
                return BookingToolResult(
                    ok=False,
                    status="not_found",
                    action=action,
                    found=False,
                    api_url=url,
                    payload=payload,
                    http_status=resp.status_code,
                    response_data=resp_data,
                    error=str(body_obj.get("message") or "No active appointment found for this phone number."),
                    duration_ms=elapsed_ms,
                    tool_call_source=tool_call_source,
                    tool_arguments=tool_arguments or {},
                )

            appt_obj: Optional[Dict[str, Any]] = None
            if isinstance(body_obj.get("appointment"), dict):
                appt_obj = body_obj["appointment"]
            elif any(k in body_obj for k in ("appointment_id", "patient_name", "appointment_date", "phone_number")):
                appt_obj = body_obj

            found_flag = body_obj.get("found")
            if found_flag is None and action in ("check", "reschedule", "cancel", "revoke"):
                found_flag = True if appt_obj is not None or body_obj.get("ok") is True else None

            logger.info(
                "n8n %s POST succeeded [%d] in %.1f ms -> %s",
                action,
                resp.status_code,
                elapsed_ms,
                url,
            )
            return BookingToolResult(
                ok=True,
                status="success",
                action=action,
                found=bool(found_flag) if found_flag is not None else None,
                appointment=appt_obj,
                api_url=url,
                payload=payload,
                http_status=resp.status_code,
                response_data=resp_data,
                duration_ms=elapsed_ms,
                tool_call_source=tool_call_source,
                tool_arguments=tool_arguments or {},
            )

        if resp.status_code == 404 and action in ("check", "reschedule", "cancel") and (
            body_obj.get("found") is False or str(body_obj.get("status") or "").lower() == "not_found"
        ):
            return BookingToolResult(
                ok=False,
                status="not_found",
                action=action,
                found=False,
                api_url=url,
                payload=payload,
                http_status=resp.status_code,
                response_data=resp_data,
                error=str(body_obj.get("message") or "No active appointment found for this phone number."),
                duration_ms=elapsed_ms,
                tool_call_source=tool_call_source,
                tool_arguments=tool_arguments or {},
            )

        logger.warning(
            "n8n %s POST returned HTTP %d in %.1f ms -> %s (body=%r)",
            action,
            resp.status_code,
            elapsed_ms,
            url,
            resp_data,
        )
        return BookingToolResult(
            ok=False,
            status="http_error",
            action=action,
            api_url=url,
            payload=payload,
            http_status=resp.status_code,
            response_data=resp_data,
            error=f"Appointment API ({action}) returned HTTP {resp.status_code}",
            duration_ms=elapsed_ms,
            tool_call_source=tool_call_source,
            tool_arguments=tool_arguments or {},
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.warning("n8n %s POST failed in %.1f ms -> %s: %s", action, elapsed_ms, url, exc)
        return BookingToolResult(
            ok=False,
            status="network_error",
            action=action,
            api_url=url,
            payload=payload,
            error=str(exc),
            duration_ms=elapsed_ms,
            tool_call_source=tool_call_source,
            tool_arguments=tool_arguments or {},
        )


async def execute_persona_tool(
    tool_name: str,
    payload: Dict[str, Any],
    *,
    persona: Optional[str] = None,
    api_url: Optional[str] = None,
    settings: Optional[Settings] = None,
    registry: Optional[PersonaToolsRegistry] = None,
    tool_call_source: str = "gemma_tool_call",
    tool_arguments: Optional[Dict[str, Any]] = None,
) -> BookingToolResult:
    """Authorize and execute a persona-permitted n8n workflow tool defined in `tools_config.json`.

    Strictly blocks any tool not listed in the active persona's `enabled_tools` allowlist.
    """
    reg = registry or get_persona_tools_registry()
    active_persona = reg.get_active_persona(persona)
    entry = reg.get_tool_entry(tool_name, persona=active_persona)
    if entry is None:
        logger.warning(
            "Blocked unauthorized tool '%s' for active persona '%s'",
            tool_name,
            active_persona,
        )
        return BookingToolResult(
            ok=False,
            status="unauthorized_tool",
            action=tool_name,
            api_url="",
            payload=payload,
            error=f"Tool '{tool_name}' is not permitted for persona '{active_persona}'.",
            tool_call_source=tool_call_source,
            tool_arguments=tool_arguments or {},
        )

    action = str(entry.get("action") or tool_name).strip()
    resolved_url = (api_url or "").strip() or reg.resolve_tool_endpoint(
        tool_name,
        persona=active_persona,
        settings=settings,
    )
    return await execute_booking_post(
        payload,
        action=action,
        api_url=resolved_url,
        settings=settings,
        tool_call_source=tool_call_source,
        tool_arguments=tool_arguments,
    )
