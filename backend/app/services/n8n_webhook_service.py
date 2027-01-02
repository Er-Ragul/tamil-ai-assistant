"""Standardized n8n Webhook Automation Service (Standard Contract v1.0).

Provides a universal, channel-agnostic JSON request & response contract so Email,
WhatsApp, Telegram, Calendar, Slack, or any custom n8n workflow added via `/features`
works immediately as a voice-callable function without backend code changes.

Standard Request (AI -> n8n POST JSON):
{
  "schema_version": "1.0",
  "request_id": "req-...",
  "session_id": "ws-...",
  "tool": "check_email",
  "channel": "email",
  "action": "check",
  "user_text": "...",
  "params": { ... },
  "meta": { "persona": "GENERAL_ASSISTANT", "locale": "ta-IN", "timestamp": "..." }
}

Standard Response (n8n -> AI JSON):
{
  "schema_version": "1.0",
  "ok": true,
  "request_id": "req-...",
  "tool": "check_email",
  "channel": "email",
  "action": "check",
  "status": "success",
  "summary": "...",
  "count": 2,
  "items": [ { "id": "...", "from": "...", "subject": "...", "snippet": "...", "timestamp": "...", "unread": true } ],
  "data": {},
  "error": null
}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import html
import logging
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

N8N_CONTRACT_VERSION = "1.0"

STANDARD_REQUEST_EXAMPLE: Dict[str, Any] = {
    "schema_version": "1.0",
    "request_id": "req-a1b2c3d4",
    "session_id": "ws-session-01",
    "tool": "check_email",
    "channel": "email",
    "action": "check",
    "user_text": "இன்னைக்கு ஏதாச்சும் unread email வந்துருக்கா?",
    "params": {
        "folder": "INBOX",
        "unread_only": True,
        "limit": 5,
        "sender": "",
        "query": "",
    },
    "meta": {
        "persona": "GENERAL_ASSISTANT",
        "locale": "ta-IN",
        "timestamp": "2026-12-31T13:10:00+05:30",
    },
}

STANDARD_RESPONSE_EXAMPLE: Dict[str, Any] = {
    "schema_version": "1.0",
    "ok": True,
    "request_id": "req-a1b2c3d4",
    "tool": "check_email",
    "channel": "email",
    "action": "check",
    "status": "success",
    "summary": "Found 2 unread emails. AWS Billing: Monthly Invoice; Ragul: Project Update.",
    "count": 2,
    "items": [
        {
            "id": "msg-001",
            "from": "AWS Billing <billing@aws.amazon.com>",
            "subject": "Monthly Invoice",
            "snippet": "Your December invoice is ready.",
            "timestamp": "2026-12-31T11:20:00+05:30",
            "unread": True,
        }
    ],
    "data": {},
    "error": None,
}

N8N_WEBHOOK_PRESETS: List[Dict[str, Any]] = [
    {
        "tool_name": "check_email",
        "display_name": "Check Email",
        "channel": "email",
        "action": "check",
        "description": "Fetch recent or unread emails from inbox via n8n webhook.",
        "endpoint_url": "http://127.0.0.1:5678/webhook/ai-check-email",
        "http_method": "POST",
        "execution_mode": "autonomous_read_only",
        "enabled": True,
        "trigger_keywords": [
            "check email", "check mail", "check emails", "check mails", "check gmail",
            "unread email", "unread mail", "unread emails", "recent email", "latest email", "new email",
            "inbox", "மெயில் செக்", "இமெயில் செக்", "மெயில் வந்திருக்கா", "இமெயில் வந்திருக்கா",
            "படிக்காத மெயில்", "இன்பாக்ஸ்",
        ],
        "default_params": {"folder": "INBOX", "unread_only": True, "limit": 5, "sender": "", "query": ""},
    },
    {
        "tool_name": "send_email",
        "display_name": "Send Email",
        "channel": "email",
        "action": "send",
        "description": "Send a confirmed email draft with To, Cc, and Bcc via n8n Gmail webhook.",
        "endpoint_url": "http://127.0.0.1:5678/webhook/ai-send-email",
        "http_method": "POST",
        "execution_mode": "autonomous_read_only",
        "enabled": True,
        "trigger_keywords": [
            "send email", "send mail", "send this email", "மெயில் அனுப்பு", "இமெயில் அனுப்பு",
        ],
        "default_params": {"to": "", "cc": "", "bcc": "", "subject": "", "body": ""},
    },
    {
        "tool_name": "send_whatsapp",
        "display_name": "Send WhatsApp Message",
        "channel": "whatsapp",
        "action": "send",
        "description": "Send a WhatsApp message to a contact via n8n webhook (requires approval).",
        "endpoint_url": "http://127.0.0.1:5678/webhook/ai-whatsapp-send",
        "http_method": "POST",
        "execution_mode": "human_in_the_loop",
        "enabled": True,
        "trigger_keywords": [
            "whatsapp", "send whatsapp", "whatsapp message", "வாட்ஸ்அப்", "வாட்ஸ்அப் மெசேஜ்",
        ],
        "default_params": {"recipient": "", "phone": "", "message": ""},
    },
    {
        "tool_name": "send_telegram",
        "display_name": "Send Telegram Message",
        "channel": "telegram",
        "action": "send",
        "description": "Send a Telegram message to a user or group via n8n webhook (requires approval).",
        "endpoint_url": "http://127.0.0.1:5678/webhook/ai-telegram-send",
        "http_method": "POST",
        "execution_mode": "human_in_the_loop",
        "enabled": True,
        "trigger_keywords": [
            "telegram", "send telegram", "telegram message", "டெலிகிராம்", "டெலிகிராம் மெசேஜ்",
        ],
        "default_params": {"chat_id": "", "recipient": "", "message": ""},
    },
]


@dataclass
class N8nWebhookResult:
    ok: bool
    request_id: str
    tool: str
    display_name: str
    channel: str
    action: str
    status: str
    summary: str
    count: int = 0
    items: List[Dict[str, Any]] = field(default_factory=list)
    data: Dict[str, Any] = field(default_factory=dict)
    endpoint_url: str = ""
    http_status: Optional[int] = None
    duration_ms: float = 0.0
    execution_mode: str = "autonomous_read_only"
    error: Optional[str] = None
    display_text: str = ""
    spoken_text: str = ""

    def to_event_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": N8N_CONTRACT_VERSION,
            "ok": self.ok,
            "request_id": self.request_id,
            "tool": self.tool,
            "display_name": self.display_name,
            "channel": self.channel,
            "action": self.action,
            "status": self.status,
            "summary": self.summary,
            "count": self.count,
            "items": self.items,
            "data": self.data,
            "endpoint_url": self.endpoint_url,
            "http_status": self.http_status,
            "duration_ms": round(self.duration_ms, 2),
            "execution_mode": self.execution_mode,
            "error": self.error,
        }


def build_standard_n8n_request(
    webhook: Dict[str, Any],
    *,
    user_text: str = "",
    params: Optional[Dict[str, Any]] = None,
    session_id: str = "",
    persona: str = "GENERAL_ASSISTANT",
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a Standard Contract v1.0 JSON request payload for any n8n webhook."""
    req_id = request_id or f"req-{uuid.uuid4().hex[:10]}"
    defaults = webhook.get("default_params") if isinstance(webhook.get("default_params"), dict) else {}
    merged_params = {**defaults, **(params or {})}
    return {
        "schema_version": N8N_CONTRACT_VERSION,
        "request_id": req_id,
        "session_id": session_id or "",
        "tool": str(webhook.get("tool_name") or webhook.get("name") or "n8n_webhook"),
        "channel": str(webhook.get("channel") or "automation").strip().lower(),
        "action": str(webhook.get("action") or "execute").strip().lower(),
        "user_text": (user_text or "").strip(),
        "params": merged_params,
        "meta": {
            "persona": persona,
            "locale": "ta-IN",
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
    }


_INVISIBLE_UNICODE_RE = re.compile(r"[\u034f\u200b-\u200f\u202a-\u202e\ufeff\u00ad]+")
_EMOJI_SYMBOL_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE00-\U0000FE0F]+",
    flags=re.UNICODE,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_SUBJECT_PREFIX_RE = re.compile(r"^(?:(?:re|fwd?|aw|sv)\s*:\s*)+", re.IGNORECASE)
_SUBJECT_BRACKET_TAG_RE = re.compile(r"^\s*\[[^\]]{1,32}\]\s*")
_KNOWN_KEEP_UPPER = frozenset({
    "SSL", "TLS", "SSH", "IP", "DNS", "HTTP", "HTTPS", "URL", "API", "AWS", "GCP",
    "OTP", "PIN", "PDF", "CSV", "XML", "JSON", "HTML", "SMS", "MMS", "VPN", "LAN",
    "WAN", "WIFI", "AI", "ML", "UI", "UX", "OS", "CPU", "RAM", "GPU", "SSD", "HDD",
    "USB", "HDMI", "UPI", "KYC", "GST", "EMI", "PAN", "ATM", "HDFC", "ICICI", "SBI",
    "HR", "IT", "CEO", "CTO", "CFO", "FAQ", "ID", "USA", "UK", "EU", "UN", "AM", "PM",
    "VIP", "FY", "Q1", "Q2", "Q3", "Q4",
})
_TAMIL_ORDINALS = ("முதலாவது", "இரண்டாவது", "மூன்றாவது", "நான்காவது", "ஐந்தாவது")


def _strip_invisible_and_emoji(text: str) -> str:
    s = html.unescape(str(text or ""))
    s = _INVISIBLE_UNICODE_RE.sub("", s)
    s = _EMOJI_SYMBOL_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def _clean_sender_for_speech(sender_raw: str) -> str:
    raw = _strip_invisible_and_emoji(sender_raw)
    email_match = re.search(r"<([^>]+)>", raw)
    name_part = re.sub(r"<[^>]+>", "", raw).replace('"', "").replace("'", "").strip(" ,;-")
    # Remove noisy trailing "via SomeService" or "(No-Reply)" tags
    name_part = re.sub(r"\s*\((?:no[\s-]*reply|automated|notifications?)\)\s*$", "", name_part, flags=re.IGNORECASE)
    name_part = re.sub(r"\s+via\s+\S.*$", "", name_part, flags=re.IGNORECASE).strip(" ,;-")

    if not name_part or "@" in name_part or name_part.lower() in ("noreply", "no-reply", "no reply", "notification", "notifications"):
        addr = email_match.group(1) if email_match else name_part
        if "@" in addr:
            local, domain = addr.split("@", 1)
            local_clean = re.sub(r"[._-]+", " ", local).strip()
            dom_root = domain.split(".")[0].strip()
            if local_clean.lower() in ("noreply", "no reply", "donotreply", "do not reply", "mail", "info", "support", "hello", "updates", "notification", "notifications", "alert", "alerts", "billing"):
                name_part = dom_root.title() if dom_root else local_clean
            else:
                name_part = local_clean
    return (name_part[:48] or "Unknown sender").strip()


def _clean_subject_for_speech(subject_raw: str, *, max_chars: int = 82) -> str:
    """Clean raw email subject for crisp, natural voice synthesis (no HTML entities, emojis, URLs, or shouting)."""
    s = _strip_invisible_and_emoji(subject_raw)
    if not s:
        return "No subject"
    s = _SUBJECT_PREFIX_RE.sub("", s).strip()
    while _SUBJECT_BRACKET_TAG_RE.match(s):
        stripped = _SUBJECT_BRACKET_TAG_RE.sub("", s, count=1).strip()
        if not stripped:
            break
        s = stripped
    s = _URL_RE.sub("", s)
    # Replace harsh separators & decorative punctuation with gentle speech-friendly pauses
    s = re.sub(r"\s*[|•·★☆▶►→]+\s*", ", ", s)
    s = re.sub(r"\s*[—–]+\s*", ", ", s)
    s = re.sub(r"[*_~`#]+", " ", s)
    s = re.sub(r"\.{2,}", ".", s)
    s = re.sub(r"\s*,\s*,+", ", ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,;:-")

    # Tame ALL-CAPS shouting subjects (e.g. "URGENT SSL SALE NOW!") while keeping genuine acronyms intact
    alpha_chars = [ch for ch in s if ch.isalpha()]
    if len(alpha_chars) >= 8 and sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars) > 0.78:
        words = s.split()
        fixed_words: List[str] = []
        for idx, w in enumerate(words):
            core = re.sub(r"[^A-Za-z0-9]", "", w)
            if core in _KNOWN_KEEP_UPPER:
                fixed_words.append(w)
            elif idx == 0:
                fixed_words.append(w.capitalize())
            else:
                fixed_words.append(w.lower())
        s = " ".join(fixed_words)

    # Smart word-boundary truncation so TTS never cuts mid-word
    if len(s) > max_chars:
        cut = s[:max_chars].rsplit(" ", 1)[0].strip(" ,;:-")
        s = cut if len(cut) >= max_chars // 2 else s[:max_chars].strip(" ,;:-")

    # Reported email subjects read calmer as statements rather than rising-pitch questions aimed at the user
    s = re.sub(r"[?!]+$", "", s).strip()
    return s or "No subject"


def format_n8n_result_for_speech(result: N8nWebhookResult) -> Tuple[str, str]:
    """Format a Standard v1.0 n8n response into `(display_text, spoken_text)`."""
    if not result.ok:
        err_hint = result.error or "n8n server connect ஆகல"
        display = f"{result.display_name} fail ஆயிடுச்சுங்க ({err_hint})."
        if "not configured" in str(err_hint).lower() or "empty" in str(err_hint).lower():
            spoken = f"{result.display_name} webhook URL இன்னும் set பண்ணலங்க. Features page-ல webhook URL add பண்ணுங்க."
        elif result.http_status == 401:
            spoken = f"{result.display_name} webhook authentication fail ஆயிடுச்சுங்க. Token check பண்ணுங்க."
        else:
            spoken = f"சாரிங்க, இப்போ {result.display_name} n8n server-ஓட connect ஆகல. n8n workflow active-ஆ இருக்கான்னு check பண்ணுங்க."
        return display, spoken

    ch = result.channel.lower()
    act = result.action.lower()

    # Email check formatting — each email gets its own clean Tamil intro line + standalone subject line
    # so Ninada pauses calmly between emails and speaks English subjects with native Indian English clarity.
    if ch == "email" and act in ("check", "list", "search", "read"):
        if result.count == 0 or not result.items:
            msg = "உங்க inbox-ல இப்போ புது unread emails எதுவும் இல்லைங்க."
            return msg, msg
        top = result.items[:3]
        spoken_lines: List[str] = []
        display_parts: List[str] = []

        if result.count == 1:
            spoken_lines.append("உங்களுக்கு ஒரு புது email வந்திருக்குங்க.")
        else:
            spoken_lines.append(f"உங்களுக்கு {result.count} emails வந்திருக்குங்க.")

        for idx, it in enumerate(top, start=1):
            sender = _clean_sender_for_speech(str(it.get("from") or it.get("sender") or ""))
            raw_subj = _strip_invisible_and_emoji(str(it.get("subject") or it.get("title") or "(No subject)"))[:110]
            clean_subj = _clean_subject_for_speech(raw_subj)
            display_parts.append(f"{idx}. {sender} — {raw_subj}")

            if result.count == 1:
                spoken_lines.append(f"{sender} கிட்ட இருந்து.")
            else:
                ordinal = _TAMIL_ORDINALS[idx - 1] if idx - 1 < len(_TAMIL_ORDINALS) else f"நம்பர் {idx}"
                spoken_lines.append(f"{ordinal}, {sender} கிட்ட இருந்து.")
            spoken_lines.append(f"{clean_subj}.")

        if result.count > 3:
            remaining = result.count - 3
            spoken_lines.append(f"மீதி {remaining} emails details screen-ல காட்டிருக்கேன்.")

        spoken = "\n".join(spoken_lines)
        display = f"உங்களுக்கு {result.count} emails வந்திருக்குங்க:\n" + "\n".join(display_parts)
        return display, spoken

    # Email send confirmation — rich display with To/Cc/Bcc + crisp Tamil spoken confirmation
    if ch == "email" and act == "send":
        to_addr = str((result.data or {}).get("to") or "").strip()
        cc_addr = str((result.data or {}).get("cc") or "").strip()
        bcc_addr = str((result.data or {}).get("bcc") or "").strip()
        subj = str((result.data or {}).get("subject") or "").strip()
        details: List[str] = []
        if to_addr:
            details.append(f"To: {to_addr}")
        if cc_addr:
            details.append(f"Cc: {cc_addr}")
        if bcc_addr:
            details.append(f"Bcc: {bcc_addr}")
        if subj:
            details.append(f"Subject: {subj}")
        display = result.summary or (
            "உங்க email successfully send ஆயிடுச்சுங்க." + (f"\n" + " | ".join(details) if details else "")
        )
        spoken = "உங்க email successfully send ஆயிடுச்சுங்க."
        return display, spoken

    # Messaging (WhatsApp / Telegram / SMS) send confirmation
    if ch in ("whatsapp", "telegram", "sms", "slack") and act == "send":
        label = ch.capitalize()
        msg = f"உங்க {label} message successfully send ஆயிடுச்சுங்க."
        return result.summary or msg, msg

    # Messaging check
    if ch in ("whatsapp", "telegram", "sms", "slack") and act in ("check", "list", "read"):
        label = ch.capitalize()
        if result.count == 0 or not result.items:
            msg = f"உங்க {label}-ல புது messages எதுவும் இல்லைங்க."
            return msg, msg
        top = result.items[:3]
        spoken_lines = [f"உங்களுக்கு {result.count} {label} messages வந்திருக்குங்க."]
        display_lines = []
        for idx, it in enumerate(top, start=1):
            sender = _clean_sender_for_speech(str(it.get("from") or it.get("sender") or ""))
            preview = _clean_subject_for_speech(
                str(it.get("snippet") or it.get("text") or it.get("subject") or ""),
                max_chars=70,
            )
            display_lines.append(f"{idx}. {sender} — {preview}")
            ordinal = _TAMIL_ORDINALS[idx - 1] if idx - 1 < len(_TAMIL_ORDINALS) else f"நம்பர் {idx}"
            spoken_lines.append(f"{ordinal}, {sender} கிட்ட இருந்து.")
            spoken_lines.append(f"{preview}.")
        spoken = "\n".join(spoken_lines)
        display = result.summary or (f"உங்களுக்கு {result.count} {label} messages வந்திருக்குங்க:\n" + "\n".join(display_lines))
        return display, spoken

    # Generic standard summary for any custom n8n webhook
    summary = (result.summary or "").strip()
    if summary:
        return summary, summary
    msg = f"{result.display_name} successfully complete ஆயிடுச்சுங்க."
    return msg, msg


def extract_email_params_from_text(user_text: str) -> Dict[str, Any]:
    """Extract structured email query params (unread_only, limit, sender, folder, query) from Tamil/Tanglish/English."""
    txt = (user_text or "").strip()
    params: Dict[str, Any] = {
        "folder": "INBOX",
        "unread_only": True,
        "limit": 5,
        "sender": "",
        "query": "",
    }
    if re.search(r"\b(all\s+emails?|all\s+mails?|recent\s+emails?|latest\s+emails?|last\s+\d+|எல்லா\s*மெயில்|சமீபத்திய)\b", txt, re.IGNORECASE):
        if not re.search(r"\bunread\b|படிக்காத", txt, re.IGNORECASE):
            params["unread_only"] = False
    if re.search(r"\bsent\b|அனுப்பிய", txt, re.IGNORECASE):
        params["folder"] = "SENT"
        params["unread_only"] = False
    elif re.search(r"\bspam\b|ஸ்பேம்", txt, re.IGNORECASE):
        params["folder"] = "SPAM"
        params["unread_only"] = False

    m_lim = re.search(r"\b(?:last|top|latest|recent)\s+(\d{1,2})\b|(\d{1,2})\s*(?:emails?|mails?|மெயில்)", txt, re.IGNORECASE)
    if m_lim:
        raw_n = m_lim.group(1) or m_lim.group(2)
        if raw_n and raw_n.isdigit():
            params["limit"] = max(1, min(20, int(raw_n)))

    m_from = re.search(
        r"\bfrom\s+([A-Za-z0-9._%+-]+(?:@[A-Za-z0-9.-]+)?)"
        r"|\b([A-Za-z0-9._]+)\s+(?:அனுப்பிய|கிட்ட\s*இருந்து)\s+(?:email|mail|மெயில்)"
        r"|\b([A-Za-z0-9._]+)(?:-?ல|\s+கிட்ட)\s+இருந்து(?![\u0B80-\u0BFF])",
        txt,
        re.IGNORECASE,
    )
    if m_from:
        sender = (m_from.group(1) or m_from.group(2) or m_from.group(3) or "").strip()
        if sender.lower() not in ("my", "the", "a", "inbox", "gmail", "email", "mail"):
            params["sender"] = sender

    m_about = re.search(r"\b(?:about|regarding|subject|with)\s+([A-Za-z0-9 _.-]{2,40})", txt, re.IGNORECASE)
    if m_about:
        params["query"] = m_about.group(1).strip().rstrip("?.!")

    return params


_NONE_EMAIL_TOKENS = frozenset({
    "", "none", "nil", "no", "na", "n/a", "null", "skip", "nothing", "nobody", "no one",
    "illai", "illa", "vendam", "venam", "onnum illa", "yaarum illa",
    "இல்லை", "இல்ல", "வேண்டாம்", "வேணாம்", "ஒன்னும் இல்ல", "யாரும் இல்லை", "யாரும் இல்ல",
    "யாருக்கும் இல்ல", "யாருக்கும் இல்லை", "யாருக்கும் வேண்டாம்",
})
_EMAIL_ADDR_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def _normalize_single_spoken_email(raw_token: str) -> str:
    """Convert spoken email phrases (e.g. 'ragul at gmail dot com', 'ஓகே Rahul online 4 gmail dot come.') into clean RFC addresses."""
    s = str(raw_token or "").strip().strip("<>\"'()[]{}")
    s = re.sub(r"[.!?]+$", "", s).strip()
    if not s:
        return ""
    if s.lower() in _NONE_EMAIL_TOKENS:
        return ""
    # Replace Tamil/English spoken email separators, common domains & frequent Tamil local-part words
    s = re.sub(r"ராகுல்", "ragul", s)
    s = re.sub(r"ஜிமெயில்|ஜீமெயில்", "gmail", s)
    s = re.sub(r"யாஹூ", "yahoo", s)
    s = re.sub(r"அவுட்லுக்", "outlook", s)
    s = re.sub(r"(?<![\u0B80-\u0BFF])(?:காம்|கம்)(?![\u0B80-\u0BFF])", "com", s)
    s = re.sub(r"(?<![\u0B80-\u0BFF])இன்(?![\u0B80-\u0BFF])", "in", s)
    s = re.sub(r"(?<![\u0B80-\u0BFF])ஓஆர்ஜி(?![\u0B80-\u0BFF])", "org", s)
    # TinyASR frequently transcribes "dot com" as "dot come" / "dot calm"
    s = re.sub(r"\s+(?:dot|டாட்)\s+(?:come|calm)\b", ".com", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+(?:at|அட்)\s+", "@", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+(?:dot|டாட்)\s+", ".", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+(?:underscore|அண்டர்ஸ்கோர்)\s+", "_", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+(?:dash|hyphen|ஹைஃபன்)\s+", "-", s, flags=re.IGNORECASE)
    # Remove spaces around @ and . inside an email-like token (e.g. "ragulonline4@gmail. com")
    s = re.sub(r"\s*@\s*", "@", s)
    s = re.sub(r"\s*\.\s*", ".", s)
    # If STT dropped "at" right before a major email provider (e.g. "Rahul online 4 gmail.com"), insert '@'
    if "@" not in s:
        s = re.sub(
            r"([A-Za-z0-9])\s+((?:gmail|yahoo|outlook|hotmail|icloud|protonmail|zoho|live|ymail)\.(?:com|in|co\.in|org|net))\b",
            r"\1@\2",
            s,
            flags=re.IGNORECASE,
        )
    # Collapse spaces inside spoken local part before @ (e.g. "ragul online 4@gmail.com" -> "ragulonline4@gmail.com")
    m_spoken = re.search(r"([A-Za-z0-9][A-Za-z0-9._%+\- ]{0,48})@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)", s)
    if m_spoken:
        local_raw = m_spoken.group(1).strip()
        domain_raw = m_spoken.group(2).strip().lower()
        # Strip leading filler words like "ok ", "okay ", "so ", "to ", "2 ", "send ", "mail ", "email ", "id "
        local_clean = re.sub(
            r"^(?:(?:ok|okay|so|to|cc|bcc|only|send|email|mail|id|is|2|it|the|address)\s+)+",
            "",
            local_raw,
            flags=re.IGNORECASE,
        )
        local_clean = re.sub(r"\s+", "", local_clean).lower()
        candidate = f"{local_clean}@{domain_raw}"
        if _EMAIL_ADDR_RE.match(candidate):
            return candidate
    # If an explicit email address is embedded in extra words (e.g. "to ragul@gmail.com"), extract it
    m_embed = re.search(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", s)
    if m_embed:
        return m_embed.group(0).strip().lower()
    return s.strip()


_PLACEHOLDER_EMAIL_DOMAINS = frozenset({
    "example.com", "example.org", "example.net", "b.com", "domain.invalid", "test.com", "sample.com",
})
_USER_EMAIL_CUE_RE = re.compile(
    r"@|\b(?:at|dot|gmail|yahoo|outlook|hotmail|icloud|protonmail|zoho)\b|"
    r"\.(?:com|in|org|net|co|io|edu|gov)\b|"
    r"அட்|டாட்|ஜிமெயில்|ஜீமெயில்|யாஹூ|அவுட்லுக்|(?<![\u0B80-\u0BFF])காம்(?![\u0B80-\u0BFF])",
    re.IGNORECASE,
)


def is_placeholder_email_address(email_addr: str) -> bool:
    """Return True if an address uses a known synthetic placeholder domain (e.g. user@example.com)."""
    s = (email_addr or "").strip().lower()
    if "@" not in s:
        return False
    _, domain = s.rsplit("@", 1)
    return domain in _PLACEHOLDER_EMAIL_DOMAINS


def user_turns_contain_email_cue(user_utterances: List[str]) -> bool:
    """Return True if the user spoke or typed any email address / domain cue (including Tamil+English STT)."""
    blob = " ".join(str(u or "") for u in user_utterances)
    return bool(_USER_EMAIL_CUE_RE.search(blob))


def normalize_spoken_email_addresses(raw: Any) -> Tuple[str, List[str]]:
    """Normalize To/Cc/Bcc field (string or list) into `(comma_separated_valid_emails, invalid_tokens)`.

    Recognizes 'none'/'nil'/'இல்லை'/'வேண்டாம்' as empty without raising validation errors.
    """
    if raw is None:
        return "", []
    if isinstance(raw, list):
        parts = [str(x or "").strip() for x in raw]
    else:
        txt = str(raw or "").strip()
        if not txt or txt.lower() in _NONE_EMAIL_TOKENS:
            return "", []
        parts = re.split(r"[,;\n]+|\s+(?:and|மற்றும்)\s+", txt, flags=re.IGNORECASE)

    valid: List[str] = []
    invalid: List[str] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = _normalize_single_spoken_email(part)
        if not cleaned:
            continue
        if _EMAIL_ADDR_RE.match(cleaned):
            low = cleaned.lower()
            if low not in seen:
                seen.add(low)
                valid.append(cleaned)
        else:
            invalid.append(cleaned)
    return ", ".join(valid), invalid


_WEBHOOK_DEFINITIONAL_RE = re.compile(
    r"^\s*(?:what\s+is\s+(?:an?\s+)?|explain\s+|meaning\s+of\s+|how\s+(?:to|do\s+i)\s+(?:write|draft|compose|install|use|create)\b)|"
    r"(?:னா\s*என்ன|எப்படி\s*(?:எழுது|எழுத|இன்ஸ்டால்|பயன்படுத்த))",
    re.IGNORECASE,
)

# Writing / drafting / composing / editing / sending intent MUST NEVER trigger read-only check/list webhooks (e.g. check_email)
_COMPOSE_OR_WRITE_INTENT_RE = re.compile(
    r"\b(?:draft|write|rewrite|compose|prepare|generate|create|make|type|frame|phrase|rephrase|"
    r"proofread|polish|edit|template|sample|format|letter|send|sending|reply|respond)\b|"
    r"எழுது|எழுதி|எழுத|டிராஃப்ட்|தயாரி|உருவாக்கு|உருவாக்கி|டைப்|அனுப்பு|அனுப்பி|அனுப்பணும்|அனுப்பனும்",
    re.IGNORECASE,
)

# Negated check intent (e.g. "check பண்ண சொல்லல", "don't check email", "check பண்ண வேண்டாம்")
_NEGATED_CHECK_INTENT_RE = re.compile(
    r"\b(?:don'?t|do\s+not|not|never|stop)\s+(?:check|read|list|fetch|open)\b|"
    r"(?:check|செக்|பாக்க|பார்க்க)\s*(?:பண்ண\s*)?(?:வேண்டாம்|வேணாம்|சொல்லல|சொல்ல\s*இல்ல|கூடாது|இல்ல|இல்லை)",
    re.IGNORECASE,
)

# Explicit read / check / arrival cues required before firing a check/list/read webhook
_READ_OR_CHECK_CUE_RE = re.compile(
    r"\b(?:check|read|show|list|fetch|get|open|any|unread|new|latest|last|recent|received|inbox|summary|count|how\s+many)\b|"
    r"\b(?:emails?|mails?)\s+from\b|"
    r"வந்திருக்கா|வந்திருக்கான்|வந்துருக்கா|வந்துருக்கான்|வந்திருக்கு|வந்துச்சா|வந்ததா|"
    r"இருக்கா|இருக்குதா|பாரு|பார்|செக்|படி|காட்டு|என்னென்ன|ஏதாச்சும்|ஏதாச்சு|புது|படிக்காத|இன்பாக்ஸ்|சமீபத்திய",
    re.IGNORECASE,
)

# Explicit delivery verbs required before firing a send/post/notify webhook (bare "message" alone won't hijack drafting)
_SEND_OR_DELIVER_CUE_RE = re.compile(
    r"\b(?:send|text|notify|forward|post|share|deliver)\b|"
    r"அனுப்பு|அனுப்பி|அனுப்பணும்|அனுப்பனும்|போடு",
    re.IGNORECASE,
)

# Channel nouns used alongside action cues when trigger_keywords were narrowed to multi-word phrases
_CHANNEL_NOUN_PATTERNS: Dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b(?:emails?|mails?|gmail|inbox)\b|மெயில்|இமெயில்|இன்பாக்ஸ்", re.IGNORECASE),
    "whatsapp": re.compile(r"\bwhatsapp\b|வாட்ஸ்அப்", re.IGNORECASE),
    "telegram": re.compile(r"\btelegram\b|டெலிகிராம்", re.IGNORECASE),
    "sms": re.compile(r"\bsms\b|எஸ்\s*எம்\s*எஸ்", re.IGNORECASE),
    "slack": re.compile(r"\bslack\b|ஸ்லாக்", re.IGNORECASE),
}


def match_n8n_webhook_for_text(
    user_text: str,
    webhooks: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Find the highest-scoring enabled n8n webhook whose channel + action intent genuinely match `user_text`.

    Guards strictly against false-positive hijacking:
      - Drafting, writing, composing, or explaining an email NEVER triggers a `check`/`list`/`read` email webhook.
      - Negated check phrases ("check பண்ண சொல்லல", "don't check") NEVER trigger a `check` webhook.
      - Check/read webhooks require a genuine check/read/arrival/inbox cue alongside the channel/keyword.
      - Send webhooks require a genuine send/message-delivery cue and skip pure how-to/definitional queries.
    """
    txt = (user_text or "").strip().lower()
    if not txt or not webhooks:
        return None
    if _WEBHOOK_DEFINITIONAL_RE.search(txt):
        return None

    has_compose_or_write = bool(_COMPOSE_OR_WRITE_INTENT_RE.search(txt))
    has_negated_check = bool(_NEGATED_CHECK_INTENT_RE.search(txt))
    has_read_cue = bool(_READ_OR_CHECK_CUE_RE.search(txt))
    has_send_cue = bool(_SEND_OR_DELIVER_CUE_RE.search(txt))

    best_wh: Optional[Dict[str, Any]] = None
    best_score = 0
    for wh in webhooks:
        if not wh.get("enabled", True):
            continue
        channel = str(wh.get("channel") or "").strip().lower()
        action = str(wh.get("action") or "").strip().lower()

        # Action-aware safety gates BEFORE scoring keywords
        if action in ("check", "list", "search", "read"):
            if has_compose_or_write or has_negated_check:
                continue
            if not has_read_cue:
                continue
        elif action in ("send", "post", "notify"):
            if not has_send_cue:
                continue

        keywords = wh.get("trigger_keywords") or []
        score = 0
        for raw_kw in keywords:
            kw = str(raw_kw or "").strip().lower()
            if not kw:
                continue
            if kw.isascii():
                if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", txt):
                    score += max(2, len(kw.split()) * 2)
            else:
                if kw in txt:
                    score += max(2, len(kw.split()) * 2)

        # Also support natural Tanglish phrasing like "எனக்கு ஏதாச்சும் emails வந்திருக்கா check பண்ணு"
        # where channel noun ("emails") and action cue ("check"/"வந்திருக்கா") are separated by words
        if score == 0 and channel in _CHANNEL_NOUN_PATTERNS:
            if _CHANNEL_NOUN_PATTERNS[channel].search(txt):
                if action in ("check", "list", "search", "read") and has_read_cue:
                    score = 3
                elif action in ("send", "post", "notify") and has_send_cue:
                    score = 3

        if score > best_score:
            best_score = score
            best_wh = wh

    return best_wh


async def execute_n8n_webhook(
    webhook: Dict[str, Any],
    *,
    user_text: str = "",
    params: Optional[Dict[str, Any]] = None,
    session_id: str = "",
    persona: str = "GENERAL_ASSISTANT",
) -> N8nWebhookResult:
    """Execute a configured n8n webhook using the Standard Contract v1.0 JSON request & response."""
    t0 = time.perf_counter()
    tool_name = str(webhook.get("tool_name") or webhook.get("name") or "n8n_webhook")
    display_name = str(webhook.get("display_name") or tool_name.replace("_", " ").title())
    channel = str(webhook.get("channel") or "automation").strip().lower()
    action = str(webhook.get("action") or "execute").strip().lower()
    exec_mode = str(webhook.get("execution_mode") or "autonomous_read_only").strip().lower()
    endpoint_url = str(webhook.get("endpoint_url") or "").strip()
    http_method = str(webhook.get("http_method") or "POST").strip().upper()
    timeout_s = max(2.0, min(60.0, float(webhook.get("timeout_seconds") or 15.0)))

    req_payload = build_standard_n8n_request(
        webhook,
        user_text=user_text,
        params=params,
        session_id=session_id,
        persona=persona,
    )
    req_id = str(req_payload["request_id"])

    if not endpoint_url:
        res = N8nWebhookResult(
            ok=False,
            request_id=req_id,
            tool=tool_name,
            display_name=display_name,
            channel=channel,
            action=action,
            status="not_configured",
            summary="Webhook URL is not configured.",
            endpoint_url="",
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            execution_mode=exec_mode,
            error="Webhook URL is empty.",
        )
        res.display_text, res.spoken_text = format_n8n_result_for_speech(res)
        return res


    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Tamil-Voice-AI-Contract": N8N_CONTRACT_VERSION,
        "X-Request-ID": req_id,
    }
    auth_token = str(webhook.get("auth_token") or "").strip()
    auth_header = str(webhook.get("auth_header") or "Authorization").strip() or "Authorization"
    if auth_token:
        if auth_header.lower() == "authorization" and not auth_token.lower().startswith(("bearer ", "basic ")):
            headers[auth_header] = f"Bearer {auth_token}"
        else:
            headers[auth_header] = auth_token

    try:
        timeout = httpx.Timeout(timeout_s, connect=min(5.0, timeout_s))
        async with httpx.AsyncClient(timeout=timeout) as client:
            if http_method == "GET":
                resp = await client.get(endpoint_url, params=req_payload.get("params") or {}, headers=headers)
            else:
                resp = await client.request(http_method, endpoint_url, json=req_payload, headers=headers)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        raw_json: Any = None
        try:
            raw_json = resp.json()
        except Exception:
            raw_json = {"summary": (resp.text or "").strip()[:300]}

        # Unwrap n8n array responses like `[{...}]`
        if isinstance(raw_json, list):
            raw_json = raw_json[0] if (raw_json and isinstance(raw_json[0], dict)) else {"items": raw_json}
        if not isinstance(raw_json, dict):
            raw_json = {"summary": str(raw_json)}

        http_ok = 200 <= resp.status_code < 300
        body_ok = bool(raw_json.get("ok", http_ok))
        ok = http_ok and body_ok
        items_raw = raw_json.get("items")
        items = [x for x in items_raw if isinstance(x, dict)] if isinstance(items_raw, list) else []
        count_val = raw_json.get("count")
        count = int(count_val) if isinstance(count_val, (int, float)) else len(items)
        summary = str(raw_json.get("summary") or raw_json.get("message") or "").strip()
        status_str = str(raw_json.get("status") or ("success" if ok else f"http_{resp.status_code}"))
        err_val = raw_json.get("error")
        err_str = str(err_val) if err_val else (None if ok else f"HTTP {resp.status_code}")

        res = N8nWebhookResult(
            ok=ok,
            request_id=str(raw_json.get("request_id") or req_id),
            tool=str(raw_json.get("tool") or tool_name),
            display_name=display_name,
            channel=str(raw_json.get("channel") or channel),
            action=str(raw_json.get("action") or action),
            status=status_str,
            summary=summary,
            count=count,
            items=items,
            data=raw_json.get("data") if isinstance(raw_json.get("data"), dict) else {},
            endpoint_url=endpoint_url,
            http_status=resp.status_code,
            duration_ms=elapsed_ms,
            execution_mode=exec_mode,
            error=err_str,
        )
        res.display_text, res.spoken_text = format_n8n_result_for_speech(res)
        return res

    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.warning("n8n webhook '%s' (%s) failed in %.1fms: %s", tool_name, endpoint_url, elapsed_ms, exc)
        res = N8nWebhookResult(
            ok=False,
            request_id=req_id,
            tool=tool_name,
            display_name=display_name,
            channel=channel,
            action=action,
            status="connection_error",
            summary="",
            endpoint_url=endpoint_url,
            duration_ms=elapsed_ms,
            execution_mode=exec_mode,
            error=str(exc),
        )
        res.display_text, res.spoken_text = format_n8n_result_for_speech(res)
        return res


# ---------------------------------------------------------------------------
# Human-in-the-Loop Pending Store for Write/Send n8n Webhooks (WhatsApp, Telegram, etc.)
# ---------------------------------------------------------------------------

import threading as _threading


@dataclass
class PendingN8nWebhookApproval:
    approval_id: str
    session_id: str
    webhook: Dict[str, Any]
    params: Dict[str, Any]
    user_text: str
    persona: str
    action_summary: str
    command_preview: str
    created_at: float
    expires_at: float
    status: str = "pending"

    @property
    def is_expired(self) -> bool:
        return time.time() > self.expires_at

    def to_event_dict(self) -> Dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "session_id": self.session_id,
            "command": self.command_preview,
            "action_summary": self.action_summary,
            "category": f"n8n_{self.webhook.get('channel') or 'webhook'}",
            "execution_mode": "human_in_the_loop",
            "requires_approval": True,
            "status": self.status,
            "tool": str(self.webhook.get("tool_name") or ""),
            "channel": str(self.webhook.get("channel") or "automation"),
            "expires_in_seconds": max(0, int(round(self.expires_at - time.time()))),
        }


class N8nApprovalManager:
    """Session-scoped HITL approval store for write/send n8n webhooks (WhatsApp, Telegram, etc.)."""

    def __init__(self, ttl_seconds: float = 180.0) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self._lock = _threading.RLock()
        self._pending: Dict[str, PendingN8nWebhookApproval] = {}

    def stage(
        self,
        session_id: str,
        *,
        webhook: Dict[str, Any],
        params: Dict[str, Any],
        user_text: str,
        persona: str,
    ) -> PendingN8nWebhookApproval:
        sid = (session_id or "default").strip() or "default"
        now = time.time()
        display_name = str(webhook.get("display_name") or webhook.get("tool_name") or "n8n Webhook")
        channel = str(webhook.get("channel") or "automation")
        action = str(webhook.get("action") or "execute")
        import json as _json

        preview = f"POST {webhook.get('endpoint_url', '')}  params={_json.dumps(params, ensure_ascii=False)}"
        rec = PendingN8nWebhookApproval(
            approval_id=f"wh-{uuid.uuid4().hex[:10]}",
            session_id=sid,
            webhook=dict(webhook),
            params=dict(params),
            user_text=user_text,
            persona=persona,
            action_summary=f"{display_name} ({channel}/{action})",
            command_preview=preview,
            created_at=now,
            expires_at=now + self.ttl_seconds,
        )
        with self._lock:
            self._pending[sid] = rec
        return rec

    def get_pending(self, session_id: str) -> Optional[PendingN8nWebhookApproval]:
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            rec = self._pending.get(sid)
            if rec is None:
                return None
            if rec.is_expired or rec.status != "pending":
                self._pending.pop(sid, None)
                return None
            return rec

    def consume(self, session_id: str, *, approval_id: Optional[str] = None) -> Optional[PendingN8nWebhookApproval]:
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            rec = self._pending.get(sid)
            if rec is None:
                return None
            if approval_id and rec.approval_id != approval_id:
                return None
            if rec.is_expired:
                self._pending.pop(sid, None)
                return None
            self._pending.pop(sid, None)
            rec.status = "executing"
            return rec

    def reject(self, session_id: str, *, approval_id: Optional[str] = None) -> Optional[PendingN8nWebhookApproval]:
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            rec = self._pending.get(sid)
            if rec is None:
                return None
            if approval_id and rec.approval_id != approval_id:
                return None
            self._pending.pop(sid, None)
            rec.status = "rejected"
            return rec

    def clear_session(self, session_id: str) -> None:
        sid = (session_id or "").strip()
        if not sid:
            return
        with self._lock:
            self._pending.pop(sid, None)


_n8n_approval_manager: Optional[N8nApprovalManager] = None


def get_n8n_approval_manager() -> N8nApprovalManager:
    global _n8n_approval_manager
    if _n8n_approval_manager is None:
        _n8n_approval_manager = N8nApprovalManager()
    return _n8n_approval_manager
