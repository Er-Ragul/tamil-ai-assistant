"""Pure NLP Intent & Entity Parser for Tamil / Tanglish / English voice turns.

Strict architectural boundary:
  - Performs ONLY intent classification and structured entity extraction.
  - Performs ZERO tool execution, ZERO state mutation, ZERO side effects, and
    ZERO response-text generation.
  - Downstream `SchemaDrivenDispatcher` maps `ParsedTurn.intent` -> JSON Schema
    tool capability (`tools_config.json`), binds session state (such as `draft_id`),
    runs `SelfVerificationEngine`, and executes the verified handler.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from app.services.n8n_webhook_service import (
    extract_email_params_from_text,
    normalize_spoken_email_addresses,
    user_turns_contain_email_cue,
)
from app.services.system_ops_service import (
    SessionAutomationContext,
    classify_approval_response,
    detect_command_execution_intent,
    detect_readonly_metric_request,
    formulate_command_heuristically,
)


# ---------------------------------------------------------------------------
# Data Model
# ---------------------------------------------------------------------------

@dataclass
class ParsedTurn:
    """Side-effect-free output of the pure NLP Intent & Entity Parser."""

    intent: str
    confidence: float
    entities: Dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    normalized_text: str = ""
    parser_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 3),
            "entities": dict(self.entities),
            "parser_ms": round(self.parser_ms, 2),
        }


# ---------------------------------------------------------------------------
# Pure Linguistic Patterns (Tamil + Tanglish + English)
# ---------------------------------------------------------------------------

_EMAIL_NOUN_RE = re.compile(
    r"(?:\b(?:e?mails?|mails?|gmails?|inbox)\b|மெயில்|இமெயில்|இன்பாக்ஸ்)",
    re.IGNORECASE,
)

_EMAIL_CHECK_NEGATED_RE = re.compile(
    r"(?:\b(?:don'?t|do\s+not|not|never|stop)\s+(?:check|read|list|fetch|open)\b|"
    r"(?:check|செக்|பாக்க|பார்க்க)\s*(?:பண்ண\s*)?(?:வேண்டாம்|வேணாம்|சொல்லல|சொல்ல\s*இல்ல|கூடாது|இல்ல|இல்லை))",
    re.IGNORECASE,
)

_EMAIL_CHECK_READ_CUE_RE = re.compile(
    r"(?:\b(?:check|unread|inbox|recent|latest|received|new|first|last|top)\b|"
    r"வந்திருக்கா|வந்திருக்கான்|வந்துருக்கா|வந்துருக்கான்|வந்திருக்கு|வந்துச்சா|வந்ததா|ரிசீவ்|"
    r"செக்|படிக்காத|இன்பாக்ஸ்|சமீபத்திய)",
    re.IGNORECASE,
)

_EMAIL_CHECK_STRONG_RE = re.compile(
    r"(?:\b(?:check|read|unread|inbox|recent|latest|received|new)\s+(?:my\s+)?(?:e?mails?|gmails?|messages?)\b"
    r"|\b(?:e?mails?|gmails?)\s+(?:check|inbox|unread|received)\b"
    r"|(?:மெயில்|இமெயில்|email|mail)\s*(?:வந்திருக்கா|வந்துருக்கா|வந்திருக்கு|ரிசீவ்|செக்|check|இன்பாக்ஸ்|படிக்காத)"
    r"|(?:வந்திருக்க|வந்திருக்கு|படிக்காத|receive)\s*(?:ஆயிருக்கு|மெயில்|இமெயில்|email|mail))",
    re.IGNORECASE,
)

_EMAIL_DEFINITIONAL_RE = re.compile(
    r"(?:^\s*(?:what\s+is\s+(?:an?\s+)?|explain\s+|meaning\s+of\s+|how\s+(?:to|do\s+i)\s+(?:write|draft|compose|send)\b)|"
    r"(?:னா\s*என்ன|எப்படி\s*(?:எழுது|எழுத)))",
    re.IGNORECASE,
)

_EMAIL_DRAFT_EXPLICIT_RE = re.compile(
    r"(?:\b(?:draft|compose|write)\b.*\b(?:e?mail|mail|letter)\b"
    r"|\b(?:e?mail|mail|letter)\b.*(?:draft|drop|wrap|wrestle|compose|write|ready\s*(?:pann|பண்)|எழுது|எழுதி|ரெடி|பண்ணிவை|பண்ணி\s*வை|பண்ணி\s*வயி|பண்ணி\s*குடு|பண்ணி\s*காமி|பண்ணு|வேணும்)"
    r"|(?:மெயில்|இமெயில்).*(?:draft|drop|wrap|wrestle|ready|எழுது|எழுதி|ரெடி|பண்ணிவை|பண்ணி\s*வை|பண்ணி\s*வயி|பண்ணி\s*குடு|பண்ணி\s*காமி|வேணும்)"
    r"|\bdraft\s*(?:பண்ணி|பண்ணு|காமி|எழுது|போடு|ready|pann))",
    re.IGNORECASE,
)

_EMAIL_REVISION_CUE_RE = re.compile(
    r"(?:\b(?:change|edit|revise|rewrite|modify|update|shorter|longer|formal|casual|polish|re-?draft)\b"
    r"|(?:மாத்து|மாத்தி|அப்டேட்|சேர்|சேர்த்து|வேற\s*மாதிரி|இன்னும்\s*கொஞ்சம்|திருத்து|மறுபடியும்\s*draft|draft\s*பண்ணி\s*காமி|actual-?ஆ))",
    re.IGNORECASE,
)

_EMAIL_CONTEXT_KEYWORD_RE = re.compile(
    r"(?:\b(?:e?mail|mail|draft|leave|sick|manager|friend|wish|wishes|subject|body|letter|planned|boss|hr|colleague|client|meeting|office|recipient|gmail|yahoo|outlook)\b"
    r"|(?:மெயில்|இமெயில்|சிக்\s*லீவ்|சிக்லீவ்|சிக்கலிட்|லீவு|லீவ்|மேனேஜர்|வாழ்த்து|அனுப்ப|அனுப்பு|எழுது|கடிதம்))",
    re.IGNORECASE,
)

_EMAIL_RECALL_REF_RE = re.compile(
    r"(?:"
    r"(?:already|earlier|previous|previously|before|old|saved|last)\b.{0,45}\b(?:draft|drafted|e?mail|mail)\b"
    r"|\b(?:recall|remember|read\s+back|show\s+me|what\s+was\s+in)\b.{0,45}\b(?:draft|e?mail|mail)\b"
    r"|\b(?:send|forward)\s+(?:that|the)\s+(?:draft|drafted|earlier|previous|saved|planned\s+leave|sick\s+leave)\b.{0,30}\b(?:e?mail|mail|draft)?\b"
    r"|(?:already|ஏற்கனவே|முன்னாடி|கொஞ்ச\s*நேரத்துக்கு\s*முன்னாடி|பழைய|அந்த).{0,55}(?:draft\s*பண்ணி\s*வச்ச|draft\s*பண்ண|draft\s*பண்ணி|எழுதி\s*வச்ச|எழுதி\s*இருந்த|ரெடி\s*பண்ணி\s*வச்ச)"
    r"|(?:draft|e?mail|mail|மெயில்|இமெயில்).{0,35}(?:ஞாபகம்\s*இருக்கா|நினைவிருக்கா|நினைவு\s*இருக்கா|என்ன\s*content|என்ன\s*எழுதி|படிச்சு\s*காமி|படிச்சு\s*சொல்லு|மறுபடியும்\s*படி)"
    r"|(?:அந்த|already|ஏற்கனவே).{0,45}(?:e?mail|mail|draft|மெயில்).{0,30}(?:தான்\s*சோ|அதை\s*(?:இப்போ\s*)?(?:send|அனுப்))"
    r")",
    re.IGNORECASE,
)

_EMAIL_HOLD_RE = re.compile(
    r"(?:"
    r"(?:அப்படியே\s*(?:வச்சிரு|வச்சுக்கோ|வச்சிக்கோ|வைச்சுக்கோ|வச்சுக்க|வச்சிக்க)|வச்சிரு|வச்சுக்கோ|வச்சிக்கோ|வைச்சுக்கோ|பத்திரமா\s*வை|இப்போதைக்கு.{0,35}(?:வச்சிரு|வச்சுக்கோ|வச்சிக்கோ|வை|வேண்டாம்|அனுப்ப\s*வேண்டாம்))"
    r"|(?:நான்\s*சொல்லும்\s*போது\s*அனுப்ப|கொஞ்சம்\s*நேரம்\s*கழிச்சு.{0,20}(?:send|அனுப்ப)|அப்புறமா\s*அனுப்ப|பிறகு\s*அனுப்ப)"
    r"|\b(?:keep\s+it\s+(?:ready|for\s+now|saved)|hold\s+(?:it|the\s+draft)|save\s+it\s+for\s+later|send\s+(?:it\s+)?later|i(?:'ll|\s+will)\s+tell\s+you\s+when\s+to\s+send)\b"
    r")",
    re.IGNORECASE,
)

_EMAIL_FULL_READ_RE = re.compile(
    r"(?:"
    r"\b(?:read\s+(?:out\s+|aloud\s+)?(?:the\s+|that\s+|my\s+)?(?:whole|full|entire|complete)\s+(?:e?mail|mail|draft|content|body|message))\b"
    r"|\b(?:read\s+(?:out\s+|aloud\s+)?(?:the\s+|that\s+|my\s+)?(?:draft\s+(?:body|content)|e?mail\s+(?:body|content)|whole\s+draft|full\s+draft|body|content))\b"
    r"|\b(?:what(?:'s|\s+is)\s+(?:written\s+)?in\s+(?:the\s+|that\s+)?(?:e?mail|mail|draft|body))\b"
    r"|(?:முழுசா|முழு\s*content|முழு\s*draft|முழு\s*(?:e?mail|மெயில்)|full\s*(?:content|draft|e?mail|mail|body)|full-?ஆ|whole\s*(?:draft|e?mail|mail)|எல்லாத்தையும்).{0,25}(?:படி|படிச்சு|சொல்லு|காமி|read)"
    r"|(?:படிச்சு\s*காமி|படிச்சு\s*சொல்லு|மறுபடியும்\s*படி|என்ன\s*எழுதி\s*இருக்|என்ன\s*content|content\s*என்ன|body\s*என்ன|body-?ஐ\s*படி|content-?ஐ\s*படி)"
    r")",
    re.IGNORECASE,
)

_EMAIL_SEND_CONFIRM_RE = re.compile(
    r"(?:"
    r"^\s*(?:ஆ|ஆமா|ஆமாம்|ஆமாங்க|எஸ்|யெஸ்|சரி|சரிங்க|ஓகே|ok|okay|yes|yeah|sure)?[,\s]*"
    r"(?:அதை\s*|இதை\s*|அந்த\s*email-?ஐ?\s*|அந்த\s*draft-?ஐ?\s*|இப்போ\s*)?"
    r"(?:அனுப்பலாம்|அனுப்பிடு|அனுப்பிடுங்க|அனுப்பு|அனுப்புங்க|send\s*பண்ணு|send\s*பண்ணுங்க|send\s*பண்ணலாம்|send\s*பண்ணிடு|send\s*பண்ணிடுங்க|send\s*it|send\s*now|yes\s*send)\s*[.!?]*\s*$"
    r"|\b(?:yes\s+send\s+it|go\s+ahead\s+and\s+send|send\s+that\s+email|send\s+the\s+draft)\b"
    r"|(?:அதை|இதை)\s*(?:இப்போ\s*)?(?:send\s*பண்ணணும்|send\s*பண்ணு|அனுப்பிடு|அனுப்புங்க|அனுப்பலாம்)"
    r")",
    re.IGNORECASE,
)

_EMAIL_SEND_NEGATE_RE = re.compile(
    r"(?:\b(?:no|nope|don'?t|do\s+not|cancel|stop|never|wait|not\s+yet)\b|"
    r"வேண்டாம்|வேணாம்|இல்ல|இல்லை|கேன்சல்|அப்புறமா|பிறகு|இப்போதைக்கு)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Pure Text Normalization & Entity Extraction Helpers
# ---------------------------------------------------------------------------

def normalize_utterance_for_nlp(text: str) -> str:
    """Normalize Tamil phonetic loanwords so intent/entity rules see clean canonical terms."""
    s = (text or "").strip()
    if not s:
        return ""
    s = re.sub(r"(?:சிக்\s*லீவுக்காக|சிக்லீவுக்காக|சிக்கலிட்(?:டுக்காக|ுக்காக))", "sick leave-க்காக", s)
    s = re.sub(r"(?:சிக்\s*லீவுக்கு|சிக்லீவுக்கு|சிக்கலிட்(?:டுக்கு|ுக்கு))", "sick leave-க்கு", s)
    s = re.sub(r"(?:சிக்\s*லீவ்|சிக்லீவ்|சிக்\s*லீவு|சிக்லீவு|சிக்கலிட்)", "sick leave", s)
    s = re.sub(r"ரெக்வெஸ்ட்க்காக", "request-க்காக", s)
    s = re.sub(r"ரெக்வெஸ்ட்டுக்கு", "request-க்கு", s)
    s = re.sub(r"ரெக்வெஸ்ட்", "request", s)
    s = re.sub(r"\b(e?mails?|மெயில்|இமெயில்)\s+(?:drop|wrap|wrestle|raft|graph)\b", r"\1 draft", s, flags=re.IGNORECASE)
    s = re.sub(r"\bready\s+பண்ணி\s+வயி\b", "ready பண்ணி வை", s, flags=re.IGNORECASE)
    s = re.sub(r"\bmanager-த்து\b", "manager-க்கு", s, flags=re.IGNORECASE)
    return s


def extract_to_cc_bcc_entities(user_text: str) -> Tuple[str, str, str, List[str]]:
    """Extract normalized `(to, cc, bcc, invalid_tokens)` email entities from a spoken/typed utterance."""
    txt = (user_text or "").strip()
    if not txt:
        return "", "", "", []

    m_cc = re.search(r"\bcc\b\s*(?:is|வந்து|வந்துட்டு|:)?\s*", txt, re.IGNORECASE)
    m_bcc = re.search(r"\bbcc\b\s*(?:is|வந்து|வந்துட்டு|:)?\s*", txt, re.IGNORECASE)

    to_part = txt
    cc_part = ""
    bcc_part = ""

    if m_cc or m_bcc:
        markers = sorted(
            [(m.start(), m.end(), lbl) for m, lbl in ((m_cc, "cc"), (m_bcc, "bcc")) if m is not None],
            key=lambda x: x[0],
        )
        to_part = txt[: markers[0][0]].strip()
        for idx, (_st, en, lbl) in enumerate(markers):
            nxt_st = markers[idx + 1][0] if idx + 1 < len(markers) else len(txt)
            seg = txt[en:nxt_st].strip()
            if re.search(r"(?:எதுவும்\s*இல்ல|இல்லை|இல்ல|வேண்டாம்|none|nothing|no\s+one)", seg, re.IGNORECASE) and not user_turns_contain_email_cue([seg]):
                seg = ""
            if lbl == "cc":
                cc_part = seg
            else:
                bcc_part = seg

    to_clean, to_inv = normalize_spoken_email_addresses(to_part)
    cc_clean, cc_inv = normalize_spoken_email_addresses(cc_part) if cc_part else ("", [])
    bcc_clean, bcc_inv = normalize_spoken_email_addresses(bcc_part) if bcc_part else ("", [])
    return to_clean, cc_clean, bcc_clean, [*to_inv, *cc_inv, *bcc_inv]


def _extract_tone_entity(txt: str) -> str:
    low = txt.lower()
    if any(k in low for k in ("formal", "professional", "official", "manager", "boss", "hr", "மேனேஜர்")):
        return "formal"
    if any(k in low for k in ("casual", "friendly", "friend", "நண்பர்")):
        return "casual"
    if any(k in low for k in ("short", "brief", "concise", "சுருக்கமா")):
        return "short"
    return "formal"


def _extract_recipient_hint_entity(txt: str) -> str:
    low = txt.lower()
    for role in ("manager", "boss", "hr", "client", "colleague", "friend", "team"):
        if re.search(rf"\b{role}\b", low):
            return role
    if "மேனேஜர்" in txt:
        return "manager"
    if "நண்பர்" in txt:
        return "friend"
    return ""


def _is_inbox_check_intent(txt: str) -> bool:
    if not txt or _EMAIL_CHECK_NEGATED_RE.search(txt) or _EMAIL_DEFINITIONAL_RE.search(txt):
        return False
    # Never classify explicit drafting/composing/recalling/holding as inbox check
    if _EMAIL_DRAFT_EXPLICIT_RE.search(txt) or _EMAIL_RECALL_REF_RE.search(txt) or _EMAIL_HOLD_RE.search(txt):
        return False
    if _EMAIL_CHECK_STRONG_RE.search(txt):
        return True
    if _EMAIL_NOUN_RE.search(txt) and _EMAIL_CHECK_READ_CUE_RE.search(txt):
        # Guard against "send email" / "write email"
        if not re.search(r"\b(?:draft|write|compose|send)\b|எழுது|அனுப்பு|அனுப்பிடு|டிராஃப்ட்", txt, re.IGNORECASE):
            return True
    return False


# ---------------------------------------------------------------------------
# Pure NLP Intent & Entity Parser
# ---------------------------------------------------------------------------

class IntentEntityParser:
    """Pure NLP parser: converts raw user utterances into `(intent, confidence, entities)`.

    Contains ZERO execution logic, ZERO state writes, and ZERO reply generation.
    """

    def parse(
        self,
        user_text: str,
        *,
        has_pending_approval: bool = False,
        has_active_draft: bool = False,
        has_saved_draft: bool = False,
        history: Optional[List[Dict[str, str]]] = None,
        automation_ctx: Optional[SessionAutomationContext] = None,
    ) -> ParsedTurn:
        t0 = time.perf_counter()
        raw = (user_text or "").strip()
        norm = normalize_utterance_for_nlp(raw)
        if not norm:
            return ParsedTurn(
                intent="general_chat",
                confidence=1.0,
                entities={},
                raw_text=raw,
                normalized_text=norm,
                parser_ms=(time.perf_counter() - t0) * 1000.0,
            )

        def _done(intent: str, confidence: float, entities: Dict[str, Any]) -> ParsedTurn:
            return ParsedTurn(
                intent=intent,
                confidence=confidence,
                entities=entities,
                raw_text=raw,
                normalized_text=norm,
                parser_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 1. Pending Human-in-the-Loop approval response (approve / reject / repeat)
        if has_pending_approval:
            decision = classify_approval_response(norm)
            if decision != "unrelated":
                return _done("approval_response", 0.98, {"decision": decision})

        # 2. Hold current email draft for later
        if has_active_draft and _EMAIL_HOLD_RE.search(norm):
            return _done("hold_email_draft", 0.96, {"action": "hold", "query": norm})

        # 3. Recall / full-read of a previously saved email draft
        wants_full_read = bool(_EMAIL_FULL_READ_RE.search(norm))
        is_recall_ref = bool(_EMAIL_RECALL_REF_RE.search(norm))
        if (is_recall_ref or (has_active_draft and wants_full_read)) and not _is_inbox_check_intent(norm):
            wants_send = (
                bool(re.search(r"(?:\bsend\b|அனுப்ப|அனுப்பு|அனுப்பிடு)", norm, re.IGNORECASE))
                and not bool(_EMAIL_SEND_NEGATE_RE.search(norm))
                and not wants_full_read
            )
            ents: Dict[str, Any] = {
                "query": norm,
                "action": "send" if wants_send else "recall",
                "read_full_content": wants_full_read,
            }
            if user_turns_contain_email_cue([norm]):
                to_c, cc_c, bcc_c, inv = extract_to_cc_bcc_entities(norm)
                if to_c:
                    ents["to"] = to_c
                if cc_c:
                    ents["cc"] = cc_c
                if bcc_c:
                    ents["bcc"] = bcc_c
                if inv:
                    ents["invalid_emails"] = inv
            intent_name = "read_email_draft" if wants_full_read else "recall_email_draft"
            return _done(intent_name, 0.95, ents)

        # 4. Recipient email address provided (for an active or saved draft)
        has_email_cue = user_turns_contain_email_cue([norm])
        if has_email_cue and (
            has_active_draft
            or (
                has_saved_draft
                and bool(re.search(r"(?:\bsend\b|\bdraft\b|\bmail\b|\bemail\b|அனுப்|மெயில்)", norm, re.IGNORECASE))
            )
        ) and not _EMAIL_DRAFT_EXPLICIT_RE.search(norm):
            to_c, cc_c, bcc_c, inv = extract_to_cc_bcc_entities(norm)
            return _done(
                "provide_email_recipient",
                0.95,
                {
                    "to": to_c or norm,
                    "cc": cc_c,
                    "bcc": bcc_c,
                    "invalid_emails": inv,
                },
            )

        # 5. Send confirmation on an active/recalled draft (without recipient address)
        if has_active_draft and _EMAIL_SEND_CONFIRM_RE.search(norm) and not _EMAIL_SEND_NEGATE_RE.search(norm):
            return _done("confirm_send_email", 0.94, {"confirm_send": True})

        # 6. Inbox email check (check_email) — strictly separated from drafting/recall!
        if _is_inbox_check_intent(norm):
            email_params = extract_email_params_from_text(norm)
            return _done("check_email", 0.93, email_params)

        # 7. Revise existing email draft vs. create new email draft
        if not _EMAIL_DEFINITIONAL_RE.search(norm) and not _EMAIL_HOLD_RE.search(norm):
            has_completed_hist_draft = bool(
                history
                and any(
                    isinstance(m, dict)
                    and m.get("role") == "assistant"
                    and "Subject:" in str(m.get("content") or "")
                    and "Body:" in str(m.get("content") or "")
                    for m in history[-8:]
                )
            )
            if (has_active_draft or has_completed_hist_draft) and _EMAIL_REVISION_CUE_RE.search(norm):
                ents = {
                    "topic": norm,
                    "revision_instructions": norm,
                    "tone": _extract_tone_entity(norm),
                }
                if has_email_cue:
                    to_c, _, _, _ = extract_to_cc_bcc_entities(norm)
                    if to_c:
                        ents["to"] = to_c
                return _done("revise_email_draft", 0.93, ents)

            is_new_draft = bool(_EMAIL_DRAFT_EXPLICIT_RE.search(norm))
            if not is_new_draft and not (has_active_draft or has_completed_hist_draft):
                if re.search(
                    r"(?:\bdraft\b|எழுதி\s*காமி|எழுதி\s*குடு|பண்ணி\s*காமி|ரெடி\s*பண்ணி|ready\s*பண்ணி|manager|மேனேஜர்)",
                    norm,
                    re.IGNORECASE,
                ) and history and any(
                    isinstance(m, dict) and _EMAIL_CONTEXT_KEYWORD_RE.search(str(m.get("content") or ""))
                    for m in history[-6:]
                ):
                    is_new_draft = True

            if is_new_draft:
                ents = {
                    "topic": norm,
                    "recipient_hint": _extract_recipient_hint_entity(norm),
                    "tone": _extract_tone_entity(norm),
                }
                if has_email_cue:
                    to_c, _, _, _ = extract_to_cc_bcc_entities(norm)
                    if to_c:
                        ents["to"] = to_c
                return _done("draft_email", 0.94, ents)

        # 8. Autonomous Read-Only system metrics (time, date, CPU, RAM, disk)
        metric_match = detect_readonly_metric_request(norm)
        if metric_match is not None:
            req_keys, disk_path = metric_match
            return _done("system_metrics", 0.94, {"metrics": req_keys, "path": disk_path})

        # 9. Shell / directory / hardware / package command execution (only when a concrete command is extracted)
        if detect_command_execution_intent(norm):
            formulated = formulate_command_heuristically(norm, ctx=automation_ctx)
            if formulated is not None:
                cmd, summary, category = formulated
                return _done(
                    "command_execution",
                    0.91,
                    {
                        "command": cmd,
                        "action_summary": summary,
                        "category": category,
                    },
                )

        # 10. Open-ended conversational / general turn -> hand off to Gemma 4 E2B
        return _done("general_chat", 0.80, {})
