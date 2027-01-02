"""Schema-Driven Tool Dispatch, Session State Management, and Self-Verification.

Clean 4-layer architecture for all GENERAL_ASSISTANT capabilities:
  1. JSON Schema Capability Registry (`tools_config.json` + `validate_tool_arguments`).
  2. Pure NLP Intent & Entity Parsing (`IntentEntityParser` -> `ParsedTurn`), used SOLELY
     for parsing intents and extracting entities (zero execution or state mutation).
  3. Schema-Driven Dispatcher + Session State Management (`SchemaDrivenDispatcher` +
     `SessionStateManager`), mapping `ParsedTurn.intent` -> JSON Schema capability, binding
     output metadata (such as `draft_id`) in session state, and retrieving them on follow-ups
     to prevent duplicate drafts.
  4. Self-Verification (`SelfVerificationEngine`), verifying before finalizing execution that
     the proposed action/draft aligns with (a) JSON Schema, (b) parsed user intent, and
     (c) retrieved session state.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
import logging
import os
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Coroutine, Dict, List, Literal, Optional, Sequence, Tuple

from app.config.persona_tools import PersonaToolsRegistry
from app.services.dual_memory import (
    DualMemoryManager,
    SavedEmailDraft,
    extract_content_tokens,
)
from app.services.intent_entity_parser import (
    IntentEntityParser,
    ParsedTurn,
    extract_to_cc_bcc_entities,
)
from app.services.n8n_webhook_service import (
    execute_n8n_webhook,
    get_n8n_approval_manager,
    is_placeholder_email_address,
    normalize_spoken_email_addresses,
    user_turns_contain_email_cue,
)
from app.services.system_ops_service import (
    CommandCategory,
    EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
    EXECUTION_MODE_HUMAN_IN_THE_LOOP,
    classify_approval_response,
    fetch_system_metrics,
    format_approval_request_message,
    format_approval_spoken_message,
    get_system_ops_manager,
    is_readonly_shell_command,
)

if TYPE_CHECKING:
    from app.services.llm_service import LlamaCppLLMService

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. JSON Schema Argument Validator
# ---------------------------------------------------------------------------

@dataclass
class SchemaValidationResult:
    ok: bool
    normalized_args: Dict[str, Any]
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
        }


def _coerce_value_for_json_type(value: Any, expected_type: Any) -> Tuple[bool, Any]:
    """Validate and safely coerce a single argument value against a JSON Schema type."""
    types = expected_type if isinstance(expected_type, list) else [expected_type]
    if value is None:
        return ("null" in types, None)

    for t in types:
        if t == "string":
            if isinstance(value, str):
                return True, value
            if isinstance(value, (int, float, bool)):
                return True, str(value)
        elif t == "integer":
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                return True, value
            if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
                return True, int(value.strip())
            if isinstance(value, float) and value.is_integer():
                return True, int(value)
        elif t == "number":
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                return True, float(value)
            if isinstance(value, str):
                try:
                    return True, float(value.strip())
                except ValueError:
                    pass
        elif t == "boolean":
            if isinstance(value, bool):
                return True, value
            if isinstance(value, str):
                low = value.strip().lower()
                if low in ("true", "1", "yes"):
                    return True, True
                if low in ("false", "0", "no"):
                    return True, False
        elif t == "array":
            if isinstance(value, list):
                return True, value
            if isinstance(value, str):
                parts = [p.strip() for p in value.split(",") if p.strip()]
                return True, parts
        elif t == "object":
            if isinstance(value, dict):
                return True, value
    return False, value


def validate_tool_arguments(
    parameters_schema: Optional[Dict[str, Any]],
    raw_arguments: Optional[Dict[str, Any]],
) -> SchemaValidationResult:
    """Validate & normalize tool call arguments against a JSON Schema `parameters` object."""
    args = dict(raw_arguments) if isinstance(raw_arguments, dict) else {}
    if not isinstance(parameters_schema, dict):
        return SchemaValidationResult(ok=True, normalized_args=args)

    props = parameters_schema.get("properties") if isinstance(parameters_schema.get("properties"), dict) else {}
    required = [str(r) for r in (parameters_schema.get("required") or []) if isinstance(r, str)]

    errors: List[str] = []
    normalized: Dict[str, Any] = dict(args)

    for key, prop_schema in props.items():
        if key not in normalized or not isinstance(prop_schema, dict):
            continue
        val = normalized[key]
        if val is None:
            continue
        expected_type = prop_schema.get("type")
        if expected_type:
            type_ok, coerced = _coerce_value_for_json_type(val, expected_type)
            if not type_ok:
                errors.append(f"Parameter '{key}' expected type '{expected_type}', got {type(val).__name__}.")
                continue
            val = coerced
            normalized[key] = val

        # Validate array item types & enums
        if isinstance(val, list) and isinstance(prop_schema.get("items"), dict):
            item_schema = prop_schema["items"]
            item_type = item_schema.get("type")
            item_enum = item_schema.get("enum")
            clean_items: List[Any] = []
            for elem in val:
                if item_type:
                    ok_i, elem = _coerce_value_for_json_type(elem, item_type)
                    if not ok_i:
                        errors.append(f"Item in '{key}' expected type '{item_type}'.")
                        continue
                if isinstance(item_enum, list) and elem not in item_enum:
                    continue
                clean_items.append(elem)
            normalized[key] = clean_items

        # Validate scalar enum
        enum_vals = prop_schema.get("enum")
        if isinstance(enum_vals, list) and not isinstance(val, list):
            if val not in enum_vals:
                low_map = {str(e).lower(): e for e in enum_vals}
                if str(val).lower() in low_map:
                    normalized[key] = low_map[str(val).lower()]
                else:
                    errors.append(f"Parameter '{key}' value '{val}' not in allowed enum {enum_vals}.")

    for req_key in required:
        val = normalized.get(req_key)
        if val is None or (isinstance(val, str) and not val.strip()) or (isinstance(val, list) and not val):
            errors.append(f"Missing required parameter '{req_key}'.")

    return SchemaValidationResult(ok=(len(errors) == 0), normalized_args=normalized, errors=errors)


# ---------------------------------------------------------------------------
# 2. Session State Management (Bounded LRU + Disk SQLite Sync)
# ---------------------------------------------------------------------------

DraftFlowStatus = Literal["idle", "drafted", "held", "recalled", "awaiting_recipient", "sent"]


@dataclass
class SessionToolState:
    """Structured per-session state holding output metadata (Draft IDs, approvals, tool history)."""

    session_id: str
    active_draft_id: Optional[int] = None
    draft_flow_status: DraftFlowStatus = "idle"
    draft_flow_expires_at: float = 0.0
    drafts_by_id: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    pending_approval_id: Optional[str] = None
    pending_command: Optional[str] = None
    last_command: Optional[str] = None
    last_tool_execution: Optional[Dict[str, Any]] = None
    tool_history: List[Dict[str, Any]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)

    def is_draft_flow_active(self) -> bool:
        return (
            self.active_draft_id is not None
            and self.draft_flow_status in ("drafted", "recalled", "awaiting_recipient")
            and time.time() <= self.draft_flow_expires_at
        )

    def to_summary_dict(self) -> Dict[str, Any]:
        active_meta = self.drafts_by_id.get(self.active_draft_id) if self.active_draft_id is not None else None
        return {
            "session_id": self.session_id,
            "active_draft_id": self.active_draft_id,
            "draft_flow_status": self.draft_flow_status,
            "draft_flow_active": self.is_draft_flow_active(),
            "active_draft_subject": (active_meta or {}).get("subject") if isinstance(active_meta, dict) else None,
            "cached_draft_ids": sorted(self.drafts_by_id.keys()),
            "pending_approval_id": self.pending_approval_id,
            "last_command": self.last_command,
            "last_tool_execution": self.last_tool_execution,
            "tool_history_len": len(self.tool_history),
        }


class SessionStateManager:
    """Thread-safe LRU session state manager storing tool output metadata & resolving saved drafts."""

    def __init__(
        self,
        dual_memory: DualMemoryManager,
        *,
        max_sessions: int = 128,
        draft_flow_ttl_seconds: float = 600.0,
        max_tool_history: int = 12,
    ) -> None:
        self.dual_memory = dual_memory
        self.max_sessions = max(8, int(max_sessions))
        self.draft_flow_ttl_seconds = float(draft_flow_ttl_seconds)
        self.max_tool_history = max(4, int(max_tool_history))
        self._lock = threading.RLock()
        self._sessions: "OrderedDict[str, SessionToolState]" = OrderedDict()

    def get_state(self, session_id: str) -> SessionToolState:
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            st = self._sessions.get(sid)
            if st is None:
                st = SessionToolState(session_id=sid)
                self._sessions[sid] = st
                while len(self._sessions) > self.max_sessions:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(sid)
            return st

    def record_draft(
        self,
        session_id: str,
        draft: SavedEmailDraft,
        *,
        status: DraftFlowStatus = "drafted",
    ) -> SessionToolState:
        """Store persisted draft metadata (including `draft_id`) in session state."""
        with self._lock:
            st = self.get_state(session_id)
            st.active_draft_id = draft.draft_id
            st.draft_flow_status = status
            st.draft_flow_expires_at = (
                time.time() + self.draft_flow_ttl_seconds
                if status in ("drafted", "recalled", "awaiting_recipient")
                else 0.0
            )
            st.drafts_by_id[draft.draft_id] = {
                **draft.to_dict(),
                "status": status,
            }
            if len(st.drafts_by_id) > 10:
                oldest_id = min(st.drafts_by_id.keys())
                if oldest_id != draft.draft_id:
                    st.drafts_by_id.pop(oldest_id, None)
            st.updated_at = time.time()
            return st

    def mark_draft_held(self, session_id: str, draft_id: Optional[int] = None) -> SessionToolState:
        with self._lock:
            st = self.get_state(session_id)
            target_id = draft_id if draft_id is not None else st.active_draft_id
            if target_id is not None:
                st.active_draft_id = target_id
                if target_id in st.drafts_by_id:
                    st.drafts_by_id[target_id]["status"] = "held"
            st.draft_flow_status = "held"
            st.draft_flow_expires_at = 0.0
            st.updated_at = time.time()
            return st

    def mark_draft_sent(
        self,
        session_id: str,
        draft_id: int,
        *,
        to_addr: str = "",
        cc_addr: str = "",
        bcc_addr: str = "",
    ) -> SessionToolState:
        self.dual_memory.episodic.mark_email_draft_sent(
            draft_id,
            to_addr=to_addr,
            cc_addr=cc_addr,
            bcc_addr=bcc_addr,
        )
        with self._lock:
            st = self.get_state(session_id)
            if draft_id in st.drafts_by_id:
                st.drafts_by_id[draft_id]["sent"] = True
                st.drafts_by_id[draft_id]["status"] = "sent"
                if to_addr:
                    st.drafts_by_id[draft_id]["to_addr"] = to_addr
            if st.active_draft_id == draft_id:
                st.draft_flow_status = "sent"
                st.draft_flow_expires_at = 0.0
            st.updated_at = time.time()
            return st

    def store_tool_output(
        self,
        session_id: str,
        *,
        tool_name: str,
        arguments: Dict[str, Any],
        output_metadata: Dict[str, Any],
        verification: Dict[str, Any],
        parsed_turn: Optional[Dict[str, Any]] = None,
    ) -> SessionToolState:
        """Persist tool execution metadata in session state for follow-up retrieval & verification."""
        with self._lock:
            st = self.get_state(session_id)
            entry: Dict[str, Any] = {
                "tool_name": tool_name,
                "arguments": dict(arguments),
                "output_metadata": dict(output_metadata),
                "verification": dict(verification),
                "timestamp": time.time(),
            }
            if parsed_turn is not None:
                entry["parsed_turn"] = dict(parsed_turn)
            st.last_tool_execution = entry
            st.tool_history.append(entry)
            if len(st.tool_history) > self.max_tool_history:
                st.tool_history = st.tool_history[-self.max_tool_history :]

            if tool_name == "request_command_execution":
                cmd = str(output_metadata.get("command") or "")
                if cmd:
                    st.last_command = cmd
                if output_metadata.get("status") == "pending":
                    st.pending_approval_id = str(output_metadata.get("approval_id") or "") or None
                    st.pending_command = cmd or None
                elif output_metadata.get("status") in ("executed", "rejected"):
                    st.pending_approval_id = None
                    st.pending_command = None
            st.updated_at = time.time()
            return st

    def has_any_unsent_draft(self, session_id: str) -> bool:
        st = self.get_state(session_id)
        if st.active_draft_id is not None and st.draft_flow_status != "sent":
            d = self.dual_memory.episodic.get_email_draft_by_id(st.active_draft_id)
            if d is not None and not d.sent:
                return True
        return self.dual_memory.episodic.get_latest_email_draft(session_id=session_id, include_sent=False) is not None

    def resolve_draft(
        self,
        session_id: str,
        *,
        draft_id: Optional[int] = None,
        query: str = "",
        history: Optional[List[Dict[str, str]]] = None,
        include_sent: bool = False,
        extract_subject_body_fn: Optional[Callable[[str], Tuple[str, str]]] = None,
        is_meta_stall_fn: Optional[Callable[[str, str], bool]] = None,
    ) -> Optional[SavedEmailDraft]:
        """Retrieve a saved draft from Session State / SQLite (with history/FAISS rescue fallback)."""
        sid = (session_id or "default").strip() or "default"
        st = self.get_state(sid)

        # 1. Explicit draft_id requested
        if draft_id is not None:
            by_id = self.dual_memory.episodic.get_email_draft_by_id(int(draft_id))
            if by_id is not None and (include_sent or not by_id.sent):
                return by_id

        # 2. If query has no specific topic tokens, return active_draft_id immediately
        generic_words = {
            "email", "mail", "draft", "drafted", "already", "send", "remember",
            "recall", "earlier", "before", "content", "read", "show", "please",
            "address", "gmail", "yahoo", "outlook", "dot", "com", "inbox", "official",
            "மெயில்", "இமெயில்", "டிராஃப்ட்", "ஏற்கனவே", "முன்னாடி", "ஞாபகம்", "அனுப்பிடு",
        }
        specific_tokens = [t for t in extract_content_tokens(query) if t not in generic_words]
        if not specific_tokens and st.active_draft_id is not None:
            active_draft = self.dual_memory.episodic.get_email_draft_by_id(st.active_draft_id)
            if active_draft is not None and (include_sent or not active_draft.sent):
                return active_draft

        # 3. Topic-scored SQLite lookup (strictly prioritizing active session_id)
        found = self.dual_memory.episodic.get_latest_email_draft(
            session_id=sid,
            query=query,
            include_sent=include_sent,
        )
        if found is not None:
            return found

        # 4. Rescue from active history or FAISS episodic memory if a pre-upgrade draft existed
        if extract_subject_body_fn is not None and is_meta_stall_fn is not None:
            if history:
                for msg in reversed(history[-12:]):
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        subj, body = extract_subject_body_fn(str(msg.get("content") or ""))
                        if subj and body and not is_meta_stall_fn(subj, body):
                            rescued = self.dual_memory.episodic.save_email_draft(
                                session_id=sid,
                                subject=subj,
                                body=body,
                                topic_hint=query,
                            )
                            self.record_draft(sid, rescued, status="recalled")
                            return rescued
            try:
                episodes = self.dual_memory.episodic.search(
                    query or "email draft Subject Body",
                    top_k=5,
                    min_similarity=0.08,
                )
                for ep in episodes:
                    subj, body = extract_subject_body_fn(ep.assistant_text)
                    if subj and body and not is_meta_stall_fn(subj, body):
                        rescued = self.dual_memory.episodic.save_email_draft(
                            session_id=sid,
                            subject=subj,
                            body=body,
                            topic_hint=ep.user_text,
                        )
                        self.record_draft(sid, rescued, status="recalled")
                        return rescued
            except Exception as exc:
                logger.debug("SessionStateManager episodic draft rescue skipped: %s", exc)
        return None

    def is_draft_flow_active_or_in_history(
        self,
        session_id: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> bool:
        st = self.get_state(session_id)
        if st.is_draft_flow_active():
            return True
        if history:
            for msg in reversed(history[-4:]):
                if not isinstance(msg, dict) or msg.get("role") != "assistant":
                    continue
                txt = str(msg.get("content") or "")
                if (
                    ("Subject:" in txt and "Body:" in txt)
                    or "To email address சொல்லுங்க" in txt
                    or "யாருக்கு அனுப்பணும்னு email address" in txt
                    or "இதை இப்போ அனுப்பணுமா" in txt
                ):
                    return True
                break
        return False

    def format_state_summary_for_llm(self, session_id: str) -> str:
        """Return a compact (~35-token) state anchor ONLY when the session has active draft/approval state."""
        st = self.get_state(session_id)
        parts: List[str] = []
        if st.active_draft_id is not None and st.draft_flow_status != "sent":
            draft = self.dual_memory.episodic.get_email_draft_by_id(st.active_draft_id)
            if draft is not None and not draft.sent:
                parts.append(
                    f'saved_draft_id={draft.draft_id} status={st.draft_flow_status} '
                    f'subject="{draft.subject[:80]}" to="{draft.to_addr}"'
                )
        if st.pending_approval_id and st.pending_command:
            parts.append(f'pending_approval_id={st.pending_approval_id} cmd="{st.pending_command[:60]}"')
        if not parts:
            return ""
        return "[SESSION_STATE: " + " | ".join(parts) + "]"

    def clear_session(self, session_id: str) -> None:
        sid = (session_id or "").strip()
        if not sid:
            return
        with self._lock:
            self._sessions.pop(sid, None)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "active_sessions": len(self._sessions),
                "max_sessions": self.max_sessions,
                "sessions": {sid: st.to_summary_dict() for sid, st in list(self._sessions.items())[-10:]},
            }


# ---------------------------------------------------------------------------
# 3. Self-Verification Engine (3-Way Alignment: Schema x Parsed Intent x State)
# ---------------------------------------------------------------------------

VerificationAction = Literal["proceed", "reroute", "clarify", "block"]


@dataclass
class VerificationResult:
    """Outcome of the Self-Verification Step before finalizing a tool call or draft."""

    passed: bool
    action: VerificationAction
    reason: str
    aligned_tool: str
    aligned_arguments: Dict[str, Any]
    schema_valid: bool = True
    intent_aligned: bool = True
    state_aligned: bool = True
    parsed_intent: str = ""
    checks_run: List[str] = field(default_factory=list)
    clarification_reply: str = ""
    resolved_draft_id: Optional[int] = None
    execution_mode_override: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "action": self.action,
            "reason": self.reason,
            "aligned_tool": self.aligned_tool,
            "schema_valid": self.schema_valid,
            "intent_aligned": self.intent_aligned,
            "state_aligned": self.state_aligned,
            "parsed_intent": self.parsed_intent,
            "checks_run": list(self.checks_run),
            "resolved_draft_id": self.resolved_draft_id,
            "execution_mode_override": self.execution_mode_override,
        }


class SelfVerificationEngine:
    """Verifies proposed actions & drafts against JSON Schema, parsed NLP intent, and retrieved session state."""

    def __init__(
        self,
        state_manager: SessionStateManager,
        intent_parser: IntentEntityParser,
        tools_registry: PersonaToolsRegistry,
        *,
        normalize_email_numbers_fn: Callable[[str], str],
        extract_subject_body_fn: Callable[[str], Tuple[str, str]],
        is_meta_stall_fn: Callable[[str, str], bool],
    ) -> None:
        self.state_manager = state_manager
        self.intent_parser = intent_parser
        self.tools_registry = tools_registry
        self._normalize_email_numbers = normalize_email_numbers_fn
        self._extract_subject_body = extract_subject_body_fn
        self._is_meta_stall = is_meta_stall_fn

    def verify_tool_call(
        self,
        *,
        tool_name: str,
        capability: Dict[str, Any],
        arguments: Dict[str, Any],
        user_text: str,
        session_id: str,
        persona: str,
        history: Optional[List[Dict[str, str]]] = None,
        parsed_turn: Optional[ParsedTurn] = None,
    ) -> VerificationResult:
        """Verify JSON Schema compliance, intent-to-action alignment, and state consistency BEFORE execution."""
        checks: List[str] = []
        args = dict(arguments)
        txt = (user_text or "").strip()
        st = self.state_manager.get_state(session_id)

        # Ensure we always have a pure NLP ParsedTurn to cross-check proposed action against user intent!
        if parsed_turn is None:
            parsed_turn = self.intent_parser.parse(
                txt,
                has_pending_approval=(
                    get_system_ops_manager().get_pending_approval(session_id) is not None
                    or get_n8n_approval_manager().get_pending(session_id) is not None
                ),
                has_active_draft=self.state_manager.is_draft_flow_active_or_in_history(session_id, history),
                has_saved_draft=self.state_manager.has_any_unsent_draft(session_id),
                history=history,
                automation_ctx=get_system_ops_manager().get_context(session_id),
            )
        p_intent = parsed_turn.intent
        checks.append("nlp_intent_cross_check")

        # Check A: JSON Schema validation
        params_schema = capability.get("parameters_schema")
        schema_res = validate_tool_arguments(params_schema, args)
        checks.append("json_schema_validation")
        args = schema_res.normalized_args

        handler = str(capability.get("handler") or "").strip().lower()
        channel = str(capability.get("channel") or "").strip().lower()
        action = str(capability.get("action") or "").strip().lower()

        # Check B: `draft_email` — Prevent duplicate drafts when parsed NLP intent is recall/read/hold!
        if handler == "local_email_draft" or tool_name == "draft_email":
            checks.append("duplicate_draft_guard")
            existing = self.state_manager.resolve_draft(
                session_id,
                draft_id=args.get("draft_id") if args.get("draft_id") is not None else st.active_draft_id,
                query=txt or str(args.get("topic") or ""),
                history=history,
                extract_subject_body_fn=self._extract_subject_body,
                is_meta_stall_fn=self._is_meta_stall,
            )

            # B1. Parsed intent is HOLD -> reroute to JSON Schema tool bound to `hold_email_draft`
            if p_intent == "hold_email_draft" and existing is not None:
                target_cap = self.tools_registry.resolve_tool_by_intent("hold_email_draft", persona=persona)
                target_name = target_cap["name"] if target_cap else "recall_email_draft"
                return VerificationResult(
                    passed=True,
                    action="reroute",
                    reason="Parsed intent is hold_email_draft; rerouted to prevent duplicate draft.",
                    aligned_tool=target_name,
                    aligned_arguments={"draft_id": existing.draft_id, "action": "hold", "query": txt},
                    schema_valid=True,
                    intent_aligned=False,
                    state_aligned=True,
                    parsed_intent=p_intent,
                    checks_run=checks,
                    resolved_draft_id=existing.draft_id,
                )

            # B2. Parsed intent is RECALL / READ -> reroute to JSON Schema tool bound to that intent!
            if p_intent in ("recall_email_draft", "read_email_draft"):
                target_cap = self.tools_registry.resolve_tool_by_intent(p_intent, persona=persona)
                target_name = target_cap["name"] if target_cap else "recall_email_draft"
                reroute_args: Dict[str, Any] = {
                    "query": txt,
                    "action": str(parsed_turn.entities.get("action") or "recall"),
                    "read_full_content": bool(parsed_turn.entities.get("read_full_content", p_intent == "read_email_draft")),
                }
                if existing is not None:
                    reroute_args["draft_id"] = existing.draft_id
                return VerificationResult(
                    passed=True,
                    action="reroute",
                    reason=f"Parsed intent is {p_intent}; rerouted to {target_name} to prevent duplicate draft.",
                    aligned_tool=target_name,
                    aligned_arguments=reroute_args,
                    schema_valid=True,
                    intent_aligned=False,
                    state_aligned=True,
                    parsed_intent=p_intent,
                    checks_run=checks,
                    resolved_draft_id=existing.draft_id if existing is not None else None,
                )

            # B3. Parsed intent is REVISE -> bind existing `draft_id` from Session State so SQLite updates in-place!
            if existing is not None and p_intent == "revise_email_draft" and not args.get("draft_id"):
                args["draft_id"] = existing.draft_id
                checks.append("in_place_revision_draft_id_bound")

            if not str(args.get("topic") or "").strip():
                args["topic"] = txt

            return VerificationResult(
                passed=True,
                action="proceed",
                reason="Verified draft_email aligns with user intent and session state.",
                aligned_tool="draft_email",
                aligned_arguments=args,
                schema_valid=True,
                intent_aligned=True,
                state_aligned=True,
                parsed_intent=p_intent,
                checks_run=checks,
                resolved_draft_id=args.get("draft_id"),
            )

        # Check C: `recall_email_draft` — Verify saved draft & align `read_full_content` with parsed intent
        if handler == "local_email_draft_recall" or tool_name == "recall_email_draft":
            checks.append("state_draft_resolution")
            query = str(args.get("query") or txt)
            act = str(args.get("action") or parsed_turn.entities.get("action") or "recall").strip().lower()
            if p_intent == "hold_email_draft":
                act = "hold"
            args["action"] = act
            args["query"] = query
            if "read_full_content" not in args or not args["read_full_content"]:
                args["read_full_content"] = bool(
                    parsed_turn.entities.get("read_full_content", p_intent == "read_email_draft")
                )

            resolved = self.state_manager.resolve_draft(
                session_id,
                draft_id=args.get("draft_id"),
                query=query,
                history=history,
                extract_subject_body_fn=self._extract_subject_body,
                is_meta_stall_fn=self._is_meta_stall,
            )
            if resolved is not None:
                args["draft_id"] = resolved.draft_id
                checks.append("saved_draft_topic_verified")

            return VerificationResult(
                passed=True,
                action="proceed",
                reason=(
                    f"Aligned recall action='{act}' with saved draft_id={resolved.draft_id}."
                    if resolved is not None
                    else f"No saved draft found for action='{act}'."
                ),
                aligned_tool="recall_email_draft",
                aligned_arguments=args,
                schema_valid=schema_res.ok,
                intent_aligned=True,
                state_aligned=(resolved is not None or act == "hold"),
                parsed_intent=p_intent,
                checks_run=checks,
                resolved_draft_id=resolved.draft_id if resolved is not None else None,
            )

        # Check D: `check_email` — Guard against misrouting recall/hold/draft intents into inbox check
        if channel == "email" and action in ("check", "list", "search", "read"):
            checks.append("check_vs_compose_intent_guard")
            if p_intent in ("recall_email_draft", "read_email_draft", "hold_email_draft"):
                target_cap = self.tools_registry.resolve_tool_by_intent(p_intent, persona=persona)
                target_name = target_cap["name"] if target_cap else "recall_email_draft"
                return VerificationResult(
                    passed=True,
                    action="reroute",
                    reason=f"Parsed intent is {p_intent}, not check_email; rerouting to {target_name}.",
                    aligned_tool=target_name,
                    aligned_arguments={
                        "query": txt,
                        "action": "hold" if p_intent == "hold_email_draft" else "recall",
                        "read_full_content": p_intent == "read_email_draft",
                    },
                    schema_valid=True,
                    intent_aligned=False,
                    state_aligned=True,
                    parsed_intent=p_intent,
                    checks_run=checks,
                )
            return VerificationResult(
                passed=schema_res.ok,
                action="proceed" if schema_res.ok else "clarify",
                reason="Verified read-only inbox check." if schema_res.ok else "; ".join(schema_res.errors),
                aligned_tool=tool_name,
                aligned_arguments=args,
                schema_valid=schema_res.ok,
                intent_aligned=True,
                state_aligned=True,
                parsed_intent=p_intent,
                checks_run=checks,
                clarification_reply="சாரிங்க, email check details தெளிவா இல்லை. மறுபடியும் சொல்லுங்க." if not schema_res.ok else "",
            )

        # Check E: `send_email` — Hydrate exact saved draft from Session State & verify non-hallucinated recipient
        if channel == "email" and action == "send":
            checks.append("send_email_state_and_recipient_verification")
            explicit_draft_id = args.get("draft_id")
            subj_clean = str(args.get("subject") or "").strip()
            body_clean = str(args.get("body") or args.get("message") or "").strip()

            saved_draft: Optional[SavedEmailDraft] = None
            if explicit_draft_id is not None:
                saved_draft = self.state_manager.resolve_draft(
                    session_id,
                    draft_id=explicit_draft_id,
                    query="",
                    history=history,
                    extract_subject_body_fn=self._extract_subject_body,
                    is_meta_stall_fn=self._is_meta_stall,
                )
            elif not subj_clean or not body_clean or st.active_draft_id is not None:
                candidate_draft = self.state_manager.resolve_draft(
                    session_id,
                    draft_id=st.active_draft_id,
                    query=subj_clean or "",
                    history=history,
                    extract_subject_body_fn=self._extract_subject_body,
                    is_meta_stall_fn=self._is_meta_stall,
                )
                if candidate_draft is not None:
                    if not subj_clean or not body_clean:
                        saved_draft = candidate_draft
                    elif candidate_draft.session_id == session_id:
                        c_toks = set(extract_content_tokens(candidate_draft.subject))
                        s_toks = set(extract_content_tokens(subj_clean))
                        if not c_toks or not s_toks or bool(c_toks & s_toks):
                            saved_draft = candidate_draft

            if saved_draft is not None:
                should_hydrate = (
                    explicit_draft_id is not None
                    and (not subj_clean or not body_clean or len(body_clean) < len(saved_draft.body))
                ) or (not subj_clean or not body_clean) or (
                    len(body_clean) < max(20, len(saved_draft.body) // 2)
                )
                if should_hydrate:
                    subj_clean = saved_draft.subject
                    body_clean = saved_draft.body
                    checks.append("hydrated_full_draft_from_state")
                args["draft_id"] = saved_draft.draft_id

            if not subj_clean or not body_clean:
                return VerificationResult(
                    passed=False,
                    action="clarify",
                    reason="Cannot send email without a drafted subject and body.",
                    aligned_tool=tool_name,
                    aligned_arguments=args,
                    schema_valid=False,
                    intent_aligned=True,
                    state_aligned=False,
                    parsed_intent=p_intent,
                    checks_run=checks,
                    clarification_reply="முதல்ல email-க்கான subject மற்றும் content draft பண்ணி confirm பண்ணிக்கலாமா? என்ன விஷயம் எழுதணும்னு சொல்லுங்க.",
                )

            raw_to = args.get("to") or args.get("recipient") or ""
            raw_cc = args.get("cc") or ""
            raw_bcc = args.get("bcc") or ""
            to_clean, to_invalid = normalize_spoken_email_addresses(raw_to)
            cc_clean, cc_invalid = normalize_spoken_email_addresses(raw_cc)
            bcc_clean, bcc_invalid = normalize_spoken_email_addresses(raw_bcc)

            if not to_clean and user_turns_contain_email_cue([txt]):
                u_to, u_cc, u_bcc, u_inv = extract_to_cc_bcc_entities(txt)
                if u_to:
                    to_clean = u_to
                    to_invalid = []
                    if not cc_clean and u_cc:
                        cc_clean = u_cc
                    if not bcc_clean and u_bcc:
                        bcc_clean = u_bcc
                elif u_inv and not to_invalid:
                    to_invalid = u_inv

            if not to_clean and saved_draft is not None and saved_draft.to_addr:
                s_to, _ = normalize_spoken_email_addresses(saved_draft.to_addr)
                if s_to and not is_placeholder_email_address(s_to.split(",")[0].strip()):
                    to_clean = s_to
                    checks.append("hydrated_recipient_from_saved_draft")

            if not to_clean:
                if saved_draft is not None:
                    self.state_manager.record_draft(session_id, saved_draft, status="awaiting_recipient")
                if to_invalid:
                    clarify = (
                        f"சாரிங்க, {', '.join(to_invalid)} சரியான email address மாதிரி தெரியல. "
                        "To email address-ஐ தெளிவா சொல்லுங்க, அப்படியே Cc இல்ல Bcc இருந்தாலும் சொல்லுங்க."
                    )
                else:
                    clarify = "இந்த email-ஐ யாருக்கு அனுப்பணும்? To email address சொல்லுங்க, அப்படியே Cc இல்ல Bcc-ல யாரையாவது add பண்ணணுமா?"
                return VerificationResult(
                    passed=False,
                    action="clarify",
                    reason="Missing or invalid recipient To address.",
                    aligned_tool=tool_name,
                    aligned_arguments=args,
                    schema_valid=False,
                    intent_aligned=True,
                    state_aligned=True,
                    parsed_intent=p_intent,
                    checks_run=checks,
                    clarification_reply=clarify,
                    resolved_draft_id=saved_draft.draft_id if saved_draft is not None else None,
                )

            if cc_invalid or bcc_invalid:
                bad = ", ".join([*cc_invalid, *bcc_invalid])
                return VerificationResult(
                    passed=False,
                    action="clarify",
                    reason=f"Invalid Cc/Bcc address: {bad}",
                    aligned_tool=tool_name,
                    aligned_arguments=args,
                    schema_valid=False,
                    intent_aligned=True,
                    state_aligned=True,
                    parsed_intent=p_intent,
                    checks_run=checks,
                    clarification_reply=f"சாரிங்க, Cc இல்ல Bcc-ல சொன்ன {bad} சரியான email address மாதிரி தெரியல. மறுபடியும் தெளிவா சொல்லுங்க.",
                    resolved_draft_id=saved_draft.draft_id if saved_draft is not None else None,
                )

            user_utterances: List[str] = [txt]
            if history:
                user_utterances.extend(
                    str(m.get("content") or "")
                    for m in history
                    if isinstance(m, dict) and m.get("role") == "user"
                )
            if saved_draft is not None and saved_draft.to_addr:
                user_utterances.append(saved_draft.to_addr)

            raw_user_blob_low = " ".join(user_utterances).lower()
            has_email_cue = user_turns_contain_email_cue(user_utterances)
            to_list = [addr.strip() for addr in to_clean.split(",") if addr.strip()]
            has_unrequested_placeholder = any(
                is_placeholder_email_address(addr) and addr.lower() not in raw_user_blob_low
                for addr in to_list
            )
            if not has_email_cue or has_unrequested_placeholder:
                if saved_draft is not None:
                    self.state_manager.record_draft(session_id, saved_draft, status="awaiting_recipient")
                return VerificationResult(
                    passed=False,
                    action="clarify",
                    reason=f"Blocked unverified/placeholder recipient '{to_clean}' (has_email_cue={has_email_cue}).",
                    aligned_tool=tool_name,
                    aligned_arguments=args,
                    schema_valid=True,
                    intent_aligned=False,
                    state_aligned=True,
                    parsed_intent=p_intent,
                    checks_run=checks,
                    clarification_reply="கண்டிப்பாங்க! இந்த email-ஐ யாருக்கு அனுப்பணும்? To email address சொல்லுங்க; Cc இல்ல Bcc தேவைப்பட்டா அதையும் சொல்லுங்க.",
                    resolved_draft_id=saved_draft.draft_id if saved_draft is not None else None,
                )

            if cc_clean:
                cc_clean = ", ".join(
                    a.strip()
                    for a in cc_clean.split(",")
                    if a.strip() and (not is_placeholder_email_address(a) or a.strip().lower() in raw_user_blob_low)
                )
            if bcc_clean:
                bcc_clean = ", ".join(
                    a.strip()
                    for a in bcc_clean.split(",")
                    if a.strip() and (not is_placeholder_email_address(a) or a.strip().lower() in raw_user_blob_low)
                )

            aligned_send = {
                **args,
                "to": to_clean,
                "cc": cc_clean,
                "bcc": bcc_clean,
                "subject": self._normalize_email_numbers(subj_clean),
                "body": self._normalize_email_numbers(body_clean),
            }
            checks.append("send_email_aligned_and_verified")
            return VerificationResult(
                passed=True,
                action="proceed",
                reason="Verified send_email recipient and full drafted Subject+Body align with user intent and state.",
                aligned_tool=tool_name,
                aligned_arguments=aligned_send,
                schema_valid=True,
                intent_aligned=True,
                state_aligned=True,
                parsed_intent=p_intent,
                checks_run=checks,
                resolved_draft_id=saved_draft.draft_id if saved_draft is not None else None,
            )

        # Check F: `request_command_execution` — Verify command & enforce read-only vs. write HITL boundary
        if handler == "local_command_approval" or tool_name == "request_command_execution":
            checks.append("command_permission_classification")
            cmd = str(args.get("command") or "").strip()
            if not cmd:
                return VerificationResult(
                    passed=False,
                    action="clarify",
                    reason="Proposed command was empty.",
                    aligned_tool=tool_name,
                    aligned_arguments=args,
                    schema_valid=False,
                    intent_aligned=True,
                    state_aligned=True,
                    parsed_intent=p_intent,
                    checks_run=checks,
                    clarification_reply=(
                        "எந்த exact command இல்ல folder இல்ல package-க்கு action பண்ணணும்னு "
                        "கொஞ்சம் தெளிவா சொல்லுங்க; write permission தேவைப்படுற எதையும் உங்க approval வாங்காம நான் run பண்ண மாட்டேன்."
                    ),
                )
            sys_ops = get_system_ops_manager()
            ctx = sys_ops.get_context(session_id)
            home_dir = ctx.home_dir or os.path.expanduser("~")
            cmd = re.sub(r"(?<=\s)~(?=/|\s|$)", home_dir, cmd)
            if re.match(r"^mkdir\s+(?!-p\b)", cmd):
                cmd = re.sub(r"^mkdir\s+", "mkdir -p ", cmd, count=1)
            args["command"] = cmd

            if is_readonly_shell_command(cmd):
                checks.append("verified_readonly_autonomous")
                return VerificationResult(
                    passed=True,
                    action="proceed",
                    reason="Verified provably read-only inspection command for autonomous execution.",
                    aligned_tool=tool_name,
                    aligned_arguments=args,
                    schema_valid=True,
                    intent_aligned=True,
                    state_aligned=True,
                    parsed_intent=p_intent,
                    checks_run=checks,
                    execution_mode_override=EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
                )

            checks.append("verified_write_requires_hitl_approval")
            return VerificationResult(
                passed=True,
                action="proceed",
                reason="Write/mutating/privileged command verified to require explicit HITL approval.",
                aligned_tool=tool_name,
                aligned_arguments=args,
                schema_valid=True,
                intent_aligned=True,
                state_aligned=True,
                parsed_intent=p_intent,
                checks_run=checks,
                execution_mode_override=EXECUTION_MODE_HUMAN_IN_THE_LOOP,
            )

        # Default: Schema check determines proceed vs clarify for any custom/n8n tool
        if not schema_res.ok:
            return VerificationResult(
                passed=False,
                action="clarify",
                reason="; ".join(schema_res.errors),
                aligned_tool=tool_name,
                aligned_arguments=args,
                schema_valid=False,
                intent_aligned=True,
                state_aligned=True,
                parsed_intent=p_intent,
                checks_run=checks,
                clarification_reply="சாரிங்க, இந்த action run பண்ண தேவையான details முழுசா கிடைக்கல. கொஞ்சம் தெளிவா சொல்லுங்க.",
            )
        return VerificationResult(
            passed=True,
            action="proceed",
            reason="Tool call passed JSON Schema, intent, and state verification.",
            aligned_tool=tool_name,
            aligned_arguments=args,
            schema_valid=True,
            intent_aligned=True,
            state_aligned=True,
            parsed_intent=p_intent,
            checks_run=checks,
        )

    def verify_generated_draft(
        self,
        *,
        subject: str,
        body: str,
        user_text: str,
        context_turns: Sequence[str],
    ) -> Tuple[bool, str]:
        """Post-generation Self-Verification: verify drafted Subject+Body align with user topic & are not stalled."""
        if self._is_meta_stall(subject, body):
            return False, "Draft was empty or contained a meta-stall phrase."
        joined_req = " ".join([*context_turns, user_text]).lower()
        draft_blob = f"{subject} {body}".lower()
        if any(k in joined_req for k in ("sick leave", "சிக் லீவ்", "சிக்லீவ்", "fever", "காய்ச்சல்")):
            if not any(k in draft_blob for k in ("sick", "unwell", "fever", "health", "medical", "leave", "காய்ச்சல்", "விடுப்பு")):
                return False, "Generated draft drifted away from user's sick leave intent."
        elif any(k in joined_req for k in ("planned leave", "leave", "லீவ்", "லீவு")):
            if not any(k in draft_blob for k in ("leave", "off", "vacation", "absence", "time off", "விடுப்பு")):
                return False, "Generated draft drifted away from user's leave request intent."
        return True, "Draft aligns with user intent."


# ---------------------------------------------------------------------------
# 4. Schema-Driven Intent-to-Function Dispatcher
# ---------------------------------------------------------------------------

@dataclass
class DispatchResult:
    """Unified structured result returned by `SchemaDrivenDispatcher`."""

    kind: str
    tool_name: str
    execution_mode: str
    reply_text: str
    spoken_text: str
    event_payload: Dict[str, Any]
    output_metadata: Dict[str, Any] = field(default_factory=dict)
    verification: Optional[VerificationResult] = None
    parsed_turn: Optional[ParsedTurn] = None
    approval_payload: Optional[Dict[str, Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_legacy_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "kind": self.kind,
            "tool_name": self.tool_name,
            "execution_mode": self.execution_mode,
            "reply_text": self.reply_text,
            "spoken_text": self.spoken_text,
            "event_payload": self.event_payload,
            "output_metadata": self.output_metadata,
            "verification": self.verification.to_dict() if self.verification is not None else None,
            "parsed_turn": self.parsed_turn.to_dict() if self.parsed_turn is not None else None,
        }
        if self.approval_payload is not None:
            out["approval_payload"] = self.approval_payload
        out.update(self.extra)
        return out


class SchemaDrivenDispatcher:
    """Maps NLP intents -> JSON Schema tools, manages Session State, and runs Self-Verification."""

    def __init__(
        self,
        *,
        llm_service: "LlamaCppLLMService",
        tools_registry: PersonaToolsRegistry,
        dual_memory: DualMemoryManager,
        intent_parser: Optional[IntentEntityParser] = None,
        normalize_email_numbers_fn: Callable[[str], str],
        extract_subject_body_fn: Callable[[str], Tuple[str, str]],
        is_meta_stall_fn: Callable[[str, str], bool],
    ) -> None:
        self.llm = llm_service
        self.tools_registry = tools_registry
        self.dual_memory = dual_memory
        self.intent_parser = intent_parser or IntentEntityParser()
        self.state_manager = SessionStateManager(dual_memory=dual_memory)
        self.verifier = SelfVerificationEngine(
            self.state_manager,
            self.intent_parser,
            tools_registry,
            normalize_email_numbers_fn=normalize_email_numbers_fn,
            extract_subject_body_fn=extract_subject_body_fn,
            is_meta_stall_fn=is_meta_stall_fn,
        )
        self._extract_subject_body = extract_subject_body_fn
        self._is_meta_stall = is_meta_stall_fn

        # Handler registry keyed strictly by `handler` from `tools_config.json`
        self._handlers: Dict[
            str,
            Callable[..., Coroutine[Any, Any, Optional[DispatchResult]]],
        ] = {
            "local_system_metrics": self._handle_system_metrics,
            "local_command_approval": self._handle_command_execution,
            "local_email_draft": self._handle_draft_email,
            "local_email_draft_recall": self._handle_recall_email_draft,
            "n8n_webhook": self._handle_n8n_webhook,
        }

    def get_capabilities_schema(self, persona: Optional[str] = None) -> List[Dict[str, Any]]:
        """Expose all permitted JSON Schema tool capabilities (including intent bindings)."""
        return self.tools_registry.list_tool_capabilities(persona=persona)

    def parse_turn(
        self,
        user_text: str,
        *,
        session_id: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> ParsedTurn:
        """Run the pure NLP Intent & Entity Parser (zero side effects or execution)."""
        sid = (session_id or "default").strip() or "default"
        has_pending = (
            get_system_ops_manager().get_pending_approval(sid) is not None
            or get_n8n_approval_manager().get_pending(sid) is not None
        )
        return self.intent_parser.parse(
            user_text,
            has_pending_approval=has_pending,
            has_active_draft=self.state_manager.is_draft_flow_active_or_in_history(sid, history),
            has_saved_draft=self.state_manager.has_any_unsent_draft(sid),
            history=history,
            automation_ctx=get_system_ops_manager().get_context(sid),
        )

    def _map_entities_and_state_to_arguments(
        self,
        parsed: ParsedTurn,
        capability: Dict[str, Any],
        *,
        session_id: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Project extracted NLP entities + Session State metadata onto the tool's JSON Schema parameters."""
        params_schema = capability.get("parameters_schema") or {}
        allowed_props = set((params_schema.get("properties") or {}).keys())
        args: Dict[str, Any] = {
            k: v
            for k, v in parsed.entities.items()
            if (not allowed_props or k in allowed_props) and v is not None
        }

        st = self.state_manager.get_state(session_id)
        reads = set((capability.get("state_keys") or {}).get("reads") or [])

        # Retrieve `active_draft_id` from Session State when the capability reads draft state
        if "active_draft_id" in reads and "draft_id" in allowed_props and "draft_id" not in args:
            if parsed.intent in ("hold_email_draft", "read_email_draft", "revise_email_draft", "provide_email_recipient", "confirm_send_email"):
                if st.active_draft_id is not None:
                    args["draft_id"] = st.active_draft_id

        # For recipient / send follow-ups, hydrate exact active draft metadata (never pass email address as topic query!)
        if parsed.intent in ("provide_email_recipient", "confirm_send_email"):
            draft = self.state_manager.resolve_draft(
                session_id,
                draft_id=args.get("draft_id") if args.get("draft_id") is not None else st.active_draft_id,
                query="",
                history=history,
                extract_subject_body_fn=self._extract_subject_body,
                is_meta_stall_fn=self._is_meta_stall,
            )
            if draft is not None:
                args["draft_id"] = draft.draft_id
                args.setdefault("subject", draft.subject)
                args.setdefault("body", draft.body)
                if parsed.intent == "confirm_send_email" and not args.get("to") and draft.to_addr:
                    args["to"] = draft.to_addr

        return args

    async def dispatch_turn_preflight(
        self,
        user_text: str,
        *,
        session_id: str,
        history: Optional[List[Dict[str, str]]] = None,
        persona: Optional[str] = None,
        has_screen: bool = True,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> Optional[DispatchResult]:
        """Schema-Driven Intent Dispatcher:
        1. Parse intent & entities via pure NLP (`IntentEntityParser`).
        2. Map `parsed.intent` -> JSON Schema capability via `tools_config.json`.
        3. Project entities + retrieved Session State onto tool schema parameters.
        4. Run Self-Verification -> execute handler -> store output metadata in state.
        """
        txt = (user_text or "").strip()
        if not txt:
            return None
        sid = (session_id or "default").strip() or "default"
        active_persona = self.tools_registry.get_active_persona(persona)

        # Step 1: Pure NLP intent parsing & entity extraction (zero execution!)
        parsed = self.parse_turn(txt, session_id=sid, history=history)
        if parsed.intent == "general_chat":
            return None

        # Step 2: Pending HITL approval response (`approve` / `reject` / `repeat`)
        if parsed.intent == "approval_response":
            return await self._handle_pending_hitl(
                txt,
                session_id=sid,
                persona=active_persona,
                has_screen=has_screen,
                parsed_turn=parsed,
            )

        # Step 3: Resolve matching JSON Schema capability strictly by `intents` binding in `tools_config.json`
        capability = self.tools_registry.resolve_tool_by_intent(parsed.intent, persona=active_persona)
        if capability is None:
            logger.debug("No permitted JSON Schema capability bound to intent '%s' in persona '%s'", parsed.intent, active_persona)
            return None

        # Step 4: Map parsed entities + retrieved Session State onto JSON Schema parameters
        mapped_args = self._map_entities_and_state_to_arguments(
            parsed,
            capability,
            session_id=sid,
            history=history,
        )

        # Step 5: Self-Verify + Dispatch + Store output metadata in state
        return await self.dispatch_tool_call(
            capability["name"],
            mapped_args,
            user_text=txt,
            session_id=sid,
            history=history,
            persona=active_persona,
            has_screen=has_screen,
            cancel_event=cancel_event,
            parsed_turn=parsed,
        )

    async def dispatch_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        *,
        user_text: str,
        session_id: str,
        history: Optional[List[Dict[str, str]]] = None,
        persona: Optional[str] = None,
        has_screen: bool = True,
        cancel_event: Optional[asyncio.Event] = None,
        parsed_turn: Optional[ParsedTurn] = None,
    ) -> Optional[DispatchResult]:
        """Execute a permitted tool through: Schema Lookup -> Self-Verification -> Handler -> State Capture."""
        active_persona = self.tools_registry.get_active_persona(persona)
        sid = (session_id or "default").strip() or "default"

        capability = self.tools_registry.get_tool_capability_metadata(tool_name, persona=active_persona)
        if capability is None:
            logger.warning("SchemaDrivenDispatcher blocked unauthorized/unknown tool '%s' for persona '%s'", tool_name, active_persona)
            return None

        effective_parsed = parsed_turn or self.parse_turn(user_text, session_id=sid, history=history)

        # Step 1: Self-Verification BEFORE execution (JSON Schema x Parsed Intent x Session State)
        verification = self.verifier.verify_tool_call(
            tool_name=tool_name,
            capability=capability,
            arguments=arguments if isinstance(arguments, dict) else {},
            user_text=user_text,
            session_id=sid,
            persona=active_persona,
            history=history,
            parsed_turn=effective_parsed,
        )
        logger.info(
            "SelfVerification [intent=%s | %s -> %s] action=%s passed=%s schema=%s intent_ok=%s state_ok=%s reason=%s",
            effective_parsed.intent,
            tool_name,
            verification.aligned_tool,
            verification.action,
            verification.passed,
            verification.schema_valid,
            verification.intent_aligned,
            verification.state_aligned,
            verification.reason,
        )

        # Step 2: Handle reroute (e.g. duplicate draft attempt -> `recall_email_draft`)
        if verification.action == "reroute" and verification.aligned_tool != tool_name:
            rerouted_cap = self.tools_registry.get_tool_capability_metadata(
                verification.aligned_tool,
                persona=active_persona,
            )
            if rerouted_cap is not None:
                tool_name = verification.aligned_tool
                capability = rerouted_cap
                verification = self.verifier.verify_tool_call(
                    tool_name=tool_name,
                    capability=capability,
                    arguments=verification.aligned_arguments,
                    user_text=user_text,
                    session_id=sid,
                    persona=active_persona,
                    history=history,
                    parsed_turn=effective_parsed,
                )

        # Step 3: Handle clarify / block without executing any side effect
        if verification.action in ("clarify", "block"):
            clarify = verification.clarification_reply or "சாரிங்க, இந்த action-க்கு இன்னும் கொஞ்சம் தெளிவான தகவல் வேணும்."
            res = DispatchResult(
                kind="command_clarification",
                tool_name=tool_name,
                execution_mode=EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                reply_text=clarify,
                spoken_text=clarify,
                event_payload={
                    "execution_mode": "verification",
                    "status": "needs_clarification",
                    "reason": verification.reason,
                    "draft_id": verification.resolved_draft_id,
                },
                output_metadata={"status": "clarify", "draft_id": verification.resolved_draft_id},
                verification=verification,
                parsed_turn=effective_parsed,
            )
            self.state_manager.store_tool_output(
                sid,
                tool_name=tool_name,
                arguments=verification.aligned_arguments,
                output_metadata=res.output_metadata,
                verification=verification.to_dict(),
                parsed_turn=effective_parsed.to_dict(),
            )
            return res

        # Step 4: Execute the matching JSON Schema capability handler
        handler_key = str(capability.get("handler") or "").strip().lower()
        handler_fn = self._handlers.get(handler_key)
        if handler_fn is None:
            logger.warning("No registered handler '%s' for tool '%s'", handler_key, tool_name)
            return None

        result = await handler_fn(
            tool_name=tool_name,
            capability=capability,
            arguments=verification.aligned_arguments,
            verification=verification,
            parsed_turn=effective_parsed,
            user_text=user_text,
            session_id=sid,
            history=history,
            persona=active_persona,
            has_screen=has_screen,
            cancel_event=cancel_event,
        )
        if result is not None:
            result.parsed_turn = effective_parsed
            self.state_manager.store_tool_output(
                sid,
                tool_name=result.tool_name,
                arguments=verification.aligned_arguments,
                output_metadata=result.output_metadata,
                verification=(result.verification or verification).to_dict(),
                parsed_turn=effective_parsed.to_dict(),
            )
        return result

    # -----------------------------------------------------------------------
    # Capability Handlers
    # -----------------------------------------------------------------------

    async def _handle_pending_hitl(
        self,
        user_text: str,
        *,
        session_id: str,
        persona: str,
        has_screen: bool,
        parsed_turn: Optional[ParsedTurn] = None,
    ) -> Optional[DispatchResult]:
        sys_ops = get_system_ops_manager()
        pending = sys_ops.get_pending_approval(session_id)
        if pending is not None:
            decision = (
                str((parsed_turn.entities or {}).get("decision") or "")
                if parsed_turn is not None
                else classify_approval_response(user_text)
            )
            if decision not in ("approve", "reject", "repeat"):
                decision = classify_approval_response(user_text)
            ver = VerificationResult(
                passed=True,
                action="proceed",
                reason=f"Pending HITL approval classified as '{decision}'.",
                aligned_tool="request_command_execution",
                aligned_arguments={"approval_id": pending.approval_id, "decision": decision},
                parsed_intent="approval_response",
                checks_run=["hitl_approval_classification"],
            )
            if decision == "approve":
                exec_res = await sys_ops.execute_approved_command(session_id, approval_id=pending.approval_id)
                out_meta = {
                    "approval_id": pending.approval_id,
                    "command": pending.command,
                    "exit_code": exec_res.exit_code,
                    "status": "executed" if exec_res.ok else "failed",
                }
                self.state_manager.store_tool_output(
                    session_id,
                    tool_name="request_command_execution",
                    arguments={"command": pending.command, "decision": "approve"},
                    output_metadata=out_meta,
                    verification=ver.to_dict(),
                    parsed_turn=parsed_turn.to_dict() if parsed_turn else None,
                )
                return DispatchResult(
                    kind="command_executed",
                    tool_name="request_command_execution",
                    execution_mode=EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    reply_text=exec_res.display_summary or exec_res.spoken_summary,
                    spoken_text=exec_res.spoken_summary,
                    event_payload=exec_res.to_event_dict(),
                    output_metadata=out_meta,
                    verification=ver,
                    parsed_turn=parsed_turn,
                    approval_payload={
                        **pending.to_event_dict(),
                        "status": "executed" if exec_res.ok else "failed",
                        "exit_code": exec_res.exit_code,
                        "stdout": exec_res.stdout,
                        "stderr": exec_res.stderr,
                    },
                    extra={"execution_result": exec_res},
                )
            if decision == "reject":
                rejected = sys_ops.reject_pending_command(session_id, approval_id=pending.approval_id)
                cmd_label = rejected.command if rejected else pending.command
                out_meta = {"approval_id": pending.approval_id, "command": cmd_label, "status": "rejected"}
                self.state_manager.store_tool_output(
                    session_id,
                    tool_name="request_command_execution",
                    arguments={"command": cmd_label, "decision": "reject"},
                    output_metadata=out_meta,
                    verification=ver.to_dict(),
                    parsed_turn=parsed_turn.to_dict() if parsed_turn else None,
                )
                return DispatchResult(
                    kind="command_rejected",
                    tool_name="request_command_execution",
                    execution_mode=EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    reply_text=f"சரிங்க, `{cmd_label}` command-ஐ cancel பண்ணிட்டேன். எதுவும் execute ஆகல.",
                    spoken_text="சரிங்க, அந்த command-ஐ cancel பண்ணிட்டேன். எதுவும் execute ஆகல.",
                    event_payload={
                        **(rejected.to_event_dict() if rejected else pending.to_event_dict()),
                        "status": "rejected",
                    },
                    output_metadata=out_meta,
                    verification=ver,
                    parsed_turn=parsed_turn,
                )
            if decision == "repeat":
                return DispatchResult(
                    kind="command_approval_request",
                    tool_name="request_command_execution",
                    execution_mode=EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    reply_text=format_approval_request_message(pending),
                    spoken_text=format_approval_spoken_message(pending, has_screen=has_screen),
                    event_payload=pending.to_event_dict(),
                    output_metadata={"approval_id": pending.approval_id, "command": pending.command, "status": "pending"},
                    verification=ver,
                    parsed_turn=parsed_turn,
                    extra={"pending_approval": pending},
                )

        wh_mgr = get_n8n_approval_manager()
        pending_wh = wh_mgr.get_pending(session_id)
        if pending_wh is not None:
            decision = classify_approval_response(user_text)
            wh_tool = str(pending_wh.webhook.get("tool_name") or "n8n_webhook")
            ver = VerificationResult(
                passed=True,
                action="proceed",
                reason=f"Pending n8n webhook approval classified as '{decision}'.",
                aligned_tool=wh_tool,
                aligned_arguments={"approval_id": pending_wh.approval_id, "decision": decision},
                parsed_intent="approval_response",
                checks_run=["hitl_webhook_approval_classification"],
            )
            if decision == "approve":
                consumed = wh_mgr.consume(session_id, approval_id=pending_wh.approval_id)
                if consumed is not None:
                    wh_res = await execute_n8n_webhook(
                        consumed.webhook,
                        user_text=consumed.user_text,
                        params=consumed.params,
                        session_id=session_id,
                        persona=persona,
                    )
                    return DispatchResult(
                        kind="n8n_webhook_result",
                        tool_name=wh_tool,
                        execution_mode=EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                        reply_text=wh_res.display_text,
                        spoken_text=wh_res.spoken_text,
                        event_payload=wh_res.to_event_dict(),
                        output_metadata={"ok": wh_res.ok, "status": wh_res.status, "approval_id": consumed.approval_id},
                        verification=ver,
                        parsed_turn=parsed_turn,
                        approval_payload={
                            **consumed.to_event_dict(),
                            "status": "executed" if wh_res.ok else "failed",
                        },
                    )
            elif decision == "reject":
                rej_wh = wh_mgr.reject(session_id, approval_id=pending_wh.approval_id)
                lbl = str((rej_wh or pending_wh).webhook.get("display_name") or "n8n action")
                return DispatchResult(
                    kind="command_rejected",
                    tool_name=wh_tool,
                    execution_mode=EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    reply_text=f"சரிங்க, {lbl} cancel பண்ணிட்டேன். எதுவும் send ஆகல.",
                    spoken_text=f"சரிங்க, {lbl} cancel பண்ணிட்டேன். எதுவும் send ஆகல.",
                    event_payload={
                        **(rej_wh.to_event_dict() if rej_wh else pending_wh.to_event_dict()),
                        "status": "rejected",
                    },
                    output_metadata={"status": "rejected", "approval_id": pending_wh.approval_id},
                    verification=ver,
                    parsed_turn=parsed_turn,
                )
        return None

    async def _handle_system_metrics(
        self,
        *,
        tool_name: str,
        capability: Dict[str, Any],
        arguments: Dict[str, Any],
        verification: VerificationResult,
        parsed_turn: ParsedTurn,
        user_text: str,
        session_id: str,
        history: Optional[List[Dict[str, str]]],
        persona: str,
        has_screen: bool,
        cancel_event: Optional[asyncio.Event],
    ) -> DispatchResult:
        raw_metrics = arguments.get("metrics")
        if isinstance(raw_metrics, str):
            req_keys = [m.strip() for m in raw_metrics.split(",") if m.strip()]
        elif isinstance(raw_metrics, list):
            req_keys = [str(m).strip() for m in raw_metrics if str(m).strip()]
        else:
            req_keys = ["all"]
        disk_path = str(arguments.get("path") or "/").strip() or "/"
        res = await asyncio.to_thread(fetch_system_metrics, req_keys, path=disk_path)
        return DispatchResult(
            kind="system_metrics",
            tool_name=tool_name,
            execution_mode=EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
            reply_text=res.spoken_summary,
            spoken_text=res.spoken_summary,
            event_payload=res.to_event_dict(),
            output_metadata={"requested_metrics": list(res.requested_metrics), "ok": res.ok},
            verification=verification,
            extra={"metrics_result": res},
        )

    async def _handle_command_execution(
        self,
        *,
        tool_name: str,
        capability: Dict[str, Any],
        arguments: Dict[str, Any],
        verification: VerificationResult,
        parsed_turn: ParsedTurn,
        user_text: str,
        session_id: str,
        history: Optional[List[Dict[str, str]]],
        persona: str,
        has_screen: bool,
        cancel_event: Optional[asyncio.Event],
    ) -> DispatchResult:
        sys_ops = get_system_ops_manager()
        cmd = str(arguments.get("command") or "").strip()
        summary = str(arguments.get("action_summary") or f"Execute {cmd}").strip()
        raw_cat = str(arguments.get("category") or "system_command").strip().lower()
        category: CommandCategory = (
            raw_cat  # type: ignore[assignment]
            if raw_cat in ("system_command", "directory_operation", "package_installation")
            else "system_command"
        )

        if verification.execution_mode_override == EXECUTION_MODE_AUTONOMOUS_READ_ONLY and is_readonly_shell_command(cmd):
            exec_res = await sys_ops.execute_readonly_command(
                session_id,
                command=cmd,
                action_summary=summary,
                category=category,
            )
            return DispatchResult(
                kind="command_executed",
                tool_name=tool_name,
                execution_mode=EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
                reply_text=exec_res.display_summary or exec_res.spoken_summary,
                spoken_text=exec_res.spoken_summary,
                event_payload=exec_res.to_event_dict(),
                output_metadata={
                    "command": cmd,
                    "execution_mode": EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
                    "approval_id": exec_res.approval_id,
                    "exit_code": exec_res.exit_code,
                    "status": "executed" if exec_res.ok else "failed",
                },
                verification=verification,
                extra={"execution_result": exec_res},
            )

        staged = sys_ops.stage_command_approval(
            session_id,
            command=cmd,
            action_summary=summary,
            category=category,
        )
        return DispatchResult(
            kind="command_approval_request",
            tool_name=tool_name,
            execution_mode=EXECUTION_MODE_HUMAN_IN_THE_LOOP,
            reply_text=format_approval_request_message(staged),
            spoken_text=format_approval_spoken_message(staged, has_screen=has_screen),
            event_payload=staged.to_event_dict(),
            output_metadata={
                "command": staged.command,
                "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                "approval_id": staged.approval_id,
                "status": "pending",
            },
            verification=verification,
            extra={"pending_approval": staged},
        )

    async def _handle_draft_email(
        self,
        *,
        tool_name: str,
        capability: Dict[str, Any],
        arguments: Dict[str, Any],
        verification: VerificationResult,
        parsed_turn: ParsedTurn,
        user_text: str,
        session_id: str,
        history: Optional[List[Dict[str, str]]],
        persona: str,
        has_screen: bool,
        cancel_event: Optional[asyncio.Event],
    ) -> DispatchResult:
        topic_text = str(arguments.get("topic") or user_text).strip() or user_text
        existing_draft_id = arguments.get("draft_id")
        gen = await self.llm.generate_email_draft(
            topic_text,
            history=history,
            cancel_event=cancel_event,
            session_id=session_id,
            existing_draft_id=int(existing_draft_id) if existing_draft_id is not None else None,
        )
        st = self.state_manager.get_state(session_id)
        saved_id = st.active_draft_id
        draft_meta = st.drafts_by_id.get(saved_id) if saved_id is not None else None
        subj = str((draft_meta or {}).get("subject") or "")
        body = str((draft_meta or {}).get("body") or "")
        to_addr = str((draft_meta or {}).get("to_addr") or "")

        if subj and body:
            ok_draft, draft_reason = self.verifier.verify_generated_draft(
                subject=subj,
                body=body,
                user_text=user_text,
                context_turns=[topic_text],
            )
            verification.checks_run.append("post_generation_draft_alignment")
            verification.resolved_draft_id = saved_id
            if not ok_draft:
                verification.reason = f"{verification.reason} | post-check: {draft_reason}"

        return DispatchResult(
            kind="email_draft_created",
            tool_name=tool_name,
            execution_mode=EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
            reply_text=gen.text,
            spoken_text=gen.text,
            event_payload={
                "status": "drafted",
                "draft_id": saved_id,
                "subject": subj,
                "body": body,
                "to_addr": to_addr,
                "email_draft_mode": True,
                "llm_first_token_ms": gen.first_token_ms,
                "llm_completion_ms": gen.completion_ms,
            },
            output_metadata={
                "draft_id": saved_id,
                "subject": subj,
                "body": body,
                "to_addr": to_addr,
                "status": "drafted",
            },
            verification=verification,
            extra={"generation_result": gen},
        )

    async def _handle_recall_email_draft(
        self,
        *,
        tool_name: str,
        capability: Dict[str, Any],
        arguments: Dict[str, Any],
        verification: VerificationResult,
        parsed_turn: ParsedTurn,
        user_text: str,
        session_id: str,
        history: Optional[List[Dict[str, str]]],
        persona: str,
        has_screen: bool,
        cancel_event: Optional[asyncio.Event],
    ) -> DispatchResult:
        act = str(arguments.get("action") or "recall").strip().lower()
        query = str(arguments.get("query") or user_text)
        draft = self.state_manager.resolve_draft(
            session_id,
            draft_id=arguments.get("draft_id"),
            query=query,
            history=history,
            extract_subject_body_fn=self._extract_subject_body,
            is_meta_stall_fn=self._is_meta_stall,
        )

        if act == "hold":
            self.state_manager.mark_draft_held(session_id, draft_id=draft.draft_id if draft else None)
            msg = "சரிங்க, அந்த email draft-ஐ பத்திரமா வச்சிருக்கேன். நீங்க எப்ப அனுப்பச் சொன்னாலும் உடனே எடுத்து அனுப்பிடுறேன்!"
            return DispatchResult(
                kind="saved_email_draft_held",
                tool_name=tool_name,
                execution_mode=EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
                reply_text=msg,
                spoken_text=msg,
                event_payload={"status": "held", "draft_id": draft.draft_id if draft else None},
                output_metadata={"found": draft is not None, "draft_id": draft.draft_id if draft else None, "status": "held"},
                verification=verification,
            )

        if draft is None:
            msg = "சாரிங்க, என்கிட்ட சேவ் ஆன பழைய email draft எதுவும் இப்போ இல்லை. புதுசா draft பண்ணி தரட்டுமா?"
            return DispatchResult(
                kind="saved_email_draft_missing",
                tool_name=tool_name,
                execution_mode=EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
                reply_text=msg,
                spoken_text=msg,
                event_payload={"status": "not_found", "found": False},
                output_metadata={"found": False, "draft_id": None, "status": "not_found"},
                verification=verification,
            )

        if act == "send" and user_turns_contain_email_cue([user_text]):
            to_c, cc_c, bcc_c, _ = extract_to_cc_bcc_entities(user_text)
            if to_c and not is_placeholder_email_address(to_c.split(",")[0].strip()):
                chained = await self.dispatch_tool_call(
                    "send_email",
                    {
                        "draft_id": draft.draft_id,
                        "to": to_c,
                        "cc": cc_c,
                        "bcc": bcc_c,
                        "subject": draft.subject,
                        "body": draft.body,
                    },
                    user_text=user_text,
                    session_id=session_id,
                    history=history,
                    persona=persona,
                    has_screen=has_screen,
                    cancel_event=cancel_event,
                    parsed_turn=parsed_turn,
                )
                if chained is not None:
                    return chained

        self.state_manager.record_draft(session_id, draft, status="recalled")
        read_full = bool(arguments.get("read_full_content", False))

        if act == "send":
            if draft.to_addr and not is_placeholder_email_address(draft.to_addr):
                tail = f"இதை இப்போ {draft.to_addr}-க்கு அனுப்பிடட்டுமா?"
            else:
                tail = "இதை யாருக்கு அனுப்பணும்னு To email address சொல்லுங்க; Cc இல்ல Bcc தேவைப்பட்டா அதையும் சொல்லுங்க."
        else:
            if draft.to_addr and not is_placeholder_email_address(draft.to_addr):
                tail = f"இதை இப்போ {draft.to_addr}-க்கு அனுப்பிடட்டுமா?"
            else:
                tail = "இதை இப்போ அனுப்பணுமா? அனுப்பணும்னா யாருக்கு அனுப்பணும்னு email address சொல்லுங்க."

        reply = f"ஆமாங்க, நீங்க முன்னாடி draft பண்ண email என்கிட்ட பத்திரமா இருக்கு!\n\nSubject: {draft.subject}\nBody:\n{draft.body}\n\n{tail}"
        if read_full:
            spoken = f"சரிங்க, அந்த draft-ஓட முழு content படிக்கிறேன். Subject: {draft.subject}. {draft.body} {tail}"
        else:
            spoken = (
                f"ஆமாங்க, நீங்க முன்னாடி draft பண்ண email என்கிட்ட பத்திரமா இருக்கு! "
                f"அதோட subject: {draft.subject}. "
                f"Full content screen-ல காட்டிருக்கேன். {tail}"
            )

        return DispatchResult(
            kind="saved_email_draft_recalled",
            tool_name=tool_name,
            execution_mode=EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
            reply_text=reply,
            spoken_text=spoken,
            event_payload={
                "status": "recalled",
                "found": True,
                "draft_id": draft.draft_id,
                "read_full_content": read_full,
                "draft": draft.to_dict(),
            },
            output_metadata={
                "found": True,
                "draft_id": draft.draft_id,
                "subject": draft.subject,
                "body": draft.body,
                "to_addr": draft.to_addr,
                "read_full_content": read_full,
                "status": "recalled",
            },
            verification=verification,
        )

    async def _handle_n8n_webhook(
        self,
        *,
        tool_name: str,
        capability: Dict[str, Any],
        arguments: Dict[str, Any],
        verification: VerificationResult,
        parsed_turn: ParsedTurn,
        user_text: str,
        session_id: str,
        history: Optional[List[Dict[str, str]]],
        persona: str,
        has_screen: bool,
        cancel_event: Optional[asyncio.Event],
    ) -> Optional[DispatchResult]:
        wh = self.tools_registry.get_n8n_webhook(tool_name, persona=persona)
        if wh is None:
            return None
        defaults = wh.get("default_params") if isinstance(wh.get("default_params"), dict) else {}
        merged_params = {**defaults, **{k: v for k, v in arguments.items() if k != "draft_id"}}

        if str(wh.get("channel") or "").lower() == "email" and str(wh.get("action") or "").lower() in ("check", "list", "search", "read"):
            if "limit" in merged_params:
                try:
                    merged_params["limit"] = max(1, min(20, int(merged_params["limit"])))
                except Exception:
                    merged_params["limit"] = 5

        if str(wh.get("execution_mode") or "").lower() == EXECUTION_MODE_HUMAN_IN_THE_LOOP:
            wh_mgr = get_n8n_approval_manager()
            staged_wh = wh_mgr.stage(
                session_id,
                webhook=wh,
                params=merged_params,
                user_text=user_text,
                persona=persona,
            )
            d_name = str(wh.get("display_name") or wh.get("tool_name"))
            return DispatchResult(
                kind="command_approval_request",
                tool_name=tool_name,
                execution_mode=EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                reply_text=(
                    f"Approval தேவைங்க: {d_name} action-ஐ n8n webhook வழியா run பண்ணணும். "
                    f"இதை proceed பண்ணட்டுமா? Approve பண்ண Yes சொல்லுங்க, இல்லனா Cancel சொல்லுங்க."
                ),
                spoken_text=(
                    f"Approval தேவைங்க. {d_name} run பண்ணட்டுமா? "
                    f"Approve பண்ண Yes சொல்லுங்க, இல்லனா Cancel சொல்லுங்க."
                ),
                event_payload=staged_wh.to_event_dict(),
                output_metadata={"approval_id": staged_wh.approval_id, "status": "pending"},
                verification=verification,
            )

        wh_res = await execute_n8n_webhook(
            wh,
            user_text=user_text,
            params=merged_params,
            session_id=session_id,
            persona=persona,
        )

        resolved_draft_id = verification.resolved_draft_id or arguments.get("draft_id")
        if (
            wh_res.ok
            and str(wh.get("channel") or "").lower() == "email"
            and str(wh.get("action") or "").lower() == "send"
            and resolved_draft_id is not None
        ):
            self.state_manager.mark_draft_sent(
                session_id,
                int(resolved_draft_id),
                to_addr=str(merged_params.get("to") or ""),
                cc_addr=str(merged_params.get("cc") or ""),
                bcc_addr=str(merged_params.get("bcc") or ""),
            )

        return DispatchResult(
            kind="n8n_webhook_result",
            tool_name=tool_name,
            execution_mode=EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
            reply_text=wh_res.display_text,
            spoken_text=wh_res.spoken_text,
            event_payload=wh_res.to_event_dict(),
            output_metadata={
                "ok": wh_res.ok,
                "status": wh_res.status,
                "count": wh_res.count,
                "draft_id": resolved_draft_id,
                "to": str(merged_params.get("to") or ""),
                "subject": str(merged_params.get("subject") or ""),
            },
            verification=verification,
        )
