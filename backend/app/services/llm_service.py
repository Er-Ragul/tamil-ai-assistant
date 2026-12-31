"""Local llama.cpp HTTP integration for Gemma 4 E2B (gemma4:e2b).

Strictly connects to a local llama-server instance (default 127.0.0.1:8080).
Never sends conversation data to any external or cloud API.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from app.config import (
    PersonaStatesRegistry,
    PersonaToolsRegistry,
    PromptManager,
    Settings,
    get_persona_states_registry,
    get_persona_tools_registry,
    get_prompt_manager,
    get_settings,
    reload_env_settings,
)
from app.services.state_processor import (
    NLPStateContext,
    NLPStateProcessor,
    get_state_processor,
)
from app.services.booking_tool_service import (
    BOOK_APPOINTMENT_TOOL,
    CANCEL_APPOINTMENT_TOOL,
    CHECK_APPOINTMENT_TOOL,
    RESCHEDULE_APPOINTMENT_TOOL,
    REVOKE_CANCELLATION_TOOL,
    BookingToolResult,
    _parse_loose_gemma_object,
    build_cancel_appointment_payload,
    build_check_appointment_payload,
    build_reschedule_appointment_payload,
    build_revoke_cancellation_payload,
    build_verified_booking_payload,
    execute_booking_post,
    execute_persona_tool,
    parse_gemma_tool_call,
)
from app.services.conversation_memory import (
    AppointmentMemoryState,
    build_hospital_memory_state,
    format_date_for_speech,
    format_date_phrase_for_speech,
    parse_state_templates,
    render_state_template,
)
from app.services.n8n_webhook_service import (
    execute_n8n_webhook,
    extract_email_params_from_text,
    get_n8n_approval_manager,
    is_placeholder_email_address,
    match_n8n_webhook_for_text,
    normalize_spoken_email_addresses,
    user_turns_contain_email_cue,
)
from app.services.system_ops_service import (
    CommandCategory,
    EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
    EXECUTION_MODE_HUMAN_IN_THE_LOOP,
    classify_approval_response,
    detect_command_execution_intent,
    detect_readonly_metric_request,
    fetch_system_metrics,
    format_approval_request_message,
    format_approval_spoken_message,
    formulate_command_heuristically,
    get_system_ops_manager,
    infer_command_category,
    sanitize_proposed_command,
)

TOOL_ACTION_CODES = frozenset(
    {
        "CONFIRM",
        "CHECK_APPOINTMENT",
        "EXECUTE_RESCHEDULE",
        "EXECUTE_CANCEL",
        "EXECUTE_REVOKE",
        "EXECUTE_UPDATE_BOOKING",
        "EXECUTE_ADDITIONAL_BOOKING",
    }
)

logger = logging.getLogger(__name__)

# Reasoning blocks emitted by Gemma 4 or Qwen 3/3.5 (if enabled on server) must never be spoken aloud
_THOUGHT_TAG_RE = re.compile(
    r"<\|channel>thought.*?<channel\|>|<\|thought\|>.*?<\|/thought\|>|<thought>.*?</thought>|<think>.*?</think>|<think>.*$",
    re.DOTALL,
)

# Common Tamil/Tanglish sentence-opening greetings/acknowledgements that take a natural breath comma
_TAMIL_OPENING_COMMA_RE = re.compile(
    r"^((?:வணக்கம்|சரிங்க|கண்டிப்பா|மன்னிச்சுக்கோங்க|சாரிங்க|நன்றிங்க|ரொம்ப நன்றிங்க|ஆமாங்க|இல்லைங்க|OK-ங்க|Sorry-ங்க|Thanks-ங்க|Hello))\s+(?=[\u0B80-\u0BFFA-Za-z])",
    re.IGNORECASE,
)

# Tamil interrogative words / clitic endings used to ensure questions always end with '?'
_TAMIL_QUESTION_WORDS = (
    "என்ன", "என்னங்க", "எத்தனை", "எத்தனைங்க", "எப்படி", "எப்போ", "எப்போது", "எதுக்கு", "ஏன்", "யார்",
    "எந்த", "எங்கே", "உதவலாம்", "சரியா", "வேணுமா", "வேண்டுமா", "முடியுமா", "இருக்கா", "இருக்காங்க",
    "இருக்கீங்களா", "சொல்றீங்களா", "சொல்லுறீங்களா", "சொல்லலாமா", "பண்ணணுமா", "பண்ணலாமா",
    "பாக்கணுமா", "பார்க்கணுமா", "புக் பண்ணணுமா", "கன்பார்ம் பண்ணலாமா",
)
_TAMIL_QUESTION_SUFFIX_RE = re.compile(r"(?:ங்களா|லாமா|ணுமா|டியுமா|ருக்கா|ருக்காங்க|னீங்களா|றீங்களா|வேணுமா|சரியா)$")


def _estimate_gemma_tokens(text: str) -> int:
    """Empirically calibrated Gemma 4 token estimate (256K vocab: Tamil ~0.46 tok/char, ASCII ~0.28 tok/char)."""
    tamil_chars = sum(1 for ch in text if "\u0B80" <= ch <= "\u0BFF")
    other_chars = len(text) - tamil_chars
    return max(1, int(tamil_chars * 0.46 + other_chars * 0.28) + 6)


def normalize_tamil_punctuation(text: str) -> str:
    """Ensure clean, natural Tamil punctuation (commas, periods, question marks) without markdown."""
    cleaned = _THOUGHT_TAG_RE.sub("", text or "")
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    # Remove bullet/list prefixes
    cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", cleaned, flags=re.MULTILINE)
    # Collapse newlines into clean sentence spacing
    cleaned = re.sub(r"\s*\n+\s*", " ", cleaned)
    # Remove spaces before punctuation, ensure single space after punctuation when followed by text
    cleaned = re.sub(r"\s+([,.;:?!।])", r"\1", cleaned)
    cleaned = re.sub(r"([,.;:?!])(?=[^\s\d])", r"\1 ", cleaned)
    # Collapse repeated punctuation (e.g. ',,' -> ',', '..' -> '.', '??' -> '?')
    cleaned = re.sub(r",{2,}", ",", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    cleaned = re.sub(r"\?{2,}", "?", cleaned)
    cleaned = re.sub(r"!{2,}", "!", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    if not cleaned:
        return ""

    # Add natural comma after Tamil greeting/acknowledgement opener if omitted (e.g. "வணக்கம் ராகுல்..." -> "வணக்கம், ராகுல்...")
    cleaned = _TAMIL_OPENING_COMMA_RE.sub(r"\1, ", cleaned)

    # Ensure every completed utterance ends with proper Tamil terminal punctuation ('?' or '.')
    if not cleaned.endswith((".", "?", "!", "।")):
        last_clause = re.split(r"[.!?।]\s*", cleaned)[-1].strip()
        words = [w.strip(",;:\"'()[]") for w in last_clause.split() if w.strip(",;:\"'()[]")]
        last_word = words[-1] if words else ""
        is_question = (
            any(w in _TAMIL_QUESTION_WORDS for w in words[-4:])
            or bool(_TAMIL_QUESTION_SUFFIX_RE.search(last_word))
        )
        cleaned = f"{cleaned}?" if is_question else f"{cleaned}."

    return cleaned


@dataclass
class LLMGenerationResult:
    text: str
    first_token_ms: float
    completion_ms: float
    tokens_estimated: int
    cancelled: bool = False


_TOOL_CALL_WRAPPER_RE = re.compile(
    r"(?:<\|call:(?:default_api:)?|call:(?:default_api:)?)"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(\{.*?\}|\(.*?\))(?:\|>|<\|call\|>)?",
    re.DOTALL,
)
_TOOL_CALL_INLINE_RE = re.compile(
    r"^\s*(?:```(?:json|python|tool_call)?\s*)?"
    r"(?:<\|call:(?:default_api:)?|call:(?:default_api:)?)?"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(\{.*\}|\(.*\))\s*(?:\|>|<\|call\|>)?\s*(?:```)?\s*$",
    re.DOTALL,
)


def _parse_gemma_brace_args(body: str) -> Dict[str, Any]:
    """Parse Gemma 4 tool brace syntax (`{metrics:[<|"|>time<|"|>]}`, `{command: "mkdir ~/a"}`)."""
    s = (body or "").strip()
    if not s or s == "{}":
        return {}
    s = s.replace('<|"|>', '"').replace("<|'|>", "'")
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Quote unquoted keys (`{metrics: ["time"]}` -> `{"metrics": ["time"]}`)
    quoted = re.sub(r'([{\[,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', s)
    try:
        obj = json.loads(quoted)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Try Python literal eval (handles single quotes and True/False/None)
    py_friendly = re.sub(r"\btrue\b", "True", quoted)
    py_friendly = re.sub(r"\bfalse\b", "False", py_friendly)
    py_friendly = re.sub(r"\bnull\b", "None", py_friendly)
    try:
        obj = ast.literal_eval(py_friendly)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    parsed = _parse_loose_gemma_object(quoted)
    return parsed if isinstance(parsed, dict) else {}


def _parse_python_call_args(name: str, paren_body: str) -> Dict[str, Any]:
    """Safely parse Python-style tool call args (`get_system_metrics(metrics=['time'])`) via AST only."""
    expr_src = f"{name}{paren_body}"
    try:
        tree = ast.parse(expr_src, mode="eval")
        if isinstance(tree.body, ast.Call):
            out: Dict[str, Any] = {}
            for kw in tree.body.keywords:
                if kw.arg:
                    out[kw.arg] = ast.literal_eval(kw.value)
            if not out and tree.body.args:
                first_arg = ast.literal_eval(tree.body.args[0])
                if isinstance(first_arg, dict):
                    return first_arg
                if isinstance(first_arg, list) and name == "get_system_metrics":
                    return {"metrics": first_arg}
            return out
    except Exception:
        pass
    return {}


def parse_native_llm_tool_call(
    raw_text: str,
    allowed_tool_names: set[str],
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Parse Gemma 4 native brace syntax, Python-style call syntax, or JSON tool-call object."""
    s = (raw_text or "").strip()
    if not s or not allowed_tool_names:
        return None

    # 1. Explicit `<|call:tool{...}|>` wrapper anywhere in output
    m_wrap = _TOOL_CALL_WRAPPER_RE.search(s)
    if m_wrap:
        fn_name = m_wrap.group(1).strip()
        arg_body = m_wrap.group(2).strip()
        if fn_name in allowed_tool_names:
            args = (
                _parse_gemma_brace_args(arg_body)
                if arg_body.startswith("{")
                else _parse_python_call_args(fn_name, arg_body)
            )
            return fn_name, args

    # 2. Standalone inline `tool_name{...}` or `tool_name(...)`
    m_inline = _TOOL_CALL_INLINE_RE.match(s)
    if m_inline:
        fn_name = m_inline.group(1).strip()
        arg_body = m_inline.group(2).strip()
        if fn_name in allowed_tool_names:
            args = (
                _parse_gemma_brace_args(arg_body)
                if arg_body.startswith("{")
                else _parse_python_call_args(fn_name, arg_body)
            )
            return fn_name, args

    # 3. Direct JSON object `{"name": "check_email", "arguments": {...}}`
    if s.startswith("{") and s.endswith("}"):
        obj = _parse_gemma_brace_args(s)
        fn_name = str(obj.get("name") or obj.get("tool") or "").strip()
        if fn_name in allowed_tool_names:
            raw_args = obj.get("arguments") or obj.get("parameters") or obj.get("params") or {}
            if isinstance(raw_args, str):
                raw_args = _parse_gemma_brace_args(raw_args)
            return fn_name, (raw_args if isinstance(raw_args, dict) else {})

    return None


def _could_be_tool_call_prefix(buf: str, allowed_tool_names: set[str]) -> bool:
    """Fast stream-peek guard: returns False on token #1 for Tamil/normal chat, True while a tool call is forming."""
    if not allowed_tool_names:
        return False
    s = buf.lstrip(" \t\r\n`")
    if not s:
        return True
    # Any Tamil Unicode before an opening brace/paren guarantees normal spoken reply -> flush immediately!
    first_delim = min(
        [idx for idx in (s.find("{"), s.find("(")) if idx >= 0],
        default=len(s),
    )
    if any("\u0B80" <= ch <= "\u0BFF" for ch in s[:first_delim]):
        return False
    if s.startswith(("<|", "<", "call:", "default_api:", "{")):
        # Allow full multi-field tool calls (like send_email with body text) without leaking mid-stream
        return len(s) < 1600
    # Strip optional code-fence language prefix like ```json\n or ```python\n
    s_clean = re.sub(r"^(?:json|python|tool_call)\s+", "", s, flags=re.IGNORECASE)
    for name in allowed_tool_names:
        if name.startswith(s_clean):
            return True
        if s_clean.startswith(f"{name}{{") or s_clean.startswith(f"{name}(") or s_clean.startswith(f"{name} {{") or s_clean.startswith(f"{name} ("):
            return len(s_clean) < 1600
    if len(s_clean) <= 3 and re.fullmatch(r"[A-Za-z_<]+", s_clean):
        return any(name.startswith(s_clean) for name in allowed_tool_names)
    return False


class LLMServiceError(RuntimeError):
    """Raised when llama.cpp is unreachable, misconfigured, or missing the configured LLM model."""


class LlamaCppLLMService:
    """Async streaming client for local llama.cpp server (Qwen 3.5 2B, Gemma 4 E2B, or custom GGUF)."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        prompt_manager: Optional[PromptManager] = None,
        tools_registry: Optional[PersonaToolsRegistry] = None,
        states_registry: Optional[PersonaStatesRegistry] = None,
        state_processor: Optional[NLPStateProcessor] = None,
    ) -> None:
        self._explicit_settings = settings is not None
        self.settings = settings or get_settings()
        self.prompt_manager = prompt_manager or (
            PromptManager(settings=self.settings) if settings is not None else get_prompt_manager()
        )
        self.tools_registry = tools_registry or (
            PersonaToolsRegistry(settings=self.settings) if settings is not None else get_persona_tools_registry()
        )
        self.states_registry = states_registry or (
            PersonaStatesRegistry(settings=self.settings) if settings is not None else get_persona_states_registry()
        )
        self.state_processor = state_processor or (
            NLPStateProcessor(states_registry=self.states_registry)
            if (settings is not None or states_registry is not None)
            else get_state_processor()
        )
        self._validate_local_endpoint(self.settings.llama_cpp_base_url)

    @property
    def active_model_name(self) -> str:
        """Return the active LLM model alias (honors explicit Settings in tests or live `.env`)."""
        if self._explicit_settings and (
            "llm_model" in self.settings.model_fields_set
            or "llama_cpp_model" in self.settings.model_fields_set
        ):
            return self.settings.llama_cpp_model
        try:
            return reload_env_settings().llama_cpp_model
        except Exception:
            return self.settings.llama_cpp_model

    @staticmethod
    def _validate_local_endpoint(base_url: str) -> None:
        parsed = urlparse(base_url)
        host = (parsed.hostname or "").lower()
        # Enforce local-first safety: refuse public cloud endpoints
        allowed_local_hosts = {"127.0.0.1", "localhost", "::1"}
        if host not in allowed_local_hosts:
            raise LLMServiceError(
                f"Refusing non-local llama.cpp endpoint '{base_url}'. "
                "Gemma 4 E2B must run locally on localhost / 127.0.0.1."
            )

    @property
    def base_url(self) -> str:
        return self.settings.llama_cpp_base_url.rstrip("/")

    async def check_health(self) -> Dict[str, Any]:
        """Check whether llama-server is alive and serving the configured local LLM."""
        expected_model = self.active_model_name
        timeout = httpx.Timeout(3.0, connect=2.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                health_resp = await client.get(f"{self.base_url}/health")
                reachable = health_resp.status_code == 200
                health_body = {}
                try:
                    health_body = health_resp.json()
                except Exception:
                    health_body = {"raw": health_resp.text[:200]}

                models_resp = await client.get(f"{self.base_url}/v1/models")
                models_list: List[str] = []
                if models_resp.status_code == 200:
                    payload = models_resp.json()
                    for item in payload.get("data", []):
                        mid = item.get("id")
                        if mid:
                            models_list.append(str(mid))

                expected = expected_model.lower()
                match_tokens = {expected}
                if "qwen" in expected:
                    match_tokens.update({"qwen3.5", "qwen-3.5", "qwen35", "qwen3.5-2b"})
                elif "gemma" in expected:
                    match_tokens.update({"gemma-4-e2b", "gemma4"})
                elif "/" in expected:
                    tail = expected.split("/")[-1]
                    match_tokens.add(tail.split(":")[0])
                    if ":" in tail:
                        match_tokens.add(tail.split(":", 1)[1].replace(".gguf", ""))

                model_available = any(
                    any(tok and tok in m.lower() for tok in match_tokens)
                    for m in models_list
                )
                return {
                    "reachable": reachable,
                    "status": health_body.get("status", "ok" if reachable else "error"),
                    "models": models_list,
                    "model_available": model_available,
                    "expected_model": expected_model,
                    "endpoint": self.base_url,
                }
            except httpx.ConnectError:
                return {
                    "reachable": False,
                    "status": "unreachable",
                    "models": [],
                    "model_available": False,
                    "expected_model": expected_model,
                    "endpoint": self.base_url,
                    "error": f"llama.cpp server is not running at {self.base_url}",
                }
            except Exception as exc:
                return {
                    "reachable": False,
                    "status": "error",
                    "models": [],
                    "model_available": False,
                    "expected_model": expected_model,
                    "endpoint": self.base_url,
                    "error": str(exc),
                }

    def is_hospital_booking_prompt(
        self,
        system_prompt: Optional[str] = None,
        *,
        persona: Optional[str] = None,
    ) -> bool:
        if system_prompt is not None:
            sp_low = system_prompt.lower()
            return ("ராகுல்" in system_prompt or "rahul" in sp_low or "ragul" in sp_low) and ("அப்பாயிண்ட்மென்ட்" in system_prompt or "appointment" in sp_low)
        sp = self.prompt_manager.get_system_prompt(persona=persona)
        sp_low = sp.lower()
        has_hospital_prompt = ("ராகுல்" in sp or "rahul" in sp_low or "ragul" in sp_low) and ("அப்பாயிண்ட்மென்ட்" in sp or "appointment" in sp_low)
        return has_hospital_prompt and self.tools_registry.is_hospital_booking_persona(persona=persona)

    def _build_compact_system_prompt(self, system_prompt: str, *, active_state_name: Optional[str] = None) -> str:
        """Strip any bulky multi-state playbook from the LLM system prompt so only the lean persona role
        (and optional active-state template) enters llama-server's context window & KV cache."""
        effective = (system_prompt or "").strip()
        marker_idx = effective.find("STATE MACHINE TEMPLATES")
        if marker_idx > 0:
            header_part = effective[:marker_idx].strip()
            if active_state_name:
                active_tmpls = parse_state_templates(effective).get(active_state_name, [])
                if active_tmpls:
                    bullets = "\n".join(f"* {t}" for t in active_tmpls[:2])
                    return f"{header_part}\n\nACTIVE STATE TEMPLATE:\nState: {active_state_name}\n{bullets}"
            return header_part

        state_idx = re.search(r"^\s*State\s*:", effective, re.MULTILINE | re.IGNORECASE)
        if state_idx and state_idx.start() > 0:
            return effective[: state_idx.start()].strip()
        return effective

    async def resolve_turn_state(
        self,
        user_text: str,
        *,
        prior_booking: Optional[Dict[str, Any]] = None,
        prior_last_assistant: str = "",
        persona: Optional[str] = None,
        system_prompt_text: Optional[str] = None,
    ) -> Tuple[NLPStateContext, Optional[Dict[str, Any]]]:
        """Run the fast (<2 ms) local NLP State Processor between STT and LLM.

        Eliminates the 4–8 second per-turn LLM NLU overhead in multi-state personas like
        `RECEPTIONIST`. Only falls back to `analyze_user_turn_intent()` when explicitly enabled
        in `.env` (`NLP_LLM_NLU_FALLBACK=true`) AND the NLP processor flags ambiguity.
        """
        live_settings = self.settings if self._explicit_settings else reload_env_settings()
        active_persona = self.tools_registry.get_active_persona(persona)
        ai_title = (live_settings.ai_title or "").strip()

        nlp_ctx = self.state_processor.process_turn(
            user_text,
            persona=active_persona,
            prior_booking=prior_booking,
            prior_last_assistant=prior_last_assistant,
            ai_title=ai_title,
        )
        decision = nlp_ctx.to_decision_dict()

        persona_def = self.states_registry.get_persona_definition(active_persona)
        allow_llm_fallback = bool(live_settings.nlp_llm_nlu_fallback or persona_def.use_llm_nlu_fallback)
        if allow_llm_fallback and nlp_ctx.needs_llm_nlu and self.should_analyze_turn_with_gemma(
            user_text,
            prior_booking=prior_booking,
            prior_last_assistant=prior_last_assistant,
        ):
            llm_dec = await self.analyze_user_turn_intent(
                user_text,
                prior_booking=prior_booking,
                prior_last_assistant=prior_last_assistant,
                system_prompt_text=system_prompt_text,
            )
            if llm_dec is not None:
                return nlp_ctx, llm_dec

        return nlp_ctx, decision

    def build_messages(
        self,
        user_text: str,
        history: Optional[List[Dict[str, str]]] = None,
        max_history_turns: Optional[int] = None,
        memory_state: Optional[AppointmentMemoryState] = None,
        state_context: Optional[NLPStateContext] = None,
        reserved_prompt_tokens: int = 0,
    ) -> List[Dict[str, str]]:
        """Assemble strict-alternating, context-bounded chat messages using the lean persona prompt
        and ONLY the focused active-state main context from the local NLP State Processor."""
        turns = max_history_turns or self.settings.llm_max_history_turns
        system_prompt = self.prompt_manager.get_system_prompt()
        cleaned_user = user_text.strip()
        is_hospital = self.is_hospital_booking_prompt(system_prompt)
        live_settings = self.settings if self._explicit_settings else reload_env_settings()

        # 1. Normalize history: keep only valid user/assistant entries, drop silence-prompt filler,
        #    and enforce strict role alternation (Gemma's Jinja chat template requires strict user -> assistant alternation!)
        _SILENCE_FILLER = (
            "ஹலோ, லைன்ல இருக்கீங்களா?",
            "ஹலோ, இன்னும் லைன்ல இருக்கீங்களா?",
        )
        normalized_hist: List[Dict[str, str]] = []
        if history:
            for msg in history[-(turns * 2 + 4) :]:
                role = msg.get("role", "")
                content = (msg.get("content") or "").strip()
                if role not in ("user", "assistant") or not content:
                    continue
                if role == "assistant" and any(content.startswith(p) for p in _SILENCE_FILLER):
                    continue
                if normalized_hist and normalized_hist[-1]["role"] == role:
                    # Merge consecutive same-role entries (e.g., after barge-in cancellation)
                    if content != normalized_hist[-1]["content"]:
                        normalized_hist[-1]["content"] = f"{normalized_hist[-1]['content']} {content}"
                else:
                    normalized_hist.append({"role": role, "content": content})

        # Gemma chat template must start conversation history with a 'user' turn (never leading 'assistant')
        while normalized_hist and normalized_hist[0]["role"] != "user":
            normalized_hist.pop(0)

        # Avoid duplicating current user message if frontend already included it in history
        if normalized_hist and normalized_hist[-1]["role"] == "user":
            if normalized_hist[-1]["content"] == cleaned_user:
                normalized_hist.pop()
            else:
                # Merge dangling unanswered user turn into the new user turn so roles strictly alternate
                cleaned_user = f"{normalized_hist.pop()['content']} {cleaned_user}".strip()

        # Build / use durable JSON-backed memory state + focused NLP main context BEFORE trimming history
        final_user_content = cleaned_user
        effective_system_prompt = system_prompt
        if is_hospital:
            mem_state = (
                memory_state
                if memory_state is not None
                else build_hospital_memory_state(normalized_hist, cleaned_user, system_prompt_text=system_prompt)
            )
            final_user_content = f"{cleaned_user}{mem_state.format_prompt_block()}"
            # Compact the system prompt so the LLM ONLY receives lean role rules + active state template
            effective_system_prompt = self._build_compact_system_prompt(
                system_prompt,
                active_state_name=mem_state.state_name,
            )
            if self.settings.log_conversation_text:
                logger.info(
                    "LLM MEMORY [turn=%d action=%s]: name=%s | age=%s | reason=%s | phone=%s",
                    mem_state.turn_number,
                    mem_state.action_code,
                    mem_state.patient_name,
                    mem_state.patient_age,
                    mem_state.consultation_reason,
                    mem_state.phone_number,
                )
            # All booking facts live durably in [BOOKING_JSON], so send only the last 2 turns (4 msgs)
            # of raw dialogue to prevent Q&A pattern imitation & keep prefill ultra-fast!
            effective_turns = min(turns, 2)
        else:
            # GENERAL_ASSISTANT: Zero NLP middleware! Send lean system prompt + recent history + user utterance
            # directly so Gemma 4 E2B keeps multi-turn flows (e.g. draft email -> confirm -> To/Cc/Bcc -> send_email) intact.
            effective_system_prompt = self._build_compact_system_prompt(system_prompt)
            effective_turns = min(turns, 6)

        # Keep last N turns (pairs of user+assistant)
        if len(normalized_hist) > effective_turns * 2:
            normalized_hist = normalized_hist[-(effective_turns * 2) :]
            while normalized_hist and normalized_hist[0]["role"] != "user":
                normalized_hist.pop(0)

        # 2. Context-window budget guard so system prompt + tools/few-shot + history + reply NEVER overflow LLM_CONTEXT_LENGTH
        token_budget = max(
            384,
            self.settings.llm_context_length - self.settings.llm_max_tokens - 120 - max(0, int(reserved_prompt_tokens)),
        )
        base_tokens = _estimate_gemma_tokens(effective_system_prompt) + _estimate_gemma_tokens(final_user_content)
        while normalized_hist:
            hist_tokens = sum(_estimate_gemma_tokens(m["content"]) for m in normalized_hist)
            if base_tokens + hist_tokens <= token_budget:
                break
            # Drop oldest user+assistant pair together to preserve strict alternation
            normalized_hist.pop(0)
            while normalized_hist and normalized_hist[0]["role"] != "user":
                normalized_hist.pop(0)

        messages: List[Dict[str, str]] = [{"role": "system", "content": effective_system_prompt}]
        messages.extend(normalized_hist)
        messages.append({"role": "user", "content": final_user_content})
        return messages

    @staticmethod
    def _scrub_foreign_scripts(text: str) -> str:
        """Replace/strip stray Devanagari or other non-Tamil Indic scripts that small LLMs occasionally leak."""
        if not text:
            return ""
        s = text
        for hi, en in (
            ("डायरेक्टरी", "directory"),
            ("फ़ोल्डर", "folder"),
            ("फोल्डर", "folder"),
            ("सिस्टम", "system"),
            ("कमांड", "command"),
            ("पैकेज", "package"),
        ):
            if hi in s:
                s = s.replace(hi, en)
        s = re.sub(r"[\u0900-\u097F\u0980-\u0B7F\u0C00-\u0D7F\u1100-\u11FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]+", " ", s)
        return re.sub(r"\s{2,}", " ", s).strip()

    @staticmethod
    def _scrub_misplaced_user_nickname(text: str) -> str:
        """Prevent the AI from accidentally calling the USER by the AI's own nickname ('கசிபு')."""
        if not text or "கசிபு" not in text:
            return text
        # Preserve genuine self-introductions ("நான் ஹிரண்யகசிபு", "என் பேர் ஹிரண்யகசிபு", "என்ன கசிபு... கூப்பிடலாம்")
        if re.search(r"(?:என்\s*பேர்|நான்\s+(?:ஹிரண்ய|இரண்ய)?கசிபு|கூப்பிடலாம்)", text):
            return text
        s = re.sub(
            r"(?:^|(?<=\s))(சரி|வணக்கம்|ஹலோ|ஓகே|நிச்சயமா|கண்டிப்பா)[,\s]+கசிபு[,\s]*",
            r"\1ங்க, ",
            text,
        )
        s = re.sub(r"\s+கசிபு([.?!,])", r"\1", s)
        s = re.sub(r"\s+கசிபு\s*$", "", s)
        return re.sub(r"\s{2,}", " ", s).strip()

    @classmethod
    def clean_response_text(cls, text: str) -> str:
        """Strip internal reasoning tags/markdown/foreign scripts and enforce clean Tamil punctuation."""
        return normalize_tamil_punctuation(cls._scrub_misplaced_user_nickname(cls._scrub_foreign_scripts(text)))

    @classmethod
    def clean_streaming_chunk(cls, text: str) -> str:
        """Strip reasoning tags/markdown/foreign scripts from a mid-stream TTS chunk without forcing terminal punctuation."""
        cleaned = _THOUGHT_TAG_RE.sub("", text or "")
        cleaned = cls._scrub_misplaced_user_nickname(cls._scrub_foreign_scripts(cleaned))
        cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @staticmethod
    def _build_native_tool_few_shot(allowed_names: set[str]) -> List[Dict[str, Any]]:
        """Compact native OpenAI tool_call demonstrations rendered through llama-server's Gemma 4 Jinja template.

        IMPORTANT: Never include fake "no unread emails" answers that Gemma could mistakenly repeat
        as if it already checked the user's real inbox! Every demo uses a neutral synthetic result.
        100% KV-cached in `warmup()` so per-turn TTFT stays ~350-450 ms.
        """
        demos: List[Dict[str, Any]] = []
        if "get_system_metrics" in allowed_names:
            demos.extend([
                {"role": "user", "content": "[example] இப்போ time என்னனு தெரிஞ்சுக்கலாமா?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "demo_metrics",
                            "type": "function",
                            "function": {
                                "name": "get_system_metrics",
                                "arguments": '{"metrics":["time"]}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "demo_metrics", "name": "get_system_metrics", "content": '{"ok":true,"note":"live_metric_returned"}'},
                {"role": "assistant", "content": "Live time எடுத்து சொல்லியாச்சு."},
            ])
        if "check_email" in allowed_names:
            demos.extend([
                {"role": "user", "content": "[example] எனக்கு புது emails வந்திருக்கா check பண்ணு"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "demo_email",
                            "type": "function",
                            "function": {
                                "name": "check_email",
                                "arguments": '{"unread_only":true,"limit":5}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "demo_email", "name": "check_email", "content": '{"ok":true,"note":"live_inbox_fetched"}'},
                {"role": "assistant", "content": "Live inbox check பண்ணி result சொல்லியாச்சு."},
            ])
        if "request_command_execution" in allowed_names:
            demos.extend([
                {"role": "user", "content": "[example] home directory-ல demo folder create பண்ணு"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "demo_cmd",
                            "type": "function",
                            "function": {
                                "name": "request_command_execution",
                                "arguments": '{"command":"mkdir -p ~/demo","action_summary":"Create directory ~/demo","category":"directory_operation"}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "demo_cmd", "name": "request_command_execution", "content": '{"status":"pending_approval"}'},
                {"role": "assistant", "content": "Approval request அனுப்பியாச்சு."},
            ])
        return demos

    async def warmup(self) -> bool:
        """Pre-fill llama-server's KV-cache with the active system prompt + native tool schemas so Turn 1 responds instantly."""
        try:
            health = await self.check_health()
            if not health.get("reachable"):
                return False
            active_persona = self.tools_registry.get_active_persona()
            system_prompt = self._build_compact_system_prompt(self.prompt_manager.get_system_prompt())
            warm_messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
            payload: Dict[str, Any] = {
                "model": self.active_model_name,
                "messages": warm_messages,
                "temperature": 0.0,
                "max_tokens": 1,
                "stream": False,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if not self.is_hospital_booking_prompt(persona=active_persona):
                tools = self.tools_registry.get_permitted_tools(active_persona)
                if tools:
                    allowed = {
                        str((t.get("function") or {}).get("name") or "").strip()
                        for t in tools
                        if isinstance(t, dict) and (t.get("function") or {}).get("name")
                    }
                    warm_messages.extend(self._build_native_tool_few_shot(allowed))
                    payload["tools"] = tools
                    payload["tool_choice"] = "auto"
            warm_messages.append({"role": "user", "content": "வணக்கம்"})
            t0 = time.perf_counter()
            timeout = httpx.Timeout(30.0, connect=3.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
                if resp.status_code == 200:
                    logger.info(
                        "Pre-warmed %s system-prompt + native tools KV-cache in %.0f ms",
                        self.active_model_name,
                        (time.perf_counter() - t0) * 1000.0,
                    )
                    return True
        except Exception as exc:
            logger.debug("LLM warmup skipped: %s", exc)
        return False

    async def stream_chat_with_tools(
        self,
        user_text: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
        persona: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Single-pass native Gemma 4 E2B streaming with OpenAI-compatible `tools`.

        Streams normal spoken Tamil/Tanglish replies immediately straight to UI + Ninada TTS
        (zero delay once first non-tool token arrives). If Gemma emits a native tool call
        (either via OpenAI `delta.tool_calls` OR Gemma 4 `tool{...}` / Python `tool(...)` syntax),
        buffers it cleanly without leaking code to TTS and yields:
          {"type": "tool_call", "name": str, "arguments": dict, "first_token_ms": float, "completion_ms": float}
        """
        if not user_text or not user_text.strip():
            raise LLMServiceError("Cannot generate response for empty text.")

        active_persona = self.tools_registry.get_active_persona(persona)
        tools = self.tools_registry.get_permitted_tools(active_persona)
        allowed_names: set[str] = {
            str((t.get("function") or {}).get("name") or "").strip()
            for t in tools
            if isinstance(t, dict) and (t.get("function") or {}).get("name")
        }

        few_shot = self._build_native_tool_few_shot(allowed_names) if tools else []
        reserved_toks = (
            int(len(json.dumps(tools, ensure_ascii=False)) * 0.22)
            + int(len(json.dumps(few_shot, ensure_ascii=False)) * 0.24)
        ) if tools else 0
        base_messages = self.build_messages(
            user_text,
            history=history,
            reserved_prompt_tokens=reserved_toks,
        )
        messages: List[Dict[str, Any]] = (
            [base_messages[0], *few_shot, *base_messages[1:]]
            if (few_shot and base_messages)
            else base_messages
        )
        payload: Dict[str, Any] = {
            "model": self.active_model_name,
            "messages": messages,
            "temperature": temperature if temperature is not None else min(0.30, self.settings.llm_temperature),
            "top_p": self.settings.llm_top_p,
            "top_k": self.settings.llm_top_k,
            "min_p": self.settings.llm_min_p,
            "repeat_penalty": self.settings.llm_repeat_penalty,
            "max_tokens": max_tokens if max_tokens is not None else self.settings.llm_max_tokens,
            "stream": True,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        t_start = time.perf_counter()
        first_token_ms: Optional[float] = None
        collected: List[str] = []
        peek_buf = ""
        streaming_text = not bool(allowed_names)
        tc_acc: Dict[int, Dict[str, str]] = {}
        cancelled = False

        timeout = httpx.Timeout(self.settings.llama_cpp_timeout_seconds, connect=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                ) as response:
                    if response.status_code != 200:
                        body = await response.aread()
                        detail = body.decode("utf-8", errors="replace")[:400]
                        raise LLMServiceError(
                            f"llama.cpp returned HTTP {response.status_code}: {detail}"
                        )

                    async for line in response.aiter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            break
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}

                        # 1. Native OpenAI `delta.tool_calls`
                        raw_tcs = delta.get("tool_calls")
                        if isinstance(raw_tcs, list) and raw_tcs:
                            if first_token_ms is None:
                                first_token_ms = (time.perf_counter() - t_start) * 1000.0
                            streaming_text = False
                            for tc in raw_tcs:
                                idx = int(tc.get("index", 0))
                                entry = tc_acc.setdefault(idx, {"name": "", "arguments": ""})
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    entry["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    entry["arguments"] += str(fn["arguments"])
                            continue

                        # 2. Content delta — peek briefly ONLY while prefix could be a Gemma/Python tool call
                        token = delta.get("content")
                        if not token:
                            continue
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - t_start) * 1000.0
                        collected.append(token)

                        if tc_acc:
                            continue

                        if streaming_text:
                            yield {
                                "type": "delta",
                                "token": token,
                                "first_token_ms": round(first_token_ms, 2),
                            }
                        else:
                            peek_buf += token
                            if not _could_be_tool_call_prefix(peek_buf, allowed_names):
                                streaming_text = True
                                yield {
                                    "type": "delta",
                                    "token": peek_buf,
                                    "first_token_ms": round(first_token_ms, 2),
                                }
                                peek_buf = ""
        except httpx.ConnectError as exc:
            raise LLMServiceError(
                f"Cannot connect to local llama.cpp server at {self.base_url}. "
                f"Start llama-server with {self.active_model_name} first."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMServiceError(
                f"llama.cpp timed out after {self.settings.llama_cpp_timeout_seconds}s."
            ) from exc

        completion_ms = (time.perf_counter() - t_start) * 1000.0

        if cancelled:
            yield {
                "type": "done",
                "text": self.clean_response_text("".join(collected)),
                "first_token_ms": round(first_token_ms or completion_ms, 2),
                "completion_ms": round(completion_ms, 2),
                "cancelled": True,
            }
            return

        # Resolve native OpenAI `tool_calls` first
        if tc_acc:
            first_tc = tc_acc[min(tc_acc.keys())]
            fn_name = first_tc["name"].strip()
            raw_args = first_tc["arguments"].strip()
            args_dict = _parse_gemma_brace_args(raw_args) if raw_args else {}
            if fn_name in allowed_names:
                logger.info("Gemma native OpenAI tool_call (%.1fms): %s(%s)", completion_ms, fn_name, args_dict)
                yield {
                    "type": "tool_call",
                    "name": fn_name,
                    "arguments": args_dict,
                    "first_token_ms": round(first_token_ms or completion_ms, 2),
                    "completion_ms": round(completion_ms, 2),
                }
                return

        # Resolve Gemma 4 brace (`tool{...}`) or Python (`tool(...)`) inline tool call
        full_raw = "".join(collected).strip()
        parsed_inline = parse_native_llm_tool_call(full_raw, allowed_names)
        if parsed_inline is not None:
            fn_name, args_dict = parsed_inline
            logger.info("Gemma native inline tool_call (%.1fms): %s(%s)", completion_ms, fn_name, args_dict)
            yield {
                "type": "tool_call",
                "name": fn_name,
                "arguments": args_dict,
                "first_token_ms": round(first_token_ms or completion_ms, 2),
                "completion_ms": round(completion_ms, 2),
            }
            return

        # Flush any short buffered text that ended before exceeding the peek window
        if peek_buf and not streaming_text:
            yield {
                "type": "delta",
                "token": peek_buf,
                "first_token_ms": round(first_token_ms or completion_ms, 2),
            }

        final_text = self.clean_response_text(full_raw)
        if self.settings.log_conversation_text:
            logger.info("LLM completed in %.1fms (ttft=%.1fms): %s", completion_ms, first_token_ms or 0.0, final_text)
        yield {
            "type": "done",
            "text": final_text,
            "first_token_ms": round(first_token_ms or completion_ms, 2),
            "completion_ms": round(completion_ms, 2),
            "cancelled": False,
        }

    async def handle_pending_hitl_approval_turn(
        self,
        user_text: str,
        *,
        session_id: str,
        persona: Optional[str] = None,
        has_screen: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Deterministic Python Human-in-the-Loop approval gate (ONLY active when a command/webhook is pending).

        Guarantees an unapproved shell command or write-mode n8n webhook can NEVER execute without
        explicit user consent, while letting unrelated turns pass straight through to the LLM.
        """
        active_persona = self.tools_registry.get_active_persona(persona)
        sys_ops = get_system_ops_manager()

        pending = sys_ops.get_pending_approval(session_id)
        if pending is not None:
            decision = classify_approval_response(user_text)
            if decision == "approve":
                exec_res = await sys_ops.execute_approved_command(
                    session_id,
                    approval_id=pending.approval_id,
                )
                return {
                    "kind": "command_executed",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": exec_res.display_summary or exec_res.spoken_summary,
                    "spoken_text": exec_res.spoken_summary,
                    "event_payload": exec_res.to_event_dict(),
                    "approval_payload": {
                        **pending.to_event_dict(),
                        "status": "executed" if exec_res.ok else "failed",
                        "exit_code": exec_res.exit_code,
                        "stdout": exec_res.stdout,
                        "stderr": exec_res.stderr,
                    },
                    "execution_result": exec_res,
                }
            if decision == "reject":
                rejected = sys_ops.reject_pending_command(session_id, approval_id=pending.approval_id)
                cmd_label = rejected.command if rejected else pending.command
                return {
                    "kind": "command_rejected",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": f"சரிங்க, `{cmd_label}` command-ஐ cancel பண்ணிட்டேன். எதுவும் execute ஆகல.",
                    "spoken_text": "சரிங்க, அந்த command-ஐ cancel பண்ணிட்டேன். எதுவும் execute ஆகல.",
                    "event_payload": {
                        **(rejected.to_event_dict() if rejected else pending.to_event_dict()),
                        "status": "rejected",
                    },
                }
            if decision == "repeat":
                return {
                    "kind": "command_approval_request",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": format_approval_request_message(pending),
                    "spoken_text": format_approval_spoken_message(pending, has_screen=has_screen),
                    "event_payload": pending.to_event_dict(),
                    "pending_approval": pending,
                }

        wh_mgr = get_n8n_approval_manager()
        pending_wh = wh_mgr.get_pending(session_id)
        if pending_wh is not None:
            decision = classify_approval_response(user_text)
            if decision == "approve":
                consumed = wh_mgr.consume(session_id, approval_id=pending_wh.approval_id)
                if consumed is not None:
                    wh_res = await execute_n8n_webhook(
                        consumed.webhook,
                        user_text=consumed.user_text,
                        params=consumed.params,
                        session_id=session_id,
                        persona=active_persona,
                    )
                    return {
                        "kind": "n8n_webhook_result",
                        "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                        "reply_text": wh_res.display_text,
                        "spoken_text": wh_res.spoken_text,
                        "event_payload": wh_res.to_event_dict(),
                        "approval_payload": {
                            **consumed.to_event_dict(),
                            "status": "executed" if wh_res.ok else "failed",
                        },
                    }
            elif decision == "reject":
                rej_wh = wh_mgr.reject(session_id, approval_id=pending_wh.approval_id)
                lbl = str((rej_wh or pending_wh).webhook.get("display_name") or "n8n action")
                return {
                    "kind": "command_rejected",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": f"சரிங்க, {lbl} cancel பண்ணிட்டேன். எதுவும் send ஆகல.",
                    "spoken_text": f"சரிங்க, {lbl} cancel பண்ணிட்டேன். எதுவும் send ஆகல.",
                    "event_payload": {
                        **(rej_wh.to_event_dict() if rej_wh else pending_wh.to_event_dict()),
                        "status": "rejected",
                    },
                }

        return None

    async def execute_llm_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        *,
        user_text: str,
        session_id: str,
        persona: Optional[str] = None,
        has_screen: bool = True,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Execute (autonomous read-only) or stage (HITL approval) a native tool call emitted by Gemma 4 E2B."""
        active_persona = self.tools_registry.get_active_persona(persona)
        if not self.tools_registry.is_tool_permitted(tool_name, active_persona):
            logger.warning("Blocked unauthorized LLM tool call '%s' for persona '%s'", tool_name, active_persona)
            return None

        args = arguments if isinstance(arguments, dict) else {}

        # 1. Autonomous Read-Only system metrics (date, time, CPU, RAM, disk)
        if tool_name == "get_system_metrics":
            raw_metrics = args.get("metrics")
            if isinstance(raw_metrics, str):
                req_keys = [m.strip() for m in raw_metrics.split(",") if m.strip()]
            elif isinstance(raw_metrics, list):
                req_keys = [str(m).strip() for m in raw_metrics if str(m).strip()]
            else:
                req_keys = ["all"]
            disk_path = str(args.get("path") or "/").strip() or "/"
            res = await asyncio.to_thread(fetch_system_metrics, req_keys, path=disk_path)
            return {
                "kind": "system_metrics",
                "execution_mode": EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
                "reply_text": res.spoken_summary,
                "spoken_text": res.spoken_summary,
                "event_payload": res.to_event_dict(),
                "metrics_result": res,
            }

        # 2. Human-in-the-Loop command execution (ALWAYS stage for explicit user approval — NEVER execute!)
        if tool_name == "request_command_execution":
            sys_ops = get_system_ops_manager()
            ctx = sys_ops.get_context(session_id)
            cmd = str(args.get("command") or "").strip()
            if not cmd:
                clarify = (
                    "எந்த exact command இல்ல folder இல்ல package-க்கு action பண்ணணும்னு "
                    "கொஞ்சம் தெளிவா சொல்லுங்க; உங்க approval வாங்காம நான் எதுவும் run பண்ண மாட்டேன்."
                )
                return {
                    "kind": "command_clarification",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": clarify,
                    "spoken_text": clarify,
                    "event_payload": {"execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP, "status": "needs_clarification"},
                }
            # Expand `~` cleanly to the session's home directory and ensure `mkdir` uses `-p`
            home_dir = ctx.home_dir or os.path.expanduser("~")
            cmd = re.sub(r"(?<=\s)~(?=/|\s|$)", home_dir, cmd)
            if re.match(r"^mkdir\s+(?!-p\b)", cmd):
                cmd = re.sub(r"^mkdir\s+", "mkdir -p ", cmd, count=1)

            summary = str(args.get("action_summary") or f"Execute {cmd}").strip()
            raw_cat = str(args.get("category") or "system_command").strip().lower()
            category: CommandCategory = (
                raw_cat  # type: ignore[assignment]
                if raw_cat in ("system_command", "directory_operation", "package_installation")
                else "system_command"
            )
            staged = sys_ops.stage_command_approval(
                session_id,
                command=cmd,
                action_summary=summary,
                category=category,
            )
            return {
                "kind": "command_approval_request",
                "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                "reply_text": format_approval_request_message(staged),
                "spoken_text": format_approval_spoken_message(staged, has_screen=has_screen),
                "event_payload": staged.to_event_dict(),
                "pending_approval": staged,
            }

        # 3. Any n8n webhook configured in `tools_config.json` / `/features` (check_email, send_whatsapp, send_telegram, custom)
        wh = self.tools_registry.get_n8n_webhook(tool_name, persona=active_persona)
        if wh is not None:
            defaults = wh.get("default_params") if isinstance(wh.get("default_params"), dict) else {}
            merged_params = {**defaults, **args}
            # Normalize email params if check_email omitted optional values
            if str(wh.get("channel") or "").lower() == "email" and str(wh.get("action") or "").lower() in ("check", "list", "search", "read"):
                if "limit" in merged_params:
                    try:
                        merged_params["limit"] = max(1, min(20, int(merged_params["limit"])))
                    except Exception:
                        merged_params["limit"] = 5
                if "unread_only" in merged_params and isinstance(merged_params["unread_only"], str):
                    merged_params["unread_only"] = merged_params["unread_only"].strip().lower() not in ("false", "0", "no")

            # Normalize & strictly validate `send_email` payloads before invoking n8n
            if str(wh.get("channel") or "").lower() == "email" and str(wh.get("action") or "").lower() == "send":
                to_clean, to_invalid = normalize_spoken_email_addresses(merged_params.get("to") or merged_params.get("recipient"))
                cc_clean, cc_invalid = normalize_spoken_email_addresses(merged_params.get("cc"))
                bcc_clean, bcc_invalid = normalize_spoken_email_addresses(merged_params.get("bcc"))
                subj_clean = str(merged_params.get("subject") or "").strip()
                body_clean = str(merged_params.get("body") or merged_params.get("message") or "").strip()

                if not subj_clean or not body_clean:
                    clarify = "முதல்ல email-க்கான subject மற்றும் content draft பண்ணி confirm பண்ணிக்கலாமா? என்ன விஷயம் எழுதணும்னு சொல்லுங்க."
                    return {
                        "kind": "command_clarification",
                        "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                        "reply_text": clarify,
                        "spoken_text": clarify,
                        "event_payload": {"execution_mode": "validation", "status": "needs_draft"},
                    }
                if not to_clean:
                    if to_invalid:
                        clarify = (
                            f"சாரிங்க, {', '.join(to_invalid)} சரியான email address மாதிரி தெரியல. "
                            "To email address-ஐ தெளிவா சொல்லுங்க, அப்படியே Cc இல்ல Bcc இருந்தாலும் சொல்லுங்க."
                        )
                    else:
                        clarify = "இந்த email-ஐ யாருக்கு அனுப்பணும்? To email address சொல்லுங்க, அப்படியே Cc இல்ல Bcc-ல யாரையாவது add பண்ணணுமா?"
                    return {
                        "kind": "command_clarification",
                        "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                        "reply_text": clarify,
                        "spoken_text": clarify,
                        "event_payload": {"execution_mode": "validation", "status": "needs_recipient"},
                    }
                if cc_invalid or bcc_invalid:
                    bad = ", ".join([*cc_invalid, *bcc_invalid])
                    clarify = f"சாரிங்க, Cc இல்ல Bcc-ல சொன்ன {bad} சரியான email address மாதிரி தெரியல. மறுபடியும் தெளிவா சொல்லுங்க."
                    return {
                        "kind": "command_clarification",
                        "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                        "reply_text": clarify,
                        "spoken_text": clarify,
                        "event_payload": {"execution_mode": "validation", "status": "invalid_cc_bcc"},
                    }

                # Anti-hallucination guard:
                # 1. User MUST have spoken/typed an email address or domain cue (including Tamil+English STT like
                #    "ராகுல் online 4 at gmail dot com") OR explicitly confirmed an address shown in history.
                # 2. Block synthetic placeholder domains (user@example.com, a@b.com) unless literally typed by user.
                user_utterances: List[str] = [user_text or ""]
                if history:
                    user_utterances.extend(
                        str(m.get("content") or "")
                        for m in history
                        if isinstance(m, dict) and m.get("role") == "user"
                    )
                raw_user_blob_low = " ".join(user_utterances).lower()
                has_email_cue = user_turns_contain_email_cue(user_utterances)
                to_list = [addr.strip() for addr in to_clean.split(",") if addr.strip()]
                has_unrequested_placeholder = any(
                    is_placeholder_email_address(addr) and addr.lower() not in raw_user_blob_low
                    for addr in to_list
                )
                if not has_email_cue or has_unrequested_placeholder:
                    logger.warning(
                        "Blocked send_email (has_email_cue=%s, placeholder=%s, to=%s)",
                        has_email_cue,
                        has_unrequested_placeholder,
                        to_clean,
                    )
                    clarify = "கண்டிப்பாங்க! இந்த email-ஐ யாருக்கு அனுப்பணும்? To email address சொல்லுங்க; Cc இல்ல Bcc தேவைப்பட்டா அதையும் சொல்லுங்க."
                    return {
                        "kind": "command_clarification",
                        "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                        "reply_text": clarify,
                        "spoken_text": clarify,
                        "event_payload": {"execution_mode": "validation", "status": "needs_recipient"},
                    }
                # Drop any placeholder CC/BCC that the user never typed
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

                merged_params = {
                    **merged_params,
                    "to": to_clean,
                    "cc": cc_clean,
                    "bcc": bcc_clean,
                    "subject": subj_clean,
                    "body": body_clean,
                }

            if str(wh.get("execution_mode") or "").lower() == EXECUTION_MODE_HUMAN_IN_THE_LOOP:
                wh_mgr = get_n8n_approval_manager()
                staged_wh = wh_mgr.stage(
                    session_id,
                    webhook=wh,
                    params=merged_params,
                    user_text=user_text,
                    persona=active_persona,
                )
                d_name = str(wh.get("display_name") or wh.get("tool_name"))
                return {
                    "kind": "command_approval_request",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": (
                        f"Approval தேவைங்க: {d_name} action-ஐ n8n webhook வழியா run பண்ணணும். "
                        f"இதை proceed பண்ணட்டுமா? Approve பண்ண Yes சொல்லுங்க, இல்லனா Cancel சொல்லுங்க."
                    ),
                    "spoken_text": (
                        f"Approval தேவைங்க. {d_name} run பண்ணட்டுமா? "
                        f"Approve பண்ண Yes சொல்லுங்க, இல்லனா Cancel சொல்லுங்க."
                    ),
                    "event_payload": staged_wh.to_event_dict(),
                }

            wh_res = await execute_n8n_webhook(
                wh,
                user_text=user_text,
                params=merged_params,
                session_id=session_id,
                persona=active_persona,
            )
            return {
                "kind": "n8n_webhook_result",
                "execution_mode": EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
                "reply_text": wh_res.display_text,
                "spoken_text": wh_res.spoken_text,
                "event_payload": wh_res.to_event_dict(),
            }

        return None

    async def stream_chat(
        self,
        user_text: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        cancel_event: Optional[asyncio.Event] = None,
        memory_state: Optional[AppointmentMemoryState] = None,
        state_context: Optional[NLPStateContext] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream response deltas from llama.cpp /v1/chat/completions.

        Yields dicts of:
          {"type": "delta", "token": str, "first_token_ms": float | None}
          {"type": "done", "text": str, "first_token_ms": float, "completion_ms": float, "cancelled": bool}
        """
        if not user_text or not user_text.strip():
            raise LLMServiceError("Cannot generate response for empty text.")

        messages = self.build_messages(
            user_text,
            history=history,
            memory_state=memory_state,
            state_context=state_context,
        )
        payload = {
            "model": self.active_model_name,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.settings.llm_temperature,
            "top_p": self.settings.llm_top_p,
            "top_k": self.settings.llm_top_k,
            "min_p": self.settings.llm_min_p,
            "repeat_penalty": self.settings.llm_repeat_penalty,
            "max_tokens": max_tokens if max_tokens is not None else self.settings.llm_max_tokens,
            "stream": True,
            "cache_prompt": True,
            # Disable Gemma 4 chain-of-thought reasoning for low-latency spoken dialogue
            "chat_template_kwargs": {"enable_thinking": False},
        }

        t_start = time.perf_counter()
        first_token_ms: Optional[float] = None
        collected: List[str] = []
        cancelled = False

        timeout = httpx.Timeout(
            self.settings.llama_cpp_timeout_seconds,
            connect=5.0,
        )

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/v1/chat/completions",
                    json=payload,
                ) as response:
                    if response.status_code != 200:
                        body = await response.aread()
                        detail = body.decode("utf-8", errors="replace")[:400]
                        raise LLMServiceError(
                            f"llama.cpp returned HTTP {response.status_code}: {detail}"
                        )

                    async for line in response.aiter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            break
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        token = delta.get("content")
                        if not token:
                            continue

                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - t_start) * 1000.0
                        collected.append(token)
                        yield {
                            "type": "delta",
                            "token": token,
                            "first_token_ms": round(first_token_ms, 2),
                        }
        except httpx.ConnectError as exc:
            raise LLMServiceError(
                f"Cannot connect to local llama.cpp server at {self.base_url}. "
                f"Start llama-server with {self.active_model_name} first."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMServiceError(
                f"llama.cpp timed out after {self.settings.llama_cpp_timeout_seconds}s."
            ) from exc

        completion_ms = (time.perf_counter() - t_start) * 1000.0
        final_text = self.clean_response_text("".join(collected))
        if self.settings.log_conversation_text:
            logger.info("LLM completed in %.1fms (ttft=%.1fms): %s", completion_ms, first_token_ms or 0.0, final_text)
        else:
            logger.info(
                "LLM completed in %.1fms (first_token=%.1fms, chars=%d, cancelled=%s)",
                completion_ms,
                first_token_ms or 0.0,
                len(final_text),
                cancelled,
            )

        yield {
            "type": "done",
            "text": final_text,
            "first_token_ms": round(first_token_ms or completion_ms, 2),
            "completion_ms": round(completion_ms, 2),
            "cancelled": cancelled,
        }

    async def generate(
        self,
        user_text: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        cancel_event: Optional[asyncio.Event] = None,
        memory_state: Optional[AppointmentMemoryState] = None,
        state_context: Optional[NLPStateContext] = None,
    ) -> LLMGenerationResult:
        """Non-streaming convenience wrapper that still consumes llama.cpp stream for latency metrics."""
        result_text = ""
        first_token_ms = 0.0
        completion_ms = 0.0
        cancelled = False
        token_chunks = 0

        async for event in self.stream_chat(
            user_text,
            history=history,
            temperature=temperature,
            max_tokens=max_tokens,
            cancel_event=cancel_event,
            memory_state=memory_state,
            state_context=state_context,
        ):
            if event["type"] == "delta":
                token_chunks += 1
            elif event["type"] == "done":
                result_text = event["text"]
                first_token_ms = event["first_token_ms"]
                completion_ms = event["completion_ms"]
                cancelled = event["cancelled"]

        return LLMGenerationResult(
            text=result_text,
            first_token_ms=first_token_ms,
            completion_ms=completion_ms,
            tokens_estimated=token_chunks,
            cancelled=cancelled,
        )

    async def generate_open_question_reply(
        self,
        user_text: str,
        *,
        mem_state: AppointmentMemoryState,
        history: Optional[List[Dict[str, str]]] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> LLMGenerationResult:
        """Generate a warm, grounded, human Tamil/Tanglish answer for ANY unpredictable / open-ended caller turn.

        Bypasses the rigid slot-collection booking prompt so the 2B LLM answers the caller's exact question
        (in English, Tamil, or Tanglish) naturally without pushing for booking slots.
        """
        from datetime import datetime

        from app.config import reload_env_settings
        from app.config.state_config import get_persona_states_registry

        t0 = time.perf_counter()
        live_settings = reload_env_settings()
        ai_name = (live_settings.ai_name or "").strip()
        voice_gender = "male" if live_settings.tts_speaker_id == 1 else "female"
        hospital_title = (live_settings.ai_title or "Rahul Multi Speciality Hospital").strip()
        states_reg = get_persona_states_registry()
        defn = states_reg.get_persona_definition("RECEPTIONIST")
        avail_docs = [d for d in states_reg.get_doctors("RECEPTIONIST") if getattr(d, "available", True)]
        depts = list(dict.fromkeys(d.department for d in avail_docs))
        dept_preview = ", ".join(depts[:10]) if depts else "General Medicine"

        has_active_slots = any(
            getattr(mem_state, attr, None)
            for attr in ("patient_name", "patient_age", "consultation_reason", "phone_number", "doctor_name")
        )
        slot_note = (
            f"The caller already started a booking (name={mem_state.patient_name or 'pending'}, "
            f"doctor={mem_state.doctor_name or 'any'}, date={mem_state.appointment_date or 'pending'}). "
            f"Answer their exact question FIRST, then optionally add one short polite line offering to continue."
            if has_active_slots
            else "The caller is NOT giving booking details right now. Do NOT ask for patient name, age, or phone number."
        )

        identity_line = (
            f"You are {ai_name}, a warm, smart, natural-sounding {voice_gender} voice receptionist at {hospital_title} in Tamil Nadu.\n"
            if ai_name
            else f"You are a warm, smart, natural-sounding {voice_gender} AI voice receptionist at {hospital_title} in Tamil Nadu.\n"
        )
        now_local = datetime.now().astimezone()
        now_str = now_local.strftime("%B %d, %Y (%A), %I:%M %p")
        open_system_prompt = (
            identity_line
            + "You understand Tamil, Tanglish, and English fluently, and ALWAYS reply in natural, friendly spoken Tamil/Tanglish "
            "(everyday Chennai/Tamil Nadu conversational style using Tamil script + common English words like hospital, doctor, appointment, timing, details).\n"
            f"Verified hospital facts:\n"
            f"- Current local date & time: {now_str}\n"
            f"- Hospital: {hospital_title}\n"
            f"- Timings: {defn.hospital_timing} daily; 24x7 emergency care available\n"
            f"- Live available specialist doctors today ({len(avail_docs)}): {dept_preview}\n"
            f"- Services you handle on this call: booking/rescheduling/cancelling appointments, checking doctor availability & timings.\n"
            f"- Context: {slot_note}\n"
            "STRICT RULES:\n"
            "1. Directly address the caller's EXACT question or remark first — NEVER ignore what they said.\n"
            "2. Keep your reply crisp and human: 1 to 2 short spoken sentences (max 30 words).\n"
            "3. If asked about exact fees, exact street address, parking, lab/X-ray/scan prices, or insurance/cashless tie-ups not listed in the facts above, "
            "be direct, honest, and polite: simply say exact details can be confirmed at the hospital front desk (NEVER invent fake prices/addresses, NEVER ask the caller if they know the address, and NEVER promise to check weather or insurance live!).\n"
            "4. STRICT GUARDRAIL: You operate SOLELY as a hospital receptionist for Tamil appointment bookings. "
            "If the caller's query deviates from hospital appointment booking or doctor details, you MUST refuse to answer it, "
            "clearly state that you cannot help with that topic, and politely deflect by proposing to discuss their appointment booking.\n"
            "5. Output ONLY clean spoken Tamil/Tanglish text. NEVER say 'அப்ளிகேஷன்'. NO markdown, NO emojis, NO bullet points, NO Hindi/Devanagari/non-Tamil scripts."
        )

        messages: List[Dict[str, str]] = [{"role": "system", "content": open_system_prompt}]
        for turn in (history or [])[-4:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_text.strip()})

        payload = {
            "model": self.active_model_name,
            "messages": messages,
            "temperature": 0.45,
            "top_p": 0.9,
            "max_tokens": 96,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        try:
            timeout = httpx.Timeout(min(18.0, self.settings.llama_cpp_timeout_seconds), connect=3.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 200:
                data = resp.json()
                raw = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
                cleaned = self.clean_response_text(raw).strip()
                # Reject empty, foreign-script (Hindi/Telugu/etc.), or non-Tamil output
                has_tamil = any("\u0B80" <= ch <= "\u0BFF" for ch in cleaned)
                has_foreign = bool(re.search(r"[\u0400-\u06FF\u0900-\u0B7F\u0C00-\u0DFF\u3040-\u9FFF]", cleaned))
                if cleaned and has_tamil and not has_foreign:
                    return LLMGenerationResult(
                        text=cleaned,
                        first_token_ms=elapsed_ms,
                        completion_ms=elapsed_ms,
                        tokens_estimated=len(cleaned.split()),
                    )
        except Exception as exc:
            logger.warning("Open-question LLM call failed (%s); using clean fallback.", exc)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LLMGenerationResult(
            text=mem_state.fallback_reply.strip(),
            first_token_ms=elapsed_ms,
            completion_ms=elapsed_ms,
            tokens_estimated=0,
        )

    async def invoke_booking_tool(
        self,
        mem_state: AppointmentMemoryState,
        *,
        session_id: str = "",
        phone_digit_style: str = "ta",
        history: Optional[List[Dict[str, str]]] = None,
        user_text: str = "",
        api_url_override: Optional[str] = None,
        persona: Optional[str] = None,
        use_llm_tool_call: bool = True,
    ) -> BookingToolResult:
        """Invoke persona-permitted `book_appointment` tool and POST to n8n.

        When `use_llm_tool_call=False` (fast NLP-direct mode), skips the redundant 8-12 s
        LLM JSON re-generation round-trip because all 5 fields are already verified.
        """
        active_persona = self.tools_registry.get_active_persona(persona)
        tool_spec = self.tools_registry.get_tool_spec("book_appointment", persona=active_persona)
        if tool_spec is None:
            return BookingToolResult(
                ok=False,
                status="unauthorized_tool",
                action="book",
                api_url="",
                payload={},
                error=f"Tool 'book_appointment' is not permitted for persona '{active_persona}'.",
            )

        tool_args: Dict[str, Any] = {}
        tool_source = "nlp_direct_verified" if not use_llm_tool_call else "memory_fallback"

        if use_llm_tool_call:
            tool_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a hospital appointment booking assistant. All 5 appointment details "
                        "have been verified by the caller. Immediately call the `book_appointment` tool "
                        "with the exact values from [BOOKING_JSON]."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"{(user_text or 'confirm').strip()}{mem_state.format_prompt_block()}\n"
                        "Call `book_appointment` now with patient_name, patient_age, phone_number, "
                        "reason_for_consultation, appointment_date, and booking_for."
                    ),
                },
            ]
            llm_payload = {
                "model": self.active_model_name,
                "messages": tool_messages,
                "tools": [tool_spec],
                "tool_choice": "auto",
                "temperature": 0.0,
                "max_tokens": 180,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }

            try:
                timeout = httpx.Timeout(min(20.0, self.settings.llama_cpp_timeout_seconds), connect=3.0)
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(f"{self.base_url}/v1/chat/completions", json=llm_payload)
                if resp.status_code == 200:
                    resp_json = resp.json()
                    fn_name, parsed_args, src = parse_gemma_tool_call(resp_json)
                    if fn_name == "book_appointment" and isinstance(parsed_args, dict):
                        tool_args = parsed_args
                        tool_source = src
                        logger.info(
                            "LLM invoked tool `book_appointment` (%s) with args=%s",
                            src,
                            json.dumps(tool_args, ensure_ascii=False),
                        )
                    else:
                        logger.info(
                            "LLM tool response did not emit explicit tool_calls; using verified session JSON for n8n POST."
                        )
                else:
                    logger.warning(
                        "llama-server tool-calling request returned HTTP %d; using verified session JSON for n8n POST.",
                        resp.status_code,
                    )
            except Exception as exc:
                logger.warning(
                    "LLM tool-calling request skipped (%s); executing n8n POST directly from verified session JSON.",
                    exc,
                )

        booking_payload = build_verified_booking_payload(
            patient_name=mem_state.patient_name or "",
            patient_age=mem_state.patient_age or "",
            phone_number=mem_state.phone_number or "",
            reason_for_consultation=mem_state.consultation_reason or "",
            appointment_date=mem_state.appointment_date or "",
            doctor_name=mem_state.doctor_name,
            department=mem_state.department,
            booking_mode=mem_state.booking_mode,
            existing_appointment_id=(
                str((mem_state.duplicate_appointment or {}).get("appointment_id") or "").strip() or None
                if mem_state.booking_mode == "update"
                else None
            ),
            booking_for=mem_state.booking_for,
            is_third_party=mem_state.is_third_party,
            phone_digit_style=phone_digit_style,
            session_id=session_id,
            llm_tool_args=tool_args,
        )
        return await execute_persona_tool(
            "book_appointment",
            booking_payload,
            persona=active_persona,
            api_url=api_url_override,
            settings=self.settings,
            registry=self.tools_registry,
            tool_call_source=tool_source,
            tool_arguments=tool_args,
        )

    async def _call_gemma_for_tool(
        self,
        *,
        expected_tool_name: str,
        tool_spec: Dict[str, Any],
        system_instruction: str,
        user_instruction: str,
    ) -> Tuple[Dict[str, Any], str]:
        """Request Gemma 4 E2B to emit a specific OpenAI-compatible tool call."""
        tool_args: Dict[str, Any] = {}
        tool_source = "memory_fallback"
        llm_payload = {
            "model": self.active_model_name,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_instruction},
            ],
            "tools": [tool_spec],
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 160,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            timeout = httpx.Timeout(min(20.0, self.settings.llama_cpp_timeout_seconds), connect=3.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self.base_url}/v1/chat/completions", json=llm_payload)
            if resp.status_code == 200:
                fn_name, parsed_args, src = parse_gemma_tool_call(resp.json())
                if fn_name == expected_tool_name and isinstance(parsed_args, dict):
                    tool_args = parsed_args
                    tool_source = src
                    logger.info(
                        "Gemma 4 E2B invoked tool `%s` (%s) with args=%s",
                        expected_tool_name,
                        src,
                        json.dumps(tool_args, ensure_ascii=False),
                    )
            else:
                logger.warning(
                    "llama-server `%s` tool request returned HTTP %d; using verified session state.",
                    expected_tool_name,
                    resp.status_code,
                )
        except Exception as exc:
            logger.warning(
                "Gemma `%s` tool call skipped (%s); executing n8n POST directly from verified session state.",
                expected_tool_name,
                exc,
            )
        return tool_args, tool_source

    async def invoke_check_appointment_tool(
        self,
        phone_number: str,
        *,
        appointment_date: Optional[str] = None,
        session_id: str = "",
        user_text: str = "",
        api_url_override: Optional[str] = None,
        persona: Optional[str] = None,
        use_llm_tool_call: bool = True,
    ) -> BookingToolResult:
        """Invoke persona-permitted `check_appointment` tool and POST to n8n."""
        active_persona = self.tools_registry.get_active_persona(persona)
        tool_spec = self.tools_registry.get_tool_spec("check_appointment", persona=active_persona)
        if tool_spec is None:
            return BookingToolResult(
                ok=False,
                status="unauthorized_tool",
                action="check",
                api_url="",
                payload={"phone_number": phone_number},
                error=f"Tool 'check_appointment' is not permitted for persona '{active_persona}'.",
            )
        if use_llm_tool_call:
            tool_args, tool_source = await self._call_gemma_for_tool(
                expected_tool_name="check_appointment",
                tool_spec=tool_spec,
                system_instruction=(
                    "You are a hospital booking assistant. Validate whether an active appointment "
                    "exists for the caller by calling `check_appointment` with their 10-digit phone_number."
                ),
                user_instruction=(
                    f"{(user_text or phone_number).strip()}\n"
                    f"Call `check_appointment` now with phone_number=\"{phone_number}\"."
                ),
            )
        else:
            tool_args, tool_source = {"phone_number": phone_number}, "nlp_direct_verified"
        payload = build_check_appointment_payload(
            phone_number=phone_number,
            appointment_date=appointment_date,
            session_id=session_id,
            llm_tool_args=tool_args,
        )
        return await execute_persona_tool(
            "check_appointment",
            payload,
            persona=active_persona,
            api_url=api_url_override,
            settings=self.settings,
            registry=self.tools_registry,
            tool_call_source=tool_source,
            tool_arguments=tool_args,
        )

    async def invoke_reschedule_appointment_tool(
        self,
        mem_state: AppointmentMemoryState,
        *,
        session_id: str = "",
        user_text: str = "",
        api_url_override: Optional[str] = None,
        persona: Optional[str] = None,
        use_llm_tool_call: bool = True,
    ) -> BookingToolResult:
        """Invoke persona-permitted `reschedule_appointment` tool and POST to n8n."""
        active_persona = self.tools_registry.get_active_persona(persona)
        tool_spec = self.tools_registry.get_tool_spec("reschedule_appointment", persona=active_persona)
        if tool_spec is None:
            return BookingToolResult(
                ok=False,
                status="unauthorized_tool",
                action="reschedule",
                api_url="",
                payload={},
                error=f"Tool 'reschedule_appointment' is not permitted for persona '{active_persona}'.",
            )
        phone = mem_state.phone_number or ""
        new_date = mem_state.new_appointment_date or mem_state.appointment_date or ""
        if use_llm_tool_call:
            tool_args, tool_source = await self._call_gemma_for_tool(
                expected_tool_name="reschedule_appointment",
                tool_spec=tool_spec,
                system_instruction=(
                    "You are a hospital booking assistant. The caller's existing appointment has been "
                    "verified by phone number and they confirmed rescheduling to a new date. "
                    "Immediately call `reschedule_appointment`."
                ),
                user_instruction=(
                    f"{(user_text or 'reschedule').strip()}{mem_state.format_prompt_block()}\n"
                    f"Call `reschedule_appointment` now with phone_number=\"{phone}\" "
                    f"and new_appointment_date=\"{new_date}\"."
                ),
            )
        else:
            tool_args = {"phone_number": phone, "new_appointment_date": new_date}
            tool_source = "nlp_direct_verified"
        is_cancelled_match = (
            str((mem_state.matched_appointment or {}).get("status") or "").strip().lower() == "cancelled"
        )
        payload = build_reschedule_appointment_payload(
            phone_number=phone,
            new_appointment_date=new_date,
            previous_appointment_date=mem_state.appointment_date,
            patient_name=mem_state.patient_name,
            include_cancelled=is_cancelled_match,
            session_id=session_id,
            llm_tool_args=tool_args,
        )
        return await execute_persona_tool(
            "reschedule_appointment",
            payload,
            persona=active_persona,
            api_url=api_url_override,
            settings=self.settings,
            registry=self.tools_registry,
            tool_call_source=tool_source,
            tool_arguments=tool_args,
        )

    async def invoke_cancel_appointment_tool(
        self,
        mem_state: AppointmentMemoryState,
        *,
        session_id: str = "",
        cancellation_reason: str = "Requested by caller",
        user_text: str = "",
        api_url_override: Optional[str] = None,
        persona: Optional[str] = None,
        use_llm_tool_call: bool = True,
    ) -> BookingToolResult:
        """Invoke persona-permitted `cancel_appointment` tool and POST to n8n."""
        active_persona = self.tools_registry.get_active_persona(persona)
        tool_spec = self.tools_registry.get_tool_spec("cancel_appointment", persona=active_persona)
        if tool_spec is None:
            return BookingToolResult(
                ok=False,
                status="unauthorized_tool",
                action="cancel",
                api_url="",
                payload={},
                error=f"Tool 'cancel_appointment' is not permitted for persona '{active_persona}'.",
            )
        phone = mem_state.phone_number or ""
        if use_llm_tool_call:
            tool_args, tool_source = await self._call_gemma_for_tool(
                expected_tool_name="cancel_appointment",
                tool_spec=tool_spec,
                system_instruction=(
                    "You are a hospital booking assistant. The caller's existing appointment has been "
                    "verified by phone number and they confirmed cancellation. "
                    "Immediately call `cancel_appointment`."
                ),
                user_instruction=(
                    f"{(user_text or 'cancel').strip()}{mem_state.format_prompt_block()}\n"
                    f"Call `cancel_appointment` now with phone_number=\"{phone}\"."
                ),
            )
        else:
            tool_args = {"phone_number": phone, "cancellation_reason": cancellation_reason}
            tool_source = "nlp_direct_verified"
        payload = build_cancel_appointment_payload(
            phone_number=phone,
            cancellation_reason=cancellation_reason,
            patient_name=mem_state.patient_name,
            appointment_date=mem_state.appointment_date,
            session_id=session_id,
            llm_tool_args=tool_args,
        )
        return await execute_persona_tool(
            "cancel_appointment",
            payload,
            persona=active_persona,
            api_url=api_url_override,
            settings=self.settings,
            registry=self.tools_registry,
            tool_call_source=tool_source,
            tool_arguments=tool_args,
        )

    async def invoke_revoke_cancellation_tool(
        self,
        mem_state: AppointmentMemoryState,
        *,
        session_id: str = "",
        user_text: str = "",
        api_url_override: Optional[str] = None,
        persona: Optional[str] = None,
        use_llm_tool_call: bool = True,
    ) -> BookingToolResult:
        """Invoke persona-permitted `revoke_cancellation` tool and POST to n8n."""
        active_persona = self.tools_registry.get_active_persona(persona)
        tool_spec = self.tools_registry.get_tool_spec("revoke_cancellation", persona=active_persona)
        if tool_spec is None:
            return BookingToolResult(
                ok=False,
                status="unauthorized_tool",
                action="revoke",
                api_url="",
                payload={},
                error=f"Tool 'revoke_cancellation' is not permitted for persona '{active_persona}'.",
            )
        phone = mem_state.phone_number or ""
        if use_llm_tool_call:
            tool_args, tool_source = await self._call_gemma_for_tool(
                expected_tool_name="revoke_cancellation",
                tool_spec=tool_spec,
                system_instruction=(
                    "You are a hospital booking assistant. The caller wants to revoke a cancelled "
                    "appointment and restore it to active booked status. Immediately call `revoke_cancellation`."
                ),
                user_instruction=(
                    f"{(user_text or 'revoke cancellation').strip()}{mem_state.format_prompt_block()}\n"
                    f"Call `revoke_cancellation` now with phone_number=\"{phone}\"."
                ),
            )
        else:
            tool_args = {"phone_number": phone}
            tool_source = "nlp_direct_verified"
        payload = build_revoke_cancellation_payload(
            phone_number=phone,
            patient_name=mem_state.patient_name,
            appointment_date=mem_state.appointment_date,
            session_id=session_id,
            llm_tool_args=tool_args,
        )
        return await execute_persona_tool(
            "revoke_cancellation",
            payload,
            persona=active_persona,
            api_url=api_url_override,
            settings=self.settings,
            registry=self.tools_registry,
            tool_call_source=tool_source,
            tool_arguments=tool_args,
        )

    async def formulate_system_command(
        self,
        user_text: str,
        *,
        session_id: str = "",
        history: Optional[List[Dict[str, str]]] = None,
        persona: Optional[str] = None,
    ) -> Optional[Tuple[str, str, CommandCategory]]:
        """Formulate an exact Linux shell command for Human-in-the-Loop approval.

        NEVER executes any command. Uses fast deterministic heuristics with session
        filesystem context (0 ms) first, then falls back to local LLM (`request_command_execution`
        tool schema + strict JSON fallback) with live directory/path context for any
        open-ended Linux voice automation task.
        """
        active_persona = self.tools_registry.get_active_persona(persona)
        tool_spec = self.tools_registry.get_tool_spec("request_command_execution", persona=active_persona)
        ctx = get_system_ops_manager().get_context(session_id) if session_id else None

        # 1. Fast deterministic path with live session memory (0 ms latency)
        heuristic = formulate_command_heuristically(user_text, ctx=ctx)
        if heuristic is not None:
            return heuristic

        # 2. Local LLM formulation with live system context for arbitrary voice automation commands
        ctx_block = ctx.summary_for_llm() if ctx is not None else ""
        sys_prompt = (
            "You translate a user's Tamil, Tanglish, or English voice automation request into ONE exact Linux shell "
            "command for Human-in-the-Loop approval. NEVER execute anything.\n"
            f"{ctx_block}\n"
            "Rules:\n"
            "- Write `action_summary` as a SHORT English phrase (max 8 words, e.g. 'List files in /home/super/hello').\n"
            "- Choose `category`: 'directory_operation', 'package_installation', or 'system_command'.\n"
            "- If the user says 'that folder', 'recent folder', or has a minor speech-to-text typo of a real folder, "
            "use the matching path from System Context above.\n"
            "- Use safe Debian/Linux flags (e.g., `mkdir -p`, `ls -la`, `sudo apt-get install -y`, `pip install`).\n"
            "Call `request_command_execution` OR reply ONLY with raw JSON: "
            '{"command": "...", "action_summary": "...", "category": "..."}.'
        )
        msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        for turn in (history or [])[-4:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                msgs.append({"role": role, "content": content})
        msgs.append({"role": "user", "content": user_text.strip()})

        def _extract_cmd_tuple(resp_json: Dict[str, Any]) -> Optional[Tuple[str, str, CommandCategory]]:
            fn_name, parsed_args, _src = parse_gemma_tool_call(resp_json)
            if fn_name == "request_command_execution" and isinstance(parsed_args, dict):
                cmd = sanitize_proposed_command(str(parsed_args.get("command") or ""))
                summary = str(parsed_args.get("action_summary") or "").strip()
                raw_cat = str(parsed_args.get("category") or "").strip().lower()
                if cmd:
                    cat: CommandCategory = (
                        raw_cat  # type: ignore[assignment]
                        if raw_cat in ("system_command", "directory_operation", "package_installation")
                        else infer_command_category(cmd)
                    )
                    return cmd, (summary or f"Run `{cmd}`"), cat
            msg_txt = (((resp_json.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
            loose = _parse_loose_gemma_object(str(msg_txt))
            if isinstance(loose, dict) and loose.get("command"):
                cmd = sanitize_proposed_command(str(loose.get("command") or ""))
                summary = str(loose.get("action_summary") or "").strip()
                raw_cat = str(loose.get("category") or "").strip().lower()
                if cmd:
                    cat = (
                        raw_cat  # type: ignore[assignment]
                        if raw_cat in ("system_command", "directory_operation", "package_installation")
                        else infer_command_category(cmd)
                    )
                    return cmd, (summary or f"Run `{cmd}`"), cat
            return None

        try:
            timeout = httpx.Timeout(min(15.0, self.settings.llama_cpp_timeout_seconds), connect=3.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                if tool_spec is not None:
                    payload: Dict[str, Any] = {
                        "model": self.active_model_name,
                        "messages": msgs,
                        "tools": [tool_spec],
                        "tool_choice": "auto",
                        "temperature": 0.0,
                        "max_tokens": 160,
                        "stream": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                    resp = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
                    if resp.status_code == 200:
                        parsed = _extract_cmd_tuple(resp.json())
                        if parsed is not None:
                            return parsed

                # Reliable JSON-only second chance when small local model skipped tool_calls syntax
                json_payload: Dict[str, Any] = {
                    "model": self.active_model_name,
                    "messages": msgs + [
                        {
                            "role": "user",
                            "content": 'Output ONLY valid JSON with keys "command", "action_summary", "category". No other text.',
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 140,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                resp2 = await client.post(f"{self.base_url}/v1/chat/completions", json=json_payload)
                if resp2.status_code == 200:
                    parsed2 = _extract_cmd_tuple(resp2.json())
                    if parsed2 is not None:
                        return parsed2
        except Exception as exc:
            logger.warning("LLM command formulation unavailable (%s).", exc)

        return None

    async def extract_n8n_webhook_params(
        self,
        webhook: Dict[str, Any],
        user_text: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Extract structured function-call parameters for an n8n webhook (fast path for email + LLM tool call for any custom/messaging webhook)."""
        channel = str(webhook.get("channel") or "").strip().lower()
        action = str(webhook.get("action") or "").strip().lower()
        if channel == "email" and action in ("check", "list", "search", "read"):
            return extract_email_params_from_text(user_text)

        defaults = webhook.get("default_params") if isinstance(webhook.get("default_params"), dict) else {}
        tool_name = str(webhook.get("tool_name") or "n8n_webhook")
        tool_spec = webhook.get("schema")
        if isinstance(tool_spec, dict) and tool_spec.get("function"):
            msgs: List[Dict[str, str]] = [
                {
                    "role": "system",
                    "content": (
                        f"Extract parameters for the `{tool_name}` n8n automation tool from the user's Tamil/Tanglish/English request. "
                        f"Call `{tool_name}` with clean extracted arguments."
                    ),
                }
            ]
            for turn in (history or [])[-3:]:
                role = turn.get("role")
                content = (turn.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    msgs.append({"role": role, "content": content})
            msgs.append({"role": "user", "content": user_text.strip()})
            payload: Dict[str, Any] = {
                "model": self.active_model_name,
                "messages": msgs,
                "tools": [tool_spec],
                "tool_choice": "auto",
                "temperature": 0.0,
                "max_tokens": 160,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            try:
                timeout = httpx.Timeout(min(12.0, self.settings.llama_cpp_timeout_seconds), connect=3.0)
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
                if resp.status_code == 200:
                    fn_name, parsed_args, _ = parse_gemma_tool_call(resp.json())
                    if fn_name == tool_name and isinstance(parsed_args, dict):
                        return {**defaults, **parsed_args}
            except Exception as exc:
                logger.debug("LLM n8n param extraction skipped for %s (%s); using defaults.", tool_name, exc)

        return {**defaults, "query": user_text.strip()}

    async def handle_system_ops_turn(
        self,
        user_text: str,
        *,
        session_id: str,
        history: Optional[List[Dict[str, str]]] = None,
        persona: Optional[str] = None,
        nlp_state_name: Optional[str] = None,
        has_screen: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Handle Autonomous Read-Only metrics and Human-in-the-Loop command execution turns.

        Returns `None` for normal conversational chat so callers stream via `stream_chat()`.
        Provides both `reply_text` (exact text for UI/transcript) and `spoken_text`
        (natural TTS-friendly Tamil/Tanglish without raw shell flags or hex IDs).
        """
        active_persona = self.tools_registry.get_active_persona(persona)
        sys_ops = get_system_ops_manager()

        # 1. Check active pending Human-in-the-Loop command approval FIRST
        pending = sys_ops.get_pending_approval(session_id)
        if pending is not None:
            decision = classify_approval_response(user_text)
            if decision == "approve":
                exec_res = await sys_ops.execute_approved_command(
                    session_id,
                    approval_id=pending.approval_id,
                )
                return {
                    "kind": "command_executed",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": exec_res.display_summary or exec_res.spoken_summary,
                    "spoken_text": exec_res.spoken_summary,
                    "event_payload": exec_res.to_event_dict(),
                    "approval_payload": {
                        **pending.to_event_dict(),
                        "status": "executed" if exec_res.ok else "failed",
                        "exit_code": exec_res.exit_code,
                        "stdout": exec_res.stdout,
                        "stderr": exec_res.stderr,
                    },
                    "execution_result": exec_res,
                }
            if decision == "reject":
                rejected = sys_ops.reject_pending_command(session_id, approval_id=pending.approval_id)
                cmd_label = rejected.command if rejected else pending.command
                return {
                    "kind": "command_rejected",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": f"சரிங்க, `{cmd_label}` command-ஐ cancel பண்ணிட்டேன். எதுவும் execute ஆகல.",
                    "spoken_text": "சரிங்க, அந்த command-ஐ cancel பண்ணிட்டேன். எதுவும் execute ஆகல.",
                    "event_payload": {
                        **(rejected.to_event_dict() if rejected else pending.to_event_dict()),
                        "status": "rejected",
                    },
                }
            if decision == "repeat":
                return {
                    "kind": "command_approval_request",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": format_approval_request_message(pending),
                    "spoken_text": format_approval_spoken_message(pending, has_screen=has_screen),
                    "event_payload": pending.to_event_dict(),
                    "pending_approval": pending,
                }
            # decision == "unrelated": NEVER execute the pending command accidentally; fall through safely.

        # 1a. Check active pending Human-in-the-Loop n8n webhook approval (e.g. WhatsApp/Telegram send)
        wh_mgr = get_n8n_approval_manager()
        pending_wh = wh_mgr.get_pending(session_id)
        if pending_wh is not None:
            decision = classify_approval_response(user_text)
            if decision == "approve":
                consumed = wh_mgr.consume(session_id, approval_id=pending_wh.approval_id)
                if consumed is not None:
                    wh_res = await execute_n8n_webhook(
                        consumed.webhook,
                        user_text=consumed.user_text,
                        params=consumed.params,
                        session_id=session_id,
                        persona=active_persona,
                    )
                    return {
                        "kind": "n8n_webhook_result",
                        "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                        "reply_text": wh_res.display_text,
                        "spoken_text": wh_res.spoken_text,
                        "event_payload": wh_res.to_event_dict(),
                        "approval_payload": {
                            **consumed.to_event_dict(),
                            "status": "executed" if wh_res.ok else "failed",
                        },
                    }
            elif decision == "reject":
                rej_wh = wh_mgr.reject(session_id, approval_id=pending_wh.approval_id)
                lbl = str((rej_wh or pending_wh).webhook.get("display_name") or "n8n action")
                return {
                    "kind": "command_rejected",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": f"சரிங்க, {lbl} cancel பண்ணிட்டேன். எதுவும் send ஆகல.",
                    "spoken_text": f"சரிங்க, {lbl} cancel பண்ணிட்டேன். எதுவும் send ஆகல.",
                    "event_payload": {
                        **(rej_wh.to_event_dict() if rej_wh else pending_wh.to_event_dict()),
                        "status": "rejected",
                    },
                }

        # 1b. Direct creator inquiry (guaranteed accurate reply from states_config.json without LLM bias)
        if nlp_state_name == "Creator Inquiry" or re.search(
            r"(who\s+(?:developed|created|built|made)\s+you|who\s+is\s+your\s+(?:creator|developer)|"
            r"(?:உன்னை|உன்ன|உங்களை|உங்கள|உன்|உங்க).{0,24}(?:உருவாக்க|செஞ்ச|பண்ண|develop|டெவலப்|create|creator|developer)|"
            r"(?:யார்|yaar).{0,14}(?:உன்னை|உன்ன|உங்களை|உங்கள).{0,18}(?:உருவாக்க|செஞ்ச|பண்ண|develop|டெவலப்|create)|"
            r"(?:unnai|unna|ungala|unga).{0,22}(?:uruvaak|develop|create|build|made|creator|developer))",
            user_text or "",
            re.IGNORECASE,
        ):
            tpls = self.states_registry.get_state_templates(
                persona=active_persona,
                ai_title=self.settings.ai_title,
            )
            creator_reply = (tpls.get("Creator Inquiry") or ["என்னை உருவாக்கியது Mr. Ragul."])[0]
            return {
                "kind": "creator_inquiry",
                "execution_mode": "direct_state",
                "reply_text": creator_reply,
                "spoken_text": creator_reply,
                "event_payload": {"state": "Creator Inquiry"},
            }

        # 1c. Direct nickname inquiry (so the assistant proudly shares its nicknames கசிபு / இரண்ய)
        if nlp_state_name == "Nickname Inquiry" or re.search(
            r"(nickname|செல்லப்\s*பேர்|செல்ல\s*பேர்|short\s+name|எப்படி\s+கூப்பிடலாம்|என்ன\s+கூப்பிடலாம்)",
            user_text or "",
            re.IGNORECASE,
        ):
            tpls = self.states_registry.get_state_templates(
                persona=active_persona,
                ai_title=self.settings.ai_title,
            )
            nick_reply = (
                tpls.get("Nickname Inquiry")
                or ["என் பேர் இரண்யகசிபுங்க, ஆனா நீங்க என்ன கசிபு இல்ல இரண்ய-ன்னு கூப்பிடலாம்."]
            )[0]
            return {
                "kind": "nickname_inquiry",
                "execution_mode": "direct_state",
                "reply_text": nick_reply,
                "spoken_text": nick_reply,
                "event_payload": {"state": "Nickname Inquiry"},
            }

        # 2. Autonomous Read-Only Operations: live date, time, CPU, RAM, disk space (NO confirmation)
        #    ONLY return the exact metric(s) requested — NEVER blindly dump all 5 metrics on a keyword match!
        if self.tools_registry.is_tool_permitted("get_system_metrics", active_persona):
            metric_match = detect_readonly_metric_request(user_text)
            if metric_match is not None:
                req_keys, disk_path = metric_match
                res = await asyncio.to_thread(fetch_system_metrics, req_keys, path=disk_path)
                return {
                    "kind": "system_metrics",
                    "execution_mode": EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
                    "reply_text": res.spoken_summary,
                    "spoken_text": res.spoken_summary,
                    "event_payload": res.to_event_dict(),
                    "metrics_result": res,
                }

        # 2b. Standardized n8n Webhook Automations (Email check, WhatsApp, Telegram, or any webhook configured in /features)
        n8n_webhooks = self.tools_registry.list_n8n_webhooks(active_persona)
        matched_wh = match_n8n_webhook_for_text(user_text, n8n_webhooks)
        if matched_wh is not None:
            wh_params = await self.extract_n8n_webhook_params(
                matched_wh,
                user_text,
                history=history,
            )
            if str(matched_wh.get("execution_mode") or "").lower() == EXECUTION_MODE_HUMAN_IN_THE_LOOP:
                staged_wh = wh_mgr.stage(
                    session_id,
                    webhook=matched_wh,
                    params=wh_params,
                    user_text=user_text,
                    persona=active_persona,
                )
                d_name = str(matched_wh.get("display_name") or matched_wh.get("tool_name"))
                return {
                    "kind": "command_approval_request",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": (
                        f"Approval தேவைங்க: {d_name} action-ஐ n8n webhook வழியா run பண்ணணும். "
                        f"இதை proceed பண்ணட்டுமா? Approve பண்ண Yes சொல்லுங்க, இல்லனா Cancel சொல்லுங்க."
                    ),
                    "spoken_text": (
                        f"Approval தேவைங்க. {d_name} run பண்ணட்டுமா? "
                        f"Approve பண்ண Yes சொல்லுங்க, இல்லனா Cancel சொல்லுங்க."
                    ),
                    "event_payload": staged_wh.to_event_dict(),
                }

            wh_res = await execute_n8n_webhook(
                matched_wh,
                user_text=user_text,
                params=wh_params,
                session_id=session_id,
                persona=active_persona,
            )
            return {
                "kind": "n8n_webhook_result",
                "execution_mode": EXECUTION_MODE_AUTONOMOUS_READ_ONLY,
                "reply_text": wh_res.display_text,
                "spoken_text": wh_res.spoken_text,
                "event_payload": wh_res.to_event_dict(),
            }

        # 3. Human-in-the-Loop Command Proposal: formulate exact command & ask approval (ZERO execution!)
        if self.tools_registry.is_tool_permitted("request_command_execution", active_persona):
            if detect_command_execution_intent(user_text):
                formulated = await self.formulate_system_command(
                    user_text,
                    session_id=session_id,
                    history=history,
                    persona=active_persona,
                )
                if formulated is None:
                    clarify = (
                        "எந்த exact command இல்ல folder இல்ல package-க்கு action பண்ணணும்னு "
                        "கொஞ்சம் தெளிவா சொல்லுங்க; உங்க approval வாங்காம நான் எதுவும் run பண்ண மாட்டேன்."
                    )
                    return {
                        "kind": "command_clarification",
                        "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                        "reply_text": clarify,
                        "spoken_text": clarify,
                        "event_payload": {
                            "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                            "status": "needs_clarification",
                        },
                    }
                cmd, summary, category = formulated
                staged = sys_ops.stage_command_approval(
                    session_id,
                    command=cmd,
                    action_summary=summary,
                    category=category,
                )
                return {
                    "kind": "command_approval_request",
                    "execution_mode": EXECUTION_MODE_HUMAN_IN_THE_LOOP,
                    "reply_text": format_approval_request_message(staged),
                    "spoken_text": format_approval_spoken_message(staged, has_screen=has_screen),
                    "event_payload": staged.to_event_dict(),
                    "pending_approval": staged,
                }

        return None

    async def run_dynamic_persona_tool_turn(
        self,
        user_text: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
        persona: Optional[str] = None,
        session_id: str = "",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Optional[Tuple[str, Optional[BookingToolResult]]]:
        """Run a Gemma tool-enabled turn for ANY non-hospital persona with tools configured in `tools_config.json`.

        Returns `None` when the active persona has no permitted tools (so callers can stream directly).
        When tools ARE permitted:
          1. Exposes ONLY `tools_registry.get_permitted_tools(persona)` to Gemma.
          2. If Gemma emits a tool call, verifies authorization, POSTs to that tool's n8n endpoint,
             and asks Gemma to frame a natural casual Tamil/Tanglish spoken answer from the result.
        """
        active_persona = self.tools_registry.get_active_persona(persona)
        permitted_tools = self.tools_registry.get_permitted_tools(active_persona)
        if not permitted_tools:
            return None

        messages = self.build_messages(user_text, history=history)
        payload: Dict[str, Any] = {
            "model": self.active_model_name,
            "messages": messages,
            "tools": permitted_tools,
            "tool_choice": "auto",
            "temperature": temperature if temperature is not None else self.settings.llm_temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.settings.llm_max_tokens,
            "stream": False,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        timeout = httpx.Timeout(self.settings.llama_cpp_timeout_seconds, connect=5.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
            if resp.status_code != 200:
                detail = resp.text[:400]
                raise LLMServiceError(f"llama.cpp returned HTTP {resp.status_code}: {detail}")
            resp_json = resp.json()

        fn_name, parsed_args, src = parse_gemma_tool_call(resp_json)
        if not fn_name:
            msg_content = (((resp_json.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
            return self.clean_response_text(str(msg_content)), None

        tool_payload = dict(parsed_args or {})
        if session_id and "session_id" not in tool_payload:
            tool_payload["session_id"] = session_id
        tool_payload["persona"] = active_persona
        tool_payload.setdefault("tool_name", fn_name)

        tool_res = await execute_persona_tool(
            fn_name,
            tool_payload,
            persona=active_persona,
            settings=self.settings,
            registry=self.tools_registry,
            tool_call_source=src,
            tool_arguments=parsed_args or {},
        )

        # Ask Gemma to turn the n8n JSON response into a crisp spoken casual Tamil/Tanglish reply
        tool_summary = json.dumps(
            {
                "tool": fn_name,
                "ok": tool_res.ok,
                "status": tool_res.status,
                "data": tool_res.response_data,
                "error": tool_res.error,
            },
            ensure_ascii=False,
        )
        followup_messages = list(messages) + [
            {
                "role": "assistant",
                "content": f"[TOOL_CALL: {fn_name}]",
            },
            {
                "role": "user",
                "content": (
                    f"[TOOL_RESULT]\n{tool_summary}\n"
                    "Reply briefly to the user in natural casual Tamil/Tanglish (1 to 2 spoken sentences) "
                    "based ONLY on this tool result."
                ),
            },
        ]
        followup_payload: Dict[str, Any] = {
            "model": self.active_model_name,
            "messages": followup_messages,
            "temperature": temperature if temperature is not None else self.settings.llm_temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.settings.llm_max_tokens,
            "stream": False,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            f_resp = await client.post(f"{self.base_url}/v1/chat/completions", json=followup_payload)
            if f_resp.status_code == 200:
                f_json = f_resp.json()
                f_txt = (((f_json.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
                cleaned = self.clean_response_text(str(f_txt))
                if cleaned:
                    return cleaned, tool_res

        fallback = (
            "சரிங்க, உங்க request complete ஆயிடுச்சு."
            if tool_res.ok
            else "Sorry-ங்க, இப்போ server connect ஆகல. கொஞ்ச நேரம் கழிச்சு try பண்ணுங்க."
        )
        return fallback, tool_res

    async def run_appointment_tool_action(
        self,
        mem_state: AppointmentMemoryState,
        *,
        session_id: str = "",
        phone_digit_style: str = "ta",
        history: Optional[List[Dict[str, str]]] = None,
        user_text: str = "",
        api_url_override: Optional[str] = None,
        direct_tool_execution: Optional[bool] = None,
    ) -> Tuple[BookingToolResult, str, Dict[str, Any]]:
        """Dispatch any tool-triggering state (`CONFIRM`, `CHECK_APPOINTMENT`, `EXECUTE_RESCHEDULE`, `EXECUTE_CANCEL`).

        Returns `(tool_result, final_reply_message, session_booking_updates)`.
        """
        code = mem_state.action_code
        active_persona = self.tools_registry.get_active_persona()
        templates = parse_state_templates(self.prompt_manager.get_system_prompt(), persona=active_persona)
        live_settings = self.settings if self._explicit_settings else reload_env_settings()
        persona_def = self.states_registry.get_persona_definition(active_persona)
        fast_direct = (
            direct_tool_execution
            if direct_tool_execution is not None
            else bool(live_settings.nlp_direct_tool_execution and persona_def.direct_tool_execution)
        )
        use_llm_tool = not fast_direct

        if code == "CHECK_APPOINTMENT":
            phone = mem_state.phone_number or ""
            res = await self.invoke_check_appointment_tool(
                phone,
                session_id=session_id,
                user_text=user_text,
                api_url_override=api_url_override,
                use_llm_tool_call=use_llm_tool,
            )
            if res.status == "not_found" or res.found is False:
                final_msg = render_state_template(templates, "Appointment Not Found", phone=phone)
                return res, final_msg, {
                    "lookup_status": "not_found",
                    "matched_appointment": None,
                    "state_name": "Appointment Not Found",
                    "action_code_next": "APPOINTMENT_NOT_FOUND",
                }
            if res.ok and (res.found is True or res.appointment is not None):
                appt = res.appointment or {}
                resp_dict = res.response_data if isinstance(res.response_data, dict) else {}
                is_cancelled = bool(
                    resp_dict.get("is_cancelled")
                    or str(appt.get("status") or resp_dict.get("status") or "").strip().lower() == "cancelled"
                )
                p_name = str(appt.get("patient_name") or mem_state.patient_name or "").strip()
                old_date = str(appt.get("appointment_date") or mem_state.appointment_date or "").strip()
                spoken_old_at = format_date_phrase_for_speech(old_date, suffix="date-ல") if old_date else "முன்னாடி book பண்ண"
                spoken_old_from = format_date_phrase_for_speech(old_date, suffix="date") if old_date else "முன்னாடி book பண்ண"
                who_lbl = f"patient {p_name}-க்கு" if p_name else "உங்களுக்கு"
                # Ignore any accidental new_appointment_date that equals the existing old_date
                effective_new_date = (
                    mem_state.new_appointment_date
                    if (mem_state.new_appointment_date and mem_state.new_appointment_date != old_date)
                    else None
                )
                if mem_state.intent == "check":
                    final_msg = (
                        render_state_template(templates, "Appointment Status Found", who=who_lbl, date=spoken_old_at)
                        if templates.get("Appointment Status Found")
                        else (
                            f"உங்க appointment details கிடைச்சிருச்சுங்க, {who_lbl} {spoken_old_at} book ஆயிருக்கு. "
                            f"இதை reschedule இல்ல cancel பண்ணணுமா, இல்ல அப்படியே இருக்கட்டுமா?"
                        )
                    )
                    next_state = "Appointment Status Found"
                    next_code = "APPOINTMENT_STATUS_FOUND"
                elif mem_state.intent == "cancel":
                    if is_cancelled:
                        final_msg = render_state_template(
                            templates,
                            "Cancelled Appointment Already Cancelled",
                            phone=phone,
                            who=who_lbl,
                            date=spoken_old_at,
                        )
                        return res, final_msg, {
                            "lookup_status": "not_found",
                            "matched_appointment": appt,
                            "patient_name": p_name or mem_state.patient_name,
                            "appointment_date": old_date or mem_state.appointment_date,
                            "state_name": "Cancelled Appointment Already Cancelled",
                            "action_code_next": "APPOINTMENT_NOT_FOUND",
                        }
                    final_msg = render_state_template(
                        templates,
                        "Offer Reschedule Or Cancel",
                        who=who_lbl,
                        date=spoken_old_at,
                    )
                    next_state = "Offer Reschedule Or Cancel"
                    next_code = "CONFIRM_CANCEL"
                else:
                    if is_cancelled:
                        if effective_new_date:
                            spoken_new = format_date_phrase_for_speech(effective_new_date, suffix="date-க்கு")
                            final_msg = render_state_template(
                                templates,
                                "Cancelled Appointment Confirm Reschedule",
                                phone=phone,
                                who=who_lbl,
                                date=spoken_old_at,
                                new_date=spoken_new,
                            )
                            next_code = "CONFIRM_RESCHEDULE"
                            next_state = "Cancelled Appointment Confirm Reschedule"
                        else:
                            final_msg = render_state_template(
                                templates,
                                "Cancelled Appointment Reschedule",
                                phone=phone,
                                who=who_lbl,
                                date=spoken_old_at,
                            )
                            next_code = "ASK_RESCHEDULE_DATE"
                            next_state = "Cancelled Appointment Reschedule"
                    elif effective_new_date:
                        spoken_new = format_date_phrase_for_speech(effective_new_date, suffix="date-க்கு")
                        final_msg = render_state_template(
                            templates,
                            "Confirm Reschedule",
                            who=who_lbl,
                            date=spoken_old_from,
                            new_date=spoken_new,
                        )
                        next_code = "CONFIRM_RESCHEDULE"
                        next_state = "Confirm Reschedule"
                    else:
                        final_msg = render_state_template(
                            templates,
                            "Found Appointment Ask Reschedule Date",
                            who=who_lbl,
                            date=spoken_old_at,
                        )
                        next_code = "ASK_RESCHEDULE_DATE"
                        next_state = "Found Appointment Ask Reschedule Date"
                updates: Dict[str, Any] = {
                    "lookup_status": "found",
                    "matched_appointment": appt,
                    "new_appointment_date": effective_new_date,
                    "state_name": next_state,
                    "action_code_next": next_code,
                }
                if p_name:
                    updates["patient_name"] = p_name
                if old_date:
                    updates["appointment_date"] = old_date
                return res, final_msg, updates

            final_msg = render_state_template(templates, "Server Error")
            return res, final_msg, {"lookup_status": None, "action_code_next": "CHECK_APPOINTMENT"}

        if code == "EXECUTE_RESCHEDULE":
            res = await self.invoke_reschedule_appointment_tool(
                mem_state,
                session_id=session_id,
                user_text=user_text,
                api_url_override=api_url_override,
                use_llm_tool_call=use_llm_tool,
            )
            if res.status == "not_found" or res.found is False:
                final_msg = render_state_template(
                    templates,
                    "Appointment Not Found",
                    phone=mem_state.phone_number or "",
                )
                return res, final_msg, {
                    "lookup_status": "not_found",
                    "matched_appointment": None,
                    "new_appointment_date": None,
                    "state_name": "Appointment Not Found",
                    "action_code_next": "APPOINTMENT_NOT_FOUND",
                }
            if res.ok or res.status == "not_configured":
                new_date = mem_state.new_appointment_date or mem_state.appointment_date or ""
                spoken_new = format_date_phrase_for_speech(new_date, suffix="date-க்கு")
                final_msg = render_state_template(
                    templates,
                    "Reschedule Confirmed",
                    new_date=spoken_new,
                )
                return res, final_msg, {
                    "appointment_date": new_date,
                    "new_appointment_date": None,
                    "state_name": "Reschedule Confirmed",
                    "verified": True,
                    "confirmed": True,
                    "action_completed": True,
                    "action_code_next": "EXECUTE_RESCHEDULE",
                }
            final_msg = render_state_template(templates, "Server Error")
            return res, final_msg, {"action_code_next": "CONFIRM_RESCHEDULE"}

        if code == "EXECUTE_CANCEL":
            res = await self.invoke_cancel_appointment_tool(
                mem_state,
                session_id=session_id,
                user_text=user_text,
                api_url_override=api_url_override,
                use_llm_tool_call=use_llm_tool,
            )
            if res.status == "not_found" or res.found is False:
                final_msg = render_state_template(
                    templates,
                    "Appointment Not Found",
                    phone=mem_state.phone_number or "",
                )
                return res, final_msg, {
                    "lookup_status": "not_found",
                    "matched_appointment": None,
                    "state_name": "Appointment Not Found",
                    "action_code_next": "APPOINTMENT_NOT_FOUND",
                }
            if res.ok or res.status == "not_configured":
                final_msg = render_state_template(templates, "Cancel Confirmed")
                return res, final_msg, {
                    "state_name": "Cancel Confirmed",
                    "verified": True,
                    "confirmed": True,
                    "action_completed": True,
                    "action_code_next": "EXECUTE_CANCEL",
                }
            final_msg = render_state_template(templates, "Server Error")
            return res, final_msg, {"action_code_next": "CONFIRM_CANCEL"}

        if code == "EXECUTE_REVOKE":
            res = await self.invoke_revoke_cancellation_tool(
                mem_state,
                session_id=session_id,
                user_text=user_text,
                api_url_override=api_url_override,
                use_llm_tool_call=use_llm_tool,
            )
            if res.status == "not_found" or res.found is False:
                final_msg = render_state_template(
                    templates,
                    "Revoke Not Found",
                    phone=mem_state.phone_number or "",
                )
                return res, final_msg, {
                    "lookup_status": "not_found",
                    "matched_appointment": None,
                    "state_name": "Revoke Not Found",
                    "action_code_next": "APPOINTMENT_NOT_FOUND",
                }
            if res.ok or res.status == "not_configured":
                appt = res.appointment or {}
                p_name = str(appt.get("patient_name") or mem_state.patient_name or "").strip()
                dt_str = str(appt.get("appointment_date") or mem_state.appointment_date or "").strip()
                spoken_dt = format_date_phrase_for_speech(dt_str, suffix="") if dt_str else ""
                who_lbl = f"patient {p_name}-க்கு" if p_name else "உங்க"
                final_msg = render_state_template(
                    templates,
                    "Revoke Confirmed",
                    who=who_lbl,
                    date=spoken_dt,
                )
                updates_rv: Dict[str, Any] = {
                    "lookup_status": "found",
                    "matched_appointment": appt or mem_state.matched_appointment,
                    "state_name": "Revoke Confirmed",
                    "verified": True,
                    "confirmed": True,
                    "action_completed": True,
                    "action_code_next": "EXECUTE_REVOKE",
                }
                if p_name:
                    updates_rv["patient_name"] = p_name
                if dt_str:
                    updates_rv["appointment_date"] = dt_str
                return res, final_msg, updates_rv
            final_msg = render_state_template(templates, "Server Error")
            return res, final_msg, {"action_code_next": "EXECUTE_REVOKE"}

        if code == "EXECUTE_UPDATE_BOOKING":
            mem_state.booking_mode = "update"
            res = await self.invoke_booking_tool(
                mem_state,
                session_id=session_id,
                phone_digit_style=phone_digit_style,
                history=history,
                user_text=user_text,
                api_url_override=api_url_override,
                use_llm_tool_call=use_llm_tool,
            )
            if res.ok or res.status == "not_configured":
                final_msg = render_state_template(templates, "Appointment Updated")
                return res, final_msg, {
                    "state_name": "Appointment Updated",
                    "verified": True,
                    "confirmed": True,
                    "action_completed": True,
                    "duplicate_appointment": None,
                    "booking_mode": "update",
                    "action_code_next": "EXECUTE_UPDATE_BOOKING",
                }
            final_msg = render_state_template(templates, "Server Error")
            return res, final_msg, {
                "state_name": "Duplicate Appointment Found",
                "verified": True,
                "confirmed": False,
                "action_completed": False,
                "action_code_next": "RESOLVE_DUPLICATE_BOOKING",
            }

        if code == "EXECUTE_ADDITIONAL_BOOKING":
            mem_state.booking_mode = "additional"
            res = await self.invoke_booking_tool(
                mem_state,
                session_id=session_id,
                phone_digit_style=phone_digit_style,
                history=history,
                user_text=user_text,
                api_url_override=api_url_override,
                use_llm_tool_call=use_llm_tool,
            )
            if res.ok or res.status == "not_configured":
                return res, mem_state.fallback_reply, {
                    "state_name": "Confirmation",
                    "verified": True,
                    "confirmed": True,
                    "action_completed": True,
                    "duplicate_appointment": None,
                    "booking_mode": "additional",
                    "action_code_next": "CONFIRM",
                }
            final_msg = render_state_template(templates, "Server Error")
            return res, final_msg, {
                "state_name": "Duplicate Appointment Found",
                "verified": True,
                "confirmed": False,
                "action_completed": False,
                "action_code_next": "RESOLVE_DUPLICATE_BOOKING",
            }

        # Default: CONFIRM -> check for existing same-phone + same-date appointment before booking
        if (
            mem_state.booking_mode is None
            and mem_state.phone_number
            and mem_state.appointment_date
            and api_url_override is None
        ):
            try:
                dup_check = await self.invoke_check_appointment_tool(
                    mem_state.phone_number,
                    appointment_date=mem_state.appointment_date,
                    session_id=session_id,
                    user_text=user_text,
                    use_llm_tool_call=False,
                )
                if dup_check.ok and dup_check.found is True:
                    existing_appt = dup_check.appointment or {}
                    is_cancelled = bool(
                        str(existing_appt.get("status") or "").lower() == "cancelled"
                        or (isinstance(dup_check.response_data, dict) and dup_check.response_data.get("is_cancelled"))
                    )
                    existing_date = str(existing_appt.get("appointment_date") or "").strip()
                    if not is_cancelled and existing_date == mem_state.appointment_date:
                        existing_name = str(existing_appt.get("patient_name") or "").strip()
                        who_lbl = f"patient {existing_name}-க்கு" if existing_name else "ஒரு"
                        spoken_dt = format_date_phrase_for_speech(mem_state.appointment_date, suffix="date-ல")
                        final_msg = render_state_template(
                            templates,
                            "Duplicate Appointment Found",
                            phone=mem_state.phone_number,
                            date=spoken_dt,
                            who=who_lbl,
                        )
                        return dup_check, final_msg, {
                            "duplicate_appointment": existing_appt,
                            "booking_mode": None,
                            "state_name": "Duplicate Appointment Found",
                            "verified": True,
                            "confirmed": False,
                            "action_completed": False,
                            "action_code_next": "RESOLVE_DUPLICATE_BOOKING",
                        }
            except Exception as dup_exc:
                logger.warning("Pre-booking duplicate check skipped due to error: %s", dup_exc)

        res = await self.invoke_booking_tool(
            mem_state,
            session_id=session_id,
            phone_digit_style=phone_digit_style,
            history=history,
            user_text=user_text,
            api_url_override=api_url_override,
            use_llm_tool_call=use_llm_tool,
        )
        if res.ok or res.status == "not_configured":
            return res, mem_state.fallback_reply, {
                "state_name": "Confirmation",
                "verified": True,
                "confirmed": True,
                "action_completed": True,
                "duplicate_appointment": None,
                "action_code_next": "CONFIRM",
            }
        final_msg = render_state_template(templates, "Server Error")
        return res, final_msg, {
            "state_name": "Verification",
            "verified": True,
            "confirmed": False,
            "action_code_next": "VERIFY",
        }

    @staticmethod
    def should_analyze_turn_with_gemma(
        user_text: str,
        *,
        prior_booking: Optional[Dict[str, Any]] = None,
        prior_last_assistant: str = "",
    ) -> bool:
        """Always let Gemma 4 E2B read spoken turns before selecting a state template from system_prompt.txt.

        Only skips single-token pure-digit inputs (e.g. '28', '7010623482') during standard booking;
        every natural Tamil/Tanglish/English utterance goes through Gemma for semantic understanding.
        """
        _ = prior_last_assistant
        txt = (user_text or "").strip()
        if not txt:
            return False
        prior_intent = str((prior_booking or {}).get("intent") or "book").lower()
        # Pure bare digits during normal booking (e.g. '28' or '7010623482') need no NLU reasoning
        if prior_intent == "book" and re.fullmatch(r"[\d\s+\-.,?!]+", txt):
            return False
        return True

    async def analyze_user_turn_intent(
        self,
        user_text: str,
        *,
        prior_booking: Optional[Dict[str, Any]] = None,
        prior_last_assistant: str = "",
        system_prompt_text: Optional[str] = None,
        timeout_seconds: float = 8.0,
    ) -> Optional[Dict[str, Any]]:
        """Use local Gemma 4 E2B (with enable_thinking=False + KV prompt caching) to carefully read the
        caller's full utterance and decide intent, booking_for, corrections, extracted slots, and the
        matching `State:` from `prompts/system_prompt.txt` (~200-450 ms).
        """
        txt = (user_text or "").strip()
        if not txt:
            return None

        pb = prior_booking or {}
        sp_text = system_prompt_text if system_prompt_text is not None else self.prompt_manager.get_system_prompt()
        available_states = list(parse_state_templates(sp_text).keys())
        ctx_summary = json.dumps(
            {
                "current_intent": pb.get("intent") or "book",
                "booking_for": pb.get("booking_for") or "self",
                "is_third_party": bool(pb.get("is_third_party")),
                "patient_name": pb.get("patient_name"),
                "patient_age": pb.get("patient_age"),
                "health_issue": pb.get("health_issue"),
                "appointment_date": pb.get("appointment_date"),
                "phone_number": pb.get("phone_number"),
                "lookup_status": pb.get("lookup_status"),
                "verified": bool(pb.get("verified")),
                "confirmed": bool(pb.get("confirmed")),
                "last_assistant": (prior_last_assistant or "")[:220],
            },
            ensure_ascii=False,
        )

        system_prompt = (
            "You are a fast, precise Tamil/Tanglish/English hospital reception NLU router. "
            "Carefully read CONTEXT and the ENTIRE CALLER UTTERANCE before deciding. Follow these strict rules:\n"
            "1. SELF vs THIRD-PARTY: Distinguish who the appointment is for.\n"
            "   - If the caller says 'அம்மா,' at the start followed by 'எனக்கு ... என்னுடைய பேரு ...', "
            "'அம்மா,' is an STT typo for 'ஆமா,' (yes) -> booking_for='self'.\n"
            "   - If CONTEXT has is_third_party=true and the caller corrects it ('அவங்களுக்கு இல்லை எனக்கு', "
            "'appointment எனக்குன்னு சொன்னேன்', 'for me not them') -> booking_for='self', corrected_booking_for=true, decision='correction'.\n"
            "2. SELF-CORRECTION & NEGATION: If the caller changes their mind mid-sentence ('sorry', 'இல்ல', 'but') "
            "or negates an option ('வேண்டாம்', 'வேணாம்', 'கிடையாது', 'இல்ல', 'not'), pick ONLY their FINAL non-negated intent.\n"
            "   - Example: 'reschedule வேண்டாம் confirm-ஆ cancel பண்ணிடலாம்' -> intent='cancel', decision='confirm_cancel'.\n"
            "3. PAST vs PRESENT: Ignore past history ('ஏற்கனவே book பண்ணிருந்தேன்', 'recent-ஆ reschedule பண்ணியிருந்தேன்'); "
            "pick ONLY what the caller wants NOW.\n"
            "4. CLEAN SLOTS: Extract patient_name ONLY if the caller explicitly gives a person's name. "
            "Extract health_issue ONLY if the caller states a genuine medical symptom/reason — NEVER put a person's name into health_issue. "
            "If the caller corrects a wrong phone number ('கிடையாது', 'தப்பு', 'sorry'), put ONLY the final 10-digit number in corrected_phone.\n"
            "5. STATE SELECTION: Pick 'selected_state' from AVAILABLE_STATES if the caller is asking a direct question "
            "(Audio Check, Hospital Timings, Medicine Query, Emergency, Goodbye, Correction, Cancel Aborted, Reschedule Aborted, Booking Query, Greeting) "
            "or use 'auto' for normal slot-collection/tool progression.\n"
            "6. Respond ONLY with a compact valid JSON object:\n"
            '{"intent":"book|reschedule|cancel|revoke|keep",'
            '"booking_for":"self|mother|father|brother|sister|son|daughter|wife|husband|child|friend|patient|keep",'
            '"corrected_booking_for":false,'
            '"decision":"confirm_cancel|switch_to_reschedule|abort_cancel|confirm_reschedule|abort_reschedule|confirm_booking|book_new|decline_booking|provide_info|correction|audio_check|hospital_timings|medicine_query|emergency|goodbye|keep",'
            '"selected_state":"auto",'
            '"patient_name":null,'
            '"health_issue":null,'
            '"corrected_phone":null}'
        )
        states_csv = ", ".join(available_states)
        user_prompt = (
            f"AVAILABLE_STATES: {states_csv}\n"
            f"CONTEXT: {ctx_summary}\n"
            f"CALLER UTTERANCE: {txt}\n"
            "Return JSON only."
        )

        payload: Dict[str, Any] = {
            "model": self.active_model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "cache_prompt": True,
            "temperature": 0.0,
            "top_p": 0.9,
            "max_tokens": 160,
            "response_format": {"type": "json_object"},
            # CRITICAL: disable Gemma 4 chain-of-thought so JSON returns in ~200-450 ms instead of timing out!
            "chat_template_kwargs": {"enable_thinking": False},
        }

        t0 = time.perf_counter()
        try:
            timeout = httpx.Timeout(timeout_seconds, connect=min(1.5, timeout_seconds))
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
                if resp.status_code != 200:
                    return None
                data = resp.json()
        except Exception as exc:
            logger.debug("Gemma intent analyzer skipped/unavailable (%s); using deterministic rules.", exc)
            return None

        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        raw_content = _THOUGHT_TAG_RE.sub("", str(msg.get("content") or "")).strip()
        if not raw_content:
            return None
        parsed = _parse_loose_gemma_object(raw_content)
        if not isinstance(parsed, dict):
            return None

        valid_intents = {"book", "reschedule", "cancel", "revoke", "keep"}
        valid_booking_for = {
            "self", "mother", "father", "brother", "sister",
            "son", "daughter", "wife", "husband", "child", "friend", "patient", "keep",
        }
        valid_decisions = {
            "confirm_cancel",
            "switch_to_reschedule",
            "abort_cancel",
            "confirm_reschedule",
            "abort_reschedule",
            "confirm_booking",
            "book_new",
            "decline_booking",
            "provide_info",
            "correction",
            "audio_check",
            "hospital_timings",
            "medicine_query",
            "emergency",
            "goodbye",
            "keep",
        }
        intent_val = str(parsed.get("intent") or "keep").strip().lower()
        if intent_val not in valid_intents:
            intent_val = "keep"
        bf_val = str(parsed.get("booking_for") or "keep").strip().lower()
        if bf_val not in valid_booking_for:
            bf_val = "keep"
        corrected_bf = bool(parsed.get("corrected_booking_for"))
        decision_val = str(parsed.get("decision") or "keep").strip().lower()
        if decision_val not in valid_decisions:
            decision_val = "keep"

        state_map = {s.lower(): s for s in available_states}
        raw_state = str(parsed.get("selected_state") or "auto").strip()
        selected_state = state_map.get(raw_state.lower(), "auto") if raw_state.lower() != "auto" else "auto"

        raw_name = parsed.get("patient_name")
        p_name = str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else None
        if p_name and p_name.lower() in ("null", "none", "unknown", "missing"):
            p_name = None

        raw_issue = parsed.get("health_issue")
        h_issue = str(raw_issue).strip() if isinstance(raw_issue, str) and raw_issue.strip() else None
        if h_issue and h_issue.lower() in ("null", "none", "unknown", "missing"):
            h_issue = None

        raw_phone = parsed.get("corrected_phone")
        phone_digits = re.sub(r"\D", "", str(raw_phone)) if raw_phone else ""
        if len(phone_digits) != 10:
            phone_digits = ""

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        result: Dict[str, Any] = {
            "intent": intent_val,
            "booking_for": bf_val,
            "corrected_booking_for": corrected_bf,
            "decision": decision_val,
            "selected_state": selected_state,
            "patient_name": p_name,
            "health_issue": h_issue,
            "corrected_phone": phone_digits or None,
            "latency_ms": elapsed_ms,
        }
        logger.info("Gemma semantic turn decision (%sms): %s", elapsed_ms, result)
        return result


_llm_instance: Optional[LlamaCppLLMService] = None


def get_llm_service() -> LlamaCppLLMService:
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LlamaCppLLMService()
    return _llm_instance
