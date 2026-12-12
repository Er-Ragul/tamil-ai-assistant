"""Local llama.cpp HTTP integration for Gemma 4 E2B (gemma4:e2b).

Strictly connects to a local llama-server instance (default 127.0.0.1:8080).
Never sends conversation data to any external or cloud API.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from app.config import PromptManager, Settings, get_prompt_manager, get_settings
from app.services.booking_tool_service import (
    BOOK_APPOINTMENT_TOOL,
    CANCEL_APPOINTMENT_TOOL,
    CHECK_APPOINTMENT_TOOL,
    RESCHEDULE_APPOINTMENT_TOOL,
    REVOKE_CANCELLATION_TOOL,
    BookingToolResult,
    build_cancel_appointment_payload,
    build_check_appointment_payload,
    build_reschedule_appointment_payload,
    build_revoke_cancellation_payload,
    build_verified_booking_payload,
    execute_booking_post,
    parse_gemma_tool_call,
)
from app.services.conversation_memory import (
    AppointmentMemoryState,
    build_hospital_memory_state,
    format_date_for_speech,
    parse_state_templates,
    render_state_template,
)

TOOL_ACTION_CODES = frozenset(
    {"CONFIRM", "CHECK_APPOINTMENT", "EXECUTE_RESCHEDULE", "EXECUTE_CANCEL", "EXECUTE_REVOKE"}
)

logger = logging.getLogger(__name__)

# Gemma 4 reasoning blocks (if enabled on server) should not be spoken aloud
_THOUGHT_TAG_RE = re.compile(
    r"<\|channel>thought.*?<channel\|>|<\|thought\|>.*?<\|/thought\|>|<thought>.*?</thought>",
    re.DOTALL,
)

# Common Tamil/Tanglish sentence-opening greetings/acknowledgements that take a natural breath comma
_TAMIL_OPENING_COMMA_RE = re.compile(
    r"^((?:வணக்கம்|சரிங்க|கண்டிப்பா|மன்னிச்சுக்கோங்க|சாரிங்க|நன்றிங்க|ரொம்ப நன்றிங்க|ஆமாங்க|இல்லைங்க))\s+(?=[\u0B80-\u0BFFA-Za-z])"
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


class LLMServiceError(RuntimeError):
    """Raised when llama.cpp is unreachable, misconfigured, or missing gemma4:e2b."""


class LlamaCppLLMService:
    """Async streaming client for local llama.cpp server running Gemma 4 E2B."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        prompt_manager: Optional[PromptManager] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.prompt_manager = prompt_manager or (
            PromptManager(settings=self.settings) if settings is not None else get_prompt_manager()
        )
        self._validate_local_endpoint(self.settings.llama_cpp_base_url)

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
        """Check whether llama-server is alive and serving Gemma 4 E2B."""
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

                expected = self.settings.llama_cpp_model.lower()
                model_available = any(
                    expected in m.lower() or "gemma-4-e2b" in m.lower() or "gemma4" in m.lower()
                    for m in models_list
                )
                return {
                    "reachable": reachable,
                    "status": health_body.get("status", "ok" if reachable else "error"),
                    "models": models_list,
                    "model_available": model_available,
                    "expected_model": self.settings.llama_cpp_model,
                    "endpoint": self.base_url,
                }
            except httpx.ConnectError:
                return {
                    "reachable": False,
                    "status": "unreachable",
                    "models": [],
                    "model_available": False,
                    "expected_model": self.settings.llama_cpp_model,
                    "endpoint": self.base_url,
                    "error": f"llama.cpp server is not running at {self.base_url}",
                }
            except Exception as exc:
                return {
                    "reachable": False,
                    "status": "error",
                    "models": [],
                    "model_available": False,
                    "expected_model": self.settings.llama_cpp_model,
                    "endpoint": self.base_url,
                    "error": str(exc),
                }

    def is_hospital_booking_prompt(self, system_prompt: Optional[str] = None) -> bool:
        sp = system_prompt if system_prompt is not None else self.prompt_manager.get_system_prompt()
        sp_low = sp.lower()
        return ("ராகுல்" in sp or "rahul" in sp_low) and ("அப்பாயிண்ட்மென்ட்" in sp or "appointment" in sp_low)

    def build_messages(
        self,
        user_text: str,
        history: Optional[List[Dict[str, str]]] = None,
        max_history_turns: Optional[int] = None,
        memory_state: Optional[AppointmentMemoryState] = None,
    ) -> List[Dict[str, str]]:
        """Assemble strict-alternating, context-bounded Gemma chat messages using the hot-reloaded prompt."""
        turns = max_history_turns or self.settings.llm_max_history_turns
        system_prompt = self.prompt_manager.get_system_prompt()
        cleaned_user = user_text.strip()
        is_hospital = self.is_hospital_booking_prompt(system_prompt)

        # 1. Normalize history: keep only valid user/assistant entries and enforce strict role alternation
        #    (Gemma's Jinja chat template requires strict user -> assistant -> user alternation!)
        normalized_hist: List[Dict[str, str]] = []
        if history:
            for msg in history[-(turns * 2 + 4) :]:
                role = msg.get("role", "")
                content = (msg.get("content") or "").strip()
                if role not in ("user", "assistant") or not content:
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

        # Build / use durable JSON-backed memory state BEFORE trimming display history
        final_user_content = cleaned_user
        effective_system_prompt = system_prompt
        if is_hospital:
            mem_state = (
                memory_state
                if memory_state is not None
                else build_hospital_memory_state(normalized_hist, cleaned_user, system_prompt_text=system_prompt)
            )
            final_user_content = f"{cleaned_user}{mem_state.format_prompt_block()}"
            # Compact the 40+ state playbook for llama.cpp's context window: keep header rules + ONLY the active state's
            # templates (while prompt_manager.get_system_prompt() retains the full file for template rendering/API).
            marker_idx = system_prompt.find("STATE MACHINE TEMPLATES")
            if marker_idx > 0 and _estimate_gemma_tokens(system_prompt) > 700:
                header_part = system_prompt[:marker_idx].strip()
                active_tmpls = parse_state_templates(system_prompt).get(mem_state.state_name, [])
                if active_tmpls:
                    bullets = "\n".join(f"* {t}" for t in active_tmpls)
                    effective_system_prompt = (
                        f"{header_part}\n\nACTIVE STATE TEMPLATE:\nState: {mem_state.state_name}\n{bullets}"
                    )
                else:
                    effective_system_prompt = header_part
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
            # of raw dialogue to Gemma 4 E2B to prevent Q&A pattern imitation & keep prefill ultra-fast!
            effective_turns = min(turns, 2)
        else:
            effective_turns = turns

        # Keep last N turns (pairs of user+assistant)
        if len(normalized_hist) > effective_turns * 2:
            normalized_hist = normalized_hist[-(effective_turns * 2) :]
            while normalized_hist and normalized_hist[0]["role"] != "user":
                normalized_hist.pop(0)

        # 2. Context-window budget guard so system prompt + history + reply NEVER overflow LLM_CONTEXT_LENGTH
        token_budget = max(
            512,
            self.settings.llm_context_length - self.settings.llm_max_tokens - 120,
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
    def clean_response_text(text: str) -> str:
        """Strip internal reasoning tags/markdown and enforce clean Tamil punctuation."""
        return normalize_tamil_punctuation(text)

    @staticmethod
    def clean_streaming_chunk(text: str) -> str:
        """Strip reasoning tags/markdown from a mid-stream TTS chunk without forcing terminal punctuation."""
        cleaned = _THOUGHT_TAG_RE.sub("", text or "")
        cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    async def warmup(self) -> bool:
        """Pre-fill llama-server's KV-cache with the active system prompt so Turn 1 responds instantly."""
        try:
            health = await self.check_health()
            if not health.get("reachable"):
                return False
            system_prompt = self.prompt_manager.get_system_prompt()
            payload = {
                "model": self.settings.llama_cpp_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "வணக்கம்"},
                ],
                "temperature": 0.0,
                "max_tokens": 1,
                "stream": False,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            t0 = time.perf_counter()
            timeout = httpx.Timeout(30.0, connect=3.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
                if resp.status_code == 200:
                    logger.info(
                        "Pre-warmed Gemma 4 E2B system-prompt KV-cache in %.0f ms",
                        (time.perf_counter() - t0) * 1000.0,
                    )
                    return True
        except Exception as exc:
            logger.debug("LLM warmup skipped: %s", exc)
        return False

    async def stream_chat(
        self,
        user_text: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        cancel_event: Optional[asyncio.Event] = None,
        memory_state: Optional[AppointmentMemoryState] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream response deltas from llama.cpp /v1/chat/completions.

        Yields dicts of:
          {"type": "delta", "token": str, "first_token_ms": float | None}
          {"type": "done", "text": str, "first_token_ms": float, "completion_ms": float, "cancelled": bool}
        """
        if not user_text or not user_text.strip():
            raise LLMServiceError("Cannot generate response for empty text.")

        messages = self.build_messages(user_text, history=history, memory_state=memory_state)
        payload = {
            "model": self.settings.llama_cpp_model,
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
                "Start llama-server with Gemma 4 E2B (gemma4:e2b) first."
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

    async def invoke_booking_tool(
        self,
        mem_state: AppointmentMemoryState,
        *,
        session_id: str = "",
        phone_digit_style: str = "ta",
        history: Optional[List[Dict[str, str]]] = None,
        user_text: str = "",
        api_url_override: Optional[str] = None,
    ) -> BookingToolResult:
        """Invoke Gemma 4 E2B with OpenAI-compatible `book_appointment` tool calling, then POST to n8n.

        1. Sends `tools=[BOOK_APPOINTMENT_TOOL]` to local `llama-server` so Gemma emits a structured
           `book_appointment` tool call containing all 5 collected details.
        2. Merges/sanitizes arguments against the verified session JSON (preventing 2B digit typos).
        3. Executes the HTTP POST request to `BOOKING_API_URL` (.env) with the full JSON body.
        """
        tool_args: Dict[str, Any] = {}
        tool_source = "memory_fallback"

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
            "model": self.settings.llama_cpp_model,
            "messages": tool_messages,
            "tools": [BOOK_APPOINTMENT_TOOL],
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
                        "Gemma 4 E2B invoked tool `book_appointment` (%s) with args=%s",
                        src,
                        json.dumps(tool_args, ensure_ascii=False),
                    )
                else:
                    logger.info(
                        "Gemma tool response did not emit explicit tool_calls; using verified session JSON for n8n POST."
                    )
            else:
                logger.warning(
                    "llama-server tool-calling request returned HTTP %d; using verified session JSON for n8n POST.",
                    resp.status_code,
                )
        except Exception as exc:
            logger.warning(
                "Gemma tool-calling request skipped (%s); executing n8n POST directly from verified session JSON.",
                exc,
            )

        booking_payload = build_verified_booking_payload(
            patient_name=mem_state.patient_name or "",
            patient_age=mem_state.patient_age or "",
            phone_number=mem_state.phone_number or "",
            reason_for_consultation=mem_state.consultation_reason or "",
            appointment_date=mem_state.appointment_date or "",
            booking_for=mem_state.booking_for,
            is_third_party=mem_state.is_third_party,
            phone_digit_style=phone_digit_style,
            session_id=session_id,
            llm_tool_args=tool_args,
        )
        return await execute_booking_post(
            booking_payload,
            action="book",
            api_url=api_url_override,
            settings=self.settings,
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
            "model": self.settings.llama_cpp_model,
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
        session_id: str = "",
        user_text: str = "",
        api_url_override: Optional[str] = None,
    ) -> BookingToolResult:
        """Invoke Gemma's `check_appointment` tool and POST to n8n CHECK_APPOINTMENT_API_URL."""
        tool_args, tool_source = await self._call_gemma_for_tool(
            expected_tool_name="check_appointment",
            tool_spec=CHECK_APPOINTMENT_TOOL,
            system_instruction=(
                "You are a hospital booking assistant. Validate whether an active appointment "
                "exists for the caller by calling `check_appointment` with their 10-digit phone_number."
            ),
            user_instruction=(
                f"{(user_text or phone_number).strip()}\n"
                f"Call `check_appointment` now with phone_number=\"{phone_number}\"."
            ),
        )
        payload = build_check_appointment_payload(
            phone_number=phone_number,
            session_id=session_id,
            llm_tool_args=tool_args,
        )
        return await execute_booking_post(
            payload,
            action="check",
            api_url=api_url_override,
            settings=self.settings,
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
    ) -> BookingToolResult:
        """Invoke Gemma's `reschedule_appointment` tool and POST to n8n RESCHEDULE_APPOINTMENT_API_URL."""
        phone = mem_state.phone_number or ""
        new_date = mem_state.new_appointment_date or mem_state.appointment_date or ""
        tool_args, tool_source = await self._call_gemma_for_tool(
            expected_tool_name="reschedule_appointment",
            tool_spec=RESCHEDULE_APPOINTMENT_TOOL,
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
        return await execute_booking_post(
            payload,
            action="reschedule",
            api_url=api_url_override,
            settings=self.settings,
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
    ) -> BookingToolResult:
        """Invoke Gemma's `cancel_appointment` tool and POST to n8n CANCEL_APPOINTMENT_API_URL."""
        phone = mem_state.phone_number or ""
        tool_args, tool_source = await self._call_gemma_for_tool(
            expected_tool_name="cancel_appointment",
            tool_spec=CANCEL_APPOINTMENT_TOOL,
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
        payload = build_cancel_appointment_payload(
            phone_number=phone,
            cancellation_reason=cancellation_reason,
            patient_name=mem_state.patient_name,
            appointment_date=mem_state.appointment_date,
            session_id=session_id,
            llm_tool_args=tool_args,
        )
        return await execute_booking_post(
            payload,
            action="cancel",
            api_url=api_url_override,
            settings=self.settings,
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
    ) -> BookingToolResult:
        """Invoke Gemma's `revoke_cancellation` tool and POST to n8n REVOKE_CANCELLATION_API_URL."""
        phone = mem_state.phone_number or ""
        tool_args, tool_source = await self._call_gemma_for_tool(
            expected_tool_name="revoke_cancellation",
            tool_spec=REVOKE_CANCELLATION_TOOL,
            system_instruction=(
                "You are a hospital booking assistant. The caller wants to revoke a cancelled "
                "appointment and restore it to active booked status. Immediately call `revoke_cancellation`."
            ),
            user_instruction=(
                f"{(user_text or 'revoke cancellation').strip()}{mem_state.format_prompt_block()}\n"
                f"Call `revoke_cancellation` now with phone_number=\"{phone}\"."
            ),
        )
        payload = build_revoke_cancellation_payload(
            phone_number=phone,
            patient_name=mem_state.patient_name,
            appointment_date=mem_state.appointment_date,
            session_id=session_id,
            llm_tool_args=tool_args,
        )
        return await execute_booking_post(
            payload,
            action="revoke",
            api_url=api_url_override,
            settings=self.settings,
            tool_call_source=tool_source,
            tool_arguments=tool_args,
        )

    async def run_appointment_tool_action(
        self,
        mem_state: AppointmentMemoryState,
        *,
        session_id: str = "",
        phone_digit_style: str = "ta",
        history: Optional[List[Dict[str, str]]] = None,
        user_text: str = "",
        api_url_override: Optional[str] = None,
    ) -> Tuple[BookingToolResult, str, Dict[str, Any]]:
        """Dispatch any tool-triggering state (`CONFIRM`, `CHECK_APPOINTMENT`, `EXECUTE_RESCHEDULE`, `EXECUTE_CANCEL`).

        Returns `(tool_result, final_reply_message, session_booking_updates)`.
        """
        code = mem_state.action_code
        templates = parse_state_templates(self.prompt_manager.get_system_prompt())

        if code == "CHECK_APPOINTMENT":
            phone = mem_state.phone_number or ""
            res = await self.invoke_check_appointment_tool(
                phone,
                session_id=session_id,
                user_text=user_text,
                api_url_override=api_url_override,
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
                spoken_old = format_date_for_speech(old_date) if old_date else "முன்னாடி புக் பண்ண"
                who_lbl = f"பேஷன்ட் {p_name}-க்கு" if p_name else "உங்களுக்கு"
                # Ignore any accidental new_appointment_date that equals the existing old_date
                effective_new_date = (
                    mem_state.new_appointment_date
                    if (mem_state.new_appointment_date and mem_state.new_appointment_date != old_date)
                    else None
                )
                if mem_state.intent == "cancel":
                    if is_cancelled:
                        final_msg = render_state_template(
                            templates,
                            "Cancelled Appointment Already Cancelled",
                            phone=phone,
                            who=who_lbl,
                            date=spoken_old,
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
                        date=spoken_old,
                    )
                    next_state = "Offer Reschedule Or Cancel"
                    next_code = "CONFIRM_CANCEL"
                else:
                    if is_cancelled:
                        if effective_new_date:
                            spoken_new = format_date_for_speech(effective_new_date)
                            final_msg = render_state_template(
                                templates,
                                "Cancelled Appointment Confirm Reschedule",
                                phone=phone,
                                who=who_lbl,
                                date=spoken_old,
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
                                date=spoken_old,
                            )
                            next_code = "ASK_RESCHEDULE_DATE"
                            next_state = "Cancelled Appointment Reschedule"
                    elif effective_new_date:
                        spoken_new = format_date_for_speech(effective_new_date)
                        final_msg = render_state_template(
                            templates,
                            "Confirm Reschedule",
                            who=who_lbl,
                            date=spoken_old,
                            new_date=spoken_new,
                        )
                        next_code = "CONFIRM_RESCHEDULE"
                        next_state = "Confirm Reschedule"
                    else:
                        final_msg = render_state_template(
                            templates,
                            "Found Appointment Ask Reschedule Date",
                            who=who_lbl,
                            date=spoken_old,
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
                spoken_new = format_date_for_speech(new_date)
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
                spoken_dt = format_date_for_speech(dt_str) if dt_str else ""
                who_lbl = f"பேஷன்ட் {p_name}-க்கு" if p_name else "உங்க"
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

        # Default: CONFIRM -> book_appointment
        res = await self.invoke_booking_tool(
            mem_state,
            session_id=session_id,
            phone_digit_style=phone_digit_style,
            history=history,
            user_text=user_text,
            api_url_override=api_url_override,
        )
        if res.ok or res.status == "not_configured":
            return res, mem_state.fallback_reply, {
                "state_name": "Confirmation",
                "verified": True,
                "confirmed": True,
                "action_completed": True,
                "action_code_next": "CONFIRM",
            }
        final_msg = render_state_template(templates, "Server Error")
        return res, final_msg, {
            "state_name": "Verification",
            "verified": True,
            "confirmed": False,
            "action_code_next": "VERIFY",
        }


_llm_instance: Optional[LlamaCppLLMService] = None


def get_llm_service() -> LlamaCppLLMService:
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LlamaCppLLMService()
    return _llm_instance
