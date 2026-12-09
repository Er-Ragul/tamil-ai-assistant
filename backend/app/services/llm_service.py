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
from typing import Any, AsyncIterator, Dict, List, Optional
from urllib.parse import urlparse

import httpx

from app.config import PromptManager, Settings, get_prompt_manager, get_settings
from app.services.conversation_memory import (
    AppointmentMemoryState,
    build_hospital_memory_state,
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
        if is_hospital:
            mem_state = (
                memory_state
                if memory_state is not None
                else build_hospital_memory_state(normalized_hist, cleaned_user, system_prompt_text=system_prompt)
            )
            final_user_content = f"{cleaned_user}{mem_state.format_prompt_block()}"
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
        base_tokens = _estimate_gemma_tokens(system_prompt) + _estimate_gemma_tokens(final_user_content)
        while normalized_hist:
            hist_tokens = sum(_estimate_gemma_tokens(m["content"]) for m in normalized_hist)
            if base_tokens + hist_tokens <= token_budget:
                break
            # Drop oldest user+assistant pair together to preserve strict alternation
            normalized_hist.pop(0)
            while normalized_hist and normalized_hist[0]["role"] != "user":
                normalized_hist.pop(0)

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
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


_llm_instance: Optional[LlamaCppLLMService] = None


def get_llm_service() -> LlamaCppLLMService:
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LlamaCppLLMService()
    return _llm_instance
