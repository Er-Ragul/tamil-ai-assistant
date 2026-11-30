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

logger = logging.getLogger(__name__)

# Gemma 4 reasoning blocks (if enabled on server) should not be spoken aloud
_THOUGHT_TAG_RE = re.compile(r"<\|thought\|>.*?<\|/thought\|>|<thought>.*?</thought>", re.DOTALL)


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

    def build_messages(
        self,
        user_text: str,
        history: Optional[List[Dict[str, str]]] = None,
        max_history_turns: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """Assemble bounded chat messages using the live hot-reloaded system prompt file."""
        turns = max_history_turns or self.settings.llm_max_history_turns
        system_prompt = self.prompt_manager.get_system_prompt()
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]
        if history:
            # Keep last N turns (2 messages per turn) within context budget
            trimmed = history[-(turns * 2) :]
            for msg in trimmed:
                role = msg.get("role", "")
                content = (msg.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_text.strip()})
        return messages

    @staticmethod
    def clean_response_text(text: str) -> str:
        """Strip any internal reasoning tags or markdown noise for clean spoken Tamil output."""
        cleaned = _THOUGHT_TAG_RE.sub("", text)
        # Remove common markdown formatting symbols and list markers that degrade Tamil TTS pronunciation
        cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"\n{2,}", "\n", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        return cleaned.strip()

    async def stream_chat(
        self,
        user_text: str,
        *,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream response deltas from llama.cpp /v1/chat/completions.

        Yields dicts of:
          {"type": "delta", "token": str, "first_token_ms": float | None}
          {"type": "done", "text": str, "first_token_ms": float, "completion_ms": float, "cancelled": bool}
        """
        if not user_text or not user_text.strip():
            raise LLMServiceError("Cannot generate response for empty text.")

        messages = self.build_messages(user_text, history=history)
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
            logger.info("LLM completed in %.1fms: %s", completion_ms, final_text[:120])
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
