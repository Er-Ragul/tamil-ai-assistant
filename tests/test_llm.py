"""Automated tests for local Gemma 4 E2B (gemma4:e2b) via llama.cpp."""

from __future__ import annotations

import asyncio
import pytest

from app.config.settings import Settings
from app.services.llm_service import LlamaCppLLMService, LLMServiceError
from tests.test_sentences import TAMIL_TEST_SENTENCES


@pytest.mark.asyncio
async def test_llm_rejects_non_local_cloud_endpoint() -> None:
    bad_cfg = Settings(llama_cpp_base_url="https://api.openai.com")
    with pytest.raises(LLMServiceError):
        LlamaCppLLMService(settings=bad_cfg)


@pytest.mark.asyncio
async def test_gemma4_e2b_tamil_and_tanglish_and_context() -> None:
    llm = LlamaCppLLMService()
    health = await llm.check_health()
    if not health["reachable"]:
        pytest.skip("Local llama-server is not running on 127.0.0.1:8080")

    assert health["model_available"], f"gemma4:e2b not loaded in llama-server: {health}"

    # 1. Tamil greeting
    r1 = await llm.generate(TAMIL_TEST_SENTENCES["greetings"][0], max_tokens=80)
    assert r1.text.strip()
    assert any("\u0B80" <= ch <= "\u0BFF" for ch in r1.text), f"Expected Tamil reply, got: {r1.text!r}"
    assert r1.first_token_ms > 0

    # 2. Tanglish understanding & Tamil reply with conversation history
    history = [
        {"role": "user", "content": TAMIL_TEST_SENTENCES["greetings"][0]},
        {"role": "assistant", "content": r1.text},
    ]
    r2 = await llm.generate(TAMIL_TEST_SENTENCES["tanglish"][1], history=history, max_tokens=80)
    assert r2.text.strip()
    assert any("\u0B80" <= ch <= "\u0BFF" for ch in r2.text)


@pytest.mark.asyncio
async def test_gemma4_e2b_supports_mid_stream_interruption() -> None:
    llm = LlamaCppLLMService()
    health = await llm.check_health()
    if not health["reachable"]:
        pytest.skip("Local llama-server is not running on 127.0.0.1:8080")

    cancel_event = asyncio.Event()
    deltas = 0
    done_ev = None

    async for ev in llm.stream_chat(
        "தமிழ் மொழியின் சிறப்பைப் பற்றி விரிவாக சொல்லுங்கள்.",
        max_tokens=150,
        cancel_event=cancel_event,
    ):
        if ev["type"] == "delta":
            deltas += 1
            if deltas >= 3:
                cancel_event.set()
        elif ev["type"] == "done":
            done_ev = ev

    assert deltas >= 3
    assert done_ev is not None
    assert done_ev["cancelled"] is True
