"""Tests for real-time StreamingTTSPreprocessor targeting `gnumanth/ninada` v5.1.2."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator, List

import pytest

from app.services.tts_service import NinadaTTSService
from app.services.tts_streaming_preprocessor import (
    EspeakNGG2PFallback,
    StreamingTTSPreprocessor,
    identify_language_spans,
    ipa_to_tamil_phonetics,
    parse_ssml_for_ninada,
)


def test_identify_mixed_tamil_english_and_tanglish_spans() -> None:
    text = "உங்க Docker-ல FastAPI server 9.8% CPU use பண்ணுது!"
    spans = identify_language_spans(text)

    langs_and_texts = [(s.lang, s.text, s.tamil_suffix) for s in spans]
    assert ("ta", "உங்க", "") in langs_and_texts
    assert ("mixed", "Docker", "ல") in langs_and_texts
    assert ("en", "FastAPI", "") in langs_and_texts
    assert ("en", "server", "") in langs_and_texts
    assert ("num", "9.8%", "") in langs_and_texts
    assert ("en", "CPU", "") in langs_and_texts
    assert ("ta", "பண்ணுது", "") in langs_and_texts
    assert ("punct", "!", "") in langs_and_texts


def test_static_technical_lexicon_and_custom_overrides() -> None:
    pp = StreamingTTSPreprocessor(
        force_lang="ta",
        lexicon_overrides={"mycustomtool": "மை கஸ்டம் டூல்"},
    )
    clauses = pp.process_text(
        "Kubernetes cluster-ல FastAPI மற்றும் FAISS API-க்கு MyCustomTool connect ஆயிருக்கு."
    )
    assert len(clauses) >= 1
    combined = " ".join(c.ninada_text for c in clauses)
    hits = [h.lower() for c in clauses for h in c.lexicon_hits]

    assert "கூபர்நெட்டிஸ்" in combined
    assert "ஃபாஸ்ட் ஏ பி ஐ" in combined
    assert "ஃபெய்ஸ்" in combined
    assert "மை கஸ்டம் டூல்" in combined
    assert "kubernetes" in hits
    assert "fastapi" in hits
    assert "faiss" in hits
    assert "mycustomtool" in hits
    # Pure Tamil Unicode output for Ninada `ta` model (no stray Latin letters)
    assert not any("a" <= ch.lower() <= "z" for ch in combined)


def test_espeak_ng_g2p_fallback_ipa_to_tamil_and_caching() -> None:
    calls: List[str] = []

    def _fake_espeak(word: str, voice: str) -> str:
        calls.append(f"{word}:{voice}")
        mapping = {
            "zorblax": "ˈzɔːrblæks",
            "fluffify": "ˈflʌfɪfaɪ",  # multiple 'f's -> verifies Ninada single-Aytham rule!
        }
        return mapping.get(word.lower(), "")

    g2p = EspeakNGG2PFallback(voice="en-us", runner=_fake_espeak)
    pp = StreamingTTSPreprocessor(force_lang="ta", g2p_fallback=g2p)

    c1 = pp.process_text("புது Zorblax module-ஐ Fluffify பண்ணிட்டேன்.")
    assert len(c1) == 1
    assert "Zorblax" in c1[0].g2p_fallbacks
    assert c1[0].g2p_fallbacks["Zorblax"]["source"] == "espeak-ng"
    assert c1[0].g2p_fallbacks["Zorblax"]["ipa"] == "ˈzɔːrblæks"
    assert c1[0].g2p_fallbacks["Fluffify"]["source"] == "espeak-ng"
    # Verify Ninada single-Aytham clarity rule on word with multiple 'f' sounds
    fluff_ta = c1[0].g2p_fallbacks["Fluffify"]["tamil"]
    assert fluff_ta.count("ஃ") <= 1

    # Second call with same unknown word hits LRU cache -> espeak runner NOT invoked again!
    prev_calls = len(calls)
    pp.process_text("Zorblax திரும்ப run ஆகுது.")
    assert len(calls) == prev_calls

    # Direct IPA conversion smoke test
    assert "ஃப" in ipa_to_tamil_phonetics("fɔːr")
    assert ipa_to_tamil_phonetics("ˈzɔːrblæks")


def test_espeak_ng_graceful_degradation_when_binary_missing() -> None:
    g2p = EspeakNGG2PFallback(executable="", runner=None)
    g2p._executable = None
    assert g2p.is_espeak_available is False

    ta_text, ipa, src = g2p.word_to_tamil("Xylophonics")
    assert src == "cmudict_fallback"
    assert ipa == ""
    assert any("\u0B80" <= ch <= "\u0BFF" for ch in ta_text)


def test_ssml_formatting_and_stripping_for_ninada_mode() -> None:
    ssml = (
        '<speak>'
        'வணக்கம் <sub alias="Mr. Ragul">R.G.</sub>! '
        '<break time="450ms"/>'
        '<prosody rate="slow">உங்க <say-as interpret-as="characters">GPU</say-as> usage 9.8% இருக்கு.</prosody>'
        '<break strength="strong"/>'
        '<phoneme alphabet="ipa" ph="fɔːr">four</phoneme> cores active-ஆ இருக்கு.'
        '</speak>'
    )
    pp = StreamingTTSPreprocessor(force_lang="ta", ssml_mode="ninada")
    clauses = pp.process_text(ssml)
    assert len(clauses) >= 3

    # Zero SSML XML tags ever leak into Ninada text
    for cl in clauses:
        assert "<" not in cl.ninada_text and ">" not in cl.ninada_text

    # `<break time="450ms"/>` translated into 0.45s pause on the preceding clause
    assert any(abs(c.pause_after_s - 0.45) < 0.01 for c in clauses)
    # `<prosody rate="slow">` translated into Ninada length_scale_multiplier (~1.2)
    assert any(c.length_scale_multiplier >= 1.15 for c in clauses)
    # `<break strength="strong"/>` translated into 0.50s pause
    assert any(abs(c.pause_after_s - 0.50) < 0.01 for c in clauses)
    # `<phoneme ph="fɔːr">` mapped to Tamil `ஃபோர்`
    assert any("ஃப" in c.ninada_text for c in clauses)

    # `ssml_mode="strip"` cleanly strips all tags into plain text
    stripped_segs = parse_ssml_for_ninada(ssml, ssml_mode="strip")
    assert len(stripped_segs) == 1
    assert "<" not in stripped_segs[0].text and ">" not in stripped_segs[0].text


def test_realtime_streaming_push_and_async_stream_handles_split_tokens_and_decimals() -> None:
    pp = StreamingTTSPreprocessor(force_lang="ta", ssml_mode="ninada", first_clause_min_chars=10)
    # Tokens deliberately split mid-SSML tag, mid-abbreviation ("Mr."), mid-decimal ("9.8%"), and mid-Tanglish compound!
    deltas = [
        "<speak>வணக்கம் Mr. ",
        "Ragul! <bre",
        "ak time='350ms'/>உங்க ",
        "CPU usage 9",
        ".8% இருக்கு, ",
        "Docker-",
        "ல FastAPI v5.1.2 ",
        "நல்லா run ஆகுதா?",
        "</speak>",
    ]

    emitted = list(pp.process_stream(deltas))
    assert len(emitted) >= 2
    assert all("<" not in c.ninada_text and ">" not in c.ninada_text for c in emitted)
    # Last clause preserves rising '?' intonation for Ninada VITS
    assert emitted[-1].ninada_text.endswith("?")
    # Decimal "9.8%" stayed intact (not split into two sentences at ".")
    all_ta = " ".join(c.ninada_text for c in emitted)
    assert "பாயிண்ட்" in all_ta and "பர்சன்ட்" in all_ta
    assert "டாக்கர்" in all_ta and "ஃபாஸ்ட் ஏ பி ஐ" in all_ta

    # Async generator streaming API
    async def _gen() -> AsyncIterator[str]:
        for d in deltas:
            yield d

    async def _collect() -> List[str]:
        out = []
        async for cl in pp.process_async_stream(_gen()):
            out.append(cl.ninada_text)
        return out

    async_out = asyncio.run(_collect())
    assert async_out == [c.ninada_text for c in emitted]


def test_ninada_tts_service_integrates_ssml_and_streaming_preprocessor() -> None:
    svc = NinadaTTSService()
    clauses = svc.split_into_tts_clauses(
        '<speak>வணக்கம்ங்க! <break time="400ms"/> Kubernetes server ready-ஆ இருக்கு.</speak>',
        force_lang="ta",
    )
    assert len(clauses) >= 2
    for text, _pause, lang in clauses:
        assert lang == "ta"
        assert "<" not in text and ">" not in text
    assert any(abs(pause - 0.40) < 0.01 for _, pause, _ in clauses)
    assert any("கூபர்நெட்டிஸ்" in text for text, _, _ in clauses)


def test_ws_voice_pipeline_streams_llm_deltas_through_preprocessor_to_ninada(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "pytest.TempPathFactory",
) -> None:
    """End-to-end verification that live WebSocket LLM token deltas flow through
    `StreamingTTSPreprocessor` -> `synthesize_preprocessed_clause` -> binary PCM audio frames."""
    from pathlib import Path
    import numpy as np

    import app.services.ws_voice_service as ws_mod
    from app.config.settings import Settings
    from app.services.llm_service import LlamaCppLLMService
    from app.services.tts_streaming_preprocessor import NinadaTTSClause
    from app.services.ws_voice_service import WsVoiceSession

    class _FakeWs:
        async def send_text(self, _t: str) -> None:
            pass

        async def send_bytes(self, _b: bytes) -> None:
            pass

    cfg = Settings(
        _env_file=None,
        persona="GENERAL_ASSISTANT",
        memory_store_dir=str(Path(str(tmp_path)) / "memory"),
        low_memory_mode=False,
    )
    llm = LlamaCppLLMService(settings=cfg)

    async def _fake_stream_chat_with_tools(*_args, **_kwargs):
        deltas = [
            "வணக்கம்ங்க! <break time='300ms'/>",
            "உங்க Kubernetes cluster-ல ",
            "FastAPI server நல்லா run ஆகுது.",
        ]
        for tok in deltas:
            yield {"type": "delta", "token": tok, "first_token_ms": 10.0}
        yield {
            "type": "done",
            "text": "வணக்கம்ங்க! உங்க Kubernetes cluster-ல FastAPI server நல்லா run ஆகுது.",
            "first_token_ms": 10.0,
            "completion_ms": 25.0,
            "cancelled": False,
        }

    captured_clauses: List[NinadaTTSClause] = []

    class _FakeNinadaTTS:
        is_loaded = True

        def load(self, *_a, **_kw) -> None:
            pass

        def create_streaming_preprocessor(self, **kwargs):
            return StreamingTTSPreprocessor(**kwargs)

        def synthesize_preprocessed_clause(self, clause: NinadaTTSClause, **_kwargs):
            captured_clauses.append(clause)
            yield np.zeros(1200, dtype=np.float32), 24000, 4.2

    monkeypatch.setattr(llm, "stream_chat_with_tools", _fake_stream_chat_with_tools)
    monkeypatch.setattr(ws_mod, "reload_env_settings", lambda: cfg)
    monkeypatch.setattr(ws_mod, "get_llm_service", lambda: llm)
    monkeypatch.setattr(ws_mod, "get_tts_service", lambda: _FakeNinadaTTS())

    async def _run() -> List[dict]:
        events: List[dict] = []
        sess = WsVoiceSession(session_id="ws-pp-e2e", websocket=_FakeWs(), settings=cfg)  # type: ignore[arg-type]

        async def _cap(payload: dict) -> bool:
            events.append(payload)
            return True

        sess.send_event = _cap  # type: ignore[method-assign]
        try:
            await sess._run_turn(
                {
                    "type": "text_message",
                    "turn_id": "t-pp-1",
                    "text": "Kubernetes status சொல்லு",
                    "history": [],
                    "settings": {"voice_playback": True, "tts_mode": "backend-onnx"},
                },
                asyncio.Event(),
            )
            return events
        finally:
            await sess.close()

    events = asyncio.run(_run())
    assert len(captured_clauses) >= 2
    assert all(isinstance(c, NinadaTTSClause) for c in captured_clauses)
    assert all("<" not in c.ninada_text and ">" not in c.ninada_text for c in captured_clauses)
    joined_ta = " ".join(c.ninada_text for c in captured_clauses)
    assert "கூபர்நெட்டிஸ்" in joined_ta
    assert "ஃபாஸ்ட் ஏ பி ஐ" in joined_ta
    assert any(abs(c.pause_after_s - 0.30) < 0.01 for c in captured_clauses)
    assert any(e.get("type") == "tts_stream_chunk" for e in events)

