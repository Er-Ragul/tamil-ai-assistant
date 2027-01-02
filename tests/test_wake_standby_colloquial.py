"""Automated tests for Respectful Colloquial Tamil, Wake-Word Detection, Standby Mode, and One-Time Intro."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List

import numpy as np
import pytest

from app.config.settings import Settings
from app.services.llm_service import (
    LlamaCppLLMService,
    is_email_draft_request,
    soften_formal_tamil_to_colloquial,
)
from app.services.stt_service import STTResult, normalize_stt_tech_terms
from app.services.wake_word import (
    STANDBY_ACK_REPLY,
    detect_wake_word,
    is_standby_command,
    pick_wake_reply,
)
from app.services.ws_voice_service import WsVoiceSession


class _FakeWs:
    async def send_text(self, _text: str) -> None:
        return None

    async def send_bytes(self, _data: bytes) -> None:
        return None

    async def close(self) -> None:
        return None


def test_colloquial_tamil_softener_fixes_real_log_literary_tamil_with_respect() -> None:
    # Real literary outputs captured from logs/conversations.jsonl
    formal_1 = (
        "மன்னிக்கவும், என்னால் நேரடியாக மின்னஞ்சல் உள்ளடக்கத்தைப் படிக்க முடியாது. "
        "நீங்கள் குறிப்பிட்ட மின்னஞ்சலில் என்ன தகவல் உள்ளது என்று சொன்னால், நான் உங்களுக்கு உதவ முடியும்."
    )
    out_1 = LlamaCppLLMService.clean_response_text(formal_1)
    assert "மன்னிக்கவும்" not in out_1
    assert "மின்னஞ்சல்" not in out_1
    assert "உள்ளடக்க" not in out_1
    assert "நீங்கள்" not in out_1
    assert "சாரிங்க" in out_1
    assert "email" in out_1
    assert "முடியாதுங்க" in out_1
    assert "நீங்க" in out_1

    formal_2 = "உங்களுக்கு உதவ முடிஞ்சதில் எனக்கு மகிழ்ச்சி. வேறு ஏதாவது உதவி வேண்டுமானால் சொல்லுங்கள்."
    out_2 = LlamaCppLLMService.clean_response_text(formal_2)
    assert "சொல்லுங்கள்" not in out_2
    assert "வேண்டுமானால்" not in out_2
    assert "சொல்லுங்க" in out_2
    assert "சந்தோஷம்ங்க" in out_2

    formal_3 = "என்னுடைய நீண்ட கால நினைவகத்தில் அந்த மின்னஞ்சலின் தலைப்பு மற்றும் உள்ளடக்கத்தின் சுருக்கம் உள்ளது."
    out_3 = LlamaCppLLMService.clean_response_text(formal_3)
    assert "நீண்ட கால நினைவகத்தில்" not in out_3
    assert "மின்னஞ்சலின்" not in out_3
    assert "இருக்குங்க" in out_3

    formal_4 = 'Do or die என்பதற்கு தமிழில் "வெற்றி அல்லது தோல்வி" என்று பொருள்.'
    out_4 = LlamaCppLLMService.clean_response_text(formal_4)
    assert "என்று பொருள்" not in out_4
    assert "அர்த்தம்ங்க" in out_4

    # Email drafts and Thirukkural quotes MUST remain verbatim
    draft = "Subject: New Year Wishes\nBody: நீங்கள் நலமாக இருக்க வேண்டும்."
    assert soften_formal_tamil_to_colloquial(draft) == draft
    kural = "இதோ ஒரு திருக்குறள்: அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு."
    assert soften_formal_tamil_to_colloquial(kural) == kural


def test_stt_normalizes_observed_hiranyakashipu_and_kashipu_slips() -> None:
    assert "இரண்யகசிபு" in normalize_stt_tech_terms("ஆஹ் hi கிருநீ கசிபோ, latest emails சொல்லு")
    assert "கசிபு" in normalize_stt_tech_terms("ஆஹ் hi கசிபோ, time என்ன?")


@pytest.mark.parametrize(
    ("phrase", "expect_ready"),
    [
        ("hey hiranyakashipu", False),
        ("kashipu", False),
        ("hi hiranyakashipu", False),
        ("hi kashipu", False),
        ("hiranyakashipu ready ya", True),
        ("kashipu ready ah?", True),
        ("ஹே ஹிரண்யகசிபு", False),
        ("ஹாய் கசிபு", False),
        ("கசிபு ரெடியா?", True),
        ("ஆஹ் hi கிருநீ கசிபோ", False),
        ("hi kasibu", False),
        ("டேய் கசிப்பூ.", False),
        ("ஹே கசிப்போ.", False),
        ("கசிப்பூ", False),
        ("ஹேகரன் இயக்க சிபூ", False),
        ("ஐக்கஷிபூ", False),
    ],
)
def test_wake_word_matches_pure_wake_and_ready_checks(phrase: str, expect_ready: bool) -> None:
    m = detect_wake_word(phrase, ai_name="இரண்யகசிபு")
    assert m.matched is True
    assert m.remaining_text == ""
    assert m.is_ready_check is expect_ready


def test_wake_word_extracts_inline_command_and_rejects_background_speech() -> None:
    m1 = detect_wake_word("hey hiranyakashipu, ippo time enna?", ai_name="இரண்யகசிபு")
    assert m1.matched is True
    assert "time enna" in m1.remaining_text.lower()

    m2 = detect_wake_word("hi kashipu latest emails check pannu", ai_name="இரண்யகசிபு")
    assert m2.matched is True
    assert "latest emails" in m2.remaining_text.lower()

    m_bg1 = detect_wake_word("today weather looks very sunny outside", ai_name="இரண்யகசிபு")
    assert m_bg1.matched is False

    m_bg2 = detect_wake_word("அந்த ஃபைல் எங்க இருக்குன்னு பாரு", ai_name="இரண்யகசிபு")
    assert m_bg2.matched is False

    assert is_standby_command("go to standby") is True
    assert is_standby_command("standby-ல இரு") is True
    assert is_standby_command("கொஞ்சம் வெயிட் பண்ணுங்க") is True
    assert is_standby_command("okay நீ இப்ப stand by லயரு நான் கூப்பட்றப்ப எனக்கு respond பண்ணு.") is True
    assert is_standby_command("check my email") is False

    # Wake replies MUST NOT re-introduce the AI by name
    for ready in (False, True):
        ack = pick_wake_reply(is_ready_check=ready)
        assert "நான் ஹிரண்யகசிபு" not in ack
        assert "நான் இரண்யகசிபு" not in ack


def test_ws_one_time_intro_standby_and_wake_word_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.services.ws_voice_service as ws_mod

    cfg = Settings(persona="GENERAL_ASSISTANT", ai_name="இரண்யகசிபு", ai_title="Tamil Voice AI")
    llm = LlamaCppLLMService(settings=cfg)

    class _FakeStt:
        next_text = ""

        def transcribe_waveform(self, _wav: np.ndarray, _sr: int) -> STTResult:
            txt = normalize_stt_tech_terms(self.next_text)
            return STTResult(
                text=txt,
                raw_text=self.next_text,
                recognition_ms=10.0,
                audio_duration_s=1.0,
                quantization="int8",
            )

    fake_stt = _FakeStt()
    monkeypatch.setattr(ws_mod, "reload_env_settings", lambda: cfg)
    monkeypatch.setattr(ws_mod, "get_llm_service", lambda: llm)
    monkeypatch.setattr(ws_mod, "get_stt_service", lambda: fake_stt)

    async def _run() -> None:
        events: List[Dict[str, Any]] = []
        sess = WsVoiceSession(session_id="ws-wake-test", websocket=_FakeWs(), settings=cfg)  # type: ignore[arg-type]

        async def _capture(payload: Dict[str, Any]) -> bool:
            events.append(payload)
            return True

        sess.send_event = _capture  # type: ignore[method-assign]
        try:
            # 1. First start_greeting introduces ONCE
            await sess._run_greeting_turn(
                {"type": "start_greeting", "turn_id": "g1", "settings": {"voice_playback": False}},
                asyncio.Event(),
            )
            g1_done = next(e for e in events if e.get("type") == "llm_done" and e.get("turn_id") == "g1")
            assert "இரண்யகசிபு" in g1_done["text"]
            assert sess.has_introduced is True

            # 2. Second start_greeting MUST NOT introduce again!
            events.clear()
            await sess._run_greeting_turn(
                {"type": "start_greeting", "turn_id": "g2", "settings": {"voice_playback": False}},
                asyncio.Event(),
            )
            assert not any(e.get("type") == "llm_done" for e in events)
            g2_complete = next(e for e in events if e.get("type") == "turn_complete" and e.get("turn_id") == "g2")
            assert g2_complete.get("skipped_intro") is True

            # 3. User stops responding -> enters quiet STANDBY (NO nagging TTS, NO end_session!)
            events.clear()
            await sess._run_silence_prompt_turn(
                {"type": "user_silence_timeout", "turn_id": "sil-1", "silence_count": 1, "wait_seconds": 12.0},
                asyncio.Event(),
            )
            assert sess.in_standby is True
            assert not any(e.get("type") == "llm_done" for e in events)
            assert any(e.get("type") == "standby_state" and e.get("in_standby") is True for e in events)
            sil_complete = next(e for e in events if e.get("type") == "turn_complete")
            assert sil_complete.get("in_standby") is True
            assert sil_complete.get("end_session") is False

            # Helper: push clear speech PCM into ring buffer
            t_arr = np.linspace(0, 1.0, 16000, dtype=np.float32)
            speech_pcm16 = (0.25 * np.sin(2 * np.pi * 300 * t_arr) * 32767.0).astype("<i2").tobytes()

            # 4. Background speech without wake word while in STANDBY -> silently ignored!
            events.clear()
            fake_stt.next_text = "இந்த படம் நல்லா இருக்கு"
            sess.push_mic_pcm16_bytes(speech_pcm16)
            await sess._run_turn(
                {"type": "speech_end", "turn_id": "bg-1", "settings": {"voice_playback": False}},
                asyncio.Event(),
            )
            assert sess.in_standby is True
            assert any(e.get("type") == "standby_ignored" for e in events)
            assert not any(e.get("type") == "transcript" for e in events)
            assert not any(e.get("type") == "llm_done" for e in events)

            # 5. Wake phrase "hiranyakashipu ready ya" -> wakes up with respectful colloquial Tamil & NO re-intro!
            events.clear()
            fake_stt.next_text = "hiranyakashipu ready ya"
            sess.push_mic_pcm16_bytes(speech_pcm16)
            await sess._run_turn(
                {"type": "speech_end", "turn_id": "wake-1", "settings": {"voice_playback": False}},
                asyncio.Event(),
            )
            assert sess.in_standby is False
            assert any(e.get("type") == "standby_state" and e.get("woke_up") is True for e in events)
            wake_done = next(e for e in events if e.get("type") == "llm_done" and e.get("turn_id") == "wake-1")
            assert "ரெடியா" in wake_done["text"]
            assert "நான் இரண்யகசிபு" not in wake_done["text"]
            assert "நான் ஹிரண்யகசிபு" not in wake_done["text"]

            # 6. Explicit voice standby command puts AI back into STANDBY politely
            events.clear()
            fake_stt.next_text = "standby-ல இரு"
            sess.push_mic_pcm16_bytes(speech_pcm16)
            await sess._run_turn(
                {"type": "speech_end", "turn_id": "sb-1", "settings": {"voice_playback": False}},
                asyncio.Event(),
            )
            assert sess.in_standby is True
            sb_done = next(e for e in events if e.get("type") == "llm_done" and e.get("turn_id") == "sb-1")
            assert sb_done["text"] == STANDBY_ACK_REPLY
        finally:
            await sess.close()

    asyncio.run(_run())


def test_live_log_email_draft_regression_never_stalls_or_hallucinates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Exact failing utterances from logs/conversations.jsonl [22]-[25]
    u_22 = (
        "first and sixth இன்னைக்கு எனக்கு leave வேணும். so அதுக்காக இது முன்னாடியே ஒரு planned leave-ஆ "
        "நான் எடுக்குற idea-ல இருக்கேன். so எனக்கு இதுக்காக வந்து என் manager-அ leave request கேட்டு "
        "ஒரு mail draft பண்ணிவை நான் சொல்றப்ப அது அனுப்பு."
    )
    u_23 = "அதான் எனக்கு வந்து next month ஆஹ் fifth and sixth அன்னைக்கு 2 நாள் வந்து நான் planned leave எடுக்கணும். so அதுக்கான email எனக்கு வேணும்."
    u_25 = "உம், நீ எனக்கு draft பண்ணி காமி."

    assert is_email_draft_request(u_22, []) is True
    assert is_email_draft_request(u_23, [{"role": "user", "content": u_22}]) is True
    assert is_email_draft_request("check my unread emails", []) is False
    assert is_email_draft_request("எனக்கு வந்திருக்க latest emails சொல்லு", []) is False

    # Once a real Subject + Body draft exists, confirming/giving recipient should NOT re-trigger drafting
    completed_draft_hist = [
        {"role": "user", "content": u_23},
        {"role": "assistant", "content": "Subject: Planned Leave Request\nBody:\nDear Manager, I request leave on 5th and 6th."},
    ]
    assert is_email_draft_request("ragul online 4 at gmail dot com-க்கு அனுப்பு", completed_draft_hist) is False
    assert is_email_draft_request("இந்த draft-ஐ கொஞ்சம் formal-ஆ மாத்து", completed_draft_hist) is True

    # Verify generate_email_draft ALWAYS outputs Subject + Body + known recipient even if LLM returns a stall!
    cfg = Settings(persona="GENERAL_ASSISTANT", memory_store_dir=str(tmp_path / "memory"))
    llm = LlamaCppLLMService(settings=cfg)

    class _StallingClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "_StallingClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, *args: Any, **kwargs: Any) -> Any:
            class _Resp:
                status_code = 200

                def json(self) -> Dict[str, Any]:
                    # Simulate the exact hallucinated stall Gemma emitted before the fix!
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": "நீங்க என்ன மாதிரி email-ஐ draft பண்ணனும்னு சொல்லுங்க. நான் உடனே ஒரு draft பண்றேன்."
                                }
                            }
                        ]
                    }

            return _Resp()

    import app.services.llm_service as llm_mod

    monkeypatch.setattr(llm_mod.httpx, "AsyncClient", _StallingClient)

    hist_with_recipient = [
        {"role": "user", "content": u_23},
        {"role": "assistant", "content": "சரிங்க, draft பண்றேன்."},
        {"role": "user", "content": "நான் அனுப்ப வேண்டிய email id சொல்றேன். so அது வந்து ராகுல் online 4 at gmail டாட் com."},
        {"role": "assistant", "content": "சரிங்க, நான் அந்த email-ஐ அனுப்பறேன்."},
    ]
    res = asyncio.run(llm.generate_email_draft(u_25, history=hist_with_recipient))
    assert "Subject:" in res.text
    assert "Body:" in res.text
    assert "fifth and sixth" in res.text.lower() or "leave" in res.text.lower()
    assert "ragulonline4@gmail.com" in res.text
    assert "நீங்க என்ன மாதிரி email-ஐ draft பண்ணனும்னு சொல்லுங்க" not in res.text


def test_live_log_sick_leave_email_confusion_and_meta_stall_rejection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Exact failing utterances from logs/conversations.jsonl [16]-[20]
    u_16 = "எனக்கு வந்து சிக்லீவுக்காக ஒரு email english-ல draft பண்ணிவை நான் சொல்றப்ப அந்த email அனுப்பிச்சிக்கலாம்."
    u_17 = "actual-ஆ நான் சிக் லீவ் ரெக்வெஸ்ட்க்காக email wrap பண்ண சொல்லிருந்தேன்."
    u_19 = "எனக்கு சிக்லீவ் ரெக்வெஸ்ட்டுக்கு ஒரு email drop பண்ணிவை நான் சொல்றப்ப அத சென்ட் பண்ணிக்கலாம்."
    u_20 = "எனக்கு சிக்கலிட் email ready பண்ணி வயி நான் சொல்லும் போது அதை வந்து அமிச்சுக்கலாம்."

    # 1. STT normalization prevents "சிக்லீவ்" -> "Cycling" and "email wrap/drop" -> missed draft
    assert "sick leave" in normalize_stt_tech_terms(u_16).lower()
    assert "sick leave" in normalize_stt_tech_terms(u_17).lower()
    assert "email draft" in normalize_stt_tech_terms(u_17).lower()
    assert "sick leave" in normalize_stt_tech_terms(u_19).lower()
    assert "email draft" in normalize_stt_tech_terms(u_19).lower()
    assert "sick leave" in normalize_stt_tech_terms(u_20).lower()

    # 2. Bogus meta-stall inside Subject:/Body: (from log [16]) MUST NOT poison history or block re-drafting
    poisoned_history = [
        {"role": "user", "content": u_16},
        {
            "role": "assistant",
            "content": (
                "Subject: Email Draft for Cycling Request\n"
                "Body:\n"
                "Please let me know the specific details you would like included in the email regarding "
                "the cycling request so I can draft it for you."
            ),
        },
    ]
    assert is_email_draft_request(u_16, []) is True
    assert is_email_draft_request(u_17, poisoned_history) is True
    assert is_email_draft_request(u_19, poisoned_history) is True
    assert is_email_draft_request(u_20, poisoned_history) is True

    # 3. Even if the 2B LLM emits a meta-stall inside Subject:/Body:, generate_email_draft rejects it
    #    and produces a real ready-to-send Sick Leave Request email!
    cfg = Settings(persona="GENERAL_ASSISTANT", memory_store_dir=str(tmp_path / "memory"))
    llm = LlamaCppLLMService(settings=cfg)

    class _MetaStallClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "_MetaStallClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(self, *args: Any, **kwargs: Any) -> Any:
            class _Resp:
                status_code = 200

                def json(self) -> Dict[str, Any]:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        "Subject: Email Draft for Cycling Request\n"
                                        "Body:\n"
                                        "Please let me know the specific details you would like included so I can draft it for you."
                                    )
                                }
                            }
                        ]
                    }

            return _Resp()

    import app.services.llm_service as llm_mod

    monkeypatch.setattr(llm_mod.httpx, "AsyncClient", _MetaStallClient)

    res = asyncio.run(llm.generate_email_draft(u_16, history=[]))
    assert "Subject: Sick Leave Request" in res.text
    assert "Body:" in res.text
    assert "Cycling" not in res.text
    assert "let me know the specific details" not in res.text.lower()
    assert "not feeling well" in res.text.lower() or "sick leave" in res.text.lower()


