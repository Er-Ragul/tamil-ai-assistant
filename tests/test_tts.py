"""Automated tests for prasadvittaldev/pocket-tts-tamil-onnx-int4 Tamil Female TTS & text normalizer."""

from __future__ import annotations

import io
import numpy as np
import soundfile as sf

from app.services.tamil_normalizer import (
    normalize_tamil_for_mms_tts,
    number_to_tamil,
    split_into_prosody_clauses,
)
from app.services.tts_service import PocketTamilTTSService
from tests.test_sentences import TAMIL_TEST_SENTENCES


def test_tamil_normalizer_handles_digits_3_and_8_and_mixed_english() -> None:
    assert number_to_tamil(38) == "முப்பத்தி எட்டு"
    norm = normalize_tamil_for_mms_tts("என்னிடம் 38 ரூபாய் உள்ளது. WiFi 100% ok!")
    assert "3" not in norm and "8" not in norm
    assert "முப்பத்தி எட்டு" in norm
    assert "நூறு சதவீதம்" in norm
    assert "வைபை" in norm


def test_pocket_tts_onnx_synthesizes_all_tamil_categories() -> None:
    tts = PocketTamilTTSService()
    samples = [
        TAMIL_TEST_SENTENCES["greetings"][0],
        TAMIL_TEST_SENTENCES["numbers_and_dates"][0],
        TAMIL_TEST_SENTENCES["tamil_english_mixed"][0],
    ]

    for sentence in samples:
        result = tts.synthesize_wav(sentence)
        assert result.sample_rate == 24000
        assert result.duration_s > 0.4
        assert result.generation_ms > 0
        assert len(result.wav_bytes) > 4000

        # Verify valid PCM16 WAV decoding at 24 kHz and non-silent waveform
        audio, sr = sf.read(io.BytesIO(result.wav_bytes), dtype="float32")
        assert sr == 24000
        rms = float(np.sqrt(np.mean(np.square(audio))))
        assert rms > 0.05, f"Synthesized audio RMS too quiet ({rms}) for {sentence!r}"


def test_pocket_tts_normalizes_punctuation_and_phone_numbers_cleanly() -> None:
    tts = PocketTamilTTSService()
    tts.load(download_if_missing=False)

    text = "ஹலோ, நான் சாரா பேசுறேன். போன் நம்பர் 9876543210 கரெக்டா?"
    clauses = split_into_prosody_clauses(text, max_chars=140)
    assert len(clauses) == 2
    assert clauses[0][1] >= 0.35

    norm1 = tts.normalize_clause(clauses[0][0])
    norm2 = tts.normalize_clause(clauses[1][0])
    # Pocket TTS Tamil strips commas and maps '?'/'!' to '.' to avoid <unk>/comma artifacts
    assert "," not in norm1 and norm1.endswith(".")
    assert "?" not in norm2 and norm2.endswith(".")
    assert "நைன் எய்ட் செவன் சிக்ஸ் பைவ்" in norm2
    assert tts.normalize_clause("... ?!") == ""

    result = tts.synthesize_wav("வணக்கம், நான் சாரா பேசுறேன்.")
    assert result.normalized_text.endswith(".")
    assert result.duration_s > 1.0


def test_realtime_2_to_3_word_streaming_phrase_extractor() -> None:
    from app.api.ws import _extract_ready_sentences

    # Incomplete 3rd word should NOT split mid-word
    ready, rem = _extract_ready_sentences("ஹலோ, நான் ராகுல்", is_first=True)
    assert ready == []
    assert rem == "ஹலோ, நான் ராகுல்"

    # As soon as 3rd word completes with space, first chunk flushes immediately
    ready, rem = _extract_ready_sentences("ஹலோ, நான் ராகுல்ஸ் ", is_first=True)
    assert ready == ["ஹலோ, நான் ராகுல்ஸ்"]
    assert rem == ""

    # Comma after 2 words also flushes immediately on first chunk
    ready2, rem2 = _extract_ready_sentences("சரிங்க சார், இப்போ ", is_first=True)
    assert ready2 == ["சரிங்க சார்,"]
    assert rem2 == "இப்போ "

    # Subsequent chunks prefer punctuation and flush every ~6 complete words otherwise
    ready3, rem3 = _extract_ready_sentences(
        "மல்டி ஸ்பெஷாலிட்டி ஹாஸ்பிடல்ல இருந்து சாரா பேசுறேன். சொல்லுங்க",
        is_first=False,
    )
    assert ready3 == ["மல்டி ஸ்பெஷாலிட்டி ஹாஸ்பிடல்ல இருந்து சாரா பேசுறேன்."]
    assert rem3 == "சொல்லுங்க"


def test_pocket_tts_compresses_long_internal_pauses_and_continuous_sentences() -> None:
    from app.services.webrtc_service import _extract_continuous_sentences

    # Synthetic 24 kHz audio: 0.4s speech + 0.8s dead pause + 0.4s speech
    sr = 24000
    t = np.arange(int(sr * 0.4), dtype=np.float32) / sr
    speech = (0.25 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    dead_gap = np.zeros(int(sr * 0.8), dtype=np.float32)
    combined = np.concatenate([speech, dead_gap, speech]).astype(np.float32)

    polished = PocketTamilTTSService._compress_internal_pauses(combined, sr)
    # 0.8s pause should be compressed down to ~0.12s (total ~0.92s vs 1.60s original)
    assert polished.size / sr < 1.05
    assert polished.size / sr > 0.85

    # Continuous sentence splitter must NOT split on commas or tiny 1-word openers
    r1, rem1 = _extract_continuous_sentences("வணக்கம், ராகுல் ஹாஸ்பிடல்ல இருந்து பேசுறேன், ")
    assert r1 == []
    assert "வணக்கம்" in rem1

    r2, rem2 = _extract_continuous_sentences("சரிங்க. பேஷண்ட் வயசு என்னங்க? அடுத்தது")
    assert r2 == ["சரிங்க. பேஷண்ட் வயசு என்னங்க?"]
    assert rem2 == "அடுத்தது"
