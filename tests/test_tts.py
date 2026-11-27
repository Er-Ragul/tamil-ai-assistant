"""Automated tests for MatiasLin/sherpa-onnx-vits-rasa-13 Tamil Female TTS & text normalizer."""

from __future__ import annotations

import io
import numpy as np
import soundfile as sf

from app.services.tamil_normalizer import normalize_tamil_for_mms_tts, number_to_tamil
from app.services.tts_service import RasaTamilTTSService
from tests.test_sentences import TAMIL_TEST_SENTENCES


def test_tamil_normalizer_handles_digits_3_and_8_and_mixed_english() -> None:
    assert number_to_tamil(38) == "முப்பத்தி எட்டு"
    norm = normalize_tamil_for_mms_tts("என்னிடம் 38 ரூபாய் உள்ளது. WiFi 100% ok!")
    assert "3" not in norm and "8" not in norm
    assert "முப்பத்தி எட்டு" in norm
    assert "நூறு சதவீதம்" in norm
    assert "வைபை" in norm


def test_rasa13_onnx_synthesizes_all_tamil_categories() -> None:
    tts = RasaTamilTTSService()
    samples = [
        TAMIL_TEST_SENTENCES["greetings"][0],
        TAMIL_TEST_SENTENCES["numbers_and_dates"][0],
        TAMIL_TEST_SENTENCES["numbers_and_dates"][1],
        TAMIL_TEST_SENTENCES["tamil_english_mixed"][0],
    ]

    for sentence in samples:
        result = tts.synthesize_wav(sentence)
        assert result.sample_rate == 24000
        assert result.speaker_id == 18
        assert result.duration_s > 0.4
        assert result.generation_ms > 0
        assert len(result.wav_bytes) > 4000

        # Verify valid PCM16 WAV decoding at 24 kHz and non-silent waveform
        audio, sr = sf.read(io.BytesIO(result.wav_bytes), dtype="float32")
        assert sr == 24000
        rms = float(np.sqrt(np.mean(np.square(audio))))
        assert rms > 0.01, f"Synthesized audio RMS too quiet ({rms}) for {sentence!r}"
