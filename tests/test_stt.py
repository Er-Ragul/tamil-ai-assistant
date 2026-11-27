"""Automated tests for AI4Bharat IndicConformer Tamil INT8 ONNX STT."""

from __future__ import annotations

import numpy as np
import pytest

from app.audio.processing import AudioValidationError, encode_wav_bytes, resample_to_16k, validate_and_prepare_pcm16k
from app.services.stt_service import IndicConformerSTTService, STTServiceError
from app.services.tts_service import RasaTamilTTSService


def test_indicconformer_int8_transcribes_tamil_speech() -> None:
    tts = RasaTamilTTSService()
    stt = IndicConformerSTTService()

    phrase = "வணக்கம், எப்படி இருக்கிறீர்கள்?"
    wav, sr, _, _ = tts.synthesize_waveform(phrase)
    wav_16k = resample_to_16k(wav, sr, 16000)
    res = stt.transcribe_waveform(wav_16k, sample_rate=16000)

    assert res.quantization == "int8"
    assert res.recognition_ms > 0
    assert "வணக்கம்" in res.text, f"Expected Tamil greeting in transcription, got: {res.text!r}"
    # Verify Tamil Unicode range characters are produced
    assert any("\u0B80" <= ch <= "\u0BFF" for ch in res.text)


def test_audio_validation_rejects_corrupt_and_silent_audio() -> None:
    with pytest.raises(AudioValidationError):
        validate_and_prepare_pcm16k(b"not-a-valid-wav-file")

    silent_wav = encode_wav_bytes(np.zeros(16000, dtype=np.float32), sample_rate=16000)
    with pytest.raises(AudioValidationError):
        validate_and_prepare_pcm16k(silent_wav)

    too_short_wav = encode_wav_bytes(np.ones(800, dtype=np.float32) * 0.1, sample_rate=16000)
    with pytest.raises(AudioValidationError):
        validate_and_prepare_pcm16k(too_short_wav)


def test_stt_model_loading_failure_handled_gracefully(tmp_path) -> None:
    from app.config.settings import Settings
    from app.models.manager import ModelManager

    bad_settings = Settings(model_cache_dir=str(tmp_path))
    mgr = ModelManager(settings=bad_settings)
    stt = IndicConformerSTTService(settings=bad_settings, model_manager=mgr)

    with pytest.raises(STTServiceError):
        stt.load(download_if_missing=False)
