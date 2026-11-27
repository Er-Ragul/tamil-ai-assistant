"""Automated tests for Silero VAD v5 ONNX (real ONNX Runtime inference)."""

from __future__ import annotations

import numpy as np
import onnxruntime as ort

from app.audio.processing import resample_to_16k
from app.models.manager import get_model_manager
from app.services.tts_service import RasaTamilTTSService


def _run_silero_frames(audio_16k: np.ndarray) -> list[float]:
    mgr = get_model_manager()
    model_path = mgr.get_model_dir("silero_vad") / "onnx" / "model.onnx"
    assert model_path.is_file(), f"Missing Silero VAD ONNX at {model_path}"

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    state = np.zeros((2, 1, 128), dtype=np.float32)
    ctx = np.zeros(64, dtype=np.float32)
    sr = np.array(16000, dtype=np.int64)

    probs: list[float] = []
    n_frames = len(audio_16k) // 512
    for i in range(n_frames):
        frame = audio_16k[i * 512 : (i + 1) * 512]
        inp = np.concatenate([ctx, frame])[None, :].astype(np.float32)
        ctx = frame[-64:]
        out_prob, state = sess.run(["output", "stateN"], {"input": inp, "state": state, "sr": sr})
        probs.append(float(out_prob[0, 0]))
    return probs


def test_silero_vad_distinguishes_silence_and_tamil_speech() -> None:
    tts = RasaTamilTTSService()
    speech_raw, sr, _, _ = tts.synthesize_waveform("வணக்கம், எப்படி இருக்கிறீர்கள்?")
    speech = resample_to_16k(speech_raw, sr, 16000)

    silence = np.zeros(16000, dtype=np.float32)
    combined = np.concatenate([silence, speech, silence])
    probs = _run_silero_frames(combined)

    sil_frames = 16000 // 512
    speech_frames = len(speech) // 512

    leading_sil_max = max(probs[: sil_frames - 2])
    speech_peak = max(probs[sil_frames + 2 : sil_frames + speech_frames - 2])
    trailing_sil_max = max(probs[sil_frames + speech_frames + 8 :])

    assert leading_sil_max < 0.25, f"Expected low prob on silence, got {leading_sil_max}"
    assert speech_peak > 0.75, f"Expected high prob on Tamil speech, got {speech_peak}"
    assert trailing_sil_max < 0.25, f"Expected low prob on trailing silence, got {trailing_sil_max}"


def test_silero_vad_ignores_short_noise_burst() -> None:
    # 64 ms low-level synthetic click (< 250 ms minSpeechDurationMs)
    rng = np.random.default_rng(42)
    silence = np.zeros(16000, dtype=np.float32)
    short_noise = (rng.standard_normal(1024) * 0.02).astype(np.float32)
    probs = _run_silero_frames(np.concatenate([silence, short_noise, silence]))

    active_frames = sum(1 for p in probs if p >= 0.5)
    active_ms = active_frames * 32
    assert active_ms < 250, f"Short noise burst should not exceed 250ms min speech duration (got {active_ms}ms)"
