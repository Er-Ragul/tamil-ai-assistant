"""Audio decoding, format validation, 16kHz mono resampling, and WAV encoding."""

from __future__ import annotations

import io
from math import gcd
from typing import Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


class AudioValidationError(ValueError):
    """Raised when incoming audio is unsupported, corrupt, silent, or out of bounds."""


def decode_audio_bytes(
    raw_bytes: bytes,
    *,
    max_bytes: int = 10 * 1024 * 1024,
    content_type: str | None = None,
    raw_pcm_sample_rate: int | None = None,
) -> Tuple[np.ndarray, int]:
    """Decode WAV/FLAC/OGG or raw PCM16/Float32 bytes into float32 mono waveform and sample rate."""
    if not raw_bytes:
        raise AudioValidationError("Empty audio payload received.")
    if len(raw_bytes) > max_bytes:
        raise AudioValidationError(
            f"Audio payload exceeds maximum allowed size ({len(raw_bytes)} > {max_bytes} bytes)."
        )

    # Raw PCM fast path (e.g., WebSocket Int16 or Float32 frames)
    if content_type in ("audio/pcm", "audio/l16", "application/octet-stream") and raw_pcm_sample_rate:
        if len(raw_bytes) % 2 != 0:
            raise AudioValidationError("Invalid raw PCM16 byte length (must be even).")
        pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return pcm, raw_pcm_sample_rate

    try:
        audio, sample_rate = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception as exc:
        raise AudioValidationError(
            f"Unsupported or corrupt audio format. Expected 16kHz WAV/FLAC/OGG PCM. Details: {exc}"
        ) from exc

    if audio.ndim == 2:
        # Downmix multi-channel audio to mono
        audio = np.mean(audio, axis=1, dtype=np.float32)
    elif audio.ndim != 1:
        raise AudioValidationError(f"Unsupported audio channel layout (ndim={audio.ndim}).")

    return np.ascontiguousarray(audio, dtype=np.float32), int(sample_rate)


def resample_to_16k(waveform: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """High-quality polyphase resampling to 16 kHz mono float32."""
    if orig_sr <= 0:
        raise AudioValidationError(f"Invalid audio sample rate: {orig_sr}")
    if orig_sr == target_sr:
        return np.ascontiguousarray(waveform, dtype=np.float32)

    g = gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    resampled = resample_poly(waveform, up, down).astype(np.float32)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def validate_and_prepare_pcm16k(
    raw_bytes: bytes,
    *,
    max_bytes: int = 10 * 1024 * 1024,
    max_duration_seconds: float = 30.0,
    min_duration_seconds: float = 0.15,
    target_sr: int = 16000,
    content_type: str | None = None,
    raw_pcm_sample_rate: int | None = None,
) -> Tuple[np.ndarray, float]:
    """Validate audio, convert to 16kHz mono float32 in [-1, 1], and return (waveform, duration_s)."""
    waveform, orig_sr = decode_audio_bytes(
        raw_bytes,
        max_bytes=max_bytes,
        content_type=content_type,
        raw_pcm_sample_rate=raw_pcm_sample_rate,
    )
    if waveform.size == 0:
        raise AudioValidationError("Audio contains zero samples.")

    waveform = resample_to_16k(waveform, orig_sr, target_sr=target_sr)
    duration_s = float(waveform.shape[0]) / float(target_sr)

    if duration_s < min_duration_seconds:
        raise AudioValidationError(
            f"Speech clip too short ({duration_s:.2f}s < {min_duration_seconds:.2f}s)."
        )
    if duration_s > max_duration_seconds:
        raise AudioValidationError(
            f"Audio duration ({duration_s:.2f}s) exceeds maximum allowed ({max_duration_seconds:.1f}s)."
        )

    # Sanitize NaN/Inf and clip safely
    if not np.isfinite(waveform).all():
        waveform = np.nan_to_num(waveform, nan=0.0, posinf=1.0, neginf=-1.0)
    waveform = np.clip(waveform, -1.0, 1.0)

    # Reject completely silent clips
    rms = float(np.sqrt(np.mean(np.square(waveform))))
    if rms < 1e-5:
        raise AudioValidationError("Audio clip appears to be silence (no speech energy detected).")

    return waveform, duration_s


def encode_wav_bytes(waveform: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode float32 mono waveform into 16-bit PCM WAV bytes."""
    clipped = np.clip(np.asarray(waveform, dtype=np.float32), -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, clipped, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()
