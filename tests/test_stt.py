"""Automated tests for TelegramMessenger/TinyASR INT4 Zapformer Tamil/Tanglish STT."""

from __future__ import annotations

import numpy as np
import pytest

from app.audio.processing import AudioValidationError, encode_wav_bytes, resample_to_16k, validate_and_prepare_pcm16k
from app.services.stt_service import STTServiceError, TinyASRTamilSTTService
from app.services.tts_service import NinadaTTSService


def test_tinyasr_int4_transcribes_tamil_tanglish_and_english_speech() -> None:
    tts = NinadaTTSService()
    stt = TinyASRTamilSTTService()

    phrase = "வணக்கம், எப்படி இருக்கிறீர்கள்?"
    wav, sr, _, _ = tts.synthesize_waveform(phrase)
    wav_16k = resample_to_16k(wav, sr, 16000)
    res = stt.transcribe_waveform(wav_16k, sample_rate=16000)

    assert res.quantization == "int4"
    assert res.recognition_ms > 0
    assert len(res.words) >= 1
    assert "வணக்கம்" in res.text, f"Expected Tamil greeting in transcription, got: {res.text!r}"
    assert any("\u0B80" <= ch <= "\u0BFF" for ch in res.text)

    # Verify Tanglish code-switching with context biasing
    wav_tg, sr_tg, _, _ = tts.synthesize_waveform("எனக்கு sick leave-க்காக ஒரு email draft பண்ணி வை.")
    res_tg = stt.transcribe_waveform(resample_to_16k(wav_tg, sr_tg, 16000), sample_rate=16000)
    assert "email" in res_tg.text.lower() or "draft" in res_tg.text.lower(), f"Got: {res_tg.text!r}"

    # Verify pure English recognition via Ninada en_female -> TinyASR
    wav_en, sr_en, _, _ = tts.synthesize_waveform("Draft a sick leave email for my manager.", force_lang="en")
    res_en = stt.transcribe_waveform(resample_to_16k(wav_en, sr_en, 16000), sample_rate=16000)
    assert "sick leave" in res_en.text.lower(), f"Expected 'sick leave' in English transcription, got: {res_en.text!r}"
    assert "email" in res_en.text.lower(), f"Expected 'email' in English transcription, got: {res_en.text!r}"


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
    stt = TinyASRTamilSTTService(settings=bad_settings, model_manager=mgr)

    with pytest.raises(STTServiceError):
        stt.load(download_if_missing=False)


def test_spoken_tamil_tanglish_and_english_numbers_convert_to_digits() -> None:
    from app.services.tamil_normalizer import convert_spoken_tamil_numbers_to_digits

    assert convert_spoken_tamil_numbers_to_digits("என் வயசு முப்பத்தி அஞ்சு") == "என் வயசு 35"
    assert convert_spoken_tamil_numbers_to_digits("வயசு முப்பத்தைந்து") == "வயசு 35"
    assert convert_spoken_tamil_numbers_to_digits("இருபத்தி ஐந்து") == "25"
    assert convert_spoken_tamil_numbers_to_digits("வயசு நாப்பது") == "வயசு 40"
    assert convert_spoken_tamil_numbers_to_digits("காலை பத்து மணி") == "காலை 10 மணி"
    assert convert_spoken_tamil_numbers_to_digits("நூற்ற எட்டுக்கு கால் பண்ணுங்க") == "108க்கு கால் பண்ணுங்க"
    assert convert_spoken_tamil_numbers_to_digits("இரண்டாயிரத்து இருபத்தி ஆறு") == "2026"

    # Tamil & Tanglish & English phone numbers -> clean 10-digit string
    assert (
        convert_spoken_tamil_numbers_to_digits(
            "ஒன்பது எட்டு ஏழு ஆறு ஐந்து நான்கு மூன்று இரண்டு ஒன்று பூஜ்ஜியம்"
        )
        == "9876543210"
    )
    assert (
        convert_spoken_tamil_numbers_to_digits(
            "நைன் எயிட் செவன் சிக்ஸ் ஃபைவ் ஃபோர் த்ரீ டூ ஒன் ஜீரோ"
        )
        == "9876543210"
    )
    assert (
        convert_spoken_tamil_numbers_to_digits(
            "டபுள் நைன் ஃபோர் ஜீரோ ஒன் டூ த்ரீ ஃபோர் ஃபைவ் சிக்ஸ்"
        )
        == "9940123456"
    )
    # Real-world IndicConformer & Whisper phonetic variants captured from live logs
    assert convert_spoken_tamil_numbers_to_digits("என் போன் நம்பர் வந்து 7 டோபள் 3 நீன் 1 ஏட் 213 ஏஐட்") == "என் போன் நம்பர் வந்து 7339182138"
    assert convert_spoken_tamil_numbers_to_digits("போன் நம்பர் தான் 733 நீன் 1 ஏட் 213 ஏஐட்") == "போன் நம்பர் தான் 7339182138"
    assert convert_spoken_tamil_numbers_to_digits("ஆ என்னுடைய போன் நம்பர் வந்து 733 நன் 1 ஏயட் 213 ஏயட்") == "ஆ என்னுடைய போன் நம்பர் வந்து 7339182138"
    assert convert_spoken_tamil_numbers_to_digits("மை போன் நம்பர் 7 ஜெரோ 1 ஜெரோிக்ஸ் 234 ஏ்") == "மை போன் நம்பர் 701062348"
    assert convert_spoken_tamil_numbers_to_digits("ாகோட வயசு இருபத்த 8") == "ாகோட வயசு 28"
    assert convert_spoken_tamil_numbers_to_digits("493 எண்பத்த 2") == "49382"
    assert convert_spoken_tamil_numbers_to_digits("7, W3, 9182138") == "7339182138"
    assert convert_spoken_tamil_numbers_to_digits("Your phone number is 7010 six-two 3482") == "Your phone number is 7010623482"
    assert convert_spoken_tamil_numbers_to_digits("My phone is 987-654-3210 and age thirty five") == "My phone is 9876543210 and age 35"

    # Formal Tamil paired phone numbers (peer-e120371b3f7a.json & peer-1403f95c1900.json Turn 5)
    assert convert_spoken_tamil_numbers_to_digits("எழுபது பத்து அறுவத்தி 2 முப்பத்தினாலு 82.") == "7010623482."
    assert (
        convert_spoken_tamil_numbers_to_digits("எஸ், ஆஹ், phone number வந்து எலுவது 10 அறுவத்ரெண்டு 3482.")
        == "எஸ், ஆஹ், phone number வந்து 7010623482."
    )
    assert convert_spoken_tamil_numbers_to_digits("7010 அறுவத்ரெண்டு 34 எம்பத்து 2.") == "7010623482."
    assert convert_spoken_tamil_numbers_to_digits("எட்நூத்தி 42") == "842"
    # Regression (peer-39df05371f97.json & peer-217e2a31cdb7.json): adaptive multi-style formal/mixed phone numbers
    assert (
        convert_spoken_tamil_numbers_to_digits("எழுபது பத்து அறுவத்தி ரெண்டு மூணு நானூத்தி எண்பத்தி ரெண்டு")
        == "7010623482"
    )
    # Natural boundary overlap ('34' + '482' -> 11 digits with shared boundary '4') recovers clean 10-digit 7010623482
    assert (
        convert_spoken_tamil_numbers_to_digits("எழுவது பத்து அறுவத்ரெண்டு முப்பத்தி நாலு நானூத்தி எண்பத்தி ரெண்டு.")
        == "7010623482."
    )
    # Hundreds + pairs (3+2+2+3), thousands, hesitation fillers mid-number, English 'oh' as zero, mixed Tamil+English
    assert (
        convert_spoken_tamil_numbers_to_digits("எழுநூத்தி முப்பத்தி மூணு தொண்ணூத்தி ஒன்னு எண்பத்தி ரெண்டு நூத்தி முப்பத்தெட்டு.")
        == "7339182138."
    )
    assert (
        convert_spoken_tamil_numbers_to_digits("ஏழாயிரத்து பத்து அறுவத்ரெண்டு மூவாயிரத்து நானூத்தி எண்பத்தி ரெண்டு")
        == "7010623482"
    )
    assert convert_spoken_tamil_numbers_to_digits("7010 அறுவத்ரெண்டு ஆஹ் 3482") == "7010623482"
    assert convert_spoken_tamil_numbers_to_digits("seven oh one oh six two three four eight two") == "7010623482"
    assert convert_spoken_tamil_numbers_to_digits("எழுபது 10 six-two முப்பத்தி நாலு eight two") == "7010623482"
    assert convert_spoken_tamil_numbers_to_digits("ஆயிரத்து ஐநூறு") == "1500"
    assert convert_spoken_tamil_numbers_to_digits("five hundred twenty three") == "523"
    assert (
        convert_spoken_tamil_numbers_to_digits("எழுபது, பத்து, அறுபத்தி இரண்டு, முப்பத்தி நான்கு, எண்பத்தி இரண்டு")
        == "7010623482"
    )
    assert (
        convert_spoken_tamil_numbers_to_digits("தொண்ணூற்றி எட்டு நாற்பது பதினொன்று இருபத்தி இரண்டு முப்பத்தி மூன்று")
        == "9840112233"
    )
    assert convert_spoken_tamil_numbers_to_digits("எட்டு இரண்டு") == "82"

    # Must preserve Tamil article 'ஒரு' when standalone
    assert convert_spoken_tamil_numbers_to_digits("ஒரு அப்பாயிண்ட்மென்ட் வேணும்") == "ஒரு அப்பாயிண்ட்மென்ட் வேணும்"


def test_tinyasr_bilingual_stt_converts_spoken_tamil_numbers_to_digits() -> None:
    from app.services.tamil_normalizer import detect_spoken_phone_language

    assert detect_spoken_phone_language("ஏழு பூஜ்யம் ஒன்று பூஜ்யம் ஆறு இரண்டு மூன்று நான்கு எட்டு இரண்டு") == "ta"
    assert detect_spoken_phone_language("எழுபது பத்து அறுவத்தி 2 முப்பத்தினாலு 82.") == "ta"
    assert detect_spoken_phone_language("எஸ், ஆஹ், phone number வந்து எலுவது 10 அறுவத்ரெண்டு 3482.") == "ta"
    assert detect_spoken_phone_language("7010 அறுவத்ரெண்டு 34 எம்பத்து 2.") == "ta"
    assert detect_spoken_phone_language("எழுபது, பத்து, அறுபத்தி இரண்டு, முப்பத்தி நான்கு, எண்பத்தி இரண்டு") == "ta"
    assert detect_spoken_phone_language("seven zero one zero six two three four eight two") == "en"
    assert detect_spoken_phone_language("செவன் ஜீரோ ஒன் ஜீரோ சிக்ஸ் டூ த்ரீ போர் எய்ட் டூ") == "en"
    assert detect_spoken_phone_language("7010-623482") == "en"
    assert detect_spoken_phone_language("என் வயசு முப்பது") is None

    tts = NinadaTTSService()
    stt = TinyASRTamilSTTService()
    stt.load(download_if_missing=False)
    assert stt.is_bilingual_loaded is True

    # Ninada VITS uses stochastic duration sampling; verify spoken Tamil & English phone styles cleanly
    best_ta = None
    for _ in range(3):
        wav_ta, sr_ta, _, _ = tts.synthesize_waveform("போன் நம்பர் 7010623482.", phone_lang="ta")
        best_ta = stt.transcribe_waveform(resample_to_16k(wav_ta, sr_ta, 16000), sample_rate=16000)
        if "7010623482" in best_ta.text:
            break
    assert best_ta is not None
    assert "7010623482" in best_ta.text, f"Expected 10-digit phone 7010623482 (Tamil), got: {best_ta.text!r}"

    best_en = None
    for _ in range(3):
        wav_en, sr_en, _, _ = tts.synthesize_waveform("Phone number 7010623482.", phone_lang="en", force_lang="en")
        best_en = stt.transcribe_waveform(resample_to_16k(wav_en, sr_en, 16000), sample_rate=16000)
        if "7010623482" in best_en.text:
            break
    assert best_en is not None
    assert "7010623482" in best_en.text, f"Expected 10-digit phone 7010623482 (English), got: {best_en.text!r}"
