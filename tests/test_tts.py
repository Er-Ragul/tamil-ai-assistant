"""Automated tests for gnumanth/ninada v5.1.2 24 kHz ONNX TTS & Tanglish text normalizer."""

from __future__ import annotations

import io
import numpy as np
import soundfile as sf

from app.services.tamil_normalizer import (
    normalize_tamil_for_mms_tts,
    number_to_tamil,
)
from app.services.tts_service import NinadaTTSService
from tests.test_sentences import TAMIL_TEST_SENTENCES


def test_tamil_normalizer_handles_digits_3_and_8_and_mixed_english() -> None:
    assert number_to_tamil(38) == "முப்பத்தி எட்டு"
    norm = normalize_tamil_for_mms_tts("என்னிடம் 38 ரூபாய் உள்ளது. WiFi 100% ok!")
    assert "3" not in norm and "8" not in norm
    assert "முப்பத்தி எட்டு" in norm
    assert "நூறு சதவீதம்" in norm
    assert "வைபை" in norm


def test_ninada_tts_onnx_synthesizes_tamil_tanglish_and_english_categories() -> None:
    tts = NinadaTTSService()
    samples = [
        TAMIL_TEST_SENTENCES["greetings"][0],
        TAMIL_TEST_SENTENCES["numbers_and_dates"][0],
        "வணக்கம், Rahul Multi Speciality Hospital-ல இருந்து பேசுறேன். உங்களுக்கு appointment book பண்ணணுமா?",
        "Hello, welcome to Rahul Multi Speciality Hospital. How can I help you today?",
    ]

    for sentence in samples:
        result = tts.synthesize_wav(sentence)
        assert result.sample_rate == 24000
        assert result.duration_s > 0.4
        assert result.generation_ms > 0
        assert len(result.wav_bytes) > 4000

        audio, sr = sf.read(io.BytesIO(result.wav_bytes), dtype="float32")
        assert sr == 24000
        rms = float(np.sqrt(np.mean(np.square(audio))))
        assert rms > 0.05, f"Synthesized audio RMS too quiet ({rms}) for {sentence!r}"


def test_ninada_tts_normalizes_tanglish_and_phone_numbers_cleanly() -> None:
    tts = NinadaTTSService()
    tts.load(download_if_missing=False)

    text = "வணக்கம், Rahul Hospital-ல இருந்து பேசுறேன். Phone number 9876543210 correct-ஆ?"
    clauses = tts.split_into_tts_clauses(text)
    assert len(clauses) == 2
    for clause_txt, _, lang in clauses:
        assert lang == "ta"
        assert "." not in clause_txt
        assert "?" not in clause_txt

    norm1 = tts.normalize_clause("வணக்கம், Rahul Hospital-ல இருந்து பேசுறேன்.")
    norm2 = tts.normalize_clause("Phone number 9876543210 correct-ஆ?")
    assert "ராகுல்" in norm1 and "ஹாஸ்பிடல்" in norm1
    assert "ஒன்பது எட்டு ஏழு ஆறு ஐந்து" in norm2
    assert "நான்கு மூன்று இரண்டு ஒன்று பூஜ்யம்" in norm2
    assert "கரெக்ட்" in norm2
    assert tts.normalize_clause("... ?!") == ""

    # Pure English routes cleanly to Ninada English specialist
    en_clauses = tts.split_into_tts_clauses("Hello, how can I help you?")
    assert len(en_clauses) == 1 and en_clauses[0][2] == "en"

    result = tts.synthesize_wav("வணக்கம், appointment book பண்ணணுமா?")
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


def test_ninada_tts_compresses_long_internal_pauses_and_continuous_sentences() -> None:
    from app.services.webrtc_service import _extract_continuous_sentences

    # Synthetic 24 kHz audio: 0.4s speech + 0.8s dead pause + 0.4s speech
    sr = 24000
    t = np.arange(int(sr * 0.4), dtype=np.float32) / sr
    speech = (0.25 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    dead_gap = np.zeros(int(sr * 0.8), dtype=np.float32)
    combined = np.concatenate([speech, dead_gap, speech]).astype(np.float32)

    polished = NinadaTTSService._compress_internal_pauses(combined, sr)
    assert polished.size / sr < 1.05
    assert polished.size / sr > 0.85

    r1, rem1 = _extract_continuous_sentences("வணக்கம், Rahul Hospital-ல இருந்து பேசுறேன், ", is_first=True)
    assert r1 == []
    assert "வணக்கம்" in rem1

    r2, rem2 = _extract_continuous_sentences("சரிங்க. Patient age என்னங்க? அடுத்தது", is_first=False)
    assert r2 == ["சரிங்க. Patient age என்னங்க?"]
    assert rem2 == "அடுத்தது"

    tts = NinadaTTSService()
    slices = list(tts.synthesize_waveform_stream("வணக்கம், patient name என்னங்க?"))
    assert len(slices) >= 2
    total_samples = sum(s[0].size for s in slices)
    assert total_samples / 24000.0 > 1.0
    assert all(s[1] == 24000 for s in slices)


def test_tts_pronounces_all_numeric_formats_including_tamil_attached_and_spaced_phones() -> None:
    tts = NinadaTTSService()

    # Tamil-attached numbers like 30வயசு, 108க்கு, 10மணிக்கு must be expanded (never dropped!)
    n1 = tts.normalize_clause("எனக்கு 30வயசு, 108க்கு கால் பண்ணணுமா?")
    assert "முப்பது" in n1 and "நூற்றி எட்டு" in n1
    assert not any(ch.isdigit() for ch in n1)

    # Spaced/hyphenated & +91 phone numbers: Tamil/Tanglish -> Tamil digits, Pure English -> English digits
    n2_ta = tts.normalize_clause("போன் நம்பர் +91 98765 43210.")
    assert "பிளஸ் ஒன்பது ஒன்று" in n2_ta
    assert "ஒன்பது எட்டு ஏழு ஆறு ஐந்து" in n2_ta
    assert "நான்கு மூன்று இரண்டு ஒன்று பூஜ்யம்" in n2_ta
    assert "." not in n2_ta

    n2_en = tts.normalize_clause("Phone number +91 98765 43210.")
    assert "plus nine one" in n2_en
    assert "nine eight seven six five" in n2_en
    assert "four three two one zero" in n2_en

    # Anti-trailing-double comma grouping avoids clause-final repeated digits (9940012345 -> 9940, 012345)
    phone_norm = tts.normalize_clause("9940012345", lang="ta")
    assert "ஒன்பது ஒன்பது நான்கு பூஜ்யம், பூஜ்யம் ஒன்று இரண்டு மூன்று நான்கு ஐந்து" == phone_norm

    # Matching user input phone language: phone_lang="en" uses Tamil-script English digits in ta_female voice!
    phone_en_in_ta = tts.normalize_clause("Phone number 7010623482 correct-ஆ?", lang="ta", phone_lang="en")
    assert "செவன் ஜீரோ ஒன் ஜீரோ சிக்ஸ், டூ த்ரீ போர் எய்ட் டூ" in phone_en_in_ta
    phone_ta_in_ta = tts.normalize_clause("Phone number 7010623482 correct-ஆ?", lang="ta", phone_lang="ta")
    assert "ஏழு பூஜ்யம் ஒன்று பூஜ்யம் ஆறு, இரண்டு மூன்று நான்கு எட்டு இரண்டு" in phone_ta_in_ta

    # Initialed names ('V. பானு', 'V.Banu', 'S. K. Rahul') must NOT split at initial '.' and pronounce crisp initial + pause
    init_clauses = tts.split_into_tts_clauses("சரிங்க, V. பானு தானே? உங்க age எத்தனைங்க?")
    assert len(init_clauses) == 2
    assert "வீ, பானு" in init_clauses[0][0]
    assert "எஸ், கே, ராகுல்" in tts.normalize_clause("S. K. Rahul", lang="ta")

    # Comma-formatted numbers, times without duplicating மணி, decimals (intact across '.'), percentages, Tamil numerals
    n3_clauses = tts.split_into_tts_clauses(
        "காலை 10:30 மணிக்கு கட்டணம் 1,500 ரூபாய், டெம்பரேச்சர் 98.6, 25% தள்ளுபடி, ௩௫."
    )
    assert len(n3_clauses) == 1
    n3 = n3_clauses[0][0]
    assert "பத்து முப்பது மணிக்கு" in n3
    assert "ஆயிரத்தி ஐநூறு" in n3
    assert "புள்ளி ஆறு" in n3
    assert "இருபத்தி ஐந்து சதவீதம்" in n3
    assert "முப்பத்தி ஐந்து" in n3
    assert "." not in n3
    assert not any(ch.isdigit() for ch in n3)


def test_tts_adds_comma_pause_after_every_embedded_english_word() -> None:
    tts = NinadaTTSService()

    # Inline English words in Tamil sentences each get a comma pause for crisp Ninada pronunciation
    norm_a = tts.normalize_clause("உங்க appointment book பண்ணணுமா?", lang="ta")
    assert norm_a == "உங்க அப்பாயிண்ட்மென்ட், புக், பண்ணணுமா"

    norm_b = tts.normalize_clause(
        "Cancel பண்றதுக்கு பதிலா வேற date-க்கு reschedule பண்ணிக்கலாமா?",
        lang="ta",
    )
    assert "கேன்சல்," in norm_b
    assert "டேட் க்கு," in norm_b
    assert "ரீஷெட்யூல்," in norm_b

    norm_c = tts.normalize_clause("உங்க cancellation revoke ஆயிடுச்சு, active-ஆ இருக்கு.", lang="ta")
    assert "கேன்சலேஷன்," in norm_c
    assert "ரிவோக்," in norm_c
    assert "ஆக்டிவ் ஆ," in norm_c


def test_tts_slower_pacing_and_tanglish_articulation_cushion() -> None:
    from app.config import Settings
    from app.services.tts_service import _effective_clause_length_scale

    # Verify code defaults (Female + Studio HiFi-GAN v1 + 0.85 speed) independent of live .env edits
    defaults = Settings(_env_file=None)
    assert defaults.tts_speaker_id == 0  # Female default
    assert defaults.tts_emotion_id == 1  # Studio HiFi-GAN v1 default
    assert defaults.tts_voice_speed == 0.85
    assert defaults.tts_length_scale >= 1.15
    assert Settings(_env_file=None, tts_voice_speed=1.25).tts_length_scale == 0.8
    assert Settings(_env_file=None, tts_voice_speed=0.75).tts_length_scale == 1.333

    # Tanglish-dense Tamil clauses get an extra pacing cushion over plain Tamil clauses
    plain_ls = _effective_clause_length_scale("வணக்கம் எப்படி இருக்கீங்க", 1.18, "ta")
    tanglish_ls = _effective_clause_length_scale("உங்க அப்பாயிண்ட்மென்ட்ட புது டேட்டுக்கு ரீஷெட்யூல் பண்ணிடலாமா", 1.18, "ta")
    assert plain_ls == 1.18
    assert tanglish_ls > plain_ls

    tts = NinadaTTSService()
    sample = "உங்க அப்பாயிண்ட்மென்ட்ட புது டேட்டுக்கு ரீஷெட்யூல் பண்ணிடலாமா?"
    fast_res = tts.synthesize_wav(sample, length_scale=1.0)
    slow_res = tts.synthesize_wav(sample, length_scale=defaults.tts_length_scale)
    assert slow_res.duration_s > fast_res.duration_s
