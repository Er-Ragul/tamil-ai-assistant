"""Automated tests for gnumanth/ninada v5.1.2 24 kHz ONNX TTS & upgraded Tamil/English normalizer."""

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
        "Hello, welcome to Rahul Multi Speciality Hospital. Your appointment is confirmed for December 15 at 10:30 AM.",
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

    # Verify both Female (0) Studio and Male (1) Mobile/Studio voices synthesize cleanly
    res_f = tts.synthesize_wav("வணக்கம், உங்க phone number 7010623482.", speaker_id=0, emotion_id=1)
    res_m = tts.synthesize_wav("வணக்கம், உங்க phone number 7010623482.", speaker_id=1, emotion_id=0)
    assert res_f.speaker_id == 0 and res_f.duration_s > 0.8
    assert res_m.speaker_id == 1 and res_m.duration_s > 0.8


def test_ninada_tts_pronounces_numbers_in_english_and_routes_pure_english_natively() -> None:
    tts = NinadaTTSService()
    tts.load(download_if_missing=False)

    text = "வணக்கம், Rahul Hospital-ல இருந்து பேசுறேன். Phone number 9876543210 correct-ஆ?"
    clauses = tts.split_into_tts_clauses(text)
    assert len(clauses) == 2
    for clause_txt, _, lang in clauses:
        assert lang == "ta"
        assert not any(ch.isdigit() for ch in clause_txt)

    norm1 = tts.normalize_clause("வணக்கம், Rahul Hospital-ல இருந்து பேசுறேன்.")
    norm2 = tts.normalize_clause("Phone number 9876543210 correct-ஆ?")
    assert "ராகுல்" in norm1 and "ஹாஸ்பிடல்ல" in norm1
    # Numbers are pronounced in English by default with crisp single-Aytham Ninada phonetics!
    assert "நைன் எய்ட் செவன் சிக்ஸ் ஃபைவ், ஃபோர் த்ரீ டூ ஒன் ஜீரோ" in norm2
    assert "கரெக்டா" in norm2
    assert tts.normalize_clause("... ?!") == ""

    # Pure English sentences route natively to Ninada Indian English specialist (`en_female` / `en`)
    en_clauses = tts.split_into_tts_clauses(
        "Hello, welcome to Rahul Hospital. Your appointment is on December 15 at 10:30 AM."
    )
    assert len(en_clauses) == 2
    assert all(lang == "en" for _, _, lang in en_clauses)
    joined_en = " ".join(c for c, _, _ in en_clauses)
    assert "fifteen" in joined_en.lower()
    assert "ten thirty" in joined_en.lower()
    assert not any(ch.isdigit() for ch in joined_en)

    result = tts.synthesize_wav("வணக்கம், appointment book பண்ணணுமா?")
    assert result.duration_s > 1.0


def test_realtime_2_to_3_word_streaming_phrase_extractor() -> None:
    from app.api.ws import _extract_ready_sentences

    ready, rem = _extract_ready_sentences("ஹலோ, நான் ராகுல்", is_first=True)
    assert ready == []
    assert rem == "ஹலோ, நான் ராகுல்"

    ready, rem = _extract_ready_sentences("ஹலோ, நான் ராகுல்ஸ் ", is_first=True)
    assert ready == ["ஹலோ, நான் ராகுல்ஸ்"]
    assert rem == ""

    ready2, rem2 = _extract_ready_sentences("சரிங்க சார், இப்போ ", is_first=True)
    assert ready2 == ["சரிங்க சார்,"]
    assert rem2 == "இப்போ "

    ready3, rem3 = _extract_ready_sentences(
        "மல்டி ஸ்பெஷாலிட்டி ஹாஸ்பிடல்ல இருந்து சாரா பேசுறேன். சொல்லுங்க",
        is_first=False,
    )
    assert ready3 == ["மல்டி ஸ்பெஷாலிட்டி ஹாஸ்பிடல்ல இருந்து சாரா பேசுறேன்."]
    assert rem3 == "சொல்லுங்க"


def test_ninada_tts_compresses_long_internal_pauses_and_continuous_sentences() -> None:
    from app.services.ws_voice_service import _extract_continuous_sentences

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
    assert total_samples / 24000.0 > 0.8
    assert all(s[1] == 24000 for s in slices)


def test_tts_pronounces_all_numeric_formats_in_english_including_attached_and_phones() -> None:
    tts = NinadaTTSService()

    # Tamil-attached numbers like 30வயசு, 108க்கு must be expanded in English (never dropped!)
    n1 = tts.normalize_clause("எனக்கு 30வயசு, 108க்கு கால் பண்ணணுமா?")
    assert "தர்ட்டி" in n1 and "ஒன் ஜீரோ எய்ட்" in n1
    assert not any(ch.isdigit() for ch in n1)

    # Spaced/hyphenated & +91 phone numbers default to crisp English digits
    n2_en = tts.normalize_clause("போன் நம்பர் +91 98765 43210.")
    assert "பிளஸ் நைன் ஒன்" in n2_en
    assert "நைன் எய்ட் செவன் சிக்ஸ் ஃபைவ்" in n2_en
    assert "ஃபோர் த்ரீ டூ ஒன் ஜீரோ" in n2_en

    # Default phone_lang="en" vs explicit phone_lang="ta"
    phone_en = tts.normalize_clause("Phone number 7010623482 correct-ஆ?")
    assert "செவன் ஜீரோ ஒன் ஜீரோ சிக்ஸ், டூ த்ரீ ஃபோர் எய்ட் டூ" in phone_en
    phone_ta = tts.normalize_clause("Phone number 7010623482 correct-ஆ?", phone_lang="ta")
    assert "ஏழு பூஜ்யம் ஒன்று பூஜ்யம் ஆறு, இரண்டு மூன்று நான்கு எட்டு இரண்டு" in phone_ta

    # Initialed names ('V. பானு', 'S. K. Rahul') must NOT split at initial '.' and pronounce crisp initial + pause
    init_clauses = tts.split_into_tts_clauses("சரிங்க, V. பானு தானே? உங்க age 28 தானே?")
    assert len(init_clauses) == 2
    assert "வீ, பானு" in init_clauses[0][0]
    assert "ட்வென்ட்டி எய்ட்" in init_clauses[1][0]
    assert "எஸ், கே, ராகுல்" in tts.normalize_clause("S. K. Rahul", lang="ta")

    # Comma-formatted numbers, times, decimals (intact across '.'), percentages, Tamil numerals -> ALL English!
    n3_clauses = tts.split_into_tts_clauses(
        "காலை 10:30 AM கட்டணம் ₹1,500, டெம்பரேச்சர் 98.6, 25% தள்ளுபடி, வயசு ௩௫."
    )
    assert any("நைன்ட்டி எய்ட் பாயிண்ட் சிக்ஸ்" in c for c, _, _ in n3_clauses)
    n3 = " ".join(c for c, _, _ in n3_clauses)
    assert "டென் தர்ட்டி ஏ எம்" in n3
    assert "ஒன் தவுசண்ட் ஃபைவ் ஹண்ட்ரெட் ரூபீஸ்" in n3
    assert "நைன்ட்டி எய்ட் பாயிண்ட் சிக்ஸ்" in n3
    assert "ட்வென்ட்டி ஃபைவ் பர்சன்ட்" in n3
    assert "தர்ட்டி ஃபைவ்" in n3
    assert not any(ch.isdigit() for ch in n3)


def test_tts_curated_english_overrides_sandhi_fusion_and_unseen_english_words() -> None:
    tts = NinadaTTSService()

    # Anti-slur spacing ('டிஜிட், ஃபோன்') + Tamil sandhi suffix fusion ('update-க்கு' -> 'அப்டேட்டுக்கு')
    norm_a = tts.normalize_clause("சரிங்க, appointment update-க்கு உங்க 10 digit phone number சொல்றீங்களா?")
    assert "அப்பாயிண்ட்மென்ட் அப்டேட்டுக்கு" in norm_a
    assert "டென் டிஜிட், ஃபோன் நம்பர்" in norm_a

    # Single-Aytham 'ஃபிப்டீன்' (never double 'ஃபிஃப்டீன்') & Tamil sandhi fusion
    norm_b = tts.normalize_clause(
        "Cancel பண்றதுக்கு பதிலா Friday date-க்கு reschedule பண்ணிக்கலாமா?"
    )
    assert "கேன்சல்" in norm_b
    assert "ஃப்ரைடே" in norm_b
    assert "டேட்டுக்கு" in norm_b
    assert "ரீஷெட்யூல்" in norm_b

    norm_c = tts.normalize_clause(
        "Sorry-ங்க, உங்க cancellation revoke ஆயிடுச்சு, available-ஆ இருக்கு, slow-ஆ 10 digits-உம் சொல்லுங்க, stomach pain."
    )
    assert "சாரிங்க" in norm_c
    assert "கேன்சலேஷன்" in norm_c
    assert "ரிவோக்" in norm_c
    assert "அவைலபிளா" in norm_c
    assert "ஸ்லோவா" in norm_c
    assert "டென் டிஜிட்ஸும்" in norm_c
    assert "ஸ்டமக்" in norm_c

    norm_d = tts.normalize_clause(
        "OK-ங்க, patient ராகுல்-க்கு December 15-ல இருந்து 2 days-குள்ள 108 ambulance-க்கு call பண்ணுங்க."
    )
    assert "ஓகேங்க" in norm_d
    assert "பேஷன்ட் ராகுலுக்கு" in norm_d
    assert "டிசம்பர் ஃபிப்டீன்ல" in norm_d
    assert "ஃபிஃப்" not in norm_d
    assert "டூ டேஸுக்குள்ள" in norm_d
    assert "ஒன் ஜீரோ எய்ட் ஆம்புலன்ஸுக்கு" in norm_d

    # Unseen English words + acronyms in Tanglish clauses transliterate cleanly with zero Latin leftovers
    norm_e = tts.normalize_clause("உங்க cardiology report மற்றும் MRI scan consultation-க்கு ready-ஆ இருக்கு.")
    assert "கார்டியாலஜி" in norm_e
    assert "எம் ஆர் ஐ" in norm_e
    assert "கன்சல்டேஷனுக்கு" in norm_e
    assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in norm_e)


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


def test_tts_medical_departments_specialists_and_all_19_doctors_phonetics() -> None:
    from app.config.state_config import get_persona_states_registry

    tts = NinadaTTSService()
    directory_text = (
        "நம்ம hospital-ல General Medicine, Cardiology, Gynaecology, Orthopedics, Neurology, ENT, "
        "Dermatology, Pulmonology, Urology, Nephrology, Oncology, மற்றும் Psychiatry specialists இருக்காங்க. "
        "உங்களுக்கு எந்த department doctor-அ பாக்கணும்னு சொல்றீங்களா?"
    )
    norm_dir = tts.normalize_clause(directory_text, lang="ta")
    for expected in (
        "ஜெனரல் மெடிசின்",
        "கார்டியாலஜி",
        "கைனகாலஜி",
        "ஆர்த்தோபீடிக்ஸ்",
        "நியூராலஜி",
        "இ என் டி",
        "டெர்மட்டாலஜி",
        "பல்மனாலஜி",
        "யூராலஜி",
        "நெஃப்ராலஜி",
        "ஆன்காலஜி",
        "சைக்கியாட்ரி",
        "ஸ்பெஷலிஸ்ட்",
        "டிபார்ட்மென்ட்",
    ):
        assert expected in norm_dir, f"Expected {expected!r} in {norm_dir!r}"
    assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in norm_dir)
    assert ", ," not in norm_dir

    # Check multi-department phrases, specialists, and trailing initials
    norm_multi = tts.normalize_clause(
        "சரிங்க, Cardiology / Heart Care-க்கு Dr. Bharath G, Dr. N. Vishwanathan மற்றும் "
        "Obstetrics & Gynaecology-க்கு Dr. Manjula S இருக்காங்க.",
        lang="ta",
    )
    assert "கார்டியாலஜி, ஹார்ட் கேருக்கு" in norm_multi
    assert "டாக்டர் பரத், ஜீ" in norm_multi
    assert "டாக்டர் என், விஸ்வநாதன்" in norm_multi
    assert "ஆப்ஸ்டெட்ரிக்ஸ் அண்ட் கைனகாலஜிக்கு" in norm_multi
    assert "டாக்டர் மஞ்சுளா, எஸ் இருக்காங்க" in norm_multi

    # Every one of the 19 doctors and their consulting departments must normalize with zero Latin chars or double commas
    reg = get_persona_states_registry()
    for doc in reg.get_doctors("RECEPTIONIST"):
        sentence = f"சரிங்க, {doc.name} ({doc.department}) doctor-க்கு note பண்ணிட்டேன்."
        norm_doc = tts.normalize_clause(sentence, lang="ta")
        assert norm_doc.startswith("சரிங்க, டாக்டர் ")
        assert ", ," not in norm_doc
        assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in norm_doc), f"Latin leaked in {norm_doc!r}"

    # Verify ENT (Otorhinolaryngology) and Neurosurgery & Spine Surgery specifically
    norm_ent = tts.normalize_clause("Dr. Rajesh Samuel Ajit George (ENT (Otorhinolaryngology))", lang="ta")
    assert "ராஜேஷ் சாமுவேல் அஜித் ஜார்ஜ்" in norm_ent
    assert "இ என் டி, ஓட்டோரைனோலாரிங்காலஜி" in norm_ent
    assert ", ," not in norm_ent

    norm_neuro = tts.normalize_clause("Dr. Nagesh Chandra (Neurosurgery & Spine Surgery)", lang="ta")
    assert "நாகேஷ் சந்திரா" in norm_neuro
    assert "நியூரோசர்ஜரி அண்ட் ஸ்பைன் சர்ஜரி" in norm_neuro

    # Verify Ninada ONNX synthesizes the full Doctor Directory cleanly
    res = tts.synthesize_wav(directory_text)
    assert res.sample_rate == 24000
    assert res.duration_s > 4.0


def test_tts_numeric_pacing_cushion_and_natural_pauses() -> None:
    from app.services.tts_service import _effective_clause_length_scale

    tts = NinadaTTSService()

    # Numeric clauses get gentler, steadier pacing than plain Tamil (especially phone digit runs!)
    plain_ls = _effective_clause_length_scale("வணக்கம் எப்படி இருக்கீங்க", 1.18, "ta")
    age_ls = _effective_clause_length_scale("வயசு தர்ட்டி, டேட் ட்வென்ட்டி சிக்ஸ்", 1.18, "ta")
    phone_ls = _effective_clause_length_scale("நைன் ஜீரோ டூ ஃபைவ் செவன், நைன் செவன் ஒன் சிக்ஸ் ஜீரோ", 1.18, "ta")
    assert age_ls >= plain_ls + 0.08
    assert phone_ls >= plain_ls + 0.12

    # Natural flowing AM/PM without mid-time stutter commas, plus natural "hours" -> "அவர்ஸ்"
    norm_hours = tts.normalize_clause("Daily morning 8 AM-ல இருந்து night 9 PM வரைக்கும். 24 hours open.", lang="ta")
    assert "அவர்ஸ்" in norm_hours
    assert "எய்ட் ஏ எம்ல" in norm_hours
    assert "நைன் பி எம்" in norm_hours

    norm_half = tts.normalize_clause(
        "Dr. Manjula S 10:30 AM-ல இருந்து 1:30 PM வரைக்கும் available-ஆ இருப்பாங்க. நீங்க அந்த time-குள்ள வந்துடுங்க.",
        lang="ta",
    )
    assert "டாக்டர் மஞ்சுளா, எஸ்" in norm_half
    assert "மஞ்சுளா ச்" not in norm_half
    assert "டென் தர்ட்டி ஏ எம்ல" in norm_half
    assert "ஒன் தர்ட்டி பி எம்" in norm_half
    assert "டைமுக்குள்ள" in norm_half
    assert "டைம்குள்ள" not in norm_half

    # Question/exclamation prosody preserved into Ninada's native punctuation vocab
    norm_q = tts.normalize_clause("உங்களுக்கு எந்த doctor availability பத்தி தெரிஞ்சுக்கணும்?", lang="ta")
    assert norm_q.endswith("?")
    assert "அவைலபிலிட்டி" in norm_q
    tts.load(download_if_missing=False)
    q_ids = tts._encode_ninada_ids(norm_q, "ta")
    q_id = tts._vocabs["ta"]["char_to_id"]["?"]
    assert q_id in q_ids[0].tolist()

    # Synthesize real mixed Tamil-English question & confirmation audio (both Male & Female)
    for spk in (0, 1):
        res_mix = tts.synthesize_wav(
            "General Medicine-க்கு Dr. Arun Prasath இருக்காங்க, அவங்க 9 AM-ல இருந்து 5 PM வரைக்கும் available-ஆ இருப்பாங்க. "
            "அவங்களுக்கு appointment book பண்ணலாமா?",
            speaker_id=spk,
            emotion_id=1,
        )
        assert res_mix.sample_rate == 24000
        assert res_mix.duration_s > 2.0
        audio, _ = sf.read(io.BytesIO(res_mix.wav_bytes), dtype="float32")
        assert float(np.sqrt(np.mean(np.square(audio)))) > 0.05

    norm_phone = tts.normalize_clause("உங்க phone number 9025797160 correct-ஆ?", lang="ta")
    assert "நம்பர், நைன் ஜீரோ டூ ஃபைவ் செவன், நைன் செவன் ஒன் சிக்ஸ் ஜீரோ" in norm_phone

    # Inter-sentence pauses are calm (>= 0.30s) rather than rushed
    clauses = tts.split_into_tts_clauses("சரிங்க, ஒரு நிமிஷம் இருங்க. இப்போ உங்க appointment confirm ஆயிடுச்சு.")
    assert len(clauses) == 2
    assert clauses[0][1] >= 0.30


def test_bilingual_email_reading_routes_english_subjects_and_fixes_tamil_phonetics() -> None:
    from app.services.n8n_webhook_service import N8nWebhookResult, format_n8n_result_for_speech

    tts = NinadaTTSService()
    tts.load(download_if_missing=False)

    res = N8nWebhookResult(
        ok=True,
        request_id="req-email-tts",
        tool="check_email",
        display_name="Check Email",
        channel="email",
        action="check",
        status="success",
        summary="",
        count=5,
        items=[
            {"id": "1", "from": "Google Play <googleplay-noreply@google.com>", "subject": "Quarterly reminder about Google Play terms and policies"},
            {"id": "2", "from": "Truecaller <hello@updates.truecaller.com>", "subject": "Is your Truecaller protection up to date?"},
            {"id": "3", "from": "No-IP <noreply@noip.com>", "subject": "Our SSL Sale Runs Through New Year's Eve"},
            {"id": "4", "from": "noreply@github.com", "subject": "Re: [URGENT] 🔥 PR #42 &amp; Alert — https://github.com/org/repo"},
            {"id": "5", "from": "Facebook <notification@priority.facebookmail.com>", "subject": "6 new notifications"},
        ],
    )
    _, spoken = format_n8n_result_for_speech(res)
    clauses = tts.split_into_tts_clauses(spoken, phone_lang="ta")

    # Opening + 3 emails (Tamil intro + phonetically transliterated subject each) + closing = 8 clauses
    # ALL clauses MUST stay in ONE consistent Tamil voice (`ta`) — never switching mid-reply to `en.onnx`!
    assert len(clauses) == 8
    assert all(lang == "ta" for _, _, lang in clauses)
    assert "இமெயில்ஸ்" in clauses[0][0]
    assert "கூகுள் பிளே" in clauses[1][0]
    assert "குவார்ட்டர்லி" in clauses[2][0] and "பாலிசீஸ்" in clauses[2][0]
    assert "ட்ரூகாலர்" in clauses[3][0]
    assert "ட்ரூகாலர்" in clauses[4][0] and "ப்ரொடெக்ஷன்" in clauses[4][0]
    assert "நோ ஐ பி" in clauses[5][0]
    assert "எஸ் எஸ் எல்" in clauses[6][0] and "சேல்" in clauses[6][0]
    assert "இமெயில்ஸ்" in clauses[7][0]
    for c_text, _, _ in clauses:
        assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in c_text), f"Latin leak: {c_text}"

    # Single-word English greeting inside Tamil utterance still merges into Tamil voice (never jarring switch)
    greet_clauses = tts.split_into_tts_clauses("Hello! நான் இரண்யகசிபு.")
    assert len(greet_clauses) == 1
    assert greet_clauses[0][2] == "ta"
    assert "ஹலோ, நான் இரண்யகசிபு" in greet_clauses[0][0]

    # Verify Tamil/Tanglish fallback transliterator handles No-IP, unseen magic-e & -ies cleanly
    norm_ta = tts.normalize_clause("உங்களுக்கு emails, No-IP, Truecaller, policies மற்றும் sale alerts வந்துருக்கு.", lang="ta")
    assert "இமெயில்ஸ்" in norm_ta
    assert "நோ ஐ பி" in norm_ta
    assert "ட்ரூகாலர்" in norm_ta
    assert "பாலிசீஸ்" in norm_ta
    assert "சேல்" in norm_ta
    assert not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in norm_ta)

    # Synthesize real male single-voice email speech and verify clean audio energy
    audio_res = tts.synthesize_wav(spoken, speaker_id=1, emotion_id=1, phone_lang="ta", force_lang="ta")
    assert audio_res.sample_rate == 24000
    assert audio_res.duration_s > 8.0
    wav, _ = sf.read(io.BytesIO(audio_res.wav_bytes), dtype="float32")
    assert float(np.sqrt(np.mean(np.square(wav)))) > 0.08


def test_tanglish_cmudict_phonetics_and_single_voice_lock() -> None:
    import re
    from app.services.tanglish_phonetics import transliterate_english_word_for_ninada

    tts = NinadaTTSService()
    tts.load(download_if_missing=False)

    # 1. Pure-English streamed sentences MUST stay locked to `ta` when `force_lang="ta"`
    draft = (
        "Subject: Sick Leave Request.\n"
        "Dear Manager,\n"
        "I am writing to inform you that I will be unable to come to office today due to fever."
    )
    draft_clauses = tts.split_into_tts_clauses(draft, force_lang="ta")
    assert len(draft_clauses) >= 3
    assert all(lang == "ta" for _, _, lang in draft_clauses)
    joined = " ".join(c[0] for c in draft_clauses)
    assert "சப்ஜெக்ட்" in joined
    assert "டியர் மேனேஜர்" in joined
    assert "ஐ ஆம் ரைட்டிங்" in joined
    assert "அனேபிள்" in joined
    assert "ஆஃபீஸ்" in joined
    assert not re.search(r"[A-Za-z]", joined)
    assert not re.search(r"்[அஆஇஈஉஊஎஏஐஒஓஔ]", joined)

    # 2. "I am" vs "8 AM" / "10:30 PM" disambiguation
    norm_iam = tts.normalize_clause("I am fine, thank you.", lang="ta")
    assert "ஐ ஆம் ஃபைன்" in norm_iam
    assert "ஏ எம்" not in norm_iam

    norm_time = tts.normalize_clause("Meeting 8 AM-க்கு start ஆகும், 10:30 PM வரைக்கும் இருக்கும்.", lang="ta")
    assert "எய்ட் ஏ எமுக்கு" in norm_time
    assert "டென் தர்ட்டி பி எம்" in norm_time

    # 3. Silent-letter, CMUdict & curated Tanglish words pronounce naturally without Latin/split-vowel bugs
    expected_words = {
        "knowledge": "நாலஜ்",
        "island": "ஐலன்ட்",
        "listen": "லிஸன்",
        "honest": "ஆனஸ்ட்",
        "receipt": "ரிஸீட்",
        "thought": "தாட்",
        "through": "த்ரூ",
        "international": "இன்டர்னேஷனல்",
        "professional": "ப்ரஃபெஷனல்",
        "anniversary": "அனிவர்சரி",
        "airport": "ஏர்போர்ட்",
        "biryani": "பிரியாணி",
        "DocuSign": "டாக்யுசைன்",
        "SendGrid": "சென்ட்கிரிட்",
        "March": "மார்ச்",
        "January": "ஜனவரி",
        "IT": "ஐ டி",
        "it": "இட்",
        "don't": "டோன்ட்",
        "can't": "கான்ட்",
        "I'm": "ஐயம்",
        "it's": "இட்ஸ்",
        "you're": "யூவர்",
        "didn't": "டிடன்ட்",
    }
    for word, expected_ta in expected_words.items():
        got = transliterate_english_word_for_ninada(word)
        assert got == expected_ta, f"{word}: expected {expected_ta!r}, got {got!r}"
        assert "ஃஃ" not in got
        assert not re.search(r"்[அஆஇஈஉஊஎஏஐஒஓஔ]", got)

    # 4. Path & extension cleanup ("~/demo/ragul.xd") and email address speech ("ragul@gmail.com")
    norm_path = tts.normalize_clause("~/demo/ragul.xd file-ல Hello World content add பண்ணிட்டேன்.", lang="ta")
    assert "ஹோம்" in norm_path and "டெமோ" in norm_path and "டாட் எக்ஸ் டி" in norm_path
    assert "ஹலோ வேர்ல்ட்" in norm_path
    assert not re.search(r"[A-Za-z]", norm_path)

    # 5. Empirically tuned Ninada ta.onnx English phonology rules:
    #    - Word-initial CH -> `ட்ச` (`check`, `change`, `chat`, `charger`, `checklist`)
    #    - `-ings` / `-ngl-` -> `ங்க்ஸ்` / `ங்க்ல` (`greetings`, `settings`, `meetings`, `Tanglish`)
    #    - Zero vowel hiatus (`doing` -> `டூயிங்`, `casual` -> `கேஷுவல்`)
    #    - Voiceless `talk` (`ட்டாக்`), voiced-B `GB`/`USB` (`ஜீபி`/`யூஎஸ்பி`), Indian names (`Surya` -> `சூர்யா`),
    #      colon label pause (`Subject: ...` -> `சப்ஜெக்ட், ...`), and email `@` + `.com` (`அட் ஜிமெயில் டாட் காம்`)
    norm_draft = tts.normalize_clause(
        "Subject: Casual Greetings! Body: Hey Surya, just wanted to say hi and hope you are doing great! Talk soon.",
        lang="ta",
    )
    assert "சப்ஜெக்ட், கேஷுவல் கிரீட்டிங்க்ஸ்" in norm_draft
    assert "பாடி, ஹே சூர்யா" in norm_draft
    assert "வான்டட் டு ஸே ஹாய்" in norm_draft
    assert "டூயிங் கிரேட்" in norm_draft
    assert "ட்டாக் சூன்" in norm_draft

    norm_tools = tts.normalize_clause(
        "Email sent to ragul@gmail.com. Settings change பண்ணிட்டு, meetings checklist check பண்ணுங்க; 8 GB RAM & USB charger ready.",
        lang="ta",
    )
    assert "ராகுல் அட் ஜிமெயில் டாட் காம்" in norm_tools
    assert "செட்டிங்க்ஸ் ட்சேஞ்ச்" in norm_tools
    assert "மீட்டிங்க்ஸ் ட்செக்லிஸ்ட் ட்செக்" in norm_tools
    assert "ஜீபி" in norm_tools and "யூஎஸ்பி ட்சார்ஜர்" in norm_tools

    # 6. Real Ninada Male & Female synthesis with `force_lang="ta"`
    for spk in (1, 0):
        res = tts.synthesize_wav(
            "Python-ல list comprehension என்பது concise-ஆவும் readable-ஆவும் list create பண்ற ஒரு smart way.",
            speaker_id=spk,
            emotion_id=1,
            force_lang="ta",
        )
        assert res.sample_rate == 24000
        assert res.duration_s > 2.5
        wav, _ = sf.read(io.BytesIO(res.wav_bytes), dtype="float32")
        assert float(np.sqrt(np.mean(np.square(wav)))) > 0.08




