"""Comprehensive native language pronunciation, expression, and multilingual voice cloning tests."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

_TEST_DIR = Path(tempfile.mkdtemp(prefix="voice_guy_native_test_"))
os.environ["VOICE_GUY_DATA_DIR"] = str(_TEST_DIR)

from voice_guy.api.app import app  # noqa: E402
from voice_guy.audio_utils import extract_audio_wav  # noqa: E402
from voice_guy.engines.stt_whisper import transcribe_media  # noqa: E402
from voice_guy.engines.tts_edge import detect_text_language  # noqa: E402
from voice_guy.engines.voice_clone import _estimate_f0_track  # noqa: E402

client = TestClient(app)


def _analyze_audio_metrics(audio_bytes: bytes, name: str) -> dict[str, float]:
    mp3_path = _TEST_DIR / f"{name}.mp3"
    wav_path = _TEST_DIR / f"{name}.wav"
    mp3_path.write_bytes(audio_bytes)
    extract_audio_wav(mp3_path, wav_path, sample_rate=24000, mono=True)
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    dur = len(data) / sr
    rms = float(np.sqrt(np.mean(data * data))) if len(data) else 0.0
    peak = float(np.max(np.abs(data))) if len(data) else 0.0
    f0s = _estimate_f0_track(data, sr)
    median_f0 = float(np.median(f0s))
    return {"duration": round(dur, 2), "rms": round(rms, 4), "peak": round(peak, 4), "f0_hz": round(median_f0, 1)}


NATIVE_SAMPLES: list[tuple[str, str, str, str]] = [
    # (lang_code, expected_locale_prefix, voice_id_requested, native_text)
    ("hi", "hi-IN", "hi-IN-MadhurNeural", "नमस्ते! एजेंट वॉयस में आपका स्वागत है। आपकी आवाज़ अब जीवंत है।"),
    ("ta", "ta-IN", "ta-IN-ValluvarNeural", "வணக்கம்! ஏஜென்ட் வாய்ஸ் உங்களை அன்புடன் வரவேற்கிறது."),
    ("te", "te-IN", "te-IN-MohanNeural", "నమస్కారం! ఏజెంట్ వాయిస్‌కు స్వాగతం. ఇది మీ గొంతుకు ప్రాణం పోస్తుంది."),
    ("kn", "kn-IN", "kn-IN-GaganNeural", "ನಮಸ್ಕಾರ! ಏಜೆಂಟ್ ವಾಯ್ಸ್‌ಗೆ ಸ್ವಾಗತ. ಇದು ನಿಮ್ಮ ಧ್ವನಿಗೆ ಜೀವ ತುಂಬುತ್ತದೆ."),
    ("ml", "ml-IN", "ml-IN-MidhunNeural", "നമസ്കാരം! ഏജന്റ് വോയ്സിലേക്ക് സ്വാഗതം. നിങ്ങളുടെ ശബ്ദം ഇപ്പോൾ കൂടുതൽ വ്യക്തമാണ്."),
    ("mr", "mr-IN", "mr-IN-ManoharNeural", "नमस्कार! एजंट व्हॉइसमध्ये तुमचे स्वागत आहे. आज आपण सुंदर आवाज तयार करूया."),
    ("bn", "bn-IN", "bn-IN-BashkarNeural", "নমস্কার! এজেন্ট ভয়েসে আপনাকে স্বাগতম। এটি আপনার কণ্ঠে প্রাণ ফিরিয়ে আনে।"),
    ("gu", "gu-IN", "gu-IN-NiranjanNeural", "નમસ્તે! એજન્ટ વોઇસમાં તમારું સ્વાગત છે. ચાલો આજે સુંદર અવાજ બનાવીએ."),
    ("ur", "ur-IN", "ur-IN-SalmanNeural", "السلام علیکم! ایجنٹ وائس میں خوش آمدید۔ یہ آپ کی آواز کو نیا رنگ دیتا ہے۔"),
    ("en-IN", "en-IN", "en-IN-NeerjaExpressiveNeural", "Hello! Welcome to Voice Guy, delivering expressive Indian English narration."),
    ("es", "es-", "es-ES-AlvaroNeural", "¡Hola! Bienvenido a Voice Guy, tu estudio de voz gratuito."),
    ("fr", "fr-", "fr-FR-DeniseNeural", "Bonjour ! Bienvenue sur Voice Guy, votre studio vocal libre."),
    ("de", "de-", "de-DE-ConradNeural", "Hallo! Willkommen bei Voice Guy, Ihrem kostenlosen Sprachstudio."),
    ("ja", "ja-", "ja-JP-NanamiNeural", "こんにちは！エージェントボイスへようこそ。自然な音声をお届けします。"),
    ("ko", "ko-", "ko-KR-SunHiNeural", "안녕하세요! 에이전트 보이스에 오신 것을 환영합니다."),
    ("ar", "ar-", "ar-SA-HamedNeural", "مرحباً بكم في إيجنت فويس، استوديو الصوت الذكي المجاني."),
]


def test_native_script_auto_detection() -> None:
    assert detect_text_language("नमस्ते दोस्त, कैसे हो?") == "hi"
    assert detect_text_language("नमस्कार! तुमचे स्वागत आहे.") == "mr"
    assert detect_text_language("வணக்கம் நண்பா, நலமா?") == "ta"
    assert detect_text_language("నమస్కారం, మీరు ఎలా ఉన్నారు?") == "te"
    assert detect_text_language("ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?") == "kn"
    assert detect_text_language("നമസ്കാരം, സുഖമാണോ?") == "ml"
    assert detect_text_language("নমস্কার, আপনি কেমন আছেন?") == "bn"
    assert detect_text_language("નમસ્તે, તમે કેમ છો?") == "gu"
    assert detect_text_language("السلام علیکم، آپ کیسے ہیں؟") == "ur"
    assert detect_text_language("مرحبا بكم في عالم الصوت") == "ar"
    assert detect_text_language("こんにちは、世界") == "ja"
    assert detect_text_language("안녕하세요 여러분") == "ko"
    assert detect_text_language("你好，欢迎使用") == "zh"


def test_all_native_language_voiceovers_pronunciation() -> None:
    for lang, expected_prefix, voice_id, text in NATIVE_SAMPLES:
        r = client.post(
            f"/v1/text-to-speech/{voice_id}",
            json={"text": text, "language_code": lang, "output_format": "mp3"},
        )
        assert r.status_code == 200, f"TTS failed for {lang}: {r.text}"
        resolved = r.headers.get("X-Resolved-Voice", "")
        assert resolved.lower().startswith(expected_prefix.lower()), (
            f"Expected native voice prefix {expected_prefix} for {lang}, got {resolved}"
        )
        metrics = _analyze_audio_metrics(r.content, f"vo_{lang}")
        assert metrics["duration"] >= 1.2, f"Audio too short for {lang}: {metrics}"
        assert metrics["rms"] >= 0.02, f"Audio nearly silent for {lang}: {metrics}"
        assert metrics["peak"] <= 1.0, f"Audio clipped for {lang}: {metrics}"

    # Verify auto-routing: passing Tamil & Hindi text to an English voice auto-switches to native voice!
    r_auto_ta = client.post(
        "/v1/text-to-speech/en-US-ChristopherNeural",
        json={"text": "வணக்கம்! தமிழ் உச்சரிப்பு மிகத் தெளிவாக உள்ளது.", "output_format": "mp3"},
    )
    assert r_auto_ta.status_code == 200
    assert r_auto_ta.headers.get("X-Resolved-Voice", "").startswith("ta-IN-")

    # Round-trip Whisper pronunciation intelligibility check on Indian English & Spanish
    en_stt = transcribe_media(_TEST_DIR / "vo_en-IN.mp3", language="en", model_size="tiny", word_timestamps=False)
    assert "agent" in en_stt["text"].lower() or "welcome" in en_stt["text"].lower(), en_stt["text"]
    es_stt = transcribe_media(_TEST_DIR / "vo_es.mp3", language="es", model_size="tiny", word_timestamps=False)
    assert "hola" in es_stt["text"].lower() or "bienvenido" in es_stt["text"].lower(), es_stt["text"]


def test_voiceover_expressions_prosody_and_intelligibility() -> None:
    line = "This single moment will change everything we know about voice technology!"
    metrics_by_expr: dict[str, dict[str, float]] = {}

    for expr in ("neutral", "dramatic", "cheerful", "excited", "calm", "sad", "whisper"):
        r = client.post(
            "/v1/text-to-speech/en-IN-NeerjaExpressiveNeural",
            json={
                "text": line,
                "output_format": "mp3",
                "voice_settings": {"expression": expr, "style": 0.75},
            },
        )
        assert r.status_code == 200, f"Expression {expr} failed: {r.text}"
        assert r.headers.get("X-Expression") == expr
        metrics_by_expr[expr] = _analyze_audio_metrics(r.content, f"expr_{expr}")
        assert metrics_by_expr[expr]["duration"] >= 1.5
        assert metrics_by_expr[expr]["rms"] >= 0.015

    # Objective prosody verification:
    # 1. Excited must be faster (shorter duration) than dramatic and sad
    assert metrics_by_expr["excited"]["duration"] < metrics_by_expr["dramatic"]["duration"]
    assert metrics_by_expr["excited"]["duration"] < metrics_by_expr["sad"]["duration"]
    # 2. Excited/Cheerful should have higher median F0 than Dramatic
    assert metrics_by_expr["excited"]["f0_hz"] > metrics_by_expr["dramatic"]["f0_hz"]
    assert metrics_by_expr["cheerful"]["f0_hz"] > metrics_by_expr["dramatic"]["f0_hz"]
    # 3. Whisper should be softer than excited
    assert metrics_by_expr["whisper"]["rms"] < metrics_by_expr["excited"]["rms"]

    # Round-trip Whisper intelligibility check on expressive speech
    dram_stt = transcribe_media(_TEST_DIR / "expr_dramatic.mp3", language="en", model_size="tiny", word_timestamps=False)
    assert "moment" in dram_stt["text"].lower() or "voice" in dram_stt["text"].lower(), dram_stt["text"]


def test_multilingual_voice_cloning_pronunciation_and_expression() -> None:
    # Generate a real clean reference voice sample (Indian English male voice)
    ref_r = client.post(
        "/v1/text-to-speech/en-IN-PrabhatNeural",
        json={
            "text": "Good morning everyone. My voice has a steady, clear, and warm tone for multilingual narration.",
            "output_format": "wav",
        },
    )
    assert ref_r.status_code == 200
    ref_wav = _TEST_DIR / "native_speaker_ref.wav"
    ref_wav.write_bytes(ref_r.content)

    # Clone the speaker voice
    with ref_wav.open("rb") as f:
        clone_r = client.post(
            "/v1/voices/add",
            data={"name": "Prabhat Clone", "description": "Indian speaker multilingual clone"},
            files={"files": ("native_speaker_ref.wav", f, "audio/wav")},
        )
    assert clone_r.status_code == 200
    clone_id = clone_r.json()["voice_id"]

    # Test the cloned voice speaking across native languages (WITHOUT even needing manual language_code!)
    clone_tests = [
        ("en", "en-", "Welcome back! This is my cloned voice speaking clearly in English.", "neutral"),
        ("en_dram", "en-", "Listen closely — a brand new era of voice intelligence begins tonight!", "dramatic"),
        ("hi", "hi-IN", "नमस्ते! यह मेरी क्लोन की हुई आवाज़ है जो बिल्कुल स्पष्ट हिंदी बोल रही है।", "storyteller"),
        ("ta", "ta-IN", "வணக்கம்! இது என் குளோன் செய்யப்பட்ட குரல், தமிழில் தெளிவாகப் பேசுகிறது.", "cheerful"),
        ("te", "te-IN", "నమస్కారం! ఇది నా క్లోన్ చేసిన గొంతు, తెలుగులో స్పష్టంగా మాట్లాడుతోంది.", "neutral"),
        ("kn", "kn-IN", "ನಮಸ್ಕಾರ! ಇದು ನನ್ನ ಕ್ಲೋನ್ ಮಾಡಿದ ಧ್ವನಿ, ಕನ್ನಡದಲ್ಲಿ ಸ್ಪಷ್ಟವಾಗಿ ಮಾತನಾಡುತ್ತಿದೆ.", "neutral"),
        ("ml", "ml-IN", "നമസ്കാരം! ഇത് എന്റെ ക്ലോൺ ചെയ്ത ശബ്ദമാണ്, മലയാളത്തിൽ വ്യക്തമായി സംസാരിക്കുന്നു.", "neutral"),
        ("ja", "ja-JP", "こんにちは！これは私のクローン音声です。自然な日本語で話します。", "calm"),
    ]

    clone_metrics: dict[str, dict[str, float]] = {}
    for tag, expected_base_prefix, text, expr in clone_tests:
        r = client.post(
            f"/v1/text-to-speech/{clone_id}",
            json={
                "text": text,
                "output_format": "mp3",
                "voice_settings": {"expression": expr, "similarity_boost": 0.78, "style": 0.65},
            },
        )
        assert r.status_code == 200, f"Cloned voice failed for {tag}: {r.text}"
        assert "voice-guy-vc" in r.headers.get("X-Engine", "")
        resolved_base = r.headers.get("X-Resolved-Voice", "")
        assert resolved_base.lower().startswith(expected_base_prefix.lower()), (
            f"Cloned voice for {tag} routed to {resolved_base}, expected prefix {expected_base_prefix}"
        )
        m = _analyze_audio_metrics(r.content, f"clone_{tag}")
        clone_metrics[tag] = m
        assert m["duration"] >= 1.4
        assert m["rms"] >= 0.02

    # Verify cloned English pronunciation round-trip via Whisper
    en_clone_stt = transcribe_media(_TEST_DIR / "clone_en.mp3", language="en", model_size="tiny", word_timestamps=False)
    assert "cloned" in en_clone_stt["text"].lower() or "welcome" in en_clone_stt["text"].lower() or "voice" in en_clone_stt["text"].lower(), en_clone_stt["text"]

    # Verify dramatic expression on cloned voice drops pitch compared to neutral
    assert clone_metrics["en_dram"]["f0_hz"] < clone_metrics["en"]["f0_hz"]
