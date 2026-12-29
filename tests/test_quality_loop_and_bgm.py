"""Automated tests for Autonomous Self-Tuning Quality Loop, Stereo BGM Composer, and All-Language Phonetics."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

_TEST_DIR = Path(tempfile.mkdtemp(prefix="voice_guy_loop_test_"))
os.environ["VOICE_GUY_DATA_DIR"] = str(_TEST_DIR)

from voice_guy.api.app import app  # noqa: E402
from voice_guy.security import rate_limiter  # noqa: E402

client = TestClient(app)


def test_all_language_phonetics_and_prosody_guard() -> None:
    from voice_guy.engines.phonetics import clamp_prosody_for_language, normalize_text_for_language

    en_clean, en_lang = normalize_text_for_language("Master to -16 LUFS and -1 dBTP with 320 Hz EQ.", "en")
    assert en_lang == "en"
    assert "L U F S" in en_clean
    assert "decibels true peak" in en_clean
    assert "hertz" in en_clean

    tg_clean, tg_lang = normalize_text_for_language("வணக்கம் மக்களே! Bhogi-ல இருந்து Pongal festival vibe!", "tanglish")
    assert tg_lang == "tanglish"
    assert "போகியில" in tg_clean
    assert "-" not in tg_clean

    hi_clean, hi_lang = normalize_text_for_language("आज के podcast-में हम AI की बात करेंगे।", "hi")
    assert hi_lang == "hi"
    assert "पॉडकास्ट में" in hi_clean

    s_ja, p_ja, _ = clamp_prosody_for_language("ja", 1.4, 3.0, 15.0)
    assert s_ja <= 1.08
    assert p_ja <= 0.75


def test_bgm_composer_endpoints_and_agent_routing() -> None:
    rate_limiter.reset()
    moods = client.get("/v1/bgm/moods")
    assert moods.status_code == 200
    ids = {m["id"] for m in moods.json()["moods"]}
    assert {"carnatic_festive", "lofi_podcast", "cinematic_epic", "corporate_tech", "emotional_piano", "ambient_meditation"}.issubset(ids)

    r = client.post(
        "/v1/bgm-generation",
        data={"prompt": "Pongal Carnatic festive dawn BGM", "duration_seconds": "6", "output_format": "mp3"},
    )
    assert r.status_code == 200
    assert r.headers.get("X-BGM-Mood") == "carnatic_festive"
    assert len(r.content) > 15_000

    # Agent BGM composition
    ag = client.post(
        "/v1/agents/voice_guy_core/chat",
        json={"message": "Compose a 5 second lofi podcast BGM", "speak_reply": False},
    )
    assert ag.status_code == 200
    assert "compose_bgm" in str(ag.json()["steps"])
    assert ag.json()["audio_url"]


def test_autonomous_quality_loop_tts_and_audio_tuning() -> None:
    rate_limiter.reset()
    # 1. Self-tuning TTS on Tamil/Tanglish
    r_tts = client.post(
        "/v1/quality-loop/tts",
        data={
            "text": "வணக்கம் மக்களே! Welcome to VOICE GUY special Pongal podcast!",
            "voice_id": "ta-IN-PallaviNeural",
            "language": "tanglish",
            "expression": "cheerful",
            "target_score": "88",
            "max_iterations": "2",
            "output_format": "mp3",
        },
    )
    assert r_tts.status_code == 200
    q_score = float(r_tts.headers["X-Quality-Score"])
    iters = int(r_tts.headers["X-Tuning-Iterations"])
    assert q_score >= 82.0, f"Expected tuned quality score >= 82, got {q_score}"
    assert 1 <= iters <= 2

    # 2. Create a quiet, noisy, unmastered clip and verify the Self-Tuning Loop improves its score!
    tts_raw = client.post(
        "/v1/text-to-speech/en-IN-PrabhatNeural",
        json={"text": "Voice Guy autonomous quality tuning loop verification.", "output_format": "wav"},
    )
    assert tts_raw.status_code == 200
    raw_wav = _TEST_DIR / "degraded_in.wav"
    raw_wav.write_bytes(tts_raw.content)
    data, sr = sf.read(str(raw_wav), dtype="float32")
    rng = np.random.default_rng(42)
    degraded = np.clip(data * 0.22 + rng.standard_normal(len(data)).astype(np.float32) * 0.018, -0.95, 0.95)
    deg_wav = _TEST_DIR / "degraded_noisy_quiet.wav"
    sf.write(str(deg_wav), degraded, sr, subtype="PCM_16")

    with deg_wav.open("rb") as f:
        tune_r = client.post(
            "/v1/quality-loop/tune",
            data={"target_lufs": "-16.0", "target_score": "88.0", "max_iterations": "2"},
            files={"audio": ("degraded_noisy_quiet.wav", f, "audio/wav")},
        )
    assert tune_r.status_code == 200
    res = tune_r.json()
    assert res["after_score"] > res["before_score"], f"Expected score gain: {res['before_score']} -> {res['after_score']}"
    assert res["after_qc"]["broadcast_compliant"] is True
    assert res["audio_url"]

    # 3. Verify Agent autonomous self-tuning loop trigger on attached audio
    with deg_wav.open("rb") as f:
        ag_r = client.post(
            "/v1/agents/voice_guy_core/converse",
            data={"message": "Auto-tune and improve quality of this audio using the quality loop", "speak_reply": "false"},
            files={"attachment": ("degraded_noisy_quiet.wav", f, "audio/wav")},
        )
    assert ag_r.status_code == 200
    assert "quality_tuning_loop" in str(ag_r.json()["steps"])
    assert "Quality Score" in ag_r.json()["reply"]


def test_upgraded_cinema_sfx_and_always_on_sfx_bgm_loops() -> None:
    rate_limiter.reset()
    # Verify all 8 BGM moods including Tamil Cinema Heroic & Suspense Thriller
    moods = {m["id"] for m in client.get("/v1/bgm/moods").json()["moods"]}
    assert {"carnatic_festive", "tamil_cinema_heroic", "suspense_thriller", "lofi_podcast", "cinematic_epic"}.issubset(moods)

    # Verify Always-On Self-Tuning SFX Loop on physical-modeling cinema & Pongal foley layers
    sfx_r = client.post(
        "/v1/sound-generation",
        json={
            "text": "bronze temple bell followed by boiling pongal pot then celebration fireworks",
            "duration_seconds": 4.5,
            "output_format": "mp3",
        },
    )
    assert sfx_r.status_code == 200
    layers = sfx_r.headers.get("X-SFX-Layers", "")
    assert "temple-bell" in layers
    assert "boiling-pot" in layers
    assert "fireworks" in layers
    assert float(sfx_r.headers["X-Quality-Score"]) >= 85.0
    assert float(sfx_r.headers["X-True-Peak"]) <= -0.8

    # Verify Always-On Self-Tuning BGM Loop on South Indian Cinema Heroic score
    bgm_r = client.post(
        "/v1/bgm-generation",
        data={"prompt": "Tamil cinema heroic mass elevation BGM", "duration_seconds": "6", "output_format": "mp3"},
    )
    assert bgm_r.status_code == 200
    assert bgm_r.headers.get("X-BGM-Mood") == "tamil_cinema_heroic"
    assert float(bgm_r.headers["X-Quality-Score"]) >= 85.0
    assert float(bgm_r.headers["X-True-Peak"]) <= -0.8

