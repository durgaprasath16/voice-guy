"""Tests for Senior Sound Engineer EBU R128 QC, Pro Mastering Chains, and Sound Engineer Agent."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

_TEST_DIR = Path(tempfile.mkdtemp(prefix="voice_guy_master_test_"))
os.environ["VOICE_GUY_DATA_DIR"] = str(_TEST_DIR)

from voice_guy.api.app import app  # noqa: E402
from voice_guy.security import rate_limiter  # noqa: E402

client = TestClient(app)


def test_mastering_presets_and_audio_qc() -> None:
    rate_limiter.reset()
    pr = client.get("/v1/mastering/presets")
    assert pr.status_code == 200
    ids = {p["id"] for p in pr.json()["presets"]}
    assert {"podcast_broadcast", "cinema_trailer", "audiobook_acx", "indian_cinema_dub", "social_reels"}.issubset(ids)

    tts = client.post(
        "/v1/text-to-speech/en-IN-PrabhatNeural",
        json={"text": "Testing broadcast loudness metering and spectral balance in Voice Guy.", "output_format": "wav"},
    )
    assert tts.status_code == 200
    src_wav = _TEST_DIR / "qc_src.wav"
    src_wav.write_bytes(tts.content)

    with src_wav.open("rb") as f:
        qc_r = client.post("/v1/audio-qc", files={"audio": ("qc_src.wav", f, "audio/wav")})
    assert qc_r.status_code == 200
    qc = qc_r.json()
    assert -40.0 <= qc["integrated_lufs"] <= 0.0
    assert qc["snr_db"] > 5.0
    assert len(qc["spectral_balance_pct"]) == 6
    assert len(qc["engineer_notes"]) >= 1


def test_pro_mastering_hits_broadcast_and_acx_targets() -> None:
    rate_limiter.reset()
    tts = client.post(
        "/v1/text-to-speech/en-IN-NeerjaExpressiveNeural",
        json={"text": "Mastering ensures warm clarity, clean consonants, and consistent streaming loudness.", "output_format": "wav"},
    )
    assert tts.status_code == 200
    raw_wav = _TEST_DIR / "master_src.wav"
    raw_wav.write_bytes(tts.content)

    # Podcast Broadcast (-16 LUFS)
    with raw_wav.open("rb") as f:
        m_pod = client.post(
            "/v1/mastering",
            data={"preset": "podcast_broadcast", "output_format": "mp3"},
            files={"audio": ("master_src.wav", f, "audio/wav")},
        )
    assert m_pod.status_code == 200
    after_lufs = float(m_pod.headers["X-After-LUFS"])
    after_tp = float(m_pod.headers["X-True-Peak"])
    assert -18.5 <= after_lufs <= -13.5, f"Podcast LUFS out of range: {after_lufs}"
    assert after_tp <= -0.5, f"True peak too hot: {after_tp}"

    # Audiobook ACX (-19 LUFS, -3.0 dBTP)
    with raw_wav.open("rb") as f:
        m_acx = client.post(
            "/v1/mastering",
            data={"preset": "audiobook_acx", "output_format": "mp3"},
            files={"audio": ("master_src.wav", f, "audio/wav")},
        )
    assert m_acx.status_code == 200
    acx_lufs = float(m_acx.headers["X-After-LUFS"])
    acx_tp = float(m_acx.headers["X-True-Peak"])
    assert -22.0 <= acx_lufs <= -16.5, f"ACX LUFS out of range: {acx_lufs}"
    assert acx_tp <= -2.0, f"ACX peak too hot: {acx_tp}"


def test_sound_engineer_persona_qa_and_autonomous_mastering() -> None:
    rate_limiter.reset()
    # 1. Sound engineer Q&A
    qa = client.post(
        "/v1/agents/agent_sound_engineer/chat",
        json={"message": "What LUFS and EQ settings should I use for podcast and ACX audiobooks?", "speak_reply": False},
    )
    assert qa.status_code == 200
    reply = qa.json()["reply"]
    assert "lufs" in reply.lower() or "acx" in reply.lower() or "hz" in reply.lower()

    # 2. Autonomous QC & Mastering on attached audio
    tts = client.post(
        "/v1/text-to-speech/en-US-GuyNeural",
        json={"text": "Voice Guy autonomous sound engineer mastering check.", "output_format": "wav"},
    )
    clip = _TEST_DIR / "agent_master_in.wav"
    clip.write_bytes(tts.content)

    with clip.open("rb") as f:
        qc_turn = client.post(
            "/v1/agents/agent_sound_engineer/converse",
            data={"message": "Run a loudness QC check on this audio", "speak_reply": "false"},
            files={"attachment": ("agent_master_in.wav", f, "audio/wav")},
        )
    assert qc_turn.status_code == 200
    assert "LUFS" in qc_turn.json()["reply"]

    with clip.open("rb") as f:
        mst_turn = client.post(
            "/v1/agents/agent_sound_engineer/converse",
            data={"message": "Master this for Indian cinema dubbing", "speak_reply": "false"},
            files={"attachment": ("agent_master_in.wav", f, "audio/wav")},
        )
    assert mst_turn.status_code == 200
    assert "indian_cinema_dub" in str(mst_turn.json()["steps"])
    assert mst_turn.json()["audio_url"]


def test_tamil_tanglish_phonetic_engine_and_prosody_guard() -> None:
    from voice_guy.engines.tamil_phonetics import (
        clamp_tamil_native_prosody,
        is_tanglish_text,
        normalize_tamil_for_tts,
        normalize_tanglish_for_native_tts,
    )

    assert is_tanglish_text("வணக்கம் மக்களே! Welcome to our Pongal podcast!")
    assert is_tanglish_text("Vanakkam makkale! Semma Pongal vibe today!")
    assert not is_tanglish_text("வணக்கம்! அனைவருக்கும் இனிய பொங்கல் நல்வாழ்த்துகள்!")

    norm_ta = normalize_tamil_for_tts("அனைவருக்கும் தைப்பொங்கல் நல்வாழ்த்துக்கள்! பொங்கலோ பொங்கல்!")
    assert "தைப் பொங்கல்" in norm_ta
    assert "நல்வாழ்த்துகள்" in norm_ta
    assert "பொங்கலோ, பொங்கல்" in norm_ta

    norm_tg = normalize_tanglish_for_native_tts(
        "Bhogi-ல ஆரம்பிச்சு farmers-க்கும் nature-க்கும் நன்றி! Correct-ஆ சொன்னீங்க!"
    )
    assert "போகியில" in norm_tg
    assert "ஃபார்மர்ஸுக்கும்" in norm_tg
    assert "நேச்சருக்கும்" in norm_tg
    assert "கரெக்டா" in norm_tg
    assert "-" not in norm_tg

    s, p, v = clamp_tamil_native_prosody(1.25, 2.4, 15.0)
    assert s <= 1.05
    assert -0.55 <= p <= 0.55
    assert v <= 8.0


def test_masterclass_adaptive_tamil_studio_mastering() -> None:
    rate_limiter.reset()
    tts = client.post(
        "/v1/text-to-speech/ta-IN-PallaviNeural",
        json={
            "text": "வணக்கம் மக்களே! Welcome to our Pongal special podcast! இன்னைக்கு festival vibe next level!",
            "language_code": "tanglish",
            "output_format": "wav",
            "voice_settings": {"expression": "cheerful", "style": 0.6},
        },
    )
    assert tts.status_code == 200
    assert tts.headers.get("X-Detected-Language") == "tanglish"
    ta_wav = _TEST_DIR / "tamil_mc_in.wav"
    ta_wav.write_bytes(tts.content)

    with ta_wav.open("rb") as f:
        mc_r = client.post(
            "/v1/mastering",
            data={"preset": "tamil_studio_master", "output_format": "mp3"},
            files={"audio": ("tamil_mc_in.wav", f, "audio/wav")},
        )
    assert mc_r.status_code == 200
    after_lufs = float(mc_r.headers["X-After-LUFS"])
    after_tp = float(mc_r.headers["X-True-Peak"])
    assert -18.5 <= after_lufs <= -13.5, f"Masterclass Tamil LUFS out of range: {after_lufs}"
    assert after_tp <= -0.8, f"Masterclass Tamil True Peak too hot: {after_tp}"

