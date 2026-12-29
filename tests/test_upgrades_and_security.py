"""Verification tests for VOICE GUY 9.5+ upgrades:
- Inline acting tags ([whisper], [laughs], [sighs], [pause], [dramatic])
- Voice Isolator (/v1/audio-isolation) noise removal
- Speech-to-Speech Voice Changer (/v1/speech-to-speech/{voice_id})
- Scribe Multi-Speaker Diarization (Speaker 1 vs Speaker 2)
- Expanded multi-event SFX foley sequencing
- Full Security & AI Voice Safety Hardening (401 auth, 429 rate limit, CORS lockdown,
  magic-byte upload blocking, voice cloning consent guardrail, AI provenance watermarking)
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

_TEST_DIR = Path(tempfile.mkdtemp(prefix="voice_guy_95_test_"))
os.environ["VOICE_GUY_DATA_DIR"] = str(_TEST_DIR)

from voice_guy.api.app import app  # noqa: E402
from voice_guy.audio_utils import extract_audio_wav  # noqa: E402
from voice_guy.engines.stt_whisper import transcribe_media  # noqa: E402
from voice_guy.security import rate_limiter  # noqa: E402

client = TestClient(app)


def test_inline_acting_tags_voiceover() -> None:
    rate_limiter.reset()
    script = (
        "[dramatic] Wait a second... [/dramatic] [pause 0.5s] "
        "[whisper] Did you hear that? [/whisper] [laughs] "
        "[excited] Voice Guy can act every emotion naturally! [/excited]"
    )
    r = client.post(
        "/v1/text-to-speech/en-IN-NeerjaExpressiveNeural",
        json={"text": script, "output_format": "mp3"},
    )
    assert r.status_code == 200
    assert float(r.headers.get("X-Duration-Sec", "0")) >= 4.0
    assert len(r.content) > 10000


def test_voice_isolator_removes_noise() -> None:
    rate_limiter.reset()
    # Generate clean speech, mix heavy stationary white noise, then isolate
    clean_r = client.post(
        "/v1/text-to-speech/en-US-GuyNeural",
        json={"text": "Voice Guy removes background noise clearly.", "output_format": "wav"},
    )
    assert clean_r.status_code == 200
    clean_wav = _TEST_DIR / "clean_speech.wav"
    clean_wav.write_bytes(clean_r.content)
    data, sr = sf.read(str(clean_wav), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)

    # Prepend 0.8s pure noise floor so we can objectively measure noise reduction
    rng = np.random.default_rng(42)
    padded = np.concatenate([np.zeros(int(0.8 * sr), dtype=np.float32), data])
    noise = rng.standard_normal(len(padded)).astype(np.float32) * 0.09
    noisy = np.clip(padded + noise, -0.98, 0.98)
    noisy_wav = _TEST_DIR / "noisy_speech.wav"
    sf.write(str(noisy_wav), noisy, sr, subtype="PCM_16")

    with noisy_wav.open("rb") as f:
        iso_r = client.post(
            "/v1/audio-isolation",
            data={"strength": "0.9", "output_format": "wav"},
            files={"audio": ("noisy_speech.wav", f, "audio/wav")},
        )
    assert iso_r.status_code == 200
    iso_wav = _TEST_DIR / "isolated_out.wav"
    iso_wav.write_bytes(iso_r.content)

    # Measure noise energy in the leading 0.6s noise-only region
    orig_lead_rms = float(np.sqrt(np.mean(noisy[: int(0.6 * sr)] ** 2)))
    iso_data, iso_sr = sf.read(str(iso_wav), dtype="float32", always_2d=False)
    iso_lead_rms = float(np.sqrt(np.mean(iso_data[: int(0.6 * iso_sr)] ** 2)))
    assert iso_lead_rms < orig_lead_rms * 0.65, f"Expected noise drop: {orig_lead_rms} -> {iso_lead_rms}"


def test_speech_to_speech_voice_changer() -> None:
    rate_limiter.reset()
    src_r = client.post(
        "/v1/text-to-speech/en-US-GuyNeural",
        json={"text": "Welcome to the future of voice conversion.", "output_format": "wav"},
    )
    assert src_r.status_code == 200
    src_wav = _TEST_DIR / "s2s_in.wav"
    src_wav.write_bytes(src_r.content)

    with src_wav.open("rb") as f:
        s2s_r = client.post(
            "/v1/speech-to-speech/en-IN-NeerjaExpressiveNeural",
            data={"expression": "cheerful", "output_format": "mp3"},
            files={"audio": ("s2s_in.wav", f, "audio/wav")},
        )
    assert s2s_r.status_code == 200
    assert "voice-guy-s2s" in s2s_r.headers.get("X-Engine", "")
    out_mp3 = _TEST_DIR / "s2s_out.mp3"
    out_mp3.write_bytes(s2s_r.content)
    stt = transcribe_media(out_mp3, language="en", model_size="tiny", word_timestamps=False)
    assert "voice" in stt["text"].lower() or "future" in stt["text"].lower() or "welcome" in stt["text"].lower()


def test_scribe_multi_speaker_diarization() -> None:
    rate_limiter.reset()
    # Render a 2-speaker episode (female + deep male) via Studio, then diarize via Scribe STT!
    p = client.post("/v1/studio/projects", json={"name": "Diarize Test"})
    pid = p.json()["project_id"]
    client.put(
        f"/v1/studio/projects/{pid}/blocks",
        json={
            "blocks": [
                {"speaker_name": "Host", "voice_id": "en-US-AriaNeural", "text": "Good morning everyone, let's test automatic speaker diarization today.", "pause_ms": 500, "speed": 1.0},
                {"speaker_name": "Guest", "voice_id": "en-US-ChristopherNeural", "text": "Absolutely! My voice is much deeper so the cluster model should separate us.", "pause_ms": 300, "speed": 1.0},
            ]
        },
    )
    ren = client.post(f"/v1/studio/projects/{pid}/render", json={"output_format": "mp3"})
    assert ren.status_code == 200
    audio_resp = client.get(ren.json()["audio_url"])
    pod_mp3 = _TEST_DIR / "two_speakers.mp3"
    pod_mp3.write_bytes(audio_resp.content)

    with pod_mp3.open("rb") as f:
        stt_r = client.post(
            "/v1/speech-to-text",
            data={"model_id": "tiny", "diarize": "true", "response_format": "json"},
            files={"file": ("two_speakers.mp3", f, "audio/mpeg")},
        )
    assert stt_r.status_code == 200
    data = stt_r.json()
    assert data["diarized"] is True
    assert data["speakers_detected"] >= 2
    assert "[Speaker 1]" in data["srt"]
    assert "[Speaker 2]" in data["srt"]


def test_multi_event_foley_sfx() -> None:
    rate_limiter.reset()
    r = client.post(
        "/v1/sound-generation",
        json={
            "text": "door knock followed by footsteps then thunder and crickets",
            "duration_seconds": 3.0,
            "output_format": "mp3",
        },
    )
    assert r.status_code == 200
    layers = r.headers.get("X-SFX-Layers", "")
    assert "door-knock" in layers
    assert "footsteps" in layers
    assert "thunder" in layers
    assert "crickets" in layers


def test_security_auth_rate_limit_cors_uploads_and_ai_provenance() -> None:
    rate_limiter.reset()

    # 1. Security headers present
    h_resp = client.get("/health")
    assert h_resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert h_resp.headers.get("X-Frame-Options") == "SAMEORIGIN"

    # 2. CORS allows localhost and rejects disallowed origin (no wildcard '*')
    ok_cors = client.options(
        "/v1/voices",
        headers={"Origin": "http://localhost:8000", "Access-Control-Request-Method": "GET"},
    )
    assert ok_cors.headers.get("access-control-allow-origin") == "http://localhost:8000"

    bad_cors = client.options(
        "/v1/voices",
        headers={"Origin": "https://evil.example.com", "Access-Control-Request-Method": "GET"},
    )
    assert bad_cors.headers.get("access-control-allow-origin") is None

    # 3. Magic-byte upload safety blocks disguised HTML/script files
    fake_wav = b"<html><script>alert(1)</script></html>"
    bad_up = client.post(
        "/v1/speech-to-text",
        files={"file": ("evil.wav", fake_wav, "audio/wav")},
    )
    assert bad_up.status_code == 400

    bad_ext = client.post(
        "/v1/speech-to-text",
        files={"file": ("payload.exe", b"MZ\x90\x00\x03\x00", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # 4. Voice cloning consent guardrail blocks consent_confirmed=false
    t = np.linspace(0, 1.0, 24000, dtype=np.float32)
    sig = 0.4 * np.sin(2 * np.pi * 150.0 * t)
    valid_wav = _TEST_DIR / "consent_test.wav"
    sf.write(str(valid_wav), sig, 24000, subtype="PCM_16")
    with valid_wav.open("rb") as f:
        no_consent = client.post(
            "/v1/voices/add",
            data={"name": "Blocked Clone", "consent_confirmed": "false"},
            files={"files": ("consent_test.wav", f, "audio/wav")},
        )
    assert no_consent.status_code == 400

    # Valid consented clone embeds AI provenance metadata into output MP3
    with valid_wav.open("rb") as f:
        yes_consent = client.post(
            "/v1/voices/add",
            data={"name": "Consented Clone", "consent_confirmed": "true"},
            files={"files": ("consent_test.wav", f, "audio/wav")},
        )
    assert yes_consent.status_code == 200
    cid = yes_consent.json()["voice_id"]
    clone_audio = client.post(
        f"/v1/text-to-speech/{cid}",
        json={"text": "Provenance verified.", "output_format": "mp3"},
    )
    assert clone_audio.status_code == 200
    prov_mp3 = _TEST_DIR / "prov_check.mp3"
    prov_mp3.write_bytes(clone_audio.content)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-print_format", "json", str(prov_mp3)],
        capture_output=True,
        text=True,
        check=True,
    )
    tags = json.loads(probe.stdout).get("format", {}).get("tags", {})
    assert "VOICE GUY AI" in str(tags)

    # 5. API Key Auth enforcement when VOICE_GUY_API_KEY is set
    os.environ["VOICE_GUY_API_KEY"] = "test-secret-token-999"
    try:
        assert client.get("/v1/system/status").status_code == 401
        assert client.get("/v1/system/status", headers={"xi-api-key": "wrong-key"}).status_code == 401
        assert client.get("/v1/system/status", headers={"xi-api-key": "test-secret-token-999"}).status_code == 200
        assert client.get("/v1/system/status", headers={"Authorization": "Bearer test-secret-token-999"}).status_code == 200
    finally:
        os.environ.pop("VOICE_GUY_API_KEY", None)

    # 6. Rate Limiting returns 429 + Retry-After header
    rate_limiter.reset()
    os.environ["VOICE_GUY_RATE_LIMIT_PER_MIN"] = "3"
    try:
        for _ in range(3):
            assert client.get("/v1/models").status_code == 200
        blocked = client.get("/v1/models")
        assert blocked.status_code == 429
        assert blocked.headers.get("Retry-After")
    finally:
        os.environ.pop("VOICE_GUY_RATE_LIMIT_PER_MIN", None)
        rate_limiter.reset()
