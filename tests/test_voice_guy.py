"""End-to-end automated test suite for VOICE GUY."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

# Isolate test data directory before importing app
_TEST_DIR = Path(tempfile.mkdtemp(prefix="voice_guy_test_"))
os.environ["VOICE_GUY_DATA_DIR"] = str(_TEST_DIR)

from voice_guy.api.app import app  # noqa: E402
from voice_guy.engines.sfx_engine import generate_sound_effect  # noqa: E402

client = TestClient(app)


def _make_synthetic_speech_wav(path: Path, freq: float = 135.0, dur: float = 2.0) -> Path:
    sr = 24000
    t = np.linspace(0.0, dur, int(sr * dur), dtype=np.float32)
    # Harmonic glottal-like voice signal with syllable amplitude modulation
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t)
    sig = (
        0.5 * np.sin(2 * np.pi * freq * t)
        + 0.3 * np.sin(2 * np.pi * freq * 2 * t)
        + 0.15 * np.sin(2 * np.pi * freq * 3 * t)
    ) * env * 0.5
    sf.write(str(path), sig.astype(np.float32), sr, subtype="PCM_16")
    return path


def test_health_and_system_status() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["app"] == "VOICE GUY"

    s = client.get("/v1/system/status")
    assert s.status_code == 200
    data = s.json()
    assert data["hardware"]["ffmpeg"] is True
    assert data["engines"]["voice_cloning"]["builtin_cpu_cloner"] is True
    assert data["agent_brain"]["builtin_autonomous_planner"] is True


def test_web_ui_served() -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "VOICE GUY" in r.text
    css = client.get("/static/css/studio.css")
    assert css.status_code == 200


def test_voices_list_and_tts_with_elevenlabs_alias() -> None:
    v = client.get("/v1/voices")
    assert v.status_code == 200
    voices = v.json()["voices"]
    assert len(voices) >= 15

    # Synthesize using ElevenLabs Adam voice ID drop-in compatibility
    r = client.post(
        "/v1/text-to-speech/pNInz6obpgDQGcFmaJgB",
        json={"text": "Hello from VOICE GUY automated verification.", "output_format": "mp3"},
    )
    assert r.status_code == 200
    assert len(r.content) > 2000
    hid = r.headers.get("X-History-Item-Id")
    assert hid

    # Verify waveform peaks endpoint
    wf = client.get(f"/v1/history/{hid}/waveform?bars=48")
    assert wf.status_code == 200
    assert len(wf.json()["peaks"]) == 48


def test_instant_voice_cloning_and_synthesis() -> None:
    sample_wav = _make_synthetic_speech_wav(_TEST_DIR / "speaker_ref.wav", freq=195.0)
    with sample_wav.open("rb") as f:
        r = client.post(
            "/v1/voices/add",
            data={"name": "Test Clone", "description": "Synthetic female register test"},
            files={"files": ("speaker_ref.wav", f, "audio/wav")},
        )
    assert r.status_code == 200
    voice_id = r.json()["voice_id"]
    assert voice_id.startswith("clone_")
    assert r.json()["voice"]["profile"]["gender_estimate"] == "Female"

    # Synthesize using the newly cloned voice
    tts_r = client.post(
        f"/v1/text-to-speech/{voice_id}",
        json={"text": "Testing my freshly cloned voice in VOICE GUY.", "output_format": "wav"},
    )
    assert tts_r.status_code == 200
    assert len(tts_r.content) > 4000
    assert "voice-guy-vc" in tts_r.headers.get("X-Engine", "")

    # Clean up cloned voice
    del_r = client.delete(f"/v1/voices/{voice_id}")
    assert del_r.status_code == 200


def test_sound_effects_generation() -> None:
    r = client.post(
        "/v1/sound-generation",
        json={"text": "rolling thunder with heavy rain", "duration_seconds": 2.5, "output_format": "mp3"},
    )
    assert r.status_code == 200
    assert len(r.content) > 2000
    layers = r.headers.get("X-SFX-Layers", "")
    assert "rain" in layers and "thunder" in layers

    # Direct DSP sci-fi test
    out_wav = _TEST_DIR / "laser.wav"
    meta = generate_sound_effect("sci-fi laser whoosh", out_wav, duration_seconds=1.5)
    assert out_wav.exists()
    assert "sci-fi-laser" in meta["layers"]


def test_stt_scribe_and_auto_dubbing() -> None:
    # First generate a clean spoken English MP3 via TTS so Whisper has real speech!
    tts_r = client.post(
        "/v1/text-to-speech/en-US-AndrewMultilingualNeural",
        json={"text": "Hello world, welcome to Voice Guy studio.", "output_format": "mp3"},
    )
    assert tts_r.status_code == 200
    speech_mp3 = _TEST_DIR / "speech_in.mp3"
    speech_mp3.write_bytes(tts_r.content)

    # Transcribe via Scribe STT
    with speech_mp3.open("rb") as f:
        stt_r = client.post(
            "/v1/speech-to-text",
            data={"model_id": "tiny", "response_format": "json"},
            files={"file": ("speech_in.mp3", f, "audio/mpeg")},
        )
    assert stt_r.status_code == 200
    stt_data = stt_r.json()
    assert "hello" in stt_data["text"].lower() or "world" in stt_data["text"].lower()
    assert "-->" in stt_data["srt"]
    assert "WEBVTT" in stt_data["vtt"]

    # Auto-dub English -> Spanish synchronously
    with speech_mp3.open("rb") as f:
        dub_r = client.post(
            "/v1/dubbing",
            data={"target_lang": "es", "source_lang": "en", "wait": "true"},
            files={"file": ("speech_in.mp3", f, "audio/mpeg")},
        )
    assert dub_r.status_code == 200
    dub_data = dub_r.json()
    assert dub_data["status"] == "dubbed"
    audio_r = client.get(f"/v1/dubbing/{dub_data['dubbing_id']}/audio/es")
    assert audio_r.status_code == 200
    assert len(audio_r.content) > 2000


def test_multi_speaker_studio_render() -> None:
    p = client.post("/v1/studio/projects", json={"name": "Test Podcast"})
    assert p.status_code == 200
    pid = p.json()["project_id"]

    save_r = client.put(
        f"/v1/studio/projects/{pid}/blocks",
        json={
            "blocks": [
                {"speaker_name": "Aria", "voice_id": "en-US-AvaMultilingualNeural", "text": "Welcome to our test episode.", "pause_ms": 250, "speed": 1.0},
                {"speaker_name": "Andrew", "voice_id": "en-US-AndrewMultilingualNeural", "text": "Glad to be here on Voice Guy!", "pause_ms": 200, "speed": 1.0},
            ]
        },
    )
    assert save_r.status_code == 200

    ren = client.post(f"/v1/studio/projects/{pid}/render", json={"output_format": "mp3", "master_loudness": True})
    assert ren.status_code == 200
    rdata = ren.json()
    assert rdata["duration_sec"] > 1.0
    assert "[Aria]" in rdata["srt"]
    assert "[Andrew]" in rdata["srt"]


def test_autonomous_agent_and_custom_persona() -> None:
    # 1. Create custom conversational voice agent
    c = client.post(
        "/v1/agents",
        json={
            "name": "Maya Support",
            "role": "Product Helper",
            "voice_id": "en-US-AvaMultilingualNeural",
            "knowledge": "VOICE GUY is 100 percent free and open source.",
        },
    )
    assert c.status_code == 200
    aid = c.json()["agent_id"]

    # Talk to custom agent
    chat_r = client.post(
        f"/v1/agents/{aid}/chat",
        json={"message": "Is VOICE GUY free?", "speak_reply": True},
    )
    assert chat_r.status_code == 200
    assert "free" in chat_r.json()["reply"].lower()
    assert chat_r.json()["audio_url"]

    # 2. Autonomous multi-step production (narration + SFX mixing)
    prod = client.post(
        "/v1/agents/voice_guy_core/chat",
        json={"message": "Narrate a trailer about Mars in a British voice with thunder sound effects behind it"},
    )
    assert prod.status_code == 200
    pdata = prod.json()
    tools_run = [s["tool"] for s in pdata["steps"]]
    assert "tts_synthesize" in tools_run
    assert "generate_sfx" in tools_run
    assert "mix_and_master" in tools_run
    assert pdata["audio_url"]

    # Delete custom agent
    assert client.delete(f"/v1/agents/{aid}").status_code == 200
