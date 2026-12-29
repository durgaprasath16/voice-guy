"""Kokoro-82M ONNX offline local neural TTS engine (fast on CPU, Apache 2.0)."""

from __future__ import annotations

import threading
import urllib.request
from pathlib import Path
from typing import Any

import soundfile as sf

from voice_guy.config import settings

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
)

KOKORO_VOICES: list[dict[str, Any]] = [
    {"id": "af_heart", "name": "Heart (Kokoro Offline)", "gender": "Female", "accent": "American", "lang": "en-us", "desc": "Warm, natural flagship offline neural voice"},
    {"id": "af_bella", "name": "Bella (Kokoro Offline)", "gender": "Female", "accent": "American", "lang": "en-us", "desc": "Expressive studio narrator (offline)"},
    {"id": "af_nicole", "name": "Nicole (Kokoro Offline)", "gender": "Female", "accent": "American", "lang": "en-us", "desc": "Smooth, intimate audiobook voice (offline)"},
    {"id": "af_sarah", "name": "Sarah (Kokoro Offline)", "gender": "Female", "accent": "American", "lang": "en-us", "desc": "Clear, balanced presenter voice (offline)"},
    {"id": "af_sky", "name": "Sky (Kokoro Offline)", "gender": "Female", "accent": "American", "lang": "en-us", "desc": "Bright, conversational voice (offline)"},
    {"id": "am_adam", "name": "Adam (Kokoro Offline)", "gender": "Male", "accent": "American", "lang": "en-us", "desc": "Deep, crisp studio male voice (offline)"},
    {"id": "am_michael", "name": "Michael (Kokoro Offline)", "gender": "Male", "accent": "American", "lang": "en-us", "desc": "Warm documentary narrator (offline)"},
    {"id": "am_fenrir", "name": "Fenrir (Kokoro Offline)", "gender": "Male", "accent": "American", "lang": "en-us", "desc": "Bold, dramatic character voice (offline)"},
    {"id": "am_echo", "name": "Echo (Kokoro Offline)", "gender": "Male", "accent": "American", "lang": "en-us", "desc": "Clean modern podcast host (offline)"},
    {"id": "bf_emma", "name": "Emma (Kokoro UK Offline)", "gender": "Female", "accent": "British", "lang": "en-gb", "desc": "Refined British studio narrator (offline)"},
    {"id": "bf_isabella", "name": "Isabella (Kokoro UK Offline)", "gender": "Female", "accent": "British", "lang": "en-gb", "desc": "Soft British audiobook voice (offline)"},
    {"id": "bm_george", "name": "George (Kokoro UK Offline)", "gender": "Male", "accent": "British", "lang": "en-gb", "desc": "Classic British narrator (offline)"},
    {"id": "bm_lewis", "name": "Lewis (Kokoro UK Offline)", "gender": "Male", "accent": "British", "lang": "en-gb", "desc": "Crisp British explainer voice (offline)"},
]

_KOKORO_INSTANCE: Any = None
_KOKORO_LOCK = threading.Lock()


def is_kokoro_installed() -> bool:
    try:
        import kokoro_onnx  # noqa: F401

        return True
    except ImportError:
        return False


def kokoro_model_paths() -> tuple[Path, Path]:
    base = settings.models_dir / "kokoro"
    return base / "kokoro-v1.0.onnx", base / "voices-v1.0.bin"


def are_kokoro_weights_ready() -> bool:
    model_path, voices_path = kokoro_model_paths()
    return model_path.exists() and model_path.stat().st_size > 1_000_000 and voices_path.exists()


def download_kokoro_weights() -> tuple[Path, Path]:
    model_path, voices_path = kokoro_model_paths()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    for url, dst in ((KOKORO_MODEL_URL, model_path), (KOKORO_VOICES_URL, voices_path)):
        if not dst.exists() or dst.stat().st_size < 100_000:
            tmp = dst.with_suffix(dst.suffix + ".part")
            urllib.request.urlretrieve(url, str(tmp))
            tmp.replace(dst)
    return model_path, voices_path


def list_kokoro_voices() -> list[dict[str, Any]]:
    ready = are_kokoro_weights_ready()
    return [
        {
            "voice_id": f"kokoro:{v['id']}",
            "name": v["name"],
            "category": "offline",
            "engine": "kokoro-onnx",
            "description": v["desc"] + ("" if ready else " [auto-downloads ~330MB on first use]"),
            "labels": {
                "accent": v["accent"],
                "gender": v["gender"],
                "language": "en",
                "engine": "kokoro-onnx",
                "offline": "true",
            },
        }
        for v in KOKORO_VOICES
    ]


def _get_kokoro() -> Any:
    global _KOKORO_INSTANCE
    with _KOKORO_LOCK:
        if _KOKORO_INSTANCE is None:
            from kokoro_onnx import Kokoro  # type: ignore

            model_path, voices_path = download_kokoro_weights()
            _KOKORO_INSTANCE = Kokoro(str(model_path), str(voices_path))
        return _KOKORO_INSTANCE


def synthesize_kokoro(
    text: str,
    voice_id: str,
    out_wav: Path,
    speed: float = 1.0,
) -> dict[str, Any]:
    if not is_kokoro_installed():
        raise RuntimeError("kokoro-onnx is not installed. Run `pip install kokoro-onnx`.")

    raw_id = voice_id.split(":", 1)[1] if voice_id.startswith("kokoro:") else voice_id
    voice_meta = next((v for v in KOKORO_VOICES if v["id"] == raw_id), KOKORO_VOICES[0])

    kokoro = _get_kokoro()
    samples, sample_rate = kokoro.create(
        text.strip(),
        voice=voice_meta["id"],
        speed=max(0.5, min(2.0, float(speed))),
        lang=voice_meta["lang"],
    )
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), samples, sample_rate, subtype="PCM_16")
    return {
        "audio_path": str(out_wav),
        "resolved_voice": f"kokoro:{voice_meta['id']}",
        "engine": "kokoro-onnx",
        "sample_rate": sample_rate,
    }
