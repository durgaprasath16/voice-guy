"""Configuration, data paths, and hardware detection for VOICE GUY."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass, field
from pathlib import Path


def _default_data_dir() -> Path:
    env = os.environ.get("VOICE_GUY_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".voice-guy").resolve()


@dataclass
class HardwareInfo:
    device: str  # "cuda", "mps", or "cpu"
    device_name: str
    cpu_count: int
    platform_name: str
    ffmpeg_available: bool
    ffprobe_available: bool
    whisper_compute_type: str


def detect_hardware() -> HardwareInfo:
    device = "cpu"
    device_name = platform.processor() or platform.machine() or "CPU"
    whisper_compute = "int8"

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            device = "cuda"
            device_name = torch.cuda.get_device_name(0)
            whisper_compute = "float16"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
            device_name = "Apple Silicon (MPS)"
            whisper_compute = "int8"
    except Exception:
        if shutil.which("nvidia-smi"):
            device_name = f"{device_name} (NVIDIA GPU detected — install PyTorch CUDA for acceleration)"

    return HardwareInfo(
        device=device,
        device_name=device_name,
        cpu_count=os.cpu_count() or 1,
        platform_name=f"{platform.system()} {platform.release()}",
        ffmpeg_available=shutil.which("ffmpeg") is not None,
        ffprobe_available=shutil.which("ffprobe") is not None,
        whisper_compute_type=whisper_compute,
    )


@dataclass
class Settings:
    data_dir: Path = field(default_factory=_default_data_dir)
    host: str = "0.0.0.0"
    port: int = 8000
    default_whisper_model: str = os.environ.get("VOICE_GUY_WHISPER_MODEL", "base")
    default_tts_engine: str = os.environ.get("VOICE_GUY_TTS_ENGINE", "auto")
    auto_quality_loop: bool = os.environ.get("VOICE_GUY_AUTO_QUALITY_LOOP", "1").strip().lower() not in ("0", "false", "no", "off")
    quality_loop_target_score: float = float(os.environ.get("VOICE_GUY_QUALITY_TARGET", "90.0"))
    ollama_base_url: str = os.environ.get("VOICE_GUY_OLLAMA_URL", "http://127.0.0.1:11434")
    ollama_model: str = os.environ.get("VOICE_GUY_OLLAMA_MODEL", "")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "voice_guy.db"

    @property
    def audio_dir(self) -> Path:
        return self.data_dir / "audio"

    @property
    def voices_dir(self) -> Path:
        return self.data_dir / "voices"

    @property
    def dubbing_dir(self) -> Path:
        return self.data_dir / "dubbing"

    @property
    def studio_dir(self) -> Path:
        return self.data_dir / "studio"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.audio_dir,
            self.voices_dir,
            self.dubbing_dir,
            self.studio_dir,
            self.models_dir,
            self.uploads_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
