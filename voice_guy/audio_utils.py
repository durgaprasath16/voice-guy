"""FFmpeg and NumPy/SoundFile audio & media utilities for VOICE GUY."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import soundfile as sf


class AudioProcessingError(RuntimeError):
    """Raised when FFmpeg or audio processing fails."""


@dataclass
class MediaInfo:
    duration: float
    sample_rate: int
    channels: int
    has_video: bool
    has_audio: bool
    codec: str = ""


def _run_ffmpeg(args: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AudioProcessingError(f"FFmpeg failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc


def get_media_info(path: str | Path) -> MediaInfo:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Media file not found: {p}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(p),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        try:
            info = sf.info(str(p))
            return MediaInfo(
                duration=float(info.duration),
                sample_rate=int(info.samplerate),
                channels=int(info.channels),
                has_video=False,
                has_audio=True,
                codec=info.format,
            )
        except Exception as exc:
            raise AudioProcessingError(f"ffprobe failed: {proc.stderr.strip()}") from exc

    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    has_video = any(
        s.get("codec_type") == "video" and s.get("codec_name") not in {"mjpeg", "png"}
        for s in streams
    )
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(fmt.get("duration") or (audio_stream or {}).get("duration") or 0.0)
    sample_rate = int((audio_stream or {}).get("sample_rate") or 24000)
    channels = int((audio_stream or {}).get("channels") or 1)
    codec = str((audio_stream or {}).get("codec_name") or "")

    return MediaInfo(
        duration=duration,
        sample_rate=sample_rate,
        channels=channels,
        has_video=has_video,
        has_audio=audio_stream is not None,
        codec=codec,
    )


def extract_audio_wav(
    src: str | Path,
    dst: str | Path,
    sample_rate: int = 24000,
    mono: bool = True,
) -> Path:
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "-i",
        str(src),
        "-vn",
        "-ar",
        str(sample_rate),
        "-ac",
        "1" if mono else "2",
        "-c:a",
        "pcm_s16le",
        str(dst_path),
    ]
    _run_ffmpeg(args)
    return dst_path


def convert_audio(
    src: str | Path,
    dst: str | Path,
    output_format: str = "mp3",
    sample_rate: int | None = None,
    bitrate: str = "192k",
) -> Path:
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = output_format.lower().lstrip(".")
    args = ["-i", str(src)]
    if sample_rate:
        args += ["-ar", str(sample_rate)]

    if fmt in ("mp3", "mp3_44100_128", "mp3_44100_192", "mp3_22050_32"):
        if fmt == "mp3_44100_128":
            bitrate = "128k"
            args += ["-ar", "44100"]
        elif fmt == "mp3_44100_192":
            bitrate = "192k"
            args += ["-ar", "44100"]
        elif fmt == "mp3_22050_32":
            bitrate = "64k"
            args += ["-ar", "22050"]
        args += ["-c:a", "libmp3lame", "-b:a", bitrate]
    elif fmt in ("wav", "pcm", "pcm_16000", "pcm_24000", "pcm_44100"):
        if fmt.startswith("pcm_"):
            sr = fmt.split("_")[1]
            args += ["-ar", sr]
        args += ["-c:a", "pcm_s16le"]
    elif fmt == "ogg":
        args += ["-c:a", "libopus", "-b:a", "128k"]
    elif fmt == "flac":
        args += ["-c:a", "flac"]
    else:
        args += ["-c:a", "libmp3lame", "-b:a", bitrate]

    args.append(str(dst_path))
    _run_ffmpeg(args)
    return dst_path


def normalize_output_format(fmt: str | None) -> tuple[str, str]:
    f = (fmt or "mp3").lower().strip()
    if f.startswith("mp3"):
        return "mp3", "audio/mpeg"
    if f.startswith("wav") or f.startswith("pcm"):
        return "wav", "audio/wav"
    if f == "ogg":
        return "ogg", "audio/ogg"
    if f == "flac":
        return "flac", "audio/flac"
    return "mp3", "audio/mpeg"


def generate_silence(duration_sec: float, dst: str | Path, sample_rate: int = 24000) -> Path:
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, int(round(max(0.01, duration_sec) * sample_rate)))
    data = np.zeros(n_samples, dtype=np.float32)
    sf.write(str(dst_path), data, sample_rate, subtype="PCM_16")
    return dst_path


def _build_atempo_chain(factor: float) -> str:
    factor = max(0.25, min(4.0, factor))
    parts: list[str] = []
    remaining = factor
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.4f}")
    return ",".join(parts)


def adjust_speed_pitch(
    src: str | Path,
    dst: str | Path,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    sample_rate: int = 24000,
) -> Path:
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    filters: list[str] = []

    if abs(pitch_semitones) > 0.05:
        pitch_ratio = 2.0 ** (pitch_semitones / 12.0)
        new_sr = int(round(sample_rate * pitch_ratio))
        filters.append(f"asetrate={new_sr}")
        filters.append(f"aresample={sample_rate}")
        effective_speed = speed / pitch_ratio
    else:
        effective_speed = speed

    if abs(effective_speed - 1.0) > 0.015:
        filters.append(_build_atempo_chain(effective_speed))

    if not filters:
        extract_audio_wav(src, dst_path, sample_rate=sample_rate, mono=True)
        return dst_path

    args = [
        "-i",
        str(src),
        "-af",
        ",".join(filters),
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(dst_path),
    ]
    _run_ffmpeg(args)
    return dst_path


def fit_audio_to_duration(
    src: str | Path,
    dst: str | Path,
    target_duration: float,
    sample_rate: int = 24000,
    max_speedup: float = 1.55,
    max_slowdown: float = 0.85,
) -> Path:
    info = get_media_info(src)
    cur = max(0.05, info.duration)
    target = max(0.15, target_duration)
    ratio = cur / target
    speed = max(max_slowdown, min(max_speedup, ratio))
    if abs(speed - 1.0) > 0.04:
        return adjust_speed_pitch(src, dst, speed=speed, sample_rate=sample_rate)
    return extract_audio_wav(src, dst, sample_rate=sample_rate, mono=True)


def concat_wavs_with_pauses(
    items: Sequence[tuple[Path, int]],
    dst: str | Path,
    sample_rate: int = 24000,
    normalize: bool = True,
) -> tuple[Path, list[tuple[float, float]]]:
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[np.ndarray] = []
    timings: list[tuple[float, float]] = []
    cursor_samples = 0

    for wav_path, pause_ms in items:
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != sample_rate:
            tmp = wav_path.with_suffix(".resamp.wav")
            extract_audio_wav(wav_path, tmp, sample_rate=sample_rate, mono=True)
            data, _ = sf.read(str(tmp), dtype="float32", always_2d=False)
            tmp.unlink(missing_ok=True)

        fade = min(int(0.005 * sample_rate), len(data) // 4)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            data[:fade] *= ramp
            data[-fade:] *= ramp[::-1]

        start_sec = cursor_samples / sample_rate
        chunks.append(data)
        cursor_samples += len(data)
        end_sec = cursor_samples / sample_rate
        timings.append((start_sec, end_sec))

        if pause_ms > 0:
            pause_samples = int(round((pause_ms / 1000.0) * sample_rate))
            if pause_samples > 0:
                chunks.append(np.zeros(pause_samples, dtype=np.float32))
                cursor_samples += pause_samples

    merged = np.concatenate(chunks) if chunks else np.zeros(int(0.25 * sample_rate), dtype=np.float32)
    if normalize:
        peak = float(np.max(np.abs(merged))) if len(merged) else 0.0
        if peak > 1e-6:
            merged = merged * (0.92 / peak)

    sf.write(str(dst_path), merged, sample_rate, subtype="PCM_16")
    return dst_path, timings


def normalize_loudness(src: str | Path, dst: str | Path, target_lufs: float = -16.0) -> Path:
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "-i",
        str(src),
        "-af",
        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
        str(dst_path),
    ]
    _run_ffmpeg(args)
    return dst_path


def apply_expression_dsp(
    src: str | Path,
    dst: str | Path,
    expression: str = "neutral",
    style_intensity: float = 0.5,
) -> Path:
    """Apply subtle studio acoustic color matching the requested expression while keeping speech crisp."""
    key = (expression or "neutral").strip().lower()
    intensity = max(0.2, min(1.0, float(style_intensity)))
    filter_map: dict[str, str] = {
        "dramatic": f"equalizer=f=145:t=q:w=1.2:g={2.2 * intensity:.1f},equalizer=f=3200:t=q:w=1.4:g={0.9 * intensity:.1f},alimiter=limit=0.94:level=false",
        "storyteller": f"equalizer=f=175:t=q:w=1.4:g={1.4 * intensity:.1f},equalizer=f=4200:t=q:w=1.6:g={0.6 * intensity:.1f}",
        "cheerful": f"equalizer=f=3600:t=q:w=1.4:g={0.9 * intensity:.1f},treble=g={0.6 * intensity:.1f}",
        "excited": f"equalizer=f=3200:t=q:w=1.3:g={1.1 * intensity:.1f},treble=g={0.7 * intensity:.1f},alimiter=limit=0.95:level=false",
        "calm": f"lowpass=f=7600,equalizer=f=210:t=q:w=1.4:g={1.1 * intensity:.1f}",
        "sad": f"lowpass=f=6200,equalizer=f=250:t=q:w=1.3:g={1.0 * intensity:.1f}",
        "whisper": f"highpass=f=260,equalizer=f=5000:t=q:w=1.1:g={2.4 * intensity:.1f},volume=0.82",
        "angry": f"equalizer=f=2200:t=q:w=1.1:g={1.8 * intensity:.1f},acompressor=threshold=0.08:ratio=2.8:attack=10:release=120,alimiter=limit=0.95:level=false",
        "news": "highpass=f=85,equalizer=f=2800:t=q:w=1.4:g=1.0,alimiter=limit=0.95:level=false",
    }
    af = filter_map.get(key)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if not af:
        extract_audio_wav(src, dst_path, sample_rate=24000, mono=True)
        return dst_path

    _run_ffmpeg(["-i", str(src), "-af", af, "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(dst_path)])
    return dst_path


def embed_provenance_metadata(
    src: str | Path,
    dst: str | Path,
    tag_comment: str = "Generated by VOICE GUY AI (Cloned Voice)",
) -> Path:
    """Embed non-destructive provenance metadata into MP3/WAV/OGG/FLAC headers."""
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "-i",
            str(src),
            "-c",
            "copy",
            "-metadata",
            f"comment={tag_comment}",
            "-metadata",
            "encoded_by=VOICE GUY AI",
            str(dst_path),
        ]
    )
    return dst_path


def mix_with_background(
    foreground_wav: str | Path,
    background_audio: str | Path,
    dst: str | Path,
    bg_volume: float = 0.22,
    duck: bool = True,
) -> Path:
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fg_info = get_media_info(foreground_wav)
    dur = max(0.5, fg_info.duration)

    if duck:
        filter_complex = (
            f"[1:a]aloop=loop=-1:size=2e+09,atrim=0:{dur:.3f},volume={bg_volume:.3f}[bg];"
            f"[0:a]asplit=2[fg][sc];"
            f"[bg][sc]sidechaincompress=threshold=0.03:ratio=4:attack=25:release=300[bgduck];"
            f"[fg][bgduck]amix=inputs=2:duration=first:dropout_transition=2,alimiter=limit=0.95[out]"
        )
    else:
        filter_complex = (
            f"[1:a]aloop=loop=-1:size=2e+09,atrim=0:{dur:.3f},volume={bg_volume:.3f}[bg];"
            f"[0:a][bg]amix=inputs=2:duration=first:dropout_transition=2,alimiter=limit=0.95[out]"
        )

    args = [
        "-i",
        str(foreground_wav),
        "-i",
        str(background_audio),
        "-filter_complex",
        filter_complex,
        "-map",
        "[out]",
        str(dst_path),
    ]
    _run_ffmpeg(args)
    return dst_path


def remux_video_with_audio(
    video_path: str | Path,
    audio_path: str | Path,
    dst_video: str | Path,
) -> Path:
    dst = Path(dst_video)
    dst.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(dst),
    ]
    _run_ffmpeg(args)
    return dst


def compute_waveform_peaks(path: str | Path, num_bars: int = 80) -> list[float]:
    p = Path(path)
    if not p.exists():
        return [0.1] * num_bars

    tmp_wav: Path | None = None
    try:
        if p.suffix.lower() != ".wav":
            tmp_wav = p.with_suffix(".wf_tmp.wav")
            extract_audio_wav(p, tmp_wav, sample_rate=16000, mono=True)
            read_path = tmp_wav
        else:
            read_path = p

        data, _ = sf.read(str(read_path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if len(data) == 0:
            return [0.1] * num_bars

        chunk_size = max(1, math.floor(len(data) / num_bars))
        peaks: list[float] = []
        for i in range(num_bars):
            start = i * chunk_size
            end = len(data) if i == num_bars - 1 else min(len(data), start + chunk_size)
            seg = data[start:end]
            val = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0
            peaks.append(val)

        max_val = max(peaks) if peaks else 0.0
        if max_val > 1e-6:
            return [round(max(0.06, min(1.0, v / max_val)), 3) for v in peaks]
        return [0.08] * num_bars
    except Exception:
        return [0.1] * num_bars
    finally:
        if tmp_wav is not None:
            tmp_wav.unlink(missing_ok=True)
