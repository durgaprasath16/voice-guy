"""Voice Isolator, Vocal/Background Stem Separation, and Speech-to-Speech (Voice Changer).

- Voice Isolator (`isolate_voice`):
  Tier 1: Optional Demucs (`htdemucs`) neural vocal isolation when installed.
  Tier 2 (Always-on fast CPU): Spectral Wiener noise suppression + FFmpeg FFT denoiser (`afftdn`)
          + vocal-band shaping (75Hz highpass, rumble/hum notch, gentle de-reverb gate) + LUFS master.
- Stem Separation (`separate_vocals_and_bed`):
  Separates foreground speech from background ambience/music for cleaner Auto-Dubbing mixes.
- Speech-to-Speech (`speech_to_speech_async`):
  Preserves original pacing, segment timing, and pauses while converting speech into any target
  built-in, offline, or cloned voice.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sps
import soundfile as sf

from voice_guy.audio_utils import (
    _run_ffmpeg,
    convert_audio,
    extract_audio_wav,
    fit_audio_to_duration,
    get_media_info,
    normalize_loudness,
    normalize_output_format,
)
from voice_guy.config import settings
from voice_guy.db import db


def is_demucs_installed() -> bool:
    return shutil.which("demucs") is not None


def _spectral_wiener_denoise(audio: np.ndarray, sr: int, strength: float = 0.85) -> np.ndarray:
    """Clean Wiener spectral subtraction removing stationary noise, hiss, and room hum."""
    if len(audio) < 2048:
        return audio
    freqs, _, Zxx = sps.stft(audio, fs=sr, nperseg=1024, noverlap=768)
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)
    power = mag * mag

    # Estimate noise floor from quietest 15% of frames per frequency bin
    frame_energy = np.mean(power, axis=0)
    quiet_thresh = float(np.percentile(frame_energy, 18))
    quiet_frames = power[:, frame_energy <= quiet_thresh]
    if quiet_frames.shape[1] < 2:
        noise_psd = np.percentile(power, 15, axis=1, keepdims=True)
    else:
        noise_psd = np.mean(quiet_frames, axis=1, keepdims=True)

    # Wiener gain with gentle floor to avoid musical-noise artifacts
    alpha = 1.2 + 1.4 * max(0.0, min(1.0, strength))
    snr_post = np.maximum(power / (noise_psd + 1e-10) - 1.0, 0.0)
    gain = snr_post / (snr_post + alpha * 0.45)
    # Protect speech core band (250Hz - 4.2kHz) with minimum floor of 0.12
    speech_band = ((freqs >= 220.0) & (freqs <= 4500.0))[:, None]
    floor = np.where(speech_band, 0.10, 0.03).astype(np.float32)
    gain = np.maximum(gain, floor)

    # Smooth gain slightly across time to eliminate warble
    if gain.shape[1] >= 5:
        kernel = np.array([0.15, 0.22, 0.26, 0.22, 0.15], dtype=np.float32)[None, :]
        gain = sps.convolve2d(gain, kernel, mode="same", boundary="symm")

    Z_clean = mag * gain * np.exp(1j * phase)
    _, cleaned = sps.istft(Z_clean, fs=sr, nperseg=1024, noverlap=768)
    cleaned = cleaned[: len(audio)].astype(np.float32)

    # Measure SNR improvement estimate
    peak = float(np.max(np.abs(cleaned)))
    if peak > 1e-6:
        cleaned = cleaned * (0.92 / peak)
    return cleaned


def _run_demucs_vocals(src_wav: Path, work_dir: Path) -> tuple[Path, Path] | None:
    if not is_demucs_installed():
        return None
    try:
        out_dir = work_dir / "demucs_out"
        proc = subprocess.run(
            ["demucs", "--two-stems=vocals", "-n", "htdemucs", "-o", str(out_dir), str(src_wav)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0:
            return None
        stem_dir = out_dir / "htdemucs" / src_wav.stem
        vocals = stem_dir / "vocals.wav"
        no_vocals = stem_dir / "no_vocals.wav"
        if vocals.exists() and no_vocals.exists():
            return vocals, no_vocals
    except Exception:
        return None
    return None


def separate_vocals_and_bed(
    src_media: str | Path,
    work_dir: Path,
    sample_rate: int = 24000,
    strength: float = 0.85,
) -> dict[str, Any]:
    """Separate clean vocals and residual background bed (uses Demucs if installed, else spectral Wiener)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_wav = work_dir / "iso_input.wav"
    extract_audio_wav(src_media, raw_wav, sample_rate=sample_rate, mono=True)

    demucs_res = _run_demucs_vocals(raw_wav, work_dir)
    if demucs_res is not None:
        voc_src, bed_src = demucs_res
        vocals_wav = work_dir / "vocals_clean.wav"
        bed_wav = work_dir / "background_bed.wav"
        extract_audio_wav(voc_src, vocals_wav, sample_rate=sample_rate, mono=True)
        extract_audio_wav(bed_src, bed_wav, sample_rate=sample_rate, mono=True)
        return {
            "vocals_path": str(vocals_wav),
            "background_path": str(bed_wav),
            "engine": "demucs-htdemucs",
        }

    # Fast CPU spectral vocal isolation
    ff_clean = work_dir / "ff_denoise.wav"
    _run_ffmpeg(
        [
            "-i",
            str(raw_wav),
            "-af",
            "highpass=f=75,lowpass=f=11500,afftdn=nf=-25:tn=1",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(ff_clean),
        ]
    )

    orig_data, _ = sf.read(str(raw_wav), dtype="float32", always_2d=False)
    ff_data, _ = sf.read(str(ff_clean), dtype="float32", always_2d=False)
    min_len = min(len(orig_data), len(ff_data))
    orig_data = orig_data[:min_len]
    ff_data = ff_data[:min_len]

    vocals = _spectral_wiener_denoise(ff_data, sample_rate, strength=strength)
    # Match scale gently before computing residual ambient bed
    orig_rms = float(np.sqrt(np.mean(orig_data * orig_data)) + 1e-8)
    voc_rms = float(np.sqrt(np.mean(vocals * vocals)) + 1e-8)
    scaled_voc = vocals * min(1.2, orig_rms / voc_rms)
    bed = np.clip(orig_data - scaled_voc * 0.85, -1.0, 1.0).astype(np.float32)

    vocals_wav = work_dir / "vocals_clean.wav"
    bed_wav = work_dir / "background_bed.wav"
    sf.write(str(vocals_wav), vocals, sample_rate, subtype="PCM_16")
    sf.write(str(bed_wav), bed, sample_rate, subtype="PCM_16")

    norm_vocals = work_dir / "vocals_master.wav"
    normalize_loudness(vocals_wav, norm_vocals, target_lufs=-16.0)
    norm_vocals.replace(vocals_wav)

    return {
        "vocals_path": str(vocals_wav),
        "background_path": str(bed_wav),
        "engine": "voice-guy-isolator-wiener",
    }


def isolate_voice(
    src_media: str | Path,
    output_format: str = "mp3",
    strength: float = 0.85,
    title: str = "",
) -> dict[str, Any]:
    """Isolate clean vocals from noisy audio or video and save to History."""
    uid = uuid.uuid4().hex[:10]
    work_dir = settings.audio_dir / f"iso_{uid}"
    ext, mime = normalize_output_format(output_format)
    final_path = settings.audio_dir / f"isolated_{uid}.{ext}"

    try:
        sep = separate_vocals_and_bed(src_media, work_dir, sample_rate=24000, strength=strength)
        voc_wav = Path(sep["vocals_path"])
        if ext == "wav":
            voc_wav.replace(final_path)
        else:
            convert_audio(voc_wav, final_path, output_format=output_format)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    info = get_media_info(final_path)
    hist = db.add_history_item(
        item_type="isolation",
        title=title or f"Isolated Vocals ({Path(src_media).name})",
        text="Background noise & music removed via Voice Isolator",
        voice_id="isolator",
        voice_name="Voice Isolator",
        engine=sep["engine"],
        audio_path=str(final_path),
        duration_sec=round(info.duration, 2),
        output_format=ext,
        metadata={"strength": strength},
    )
    return {
        "audio_path": str(final_path),
        "mime_type": mime,
        "output_format": ext,
        "duration_sec": round(info.duration, 2),
        "engine": sep["engine"],
        "history_item_id": hist["history_item_id"],
    }


async def speech_to_speech_async(
    src_audio: str | Path,
    target_voice_id: str,
    output_format: str = "mp3",
    expression: str = "neutral",
    similarity_boost: float = 0.80,
    style: float = 0.55,
    remove_background_noise: bool = True,
) -> dict[str, Any]:
    """Speech-to-Speech Voice Changer: transforms speaker identity while preserving timing & phrasing."""
    from voice_guy.engines.registry import resolve_voice_display_name, synthesize_speech_async
    from voice_guy.engines.stt_whisper import transcribe_media

    uid = uuid.uuid4().hex[:10]
    work_dir = settings.audio_dir / f"s2s_{uid}"
    work_dir.mkdir(parents=True, exist_ok=True)
    sr = 24000
    ext, mime = normalize_output_format(output_format)
    final_path = settings.audio_dir / f"s2s_{uid}.{ext}"

    try:
        working_src = Path(src_audio)
        if remove_background_noise:
            sep = await asyncio.to_thread(separate_vocals_and_bed, working_src, work_dir, sr, 0.75)
            working_src = Path(sep["vocals_path"])
        else:
            raw_wav = work_dir / "src_24k.wav"
            extract_audio_wav(working_src, raw_wav, sample_rate=sr, mono=True)
            working_src = raw_wav

        orig_info = get_media_info(working_src)
        stt = await asyncio.to_thread(transcribe_media, working_src, None, "tiny", False)
        segments = stt.get("segments") or []
        if not segments:
            raise ValueError("No clear speech detected in source audio for Speech-to-Speech.")

        detected_lang = stt.get("language_code") or "en"
        total_samples = max(int((orig_info.duration + 0.5) * sr), int((segments[-1]["end"] + 0.8) * sr))
        canvas = np.zeros(total_samples, dtype=np.float32)

        for idx, seg in enumerate(segments):
            seg_text = str(seg.get("text", "")).strip()
            if not seg_text:
                continue
            res = await synthesize_speech_async(
                text=seg_text,
                voice_id=target_voice_id,
                output_format="wav",
                expression=expression,
                similarity_boost=similarity_boost,
                style=style,
                language=detected_lang,
                save_history=False,
            )
            seg_wav = Path(res["audio_path"])
            fitted_wav = work_dir / f"seg_{idx:03d}.wav"
            slot_dur = max(0.35, float(seg["end"]) - float(seg["start"]))
            fit_audio_to_duration(seg_wav, fitted_wav, target_duration=slot_dur, sample_rate=sr)
            seg_wav.unlink(missing_ok=True)

            seg_data, _ = sf.read(str(fitted_wav), dtype="float32", always_2d=False)
            if seg_data.ndim > 1:
                seg_data = seg_data.mean(axis=1)
            start_idx = int(float(seg["start"]) * sr)
            end_idx = start_idx + len(seg_data)
            if end_idx > len(canvas):
                canvas = np.pad(canvas, (0, end_idx - len(canvas)))
            canvas[start_idx:end_idx] += seg_data

        # Trim trailing silence cleanly
        active = np.where(np.abs(canvas) > 0.008)[0]
        if len(active):
            canvas = canvas[: min(len(canvas), active[-1] + int(0.2 * sr))]

        peak = float(np.max(np.abs(canvas)))
        if peak > 1e-6:
            canvas = canvas * (0.92 / peak)

        raw_out = work_dir / "s2s_raw.wav"
        norm_out = work_dir / "s2s_norm.wav"
        sf.write(str(raw_out), canvas, sr, subtype="PCM_16")
        normalize_loudness(raw_out, norm_out, target_lufs=-16.0)

        if ext == "wav":
            norm_out.replace(final_path)
        else:
            convert_audio(norm_out, final_path, output_format=output_format)

        voice_name = await resolve_voice_display_name(target_voice_id)
        out_info = get_media_info(final_path)
        hist = db.add_history_item(
            item_type="s2s",
            title=f"Voice Changer → {voice_name}",
            text=stt.get("text", "")[:500],
            voice_id=target_voice_id,
            voice_name=voice_name,
            engine="voice-guy-s2s",
            audio_path=str(final_path),
            duration_sec=round(out_info.duration, 2),
            output_format=ext,
            metadata={"detected_language": detected_lang, "expression": expression, "segments": len(segments)},
        )
        return {
            "audio_path": str(final_path),
            "mime_type": mime,
            "output_format": ext,
            "duration_sec": round(out_info.duration, 2),
            "transcript": stt.get("text", ""),
            "detected_language": detected_lang,
            "voice_name": voice_name,
            "engine": "voice-guy-s2s",
            "history_item_id": hist["history_item_id"],
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
