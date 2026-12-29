"""Multi-tier Instant Voice Cloning engine for VOICE GUY.

Supports:
1. Optional neural zero-shot cloning backends when installed (Chatterbox TTS, F5-TTS, Coqui XTTS-v2)
   with automatic CUDA / Apple Silicon MPS / CPU acceleration.
2. Built-in CPU-fast acoustic voice cloner (`voice-guy-vc`) that ALWAYS works out-of-the-box:
   extracts speaker F0 pitch distribution, vocal register, speaking cadence, and 24-band
   long-term average spectral envelope (LTAS), then sculpts synthesized speech via pitch/formant
   alignment + STFT spectral-envelope timbre transfer.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sps
import soundfile as sf

from voice_guy.audio_utils import adjust_speed_pitch, extract_audio_wav
from voice_guy.config import detect_hardware
from voice_guy.engines.tts_edge import (
    detect_text_language,
    get_expression_adjustments,
    pick_voice_for_language,
    synthesize_edge_async,
)

NUM_LTAS_BANDS = 24


def detect_neural_clone_engines() -> dict[str, bool]:
    engines: dict[str, bool] = {}
    for key, mod in (
        ("chatterbox", "chatterbox"),
        ("f5-tts", "f5_tts"),
        ("xtts-v2", "TTS"),
    ):
        try:
            __import__(mod)
            engines[key] = True
        except Exception:
            engines[key] = False
    return engines


def best_clone_engine() -> str:
    avail = detect_neural_clone_engines()
    for name in ("chatterbox", "f5-tts", "xtts-v2"):
        if avail.get(name):
            return name
    return "voice-guy-vc"


def _estimate_f0_track(audio: np.ndarray, sr: int) -> np.ndarray:
    frame_len = int(0.040 * sr)
    hop = int(0.015 * sr)
    min_lag = max(1, int(sr / 420.0))
    max_lag = max(min_lag + 1, int(sr / 65.0))
    if len(audio) < frame_len + max_lag:
        return np.array([150.0], dtype=np.float32)

    window = np.hanning(frame_len).astype(np.float32)
    f0s: list[float] = []
    rms_all = float(np.sqrt(np.mean(audio * audio)) + 1e-8)
    energy_thresh = rms_all * 0.28

    for start in range(0, len(audio) - frame_len, hop):
        frame = audio[start : start + frame_len]
        if float(np.sqrt(np.mean(frame * frame))) < energy_thresh:
            continue
        frame = (frame - np.mean(frame)) * window
        nfft = 1 << int(math.ceil(math.log2(frame_len * 2)))
        spec = np.fft.rfft(frame, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: max_lag + 1]
        if ac[0] <= 1e-9:
            continue
        ac /= ac[0]
        segment = ac[min_lag:max_lag]
        if len(segment) == 0:
            continue
        peak_idx = int(np.argmax(segment))
        if float(segment[peak_idx]) > 0.35:
            lag = min_lag + peak_idx
            if 0 < lag < len(ac) - 1:
                y0, y1, y2 = ac[lag - 1], ac[lag], ac[lag + 1]
                denom = y0 - 2 * y1 + y2
                if abs(denom) > 1e-9:
                    lag = lag + 0.5 * (y0 - y2) / denom
            f0 = sr / max(1.0, lag)
            if 65.0 <= f0 <= 420.0:
                f0s.append(float(f0))

    return np.array(f0s if f0s else [155.0], dtype=np.float32)


def _compute_ltas_db(audio: np.ndarray, sr: int, n_bands: int = NUM_LTAS_BANDS) -> list[float]:
    if len(audio) < 1024:
        return [0.0] * n_bands
    freqs, _, Zxx = sps.stft(audio, fs=sr, nperseg=1024, noverlap=768)
    mag = np.abs(Zxx)
    frame_energy = np.mean(mag * mag, axis=0)
    thresh = float(np.percentile(frame_energy, 35))
    active = mag[:, frame_energy >= thresh]
    if active.shape[1] == 0:
        active = mag
    avg_spec = np.mean(active, axis=1) + 1e-7

    edges = np.geomspace(80.0, min(sr * 0.46, 10500.0), n_bands + 1)
    bands: list[float] = []
    for i in range(n_bands):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        val = float(np.mean(avg_spec[mask])) if np.any(mask) else float(avg_spec[min(i, len(avg_spec) - 1)])
        bands.append(20.0 * math.log10(max(val, 1e-7)))

    mean_db = float(np.mean(bands))
    return [round(b - mean_db, 3) for b in bands]


def _estimate_speaking_rate(audio: np.ndarray, sr: int) -> float:
    env = np.abs(audio)
    win = max(1, int(0.05 * sr))
    smooth = np.convolve(env, np.ones(win, dtype=np.float32) / win, mode="same")
    step = max(1, sr // 100)
    ds = smooth[::step]
    if len(ds) < 20:
        return 4.0
    peak_thresh = float(np.mean(ds) * 0.9)
    peaks, _ = sps.find_peaks(ds, height=peak_thresh, distance=12)
    voiced_secs = max(0.5, float(np.sum(ds > peak_thresh * 0.35)) / (sr / step))
    rate = len(peaks) / voiced_secs
    return round(float(max(2.2, min(6.8, rate))), 2)


def analyze_voice_samples(sample_paths: list[Path], sr: int = 24000) -> dict[str, Any]:
    merged_chunks: list[np.ndarray] = []
    total_dur = 0.0

    for p in sample_paths:
        wav_tmp = p.with_suffix(".norm24k.wav")
        extract_audio_wav(p, wav_tmp, sample_rate=sr, mono=True)
        data, _ = sf.read(str(wav_tmp), dtype="float32", always_2d=False)
        wav_tmp.unlink(missing_ok=True)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if len(data) == 0:
            continue
        peak = float(np.max(np.abs(data)))
        if peak > 1e-6:
            data = data / peak * 0.9
            active_idx = np.where(np.abs(data) > 0.025)[0]
            if len(active_idx) > 100:
                data = data[active_idx[0] : active_idx[-1]]
        merged_chunks.append(data)
        total_dur += len(data) / sr

    if not merged_chunks:
        raise ValueError("Uploaded voice samples contain no readable audio.")

    audio = np.concatenate(merged_chunks)
    f0s = _estimate_f0_track(audio, sr)
    median_f0 = float(np.median(f0s))
    std_f0 = float(np.std(f0s))
    ltas_db = _compute_ltas_db(audio, sr)
    syl_rate = _estimate_speaking_rate(audio, sr)

    gender_est = "Female" if median_f0 >= 165.0 else "Male"
    if gender_est == "Female":
        if median_f0 >= 215.0:
            base_voice = "en-US-AriaNeural"
        elif median_f0 >= 185.0:
            base_voice = "en-US-EmmaMultilingualNeural"
        else:
            base_voice = "en-US-AvaMultilingualNeural"
    else:
        if median_f0 <= 112.0:
            base_voice = "en-US-ChristopherNeural"
        elif median_f0 <= 135.0:
            base_voice = "en-US-AndrewMultilingualNeural"
        else:
            base_voice = "en-US-BrianMultilingualNeural"

    freqs, _, Zxx = sps.stft(audio, fs=sr, nperseg=1024, noverlap=512)
    mag = np.mean(np.abs(Zxx), axis=1)
    centroid_hz = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-8))

    return {
        "sample_rate": sr,
        "duration_sec": round(total_dur, 2),
        "median_f0_hz": round(median_f0, 1),
        "f0_std_hz": round(std_f0, 1),
        "gender_estimate": gender_est,
        "speaking_rate_sps": syl_rate,
        "spectral_centroid_hz": round(centroid_hz, 1),
        "base_voice_id": base_voice,
        "ltas_db": ltas_db,
        "active_engine": best_clone_engine(),
    }


def _apply_spectral_timbre_transfer(
    src_wav: Path,
    dst_wav: Path,
    target_ltas_db: list[float],
    similarity_boost: float = 0.75,
    sr: int = 24000,
) -> Path:
    data, file_sr = sf.read(str(src_wav), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if file_sr != sr:
        tmp = src_wav.with_suffix(".sr24.wav")
        extract_audio_wav(src_wav, tmp, sample_rate=sr, mono=True)
        data, _ = sf.read(str(tmp), dtype="float32", always_2d=False)
        tmp.unlink(missing_ok=True)

    if len(data) < 1024 or not target_ltas_db:
        sf.write(str(dst_wav), data, sr, subtype="PCM_16")
        return dst_wav

    src_ltas = _compute_ltas_db(data, sr, len(target_ltas_db))
    strength = max(0.0, min(1.0, float(similarity_boost))) * 0.62

    edges = np.geomspace(80.0, min(sr * 0.46, 10500.0), len(target_ltas_db) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Protect consonant intelligibility band (2.4-5.8 kHz) so native retroflex & aspirated
    # phonemes remain crisp while matching vowel/formant timbre warmth in 100-2200 Hz.
    band_caps = np.where((centers >= 2400.0) & (centers <= 5800.0), 3.5, 6.0).astype(np.float32)
    raw_delta = (np.array(target_ltas_db, dtype=np.float32) - np.array(src_ltas, dtype=np.float32)) * strength
    delta_db = np.clip(raw_delta, -band_caps, band_caps)

    freqs, _, Zxx = sps.stft(data, fs=sr, nperseg=1024, noverlap=768)
    gain_db = np.interp(freqs, centers, delta_db, left=delta_db[0] * 0.5, right=delta_db[-1] * 0.35)
    gain_db = sps.savgol_filter(gain_db, min(15, len(gain_db) | 1), 2)
    gain_lin = (10.0 ** (gain_db / 20.0)).astype(np.float32)[:, None]

    _, recon = sps.istft(Zxx * gain_lin, fs=sr, nperseg=1024, noverlap=768)
    recon = recon[: len(data)].astype(np.float32)

    peak = float(np.max(np.abs(recon)))
    if peak > 1e-6:
        recon = recon * (0.92 / peak)

    sf.write(str(dst_wav), recon, sr, subtype="PCM_16")
    return dst_wav


def _synthesize_with_chatterbox(text: str, ref_audio: Path, out_wav: Path, style: float = 0.5) -> dict[str, Any]:
    from chatterbox.tts import ChatterboxTTS  # type: ignore

    hw = detect_hardware()
    device = hw.device if hw.device in ("cuda", "mps") else "cpu"
    model = ChatterboxTTS.from_pretrained(device=device)
    wav = model.generate(
        text,
        audio_prompt_path=str(ref_audio),
        exaggeration=max(0.1, min(1.5, 0.35 + style * 0.8)),
    )
    arr = wav.squeeze().detach().cpu().numpy()
    sf.write(str(out_wav), arr, model.sr, subtype="PCM_16")
    return {"audio_path": str(out_wav), "engine": f"chatterbox ({device})"}


def _synthesize_with_xtts(text: str, ref_audio: Path, out_wav: Path, language: str = "en") -> dict[str, Any]:
    from TTS.api import TTS  # type: ignore

    hw = detect_hardware()
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    if hw.device == "cuda":
        tts.to("cuda")
    tts.tts_to_file(
        text=text,
        speaker_wav=str(ref_audio),
        language=(language or "en").split("-")[0],
        file_path=str(out_wav),
    )
    return {"audio_path": str(out_wav), "engine": f"xtts-v2 ({hw.device})"}


async def synthesize_cloned_voice_async(
    text: str,
    voice_record: dict[str, Any],
    out_wav: Path,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    similarity_boost: float = 0.78,
    style: float = 0.4,
    expression: str = "neutral",
    language: str | None = None,
    preferred_engine: str = "auto",
) -> dict[str, Any]:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    samples = [Path(p) for p in voice_record.get("sample_paths", []) if Path(p).exists()]
    profile = voice_record.get("profile") or {}
    avail = detect_neural_clone_engines()

    detected_lang = detect_text_language(text)
    effective_lang = (language or "").strip() or detected_lang

    if samples:
        ref = samples[0]
        if (preferred_engine in ("auto", "chatterbox")) and avail.get("chatterbox"):
            try:
                return _synthesize_with_chatterbox(text, ref, out_wav, style=style)
            except Exception:
                pass
        if (preferred_engine in ("auto", "xtts-v2")) and avail.get("xtts-v2"):
            try:
                return _synthesize_with_xtts(text, ref, out_wav, language=effective_lang or "en")
            except Exception:
                pass

    gender = profile.get("gender_estimate", "Male")
    if effective_lang and effective_lang.lower() not in ("en", "en-us"):
        base_voice = pick_voice_for_language(effective_lang, gender)
    else:
        base_voice = profile.get("base_voice_id") or pick_voice_for_language("en", gender)

    ref_sps = float(profile.get("speaking_rate_sps", 4.0))
    cadence_factor = max(0.88, min(1.15, ref_sps / 4.1))
    expr_speed_mult, expr_pitch_st, _ = get_expression_adjustments(expression, style)
    effective_speed = max(0.55, min(1.85, speed * (1.0 + (cadence_factor - 1.0) * 0.4) * expr_speed_mult))

    raw_mp3 = out_wav.with_suffix(".base.mp3")
    base_wav = out_wav.with_suffix(".base.wav")
    pitched_wav = out_wav.with_suffix(".pitched.wav")

    try:
        edge_meta = await synthesize_edge_async(
            text=text,
            voice_id=base_voice,
            out_mp3=raw_mp3,
            speed=effective_speed,
            pitch_semitones=0.0,
            expression="neutral",
            language=effective_lang,
        )
        extract_audio_wav(raw_mp3, base_wav, sample_rate=24000, mono=True)

        base_data, _ = sf.read(str(base_wav), dtype="float32", always_2d=False)
        base_f0 = float(np.median(_estimate_f0_track(base_data, 24000)))
        target_f0 = float(profile.get("median_f0_hz", base_f0))

        semi_shift = 0.0
        if base_f0 > 40.0 and target_f0 > 40.0:
            raw_semi = 12.0 * math.log2(target_f0 / base_f0)
            semi_shift = max(-4.0, min(4.0, raw_semi * max(0.3, min(1.0, similarity_boost))))

        total_pitch = max(-7.5, min(7.5, semi_shift + pitch_semitones + expr_pitch_st))
        if abs(total_pitch) > 0.15:
            adjust_speed_pitch(base_wav, pitched_wav, speed=1.0, pitch_semitones=total_pitch, sample_rate=24000)
        else:
            pitched_wav = base_wav

        ltas_db = profile.get("ltas_db") or []
        _apply_spectral_timbre_transfer(
            pitched_wav,
            out_wav,
            target_ltas_db=ltas_db,
            similarity_boost=similarity_boost,
            sr=24000,
        )
        return {
            "audio_path": str(out_wav),
            "resolved_voice": voice_record["voice_id"],
            "base_voice": edge_meta.get("resolved_voice", base_voice),
            "detected_language": effective_lang or "en",
            "expression": expression,
            "pitch_shift_semitones": round(total_pitch, 2),
            "engine": "voice-guy-vc",
        }
    finally:
        for tmp in (raw_mp3, base_wav, out_wav.with_suffix(".pitched.wav")):
            if tmp != out_wav:
                tmp.unlink(missing_ok=True)
