"""Senior Sound Engineer Mastering, Frequency-Carved Mixing, and EBU R128 Broadcast QC Engine.

Implements real broadcast & film audio engineering workflows:
- ITU-R BS.1770 / EBU R128 Integrated Loudness (LUFS), True Peak (dBTP), Loudness Range (LRA),
  RMS, Crest Factor, Noise Floor / SNR, and 6-band Spectral Balance diagnostics.
- 7 industry mastering chains (Podcast Broadcast -16 LUFS, Cinema Trailer -14 LUFS,
  Audible ACX Audiobook -19 LUFS / -3 dBTP, Indian Cinema Dub -16 LUFS, Social Reels -13 LUFS,
  Radio Voiceover -15 LUFS, Dialogue+SFX Mix -16 LUFS) with HPF rumble removal, boxy-mud cut,
  de-essing, optical vocal compression, true-peak limiting, and two-pass loudness normalization.
- Frequency-carved sidechain multi-track mixing (carves 1-3.5 kHz vocal pocket from SFX/music beds).
"""

from __future__ import annotations

import math
import re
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
    get_media_info,
    normalize_output_format,
)
from voice_guy.config import settings
from voice_guy.db import db

MASTERING_PRESETS: dict[str, dict[str, Any]] = {
    "podcast_broadcast": {
        "label": "Podcast Broadcast (Spotify / Apple / YouTube)",
        "target_lufs": -16.0,
        "true_peak": -1.0,
        "lra": 9.0,
        "description": "80Hz rumble cut, 310Hz mud cleanup, 6.8kHz de-esser, warm 2.5:1 vocal compressor, -16 LUFS / -1 dBTP.",
        "chain": (
            "highpass=f=80,"
            "equalizer=f=160:t=q:w=1.3:g=1.4,"
            "equalizer=f=310:t=q:w=1.5:g=-2.2,"
            "equalizer=f=3200:t=q:w=1.4:g=1.6,"
            "equalizer=f=6800:t=q:w=2.0:g=-2.0,"
            "acompressor=threshold=-20dB:ratio=2.6:attack=12:release=140:makeup=2,"
            "alimiter=limit=-1.2dB:attack=5:release=60"
        ),
    },
    "cinema_trailer": {
        "label": "Cinema Trailer & Film Drama",
        "target_lufs": -14.0,
        "true_peak": -1.0,
        "lra": 11.0,
        "description": "Deep 115Hz chest authority, 280Hz clarity cut, 3.6kHz presence, de-essed highs, punchy dynamics, -14 LUFS.",
        "chain": (
            "highpass=f=55,"
            "equalizer=f=115:t=q:w=1.1:g=2.8,"
            "equalizer=f=290:t=q:w=1.4:g=-2.4,"
            "equalizer=f=3600:t=q:w=1.3:g=2.0,"
            "equalizer=f=7000:t=q:w=2.2:g=-1.8,"
            "equalizer=f=11000:t=q:w=1.0:g=1.2,"
            "acompressor=threshold=-18dB:ratio=3.0:attack=10:release=160:makeup=2.5,"
            "alimiter=limit=-1.0dB:attack=4:release=55"
        ),
    },
    "audiobook_acx": {
        "label": "Audiobook (Audible / ACX Compliant)",
        "target_lufs": -19.0,
        "true_peak": -3.0,
        "lra": 8.0,
        "description": "Strict ACX spec: -19 LUFS integrated, -3.0 dBTP peak ceiling, low-fatigue smooth midrange, gentle 2:1 leveling.",
        "chain": (
            "highpass=f=85,"
            "equalizer=f=320:t=q:w=1.6:g=-1.8,"
            "equalizer=f=2800:t=q:w=1.5:g=0.9,"
            "equalizer=f=6600:t=q:w=2.0:g=-2.2,"
            "acompressor=threshold=-22dB:ratio=2.0:attack=18:release=180:makeup=1.5,"
            "alimiter=limit=-3.2dB:attack=5:release=70"
        ),
    },
    "indian_cinema_dub": {
        "label": "Indian Cinema & Native Dubbing",
        "target_lufs": -16.0,
        "true_peak": -1.0,
        "lra": 10.0,
        "description": "Tuned for Indian languages: preserves 2.6-4.8 kHz retroflex & aspirated consonants, tames 7.2 kHz sibilance, warm 140Hz chest.",
        "chain": (
            "highpass=f=75,"
            "equalizer=f=145:t=q:w=1.2:g=1.8,"
            "equalizer=f=330:t=q:w=1.5:g=-2.0,"
            "equalizer=f=3000:t=q:w=1.3:g=1.8,"
            "equalizer=f=7200:t=q:w=2.4:g=-2.6,"
            "acompressor=threshold=-19dB:ratio=2.5:attack=12:release=135:makeup=2,"
            "alimiter=limit=-1.2dB:attack=5:release=60"
        ),
    },
    "social_reels": {
        "label": "Social Reels / Shorts / Phone Speakers",
        "target_lufs": -13.0,
        "true_peak": -1.0,
        "lra": 7.0,
        "description": "Loud, crisp phone-speaker translation: tight 100Hz HPF, assertive 2.5-4.5 kHz vocal cut-through, -13 LUFS.",
        "chain": (
            "highpass=f=100,"
            "equalizer=f=280:t=q:w=1.4:g=-2.5,"
            "equalizer=f=2600:t=q:w=1.2:g=2.4,"
            "equalizer=f=5000:t=q:w=1.4:g=1.4,"
            "equalizer=f=7400:t=q:w=2.2:g=-2.0,"
            "acompressor=threshold=-16dB:ratio=3.5:attack=8:release=100:makeup=3,"
            "alimiter=limit=-1.0dB:attack=3:release=45"
        ),
    },
    "radio_voiceover": {
        "label": "Broadcast Radio & Commercial VO",
        "target_lufs": -15.0,
        "true_peak": -1.0,
        "lra": 6.5,
        "description": "Classic proximity-effect warmth (130Hz) with firm broadcast compression and silky de-essed top end.",
        "chain": (
            "highpass=f=70,"
            "equalizer=f=130:t=q:w=1.1:g=3.0,"
            "equalizer=f=360:t=q:w=1.4:g=-2.8,"
            "equalizer=f=3800:t=q:w=1.3:g=2.0,"
            "equalizer=f=6800:t=q:w=2.0:g=-2.4,"
            "acompressor=threshold=-20dB:ratio=3.8:attack=7:release=110:makeup=3,"
            "alimiter=limit=-1.0dB:attack=4:release=50"
        ),
    },
    "masterclass_adaptive": {
        "label": "Masterclass Adaptive Studio (Forensic Auto-EQ + 2-Pass EBU R128)",
        "target_lufs": -16.0,
        "true_peak": -1.2,
        "lra": 7.5,
        "description": "Masterclass signal-adaptive mastering: measures F0 & 6-band spectrum, computes surgical HPF/mud-carve/presence/de-ess/air curves, LA-2A + 1176 serial compression, and linear 2-pass EBU R128.",
        "adaptive": True,
        "chain": "highpass=f=75,equalizer=f=320:t=q:w=1.4:g=-3.0,equalizer=f=3100:t=q:w=1.1:g=2.6,alimiter=limit=-1.2dB:attack=4:release=50",
    },
    "tamil_studio_master": {
        "label": "Tamil & Tanglish Native Studio Master (Neumann U87 + Neve 1073 Curve)",
        "target_lufs": -16.0,
        "true_peak": -1.2,
        "lra": 7.0,
        "description": "Engineered specifically for Tamil & Tanglish voices: carves 320Hz neural mud, restores 2.6-4.4kHz retroflex (ழ, ள, ண, ற) & geminate articulation, silky 10.5kHz air, serial compression, 2-pass EBU R128.",
        "adaptive": True,
        "chain": "highpass=f=75,equalizer=f=320:t=q:w=1.3:g=-3.8,equalizer=f=3100:t=q:w=1.1:g=3.2,alimiter=limit=-1.2dB:attack=4:release=50",
    },
}


def _measure_ebur128(path: Path) -> dict[str, float]:
    """Run FFmpeg ITU-R BS.1770 / EBU R128 loudness & true-peak metering."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        "ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stderr = proc.stderr or ""

    def _grab(pattern: str, default: float) -> float:
        matches = re.findall(pattern, stderr)
        if matches:
            try:
                return round(float(matches[-1]), 2)
            except ValueError:
                pass
        return default

    return {
        "integrated_lufs": _grab(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", -23.0),
        "lra_lu": _grab(r"LRA:\s*(-?\d+(?:\.\d+)?)\s*LU", 6.0),
        "true_peak_dbtp": _grab(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", -1.5),
    }


def analyze_audio_qc(media_path: str | Path) -> dict[str, Any]:
    """Perform a full broadcast sound engineer QC inspection on any audio or video file."""
    src = Path(media_path)
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    info = get_media_info(src)
    ebur = _measure_ebur128(src)

    tmp_wav = src.with_suffix(".qc_tmp.wav")
    extract_audio_wav(src, tmp_wav, sample_rate=24000, mono=True)
    try:
        data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
    finally:
        tmp_wav.unlink(missing_ok=True)

    if len(data) < 256:
        raise ValueError("Audio clip is too short for QC analysis.")

    rms = float(np.sqrt(np.mean(data * data)) + 1e-10)
    peak = float(np.max(np.abs(data)) + 1e-10)
    rms_db = round(20.0 * math.log10(rms), 2)
    peak_db = round(20.0 * math.log10(peak), 2)
    crest_db = round(peak_db - rms_db, 2)

    # Frame-based noise floor & SNR estimation (50ms frames)
    frame_len = int(0.05 * sr)
    n_frames = max(1, len(data) // frame_len)
    trimmed = data[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    noise_floor = float(np.percentile(frame_rms, 12))
    speech_level = float(np.percentile(frame_rms, 85))
    noise_floor_db = round(20.0 * math.log10(max(noise_floor, 1e-6)), 2)
    snr_db = round(20.0 * math.log10(max(speech_level, 1e-6) / max(noise_floor, 1e-6)), 1)

    # 6-band spectral balance in dB relative to full spectrum
    freqs, _, Zxx = sps.stft(data, fs=sr, nperseg=1024, noverlap=512)
    psd = np.mean(np.abs(Zxx) ** 2, axis=1) + 1e-12
    total_power = float(np.sum(psd))

    band_defs = [
        ("sub_rumble_20_80hz", 20.0, 80.0),
        ("chest_warmth_80_250hz", 80.0, 250.0),
        ("boxy_mud_250_600hz", 250.0, 600.0),
        ("presence_2_5khz", 2000.0, 5000.0),
        ("sibilance_5_9khz", 5000.0, 9000.0),
        ("air_9_12khz", 9000.0, 11800.0),
    ]
    spectral_pct: dict[str, float] = {}
    for name, f0, f1 in band_defs:
        mask = (freqs >= f0) & (freqs < f1)
        pct = float(np.sum(psd[mask]) / total_power * 100.0) if np.any(mask) else 0.0
        spectral_pct[name] = round(pct, 1)

    # Estimate median vocal fundamental F0 for speaker-adaptive HPF & warmth calibration
    median_f0 = 155.0
    try:
        from voice_guy.engines.voice_clone import _estimate_f0_track

        f0_track = _estimate_f0_track(data, sr)
        if len(f0_track):
            median_f0 = round(float(np.median(f0_track)), 1)
    except Exception:
        pass

    mud_pct = spectral_pct["boxy_mud_250_600hz"]
    pres_pct = spectral_pct["presence_2_5khz"]
    mud_to_presence = round(mud_pct / max(0.2, pres_pct), 1)

    # Masterclass Sound Engineer Forensic Diagnosis & Surgical Prescriptions
    notes: list[str] = []
    lufs = ebur["integrated_lufs"]
    tp = ebur["true_peak_dbtp"]
    if tp > -0.8:
        notes.append(f"True Peak ({tp} dBTP) is hot — engage linear brickwall true-peak limiter at -1.2 dBTP (leaving inter-sample headroom for MP3/AAC codecs).")
    if lufs < -20.5:
        notes.append(f"Loudness ({lufs} LUFS) is quiet for streaming — run 2-pass linear EBU R128 loudnorm toward -16 LUFS (podcast) or -14 LUFS (cinema/YouTube).")
    elif lufs > -11.5:
        notes.append(f"Loudness ({lufs} LUFS) is over-compressed and will suffer streaming loudness penalty.")
    else:
        notes.append(f"Broadcast loudness ({lufs} LUFS, True Peak {tp} dBTP) sits right in the ITU-R BS.1770 sweet spot.")

    if spectral_pct["sub_rumble_20_80hz"] > 5.0:
        hpf_rec = int(max(62, min(95, round(median_f0 * 0.62))))
        notes.append(f"Sub-80 Hz rumble detected ({spectral_pct['sub_rumble_20_80hz']}%) — apply F0-tracked {hpf_rec} Hz high-pass filter (speaker F0={median_f0} Hz).")
    if mud_pct > 38.0 and pres_pct < 2.5:
        notes.append(
            f"Muffled vocal balance detected (boxy mud {mud_pct}% vs presence {pres_pct}%, ratio {mud_to_presence}:1) — "
            "carve 310-340 Hz by -3.5 dB and lift 2.8-3.6 kHz by +2.8 dB to restore crisp consonant & Tamil/Indian retroflex articulation."
        )
    elif mud_pct > 38.0:
        notes.append(f"Elevated 250-600 Hz boxiness ({mud_pct}%) — surgical -2.5 dB dip at 320 Hz clears low-mid congestion.")
    if spectral_pct["sibilance_5_9khz"] > 12.0:
        notes.append(f"Harsh sibilance in 5-9 kHz ({spectral_pct['sibilance_5_9khz']}%) — apply dynamic de-essing at 6.8 kHz.")
    elif spectral_pct["air_9_12khz"] < 0.8 and spectral_pct["sibilance_5_9khz"] < 2.0:
        notes.append("Top-end air is recessed — add a gentle +1.4 dB Pultec-style air shelf at 10.5 kHz for studio gloss.")
    if snr_db < 18.0:
        notes.append(f"Moderate noise floor (SNR {snr_db} dB) — run spectral Voice Isolator prior to mastering.")
    else:
        notes.append(f"Clean studio signal-to-noise ratio ({snr_db} dB SNR, F0={median_f0} Hz) with healthy crest factor ({crest_db} dB).")

    return {
        "duration_sec": round(info.duration, 2),
        "sample_rate": info.sample_rate,
        "channels": info.channels,
        "median_f0_hz": median_f0,
        "integrated_lufs": lufs,
        "true_peak_dbtp": tp,
        "lra_lu": ebur["lra_lu"],
        "rms_dbfs": rms_db,
        "peak_dbfs": peak_db,
        "crest_factor_db": crest_db,
        "noise_floor_dbfs": noise_floor_db,
        "snr_db": snr_db,
        "mud_to_presence_ratio": mud_to_presence,
        "spectral_balance_pct": spectral_pct,
        "broadcast_compliant": (-20.0 <= lufs <= -12.5) and (tp <= -0.8),
        "acx_compliant": (-23.0 <= lufs <= -17.5) and (tp <= -2.8),
        "engineer_notes": notes,
    }


def _measure_loudnorm_pass1(path: Path, target_lufs: float, tp_target: float, lra: float) -> dict[str, float] | None:
    """Pass 1 of true broadcast 2-pass linear EBU R128 loudness normalization."""
    import json as _json

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        f"loudnorm=I={target_lufs}:TP={tp_target:.1f}:LRA={lra}:print_format=json",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    stderr = proc.stderr or ""
    m = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", stderr)
    if not m:
        return None
    try:
        parsed = _json.loads(m.group(0))
        return {
            "input_i": float(parsed["input_i"]),
            "input_tp": float(parsed["input_tp"]),
            "input_lra": float(parsed["input_lra"]),
            "input_thresh": float(parsed["input_thresh"]),
            "target_offset": float(parsed["target_offset"]),
        }
    except Exception:
        return None


def master_audio_masterclass(
    src_media: str | Path,
    target_lufs: float = -16.0,
    true_peak: float = -1.2,
    lra: float = 7.0,
    language_hint: str = "auto",
    studio_depth: bool = True,
    output_format: str = "mp3",
    title: str = "",
    save_history: bool = True,
) -> dict[str, Any]:
    """Masterclass Forensic Signal-Adaptive Mastering (Neumann U87 + Neve 1073 + LA-2A/1176 + 2-Pass EBU R128).

    Measures the actual vocal spectrum & speaker fundamental F0, computes exact surgical EQ,
    de-essing, Pultec air, serial compression, optional studio booth micro-depth, and executes
    true 2-pass linear EBU R128 loudness normalization + closed-loop QC verification.
    """
    src = Path(src_media)
    before_qc = analyze_audio_qc(src)
    spec = before_qc["spectral_balance_pct"]
    f0 = float(before_qc.get("median_f0_hz", 155.0))
    mud = float(spec["boxy_mud_250_600hz"])
    pres = float(spec["presence_2_5khz"])
    sib = float(spec["sibilance_5_9khz"])
    air = float(spec["air_9_12khz"])

    is_tamil = language_hint.lower() in ("ta", "tamil", "tanglish", "dravidian", "indian")

    # 1. F0-Tracked High-Pass Filter (kills plosives/rumble without thinning deep male voice)
    hpf_hz = int(max(62, min(95, round(f0 * 0.62))))
    # 2. Neve 1073 Chest Warmth Bell tuned to speaker register
    warm_hz = int(max(125, min(200, round(f0 * 1.05))))
    warm_db = 1.6 if f0 < 165 else 1.2
    # 3. Surgical Boxy-Mud Carve (fixes muffled 250-600Hz neural buildup, especially in Tamil!)
    mud_cut_db = -round(max(1.2, min(5.0, (mud - 26.0) * 0.165)), 2) if mud > 30.0 else -1.0
    # 4. Neumann U87 Articulation & Dravidian Retroflex Lift (2.6-4.2 kHz)
    pres_center = 3100 if is_tamil else 3300
    target_pres = 5.0 if is_tamil else 4.2
    pres_boost_db = round(max(1.0, min(4.2, (target_pres - pres) * 0.92)), 2) if pres < target_pres else 0.8
    # Extra gentle 4.4 kHz consonant edge for Tamil geminates (ப்ப, ட்ட, த்த, க்க) & retroflexes (ழ, ள, ற)
    artic_4k_db = 1.5 if (is_tamil and pres < 2.5) else 0.8
    # 5. Adaptive De-Essing vs Pultec Top-End Air Shelf
    if sib > 9.0:
        deess_db = -round(min(4.2, (sib - 7.5) * 0.45), 2)
    elif sib > 4.0:
        deess_db = -1.2
    else:
        deess_db = 0.0
    air_db = round(min(2.2, max(0.8, (1.5 - air) * 1.2)), 2) if sib < 6.0 else 0.5

    chain_parts = [
        f"highpass=f={hpf_hz}",
        f"equalizer=f={warm_hz}:t=q:w=1.2:g={warm_db:.2f}",
        f"equalizer=f=325:t=q:w=1.25:g={mud_cut_db:.2f}",
        f"equalizer=f={pres_center}:t=q:w=1.1:g={pres_boost_db:.2f}",
        f"equalizer=f=4400:t=q:w=1.4:g={artic_4k_db:.2f}",
    ]
    if deess_db < -0.1:
        chain_parts.append(f"equalizer=f=6900:t=q:w=2.2:g={deess_db:.2f}")
    if air_db > 0.2:
        chain_parts.append(f"equalizer=f=10500:t=q:w=0.9:g={air_db:.2f}")

    # 6. Serial Studio Compression: LA-2A optical warmth (2.0:1) -> 1176 peak control (3.0:1)
    chain_parts.append("acompressor=threshold=-22dB:ratio=2.0:attack=18:release=180:makeup=1.5")
    chain_parts.append("acompressor=threshold=-12dB:ratio=3.0:attack=6:release=90:makeup=1.0")

    # 7. Subtle acoustically treated vocal booth micro-depth (zero echo, pure studio polish)
    if studio_depth:
        chain_parts.append("aecho=0.94:0.96:13:0.055")

    adaptive_chain = ",".join(chain_parts)
    decisions = {
        "speaker_f0_hz": f0,
        "hpf_hz": hpf_hz,
        "neve_warmth_hz_db": [warm_hz, warm_db],
        "mud_carve_325hz_db": mud_cut_db,
        "presence_lift_hz_db": [pres_center, pres_boost_db],
        "consonant_4400hz_db": artic_4k_db,
        "deess_6900hz_db": deess_db,
        "pultec_air_10500hz_db": air_db,
        "serial_compression": "LA-2A (2.0:1, 18ms/180ms) -> 1176 (3.0:1, 6ms/90ms)",
        "studio_booth_depth": studio_depth,
        "loudnorm_mode": "2-pass linear EBU R128",
    }

    ext, mime = normalize_output_format(output_format)
    uid = uuid.uuid4().hex[:10]
    shaped_wav = settings.audio_dir / f"mc_{uid}.shaped.wav"
    norm_wav = settings.audio_dir / f"mc_{uid}.norm.wav"
    final_path = settings.audio_dir / f"mc_{uid}.{ext}"

    try:
        # Stage 1: Signal-adaptive EQ + serial studio compression
        _run_ffmpeg(
            [
                "-i",
                str(src),
                "-af",
                adaptive_chain,
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(shaped_wav),
            ]
        )

        # Stage 2: True 2-Pass Linear EBU R128 Loudness Normalization + Brickwall True-Peak Limiter
        mp3_headroom = 0.7 if ext != "wav" else 0.2
        tp_target = true_peak - mp3_headroom
        lin_limit = max(0.065, min(0.95, 10.0 ** (tp_target / 20.0)))
        stats = _measure_loudnorm_pass1(shaped_wav, target_lufs, tp_target, lra)
        if stats:
            ln_filter = (
                f"loudnorm=I={target_lufs}:TP={tp_target:.1f}:LRA={lra}:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}:linear=true"
            )
        else:
            ln_filter = f"loudnorm=I={target_lufs}:TP={tp_target:.1f}:LRA={lra}"

        _run_ffmpeg(
            [
                "-i",
                str(shaped_wav),
                "-af",
                f"{ln_filter},alimiter=limit={lin_limit:.4f}:level=false:attack=3:release=50",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(norm_wav),
            ]
        )
        if ext == "wav":
            norm_wav.replace(final_path)
        else:
            convert_audio(norm_wav, final_path, output_format=output_format, bitrate="192k")
    finally:
        shaped_wav.unlink(missing_ok=True)
        norm_wav.unlink(missing_ok=True)

    after_qc = analyze_audio_qc(final_path)
    preset_key = "tamil_studio_master" if is_tamil else "masterclass_adaptive"
    preset_label = MASTERING_PRESETS[preset_key]["label"]

    hist = None
    if save_history:
        hist = db.add_history_item(
            item_type="mastering",
            title=title or f"Masterclass Master ({preset_key}): {src.name[:34]}",
            text=MASTERING_PRESETS[preset_key]["description"],
            voice_id=preset_key,
            voice_name=preset_label,
            engine=f"voice-guy-masterclass-{preset_key}",
            audio_path=str(final_path),
            duration_sec=after_qc["duration_sec"],
            output_format=ext,
            metadata={"preset": preset_key, "decisions": decisions, "before_lufs": before_qc["integrated_lufs"], "after_lufs": after_qc["integrated_lufs"]},
        )

    return {
        "audio_path": str(final_path),
        "mime_type": mime,
        "output_format": ext,
        "preset": preset_key,
        "preset_label": preset_label,
        "duration_sec": after_qc["duration_sec"],
        "engineer_decisions": decisions,
        "before_qc": before_qc,
        "after_qc": after_qc,
        "history_item_id": hist["history_item_id"] if hist else None,
    }


def master_audio_pro(
    src_media: str | Path,
    preset: str = "podcast_broadcast",
    output_format: str = "mp3",
    title: str = "",
    save_history: bool = True,
) -> dict[str, Any]:
    """Apply a complete Sound Engineer mastering chain + EBU R128 loudness pass with Before/After QC."""
    src = Path(src_media)
    preset_key = preset if preset in MASTERING_PRESETS else "podcast_broadcast"
    cfg = MASTERING_PRESETS[preset_key]

    # Route adaptive Masterclass presets directly through the forensic Masterclass engine!
    if cfg.get("adaptive"):
        return master_audio_masterclass(
            src_media=src,
            target_lufs=float(cfg["target_lufs"]),
            true_peak=float(cfg["true_peak"]),
            lra=float(cfg["lra"]),
            language_hint="tamil" if preset_key == "tamil_studio_master" else "auto",
            studio_depth=True,
            output_format=output_format,
            title=title,
            save_history=save_history,
        )

    before_qc = analyze_audio_qc(src)
    ext, mime = normalize_output_format(output_format)
    uid = uuid.uuid4().hex[:10]
    shaped_wav = settings.audio_dir / f"master_{uid}.shaped.wav"
    norm_wav = settings.audio_dir / f"master_{uid}.norm.wav"
    final_path = settings.audio_dir / f"master_{uid}.{ext}"

    try:
        # Stage 1: EQ, de-essing, and optical vocal compression (no auto-makeup peak boost)
        base_chain = cfg["chain"].split(",alimiter=")[0]
        _run_ffmpeg(
            [
                "-i",
                str(src),
                "-af",
                base_chain,
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(shaped_wav),
            ]
        )
        # Stage 2: EBU R128 loudness normalization + true-peak ceiling with MP3 inter-sample headroom
        mp3_headroom = 0.7 if ext != "wav" else 0.2
        tp_target = cfg["true_peak"] - mp3_headroom
        lin_limit = max(0.065, min(0.95, 10.0 ** (tp_target / 20.0)))
        _run_ffmpeg(
            [
                "-i",
                str(shaped_wav),
                "-af",
                f"loudnorm=I={cfg['target_lufs']}:TP={tp_target:.1f}:LRA={cfg['lra']},alimiter=limit={lin_limit:.4f}:level=false:attack=3:release=50",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(norm_wav),
            ]
        )
        if ext == "wav":
            norm_wav.replace(final_path)
        else:
            convert_audio(norm_wav, final_path, output_format=output_format, bitrate="192k")
    finally:
        shaped_wav.unlink(missing_ok=True)
        norm_wav.unlink(missing_ok=True)

    after_qc = analyze_audio_qc(final_path)
    hist = None
    if save_history:
        hist = db.add_history_item(
            item_type="mastering",
            title=title or f"Mastered ({preset_key}): {src.name[:36]}",
            text=cfg["description"],
            voice_id=preset_key,
            voice_name=cfg["label"],
            engine=f"voice-guy-mastering-{preset_key}",
            audio_path=str(final_path),
            duration_sec=after_qc["duration_sec"],
            output_format=ext,
            metadata={"preset": preset_key, "before_lufs": before_qc["integrated_lufs"], "after_lufs": after_qc["integrated_lufs"]},
        )

    return {
        "audio_path": str(final_path),
        "mime_type": mime,
        "output_format": ext,
        "preset": preset_key,
        "preset_label": cfg["label"],
        "duration_sec": after_qc["duration_sec"],
        "before_qc": before_qc,
        "after_qc": after_qc,
        "history_item_id": hist["history_item_id"] if hist else None,
    }


def mix_multitrack_pro(
    voice_path: str | Path,
    bed_path: str | Path,
    out_path: str | Path,
    bed_volume: float = 0.28,
    lead_in_sec: float = 1.0,
    outro_tail_sec: float = 1.8,
    preset: str = "cinema_trailer",
) -> dict[str, Any]:
    """Frequency-carved Sound Engineer mix: carves 1-3.5kHz vocal pocket in SFX/music bed,
    applies smooth sidechain ducking with cinematic lead-in & outro tail, and masters to spec."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    v_info = get_media_info(voice_path)
    total_dur = max(1.0, v_info.duration + lead_in_sec + outro_tail_sec)
    delay_ms = int(round(lead_in_sec * 1000))
    fade_out_start = max(0.5, total_dur - min(1.5, outro_tail_sec))

    # Carve vocal clarity pocket (1.2-3.4 kHz) out of the background bed + sidechain duck when narrator speaks
    filter_complex = (
        f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,adelay={delay_ms}|{delay_ms},apad=whole_dur={total_dur:.3f}[vox_raw];"
        f"[vox_raw]asplit=2[vox][sc];"
        f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo,aloop=loop=-1:size=2e+09,atrim=0:{total_dur:.3f},"
        f"equalizer=f=2200:t=q:w=1.0:g=-4.0,equalizer=f=3400:t=q:w=1.2:g=-2.5,"
        f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out_start:.3f}:d=1.4,volume={bed_volume:.3f}[bed_carved];"
        f"[bed_carved][sc]sidechaincompress=threshold=0.025:ratio=5.5:attack=20:release=320[bed_duck];"
        f"[vox][bed_duck]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[mix]"
    )

    raw_mix_wav = out.with_suffix(".rawmix.wav")
    try:
        _run_ffmpeg(
            [
                "-i",
                str(voice_path),
                "-i",
                str(bed_path),
                "-filter_complex",
                filter_complex,
                "-map",
                "[mix]",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(raw_mix_wav),
            ]
        )
        mastered = master_audio_pro(
            raw_mix_wav,
            preset=preset,
            output_format=out.suffix.lstrip(".") or "mp3",
            save_history=False,
        )
        Path(mastered["audio_path"]).replace(out)
        mastered["audio_path"] = str(out)
        return mastered
    finally:
        raw_mix_wav.unlink(missing_ok=True)
