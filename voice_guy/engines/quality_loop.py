"""Autonomous Self-Tuning Quality Loop (Critic + Auto-Optimizer) for VOICE GUY.

Continuously evaluates generated or uploaded voice outputs across 4 broadcast & linguistic axes
(0-100 score) and iteratively tunes prosody, phonetic clarity, noise isolation, and Masterclass
adaptive EQ/loudness until the output clears the target quality bar (default >= 90/100) or
reaches max_iterations — always returning the highest-scoring take with a full tuning trace.
"""

from __future__ import annotations

import difflib
import re
import uuid
from pathlib import Path
from typing import Any

from voice_guy.audio_utils import _run_ffmpeg, convert_audio, normalize_output_format
from voice_guy.config import settings
from voice_guy.db import db
from voice_guy.engines.isolator import isolate_voice
from voice_guy.engines.mastering import (
    _measure_loudnorm_pass1,
    analyze_audio_qc,
    master_audio_masterclass,
)
from voice_guy.engines.phonetics import (
    NATURAL_CPS_BOUNDS,
    normalize_text_for_language,
)
from voice_guy.engines.registry import synthesize_speech_async

# Native sibling voice pairs used when the loop swaps voices to improve pronunciation/clarity
QUALITY_LOOP_VOICE_ALTS: dict[str, str] = {
    "ta-IN-PallaviNeural": "ta-SG-VenbaNeural",
    "ta-SG-VenbaNeural": "ta-IN-PallaviNeural",
    "ta-IN-ValluvarNeural": "ta-SG-AnbuNeural",
    "ta-SG-AnbuNeural": "ta-IN-ValluvarNeural",
    "en-IN-NeerjaExpressiveNeural": "en-IN-NeerjaNeural",
    "en-US-AndrewMultilingualNeural": "en-US-BrianMultilingualNeural",
    "en-US-AvaMultilingualNeural": "en-US-EmmaMultilingualNeural",
}


def evaluate_output_quality(
    audio_path: str | Path,
    expected_text: str = "",
    language: str = "en",
    target_lufs: float = -16.0,
    verify_pronunciation: bool = False,
) -> dict[str, Any]:
    """Score any voice output from 0 to 100 and return exact actionable flaw codes."""
    qc = analyze_audio_qc(audio_path)
    spec = qc["spectral_balance_pct"]
    lufs = float(qc["integrated_lufs"])
    tp = float(qc["true_peak_dbtp"])
    snr = float(qc["snr_db"])
    crest = float(qc["crest_factor_db"])
    dur = max(0.05, float(qc["duration_sec"]))

    issues: list[str] = []

    # 1. Loudness & True Peak (25 pts)
    lufs_err = abs(lufs - target_lufs)
    lufs_pts = max(0.0, 15.0 - max(0.0, lufs_err - 0.8) * 3.0)
    if lufs_err > 1.8:
        issues.append("lufs_off_target")

    if tp <= -1.0:
        tp_pts = 10.0
    elif tp <= -0.6:
        tp_pts = 7.0
    else:
        tp_pts = max(0.0, 5.0 - (tp + 0.6) * 8.0)
        issues.append("hot_true_peak")
    loudness_score = round(lufs_pts + tp_pts, 1)

    # 2. Spectral Clarity & Mud-to-Presence (25 pts)
    rumble = float(spec["sub_rumble_20_80hz"])
    mud = float(spec["boxy_mud_250_600hz"])
    pres = float(spec["presence_2_5khz"])
    sib = float(spec["sibilance_5_9khz"])

    spec_pts = 25.0
    if rumble > 5.0:
        spec_pts -= min(5.0, (rumble - 5.0) * 0.8)
        issues.append("sub_rumble")
    if mud > 42.0:
        spec_pts -= min(9.0, (mud - 42.0) * 0.55)
        issues.append("mud_excess")
    if pres < 2.2:
        spec_pts -= min(8.0, (2.2 - pres) * 4.2)
        issues.append("low_presence")
    if sib > 12.0:
        spec_pts -= min(6.0, (sib - 12.0) * 0.6)
        issues.append("harsh_sibilance")
    spectral_score = round(max(0.0, spec_pts), 1)

    # 3. Dynamics & Signal Cleanliness (20 pts)
    snr_pts = min(12.0, max(0.0, (snr - 6.0) * 0.85))
    if snr < 15.0:
        issues.append("low_snr")
    if 7.0 <= crest <= 17.5:
        crest_pts = 8.0
    else:
        dist = min(abs(crest - 7.0), abs(crest - 17.5))
        crest_pts = max(2.0, 8.0 - dist * 0.8)
    dynamics_score = round(snr_pts + crest_pts, 1)

    # 4. Pronunciation & Natural Pacing Integrity (30 pts)
    lang_key = (language or "en").lower().split("-")[0]
    if (language or "").lower() == "tanglish":
        lang_key = "tanglish"
    pacing_pts = 30.0
    cps = 0.0
    asr_similarity: float | None = None

    if expected_text.strip():
        clean_chars = re.sub(r"\[/?[^\]]+\]", "", expected_text).strip()
        cps = round(len(clean_chars) / dur, 2)
        lo_cps, hi_cps = NATURAL_CPS_BOUNDS.get(lang_key, (7.5, 19.0))
        if cps > hi_cps:
            over = cps - hi_cps
            pacing_pts -= min(14.0, over * 2.2)
            issues.append("speed_too_fast")
        elif cps < lo_cps * 0.65:
            pacing_pts -= 8.0
            issues.append("speed_too_slow")

        if verify_pronunciation and lang_key in ("en", "es", "fr", "de", "hi"):
            try:
                from voice_guy.engines.stt_whisper import transcribe_media

                stt = transcribe_media(audio_path, language=lang_key, model_size="tiny", word_timestamps=False)
                heard = re.sub(r"[^a-zA-Z0-9\u0900-\u097F\s]", "", (stt.get("text") or "").lower()).strip()
                ref = re.sub(r"[^a-zA-Z0-9\u0900-\u097F\s]", "", clean_chars.lower()).strip()
                sim = difflib.SequenceMatcher(None, ref, heard).ratio() if ref else 1.0
                asr_similarity = round(sim, 3)
                if sim < 0.72:
                    pacing_pts -= min(14.0, (0.72 - sim) * 28.0)
                    issues.append("pronunciation_mismatch")
            except Exception:
                pass

    pronunciation_score = round(max(0.0, pacing_pts), 1)
    total_score = round(min(100.0, loudness_score + spectral_score + dynamics_score + pronunciation_score), 1)

    return {
        "score": total_score,
        "breakdown": {
            "loudness_peak_25": loudness_score,
            "spectral_clarity_25": spectral_score,
            "dynamics_snr_20": dynamics_score,
            "pronunciation_pacing_30": pronunciation_score,
        },
        "cps": cps,
        "asr_similarity": asr_similarity,
        "issues": issues,
        "qc": qc,
    }


def _apply_corrective_eq_master(
    src_path: Path,
    out_path: Path,
    target_lufs: float,
    extra_mud_cut: float,
    extra_pres_boost: float,
    output_format: str,
) -> Path:
    """Apply a surgical second-pass EQ & 2-pass linear EBU R128 polish when the loop flags spectral flaws."""
    ext, _ = normalize_output_format(output_format)
    tmp_eq = out_path.with_suffix(".ceq.wav")
    tmp_ln = out_path.with_suffix(".cln.wav")
    filters = ["highpass=f=75"]
    if extra_mud_cut < -0.2:
        filters.append(f"equalizer=f=325:t=q:w=1.25:g={extra_mud_cut:.2f}")
    if extra_pres_boost > 0.2:
        filters.append(f"equalizer=f=3150:t=q:w=1.15:g={extra_pres_boost:.2f}")
        filters.append(f"equalizer=f=4400:t=q:w=1.4:g={extra_pres_boost * 0.45:.2f}")

    try:
        _run_ffmpeg(["-i", str(src_path), "-af", ",".join(filters), "-ar", "44100", "-c:a", "pcm_s16le", str(tmp_eq)])
        mp3_hr = 0.7 if ext != "wav" else 0.2
        tp_t = -1.2 - mp3_hr
        lin_lim = max(0.065, min(0.95, 10.0 ** (tp_t / 20.0)))
        stats = _measure_loudnorm_pass1(tmp_eq, target_lufs, tp_t, 7.0)
        if stats:
            ln = (
                f"loudnorm=I={target_lufs}:TP={tp_t:.1f}:LRA=7.0:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}:linear=true"
            )
        else:
            ln = f"loudnorm=I={target_lufs}:TP={tp_t:.1f}:LRA=7.0"
        _run_ffmpeg(
            [
                "-i",
                str(tmp_eq),
                "-af",
                f"{ln},alimiter=limit={lin_lim:.4f}:level=false:attack=3:release=50",
                "-ar",
                "44100",
                "-c:a",
                "pcm_s16le",
                str(tmp_ln),
            ]
        )
        if ext == "wav":
            tmp_ln.replace(out_path)
        else:
            convert_audio(tmp_ln, out_path, output_format=output_format, bitrate="192k")
    finally:
        tmp_eq.unlink(missing_ok=True)
        tmp_ln.unlink(missing_ok=True)
    return out_path


async def auto_tune_voice_output_async(
    text: str,
    voice_id: str = "en-US-AndrewMultilingualNeural",
    language: str | None = None,
    expression: str = "neutral",
    style: float = 0.55,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    target_lufs: float = -16.0,
    target_score: float = 90.0,
    max_iterations: int = 3,
    verify_pronunciation: bool = False,
    output_format: str = "mp3",
    save_history: bool = True,
) -> dict[str, Any]:
    """Closed-loop self-tuning voice generator: synthesize -> master -> score -> auto-tune -> pick best."""
    clean_text, eff_lang = normalize_text_for_language(text, language)
    cur_voice = voice_id
    cur_speed = float(speed)
    cur_pitch = float(pitch_semitones)
    cur_style = float(style)
    extra_mud_cut = 0.0
    extra_pres_boost = 0.0

    best_candidate: dict[str, Any] | None = None
    temp_files: list[Path] = []
    trace: list[dict[str, Any]] = []

    try:
        for it in range(1, max(1, min(5, int(max_iterations))) + 1):
            tts_res = await synthesize_speech_async(
                text=clean_text,
                voice_id=cur_voice,
                output_format="wav",
                speed=cur_speed,
                pitch_semitones=cur_pitch,
                style=cur_style,
                expression=expression,
                language=eff_lang,
                save_history=False,
            )
            raw_wav = Path(tts_res["audio_path"])
            temp_files.append(raw_wav)

            mc = master_audio_masterclass(
                raw_wav,
                target_lufs=target_lufs,
                true_peak=-1.2,
                lra=7.0,
                language_hint=eff_lang,
                studio_depth=True,
                output_format=output_format,
                save_history=False,
            )
            cand_path = Path(mc["audio_path"])
            temp_files.append(cand_path)

            if extra_mud_cut < -0.2 or extra_pres_boost > 0.2:
                tuned_path = cand_path.with_name(f"tuned_it{it}_{cand_path.name}")
                _apply_corrective_eq_master(
                    cand_path,
                    tuned_path,
                    target_lufs=target_lufs,
                    extra_mud_cut=extra_mud_cut,
                    extra_pres_boost=extra_pres_boost,
                    output_format=output_format,
                )
                cand_path = tuned_path
                temp_files.append(cand_path)

            ev = evaluate_output_quality(
                cand_path,
                expected_text=clean_text,
                language=eff_lang,
                target_lufs=target_lufs,
                verify_pronunciation=verify_pronunciation,
            )

            actions_next: list[str] = []
            if ev["score"] < target_score and it < max_iterations:
                iss = set(ev["issues"])
                if "speed_too_fast" in iss:
                    cur_speed = max(0.88, round(cur_speed - 0.06, 3))
                    actions_next.append(f"slowed speed -> {cur_speed}")
                if "speed_too_slow" in iss:
                    cur_speed = min(1.06, round(cur_speed + 0.05, 3))
                    actions_next.append(f"nudged speed -> {cur_speed}")
                if "pronunciation_mismatch" in iss:
                    cur_pitch = 0.0
                    cur_style = max(0.35, round(cur_style - 0.15, 2))
                    if cur_voice in QUALITY_LOOP_VOICE_ALTS:
                        cur_voice = QUALITY_LOOP_VOICE_ALTS[cur_voice]
                        actions_next.append(f"switched to sibling voice {cur_voice}")
                    actions_next.append("reset pitch=0.0st for articulation clarity")
                if "mud_excess" in iss:
                    extra_mud_cut = max(-4.0, extra_mud_cut - 1.8)
                    actions_next.append(f"added corrective 325Hz mud carve ({extra_mud_cut} dB)")
                if "low_presence" in iss:
                    extra_pres_boost = min(3.5, extra_pres_boost + 1.6)
                    actions_next.append(f"added corrective 3.1kHz presence lift (+{extra_pres_boost} dB)")
                if not actions_next:
                    extra_pres_boost = min(3.0, extra_pres_boost + 1.0)
                    actions_next.append("applied fine spectral polish")

            trace.append(
                {
                    "iteration": it,
                    "voice_id": tts_res.get("resolved_voice", cur_voice),
                    "speed": cur_speed,
                    "pitch": cur_pitch,
                    "score": ev["score"],
                    "breakdown": ev["breakdown"],
                    "issues": ev["issues"],
                    "lufs": ev["qc"]["integrated_lufs"],
                    "true_peak_dbtp": ev["qc"]["true_peak_dbtp"],
                    "next_tuning": actions_next,
                }
            )

            if best_candidate is None or ev["score"] > best_candidate["score"]:
                best_candidate = {
                    "audio_path": cand_path,
                    "score": ev["score"],
                    "evaluation": ev,
                    "resolved_voice": tts_res.get("resolved_voice", cur_voice),
                    "engineer_decisions": mc["engineer_decisions"],
                    "duration_sec": ev["qc"]["duration_sec"],
                }

            if ev["score"] >= target_score:
                break

        assert best_candidate is not None
        ext, mime = normalize_output_format(output_format)
        uid = uuid.uuid4().hex[:10]
        final_path = settings.audio_dir / f"autotune_{uid}.{ext}"
        Path(best_candidate["audio_path"]).replace(final_path)
    finally:
        for tf in temp_files:
            if tf.exists():
                tf.unlink(missing_ok=True)

    hist = None
    if save_history:
        hist = db.add_history_item(
            item_type="tts",
            title=f"Auto-Tuned ({best_candidate['score']}/100): {text[:36]}",
            text=text,
            voice_id=best_candidate["resolved_voice"],
            voice_name=f"{best_candidate['resolved_voice']} (Self-Tuned)",
            engine="voice-guy-quality-loop",
            audio_path=str(final_path),
            duration_sec=best_candidate["duration_sec"],
            output_format=ext,
            metadata={"score": best_candidate["score"], "iterations": len(trace), "trace": trace},
        )

    return {
        "audio_path": str(final_path),
        "mime_type": mime,
        "output_format": ext,
        "resolved_voice": best_candidate["resolved_voice"],
        "detected_language": eff_lang,
        "duration_sec": best_candidate["duration_sec"],
        "quality_score": best_candidate["score"],
        "target_score": target_score,
        "iterations_run": len(trace),
        "tuning_trace": trace,
        "qc": best_candidate["evaluation"]["qc"],
        "engineer_decisions": best_candidate["engineer_decisions"],
        "history_item_id": hist["history_item_id"] if hist else None,
    }


def tune_existing_audio_loop(
    src_audio: str | Path,
    target_lufs: float = -16.0,
    language: str = "auto",
    target_score: float = 90.0,
    max_iterations: int = 3,
    output_format: str = "mp3",
    save_history: bool = True,
) -> dict[str, Any]:
    """Self-tuning optimization loop for any existing/uploaded audio track."""
    src = Path(src_audio)
    baseline = evaluate_output_quality(src, language=language, target_lufs=target_lufs)
    trace: list[dict[str, Any]] = [
        {
            "iteration": 0,
            "stage": "baseline_input",
            "score": baseline["score"],
            "issues": baseline["issues"],
            "lufs": baseline["qc"]["integrated_lufs"],
            "true_peak_dbtp": baseline["qc"]["true_peak_dbtp"],
        }
    ]

    work_src = src
    temp_files: list[Path] = []
    best_path = src
    best_eval = baseline
    extra_mud = 0.0
    extra_pres = 0.0

    try:
        # Pre-stage: if noisy input, isolate voice automatically before mastering!
        if "low_snr" in baseline["issues"]:
            iso = isolate_voice(work_src, output_format="wav", strength=0.88, title="Quality Loop Pre-Isolation")
            work_src = Path(iso["audio_path"])
            temp_files.append(work_src)

        for it in range(1, max(1, min(4, int(max_iterations))) + 1):
            if it == 1:
                mc = master_audio_masterclass(
                    work_src,
                    target_lufs=target_lufs,
                    true_peak=-1.2,
                    lra=7.0,
                    language_hint=language,
                    studio_depth=True,
                    output_format=output_format,
                    save_history=False,
                )
                cand = Path(mc["audio_path"])
            else:
                cand = settings.audio_dir / f"tune_pass_{it}_{uuid.uuid4().hex[:8]}.{normalize_output_format(output_format)[0]}"
                _apply_corrective_eq_master(
                    best_path,
                    cand,
                    target_lufs=target_lufs,
                    extra_mud_cut=extra_mud,
                    extra_pres_boost=extra_pres,
                    output_format=output_format,
                )
            temp_files.append(cand)
            ev = evaluate_output_quality(cand, language=language, target_lufs=target_lufs)
            trace.append(
                {
                    "iteration": it,
                    "stage": "masterclass_adaptive" if it == 1 else "corrective_spectral_pass",
                    "score": ev["score"],
                    "issues": ev["issues"],
                    "lufs": ev["qc"]["integrated_lufs"],
                    "true_peak_dbtp": ev["qc"]["true_peak_dbtp"],
                }
            )
            if ev["score"] >= best_eval["score"]:
                best_path = cand
                best_eval = ev
            if ev["score"] >= target_score:
                break
            if "mud_excess" in ev["issues"]:
                extra_mud = max(-3.5, extra_mud - 1.8)
            if "low_presence" in ev["issues"]:
                extra_pres = min(3.2, extra_pres + 1.5)

        ext, mime = normalize_output_format(output_format)
        final_path = settings.audio_dir / f"tuned_{uuid.uuid4().hex[:10]}.{ext}"
        if best_path == src:
            convert_audio(src, final_path, output_format=output_format, bitrate="192k")
        else:
            best_path.replace(final_path)
    finally:
        for tf in temp_files:
            if tf.exists():
                tf.unlink(missing_ok=True)

    hist = None
    if save_history:
        hist = db.add_history_item(
            item_type="mastering",
            title=f"Self-Tuned ({baseline['score']} -> {best_eval['score']}/100): {src.name[:30]}",
            text=f"Quality loop tuned score from {baseline['score']} to {best_eval['score']}/100 in {len(trace)-1} pass(es).",
            voice_id="quality_loop",
            voice_name="VOICE GUY Self-Tuning Loop",
            engine="voice-guy-quality-loop",
            audio_path=str(final_path),
            duration_sec=best_eval["qc"]["duration_sec"],
            output_format=ext,
            metadata={"before_score": baseline["score"], "after_score": best_eval["score"], "trace": trace},
        )

    return {
        "audio_path": str(final_path),
        "mime_type": mime,
        "output_format": ext,
        "before_score": baseline["score"],
        "after_score": best_eval["score"],
        "target_score": target_score,
        "iterations_run": len(trace) - 1,
        "tuning_trace": trace,
        "before_qc": baseline["qc"],
        "after_qc": best_eval["qc"],
        "duration_sec": best_eval["qc"]["duration_sec"],
        "history_item_id": hist["history_item_id"] if hist else None,
    }


def _measure_stereo_metrics(audio_path: str | Path) -> dict[str, float]:
    """Measure true stereo phase correlation (-1 to +1) and Mid/Side stereo width ratio."""
    import numpy as np
    import soundfile as sf

    src = Path(audio_path)
    tmp_wav = src.with_suffix(".st_tmp.wav")
    try:
        _run_ffmpeg(["-i", str(src), "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(tmp_wav)])
        data, _ = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        l, r = data[:, 0], data[:, 1]
        denom = float(np.sqrt(np.sum(l * l) * np.sum(r * r)) + 1e-12)
        corr = float(np.sum(l * r) / denom)
        mid = 0.5 * (l + r)
        side = 0.5 * (l - r)
        mid_rms = float(np.sqrt(np.mean(mid * mid)) + 1e-10)
        side_rms = float(np.sqrt(np.mean(side * side)) + 1e-10)
        width_ratio = side_rms / mid_rms
        return {
            "phase_correlation": round(max(-1.0, min(1.0, corr)), 3),
            "stereo_width_ratio": round(width_ratio, 3),
        }
    finally:
        tmp_wav.unlink(missing_ok=True)


def _master_sfx_or_bgm(
    src_wav: Path,
    out_path: Path,
    target_lufs: float,
    lra: float,
    extra_eq: list[str],
    output_format: str,
) -> Path:
    """Apply surgical stereo tonal shaping + 2-pass linear EBU R128 loudness & -1.2 dBTP limiting."""
    ext, _ = normalize_output_format(output_format)
    tmp_eq = out_path.with_suffix(".sxeq.wav")
    tmp_ln = out_path.with_suffix(".sxln.wav")
    eq_chain = ",".join(["highpass=f=28"] + extra_eq)
    try:
        _run_ffmpeg(["-i", str(src_wav), "-af", eq_chain, "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(tmp_eq)])
        mp3_hr = 0.7 if ext != "wav" else 0.2
        tp_t = -1.2 - mp3_hr
        lin_lim = max(0.065, min(0.95, 10.0 ** (tp_t / 20.0)))
        stats = _measure_loudnorm_pass1(tmp_eq, target_lufs, tp_t, lra)
        if stats:
            ln = (
                f"loudnorm=I={target_lufs}:TP={tp_t:.1f}:LRA={lra}:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}:linear=true"
            )
        else:
            ln = f"loudnorm=I={target_lufs}:TP={tp_t:.1f}:LRA={lra}"
        _run_ffmpeg(
            [
                "-i",
                str(tmp_eq),
                "-af",
                f"{ln},alimiter=limit={lin_lim:.4f}:level=false:attack=3:release=50",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(tmp_ln),
            ]
        )
        if ext == "wav":
            tmp_ln.replace(out_path)
        else:
            convert_audio(tmp_ln, out_path, output_format=output_format, bitrate="192k")
    finally:
        tmp_eq.unlink(missing_ok=True)
        tmp_ln.unlink(missing_ok=True)
    return out_path


def evaluate_sfx_quality(audio_path: str | Path, target_lufs: float = -16.0) -> dict[str, Any]:
    """Score any Sound Effect (0-100) across stereo immersion, transient punch, spectral richness, and loudness."""
    qc = analyze_audio_qc(audio_path)
    st = _measure_stereo_metrics(audio_path)
    spec = qc["spectral_balance_pct"]
    lufs = float(qc["integrated_lufs"])
    tp = float(qc["true_peak_dbtp"])
    crest = float(qc["crest_factor_db"])
    corr = st["phase_correlation"]
    width = st["stereo_width_ratio"]

    issues: list[str] = []

    # 1. Stereo Immersion & Phase Safety (25 pts)
    if -0.10 <= corr <= 0.90 and width >= 0.14:
        stereo_pts = 25.0
    elif corr > 0.94 or width < 0.08:
        stereo_pts = 15.0
        issues.append("too_mono")
    elif corr < -0.15:
        stereo_pts = 14.0
        issues.append("phase_cancel")
    else:
        stereo_pts = 21.0

    # 2. Transient Punch & Dynamics (25 pts)
    if 8.0 <= crest <= 24.0:
        dyn_pts = 25.0
    elif crest < 8.0:
        dyn_pts = max(12.0, 25.0 - (8.0 - crest) * 2.5)
        issues.append("flat_dynamics")
    else:
        dyn_pts = 22.0

    # 3. Spectral Richness & Cleanliness (25 pts)
    spec_pts = 25.0
    if spec["boxy_mud_250_600hz"] > 56.0:
        spec_pts -= 6.0
        issues.append("muddy_sfx")
    if (spec["presence_2_5khz"] + spec["sibilance_5_9khz"]) < 1.2:
        spec_pts -= 5.0
        issues.append("muffled_highs")

    # 4. Loudness & True Peak Headroom (25 pts)
    lufs_err = abs(lufs - target_lufs)
    lufs_pts = max(0.0, 15.0 - max(0.0, lufs_err - 2.0) * 2.0)
    if lufs_err > 3.5:
        issues.append("lufs_off_target")
    tp_pts = 10.0 if tp <= -0.9 else max(0.0, 5.0 - (tp + 0.9) * 8.0)
    if tp > -0.8:
        issues.append("hot_true_peak")
    loud_pts = round(lufs_pts + tp_pts, 1)

    total = round(min(100.0, stereo_pts + dyn_pts + spec_pts + loud_pts), 1)
    return {
        "score": total,
        "breakdown": {
            "stereo_immersion_25": round(stereo_pts, 1),
            "transient_punch_25": round(dyn_pts, 1),
            "spectral_richness_25": round(spec_pts, 1),
            "loudness_headroom_25": loud_pts,
        },
        "stereo": st,
        "issues": issues,
        "qc": qc,
    }


def auto_tune_sfx_output(
    prompt: str,
    duration_seconds: float = 4.0,
    prompt_influence: float = 0.5,
    target_lufs: float = -16.0,
    target_score: float = 90.0,
    max_iterations: int = 3,
    output_format: str = "mp3",
    save_history: bool = True,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Autonomous Self-Tuning SFX Loop: generate -> stereo/spectral/loudness critic -> auto-tune -> best take."""
    from voice_guy.engines.sfx_engine import generate_sound_effect

    stereo_w = 1.24
    extra_eq: list[str] = []
    trace: list[dict[str, Any]] = []
    temp_files: list[Path] = []
    best: dict[str, Any] | None = None
    layers_used: list[str] = []
    engine_used = "voice-guy-sfx-cinema-dsp"

    try:
        for it in range(1, max(1, min(4, int(max_iterations))) + 1):
            uid = uuid.uuid4().hex[:8]
            raw_wav = settings.audio_dir / f"sfx_it{it}_{uid}.wav"
            cand_out = settings.audio_dir / f"sfx_mc_it{it}_{uid}.{normalize_output_format(output_format)[0]}"
            temp_files.extend([raw_wav, cand_out])

            meta = generate_sound_effect(
                prompt=prompt,
                out_wav=raw_wav,
                duration_seconds=duration_seconds,
                prompt_influence=prompt_influence,
                stereo_width=stereo_w,
            )
            layers_used = meta["layers"]
            engine_used = meta["engine"]

            _master_sfx_or_bgm(
                raw_wav,
                cand_out,
                target_lufs=target_lufs,
                lra=11.0,
                extra_eq=extra_eq,
                output_format=output_format,
            )
            ev = evaluate_sfx_quality(cand_out, target_lufs=target_lufs)

            actions: list[str] = []
            if ev["score"] < target_score and it < max_iterations:
                iss = set(ev["issues"])
                if "too_mono" in iss:
                    stereo_w = min(1.65, round(stereo_w + 0.24, 2))
                    extra_eq.append("extrastereo=m=1.45")
                    actions.append(f"widened stereo image -> {stereo_w}")
                if "phase_cancel" in iss:
                    stereo_w = max(0.85, round(stereo_w - 0.25, 2))
                    actions.append(f"tightened stereo phase -> {stereo_w}")
                if "muddy_sfx" in iss:
                    extra_eq.append("equalizer=f=340:t=q:w=1.2:g=-3.0")
                    actions.append("carved 340Hz mud (-3.0 dB)")
                if "muffled_highs" in iss:
                    extra_eq.append("equalizer=f=5200:t=q:w=1.0:g=2.8")
                    actions.append("lifted foley air 5.2kHz (+2.8 dB)")
                if "flat_dynamics" in iss:
                    extra_eq.append("acompressor=threshold=-16dB:ratio=1.6:attack=25:release=120")
                    actions.append("enhanced transient punch")

            trace.append(
                {
                    "iteration": it,
                    "score": ev["score"],
                    "issues": ev["issues"],
                    "lufs": ev["qc"]["integrated_lufs"],
                    "true_peak_dbtp": ev["qc"]["true_peak_dbtp"],
                    "stereo": ev["stereo"],
                    "next_tuning": actions,
                }
            )

            if best is None or ev["score"] > best["score"]:
                best = {"path": cand_out, "score": ev["score"], "eval": ev, "duration_sec": meta["duration_sec"]}

            if ev["score"] >= target_score:
                break

        assert best is not None
        ext, mime = normalize_output_format(output_format)
        final_path = Path(out_path) if out_path else (settings.audio_dir / f"sfx_tuned_{uuid.uuid4().hex[:10]}.{ext}")
        final_path.parent.mkdir(parents=True, exist_ok=True)
        Path(best["path"]).replace(final_path)
    finally:
        for tf in temp_files:
            if tf.exists():
                tf.unlink(missing_ok=True)

    hist = None
    if save_history:
        hist = db.add_history_item(
            item_type="sfx",
            title=f"SFX ({best['score']}/100): {prompt[:40]}",
            text=prompt,
            voice_id="sfx",
            voice_name=", ".join(layers_used),
            engine=f"{engine_used}+loop",
            audio_path=str(final_path),
            duration_sec=best["duration_sec"],
            output_format=ext,
            metadata={"layers": layers_used, "score": best["score"], "trace": trace},
        )

    return {
        "audio_path": str(final_path),
        "mime_type": mime,
        "output_format": ext,
        "engine": f"{engine_used}+loop",
        "layers": layers_used,
        "duration_sec": best["duration_sec"],
        "quality_score": best["score"],
        "iterations_run": len(trace),
        "tuning_trace": trace,
        "stereo": best["eval"]["stereo"],
        "qc": best["eval"]["qc"],
        "history_item_id": hist["history_item_id"] if hist else None,
    }


def evaluate_bgm_quality(audio_path: str | Path, vocal_pocket: bool = True, target_lufs: float = -16.0) -> dict[str, Any]:
    """Score any BGM track (0-100) across stereo warmth, vocal-pocket openness, dynamics, and broadcast spec."""
    qc = analyze_audio_qc(audio_path)
    st = _measure_stereo_metrics(audio_path)
    spec = qc["spectral_balance_pct"]
    lufs = float(qc["integrated_lufs"])
    tp = float(qc["true_peak_dbtp"])
    corr = st["phase_correlation"]
    width = st["stereo_width_ratio"]

    issues: list[str] = []

    # 1. Stereo Musical Stage & Phase Safety (25 pts)
    if 0.0 <= corr <= 0.92 and width >= 0.14:
        stereo_pts = 25.0
    elif width < 0.10 or corr > 0.95:
        stereo_pts = 16.0
        issues.append("narrow_stereo")
    else:
        stereo_pts = 20.0

    # 2. Vocal Pocket Openness & Spectral Balance (25 pts)
    spec_pts = 25.0
    if vocal_pocket and spec["presence_2_5khz"] > 12.0:
        spec_pts -= 8.0
        issues.append("crowded_vocal_pocket")
    if spec["sibilance_5_9khz"] > 10.0:
        spec_pts -= 5.0
        issues.append("harsh_highs")
    if spec["chest_warmth_80_250hz"] < 8.0:
        spec_pts -= 5.0
        issues.append("thin_bass")

    # 3. Musical Dynamics (25 pts)
    crest = float(qc["crest_factor_db"])
    dyn_pts = 25.0 if 6.5 <= crest <= 18.0 else 19.0

    # 4. Broadcast Loudness & Headroom (25 pts)
    lufs_err = abs(lufs - target_lufs)
    lufs_pts = max(0.0, 15.0 - max(0.0, lufs_err - 1.5) * 2.5)
    if lufs_err > 2.5:
        issues.append("lufs_off_target")
    tp_pts = 10.0 if tp <= -1.0 else max(0.0, 5.0 - (tp + 1.0) * 8.0)
    if tp > -0.9:
        issues.append("hot_true_peak")

    total = round(min(100.0, stereo_pts + spec_pts + dyn_pts + lufs_pts + tp_pts), 1)
    return {
        "score": total,
        "breakdown": {
            "stereo_stage_25": round(stereo_pts, 1),
            "vocal_pocket_balance_25": round(spec_pts, 1),
            "musical_dynamics_25": round(dyn_pts, 1),
            "loudness_headroom_25": round(lufs_pts + tp_pts, 1),
        },
        "stereo": st,
        "issues": issues,
        "qc": qc,
    }


def auto_tune_bgm_output(
    prompt: str = "warm lofi podcast background music",
    duration_seconds: float = 16.0,
    mood: str | None = None,
    vocal_pocket: bool = True,
    target_lufs: float = -16.0,
    target_score: float = 90.0,
    max_iterations: int = 3,
    output_format: str = "mp3",
    save_history: bool = True,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Autonomous Self-Tuning BGM Loop: compose -> vocal-pocket/stereo/loudness critic -> auto-tune -> best take."""
    from voice_guy.engines.bgm_engine import generate_bgm

    stereo_w = 1.25
    extra_eq: list[str] = ["equalizer=f=2200:t=q:w=1.0:g=-2.5"] if vocal_pocket else []
    trace: list[dict[str, Any]] = []
    temp_files: list[Path] = []
    best: dict[str, Any] | None = None
    last_meta: dict[str, Any] = {}

    try:
        for it in range(1, max(1, min(4, int(max_iterations))) + 1):
            uid = uuid.uuid4().hex[:8]
            raw_wav = settings.audio_dir / f"bgm_it{it}_{uid}.wav"
            cand_out = settings.audio_dir / f"bgm_mc_it{it}_{uid}.{normalize_output_format(output_format)[0]}"
            temp_files.extend([raw_wav, cand_out])

            meta = generate_bgm(
                prompt=prompt,
                duration_seconds=duration_seconds,
                mood=mood,
                vocal_pocket=vocal_pocket,
                output_format="wav",
                save_history=False,
                out_path=raw_wav,
                stereo_width=stereo_w,
            )
            last_meta = meta

            _master_sfx_or_bgm(
                raw_wav,
                cand_out,
                target_lufs=target_lufs,
                lra=8.0,
                extra_eq=extra_eq,
                output_format=output_format,
            )
            ev = evaluate_bgm_quality(cand_out, vocal_pocket=vocal_pocket, target_lufs=target_lufs)

            actions: list[str] = []
            if ev["score"] < target_score and it < max_iterations:
                iss = set(ev["issues"])
                if "narrow_stereo" in iss:
                    stereo_w = min(1.60, round(stereo_w + 0.22, 2))
                    extra_eq.append("extrastereo=m=1.35")
                    actions.append(f"widened musical stereo stage -> {stereo_w}")
                if "crowded_vocal_pocket" in iss:
                    extra_eq.append("equalizer=f=2400:t=q:w=1.0:g=-3.5")
                    actions.append("deepened 2.4kHz vocal pocket (-3.5 dB)")
                if "thin_bass" in iss:
                    extra_eq.append("equalizer=f=110:t=q:w=1.1:g=2.8")
                    actions.append("boosted warm musical bass 110Hz (+2.8 dB)")
                if "harsh_highs" in iss:
                    extra_eq.append("lowpass=f=6800")
                    actions.append("smoothed top-end highs")

            trace.append(
                {
                    "iteration": it,
                    "score": ev["score"],
                    "issues": ev["issues"],
                    "lufs": ev["qc"]["integrated_lufs"],
                    "true_peak_dbtp": ev["qc"]["true_peak_dbtp"],
                    "stereo": ev["stereo"],
                    "next_tuning": actions,
                }
            )

            if best is None or ev["score"] > best["score"]:
                best = {"path": cand_out, "score": ev["score"], "eval": ev, "duration_sec": meta["duration_sec"]}

            if ev["score"] >= target_score:
                break

        assert best is not None
        ext, mime = normalize_output_format(output_format)
        final_path = Path(out_path) if out_path else (settings.audio_dir / f"bgm_tuned_{uuid.uuid4().hex[:10]}.{ext}")
        final_path.parent.mkdir(parents=True, exist_ok=True)
        Path(best["path"]).replace(final_path)
    finally:
        for tf in temp_files:
            if tf.exists():
                tf.unlink(missing_ok=True)

    hist = None
    if save_history:
        hist = db.add_history_item(
            item_type="bgm",
            title=f"BGM ({best['score']}/100, {last_meta.get('mood_label', '')}): {prompt[:30]}",
            text=prompt,
            voice_id=last_meta.get("mood", "lofi_podcast"),
            voice_name=last_meta.get("mood_label", "Studio BGM"),
            engine=f"{last_meta.get('engine', 'voice-guy-bgm')}+loop",
            audio_path=str(final_path),
            duration_sec=best["duration_sec"],
            output_format=ext,
            metadata={"mood": last_meta.get("mood"), "bpm": last_meta.get("bpm"), "score": best["score"], "trace": trace},
        )

    return {
        "audio_path": str(final_path),
        "mime_type": mime,
        "output_format": ext,
        "mood": last_meta.get("mood", "lofi_podcast"),
        "mood_label": last_meta.get("mood_label", "Studio BGM"),
        "bpm": last_meta.get("bpm", 80),
        "duration_sec": best["duration_sec"],
        "vocal_pocket_carved": vocal_pocket,
        "engine": f"{last_meta.get('engine', 'voice-guy-bgm')}+loop",
        "quality_score": best["score"],
        "iterations_run": len(trace),
        "tuning_trace": trace,
        "stereo": best["eval"]["stereo"],
        "qc": best["eval"]["qc"],
        "history_item_id": hist["history_item_id"] if hist else None,
    }

