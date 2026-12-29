"""Masterclass Native Tamil & Chennai Tanglish Pongal Podcast Producer.

Demonstrates VOICE GUY's upgraded Native Tamil & Tanglish Phonetic Engine (tamil_phonetics.py)
paired with Vikram's Masterclass Forensic Signal-Adaptive Mastering (Neumann U87 + Neve 1073 +
LA-2A/1176 serial compression + 2-pass linear EBU R128 loudnorm).

Zero `atempo` distortion (100% pure 1.000x mora-timed Tamil articulation), zero hyphen crashes,
authentic spoken Tamil & Chennai Tanglish phrasing, and full Before vs. After forensic telemetry.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from voice_guy.audio_utils import convert_audio, extract_audio_wav, get_media_info
from voice_guy.engines.mastering import (
    analyze_audio_qc,
    master_audio_masterclass,
    mix_multitrack_pro,
)
from voice_guy.engines.registry import synthesize_speech_async
from voice_guy.engines.stt_whisper import segments_to_srt
from voice_guy.engines.tamil_phonetics import (
    normalize_tamil_for_tts,
    normalize_tanglish_for_native_tts,
)

# Reuse festive chime & warm Carnatic dawn ambience generators
from generate_pongal_podcast import _make_chapter_chime, _make_festive_dawn_bed

SAMPLES_DIR = Path("/home/antigravity/voice-guy/samples")
WORK_DIR = SAMPLES_DIR / "_tamil_mc_work"

# Pure Native Tamil script — carefully phrased with natural breath pauses and authentic Sandhi
TAMIL_NATIVE_TURNS: list[tuple[str, str, str, float, str, int]] = [
    (
        "Venba (Tamil Native)",
        "ta-SG-VenbaNeural",
        "cheerful",
        0.55,
        "வணக்கம்! அனைவருக்கும் இனிய தைப் பொங்கல் நல்வாழ்த்துகள்! இன்று, தமிழர்களின் அறுவடைத் திருநாளான பொங்கலின் சிறப்பைப் பேசலாம்.",
        260,
    ),
    (
        "Anbu (Tamil Native)",
        "ta-SG-AnbuNeural",
        "storyteller",
        0.55,
        "ஆமாம்! போகிப் பண்டிகையில் புதிய தொடக்கம். தை முதல் நாளில், சூரிய பகவானுக்கும் உழவர்களுக்கும் மனமார நன்றி சொல்கிறோம்.",
        260,
    ),
    (
        "Venba (Tamil Native)",
        "ta-SG-VenbaNeural",
        "excited",
        0.55,
        "புதிய மண் பானையில் பாலும், பச்சரிசியும், வெல்லமும் பொங்கி வரும்போது, குடும்பமே சேர்ந்து, பொங்கலோ, பொங்கல், என்று ஆர்ப்பரிப்பது எத்தனை அழகு!",
        260,
    ),
    (
        "Anbu (Tamil Native)",
        "ta-SG-AnbuNeural",
        "cheerful",
        0.55,
        "மாட்டுப் பொங்கல், காணும் பொங்கல், இனிப்புக் கரும்பு, வண்ணக் கோலம் என, எல்லோர் இல்லத்திலும் மகிழ்ச்சி பொங்கட்டும்! இனிய பொங்கல் வாழ்த்துகள்!",
        180,
    ),
]

# Tamil Nadu (ta-IN) alternate pure native cast for direct comparison
TAMIL_IN_TURNS: list[tuple[str, str, str, float, str, int]] = [
    (
        "Pallavi (Tamil Nadu)",
        "ta-IN-PallaviNeural",
        "cheerful",
        0.55,
        TAMIL_NATIVE_TURNS[0][4],
        260,
    ),
    (
        "Valluvar (Tamil Nadu)",
        "ta-IN-ValluvarNeural",
        "storyteller",
        0.55,
        TAMIL_NATIVE_TURNS[1][4],
        260,
    ),
    (
        "Pallavi (Tamil Nadu)",
        "ta-IN-PallaviNeural",
        "excited",
        0.55,
        TAMIL_NATIVE_TURNS[2][4],
        260,
    ),
    (
        "Valluvar (Tamil Nadu)",
        "ta-IN-ValluvarNeural",
        "cheerful",
        0.55,
        TAMIL_NATIVE_TURNS[3][4],
        180,
    ),
]

# Authentic Chennai Tanglish script — auto-normalized by tamil_phonetics.py for zero-glitch native flow!
TANGLISH_NATIVE_TURNS: list[tuple[str, str, str, float, str, int]] = [
    (
        "RJ Pallavi (Tanglish)",
        "ta-IN-PallaviNeural",
        "cheerful",
        0.60,
        "வணக்கம் மக்களே! Welcome to our Pongal special podcast! இன்னைக்கு காலைல எழுந்ததும், அந்த festival vibe உண்மையிலேயே next level!",
        240,
    ),
    (
        "RJ Valluvar (Tanglish)",
        "ta-IN-ValluvarNeural",
        "excited",
        0.60,
        "ஆமாங்க, totally! வாசல்ல colorful கோலம், fresh கரும்பு, அப்புறம் மண் பானையில சர்க்கரைப் பொங்கல் பொங்கும்போது, பொங்கலோ, பொங்கல்!",
        240,
    ),
    (
        "RJ Pallavi (Tanglish)",
        "ta-IN-PallaviNeural",
        "storyteller",
        0.55,
        "Bhogi-ல ஆரம்பிச்சு, Thai Pongal, Mattu Pongal, Kaanum Pongal வரைக்கும், இது farmers-க்கும் nature-க்கும் நன்றி சொல்ற, pure gratitude festival!",
        240,
    ),
    (
        "RJ Valluvar (Tanglish)",
        "ta-IN-ValluvarNeural",
        "cheerful",
        0.60,
        "Correct-ஆ சொன்னீங்க! Hot சர்க்கரைப் பொங்கல், family time, non-stop happiness! எல்லாருக்கும் super joyful Happy Pongal!",
        180,
    ),
]


async def _render_dialogue_pure(
    turns: list[tuple[str, str, str, float, str, int]],
    tag: str,
    language: str,
) -> tuple[Path, list[dict[str, Any]], float]:
    """Render 2-host dialogue at 100% pure 1.000x natural speed (ZERO atempo distortion!)."""
    out_dir = WORK_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 24000
    pieces: list[np.ndarray] = []
    timings: list[dict[str, Any]] = []
    cursor = 0.0

    for idx, (speaker, voice_id, expr, style, text, pause_ms) in enumerate(turns):
        res = await synthesize_speech_async(
            text=text,
            voice_id=voice_id,
            output_format="wav",
            expression=expr,
            style=style,
            language=language,
            save_history=False,
        )
        raw_w = out_dir / f"turn_{idx+1}.wav"
        Path(res["audio_path"]).replace(raw_w)

        w24 = out_dir / f"turn_{idx+1}.24k.wav"
        extract_audio_wav(raw_w, w24, sample_rate=sr, mono=True)
        seg, _ = sf.read(str(w24), dtype="float32", always_2d=False)
        w24.unlink(missing_ok=True)
        if seg.ndim > 1:
            seg = seg.mean(axis=1)

        # Gentle silence trim preserving organic breath onset/release
        nz = np.where(np.abs(seg) > 0.004)[0]
        if len(nz) > 0:
            s0 = max(0, int(nz[0]) - int(0.045 * sr))
            s1 = min(len(seg), int(nz[-1]) + int(0.060 * sr))
            seg = seg[s0:s1]

        # Match RMS naturally between Male & Female co-hosts
        rms = float(np.sqrt(np.mean(seg * seg)) + 1e-8)
        seg = np.clip(seg * min(2.4, 0.145 / rms), -0.94, 0.94).astype(np.float32)

        # Subtle 6ms cosine edge fade (zero click)
        fade = min(int(0.006 * sr), len(seg) // 4)
        if fade > 2:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            seg[:fade] *= ramp
            seg[-fade:] *= ramp[::-1]

        dur = len(seg) / sr
        normalized_spoken = (
            normalize_tanglish_for_native_tts(text)
            if language == "tanglish"
            else normalize_tamil_for_tts(text)
        )
        timings.append(
            {
                "speaker": speaker,
                "voice_id": voice_id,
                "expression": expr,
                "display_text": text,
                "phonetic_text": normalized_spoken,
                "start": round(cursor, 2),
                "end": round(cursor + dur, 2),
                "duration_sec": round(dur, 2),
            }
        )
        pieces.append(seg)
        cursor += dur
        if idx < len(turns) - 1 and pause_ms > 0:
            pieces.append(np.zeros(int(round(pause_ms / 1000.0 * sr)), dtype=np.float32))
            cursor += pause_ms / 1000.0

    dst_wav = out_dir / f"{tag}_pure.wav"
    sf.write(str(dst_wav), np.concatenate(pieces), sr, subtype="PCM_16")
    return dst_wav, timings, round(cursor, 2)


async def run_tamil_tanglish_masterclass() -> dict[str, Any]:
    t0 = time.perf_counter()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Rendering Pure Native Tamil (Smooth SG Cast) at 1.000x natural mora timing...", flush=True)
    ta_sg_wav, ta_sg_turns, ta_sg_dur = await _render_dialogue_pure(TAMIL_NATIVE_TURNS, "tamil_sg", "ta")

    print("2/4 Rendering Pure Native Tamil (Tamil Nadu IN Cast) at 1.000x natural mora timing...", flush=True)
    ta_in_wav, ta_in_turns, ta_in_dur = await _render_dialogue_pure(TAMIL_IN_TURNS, "tamil_in", "ta")

    print("3/4 Rendering Native Chennai Tanglish (Phonetic Engine, zero hyphen glitches) at 1.000x...", flush=True)
    tanglish_wav, tanglish_turns, tanglish_dur = await _render_dialogue_pure(
        TANGLISH_NATIVE_TURNS, "tanglish_native", "tanglish"
    )

    # Save unmastered Tamil raw clip for honest Before vs After listening
    ta_raw_mp3 = SAMPLES_DIR / "pongal_tamil_raw_before.mp3"
    convert_audio(ta_in_wav, ta_raw_mp3, output_format="mp3", bitrate="192k")

    # Master Track A: Pure Native Tamil (Tamil Nadu Cast) via Masterclass Forensic Mastering
    print("4/4 Running Vikram Masterclass Forensic Adaptive Mastering (Neumann U87 + Neve 1073 + 2-Pass EBU R128)...", flush=True)
    ta_in_mc = master_audio_masterclass(
        ta_in_wav,
        target_lufs=-16.0,
        true_peak=-1.2,
        lra=7.0,
        language_hint="tamil",
        studio_depth=True,
        output_format="mp3",
        save_history=False,
    )
    ta_in_master_mp3 = SAMPLES_DIR / "pongal_tamil_masterclass.mp3"
    Path(ta_in_mc["audio_path"]).replace(ta_in_master_mp3)

    # Master Track B: Pure Native Tamil (Smooth Venba + Anbu Cast)
    ta_sg_mc = master_audio_masterclass(
        ta_sg_wav,
        target_lufs=-16.0,
        true_peak=-1.2,
        lra=7.0,
        language_hint="tamil",
        studio_depth=True,
        output_format="mp3",
        save_history=False,
    )
    ta_sg_master_mp3 = SAMPLES_DIR / "pongal_tamil_smooth_masterclass.mp3"
    Path(ta_sg_mc["audio_path"]).replace(ta_sg_master_mp3)

    # Master Track C: Authentic Chennai Tanglish (Masterclass Forensic Studio Master)
    tanglish_mc = master_audio_masterclass(
        tanglish_wav,
        target_lufs=-16.0,
        true_peak=-1.2,
        lra=7.0,
        language_hint="tanglish",
        studio_depth=True,
        output_format="mp3",
        save_history=False,
    )
    tanglish_master_mp3 = SAMPLES_DIR / "pongal_tanglish_masterclass.mp3"
    Path(tanglish_mc["audio_path"]).replace(tanglish_master_mp3)

    # Master Track D: Combined Single-Track Tamil + Tanglish Podcast with Festive Chime & Carnatic Dawn Bed
    sr = 24000
    chime_wav = WORK_DIR / "chime.wav"
    _make_chapter_chime(chime_wav, sr=sr, duration_sec=0.72)
    chime_sig, _ = sf.read(str(chime_wav), dtype="float32", always_2d=False)
    ta_sig, _ = sf.read(str(ta_in_wav), dtype="float32", always_2d=False)
    tg_sig, _ = sf.read(str(tanglish_wav), dtype="float32", always_2d=False)
    gap = np.zeros(int(0.24 * sr), dtype=np.float32)

    combined_wav = WORK_DIR / "tamil_plus_tanglish_dialogue.wav"
    sf.write(str(combined_wav), np.concatenate([ta_sig, gap, chime_sig, gap, tg_sig]), sr, subtype="PCM_16")
    comb_dur = float(get_media_info(combined_wav).duration)

    bed_wav = WORK_DIR / "dawn_bed.wav"
    _make_festive_dawn_bed(bed_wav, duration_sec=comb_dur + 4.0, sr=44100)

    lead_in = 0.8
    combined_master_mp3 = SAMPLES_DIR / "pongal_tamil_tanglish_single_master.mp3"
    comb_mc = mix_multitrack_pro(
        voice_path=combined_wav,
        bed_path=bed_wav,
        out_path=combined_master_mp3,
        bed_volume=0.14,
        lead_in_sec=lead_in,
        outro_tail_sec=2.0,
        preset="tamil_studio_master",
    )

    # Synced SRT for the combined Tamil + Tanglish Masterclass single track
    ta_offset = lead_in
    tg_offset = round(lead_in + (len(ta_sig) + len(gap) * 2 + len(chime_sig)) / sr, 2)
    srt_segs: list[dict[str, Any]] = []
    for tr in ta_in_turns:
        srt_segs.append(
            {
                "start": round(ta_offset + tr["start"], 2),
                "end": round(ta_offset + tr["end"], 2),
                "speaker": f"[Tamil] {tr['speaker']}",
                "text": tr["display_text"],
            }
        )
    for tr in tanglish_turns:
        srt_segs.append(
            {
                "start": round(tg_offset + tr["start"], 2),
                "end": round(tg_offset + tr["end"], 2),
                "speaker": f"[Tanglish] {tr['speaker']}",
                "text": tr["display_text"],
            }
        )
    srt_path = SAMPLES_DIR / "pongal_tamil_tanglish_masterclass.srt"
    srt_path.write_text(segments_to_srt(srt_segs), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "title": "VOICE GUY Masterclass — Native Tamil & Chennai Tanglish Pongal Special",
        "subtitle": "Zero-Distortion 1.000x Mora-Timed Tamil + Phonetic Chennai Tanglish + Vikram Masterclass Forensic 2-Pass EBU R128 Mastering",
        "elapsed_sec": elapsed,
        "combined_track": {
            "filename": combined_master_mp3.name,
            "srt_filename": srt_path.name,
            "duration_sec": comb_mc["duration_sec"],
            "tamil_start_sec": ta_offset,
            "tanglish_start_sec": tg_offset,
            "before_qc": comb_mc["before_qc"],
            "after_qc": comb_mc["after_qc"],
            "engineer_decisions": comb_mc.get("engineer_decisions", {}),
        },
        "tracks": [
            {
                "id": "tamil_tn",
                "title": "Pure Native Tamil — Tamil Nadu Cast (Pallavi + Valluvar, Masterclass)",
                "filename": ta_in_master_mp3.name,
                "duration_sec": ta_in_mc["duration_sec"],
                "voices": ["ta-IN-PallaviNeural", "ta-IN-ValluvarNeural"],
                "before_qc": ta_in_mc["before_qc"],
                "after_qc": ta_in_mc["after_qc"],
                "engineer_decisions": ta_in_mc["engineer_decisions"],
                "turns": ta_in_turns,
            },
            {
                "id": "tanglish_chennai",
                "title": "Authentic Chennai Tanglish — Native Phonetic Engine (Masterclass)",
                "filename": tanglish_master_mp3.name,
                "duration_sec": tanglish_mc["duration_sec"],
                "voices": ["ta-IN-PallaviNeural", "ta-IN-ValluvarNeural"],
                "before_qc": tanglish_mc["before_qc"],
                "after_qc": tanglish_mc["after_qc"],
                "engineer_decisions": tanglish_mc["engineer_decisions"],
                "turns": tanglish_turns,
            },
            {
                "id": "tamil_sg",
                "title": "Pure Native Tamil — Warm Broadcast Cast (Venba + Anbu, Masterclass)",
                "filename": ta_sg_master_mp3.name,
                "duration_sec": ta_sg_mc["duration_sec"],
                "voices": ["ta-SG-VenbaNeural", "ta-SG-AnbuNeural"],
                "before_qc": ta_sg_mc["before_qc"],
                "after_qc": ta_sg_mc["after_qc"],
                "engineer_decisions": ta_sg_mc["engineer_decisions"],
                "turns": ta_sg_turns,
            },
            {
                "id": "tamil_raw_before",
                "title": "A/B Reference — Raw Unmastered Tamil (Before Masterclass EQ/Mastering)",
                "filename": ta_raw_mp3.name,
                "duration_sec": ta_in_dur,
                "voices": ["ta-IN-PallaviNeural", "ta-IN-ValluvarNeural"],
                "before_qc": ta_in_mc["before_qc"],
                "after_qc": ta_in_mc["before_qc"],
                "engineer_decisions": {},
                "turns": [],
            },
        ],
    }

    report_path = SAMPLES_DIR / "tamil_tanglish_masterclass_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== MASTERCLASS TAMIL & TANGLISH PRODUCTION COMPLETE ===", flush=True)
    for tr in report["tracks"][:3]:
        b = tr["before_qc"]
        a = tr["after_qc"]
        d = tr["engineer_decisions"]
        print(
            f"  {tr['id']:<18} dur={tr['duration_sec']:>5.2f}s | LUFS {b['integrated_lufs']} -> {a['integrated_lufs']} | "
            f"TP {a['true_peak_dbtp']} dBTP | Mud {b['spectral_balance_pct']['boxy_mud_250_600hz']}% -> {a['spectral_balance_pct']['boxy_mud_250_600hz']}% | "
            f"Pres {b['spectral_balance_pct']['presence_2_5khz']}% -> {a['spectral_balance_pct']['presence_2_5khz']}% | "
            f"HPF={d.get('hpf_hz')}Hz MudCut={d.get('mud_carve_325hz_db')}dB PresLift={d.get('presence_lift_hz_db')}",
            flush=True,
        )
    cb = report["combined_track"]
    print(
        f"  COMBINED SINGLE    dur={cb['duration_sec']:>5.2f}s | LUFS {cb['after_qc']['integrated_lufs']} | "
        f"TP {cb['after_qc']['true_peak_dbtp']} dBTP | Tamil@{cb['tamil_start_sec']}s Tanglish@{cb['tanglish_start_sec']}s | Broadcast={cb['after_qc']['broadcast_compliant']}",
        flush=True,
    )
    print(f"Total elapsed: {elapsed}s", flush=True)
    return report


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    asyncio.run(run_tamil_tanglish_masterclass())
