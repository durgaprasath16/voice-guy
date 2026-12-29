"""HEAVY STRESS-TEST PRODUCTION TASK FOR VOICE GUY:
"THE SOUND OF INDIA — One Voice, Every Language" (9-Stage Autonomous Cinema Production)

Exercises EVERY subsystem end-to-end under heavy real-world workload:
  1. Instant Voice Cloning (Indian narrator reference -> acoustic profile + consent & provenance)
  2. 6-Scene Multi-Speaker & Multi-Language Acting Render (English inline tags, Tamil, Cloned Hindi,
     Telugu, Kannada, and Cloned Dramatic+Excited English Climax)
  3. Multi-Event 44.1 kHz Stereo Cinema Soundscape Design (riser -> thunder+rain -> ocean+fire)
  4. Voice Isolator Stress Test (clean speech buried under noise -> spectral Wiener isolation + SNR check)
  5. Speech-to-Speech Voice Changer (convert narrator clip -> British Documentary Narrator)
  6. Unmastered Raw Mix + Senior Sound Engineer Frequency-Carved Multi-Track Cinema Mix & Mastering
  7. Before vs. After EBU R128 Broadcast QC Metering (LUFS, True Peak, LRA, SNR, Spectral Balance)
  8. Synchronized Multilingual .SRT Subtitles + Scribe Multi-Speaker Diarization Check
  9. Cross-Language Auto-Dubbing Bonus (English Climax -> Spanish Dub + Translated SRT)
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from voice_guy.audio_utils import (
    concat_wavs_with_pauses,
    convert_audio,
    get_media_info,
    mix_with_background,
)
from voice_guy.db import db
from voice_guy.engines.dubbing import run_dubbing_job_async
from voice_guy.engines.isolator import isolate_voice, speech_to_speech_async
from voice_guy.engines.mastering import analyze_audio_qc, mix_multitrack_pro
from voice_guy.engines.registry import synthesize_speech_async
from voice_guy.engines.sfx_engine import generate_sound_effect
from voice_guy.engines.stt_whisper import segments_to_srt, transcribe_media
from voice_guy.engines.voice_clone import analyze_voice_samples

SAMPLES_DIR = Path("/home/antigravity/voice-guy/samples")
WORK_DIR = Path("/home/antigravity/voice-guy/samples/_heavy_work")


async def run_heavy_production() -> dict[str, Any]:
    t_total = time.perf_counter()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    stages: list[dict[str, Any]] = []
    tracks: list[dict[str, Any]] = []

    # ---- STAGE 1: Instant Voice Cloning ----
    t0 = time.perf_counter()
    ref_res = await synthesize_speech_async(
        text="Good evening everyone. This is the master narrator voice reference for our cinema documentary production.",
        voice_id="en-IN-PrabhatNeural",
        output_format="wav",
        save_history=False,
    )
    ref_wav = WORK_DIR / "narrator_ref.wav"
    Path(ref_res["audio_path"]).replace(ref_wav)
    profile = analyze_voice_samples([ref_wav])
    cv = db.create_cloned_voice(
        name="Heavy Cinema Narrator Clone",
        description="Consented multilingual Indian narrator voice for Heavy Production",
        labels={"source": "heavy-production", "consent_confirmed": "true"},
        sample_paths=[str(ref_wav)],
        profile=profile,
        preview_path=str(ref_wav),
    )
    stages.append(
        {
            "stage": "Instant Voice Cloning",
            "detail": f"Cloned '{cv['name']}' (F0={profile['median_f0_hz']} Hz, {profile['gender_estimate']}, 24-band LTAS, provenance enabled)",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )

    # ---- STAGE 2: 6-Scene Multilingual + Inline Acting Dialogue Render ----
    t0 = time.perf_counter()
    scenes = [
        (
            "Narrator (EN Dramatic+Whisper)",
            "en-IN-NeerjaExpressiveNeural",
            "dramatic",
            "[dramatic] Across mountains, oceans, and a billion living stories... [/dramatic] [pause 0.5s] [whisper] listen closely. [/whisper]",
            450,
        ),
        (
            "Pallavi (Tamil Native)",
            "ta-IN-PallaviNeural",
            "cheerful",
            "வணக்கம்! ஒவ்வொரு மொழிக்கும் ஒரு தனி இசை உண்டு. தமிழ் அதன் உயிரும் உணர்வும்.",
            400,
        ),
        (
            "Cloned Narrator (Native Hindi)",
            cv["voice_id"],
            "storyteller",
            "नमस्ते भारत! अब आपकी अपनी आवाज़ हर भाषा और हर भावना में गूँज सकती है।",
            400,
        ),
        (
            "Mohan (Telugu Native)",
            "te-IN-MohanNeural",
            "storyteller",
            "నమస్కారం! కథ చెప్పే కళకు సరిహద్దులు లేవు. మన గొంతు ప్రపంచమంతా వినిపిస్తుంది.",
            350,
        ),
        (
            "Sapna (Kannada Native)",
            "kn-IN-SapnaNeural",
            "cheerful",
            "ನಮಸ್ಕಾರ! ಧ್ವನಿಯ ಭಾವನೆ ಮತ್ತು ಸ್ಪಷ್ಟತೆ ಒಟ್ಟಿಗೆ ಸೇರಿದಾಗ ಅದು ನಿಜವಾದ ಸಿನಿಮಾ ಆಗುತ್ತದೆ.",
            450,
        ),
        (
            "Cloned Narrator (EN Climax + Acting Tags)",
            cv["voice_id"],
            "dramatic",
            "[sighs] One open voice agent. Every native language. Zero limits. [pause 0.45s] [excited] Welcome to VOICE GUY! [/excited]",
            250,
        ),
    ]

    wav_items: list[tuple[Path, int]] = []
    climax_wav: Path | None = None
    for idx, (speaker, vid, expr, text, pause_ms) in enumerate(scenes):
        res = await synthesize_speech_async(
            text=text,
            voice_id=vid,
            output_format="wav",
            expression=expr,
            similarity_boost=0.80,
            style=0.75,
            save_history=False,
        )
        dst = WORK_DIR / f"scene_{idx+1}.wav"
        Path(res["audio_path"]).replace(dst)
        wav_items.append((dst, pause_ms))
        if idx == len(scenes) - 1:
            climax_wav = dst

    dialogue_wav = WORK_DIR / "all_scenes_dialogue.wav"
    _, timings = concat_wavs_with_pauses(wav_items, dialogue_wav, sample_rate=24000, normalize=True)
    dlg_info = get_media_info(dialogue_wav)
    stages.append(
        {
            "stage": "6-Scene Multilingual Acting Render",
            "detail": f"Synthesized 6 scenes across English, Tamil, Cloned Hindi, Telugu, Kannada & Cloned EN with inline acting cues ({round(dlg_info.duration, 2)}s dialogue track)",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )

    # Save synchronized SRT subtitles
    srt_segs = [
        {"start": st + 1.0, "end": en + 1.0, "speaker": sc[0], "text": sc[3]}
        for sc, (st, en) in zip(scenes, timings)
    ]
    srt_path = SAMPLES_DIR / "heavy_production.srt"
    srt_path.write_text(segments_to_srt(srt_segs), encoding="utf-8")

    # ---- STAGE 3: Multi-Event Stereo Cinema Soundscape Design (SFX) ----
    t0 = time.perf_counter()
    sfx_dur = min(22.0, max(12.0, dlg_info.duration * 0.6))
    sfx_wav = WORK_DIR / "cinema_soundscape.wav"
    sfx_meta = generate_sound_effect(
        "tension cinematic riser followed by rolling thunder with heavy rain then warm ocean waves and campfire crackle",
        sfx_wav,
        duration_seconds=sfx_dur,
        prompt_influence=0.65,
    )
    sfx_mp3 = SAMPLES_DIR / "heavy_sfx_bed.mp3"
    convert_audio(sfx_wav, sfx_mp3, output_format="mp3", bitrate="128k")
    tracks.append(
        {
            "title": "Custom Multi-Event Cinema Soundscape (SFX Bed)",
            "filename": sfx_mp3.name,
            "engine": sfx_meta["engine"],
            "duration_sec": sfx_meta["duration_sec"],
            "detail": f"Sequenced 44.1 kHz stereo layers: {', '.join(sfx_meta['layers'])}",
        }
    )
    stages.append(
        {
            "stage": "Multi-Event Stereo Sound Design",
            "detail": f"Generated {sfx_meta['duration_sec']}s 44.1 kHz stereo soundscape ({', '.join(sfx_meta['layers'])})",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )

    # ---- STAGE 4: Voice Isolator Noise Cleanup Stress Test ----
    t0 = time.perf_counter()
    climax_data, sr = sf.read(str(climax_wav), dtype="float32", always_2d=False)
    rng = np.random.default_rng(7)
    noisy_clip = np.clip(climax_data + rng.standard_normal(len(climax_data)).astype(np.float32) * 0.08, -0.98, 0.98)
    noisy_wav = WORK_DIR / "noisy_field.wav"
    sf.write(str(noisy_wav), noisy_clip, sr, subtype="PCM_16")
    noisy_qc = analyze_audio_qc(noisy_wav)
    iso_res = isolate_voice(noisy_wav, output_format="mp3", strength=0.90, title="Heavy Task: Isolated Field Vocal")
    iso_mp3 = SAMPLES_DIR / "heavy_isolated_vocal.mp3"
    shutil.copy2(iso_res["audio_path"], iso_mp3)
    iso_qc = analyze_audio_qc(iso_mp3)
    tracks.append(
        {
            "title": "Voice Isolator Stress Test (Noisy Field → Clean Vocal)",
            "filename": iso_mp3.name,
            "engine": iso_res["engine"],
            "duration_sec": iso_res["duration_sec"],
            "detail": f"SNR improved {noisy_qc['snr_db']} dB → {iso_qc['snr_db']} dB via spectral Wiener denoising",
        }
    )
    stages.append(
        {
            "stage": "Voice Isolator Cleanup",
            "detail": f"Cleaned noisy recording: SNR {noisy_qc['snr_db']} dB → {iso_qc['snr_db']} dB ({iso_res['engine']})",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )

    # ---- STAGE 5: Speech-to-Speech Voice Changer ----
    t0 = time.perf_counter()
    s2s_res = await speech_to_speech_async(
        src_audio=ref_wav,
        target_voice_id="en-GB-RyanNeural",
        output_format="mp3",
        expression="dramatic",
    )
    s2s_mp3 = SAMPLES_DIR / "heavy_s2s_british.mp3"
    shutil.copy2(s2s_res["audio_path"], s2s_mp3)
    tracks.append(
        {
            "title": "Speech-to-Speech Voice Changer (Indian → British Dramatic)",
            "filename": s2s_mp3.name,
            "engine": s2s_res["engine"],
            "duration_sec": s2s_res["duration_sec"],
            "detail": "Converted reference narration into dramatic British documentary narrator preserving timing",
        }
    )
    stages.append(
        {
            "stage": "Speech-to-Speech Conversion",
            "detail": f"Converted narrator clip → British Dramatic ({s2s_res['duration_sec']}s)",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )

    # ---- STAGE 6 & 7: Raw Mix vs. Sound Engineer Frequency-Carved Cinema Master + EBU R128 QC ----
    t0 = time.perf_counter()
    raw_mix_wav = WORK_DIR / "raw_unmastered.wav"
    mix_with_background(dialogue_wav, sfx_wav, raw_mix_wav, bg_volume=0.35, duck=False)
    raw_mp3 = SAMPLES_DIR / "heavy_production_raw.mp3"
    convert_audio(raw_mix_wav, raw_mp3, output_format="mp3", bitrate="128k")
    before_qc = analyze_audio_qc(raw_mp3)

    master_mp3 = SAMPLES_DIR / "heavy_production_master.mp3"
    master_res = mix_multitrack_pro(
        voice_path=dialogue_wav,
        bed_path=sfx_wav,
        out_path=master_mp3,
        bed_volume=0.32,
        lead_in_sec=1.0,
        outro_tail_sec=1.8,
        preset="cinema_trailer",
    )
    after_qc = master_res["after_qc"]
    tracks.insert(
        0,
        {
            "title": "Unmastered Raw Mix (A/B Comparison — Before Sound Engineer)",
            "filename": raw_mp3.name,
            "engine": "raw-unmastered",
            "duration_sec": before_qc["duration_sec"],
            "detail": f"Raw sum: {before_qc['integrated_lufs']} LUFS, True Peak {before_qc['true_peak_dbtp']} dBTP, SNR {before_qc['snr_db']} dB",
        },
    )
    stages.append(
        {
            "stage": "Sound Engineer Multi-Track Mix & Cinema Mastering",
            "detail": (
                f"Carved 2.2 kHz vocal pocket + sidechain ducking + cinema_trailer chain: "
                f"{before_qc['integrated_lufs']} → {after_qc['integrated_lufs']} LUFS, "
                f"True Peak {before_qc['true_peak_dbtp']} → {after_qc['true_peak_dbtp']} dBTP"
            ),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )

    # ---- STAGE 8: Scribe STT Multi-Speaker Diarization Verification ----
    t0 = time.perf_counter()
    diar_stt = transcribe_media(dialogue_wav, language=None, model_size="tiny", word_timestamps=False, diarize=True)
    stages.append(
        {
            "stage": "Scribe STT + Multi-Speaker Diarization & SRT",
            "detail": f"Verified {len(diar_stt['segments'])} spoken segments across {diar_stt['speakers_detected']} acoustic speaker clusters; exported synced heavy_production.srt",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )

    # ---- STAGE 9: Cross-Language Auto-Dubbing Bonus (EN Climax -> Spanish Dub) ----
    t0 = time.perf_counter()
    dub_job = db.create_dubbing_job(
        name="Heavy Climax EN->ES",
        source_path=str(climax_wav),
        is_video=False,
        source_lang="en",
        target_lang="es",
        clone_voice=True,
    )
    dub_done = await run_dubbing_job_async(dub_job["dubbing_id"])
    dub_mp3 = SAMPLES_DIR / "heavy_dubbed_spanish.mp3"
    shutil.copy2(dub_done["output_path"], dub_mp3)
    dub_info = get_media_info(dub_mp3)
    tracks.append(
        {
            "title": "Auto-Dubbing Bonus (Cloned English Climax → Spanish)",
            "filename": dub_mp3.name,
            "engine": "voice-guy-dubbing (stem-separated + voice-profiled)",
            "duration_sec": round(dub_info.duration, 2),
            "detail": " ".join(s.get("text", "") for s in dub_done.get("transcript", []))[:160],
        }
    )
    stages.append(
        {
            "stage": "Cross-Language Auto-Dubbing (EN → ES)",
            "detail": f"Stem-separated + voice-profiled Spanish dub ({round(dub_info.duration, 2)}s)",
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )

    # Cleanup temp work directory
    shutil.rmtree(WORK_DIR, ignore_errors=True)

    report = {
        "production_title": "THE SOUND OF INDIA — One Voice, Every Language",
        "total_elapsed_sec": round(time.perf_counter() - t_total, 2),
        "master_file": str(master_mp3),
        "raw_file": str(raw_mp3),
        "srt_file": str(srt_path),
        "before_master_qc": before_qc,
        "after_master_qc": after_qc,
        "pipeline_stages": stages,
        "tracks": tracks,
    }
    (SAMPLES_DIR / "heavy_production_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(
        {
            "title": report["production_title"],
            "total_elapsed_sec": report["total_elapsed_sec"],
            "master_duration_sec": after_qc["duration_sec"],
            "before_lufs": before_qc["integrated_lufs"],
            "after_lufs": after_qc["integrated_lufs"],
            "before_true_peak": before_qc["true_peak_dbtp"],
            "after_true_peak": after_qc["true_peak_dbtp"],
            "after_snr_db": after_qc["snr_db"],
            "broadcast_compliant": after_qc["broadcast_compliant"],
            "stages_completed": len(stages),
            "tracks_produced": len(tracks) + 1,
        },
        indent=2,
    ))
    return report


if __name__ == "__main__":
    asyncio.run(run_heavy_production())
