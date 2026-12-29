"""End-to-end Auto-Dubbing pipeline for audio & video files in VOICE GUY."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from deep_translator import GoogleTranslator

from voice_guy.audio_utils import (
    convert_audio,
    extract_audio_wav,
    fit_audio_to_duration,
    get_media_info,
    normalize_loudness,
    remux_video_with_audio,
)
from voice_guy.config import settings
from voice_guy.db import db
from voice_guy.engines.registry import synthesize_speech_async
from voice_guy.engines.stt_whisper import segments_to_srt, transcribe_media
from voice_guy.engines.tts_edge import pick_voice_for_language
from voice_guy.engines.voice_clone import analyze_voice_samples

SUPPORTED_DUB_LANGUAGES: list[dict[str, str]] = [
    {"code": "en", "name": "English"},
    {"code": "hi", "name": "Hindi (हिन्दी)"},
    {"code": "ta", "name": "Tamil (தமிழ்)"},
    {"code": "te", "name": "Telugu (తెలుగు)"},
    {"code": "kn", "name": "Kannada (ಕನ್ನಡ)"},
    {"code": "ml", "name": "Malayalam (മലയാളം)"},
    {"code": "mr", "name": "Marathi (मराठी)"},
    {"code": "bn", "name": "Bengali (বাংলা)"},
    {"code": "gu", "name": "Gujarati (ગુજરાતી)"},
    {"code": "ur", "name": "Urdu (اردو)"},
    {"code": "es", "name": "Spanish"},
    {"code": "fr", "name": "French"},
    {"code": "de", "name": "German"},
    {"code": "ja", "name": "Japanese"},
    {"code": "ko", "name": "Korean"},
    {"code": "zh-CN", "name": "Chinese (Simplified)"},
    {"code": "pt", "name": "Portuguese"},
    {"code": "it", "name": "Italian"},
    {"code": "ar", "name": "Arabic"},
    {"code": "ru", "name": "Russian"},
    {"code": "nl", "name": "Dutch"},
    {"code": "tr", "name": "Turkish"},
    {"code": "pl", "name": "Polish"},
    {"code": "id", "name": "Indonesian"},
    {"code": "vi", "name": "Vietnamese"},
    {"code": "th", "name": "Thai"},
]


def _translate_text(text: str, source_lang: str, target_lang: str) -> str:
    clean = text.strip()
    if not clean:
        return ""
    src = "auto" if not source_lang or source_lang == "auto" else source_lang.split("-")[0]
    tgt = target_lang if target_lang in ("zh-CN", "zh-TW") else target_lang.split("-")[0]
    if src == tgt:
        return clean
    try:
        translated = GoogleTranslator(source=src, target=tgt).translate(clean)
        return (translated or clean).strip()
    except Exception:
        return clean


async def run_dubbing_job_async(dubbing_id: str) -> dict[str, Any]:
    """Execute the full dubbing pipeline and persist status, transcript, SRT, and dubbed media."""
    job = db.get_dubbing_job(dubbing_id)
    if not job:
        raise ValueError(f"Dubbing job not found: {dubbing_id}")

    src_path = Path(job["source_path"])
    work_dir = settings.dubbing_dir / dubbing_id
    work_dir.mkdir(parents=True, exist_ok=True)
    sr = 24000

    try:
        db.update_dubbing_job(dubbing_id, status="processing", progress=0.1, stage="Extracting & separating vocal/ambient stems")
        info = get_media_info(src_path)
        orig_wav = work_dir / "original_24k.wav"
        extract_audio_wav(src_path, orig_wav, sample_rate=sr, mono=True)

        from voice_guy.engines.isolator import separate_vocals_and_bed

        sep = await asyncio.to_thread(separate_vocals_and_bed, orig_wav, work_dir / "stems", sr, 0.8)
        clean_vocals_wav = Path(sep["vocals_path"])
        bg_bed_wav = Path(sep["background_path"])

        db.update_dubbing_job(dubbing_id, progress=0.28, stage="Transcribing clean vocals with Faster-Whisper")
        stt = await asyncio.to_thread(
            transcribe_media,
            clean_vocals_wav,
            None if job["source_lang"] == "auto" else job["source_lang"],
            "tiny",
            False,
        )
        detected_lang = stt.get("language_code") or job["source_lang"] or "en"
        segments = stt.get("segments") or []
        if not segments:
            raise RuntimeError("No speech segments were detected in the uploaded media.")

        # Determine dubbing voice (user selected, cloned from original speaker, or native language default)
        chosen_voice = job.get("voice_id") or ""
        temp_clone_id: str | None = None
        if not chosen_voice:
            if job.get("clone_voice"):
                db.update_dubbing_job(dubbing_id, progress=0.40, stage="Profiling original speaker voice")
                profile = await asyncio.to_thread(analyze_voice_samples, [clean_vocals_wav], sr)
                cv = db.create_cloned_voice(
                    name=f"Dub Speaker ({job['name'][:20]})",
                    description="Auto-extracted speaker profile for dubbing",
                    labels={"source": "auto-dubbing", "language": job["target_lang"]},
                    sample_paths=[str(clean_vocals_wav)],
                    profile=profile,
                )
                chosen_voice = cv["voice_id"]
                temp_clone_id = cv["voice_id"]
            else:
                profile = await asyncio.to_thread(analyze_voice_samples, [clean_vocals_wav], sr)
                chosen_voice = pick_voice_for_language(
                    job["target_lang"], profile.get("gender_estimate", "Male")
                )

        db.update_dubbing_job(
            dubbing_id,
            source_lang=detected_lang,
            progress=0.48,
            stage=f"Translating {len(segments)} segments to {job['target_lang']}",
        )

        translated_segments: list[dict[str, Any]] = []
        for idx, seg in enumerate(segments):
            orig_txt = seg["text"]
            tr_txt = await asyncio.to_thread(
                _translate_text, orig_txt, detected_lang, job["target_lang"]
            )
            translated_segments.append(
                {
                    "id": idx + 1,
                    "start": float(seg["start"]),
                    "end": float(seg["end"]),
                    "original_text": orig_txt,
                    "text": tr_txt,
                }
            )

        bed_audio, _ = sf.read(str(bg_bed_wav), dtype="float32", always_2d=False)
        if bed_audio.ndim > 1:
            bed_audio = bed_audio.mean(axis=1)
        total_samples = max(len(bed_audio), int((translated_segments[-1]["end"] + 1.0) * sr))
        dub_track = np.zeros(total_samples, dtype=np.float32)

        for idx, seg in enumerate(translated_segments):
            frac = 0.52 + 0.34 * ((idx + 1) / max(1, len(translated_segments)))
            db.update_dubbing_job(
                dubbing_id,
                progress=round(frac, 2),
                stage=f"Synthesizing & aligning segment {idx + 1}/{len(translated_segments)}",
            )
            if not seg["text"].strip():
                continue

            res = await synthesize_speech_async(
                text=seg["text"],
                voice_id=chosen_voice,
                output_format="wav",
                language=job["target_lang"],
                save_history=False,
            )
            seg_wav = Path(res["audio_path"])
            fitted_wav = work_dir / f"seg_{idx:04d}.wav"
            slot_dur = max(0.35, seg["end"] - seg["start"])
            fit_audio_to_duration(seg_wav, fitted_wav, target_duration=slot_dur, sample_rate=sr)
            seg_wav.unlink(missing_ok=True)

            seg_data, _ = sf.read(str(fitted_wav), dtype="float32", always_2d=False)
            if seg_data.ndim > 1:
                seg_data = seg_data.mean(axis=1)

            start_sample = int(seg["start"] * sr)
            end_sample = start_sample + len(seg_data)
            if end_sample > len(dub_track):
                dub_track = np.pad(dub_track, (0, end_sample - len(dub_track)))
            dub_track[start_sample:end_sample] += seg_data

        db.update_dubbing_job(dubbing_id, progress=0.90, stage="Mixing separated background bed & mastering")
        padded_bed = np.zeros_like(dub_track)
        padded_bed[: len(bed_audio)] = bed_audio
        mixed = dub_track + padded_bed * 0.45
        peak = float(np.max(np.abs(mixed)))
        if peak > 1e-6:
            mixed = mixed * (0.92 / peak)

        raw_dub_wav = work_dir / "dub_mixed.wav"
        norm_dub_wav = work_dir / "dub_master.wav"
        sf.write(str(raw_dub_wav), mixed, sr, subtype="PCM_16")
        normalize_loudness(raw_dub_wav, norm_dub_wav)

        # Save translated SRT subtitles
        srt_path = work_dir / f"dub_{job['target_lang']}.srt"
        srt_path.write_text(segments_to_srt(translated_segments), encoding="utf-8")

        if info.has_video:
            final_out = work_dir / f"dubbed_{job['target_lang']}.mp4"
            remux_video_with_audio(src_path, norm_dub_wav, final_out)
            out_fmt = "mp4"
        else:
            final_out = work_dir / f"dubbed_{job['target_lang']}.mp3"
            convert_audio(norm_dub_wav, final_out, output_format="mp3")
            out_fmt = "mp3"

        if temp_clone_id:
            db.delete_cloned_voice(temp_clone_id)

        out_info = get_media_info(final_out)
        db.add_history_item(
            item_type="dubbing",
            title=f"Dubbed ({detected_lang}→{job['target_lang']}): {job['name']}",
            text=" ".join(s["text"] for s in translated_segments)[:500],
            voice_id=chosen_voice,
            voice_name=chosen_voice,
            engine="voice-guy-dubbing",
            audio_path=str(final_out),
            duration_sec=round(out_info.duration, 2),
            output_format=out_fmt,
            metadata={"dubbing_id": dubbing_id, "source_lang": detected_lang, "target_lang": job["target_lang"]},
        )

        return db.update_dubbing_job(
            dubbing_id,
            status="dubbed",
            progress=1.0,
            stage="Complete",
            output_path=str(final_out),
            srt_path=str(srt_path),
            transcript=translated_segments,
        )  # type: ignore[return-value]
    except Exception as exc:
        db.update_dubbing_job(
            dubbing_id,
            status="failed",
            stage="Failed",
            error=str(exc),
        )
        raise
