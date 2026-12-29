"""Multi-Speaker Studio renderer (Podcasts, Audiobooks, Dialogues) for VOICE GUY."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from voice_guy.audio_utils import (
    concat_wavs_with_pauses,
    convert_audio,
    get_media_info,
    mix_with_background,
    normalize_loudness,
)
from voice_guy.config import settings
from voice_guy.db import db
from voice_guy.engines.registry import synthesize_speech_async
from voice_guy.engines.stt_whisper import segments_to_srt


async def render_studio_block_async(project_id: str, block: dict[str, Any]) -> dict[str, Any]:
    """Synthesize a single dialogue block and store its preview audio."""
    proj_dir = settings.studio_dir / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)
    res = await synthesize_speech_async(
        text=block["text"],
        voice_id=block["voice_id"],
        output_format="wav",
        speed=float(block.get("speed", 1.0)),
        pitch_semitones=float(block.get("pitch", 0.0)),
        save_history=False,
    )
    src = Path(res["audio_path"])
    dst = proj_dir / f"block_{block['block_id']}.wav"
    src.replace(dst)
    info = get_media_info(dst)
    db.update_studio_block_audio(block["block_id"], str(dst), round(info.duration, 2))
    return {
        "block_id": block["block_id"],
        "audio_path": str(dst),
        "duration_sec": round(info.duration, 2),
    }


async def render_studio_project_async(
    project_id: str,
    output_format: str = "mp3",
    master_loudness: bool = True,
) -> dict[str, Any]:
    """Render all dialogue blocks of a Studio project into a mastered audio track + SRT subtitles."""
    project = db.get_studio_project(project_id)
    if not project:
        raise ValueError(f"Studio project not found: {project_id}")

    blocks = [b for b in project.get("blocks", []) if b.get("text", "").strip()]
    if not blocks:
        raise ValueError("Studio project has no dialogue blocks with text.")

    proj_dir = settings.studio_dir / project_id
    proj_dir.mkdir(parents=True, exist_ok=True)

    wav_items: list[tuple[Path, int]] = []
    for block in blocks:
        rendered = await render_studio_block_async(project_id, block)
        wav_items.append((Path(rendered["audio_path"]), int(block.get("pause_ms", 350))))

    merged_wav = proj_dir / "merged.wav"
    _, timings = concat_wavs_with_pauses(wav_items, merged_wav, sample_rate=24000, normalize=True)

    working_wav = merged_wav
    bg_path = project.get("bg_music_path") or ""
    if bg_path and Path(bg_path).exists():
        mixed_wav = proj_dir / "mixed_bg.wav"
        mix_with_background(
            working_wav,
            bg_path,
            mixed_wav,
            bg_volume=float(project.get("bg_volume", 0.16)),
            duck=True,
        )
        working_wav = mixed_wav

    if master_loudness:
        norm_wav = proj_dir / "mastered.wav"
        normalize_loudness(working_wav, norm_wav, target_lufs=-16.0)
        working_wav = norm_wav

    ext = "wav" if output_format.lower() == "wav" else "mp3"
    final_path = proj_dir / f"render_{uuid.uuid4().hex[:8]}.{ext}"
    if ext == "wav":
        working_wav.replace(final_path)
    else:
        convert_audio(working_wav, final_path, output_format="mp3")

    # Build speaker-labeled SRT captions
    srt_segments = []
    for block, (start_s, end_s) in zip(blocks, timings):
        srt_segments.append(
            {
                "start": start_s,
                "end": end_s,
                "speaker": block.get("speaker_name") or "Speaker",
                "text": block["text"],
            }
        )
    srt_path = proj_dir / "subtitles.srt"
    srt_path.write_text(segments_to_srt(srt_segments), encoding="utf-8")

    info = get_media_info(final_path)
    db.update_studio_project(
        project_id,
        last_render_path=str(final_path),
        last_srt_path=str(srt_path),
    )

    hist = db.add_history_item(
        item_type="studio",
        title=f"Studio: {project['name']}",
        text=" ".join(f"{b['speaker_name']}: {b['text']}" for b in blocks)[:600],
        voice_id="multi-speaker",
        voice_name=f"{len(blocks)} blocks",
        engine="voice-guy-studio",
        audio_path=str(final_path),
        duration_sec=round(info.duration, 2),
        output_format=ext,
        metadata={"project_id": project_id, "block_count": len(blocks), "srt_path": str(srt_path)},
    )

    return {
        "project_id": project_id,
        "audio_path": str(final_path),
        "srt_path": str(srt_path),
        "srt": srt_path.read_text(encoding="utf-8"),
        "duration_sec": round(info.duration, 2),
        "block_count": len(blocks),
        "history_item_id": hist["history_item_id"],
    }
