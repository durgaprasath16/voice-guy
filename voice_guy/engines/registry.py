"""Unified voice catalog, TTS synthesis router, and engine diagnostics for VOICE GUY."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from voice_guy.audio_utils import (
    adjust_speed_pitch,
    apply_expression_dsp,
    concat_wavs_with_pauses,
    convert_audio,
    embed_provenance_metadata,
    get_media_info,
    normalize_output_format,
)
from voice_guy.config import detect_hardware, settings
from voice_guy.db import db
from voice_guy.engines.expressions import (
    has_inline_tags,
    parse_expressive_script,
    synthesize_vocal_cue,
)
from voice_guy.engines.isolator import is_demucs_installed
from voice_guy.engines.sfx_engine import is_neural_sfx_installed
from voice_guy.engines.tts_edge import (
    ELEVENLABS_VOICE_ALIASES,
    list_edge_voices_async,
    synthesize_edge_async,
)
from voice_guy.engines.tts_kokoro import (
    are_kokoro_weights_ready,
    is_kokoro_installed,
    list_kokoro_voices,
    synthesize_kokoro,
)
from voice_guy.engines.voice_clone import (
    best_clone_engine,
    detect_neural_clone_engines,
    synthesize_cloned_voice_async,
)


async def list_all_voices_async(
    search: str = "",
    language: str = "",
    category: str = "",
    gender: str = "",
) -> list[dict[str, Any]]:
    voices: list[dict[str, Any]] = []

    for cv in db.list_cloned_voices():
        voices.append(
            {
                "voice_id": cv["voice_id"],
                "name": cv["name"],
                "category": "cloned",
                "engine": cv.get("engine", "voice-guy-vc"),
                "description": cv.get("description") or "Instant cloned voice",
                "labels": {
                    **(cv.get("labels") or {}),
                    "gender": (cv.get("profile") or {}).get("gender_estimate", "Custom"),
                    "f0_hz": str((cv.get("profile") or {}).get("median_f0_hz", "")),
                    "engine": cv.get("engine", "voice-guy-vc"),
                },
                "preview_url": f"/v1/voices/{cv['voice_id']}/preview" if cv.get("preview_path") else None,
            }
        )

    if is_kokoro_installed():
        voices.extend(list_kokoro_voices())

    voices.extend(await list_edge_voices_async())

    q = search.strip().lower()
    lang_f = language.strip().lower()
    cat_f = category.strip().lower()
    gen_f = gender.strip().lower()

    if q or lang_f or cat_f or gen_f:
        filtered: list[dict[str, Any]] = []
        for v in voices:
            labels = v.get("labels") or {}
            if cat_f and v.get("category", "").lower() != cat_f:
                continue
            if gen_f and str(labels.get("gender", "")).lower() != gen_f:
                continue
            if lang_f:
                v_lang = str(labels.get("language", "")).lower()
                v_loc = str(labels.get("locale", "")).lower()
                if not (v_lang.startswith(lang_f) or v_loc.startswith(lang_f)):
                    continue
            if q:
                hay = f"{v.get('name','')} {v.get('voice_id','')} {v.get('description','')} {labels}".lower()
                if q not in hay:
                    continue
            filtered.append(v)
        return filtered

    return voices


async def resolve_voice_display_name(voice_id: str) -> str:
    cv = db.get_cloned_voice(voice_id)
    if cv:
        return cv["name"]
    if voice_id in ELEVENLABS_VOICE_ALIASES:
        return ELEVENLABS_VOICE_ALIASES[voice_id]["name"]
    if voice_id.startswith("kokoro:"):
        return voice_id.replace("kokoro:", "Kokoro ")
    return voice_id


async def _render_single_tts_wav(
    clean_text: str,
    voice_id: str,
    out_wav: Path,
    speed: float,
    pitch_semitones: float,
    similarity_boost: float,
    style: float,
    expression: str,
    language: str | None,
    engine: str,
    cloned: dict[str, Any] | None,
) -> dict[str, Any]:
    expr_wav = out_wav.with_suffix(".expr.wav")
    raw_mp3 = out_wav.with_suffix(".edge.mp3")
    try:
        if cloned is not None:
            meta = await synthesize_cloned_voice_async(
                text=clean_text,
                voice_record=cloned,
                out_wav=out_wav,
                speed=speed,
                pitch_semitones=pitch_semitones,
                similarity_boost=similarity_boost,
                style=style,
                expression=expression,
                language=language,
                preferred_engine=engine,
            )
            if expression != "neutral":
                apply_expression_dsp(out_wav, expr_wav, expression=expression, style_intensity=style)
                expr_wav.replace(out_wav)
            return meta
        if voice_id.startswith("kokoro:") or engine == "kokoro":
            meta = synthesize_kokoro(
                text=clean_text,
                voice_id=voice_id if voice_id.startswith("kokoro:") else "kokoro:af_heart",
                out_wav=out_wav,
                speed=speed,
            )
            if abs(pitch_semitones) > 0.15:
                pitched = out_wav.with_suffix(".pitch.wav")
                adjust_speed_pitch(out_wav, pitched, speed=1.0, pitch_semitones=pitch_semitones)
                pitched.replace(out_wav)
            if expression != "neutral":
                apply_expression_dsp(out_wav, expr_wav, expression=expression, style_intensity=style)
                expr_wav.replace(out_wav)
            return meta
        meta = await synthesize_edge_async(
            text=clean_text,
            voice_id=voice_id,
            out_mp3=raw_mp3,
            speed=speed,
            pitch_semitones=pitch_semitones,
            expression=expression,
            style=style,
            language=language,
        )
        if expression != "neutral":
            apply_expression_dsp(raw_mp3, out_wav, expression=expression, style_intensity=style)
        else:
            from voice_guy.audio_utils import extract_audio_wav

            extract_audio_wav(raw_mp3, out_wav, sample_rate=24000, mono=True)
        return meta
    finally:
        expr_wav.unlink(missing_ok=True)
        raw_mp3.unlink(missing_ok=True)


async def synthesize_speech_async(
    text: str,
    voice_id: str = "en-US-AndrewMultilingualNeural",
    output_format: str = "mp3",
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    stability: float = 0.5,
    similarity_boost: float = 0.78,
    style: float = 0.5,
    expression: str = "neutral",
    language: str | None = None,
    engine: str = "auto",
    save_history: bool = True,
    history_title: str | None = None,
) -> dict[str, Any]:
    """Unified Text-to-Speech router supporting inline acting tags, Cloned Voices, Kokoro, and Edge-TTS."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Text for speech synthesis cannot be empty.")

    ext, mime = normalize_output_format(output_format)
    uid = uuid.uuid4().hex[:12]
    final_path = settings.audio_dir / f"tts_{uid}.{ext}"
    tmp_path = settings.audio_dir / f"tts_{uid}.raw.wav"

    effective_speed = max(0.5, min(2.0, float(speed)))
    effective_pitch = max(-12.0, min(12.0, float(pitch_semitones)))
    expr_key = (expression or "neutral").strip().lower()

    cloned = db.get_cloned_voice(voice_id)
    meta: dict[str, Any] = {}
    beat_files: list[Path] = []

    try:
        if has_inline_tags(clean_text):
            beats = parse_expressive_script(clean_text, default_expression=expr_key)
            wav_items: list[tuple[Path, int]] = []
            for idx, beat in enumerate(beats):
                b_wav = settings.audio_dir / f"tts_{uid}_b{idx}.wav"
                beat_files.append(b_wav)
                if beat.kind == "cue":
                    synthesize_vocal_cue(beat.cue_name, beat.cue_duration, b_wav, sr=24000)
                    wav_items.append((b_wav, 30))
                else:
                    b_meta = await _render_single_tts_wav(
                        clean_text=beat.text,
                        voice_id=voice_id,
                        out_wav=b_wav,
                        speed=effective_speed,
                        pitch_semitones=effective_pitch,
                        similarity_boost=similarity_boost,
                        style=style,
                        expression=beat.expression,
                        language=language,
                        engine=engine,
                        cloned=cloned,
                    )
                    meta = b_meta
                    wav_items.append((b_wav, 60))
            concat_wavs_with_pauses(wav_items, tmp_path, sample_rate=24000, normalize=True)
            meta["inline_tags_used"] = True
        else:
            meta = await _render_single_tts_wav(
                clean_text=clean_text,
                voice_id=voice_id,
                out_wav=tmp_path,
                speed=effective_speed,
                pitch_semitones=effective_pitch,
                similarity_boost=similarity_boost,
                style=style,
                expression=expr_key,
                language=language,
                engine=engine,
                cloned=cloned,
            )

        if ext == "wav":
            tmp_path.replace(final_path)
        else:
            convert_audio(tmp_path, final_path, output_format=output_format)

        # Embed transparent AI provenance metadata into cloned voice outputs
        if cloned is not None:
            tagged = final_path.with_suffix(f".prov.{ext}")
            try:
                embed_provenance_metadata(
                    final_path,
                    tagged,
                    tag_comment=f"VOICE GUY AI Cloned Voice ({cloned['name']} / {cloned['voice_id']})",
                )
                tagged.replace(final_path)
            except Exception:
                tagged.unlink(missing_ok=True)
    finally:
        tmp_path.unlink(missing_ok=True)
        for bf in beat_files:
            bf.unlink(missing_ok=True)

    info = get_media_info(final_path)
    voice_name = await resolve_voice_display_name(voice_id)
    history_item = None
    if save_history:
        history_item = db.add_history_item(
            item_type="tts",
            title=history_title or (clean_text[:52] + ("..." if len(clean_text) > 52 else "")),
            text=clean_text,
            voice_id=voice_id,
            voice_name=voice_name,
            engine=meta.get("engine", "edge-tts"),
            audio_path=str(final_path),
            duration_sec=round(info.duration, 2),
            output_format=ext,
            metadata={
                "speed": effective_speed,
                "pitch": effective_pitch,
                "stability": stability,
                "similarity_boost": similarity_boost,
                "style": style,
                "expression": expr_key,
                "inline_tags_used": bool(meta.get("inline_tags_used")),
                "resolved_voice": meta.get("base_voice") or meta.get("resolved_voice") or voice_id,
                "detected_language": meta.get("detected_language", ""),
                "ai_provenance_tagged": cloned is not None,
                "words": meta.get("words", []),
            },
        )

    return {
        "audio_path": str(final_path),
        "mime_type": mime,
        "output_format": ext,
        "duration_sec": round(info.duration, 2),
        "voice_id": voice_id,
        "voice_name": voice_name,
        "resolved_voice": meta.get("base_voice") or meta.get("resolved_voice") or voice_id,
        "detected_language": meta.get("detected_language", ""),
        "expression": expr_key,
        "inline_tags_used": bool(meta.get("inline_tags_used")),
        "engine": meta.get("engine", "edge-tts"),
        "words": meta.get("words", []),
        "history_item_id": history_item["history_item_id"] if history_item else None,
    }


def get_system_diagnostics() -> dict[str, Any]:
    hw = detect_hardware()
    neural_cloners = detect_neural_clone_engines()
    return {
        "app": "VOICE GUY",
        "version": "1.0.0",
        "hardware": {
            "device": hw.device,
            "device_name": hw.device_name,
            "cpu_count": hw.cpu_count,
            "platform": hw.platform_name,
            "ffmpeg": hw.ffmpeg_available,
            "ffprobe": hw.ffprobe_available,
            "whisper_compute_type": hw.whisper_compute_type,
        },
        "engines": {
            "tts_edge": {"available": True, "mode": "hybrid-free", "voices": "300+ multilingual"},
            "tts_kokoro": {
                "available": is_kokoro_installed(),
                "weights_downloaded": are_kokoro_weights_ready(),
                "mode": "offline-local",
                "voices": "13 studio English voices",
            },
            "voice_cloning": {
                "active": best_clone_engine(),
                "builtin_cpu_cloner": True,
                "consent_guardrail": True,
                "ai_provenance_watermark": True,
                "neural_backends": neural_cloners,
            },
            "expressions": {
                "styles": 10,
                "inline_acting_tags": ["[pause]", "[laughs]", "[sighs]", "[gasp]", "[whisper]", "[dramatic]", "[excited]"],
            },
            "stt_scribe": {
                "available": True,
                "engine": "faster-whisper",
                "speaker_diarization": True,
                "device": hw.device,
            },
            "voice_isolator": {
                "available": hw.ffmpeg_available,
                "engine": "demucs-htdemucs" if is_demucs_installed() else "voice-guy-isolator-wiener",
            },
            "speech_to_speech": {"available": hw.ffmpeg_available, "engine": "voice-guy-s2s"},
            "sfx": {
                "builtin_dsp": True,
                "layers": "30+ foley & timeline sequencing",
                "neural_audioldm2": is_neural_sfx_installed(),
            },
            "dubbing": {
                "available": hw.ffmpeg_available,
                "stem_separation": True,
                "translator": "deep-translator (free)",
            },
            "studio": {"available": hw.ffmpeg_available, "mastering": "LUFS + sidechain ducking"},
        },
        "data_dir": str(settings.data_dir),
    }
