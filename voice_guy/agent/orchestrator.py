"""VOICE GUY Autonomous Agent Orchestrator & Conversational Voice Engine.

Powers two seamlessly integrated agent modes:
1. Autonomous Production Agent (`voice_guy_core`): accepts natural-language goals by text or voice
   (with optional attached audio/video files), plans multi-step audio/voice workflows, executes tools
   (TTS, Voice Cloning, SFX, Scribe STT, Auto-Dubbing, Multi-Speaker Podcast Studio, SFX+Voice Mixing),
   and returns a structured step trace, playable artifacts, and a spoken confirmation.
2. Conversational Voice Agents (ElevenLabs Conversational AI equivalent): custom personas with their
   own voice (built-in or cloned), system prompt, first message, knowledge notes, and session memory.
   Uses local Ollama automatically if available, with a fast built-in zero-key conversational brain.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from pathlib import Path
from typing import Any

import httpx

from voice_guy.audio_utils import (
    convert_audio,
    get_media_info,
    mix_with_background,
    normalize_loudness,
)
from voice_guy.config import settings
from voice_guy.db import db
from voice_guy.engines.dubbing import _translate_text, run_dubbing_job_async
from voice_guy.engines.registry import (
    get_system_diagnostics,
    list_all_voices_async,
    synthesize_speech_async,
)
from voice_guy.engines.sfx_engine import generate_sound_effect
from voice_guy.engines.stt_whisper import transcribe_media
from voice_guy.engines.studio import render_studio_project_async
from voice_guy.engines.tts_edge import ELEVENLABS_VOICE_ALIASES, pick_voice_for_language
from voice_guy.engines.voice_clone import analyze_voice_samples

LANG_KEYWORDS: dict[str, str] = {
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "hindi": "hi",
    "tamil": "ta",
    "telugu": "te",
    "kannada": "kn",
    "malayalam": "ml",
    "marathi": "mr",
    "bengali": "bn",
    "gujarati": "gu",
    "urdu": "ur",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh-CN",
    "mandarin": "zh-CN",
    "portuguese": "pt",
    "italian": "it",
    "arabic": "ar",
    "russian": "ru",
    "dutch": "nl",
    "turkish": "tr",
    "polish": "pl",
    "indonesian": "id",
    "vietnamese": "vi",
    "thai": "th",
    "english": "en",
}

ACCENT_VOICES: dict[str, dict[str, str]] = {
    "british": {"male": "en-GB-RyanNeural", "female": "en-GB-SoniaNeural"},
    "uk": {"male": "en-GB-RyanNeural", "female": "en-GB-SoniaNeural"},
    "indian": {"male": "en-IN-PrabhatNeural", "female": "en-IN-NeerjaNeural"},
    "australian": {"male": "en-AU-WilliamNeural", "female": "en-AU-NatashaNeural"},
    "american": {"male": "en-US-AndrewMultilingualNeural", "female": "en-US-AvaMultilingualNeural"},
}


async def detect_ollama_model() -> str | None:
    """Return configured or first locally installed Ollama model, or None if Ollama isn't running."""
    if settings.ollama_model:
        return settings.ollama_model
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            if resp.status_code == 200:
                models = resp.json().get("models") or []
                if models:
                    return str(models[0].get("name", ""))
    except Exception:
        return None
    return None


async def _ollama_chat(
    system_prompt: str,
    history: list[dict[str, Any]],
    user_message: str,
    model_name: str,
) -> str | None:
    try:
        messages = [{"role": "system", "content": system_prompt}]
        for h in history[-8:]:
            messages.append({"role": h["role"], "content": h["content"]})
        messages.append({"role": "user", "content": user_message})
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(
                f"{settings.ollama_base_url}/api/chat",
                json={"model": model_name, "messages": messages, "stream": False},
            )
            if resp.status_code == 200:
                return str(resp.json().get("message", {}).get("content", "")).strip()
    except Exception:
        return None
    return None


def _extract_language(text: str) -> str | None:
    low = text.lower()
    for name, code in LANG_KEYWORDS.items():
        if re.search(rf"\b{re.escape(name)}\b", low):
            return code
    return None


def _extract_duration(text: str, default: float = 4.0) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", text.lower())
    if m:
        return max(0.5, min(22.0, float(m.group(1))))
    return default


def _extract_quoted(text: str) -> str | None:
    for pat in (r'"([^"]{2,})"', r"'([^']{2,})'", r"“([^”]{2,})”"):
        m = re.search(pat, text)
        if m:
            return m.group(1).strip()
    return None


def _pick_voice_from_prompt(prompt: str, default_voice: str) -> tuple[str, str]:
    low = prompt.lower()

    # 1. Check user's cloned voices by name
    for cv in db.list_cloned_voices():
        if cv["name"].lower() in low:
            return cv["voice_id"], cv["name"]

    # 2. Check ElevenLabs alias names
    for alias_key, meta in ELEVENLABS_VOICE_ALIASES.items():
        if len(alias_key) < 12 and re.search(rf"\b{re.escape(alias_key)}\b", low):
            return meta["edge_id"], meta["name"]

    # 3. Gender + accent/language hints
    gender = "female" if any(w in low for w in ("female", "woman", "girl", "lady", "she", "her")) else "male"
    if not any(w in low for w in ("female", "woman", "girl", "lady", "male", "man", "guy", "deep")):
        # Keep default if no gender/accent/lang hint
        lang = _extract_language(prompt)
        if lang and lang != "en":
            v = pick_voice_for_language(lang, "male")
            return v, v
        for accent, pair in ACCENT_VOICES.items():
            if re.search(rf"\b{accent}\b", low):
                v = pair["male"]
                return v, f"{accent.title()} Narrator"
        return default_voice, default_voice

    lang = _extract_language(prompt)
    if lang and lang != "en":
        v = pick_voice_for_language(lang, gender)
        return v, v

    for accent, pair in ACCENT_VOICES.items():
        if re.search(rf"\b{accent}\b", low):
            v = pair[gender]
            return v, f"{accent.title()} {gender.title()}"

    if "deep" in low and gender == "male":
        return "en-US-ChristopherNeural", "Christopher (Deep)"
    if gender == "female":
        return "en-US-AvaMultilingualNeural", "Ava (Female)"
    return "en-US-AndrewMultilingualNeural", "Andrew (Male)"


def _draft_podcast_script(topic: str, host1: str = "Aria", host2: str = "Andrew") -> list[dict[str, str]]:
    clean_topic = re.sub(
        r"^(?:create|make|generate|build|produce)\s+(?:a\s+)?(?:\d+[-\s]*speaker\s+)?(?:podcast|dialogue|conversation|debate|episode|interview)\s*(?:about|on|discussing)?\s*",
        "",
        topic,
        flags=re.IGNORECASE,
    ).strip(" .?!")
    if not clean_topic:
        clean_topic = "the future of open-source voice AI"

    return [
        {
            "speaker": host1,
            "voice_id": "en-US-AvaMultilingualNeural",
            "text": f"Welcome back to the show! Today we're diving straight into {clean_topic}. Honestly, the pace of change here is wild.",
        },
        {
            "speaker": host2,
            "voice_id": "en-US-AndrewMultilingualNeural",
            "text": f"It really is. When you look closely at {clean_topic}, what stands out most is how accessible the tools have become for everyday creators.",
        },
        {
            "speaker": host1,
            "voice_id": "en-US-AvaMultilingualNeural",
            "text": "Exactly — you no longer need a massive studio budget. A single autonomous voice agent can narrate, clone voices, design sound effects, and dub across languages in seconds.",
        },
        {
            "speaker": host2,
            "voice_id": "en-US-AndrewMultilingualNeural",
            "text": f"That's the real takeaway on {clean_topic}: creativity is the bottleneck now, not expensive subscriptions. Thanks for tuning in!",
        },
    ]


def _draft_cinematic_narration(prompt: str) -> str:
    quoted = _extract_quoted(prompt)
    if quoted:
        return quoted
    topic = re.sub(
        r".*?\b(?:about|on|for)\b\s*",
        "",
        prompt,
        count=1,
        flags=re.IGNORECASE,
    )
    topic = re.sub(r"\b(?:with|and add|plus|using|in a)\b.*$", "", topic, flags=re.IGNORECASE).strip(" .?!")
    if not topic or len(topic) < 3:
        topic = "a new frontier beyond the horizon"
    return (
        f"In a world shaped by {topic}, every whisper carries the weight of tomorrow. "
        f"Listen closely — the future has already begun."
    )


def _extract_sfx_phrase(prompt: str) -> str:
    low = prompt.lower()
    for pat in (
        r"(?:with|add|plus|behind it|background)\s+(?:a\s+|an\s+|some\s+)?(.+?)(?:\s+sound effects?|\s+sfx|\s+behind|\s+in the background|$)",
        r"(?:generate|create|make|design)\s+(?:a\s+|an\s+)?(?:\d+(?:\.\d+)?\s*(?:s|sec|second|seconds)\s+)?(.+?)(?:\s+sound effects?|\s+sfx|$)",
    ):
        m = re.search(pat, low)
        if m and len(m.group(1).strip()) >= 3:
            return m.group(1).strip(" .!?")
    return prompt.strip()


def _persona_builtin_reply(agent: dict[str, Any], user_text: str, history: list[dict[str, Any]]) -> str:
    """Fast, natural spoken conversational response when Ollama is not running."""
    low = user_text.lower().strip()
    name = agent.get("name", "VOICE GUY")
    role = agent.get("role", "AI Voice Agent")
    knowledge = (agent.get("knowledge") or "").strip()

    if any(g in low for g in ("hello", "hi ", "hey", "good morning", "good evening")) or low in ("hi", "hello", "hey"):
        return agent.get("first_message") or f"Hello! I'm {name}, your {role}. What would you like to work on?"

    if "who are you" in low or "your name" in low or "what can you do" in low:
        return (
            f"I'm {name}, a {role} powered by VOICE GUY. "
            "I can speak in over three hundred neural voices, clone voices from short samples, "
            "design custom sound effects, transcribe audio to subtitles, produce multi-speaker podcasts, "
            "and auto-dub videos into new languages — completely free."
        )

    if knowledge:
        user_words = {w for w in re.findall(r"[a-zA-Z0-9]{3,}", low)}
        know_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", knowledge) if s.strip()]
        scored: list[tuple[int, str]] = []
        for s in know_sentences:
            score = len(user_words & set(re.findall(r"[a-zA-Z0-9]{3,}", s.lower())))
            if score >= 1:
                scored.append((score, s))
        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            top = " ".join(s for _, s in scored[:3])
            return f"{top} Want me to run that Masterclass chain directly on an audio track for you?"

    if low.endswith("?"):
        return (
            f"Great question about {user_text.rstrip('?')}. As {name}, I'm running in fast zero-key mode right now — "
            "I can immediately execute any voice or sound engineering task like native Tamil & Tanglish narration, sound effects, podcasts, "
            "cloning, noise isolation, Masterclass adaptive 2-pass EBU R128 mastering, forensic QC checks, transcription, or dubbing."
        )

    return (
        f"Got it — \"{user_text[:120]}\". I'm {name}, ready to engineer your audio! "
        "Ask me to narrate a scene with SFX, build a multi-speaker podcast, or attach audio/video to run Masterclass mastering, forensic QC, isolation, cloning, transcription, or dubbing."
    )


def _pick_mastering_preset(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("acx", "audible", "audiobook")):
        return "audiobook_acx"
    if any(k in low for k in ("tamil", "tanglish")):
        return "tamil_studio_master"
    if any(k in low for k in ("masterclass", "adaptive", "forensic", "auto master", "studio master", "best quality")):
        return "masterclass_adaptive"
    if any(k in low for k in ("indian", "hindi", "telugu", "kannada", "malayalam", "dub")):
        return "indian_cinema_dub"
    if any(k in low for k in ("cinema", "trailer", "film", "movie", "dramatic")):
        return "cinema_trailer"
    if any(k in low for k in ("reel", "short", "tiktok", "instagram", "social", "phone")):
        return "social_reels"
    if any(k in low for k in ("radio", "commercial", "fm", "ad ")):
        return "radio_voiceover"
    return "masterclass_adaptive"


async def run_agent_turn_async(
    agent_id: str,
    message: str = "",
    session_id: str = "default",
    attached_file_path: Path | None = None,
    attached_file_name: str = "",
    user_audio_path: Path | None = None,
    speak_reply: bool = True,
) -> dict[str, Any]:
    """Execute one full VOICE GUY turn (voice or text input -> plan & tools -> spoken reply + artifacts)."""
    from voice_guy.engines.isolator import isolate_voice, speech_to_speech_async
    from voice_guy.engines.mastering import analyze_audio_qc, master_audio_pro, mix_multitrack_pro

    agent = db.get_voice_agent(agent_id) or db.get_voice_agent("voice_guy_core")
    if not agent:
        raise ValueError(f"Agent not found: {agent_id}")

    steps: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []

    user_text = (message or "").strip()
    if user_audio_path and user_audio_path.exists():
        steps.append({"tool": "stt_whisper", "status": "running", "detail": "Transcribing your spoken voice input..."})
        stt_res = await asyncio.to_thread(transcribe_media, user_audio_path, None, "tiny", False)
        spoken_text = (stt_res.get("text") or "").strip()
        steps[-1] = {
            "tool": "stt_whisper",
            "status": "done",
            "detail": f"Heard ({stt_res.get('language_code', 'en')}): \"{spoken_text}\"",
        }
        if spoken_text:
            user_text = f"{user_text} {spoken_text}".strip() if user_text else spoken_text

    if not user_text and attached_file_path:
        user_text = f"Transcribe {attached_file_name or attached_file_path.name}"

    if not user_text:
        raise ValueError("Please type a command or speak into the microphone.")

    db.add_agent_message(agent["agent_id"], session_id, "user", user_text)
    history = db.list_agent_messages(agent["agent_id"], session_id, limit=20)

    low = user_text.lower()
    is_core_agent = agent["agent_id"] in ("voice_guy_core", "agent_sound_engineer")
    reply_text = ""
    reply_audio_path = ""
    reply_duration = 0.0

    # ---- AUTONOMOUS SOUND ENGINEER & VOICE PRODUCTION TOOL ROUTING ----

    # 0A-Loop. Autonomous Self-Tuning Quality Loop on attached audio
    if attached_file_path and any(
        k in low for k in ("auto-tune", "autotune", "quality loop", "tune quality", "keep tuning", "improve quality", "self-tune")
    ):
        from voice_guy.engines.quality_loop import tune_existing_audio_loop

        t_res = await asyncio.to_thread(
            tune_existing_audio_loop,
            attached_file_path,
            -16.0,
            _extract_language(user_text) or "auto",
            90.0,
            3,
            "mp3",
            True,
        )
        steps.append(
            {
                "tool": "quality_tuning_loop",
                "status": "done",
                "detail": f"Self-tuned quality score {t_res['before_score']} → {t_res['after_score']}/100 in {t_res['iterations_run']} pass(es)",
            }
        )
        artifacts.append(
            {
                "type": "audio",
                "title": f"Self-Tuned Audio ({t_res['after_score']}/100)",
                "audio_url": f"/v1/history/{t_res['history_item_id']}/audio",
                "history_item_id": t_res["history_item_id"],
                "duration_sec": t_res["duration_sec"],
            }
        )
        reply_text = (
            f"Autonomous Self-Tuning Quality Loop complete ({t_res['iterations_run']} pass(es)):\n"
            f"• Quality Score: {t_res['before_score']}/100 → {t_res['after_score']}/100\n"
            f"• Loudness: {t_res['before_qc']['integrated_lufs']} → {t_res['after_qc']['integrated_lufs']} LUFS | "
            f"True Peak: {t_res['after_qc']['true_peak_dbtp']} dBTP\n"
            f"• Broadcast Compliant: {'Yes' if t_res['after_qc']['broadcast_compliant'] else 'No'}"
        )
        reply_audio_path = t_res["audio_path"]
        reply_duration = t_res["duration_sec"]
        speak_reply = False

    # 0A. Sound Engineer Audio QC Inspection
    elif attached_file_path and any(k in low for k in ("qc", "quality check", "lufs", "analyze audio", "check audio", "inspect audio", "loudness")):
        qc = await asyncio.to_thread(analyze_audio_qc, attached_file_path)
        steps.append({"tool": "sound_engineer_qc", "status": "done", "detail": f"Measured {qc['integrated_lufs']} LUFS, True Peak {qc['true_peak_dbtp']} dBTP, SNR {qc['snr_db']} dB"})
        notes_str = "\n".join(f"• {n}" for n in qc["engineer_notes"])
        reply_text = (
            f"Sound Engineer QC Report for {attached_file_name or attached_file_path.name}:\n"
            f"• Integrated Loudness: {qc['integrated_lufs']} LUFS (LRA {qc['lra_lu']} LU)\n"
            f"• True Peak: {qc['true_peak_dbtp']} dBTP | Crest Factor: {qc['crest_factor_db']} dB\n"
            f"• Signal-to-Noise Ratio: {qc['snr_db']} dB (Noise Floor {qc['noise_floor_dbfs']} dBFS)\n"
            f"• Broadcast Compliant: {'Yes' if qc['broadcast_compliant'] else 'No'} | ACX Compliant: {'Yes' if qc['acx_compliant'] else 'No'}\n\n"
            f"Engineer Recommendations:\n{notes_str}"
        )

    # 0B. Sound Engineer Pro Mastering
    elif attached_file_path and any(k in low for k in ("master", "polish", "eq ", "de-ess", "deess", "normalize", "broadcast")):
        preset = _pick_mastering_preset(user_text)
        m_res = await asyncio.to_thread(
            master_audio_pro,
            attached_file_path,
            preset,
            "mp3",
            f"Mastered ({preset}): {attached_file_name or attached_file_path.name}",
        )
        b_qc, a_qc = m_res["before_qc"], m_res["after_qc"]
        steps.append({"tool": "sound_engineer_master", "status": "done", "detail": f"Mastered with '{preset}': {b_qc['integrated_lufs']} → {a_qc['integrated_lufs']} LUFS, Peak {a_qc['true_peak_dbtp']} dBTP"})
        artifacts.append(
            {
                "type": "audio",
                "title": f"Mastered ({m_res['preset_label']})",
                "audio_url": f"/v1/history/{m_res['history_item_id']}/audio",
                "history_item_id": m_res["history_item_id"],
                "duration_sec": m_res["duration_sec"],
            }
        )
        reply_text = (
            f"Mastered your track with the {m_res['preset_label']} chain:\n"
            f"• Loudness: {b_qc['integrated_lufs']} LUFS → {a_qc['integrated_lufs']} LUFS\n"
            f"• True Peak: {b_qc['true_peak_dbtp']} dBTP → {a_qc['true_peak_dbtp']} dBTP\n"
            f"• SNR: {a_qc['snr_db']} dB | Broadcast Compliant: {'Yes' if a_qc['broadcast_compliant'] else 'No'}"
        )
        reply_audio_path = m_res["audio_path"]
        reply_duration = m_res["duration_sec"]
        speak_reply = False

    # 0C. Voice Isolator
    elif attached_file_path and any(k in low for k in ("isolate", "denoise", "remove noise", "clean audio", "remove background", "cleanup")):
        iso_res = await asyncio.to_thread(isolate_voice, attached_file_path, "mp3", 0.88)
        steps.append({"tool": "voice_isolator", "status": "done", "detail": f"Isolated clean vocals ({iso_res['duration_sec']}s via {iso_res['engine']})"})
        artifacts.append(
            {
                "type": "audio",
                "title": f"Isolated Vocals ({attached_file_name or attached_file_path.name})",
                "audio_url": f"/v1/history/{iso_res['history_item_id']}/audio",
                "history_item_id": iso_res["history_item_id"],
                "duration_sec": iso_res["duration_sec"],
            }
        )
        reply_text = f"Isolated clean vocals and removed background noise using {iso_res['engine']} ({iso_res['duration_sec']}s)."
        reply_audio_path = iso_res["audio_path"]
        reply_duration = iso_res["duration_sec"]
        speak_reply = False

    # 0D. Speech-to-Speech Voice Changer
    elif attached_file_path and any(k in low for k in ("change voice", "voice changer", "speech to speech", "convert voice")):
        target_vid, target_label = _pick_voice_from_prompt(user_text, agent["voice_id"])
        s2s_res = await speech_to_speech_async(attached_file_path, target_vid, output_format="mp3")
        steps.append({"tool": "speech_to_speech", "status": "done", "detail": f"Converted speech into {target_label} ({s2s_res['duration_sec']}s)"})
        artifacts.append(
            {
                "type": "audio",
                "title": f"Voice Changed → {target_label}",
                "audio_url": f"/v1/history/{s2s_res['history_item_id']}/audio",
                "history_item_id": s2s_res["history_item_id"],
                "duration_sec": s2s_res["duration_sec"],
            }
        )
        reply_text = f"Converted your recording into {target_label} while preserving timing and phrasing ({s2s_res['duration_sec']}s)."
        reply_audio_path = s2s_res["audio_path"]
        reply_duration = s2s_res["duration_sec"]
        speak_reply = False

    # 1. Voice Cloning with attached audio
    elif attached_file_path and any(k in low for k in ("clone", "copy voice", "my voice", "voice sample")):
        m_name = re.search(r"(?:as|named|called)\s+['\"]?([A-Za-z0-9 _-]{2,28})['\"]?", user_text, re.IGNORECASE)
        clone_name = m_name.group(1).strip() if m_name else f"Cloned Voice {uuid.uuid4().hex[:4]}"
        steps.append({"tool": "analyze_voice_samples", "status": "done", "detail": f"Analyzing vocal pitch (F0), timbre (LTAS), and cadence from {attached_file_name or attached_file_path.name}"})
        profile = await asyncio.to_thread(analyze_voice_samples, [attached_file_path])

        voice_dir = settings.voices_dir / f"agent_{uuid.uuid4().hex[:8]}"
        voice_dir.mkdir(parents=True, exist_ok=True)
        saved_sample = voice_dir / f"sample{attached_file_path.suffix or '.wav'}"
        saved_sample.write_bytes(attached_file_path.read_bytes())

        cv = db.create_cloned_voice(
            name=clone_name,
            description=f"Cloned via VOICE GUY from {attached_file_name or attached_file_path.name}",
            labels={"source": "voice-guy"},
            sample_paths=[str(saved_sample)],
            profile=profile,
            preview_path=str(saved_sample),
            engine=profile.get("active_engine", "voice-guy-vc"),
        )
        steps.append({"tool": "create_cloned_voice", "status": "done", "detail": f"Saved cloned voice '{clone_name}' ({profile['gender_estimate']}, F0 {profile['median_f0_hz']} Hz)"})

        sample_line = _extract_quoted(user_text) or f"Hello! This is {clone_name}, freshly cloned and ready inside VOICE GUY."
        target_lang = _extract_language(user_text)
        if target_lang and target_lang != "en":
            sample_line = await asyncio.to_thread(_translate_text, sample_line, "auto", target_lang)

        tts_res = await synthesize_speech_async(
            text=sample_line,
            voice_id=cv["voice_id"],
            language=target_lang,
            history_title=f"Clone Preview: {clone_name}",
        )
        steps.append({"tool": "synthesize_cloned_voice", "status": "done", "detail": f"Synthesized preview in '{clone_name}' ({tts_res['duration_sec']}s)"})
        artifacts.append(
            {
                "type": "audio",
                "title": f"Cloned Voice: {clone_name}",
                "audio_url": f"/v1/history/{tts_res['history_item_id']}/audio",
                "history_item_id": tts_res["history_item_id"],
                "duration_sec": tts_res["duration_sec"],
                "voice_id": cv["voice_id"],
            }
        )
        reply_text = f"Done! I cloned the voice as '{clone_name}' (estimated {profile['gender_estimate']}, {profile['median_f0_hz']} Hz) and generated a sample clip for you."
        reply_audio_path = tts_res["audio_path"]
        reply_duration = tts_res["duration_sec"]
        speak_reply = False  # Already returning the cloned voice audio!

    # 2. Auto-Dubbing with attached audio/video
    elif attached_file_path and any(k in low for k in ("dub", "translate video", "translate audio", "dubbing")):
        target_lang = _extract_language(user_text) or "es"
        clone_flag = any(k in low for k in ("clone", "keep voice", "same voice", "original voice"))
        job = db.create_dubbing_job(
            name=attached_file_name or attached_file_path.name,
            source_path=str(attached_file_path),
            is_video=get_media_info(attached_file_path).has_video,
            source_lang="auto",
            target_lang=target_lang,
            clone_voice=clone_flag,
        )
        steps.append({"tool": "auto_dubbing", "status": "done", "detail": f"Running Auto-Dubbing pipeline -> target language '{target_lang}'"})
        done_job = await run_dubbing_job_async(job["dubbing_id"])
        steps.append({"tool": "dubbing_complete", "status": "done", "detail": f"Dubbed {len(done_job.get('transcript', []))} segments ({done_job['source_lang']} -> {target_lang})"})
        artifacts.append(
            {
                "type": "video" if done_job["is_video"] else "audio",
                "title": f"Dubbed ({done_job['source_lang']} -> {target_lang})",
                "audio_url": f"/v1/dubbing/{done_job['dubbing_id']}/audio/{target_lang}",
                "srt_url": f"/v1/dubbing/{done_job['dubbing_id']}/srt",
                "dubbing_id": done_job["dubbing_id"],
            }
        )
        reply_text = f"Auto-dubbing complete! I translated {len(done_job.get('transcript', []))} segments from {done_job['source_lang']} to {target_lang} and synced the audio track with SRT subtitles."

    # 3. Transcription (Scribe STT) with attached audio/video
    elif attached_file_path and any(k in low for k in ("transcribe", "subtitle", "subtitles", "caption", "captions", "srt", "scribe", "text from")):
        stt = await asyncio.to_thread(transcribe_media, attached_file_path, None, "tiny", True)
        steps.append({"tool": "stt_whisper", "status": "done", "detail": f"Transcribed {stt['duration_sec']}s ({stt['language_code']}, {len(stt['words'])} words)"})
        artifacts.append(
            {
                "type": "transcript",
                "title": f"Transcript ({stt['language_code']})",
                "text": stt["text"],
                "srt": stt["srt"],
                "vtt": stt["vtt"],
                "segments": stt["segments"],
            }
        )
        reply_text = f"Here is the transcription ({stt['language_code']}, {stt['duration_sec']}s): \"{stt['text'][:240]}{'...' if len(stt['text']) > 240 else ''}\""

    # 4. Multi-Speaker Podcast / Dialogue Studio production (only on creation requests, not Q&A)
    elif (
        not low.startswith(("what ", "how ", "why ", "which ", "explain ", "tell me about ", "can you explain "))
        and any(k in low for k in ("podcast", "2-speaker", "two-speaker", "multi-speaker", "dialogue", "conversation between", "debate between"))
        and any(v in low for v in ("create", "make", "generate", "build", "produce", "record", "write", "start", "dialogue", "2-speaker", "two-speaker"))
    ):
        blocks_spec = _draft_podcast_script(user_text)
        ollama_model = await detect_ollama_model()
        if ollama_model:
            llm_script = await _ollama_chat(
                "Write a crisp 4-line podcast dialogue between Aria and Andrew on the user's topic. Format strictly as 'Aria: ...' and 'Andrew: ...' on separate lines, 1-2 sentences each.",
                [],
                user_text,
                ollama_model,
            )
            if llm_script:
                parsed: list[dict[str, str]] = []
                for line in llm_script.splitlines():
                    if ":" in line:
                        sp, txt = line.split(":", 1)
                        sp = sp.strip(" -*#")
                        txt = txt.strip()
                        if sp and txt:
                            vid = "en-US-AvaMultilingualNeural" if len(parsed) % 2 == 0 else "en-US-AndrewMultilingualNeural"
                            parsed.append({"speaker": sp, "voice_id": vid, "text": txt})
                if len(parsed) >= 2:
                    blocks_spec = parsed[:6]

        steps.append({"tool": "script_planner", "status": "done", "detail": f"Drafted {len(blocks_spec)}-turn multi-speaker script"})
        proj = db.create_studio_project(
            name=f"Agent Podcast — {user_text[:32]}",
            description=f"Auto-produced by VOICE GUY for: {user_text}",
        )
        db.save_studio_blocks(
            proj["project_id"],
            [
                {
                    "speaker_name": b["speaker"],
                    "voice_id": b["voice_id"],
                    "text": b["text"],
                    "pause_ms": 350,
                    "speed": 1.0,
                }
                for b in blocks_spec
            ],
        )
        steps.append({"tool": "studio_create_project", "status": "done", "detail": f"Created Studio project '{proj['name']}'"})
        rendered = await render_studio_project_async(proj["project_id"], output_format="mp3", master_loudness=True)
        steps.append({"tool": "studio_render_master", "status": "done", "detail": f"Rendered & mastered {rendered['duration_sec']}s multi-speaker episode + SRT captions"})
        artifacts.append(
            {
                "type": "audio",
                "title": proj["name"],
                "audio_url": f"/v1/history/{rendered['history_item_id']}/audio",
                "history_item_id": rendered["history_item_id"],
                "duration_sec": rendered["duration_sec"],
                "project_id": proj["project_id"],
                "srt": rendered["srt"],
            }
        )
        reply_text = f"I produced your {len(blocks_spec)}-line multi-speaker podcast ({rendered['duration_sec']}s), mastered it to broadcast loudness, and saved it to Multi-Speaker Studio with SRT captions."
        reply_audio_path = rendered["audio_path"]
        reply_duration = rendered["duration_sec"]
        speak_reply = False

    # 5. Composite Scene: Frequency-Carved Multi-Track Narration + SFX + Cinema Mastering!
    elif (
        any(k in low for k in ("narrat", "trailer", "story", "intro", "commercial", "voiceover", "say ", "read "))
        and any(k in low for k in ("sound effect", "sfx", "thunder", "rain", "wind", "fire", "ocean", "whoosh", "riser", "braam", "ambient", "forest", "drone"))
    ):
        voice_id, voice_label = _pick_voice_from_prompt(user_text, agent["voice_id"])
        script = _draft_cinematic_narration(user_text)
        sfx_prompt = _extract_sfx_phrase(user_text)
        expr = "dramatic" if any(k in low for k in ("trailer", "dramatic", "epic", "dark")) else "storyteller"

        steps.append({"tool": "tts_synthesize", "status": "done", "detail": f"Synthesizing {expr} narration with {voice_label}"})
        tts_res = await synthesize_speech_async(
            text=script,
            voice_id=voice_id,
            output_format="wav",
            expression=expr,
            style=0.75,
            save_history=False,
        )
        sfx_dur = max(5.0, min(22.0, tts_res["duration_sec"] + 3.0))
        sfx_wav = settings.audio_dir / f"agent_sfx_{uuid.uuid4().hex[:8]}.wav"
        sfx_meta = await asyncio.to_thread(generate_sound_effect, sfx_prompt, sfx_wav, sfx_dur)
        steps.append({"tool": "generate_sfx", "status": "done", "detail": f"Synthesized stereo SFX ({', '.join(sfx_meta['layers'])}) for {sfx_dur:.1f}s"})

        final_mp3 = settings.audio_dir / f"agent_scene_{uuid.uuid4().hex[:8]}.mp3"
        mix_res = await asyncio.to_thread(
            mix_multitrack_pro,
            tts_res["audio_path"],
            sfx_wav,
            final_mp3,
            0.34,
            0.8,
            1.4,
            "cinema_trailer",
        )
        Path(tts_res["audio_path"]).unlink(missing_ok=True)
        sfx_wav.unlink(missing_ok=True)

        a_qc = mix_res["after_qc"]
        hist = db.add_history_item(
            item_type="agent",
            title=f"Cinema Scene: {script[:42]}...",
            text=script,
            voice_id=voice_id,
            voice_name=voice_label,
            engine="voice-guy-sound-engineer",
            audio_path=str(final_mp3),
            duration_sec=a_qc["duration_sec"],
            output_format="mp3",
            metadata={"sfx_prompt": sfx_prompt, "sfx_layers": sfx_meta["layers"], "lufs": a_qc["integrated_lufs"], "true_peak": a_qc["true_peak_dbtp"]},
        )
        steps.append({"tool": "mix_and_master", "status": "done", "detail": f"Carved 2.2kHz vocal pocket, sidechain-ducked SFX, mastered to {a_qc['integrated_lufs']} LUFS / {a_qc['true_peak_dbtp']} dBTP"})
        artifacts.append(
            {
                "type": "audio",
                "title": f"Mastered Scene ({voice_label} + SFX · {a_qc['integrated_lufs']} LUFS)",
                "audio_url": f"/v1/history/{hist['history_item_id']}/audio",
                "history_item_id": hist["history_item_id"],
                "duration_sec": a_qc["duration_sec"],
            }
        )
        reply_text = (
            f"Engineered & mastered your narrated scene with {voice_label} over frequency-carved {', '.join(sfx_meta['layers'])} sound design "
            f"({a_qc['integrated_lufs']} LUFS, True Peak {a_qc['true_peak_dbtp']} dBTP):\n\n\"{script}\""
        )
        reply_audio_path = str(final_mp3)
        reply_duration = a_qc["duration_sec"]
        speak_reply = False

    # 6. Pure Sound Effect Generation (with Always-On Self-Tuning SFX Quality Loop!)
    elif any(k in low for k in ("sound effect", "sfx", "sound of", "foley")) or (
        any(k in low for k in ("make a", "generate a", "create a"))
        and any(
            k in low
            for k in (
                "thunder", "rain", "explosion", "whoosh", "laser", "riser", "chime", "alarm",
                "footsteps", "glass", "fire", "ocean", "wind", "braam", "drone", "click",
                "temple bell", "firework", "creak", "water drop", "flyby", "gallop", "sword", "conch", "boiling",
            )
        )
    ):
        from voice_guy.engines.quality_loop import auto_tune_sfx_output

        sfx_prompt = _extract_sfx_phrase(user_text)
        dur = _extract_duration(user_text, default=4.5)
        if settings.auto_quality_loop:
            sfx_res = await asyncio.to_thread(
                auto_tune_sfx_output,
                sfx_prompt,
                dur,
                0.55,
                -16.0,
                settings.quality_loop_target_score,
                3,
                "mp3",
                True,
            )
            steps.append(
                {
                    "tool": "generate_sfx_loop",
                    "status": "done",
                    "detail": f"Generated & self-tuned {sfx_res['duration_sec']}s cinema SFX ({', '.join(sfx_res['layers'])}) -> {sfx_res['quality_score']}/100 in {sfx_res['iterations_run']} pass(es)",
                }
            )
            artifacts.append(
                {
                    "type": "audio",
                    "title": f"SFX ({sfx_res['quality_score']}/100): {sfx_prompt}",
                    "audio_url": f"/v1/history/{sfx_res['history_item_id']}/audio",
                    "history_item_id": sfx_res["history_item_id"],
                    "duration_sec": sfx_res["duration_sec"],
                }
            )
            reply_text = (
                f"Generated & self-tuned your {sfx_res['duration_sec']}s 44.1 kHz stereo cinema SFX for \"{sfx_prompt}\" "
                f"(layers: {', '.join(sfx_res['layers'])}, Quality Score: {sfx_res['quality_score']}/100, "
                f"{sfx_res['qc']['integrated_lufs']} LUFS, stereo width {sfx_res['stereo']['stereo_width_ratio']})."
            )
            reply_audio_path = sfx_res["audio_path"]
            reply_duration = sfx_res["duration_sec"]
        else:
            uid = uuid.uuid4().hex[:10]
            wav_path = settings.audio_dir / f"sfx_{uid}.wav"
            mp3_path = settings.audio_dir / f"sfx_{uid}.mp3"
            sfx_meta = await asyncio.to_thread(generate_sound_effect, sfx_prompt, wav_path, dur)
            convert_audio(wav_path, mp3_path, output_format="mp3")
            wav_path.unlink(missing_ok=True)
            hist = db.add_history_item(
                item_type="sfx",
                title=f"SFX: {sfx_prompt[:46]}",
                text=sfx_prompt,
                voice_id="sfx",
                voice_name=", ".join(sfx_meta["layers"]),
                engine=sfx_meta["engine"],
                audio_path=str(mp3_path),
                duration_sec=sfx_meta["duration_sec"],
                output_format="mp3",
                metadata=sfx_meta,
            )
            steps.append({"tool": "generate_sfx", "status": "done", "detail": f"Generated {sfx_meta['duration_sec']}s stereo SFX ({', '.join(sfx_meta['layers'])})"})
            artifacts.append(
                {
                    "type": "audio",
                    "title": f"SFX: {sfx_prompt}",
                    "audio_url": f"/v1/history/{hist['history_item_id']}/audio",
                    "history_item_id": hist["history_item_id"],
                    "duration_sec": sfx_meta["duration_sec"],
                }
            )
            reply_text = f"Generated your {sfx_meta['duration_sec']}s stereo sound effect for \"{sfx_prompt}\" (layers: {', '.join(sfx_meta['layers'])})."
            reply_audio_path = str(mp3_path)
            reply_duration = sfx_meta["duration_sec"]
        speak_reply = False

    # 6B. Royalty-Free Background Music (BGM) Composer (with Always-On Self-Tuning BGM Loop!)
    elif is_core_agent and any(k in low for k in ("bgm", "background music", "music bed", "compose music", "lofi music", "carnatic music", "cinematic music", "heroic music", "suspense music")):
        from voice_guy.engines.quality_loop import auto_tune_bgm_output

        dur = _extract_duration(user_text, default=16.0)
        bgm_res = await asyncio.to_thread(
            auto_tune_bgm_output,
            user_text,
            dur,
            None,
            True,
            -16.0,
            settings.quality_loop_target_score,
            3,
            "mp3",
            True,
        )
        steps.append(
            {
                "tool": "compose_bgm",
                "status": "done",
                "detail": f"Composed & self-tuned {bgm_res['duration_sec']}s stereo BGM ({bgm_res['mood_label']}, {bgm_res['bpm']} BPM) -> {bgm_res['quality_score']}/100",
            }
        )
        artifacts.append(
            {
                "type": "audio",
                "title": f"BGM ({bgm_res['quality_score']}/100): {bgm_res['mood_label']}",
                "audio_url": f"/v1/history/{bgm_res['history_item_id']}/audio",
                "history_item_id": bgm_res["history_item_id"],
                "duration_sec": bgm_res["duration_sec"],
            }
        )
        reply_text = (
            f"Composed & self-tuned your {bgm_res['duration_sec']}s stereo BGM ({bgm_res['mood_label']}, {bgm_res['bpm']} BPM) "
            f"with a pre-carved vocal pocket — Quality Score: {bgm_res['quality_score']}/100 ({bgm_res['qc']['integrated_lufs']} LUFS, {bgm_res['qc']['true_peak_dbtp']} dBTP)."
        )
        reply_audio_path = bgm_res["audio_path"]
        reply_duration = bgm_res["duration_sec"]
        speak_reply = False

    # 7. Voice discovery or system status queries
    elif any(k in low for k in ("list voices", "available voices", "show voices", "what voices")):
        lang = _extract_language(user_text) or ""
        voices = await list_all_voices_async(language=lang)
        steps.append({"tool": "list_voices", "status": "done", "detail": f"Found {len(voices)} voices" + (f" for '{lang}'" if lang else "")})
        sample_names = ", ".join(v["name"] for v in voices[:10])
        reply_text = f"I have {len(voices)} free voices ready" + (f" in {lang}" if lang else "") + f". Here are a few: {sample_names}."

    elif any(k in low for k in ("system status", "hardware status", "engines status", "check gpu", "check engines")):
        diag = get_system_diagnostics()
        steps.append({"tool": "system_diagnostics", "status": "done", "detail": f"Device: {diag['hardware']['device'].upper()} ({diag['hardware']['cpu_count']} CPUs)"})
        reply_text = (
            f"VOICE GUY is running on {diag['hardware']['device'].upper()} ({diag['hardware']['cpu_count']} CPU cores). "
            f"Edge-TTS, Kokoro Offline, Instant Voice Cloning ({diag['engines']['voice_cloning']['active']}), "
            "Faster-Whisper Scribe, Cinema Physical-Modeling SFX, 8-Mood Stereo BGM Composer, Masterclass Mastering, "
            f"Always-On Self-Tuning Quality Loop ({'ACTIVE' if settings.auto_quality_loop else 'OFF'}), and Auto-Dubbing are all online."
        )

    # 8. Direct Speech Synthesis / Translation-to-Speech command (Always-On Self-Tuning Loop!)
    elif is_core_agent and (
        any(low.startswith(p) for p in ("say ", "speak ", "read ", "narrate ", "generate speech", "tts ", "translate "))
        or _extract_quoted(user_text) is not None
    ):
        from voice_guy.engines.quality_loop import auto_tune_voice_output_async

        voice_id, voice_label = _pick_voice_from_prompt(user_text, agent["voice_id"])
        target_lang = "tanglish" if "tanglish" in low else _extract_language(user_text)
        quoted = _extract_quoted(user_text)
        if quoted:
            to_speak = quoted
        else:
            to_speak = re.sub(
                r"^(?:please\s+)?(?:say|speak|read|narrate|generate speech(?:\s+for)?|tts|translate(?:\s+and\s+(?:say|speak))?)\s*(?:this\s*)?(?:in\s+[a-z]+\s*)?(?:using\s+[^:]+)?[:,-]?\s*",
                "",
                user_text,
                flags=re.IGNORECASE,
            ).strip()
        if not to_speak:
            to_speak = user_text

        if target_lang and target_lang != "tanglish" and any(k in low for k in ("translate", " in " + next((k for k, v in LANG_KEYWORDS.items() if v == target_lang), ""))):
            translated = await asyncio.to_thread(_translate_text, to_speak, "auto", target_lang)
            if translated and translated != to_speak:
                steps.append({"tool": "translate_text", "status": "done", "detail": f"Translated to {target_lang}: \"{translated[:80]}\""})
                to_speak = translated
            if voice_id == agent["voice_id"] and target_lang != "en":
                voice_id = pick_voice_for_language(target_lang, "male")
                voice_label = voice_id

        use_loop = settings.auto_quality_loop and ("no loop" not in low and "raw" not in low)
        if use_loop:
            tts_res = await auto_tune_voice_output_async(
                text=to_speak,
                voice_id=voice_id,
                speed=float(agent.get("speed", 1.0)),
                pitch_semitones=float(agent.get("pitch", 0.0)),
                language=target_lang,
                max_iterations=3,
                target_score=settings.quality_loop_target_score,
            )
            steps.append(
                {
                    "tool": "quality_tuning_loop",
                    "status": "done",
                    "detail": f"Self-tuned {tts_res['resolved_voice']} -> {tts_res['quality_score']}/100 in {tts_res['iterations_run']} pass(es) ({tts_res['qc']['integrated_lufs']} LUFS)",
                }
            )
            reply_text = (
                f"Synthesized & self-tuned with {tts_res['resolved_voice']} "
                f"(Quality Score: {tts_res['quality_score']}/100 in {tts_res['iterations_run']} pass(es), "
                f"{tts_res['qc']['integrated_lufs']} LUFS): \"{to_speak}\""
            )
        else:
            tts_res = await synthesize_speech_async(
                text=to_speak,
                voice_id=voice_id,
                speed=float(agent.get("speed", 1.0)),
                pitch_semitones=float(agent.get("pitch", 0.0)),
                language=target_lang,
            )
            steps.append({"tool": "tts_synthesize", "status": "done", "detail": f"Spoke with {voice_label} ({tts_res['engine']}, {tts_res['duration_sec']}s)"})
            reply_text = f"Synthesized with {voice_label}: \"{to_speak}\""

        artifacts.append(
            {
                "type": "audio",
                "title": f"Speech ({voice_label})",
                "audio_url": f"/v1/history/{tts_res['history_item_id']}/audio",
                "history_item_id": tts_res["history_item_id"],
                "duration_sec": tts_res["duration_sec"],
            }
        )
        reply_audio_path = tts_res["audio_path"]
        reply_duration = tts_res["duration_sec"]
        speak_reply = False

    # 9. Conversational AI Voice Agent turn (uses local Ollama if present, else built-in zero-key persona brain)
    else:
        ollama_model = await detect_ollama_model()
        llm_used = "builtin"
        if ollama_model:
            sys_prompt = (agent.get("system_prompt") or f"You are {agent['name']}.") + (
                f"\nContext:\n{agent['knowledge']}" if agent.get("knowledge") else ""
            ) + "\nKeep your reply concise and natural for spoken voice playback (2-4 sentences)."
            llm_reply = await _ollama_chat(sys_prompt, history[:-1], user_text, ollama_model)
            if llm_reply:
                reply_text = llm_reply
                llm_used = f"ollama:{ollama_model}"
        if not reply_text:
            reply_text = _persona_builtin_reply(agent, user_text, history[:-1])

        steps.append({"tool": "agent_brain", "status": "done", "detail": f"Generated persona reply via {llm_used}"})

    # Synthesize spoken agent reply when requested
    reply_audio_url = ""
    if speak_reply and reply_text:
        tts_res = await synthesize_speech_async(
            text=reply_text,
            voice_id=agent["voice_id"],
            speed=float(agent.get("speed", 1.0)),
            pitch_semitones=float(agent.get("pitch", 0.0)),
            language=agent.get("language") or "en",
            history_title=f"{agent['name']}: {reply_text[:40]}",
        )
        reply_audio_path = tts_res["audio_path"]
        reply_duration = tts_res["duration_sec"]
        reply_audio_url = f"/v1/history/{tts_res['history_item_id']}/audio"
        steps.append({"tool": "voice_guy_reply", "status": "done", "detail": f"Spoken reply synthesized ({tts_res['duration_sec']}s)"})
        if not artifacts:
            artifacts.append(
                {
                    "type": "audio",
                    "title": f"{agent['name']} Reply",
                    "audio_url": reply_audio_url,
                    "history_item_id": tts_res["history_item_id"],
                    "duration_sec": reply_duration,
                }
            )
    elif artifacts and artifacts[0].get("audio_url"):
        reply_audio_url = artifacts[0]["audio_url"]

    saved_msg = db.add_agent_message(
        agent_id=agent["agent_id"],
        session_id=session_id,
        role="assistant",
        content=reply_text,
        steps=steps,
        artifacts=artifacts,
        audio_path=reply_audio_path,
        duration_sec=reply_duration,
    )

    return {
        "agent_id": agent["agent_id"],
        "agent_name": agent["name"],
        "session_id": session_id,
        "user_message": user_text,
        "reply": reply_text,
        "steps": steps,
        "artifacts": artifacts,
        "audio_url": reply_audio_url,
        "duration_sec": reply_duration,
        "message_id": saved_msg["message_id"],
    }
