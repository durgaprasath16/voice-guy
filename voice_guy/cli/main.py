"""Typer + Rich CLI for VOICE GUY (`voice-guy`)."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from voice_guy import __app_name__, __version__
from voice_guy.agent.orchestrator import detect_ollama_model, run_agent_turn_async
from voice_guy.audio_utils import convert_audio, get_media_info
from voice_guy.config import settings
from voice_guy.db import db
from voice_guy.engines.dubbing import run_dubbing_job_async
from voice_guy.engines.registry import (
    get_system_diagnostics,
    list_all_voices_async,
    synthesize_speech_async,
)
from voice_guy.engines.sfx_engine import generate_sound_effect
from voice_guy.engines.stt_whisper import transcribe_media
from voice_guy.engines.studio import render_studio_project_async
from voice_guy.engines.voice_clone import analyze_voice_samples

console = Console()
app = typer.Typer(
    name="voice-guy",
    help="VOICE GUY — Free, open-source autonomous AI Voice Agent & ElevenLabs alternative.",
    no_args_is_help=True,
)
voices_app = typer.Typer(help="Browse built-in, offline, and cloned voices.")
clone_app = typer.Typer(help="Instant Voice Cloning commands.")
agents_app = typer.Typer(help="Manage Conversational Voice Agent personas.")
studio_app = typer.Typer(help="Multi-Speaker Studio podcast & audiobook rendering.")

app.add_typer(voices_app, name="voices")
app.add_typer(clone_app, name="clone")
app.add_typer(agents_app, name="agents")
app.add_typer(studio_app, name="studio")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host"),
    port: int = typer.Option(8000, help="Port to serve VOICE GUY Studio & API"),
    reload: bool = typer.Option(False, help="Enable auto-reload for development"),
) -> None:
    """Launch the VOICE GUY Web Studio and ElevenLabs-compatible REST API."""
    import uvicorn

    console.print(
        Panel.fit(
            f"[bold]{__app_name__} v{__version__}[/bold]\n"
            f"Web Studio & API: [cyan]http://localhost:{port}[/cyan]\n"
            f"Swagger API Docs: [cyan]http://localhost:{port}/docs[/cyan]",
            title="Starting VOICE GUY",
        )
    )
    uvicorn.run("voice_guy.api.app:app", host=host, port=port, reload=reload)


@app.command()
def ask(
    prompt: str = typer.Argument(..., help="Natural-language goal for VOICE GUY"),
    agent_id: str = typer.Option("voice_guy_core", "--agent", "-a", help="Voice Agent ID"),
    attach: Optional[Path] = typer.Option(None, "--attach", "-f", help="Optional audio/video file to clone, transcribe, or dub"),
    no_speak: bool = typer.Option(False, "--no-speak", help="Disable spoken TTS confirmation"),
) -> None:
    """Run an autonomous multi-step voice production task via VOICE GUY."""
    res = asyncio.run(
        run_agent_turn_async(
            agent_id=agent_id,
            message=prompt,
            attached_file_path=attach,
            attached_file_name=attach.name if attach else "",
            speak_reply=not no_speak,
        )
    )
    console.print(Panel(res["reply"], title=f"[bold]{res['agent_name']}[/bold]"))
    if res.get("steps"):
        t = Table(title="Agent Execution Trace")
        t.add_column("Tool", style="cyan")
        t.add_column("Detail")
        for s in res["steps"]:
            t.add_row(s["tool"], s["detail"])
        console.print(t)
    if res.get("artifacts"):
        for art in res["artifacts"]:
            console.print(f"[green]Artifact:[/green] {art.get('title')} -> {art.get('audio_url') or art.get('type')}")


@app.command()
def tts(
    text: str = typer.Argument(..., help="Text to synthesize into speech"),
    voice: str = typer.Option("en-US-AndrewMultilingualNeural", "--voice", "-v", help="Voice ID or ElevenLabs name (e.g. Adam, Rachel, clone_...)"),
    out: Path = typer.Option(Path("voice_guy_out.mp3"), "--out", "-o", help="Output audio path"),
    speed: float = typer.Option(1.0, "--speed", help="Speaking speed (0.5 - 2.0)"),
    pitch: float = typer.Option(0.0, "--pitch", help="Pitch offset in semitones (-8 to +8)"),
    expression: str = typer.Option("neutral", "--expression", "-e", help="neutral | dramatic | cheerful | excited | whisper | calm | sad | storyteller | angry"),
    engine: str = typer.Option("auto", "--engine", help="auto | edge-tts | kokoro"),
) -> None:
    """Synthesize expressive speech from text (supports inline tags like [whisper], [laughs], [pause])."""
    fmt = out.suffix.lstrip(".").lower() or "mp3"
    res = asyncio.run(
        synthesize_speech_async(
            text=text,
            voice_id=voice,
            output_format=fmt,
            speed=speed,
            pitch_semitones=pitch,
            expression=expression,
            engine=engine,
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(res["audio_path"], out)
    console.print(f"[green]Saved[/green] {out} ({res['duration_sec']}s via {res['engine']}, expression={expression})")


@app.command()
def sfx(
    prompt: str = typer.Argument(..., help="Sound effect description (supports 'X followed by Y')"),
    duration: float = typer.Option(4.0, "--duration", "-d", help="Duration in seconds (0.5 - 22)"),
    out: Path = typer.Option(Path("sfx_out.mp3"), "--out", "-o", help="Output audio file (.mp3 or .wav)"),
    engine: str = typer.Option("auto", "--engine", help="auto | neural"),
) -> None:
    """Generate a 44.1 kHz stereo sound effect from a text prompt."""
    ext = out.suffix.lstrip(".").lower() or "mp3"
    out.parent.mkdir(parents=True, exist_ok=True)
    wav_tmp = out if ext == "wav" else out.with_suffix(".tmp.wav")
    meta = generate_sound_effect(prompt, wav_tmp, duration_seconds=duration, engine=engine)
    if ext != "wav":
        convert_audio(wav_tmp, out, output_format=ext)
        wav_tmp.unlink(missing_ok=True)
    console.print(
        f"[green]Saved SFX[/green] {out} ({meta['duration_sec']}s, layers: {', '.join(meta['layers'])}, engine: {meta['engine']})"
    )


@app.command()
def isolate(
    media: Path = typer.Argument(..., help="Noisy audio or video file to isolate vocals from"),
    out: Path = typer.Option(Path("isolated_vocals.mp3"), "--out", "-o", help="Output clean audio path"),
    strength: float = typer.Option(0.85, "--strength", help="Noise reduction strength (0.3 - 1.0)"),
) -> None:
    """Isolate clean vocals by removing background noise and music."""
    from voice_guy.engines.isolator import isolate_voice

    fmt = out.suffix.lstrip(".").lower() or "mp3"
    res = isolate_voice(media, output_format=fmt, strength=strength)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(res["audio_path"], out)
    console.print(f"[green]Isolated vocals saved to[/green] {out} ({res['duration_sec']}s via {res['engine']})")


@app.command()
def s2s(
    audio: Path = typer.Argument(..., help="Source spoken audio clip"),
    voice: str = typer.Option(..., "--voice", "-v", help="Target voice ID (built-in, offline, or cloned)"),
    out: Path = typer.Option(Path("voice_changed.mp3"), "--out", "-o", help="Output audio path"),
    expression: str = typer.Option("neutral", "--expression", "-e"),
) -> None:
    """Speech-to-Speech Voice Changer: convert speech into another voice preserving timing."""
    from voice_guy.engines.isolator import speech_to_speech_async

    fmt = out.suffix.lstrip(".").lower() or "mp3"
    res = asyncio.run(
        speech_to_speech_async(
            src_audio=audio,
            target_voice_id=voice,
            output_format=fmt,
            expression=expression,
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(res["audio_path"], out)
    console.print(f"[green]Converted voice saved to[/green] {out} ({res['duration_sec']}s -> {res['voice_name']})")


@app.command()
def qc(
    media: Path = typer.Argument(..., help="Audio or video file to inspect"),
) -> None:
    """Run Senior Sound Engineer EBU R128 loudness, True Peak, SNR, and spectral QC inspection."""
    from voice_guy.engines.mastering import analyze_audio_qc

    rep = analyze_audio_qc(media)
    t = Table(title=f"VOICE GUY Sound Engineer QC — {media.name}")
    t.add_column("Metric", style="bold")
    t.add_column("Value")
    t.add_row("Integrated Loudness", f"{rep['integrated_lufs']} LUFS (LRA {rep['lra_lu']} LU)")
    t.add_row("True Peak", f"{rep['true_peak_dbtp']} dBTP")
    t.add_row("RMS / Crest Factor", f"{rep['rms_dbfs']} dBFS / {rep['crest_factor_db']} dB")
    t.add_row("Noise Floor / SNR", f"{rep['noise_floor_dbfs']} dBFS / {rep['snr_db']} dB")
    t.add_row("Broadcast / ACX Compliant", f"{rep['broadcast_compliant']} / {rep['acx_compliant']}")
    console.print(t)
    for note in rep["engineer_notes"]:
        console.print(f"• {note}")


@app.command()
def master(
    media: Path = typer.Argument(..., help="Audio file to master"),
    preset: str = typer.Option("podcast_broadcast", "--preset", "-p", help="podcast_broadcast | cinema_trailer | audiobook_acx | indian_cinema_dub | social_reels | radio_voiceover"),
    out: Path = typer.Option(Path("mastered_out.mp3"), "--out", "-o", help="Mastered output path"),
) -> None:
    """Apply a broadcast Sound Engineer mastering chain (EQ, de-ess, compression, EBU R128)."""
    from voice_guy.engines.mastering import master_audio_pro

    fmt = out.suffix.lstrip(".").lower() or "mp3"
    res = master_audio_pro(media, preset=preset, output_format=fmt)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(res["audio_path"], out)
    b, a = res["before_qc"], res["after_qc"]
    console.print(
        f"[green]Mastered ({preset})[/green] {out} | "
        f"LUFS: {b['integrated_lufs']} → [bold]{a['integrated_lufs']}[/bold] | "
        f"True Peak: {a['true_peak_dbtp']} dBTP"
    )


@app.command()
def stt(
    media: Path = typer.Argument(..., help="Audio or video file to transcribe"),
    model: str = typer.Option("tiny", "--model", "-m", help="Whisper size: tiny | base | small | medium | large-v3"),
    language: Optional[str] = typer.Option(None, "--lang", "-l", help="Language code (auto if omitted)"),
    diarize: bool = typer.Option(False, "--diarize", help="Identify multiple speakers (Speaker 1, Speaker 2, ...)"),
    fmt: str = typer.Option("txt", "--format", "-f", help="txt | srt | vtt | json"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Optional output file path"),
) -> None:
    """Transcribe audio or video into text, SRT, VTT, or word-timestamped JSON."""
    res = transcribe_media(media, language=language, model_size=model, word_timestamps=True, diarize=diarize)
    f = fmt.lower()
    if f == "srt":
        payload = res["srt"]
    elif f == "vtt":
        payload = res["vtt"]
    elif f == "json":
        payload = json.dumps(res, indent=2)
    else:
        payload = res["text"]

    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
        console.print(f"[green]Saved transcript[/green] {out} ({res['language_code']}, {res['duration_sec']}s)")
    else:
        console.print(payload)


@app.command()
def dub(
    media: Path = typer.Argument(..., help="Audio or video file to auto-dub"),
    target: str = typer.Option(..., "--target", "-t", help="Target language code (e.g. es, hi, fr, ja, ta)"),
    source: str = typer.Option("auto", "--source", "-s", help="Source language code or auto"),
    voice: str = typer.Option("", "--voice", "-v", help="Optional voice ID"),
    clone_voice: bool = typer.Option(False, "--clone", help="Preserve original speaker vocal profile"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Output path for dubbed media"),
) -> None:
    """Auto-dub an audio or video file into another language."""
    info = get_media_info(media)
    job = db.create_dubbing_job(
        name=media.name,
        source_path=str(media.resolve()),
        is_video=info.has_video,
        source_lang=source,
        target_lang=target,
        voice_id=voice,
        clone_voice=clone_voice,
    )
    done = asyncio.run(run_dubbing_job_async(job["dubbing_id"]))
    if out and done.get("output_path"):
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(done["output_path"], out)
        console.print(f"[green]Dubbed media saved to[/green] {out}")
    else:
        console.print(f"[green]Dubbed media ready:[/green] {done.get('output_path')}")
    console.print(f"[cyan]Translated SRT:[/cyan] {done.get('srt_path')}")


@voices_app.command("list")
def voices_list(
    search: str = typer.Option("", "--search", "-q"),
    language: str = typer.Option("", "--lang", "-l"),
    category: str = typer.Option("", "--category", "-c", help="cloned | offline | premade"),
    limit: int = typer.Option(40, "--limit", "-n"),
) -> None:
    """List available voices."""
    voices = asyncio.run(list_all_voices_async(search=search, language=language, category=category))
    table = Table(title=f"VOICE GUY Library ({len(voices)} matched)")
    table.add_column("Voice ID", style="cyan")
    table.add_column("Name", style="bold")
    table.add_column("Category")
    table.add_column("Gender")
    table.add_column("Engine")
    for v in voices[:limit]:
        table.add_row(
            v["voice_id"],
            v["name"],
            v["category"],
            str((v.get("labels") or {}).get("gender", "")),
            v.get("engine", ""),
        )
    console.print(table)


@clone_app.command("create")
def clone_create(
    name: str = typer.Option(..., "--name", "-n", help="Name for the cloned voice"),
    sample: list[Path] = typer.Option(..., "--sample", "-s", help="One or more reference audio files"),
    description: str = typer.Option("", "--desc", "-d", help="Optional description"),
) -> None:
    """Instantly clone a voice from reference audio sample(s)."""
    profile = analyze_voice_samples(sample)
    voice_dir = settings.voices_dir / f"cli_{name.lower().replace(' ', '_')}"
    voice_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for idx, p in enumerate(sample):
        dst = voice_dir / f"sample_{idx}{p.suffix or '.wav'}"
        shutil.copy2(p, dst)
        saved.append(str(dst))
    rec = db.create_cloned_voice(
        name=name,
        description=description,
        labels={"source": "cli"},
        sample_paths=saved,
        profile=profile,
        preview_path=saved[0],
        engine=profile.get("active_engine", "voice-guy-vc"),
    )
    console.print(
        f"[green]Cloned voice created![/green] ID: [cyan]{rec['voice_id']}[/cyan] "
        f"({profile['gender_estimate']}, F0={profile['median_f0_hz']} Hz, engine={rec['engine']})"
    )


@clone_app.command("delete")
def clone_delete(voice_id: str = typer.Argument(..., help="Cloned voice_id to delete")) -> None:
    """Delete a cloned voice."""
    if db.delete_cloned_voice(voice_id):
        console.print(f"[green]Deleted[/green] {voice_id}")
    else:
        console.print(f"[red]Voice not found:[/red] {voice_id}")
        raise typer.Exit(1)


@agents_app.command("list")
def agents_list() -> None:
    """List configured Conversational Voice Agents."""
    table = Table(title="VOICE GUY Personas")
    table.add_column("Agent ID", style="cyan")
    table.add_column("Name", style="bold")
    table.add_column("Role")
    table.add_column("Voice")
    for a in db.list_voice_agents():
        table.add_row(a["agent_id"], a["name"], a["role"], a["voice_id"])
    console.print(table)


@studio_app.command("render")
def studio_render(
    script_json: Path = typer.Argument(..., help="JSON file with list of {speaker_name, voice_id, text, pause_ms}"),
    out: Path = typer.Option(Path("podcast_master.mp3"), "--out", "-o"),
    name: str = typer.Option("CLI Studio Episode", "--name"),
) -> None:
    """Render a multi-speaker podcast/audiobook script from JSON."""
    blocks = json.loads(script_json.read_text(encoding="utf-8"))
    proj = db.create_studio_project(name=name)
    db.save_studio_blocks(proj["project_id"], blocks)
    res = asyncio.run(render_studio_project_async(proj["project_id"], output_format=out.suffix.lstrip(".") or "mp3"))
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(res["audio_path"], out)
    console.print(f"[green]Rendered studio episode:[/green] {out} ({res['duration_sec']}s)")
    console.print(f"[cyan]Subtitles:[/cyan] {res['srt_path']}")


@app.command()
def status() -> None:
    """Show hardware, active AI engines, and Ollama connectivity."""
    diag = get_system_diagnostics()
    ollama = asyncio.run(detect_ollama_model())
    table = Table(title=f"{__app_name__} v{__version__} Diagnostics")
    table.add_column("Component", style="bold")
    table.add_column("Status")
    hw = diag["hardware"]
    table.add_row("Hardware", f"{hw['device'].upper()} ({hw['device_name']}, {hw['cpu_count']} cores)")
    table.add_row("FFmpeg", "Ready" if hw["ffmpeg"] else "Missing")
    table.add_row("TTS (Edge-TTS)", "Ready (300+ multilingual voices)")
    table.add_row("TTS (Kokoro Offline)", "Installed" if diag["engines"]["tts_kokoro"]["available"] else "Not installed")
    table.add_row("Voice Cloning", f"Active: {diag['engines']['voice_cloning']['active']}")
    table.add_row("STT (Scribe)", f"Faster-Whisper ({hw['whisper_compute_type']})")
    table.add_row("Sound Effects", "Procedural 44.1kHz Stereo DSP" + (" + AudioLDM2" if diag["engines"]["sfx"]["neural_audioldm2"] else ""))
    table.add_row("Agent Brain", f"Built-in Planner + Ollama ({ollama})" if ollama else "Built-in Autonomous Planner")
    table.add_row("Data Dir", diag["data_dir"])
    console.print(table)


@app.command("install-neural")
def install_neural(
    backend: str = typer.Argument(..., help="kokoro | chatterbox | f5 | xtts | audioldm2"),
) -> None:
    """Install optional heavy neural GPU/CPU engines into the current Python environment."""
    pkg_map = {
        "kokoro": ["kokoro-onnx"],
        "chatterbox": ["chatterbox-tts"],
        "f5": ["f5-tts"],
        "xtts": ["coqui-tts"],
        "audioldm2": ["diffusers", "transformers", "accelerate", "torch"],
    }
    key = backend.lower().strip()
    if key not in pkg_map:
        console.print(f"[red]Unknown backend '{backend}'. Choose from: {', '.join(pkg_map)}[/red]")
        raise typer.Exit(1)
    pkgs = pkg_map[key]
    console.print(f"Installing neural backend [cyan]{key}[/cyan]: {' '.join(pkgs)} ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", *pkgs])
    console.print(f"[green]Installed {key}! Restart `voice-guy serve` to activate it.[/green]")


if __name__ == "__main__":
    app()
