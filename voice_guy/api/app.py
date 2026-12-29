"""FastAPI web server for VOICE GUY — Autonomous Voice Agents + ElevenLabs-compatible REST API."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

import logging
import time

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from voice_guy import __app_name__, __version__
from voice_guy.agent.orchestrator import detect_ollama_model, run_agent_turn_async
from voice_guy.api.schemas import (
    AgentCreateRequest,
    AgentTextTurnRequest,
    AgentUpdateRequest,
    SFXRequest,
    StudioBlocksSaveRequest,
    StudioProjectCreate,
    StudioProjectUpdate,
    StudioRenderRequest,
    TTSRequest,
)
from voice_guy.audio_utils import (
    compute_waveform_peaks,
    convert_audio,
    get_media_info,
    normalize_output_format,
)
from voice_guy.config import settings
from voice_guy.db import db
from voice_guy.engines.dubbing import SUPPORTED_DUB_LANGUAGES, run_dubbing_job_async
from voice_guy.engines.isolator import isolate_voice, speech_to_speech_async
from voice_guy.engines.registry import (
    get_system_diagnostics,
    list_all_voices_async,
    synthesize_speech_async,
)
from voice_guy.engines.sfx_engine import generate_sound_effect
from voice_guy.engines.stt_whisper import transcribe_media
from voice_guy.engines.studio import render_studio_block_async, render_studio_project_async
from voice_guy.engines.voice_clone import analyze_voice_samples
from voice_guy.security import (
    get_allowed_origins,
    get_max_upload_bytes,
    is_auth_enabled,
    rate_limiter,
    validate_and_save_upload,
    verify_api_key_if_configured,
)

logger = logging.getLogger("voice_guy.api")
WEB_DIR = Path(__file__).resolve().parent.parent / "web"

app = FastAPI(
    title=f"{__app_name__} API",
    description="Free, open-source autonomous AI Voice Agent & drop-in ElevenLabs-compatible REST API.",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "xi-api-key", "X-API-Key"],
    expose_headers=[
        "X-History-Item-Id",
        "X-Engine",
        "X-Duration-Sec",
        "X-SFX-Layers",
        "X-Resolved-Voice",
        "X-Detected-Language",
        "X-Expression",
        "Retry-After",
    ],
)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next: Any) -> Any:
    path = request.url.path
    # Protect all /v1/* API routes with rate limiting & optional API key auth
    if path.startswith("/v1/") and request.method != "OPTIONS":
        allowed, retry_after = rate_limiter.check(request)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": f"Too many requests. Please slow down and try again in {retry_after} seconds."
                },
                headers={"Retry-After": str(retry_after)},
            )
        try:
            verify_api_key_if_configured(request)
        except HTTPException as auth_exc:
            return JSONResponse(status_code=auth_exc.status_code, content={"detail": auth_exc.detail})

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), geolocation=()")
    return response


@app.exception_handler(Exception)
async def safe_unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal processing error occurred. Please check your input and try again."},
    )


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

SAMPLES_DIR = Path(__file__).resolve().parent.parent.parent / "samples"
if SAMPLES_DIR.exists():
    app.mount("/samples/files", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")


async def _save_upload(upload: UploadFile, directory: Path, prefix: str = "up") -> Path:
    return await validate_and_save_upload(upload, directory, prefix=prefix)


# ==============================================================================
# Web UI & Health
# ==============================================================================


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_index() -> HTMLResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>VOICE GUY API is running</h1><p>Open /docs for API reference.</p>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/samples", response_class=HTMLResponse, include_in_schema=False)
async def serve_audio_samples() -> HTMLResponse:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.exists():
        return HTMLResponse("<h1>No audio samples generated yet</h1>")
    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    groups: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        groups.setdefault(it["group"], []).append(it)

    sections = []
    for group, cards in groups.items():
        card_html = []
        for it in cards:
            url = f"/samples/files/{it['slug']}.mp3"
            card_html.append(
                f"""<div class="sample-card">
                  <div class="sample-top">
                    <div>
                      <div class="sample-title">{it['title']}</div>
                      <div class="sample-meta"><code>{it['voice']}</code> &middot; expression: <strong>{it['expression']}</strong> &middot; {it['duration']}s</div>
                    </div>
                    <a class="dl-btn" href="{url}" download="{it['slug']}.mp3">Download MP3</a>
                  </div>
                  <p class="sample-text">{it['text']}</p>
                  <audio controls preload="metadata" src="{url}"></audio>
                </div>"""
            )
        sections.append(f'<section class="group-section"><h2>{group}</h2><div class="grid">{"".join(card_html)}</div></section>')

    return HTMLResponse(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VOICE GUY — Native Language, Expression &amp; Cloning Audio Samples</title>
  <style>
    :root {{ --bg:#FAF9F6; --card:#FFFFFF; --subtle:#F3F1EC; --border:#E5E2DA; --ink:#141413; --muted:#696760; --accent:#C85A32; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; padding:24px 20px 48px; background:var(--bg); color:var(--ink); font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; line-height:1.5; }}
    .wrap {{ max-width:1100px; margin:0 auto; }}
    header {{ border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:24px; display:flex; justify-content:space-between; align-items:flex-end; gap:14px; flex-wrap:wrap; }}
    h1 {{ margin:0; font-size:21px; letter-spacing:-0.02em; }}
    .sub {{ margin:4px 0 0; color:var(--muted); font-size:13px; }}
    .actions {{ display:flex; align-items:center; gap:10px; }}
    .tag {{ background:#E9F6EF; color:#227A4E; font-size:12px; font-weight:600; padding:5px 11px; border-radius:999px; }}
    .back-btn {{ text-decoration:none; background:var(--ink); color:#fff; font-size:12.5px; font-weight:600; padding:7px 13px; border-radius:8px; }}
    .group-section {{ margin-bottom:28px; }}
    h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); margin:0 0 12px; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(310px, 1fr)); gap:14px; }}
    .sample-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; display:flex; flex-direction:column; gap:10px; }}
    .sample-top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }}
    .sample-title {{ font-weight:650; font-size:14.5px; }}
    .sample-meta {{ font-size:12px; color:var(--muted); margin-top:2px; }}
    .sample-meta code {{ background:var(--subtle); padding:1px 5px; border-radius:4px; font-size:11px; }}
    .sample-text {{ margin:0; font-size:13.5px; color:#2F2E2B; }}
    audio {{ width:100%; height:36px; }}
    .dl-btn {{ text-decoration:none; font-size:11.5px; font-weight:600; color:var(--ink); border:1px solid var(--border); padding:4px 9px; border-radius:7px; background:var(--subtle); white-space:nowrap; }}
    .dl-btn:hover {{ border-color:var(--ink); }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>VOICE GUY &mdash; Native Language, Expression &amp; Cloning Audio Samples</h1>
        <p class="sub">Real MP3 samples generated by VOICE GUY covering 10 Indian native languages, 4 emotional expressions, and multilingual voice cloning.</p>
      </div>
      <div class="actions">
        <span class="tag">{len(items)} Playable MP3s</span>
        <a class="back-btn" href="/">Open VOICE GUY Studio</a>
      </div>
    </header>
    {"".join(sections)}
  </div>
</body>
</html>"""
    )


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "app": __app_name__, "version": __version__}


@app.get("/v1/system/status")
async def system_status() -> dict[str, Any]:
    diag = get_system_diagnostics()
    ollama_model = await detect_ollama_model()
    diag["agent_brain"] = {
        "builtin_autonomous_planner": True,
        "ollama_connected": ollama_model is not None,
        "ollama_model": ollama_model,
    }
    diag["security"] = {
        "api_auth_enabled": is_auth_enabled(),
        "cors_locked_origins": get_allowed_origins(),
        "rate_limiting": True,
        "upload_magic_byte_validation": True,
        "max_upload_mb": get_max_upload_bytes() // (1024 * 1024),
        "voice_cloning_consent_guardrail": True,
        "ai_provenance_watermarking": True,
    }
    diag["supported_dub_languages"] = SUPPORTED_DUB_LANGUAGES
    return diag


@app.get("/v1/models")
async def list_models() -> list[dict[str, Any]]:
    """ElevenLabs-compatible /v1/models list."""
    return [
        {
            "model_id": "voice_guy_multilingual_v2",
            "name": "VOICE GUY Multilingual v2 (Hybrid Free)",
            "can_do_text_to_speech": True,
            "can_do_voice_conversion": True,
            "languages": SUPPORTED_DUB_LANGUAGES,
        },
        {
            "model_id": "kokoro_82m_offline",
            "name": "Kokoro-82M ONNX (100% Offline Local)",
            "can_do_text_to_speech": True,
            "can_do_voice_conversion": False,
            "languages": [{"code": "en", "name": "English"}],
        },
        {
            "model_id": "scribe_v1_whisper",
            "name": "VOICE GUY Scribe (Faster-Whisper)",
            "can_do_text_to_speech": False,
            "can_do_voice_conversion": False,
            "languages": SUPPORTED_DUB_LANGUAGES,
        },
    ]


# ==============================================================================
# VOICE GUY — Autonomous Console & Conversational Voice Agents
# ==============================================================================


@app.get("/v1/agents")
async def list_agents() -> dict[str, Any]:
    return {"agents": db.list_voice_agents()}


@app.post("/v1/agents")
async def create_agent(req: AgentCreateRequest) -> dict[str, Any]:
    return db.create_voice_agent(
        name=req.name,
        role=req.role,
        system_prompt=req.system_prompt,
        first_message=req.first_message,
        voice_id=req.voice_id,
        speed=req.speed,
        pitch=req.pitch,
        language=req.language,
        knowledge=req.knowledge,
    )


@app.get("/v1/agents/{agent_id}")
async def get_agent(agent_id: str) -> dict[str, Any]:
    agent = db.get_voice_agent(agent_id)
    if not agent:
        raise HTTPException(status_code=404, detail="Voice agent not found.")
    return agent


@app.patch("/v1/agents/{agent_id}")
async def update_agent(agent_id: str, req: AgentUpdateRequest) -> dict[str, Any]:
    updated = db.update_voice_agent(agent_id, **req.model_dump(exclude_none=True))
    if not updated:
        raise HTTPException(status_code=404, detail="Voice agent not found.")
    return updated


@app.delete("/v1/agents/{agent_id}")
async def delete_agent(agent_id: str) -> dict[str, Any]:
    if agent_id == "voice_guy_core":
        raise HTTPException(status_code=400, detail="Cannot delete the core VOICE GUY Producer.")
    if not db.delete_voice_agent(agent_id):
        raise HTTPException(status_code=404, detail="Voice agent not found.")
    return {"status": "ok", "agent_id": agent_id}


@app.get("/v1/agents/{agent_id}/messages")
async def get_agent_messages(
    agent_id: str,
    session_id: str = Query(default="default"),
) -> dict[str, Any]:
    return {"messages": db.list_agent_messages(agent_id, session_id=session_id)}


@app.delete("/v1/agents/{agent_id}/messages")
async def clear_agent_messages(
    agent_id: str,
    session_id: str = Query(default="default"),
) -> dict[str, Any]:
    db.clear_agent_session(agent_id, session_id=session_id)
    return {"status": "ok"}


@app.post("/v1/agents/{agent_id}/converse")
async def converse_with_agent(
    agent_id: str,
    message: str = Form(default=""),
    session_id: str = Form(default="default"),
    speak_reply: bool = Form(default=True),
    audio: UploadFile | None = File(default=None),
    attachment: UploadFile | None = File(default=None),
) -> dict[str, Any]:
    """Talk or type to an VOICE GUY agent, optionally attaching audio/video for autonomous execution."""
    user_audio_path: Path | None = None
    attached_path: Path | None = None
    attached_name = ""

    try:
        if audio is not None and audio.filename:
            user_audio_path = await _save_upload(audio, settings.uploads_dir, prefix="mic")
        if attachment is not None and attachment.filename:
            attached_path = await _save_upload(attachment, settings.uploads_dir, prefix="att")
            attached_name = attachment.filename

        return await run_agent_turn_async(
            agent_id=agent_id,
            message=message,
            session_id=session_id,
            attached_file_path=attached_path,
            attached_file_name=attached_name,
            user_audio_path=user_audio_path,
            speak_reply=speak_reply,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if user_audio_path is not None:
            user_audio_path.unlink(missing_ok=True)


@app.post("/v1/agents/{agent_id}/chat")
async def chat_with_agent_json(agent_id: str, req: AgentTextTurnRequest) -> dict[str, Any]:
    """JSON convenience endpoint for calling VOICE GUY from scripts and apps."""
    try:
        return await run_agent_turn_async(
            agent_id=agent_id,
            message=req.message,
            session_id=req.session_id,
            speak_reply=req.speak_reply,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ==============================================================================
# Voices & Instant Voice Cloning (ElevenLabs-Compatible)
# ==============================================================================


@app.get("/v1/voices")
async def get_voices(
    search: str = Query(default=""),
    language: str = Query(default=""),
    category: str = Query(default=""),
    gender: str = Query(default=""),
) -> dict[str, Any]:
    voices = await list_all_voices_async(
        search=search, language=language, category=category, gender=gender
    )
    return {"voices": voices, "total": len(voices)}


@app.get("/v1/voices/{voice_id}")
async def get_voice(voice_id: str) -> dict[str, Any]:
    cloned = db.get_cloned_voice(voice_id)
    if cloned:
        return cloned
    voices = await list_all_voices_async()
    for v in voices:
        if v["voice_id"] == voice_id:
            return v
    raise HTTPException(status_code=404, detail=f"Voice '{voice_id}' not found.")


@app.get("/v1/voices/{voice_id}/preview")
async def get_voice_preview(voice_id: str) -> FileResponse:
    cloned = db.get_cloned_voice(voice_id)
    if cloned and cloned.get("preview_path") and Path(cloned["preview_path"]).exists():
        return FileResponse(cloned["preview_path"])
    # Synthesize a crisp short preview on the fly
    res = await synthesize_speech_async(
        text="Hello! This is a voice preview inside VOICE GUY.",
        voice_id=voice_id,
        output_format="mp3",
        save_history=False,
    )
    return FileResponse(res["audio_path"], media_type="audio/mpeg")


@app.post("/v1/voices/add")
async def add_cloned_voice(
    name: str = Form(...),
    description: str = Form(default=""),
    labels: str = Form(default="{}"),
    consent_confirmed: bool = Form(default=True),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    """ElevenLabs-compatible Instant Voice Cloning endpoint (`/v1/voices/add`) with consent guardrail."""
    if not consent_confirmed:
        raise HTTPException(
            status_code=400,
            detail="Voice cloning requires explicit confirmation that you own or have permission to clone this voice.",
        )
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one audio sample.")

    voice_dir = settings.voices_dir / f"v_{uuid.uuid4().hex[:10]}"
    voice_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for idx, f in enumerate(files):
        p = await _save_upload(f, voice_dir, prefix=f"sample{idx}")
        saved_paths.append(p)

    try:
        parsed_labels = json.loads(labels) if labels else {}
        if not isinstance(parsed_labels, dict):
            parsed_labels = {}
    except Exception:
        parsed_labels = {}
    parsed_labels["consent_confirmed"] = "true"
    parsed_labels["consent_ts"] = str(int(time.time()))

    try:
        profile = await asyncio.to_thread(analyze_voice_samples, saved_paths)
    except Exception:
        logger.exception("Voice sample analysis failed")
        raise HTTPException(status_code=400, detail="Could not analyze the uploaded voice sample. Please provide a clean audio recording.")

    record = db.create_cloned_voice(
        name=name.strip()[:100],
        description=description.strip()[:500],
        labels=parsed_labels,
        sample_paths=[str(p) for p in saved_paths],
        profile=profile,
        preview_path=str(saved_paths[0]),
        engine=profile.get("active_engine", "voice-guy-vc"),
    )
    return {
        "voice_id": record["voice_id"],
        "requires_verification": False,
        "voice": record,
    }


@app.delete("/v1/voices/{voice_id}")
async def delete_voice(voice_id: str) -> dict[str, Any]:
    if not db.delete_cloned_voice(voice_id):
        raise HTTPException(status_code=404, detail="Cloned voice not found.")
    return {"status": "ok", "voice_id": voice_id}


# ==============================================================================
# Text-to-Speech (ElevenLabs-Compatible)
# ==============================================================================


@app.post("/v1/text-to-speech/{voice_id}")
async def text_to_speech(
    voice_id: str,
    req: TTSRequest,
    output_format: str | None = Query(default=None),
) -> FileResponse:
    fmt = output_format or req.output_format or "mp3"
    try:
        res = await synthesize_speech_async(
            text=req.text,
            voice_id=voice_id,
            output_format=fmt,
            speed=req.voice_settings.speed,
            pitch_semitones=req.voice_settings.pitch,
            stability=req.voice_settings.stability,
            similarity_boost=req.voice_settings.similarity_boost,
            style=req.voice_settings.style,
            expression=req.voice_settings.expression,
            language=req.language_code,
            engine=req.engine,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    headers = {
        "X-History-Item-Id": str(res.get("history_item_id") or ""),
        "X-Engine": str(res.get("engine") or ""),
        "X-Duration-Sec": str(res.get("duration_sec") or 0),
        "X-Resolved-Voice": str(res.get("resolved_voice") or ""),
        "X-Detected-Language": str(res.get("detected_language") or ""),
        "X-Expression": str(res.get("expression") or "neutral"),
    }
    return FileResponse(
        res["audio_path"],
        media_type=res["mime_type"],
        filename=f"voice_guy_{res['history_item_id']}.{res['output_format']}",
        headers=headers,
    )


@app.post("/v1/text-to-speech/{voice_id}/stream")
async def text_to_speech_stream(
    voice_id: str,
    req: TTSRequest,
    output_format: str | None = Query(default=None),
) -> StreamingResponse:
    fmt = output_format or req.output_format or "mp3"
    res = await synthesize_speech_async(
        text=req.text,
        voice_id=voice_id,
        output_format=fmt,
        speed=req.voice_settings.speed,
        pitch_semitones=req.voice_settings.pitch,
        stability=req.voice_settings.stability,
        similarity_boost=req.voice_settings.similarity_boost,
        style=req.voice_settings.style,
        expression=req.voice_settings.expression,
        language=req.language_code,
        engine=req.engine,
    )
    file_path = Path(res["audio_path"])

    def _iterfile():
        with file_path.open("rb") as f:
            while chunk := f.read(32768):
                yield chunk

    headers = {
        "X-History-Item-Id": str(res.get("history_item_id") or ""),
        "X-Engine": str(res.get("engine") or ""),
        "X-Duration-Sec": str(res.get("duration_sec") or 0),
        "X-Resolved-Voice": str(res.get("resolved_voice") or ""),
        "X-Detected-Language": str(res.get("detected_language") or ""),
        "X-Expression": str(res.get("expression") or "neutral"),
    }
    return StreamingResponse(_iterfile(), media_type=res["mime_type"], headers=headers)


# ==============================================================================
# Sound Effects Generation (ElevenLabs-Compatible)
# ==============================================================================


@app.post("/v1/sound-generation")
async def sound_generation(req: SFXRequest) -> FileResponse:
    if settings.auto_quality_loop and req.engine != "neural":
        from voice_guy.engines.quality_loop import auto_tune_sfx_output

        res = await asyncio.to_thread(
            auto_tune_sfx_output,
            req.text,
            float(req.duration_seconds or 4.0),
            float(req.prompt_influence),
            -16.0,
            settings.quality_loop_target_score,
            3,
            req.output_format,
            True,
        )
        headers = {
            "X-History-Item-Id": str(res["history_item_id"] or ""),
            "X-Engine": str(res["engine"]),
            "X-Duration-Sec": str(res["duration_sec"]),
            "X-SFX-Layers": ",".join(res.get("layers", [])),
            "X-Quality-Score": str(res["quality_score"]),
            "X-Tuning-Iterations": str(res["iterations_run"]),
            "X-Stereo-Width": str(res["stereo"]["stereo_width_ratio"]),
            "X-After-LUFS": str(res["qc"]["integrated_lufs"]),
            "X-True-Peak": str(res["qc"]["true_peak_dbtp"]),
        }
        return FileResponse(
            res["audio_path"],
            media_type=res["mime_type"],
            filename=f"sfx_{res['history_item_id']}.{res['output_format']}",
            headers=headers,
        )

    ext, mime = normalize_output_format(req.output_format)
    uid = uuid.uuid4().hex[:10]
    wav_path = settings.audio_dir / f"sfx_{uid}.wav"
    final_path = settings.audio_dir / f"sfx_{uid}.{ext}"

    try:
        meta = await asyncio.to_thread(
            generate_sound_effect,
            req.text,
            wav_path,
            req.duration_seconds,
            req.prompt_influence,
            req.engine,
        )
        if ext == "wav":
            wav_path.replace(final_path)
        else:
            convert_audio(wav_path, final_path, output_format=req.output_format)
            wav_path.unlink(missing_ok=True)
    except Exception as exc:
        wav_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    hist = db.add_history_item(
        item_type="sfx",
        title=f"SFX: {req.text[:48]}",
        text=req.text,
        voice_id="sfx",
        voice_name=", ".join(meta.get("layers", [])),
        engine=meta.get("engine", "voice-guy-sfx-cinema-dsp"),
        audio_path=str(final_path),
        duration_sec=meta.get("duration_sec", 0.0),
        output_format=ext,
        metadata=meta,
    )
    headers = {
        "X-History-Item-Id": hist["history_item_id"],
        "X-Engine": str(meta.get("engine", "")),
        "X-Duration-Sec": str(meta.get("duration_sec", 0)),
        "X-SFX-Layers": ",".join(meta.get("layers", [])),
    }
    return FileResponse(
        str(final_path),
        media_type=mime,
        filename=f"sfx_{hist['history_item_id']}.{ext}",
        headers=headers,
    )


# ==============================================================================
# Speech-to-Text / Scribe (ElevenLabs-Compatible)
# ==============================================================================


@app.post("/v1/speech-to-text")
async def speech_to_text(
    file: UploadFile = File(...),
    language_code: str | None = Form(default=None),
    model_id: str = Form(default="tiny"),
    timestamps_granularity: str = Form(default="word"),
    diarize: bool = Form(default=False),
    response_format: str = Form(default="json"),
) -> Any:
    saved = await _save_upload(file, settings.uploads_dir, prefix="stt")
    model_map = {
        "scribe_v1": "base",
        "scribe_v1_whisper": "base",
        "tiny": "tiny",
        "base": "base",
        "small": "small",
        "medium": "medium",
        "large-v3": "large-v3",
    }
    whisper_size = model_map.get(model_id, "tiny")
    try:
        res = await asyncio.to_thread(
            transcribe_media,
            saved,
            language_code,
            whisper_size,
            timestamps_granularity != "none",
            diarize,
        )
    except Exception:
        logger.exception("Speech-to-text failed")
        raise HTTPException(status_code=500, detail="Transcription failed. Please upload a valid audio or video file.")
    finally:
        saved.unlink(missing_ok=True)

    db.add_history_item(
        item_type="stt",
        title=f"Transcript: {Path(file.filename or 'audio').name[:60]}",
        text=res["text"][:1000],
        voice_id=res["language_code"],
        voice_name=f"{res['language_code']} ({res['speakers_detected']} spk)" if diarize else res["language_code"],
        engine=res["engine"],
        duration_sec=res["duration_sec"],
        output_format=response_format,
        metadata={
            "word_count": len(res.get("words", [])),
            "segment_count": len(res.get("segments", [])),
            "diarized": diarize,
            "speakers_detected": res.get("speakers_detected", 1),
        },
    )

    fmt = response_format.lower()
    if fmt == "srt":
        return PlainTextResponse(res["srt"], media_type="text/plain")
    if fmt == "vtt":
        return PlainTextResponse(res["vtt"], media_type="text/vtt")
    if fmt == "txt":
        return PlainTextResponse(res["text"], media_type="text/plain")
    return res


# ==============================================================================
# Voice Isolator & Speech-to-Speech / Voice Changer (ElevenLabs-Compatible)
# ==============================================================================


@app.post("/v1/audio-isolation")
async def audio_isolation(
    audio: UploadFile = File(...),
    strength: float = Form(default=0.85),
    output_format: str = Form(default="mp3"),
) -> FileResponse:
    """ElevenLabs-compatible Voice Isolator endpoint (`/v1/audio-isolation`)."""
    saved = await _save_upload(audio, settings.uploads_dir, prefix="iso")
    try:
        res = await asyncio.to_thread(
            isolate_voice,
            saved,
            output_format,
            max(0.2, min(1.0, strength)),
            f"Isolated: {Path(audio.filename or 'audio').name[:48]}",
        )
    except Exception:
        logger.exception("Voice isolation failed")
        raise HTTPException(status_code=500, detail="Audio isolation failed. Please try another audio clip.")
    finally:
        saved.unlink(missing_ok=True)

    headers = {
        "X-History-Item-Id": str(res["history_item_id"]),
        "X-Engine": str(res["engine"]),
        "X-Duration-Sec": str(res["duration_sec"]),
    }
    return FileResponse(
        res["audio_path"],
        media_type=res["mime_type"],
        filename=f"isolated_{res['history_item_id']}.{res['output_format']}",
        headers=headers,
    )


@app.post("/v1/speech-to-speech/{voice_id}")
async def speech_to_speech(
    voice_id: str,
    audio: UploadFile = File(...),
    expression: str = Form(default="neutral"),
    similarity_boost: float = Form(default=0.80),
    style: float = Form(default=0.55),
    remove_background_noise: bool = Form(default=True),
    output_format: str = Form(default="mp3"),
) -> FileResponse:
    """ElevenLabs-compatible Speech-to-Speech Voice Changer (`/v1/speech-to-speech/{voice_id}`)."""
    saved = await _save_upload(audio, settings.uploads_dir, prefix="s2s")
    try:
        res = await speech_to_speech_async(
            src_audio=saved,
            target_voice_id=voice_id,
            output_format=output_format,
            expression=expression,
            similarity_boost=similarity_boost,
            style=style,
            remove_background_noise=remove_background_noise,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("Speech-to-speech failed")
        raise HTTPException(status_code=500, detail="Speech-to-speech conversion failed. Please verify the audio contains clear speech.")
    finally:
        saved.unlink(missing_ok=True)

    headers = {
        "X-History-Item-Id": str(res["history_item_id"]),
        "X-Engine": str(res["engine"]),
        "X-Duration-Sec": str(res["duration_sec"]),
        "X-Detected-Language": str(res["detected_language"]),
        "X-Expression": str(expression),
    }
    return FileResponse(
        res["audio_path"],
        media_type=res["mime_type"],
        filename=f"s2s_{res['history_item_id']}.{res['output_format']}",
        headers=headers,
    )


# ==============================================================================
# Senior Sound Engineer — Broadcast QC & Pro Mastering
# ==============================================================================


@app.get("/v1/mastering/presets")
async def list_mastering_presets() -> dict[str, Any]:
    from voice_guy.engines.mastering import MASTERING_PRESETS

    return {
        "presets": [
            {
                "id": k,
                "label": v["label"],
                "target_lufs": v["target_lufs"],
                "true_peak": v["true_peak"],
                "description": v["description"],
            }
            for k, v in MASTERING_PRESETS.items()
        ]
    }


@app.post("/v1/audio-qc")
async def audio_qc(audio: UploadFile = File(...)) -> dict[str, Any]:
    """Run Senior Sound Engineer EBU R128 loudness, True Peak, SNR, and spectral QC inspection."""
    from voice_guy.engines.mastering import analyze_audio_qc

    saved = await _save_upload(audio, settings.uploads_dir, prefix="qc")
    try:
        return await asyncio.to_thread(analyze_audio_qc, saved)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("Audio QC analysis failed")
        raise HTTPException(status_code=500, detail="Audio QC analysis failed.")
    finally:
        saved.unlink(missing_ok=True)


@app.post("/v1/mastering")
async def master_audio_endpoint(
    audio: UploadFile = File(...),
    preset: str = Form(default="podcast_broadcast"),
    output_format: str = Form(default="mp3"),
) -> FileResponse:
    """Apply a broadcast Sound Engineer mastering chain (EQ, de-ess, compression, EBU R128 loudnorm)."""
    from voice_guy.engines.mastering import master_audio_pro

    saved = await _save_upload(audio, settings.uploads_dir, prefix="mst")
    try:
        res = await asyncio.to_thread(
            master_audio_pro,
            saved,
            preset,
            output_format,
            f"Mastered ({preset}): {Path(audio.filename or 'audio').name[:40]}",
        )
    except Exception:
        logger.exception("Mastering failed")
        raise HTTPException(status_code=500, detail="Audio mastering failed.")
    finally:
        saved.unlink(missing_ok=True)

    headers = {
        "X-History-Item-Id": str(res["history_item_id"] or ""),
        "X-Engine": f"voice-guy-mastering-{res['preset']}",
        "X-Duration-Sec": str(res["duration_sec"]),
        "X-Before-LUFS": str(res["before_qc"]["integrated_lufs"]),
        "X-After-LUFS": str(res["after_qc"]["integrated_lufs"]),
        "X-True-Peak": str(res["after_qc"]["true_peak_dbtp"]),
    }
    return FileResponse(
        res["audio_path"],
        media_type=res["mime_type"],
        filename=f"mastered_{res['preset']}_{res['history_item_id']}.{res['output_format']}",
        headers=headers,
    )


@app.get("/v1/bgm/moods")
async def list_bgm_moods() -> dict[str, Any]:
    """List available royalty-free stereo BGM moods."""
    from voice_guy.engines.bgm_engine import BGM_MOODS

    return {"moods": [{"id": k, **v} for k, v in BGM_MOODS.items()]}


@app.post("/v1/bgm-generation")
async def generate_bgm_endpoint(
    prompt: str = Form(default="warm lofi podcast background music"),
    duration_seconds: float = Form(default=15.0),
    mood: str | None = Form(default=None),
    vocal_pocket: bool = Form(default=True),
    output_format: str = Form(default="mp3"),
) -> FileResponse:
    """Compose & self-tune a royalty-free 44.1 kHz stereo BGM track with a pre-carved vocal clarity pocket."""
    from voice_guy.engines.quality_loop import auto_tune_bgm_output

    res = await asyncio.to_thread(
        auto_tune_bgm_output,
        prompt,
        duration_seconds,
        mood,
        vocal_pocket,
        -16.0,
        settings.quality_loop_target_score,
        3,
        output_format,
        True,
    )
    headers = {
        "X-History-Item-Id": str(res["history_item_id"] or ""),
        "X-Engine": res["engine"],
        "X-BGM-Mood": res["mood"],
        "X-Duration-Sec": str(res["duration_sec"]),
        "X-Quality-Score": str(res["quality_score"]),
        "X-Tuning-Iterations": str(res["iterations_run"]),
        "X-Stereo-Width": str(res["stereo"]["stereo_width_ratio"]),
        "X-After-LUFS": str(res["qc"]["integrated_lufs"]),
        "X-True-Peak": str(res["qc"]["true_peak_dbtp"]),
    }
    return FileResponse(
        res["audio_path"],
        media_type=res["mime_type"],
        filename=f"bgm_{res['mood']}_{res['history_item_id']}.{res['output_format']}",
        headers=headers,
    )


@app.post("/v1/quality-loop/tts")
async def quality_loop_tts_endpoint(
    text: str = Form(...),
    voice_id: str = Form(default="en-IN-NeerjaExpressiveNeural"),
    language: str | None = Form(default=None),
    expression: str = Form(default="neutral"),
    style: float = Form(default=0.55),
    target_lufs: float = Form(default=-16.0),
    target_score: float = Form(default=90.0),
    max_iterations: int = Form(default=3),
    verify_pronunciation: bool = Form(default=False),
    output_format: str = Form(default="mp3"),
) -> FileResponse:
    """Synthesize speech through the Autonomous Self-Tuning Quality Loop (Critic + Auto-Optimizer)."""
    from voice_guy.engines.quality_loop import auto_tune_voice_output_async

    res = await auto_tune_voice_output_async(
        text=text,
        voice_id=voice_id,
        language=language,
        expression=expression,
        style=style,
        target_lufs=target_lufs,
        target_score=target_score,
        max_iterations=max_iterations,
        verify_pronunciation=verify_pronunciation,
        output_format=output_format,
    )
    headers = {
        "X-History-Item-Id": str(res["history_item_id"] or ""),
        "X-Engine": "voice-guy-quality-loop",
        "X-Resolved-Voice": str(res["resolved_voice"]),
        "X-Detected-Language": str(res["detected_language"]),
        "X-Quality-Score": str(res["quality_score"]),
        "X-Tuning-Iterations": str(res["iterations_run"]),
        "X-After-LUFS": str(res["qc"]["integrated_lufs"]),
        "X-True-Peak": str(res["qc"]["true_peak_dbtp"]),
        "X-Duration-Sec": str(res["duration_sec"]),
    }
    return FileResponse(
        res["audio_path"],
        media_type=res["mime_type"],
        filename=f"autotuned_{res['history_item_id']}.{res['output_format']}",
        headers=headers,
    )


@app.post("/v1/quality-loop/tune")
async def quality_loop_tune_endpoint(
    audio: UploadFile = File(...),
    target_lufs: float = Form(default=-16.0),
    language: str = Form(default="auto"),
    target_score: float = Form(default=90.0),
    max_iterations: int = Form(default=3),
    output_format: str = Form(default="mp3"),
) -> dict[str, Any]:
    """Run the Autonomous Self-Tuning Quality Loop on any uploaded audio file and return JSON trace + audio URL."""
    from voice_guy.engines.quality_loop import tune_existing_audio_loop

    saved = await _save_upload(audio, settings.uploads_dir, prefix="qlt")
    try:
        res = await asyncio.to_thread(
            tune_existing_audio_loop,
            saved,
            target_lufs,
            language,
            target_score,
            max_iterations,
            output_format,
            True,
        )
    finally:
        saved.unlink(missing_ok=True)

    return {
        "before_score": res["before_score"],
        "after_score": res["after_score"],
        "target_score": res["target_score"],
        "iterations_run": res["iterations_run"],
        "duration_sec": res["duration_sec"],
        "audio_url": f"/v1/history/{res['history_item_id']}/audio",
        "history_item_id": res["history_item_id"],
        "tuning_trace": res["tuning_trace"],
        "before_qc": res["before_qc"],
        "after_qc": res["after_qc"],
    }


@app.get("/heavy-output", response_class=HTMLResponse, include_in_schema=False)
async def serve_heavy_production_output() -> HTMLResponse:
    """Serve the interactive Heavy Production Output & Sound Engineer QC Dashboard."""
    report_path = SAMPLES_DIR / "heavy_production_report.json"
    if not report_path.exists():
        return HTMLResponse("<h1>Heavy Production not run yet.</h1>")
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    b_qc = rep["before_master_qc"]
    a_qc = rep["after_master_qc"]

    tracks_html = []
    for tr in rep.get("tracks", []):
        tracks_html.append(
            f"""<div class="card">
              <div class="top">
                <div><strong>{tr['title']}</strong><div class="meta"><code>{tr['engine']}</code> &middot; {tr['duration_sec']}s</div></div>
                <a class="btn-dl" href="/samples/files/{tr['filename']}" download="{tr['filename']}">Download</a>
              </div>
              <p class="desc">{tr['detail']}</p>
              <audio controls preload="metadata" src="/samples/files/{tr['filename']}"></audio>
            </div>"""
        )

    steps_html = "".join(
        f"<li><strong>Stage {i+1}: {s['stage']}</strong> &mdash; {s['detail']} <span class='mono'>({s['elapsed_sec']}s)</span></li>"
        for i, s in enumerate(rep.get("pipeline_stages", []))
    )

    srt_text = (SAMPLES_DIR / "heavy_production.srt").read_text(encoding="utf-8") if (SAMPLES_DIR / "heavy_production.srt").exists() else ""

    return HTMLResponse(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VOICE GUY — Heavy Cinema Production Output &amp; Sound Engineer QC</title>
  <style>
    :root {{ --bg:#FAF9F6; --card:#FFFFFF; --subtle:#F3F1EC; --border:#E5E2DA; --ink:#141413; --muted:#696760; --accent:#C85A32; --ok:#227A4E; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; padding:24px 20px 56px; background:var(--bg); color:var(--ink); font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; line-height:1.55; }}
    .wrap {{ max-width:1120px; margin:0 auto; }}
    header {{ border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:22px; display:flex; justify-content:space-between; align-items:flex-end; gap:12px; flex-wrap:wrap; }}
    h1 {{ margin:0; font-size:22px; letter-spacing:-0.02em; }}
    h2 {{ font-size:13px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); margin:24px 0 10px; }}
    .sub {{ margin:4px 0 0; color:var(--muted); font-size:13.5px; }}
    .pill {{ background:#E9F6EF; color:var(--ok); font-size:12px; font-weight:650; padding:5px 11px; border-radius:999px; }}
    .nav-btn {{ text-decoration:none; background:var(--ink); color:#fff; font-size:12.5px; font-weight:600; padding:7px 13px; border-radius:8px; }}
    .hero {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:18px 20px; display:grid; grid-template-columns:1.2fr 1fr; gap:18px; }}
    @media (max-width:800px) {{ .hero {{ grid-template-columns:1fr; }} }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(310px, 1fr)); gap:14px; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; display:flex; flex-direction:column; gap:8px; }}
    .top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }}
    .meta {{ font-size:12px; color:var(--muted); margin-top:2px; }}
    .meta code {{ background:var(--subtle); padding:1px 5px; border-radius:4px; font-size:11px; }}
    .desc {{ margin:0; font-size:13px; color:#33322E; }}
    audio {{ width:100%; height:38px; }}
    .btn-dl {{ text-decoration:none; font-size:11.5px; font-weight:600; color:var(--ink); border:1px solid var(--border); padding:4px 9px; border-radius:7px; background:var(--subtle); white-space:nowrap; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th, td {{ text-align:left; padding:7px 10px; border-bottom:1px solid var(--border); }}
    th {{ color:var(--muted); font-weight:600; font-size:12px; }}
    .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; color:var(--muted); }}
    pre {{ margin:0; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; font-family:ui-monospace,monospace; font-size:12px; white-space:pre-wrap; max-height:260px; overflow:auto; }}
    ul.stages {{ margin:0; padding-left:20px; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 18px 14px 32px; font-size:13px; }}
    ul.stages li {{ margin-bottom:6px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>VOICE GUY &mdash; Heavy Production Output: &ldquo;{rep['production_title']}&rdquo;</h1>
        <p class="sub">9-Stage Autonomous Multilingual Cinema Production + Instant Voice Cloning + Multi-Event SFX + Sound Engineer Mastering &amp; EBU R128 QC</p>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <span class="pill">Total Pipeline: {rep['total_elapsed_sec']}s &middot; {a_qc['integrated_lufs']} LUFS</span>
        <a class="nav-btn" href="/">Open Studio</a>
      </div>
    </header>

    <div class="hero">
      <div>
        <div style="font-weight:700;font-size:15px;margin-bottom:4px;">Final Cinema Master (Frequency-Carved Multi-Track + -14 LUFS)</div>
        <p class="desc" style="margin-bottom:10px;">6 scenes across English, Tamil, Cloned Hindi, Telugu, Kannada &amp; Cloned Dramatic English with inline acting tags, layered over custom stereo riser + thunder + ocean + fire SFX.</p>
        <audio controls preload="metadata" src="/samples/files/heavy_production_master.mp3"></audio>
        <div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap;">
          <a class="btn-dl" href="/samples/files/heavy_production_master.mp3" download>Download Cinema Master MP3</a>
          <a class="btn-dl" href="/samples/files/heavy_production_raw.mp3" download>Download Unmastered Raw Mix</a>
          <a class="btn-dl" href="/samples/files/heavy_production.srt" download>Download Synced .SRT</a>
        </div>
      </div>
      <div>
        <div style="font-weight:700;font-size:14px;margin-bottom:6px;">Sound Engineer EBU R128 QC (Before vs. After Mastering)</div>
        <table>
          <thead><tr><th>Metric</th><th>Raw Mix</th><th>Cinema Master</th></tr></thead>
          <tbody>
            <tr><td>Integrated Loudness</td><td class="mono">{b_qc['integrated_lufs']} LUFS</td><td class="mono"><strong>{a_qc['integrated_lufs']} LUFS</strong></td></tr>
            <tr><td>True Peak</td><td class="mono">{b_qc['true_peak_dbtp']} dBTP</td><td class="mono"><strong>{a_qc['true_peak_dbtp']} dBTP</strong></td></tr>
            <tr><td>Loudness Range (LRA)</td><td class="mono">{b_qc['lra_lu']} LU</td><td class="mono">{a_qc['lra_lu']} LU</td></tr>
            <tr><td>Signal-to-Noise (SNR)</td><td class="mono">{b_qc['snr_db']} dB</td><td class="mono">{a_qc['snr_db']} dB</td></tr>
            <tr><td>Broadcast Compliant</td><td class="mono">{'Yes' if b_qc['broadcast_compliant'] else 'No'}</td><td class="mono"><strong>{'Yes' if a_qc['broadcast_compliant'] else 'No'}</strong></td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <h2>All Rendered Tracks, Stems &amp; Bonus Auto-Dub</h2>
    <div class="grid">{"".join(tracks_html)}</div>

    <h2>9-Stage Execution Trace</h2>
    <ul class="stages">{steps_html}</ul>

    <h2>Synchronized Multilingual Subtitles (.SRT)</h2>
    <pre>{srt_text}</pre>
  </div>
</body>
</html>"""
    )


@app.get("/pongal-podcast", response_class=HTMLResponse, include_in_schema=False)
async def serve_pongal_podcast_page() -> HTMLResponse:
    """Serve the interactive 17-Language Pongal Festival Single-Track Podcast Player."""
    import html as _html

    report_path = SAMPLES_DIR / "pongal_podcast_report.json"
    if not report_path.exists():
        return HTMLResponse("<h1>Pongal Multilingual Podcast has not been generated yet.</h1>")
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    b_qc = rep["qc_before"]
    a_qc = rep["qc_after"]
    chapters = rep.get("chapters", [])

    def _fmt_mmss(sec: float) -> str:
        s = max(0, int(round(sec)))
        return f"{s // 60:02d}:{s % 60:02d}"

    jump_btns: list[str] = []
    chap_cards: list[str] = []
    for ch in chapters:
        st = float(ch["start_sec"])
        en = float(ch["end_sec"])
        dur = float(ch["duration_sec"])
        name_esc = _html.escape(ch["name"])
        badge_esc = _html.escape(ch["badge"])
        voices_esc = _html.escape(" + ".join(ch.get("voices", [])))
        is_tanglish = ch["code"] == "tanglish"
        extra_cls = " tanglish-chip" if is_tanglish else ""
        jump_btns.append(
            f'<button class="chap-btn{extra_cls}" data-start="{st}" data-end="{en}" data-idx="{ch["index"]}" '
            f'onclick="jumpTo({st}, {ch["index"]})">'
            f'<span class="cnum">{ch["index"]:02d}</span>'
            f'<span class="cname">{name_esc}</span>'
            f'<span class="ctime">{_fmt_mmss(st)}</span>'
            f"</button>"
        )
        turns_html = []
        for tr in ch.get("turns", []):
            turns_html.append(
                f'<div class="turn"><span class="spk">{_html.escape(tr["speaker"])}</span> '
                f'<span class="expr">{_html.escape(tr["expression"])}</span>: '
                f'<span>{_html.escape(tr["text"])}</span></div>'
            )
        card_cls = "chap-card highlight-tanglish" if is_tanglish else "chap-card"
        chap_cards.append(
            f"""<article class="{card_cls}" id="chap-{ch['index']}" data-start="{st}" data-end="{en}">
              <div class="chap-head">
                <div>
                  <span class="badge">{badge_esc}</span>
                  <h3>{ch['index']:02d}. {name_esc}</h3>
                  <div class="meta"><code>{voices_esc}</code> &middot; {_fmt_mmss(st)} &rarr; {_fmt_mmss(en)} ({dur:.1f}s)</div>
                </div>
                <button class="play-mini" onclick="jumpTo({st}, {ch['index']})">&#9654; Play {_fmt_mmss(st)}</button>
              </div>
              <div class="turns">{"".join(turns_html)}</div>
            </article>"""
        )

    chapters_json = json.dumps(
        [{"index": c["index"], "name": c["name"], "start": c["start_sec"], "end": c["end_sec"]} for c in chapters],
        ensure_ascii=False,
    )

    return HTMLResponse(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VOICE GUY &mdash; Pongal 17-Language Festival Podcast (Single Track)</title>
  <style>
    :root {{ --bg:#FAF8F4; --card:#FFFFFF; --subtle:#F3EFE8; --border:#E4DDD2; --ink:#171614; --muted:#68635B; --accent:#C85A32; --accent-soft:#FDEEE7; --green:#1E6B47; --green-soft:#E7F5EE; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; padding:24px 20px 64px; background:var(--bg); color:var(--ink); font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; line-height:1.55; }}
    .wrap {{ max-width:1140px; margin:0 auto; }}
    header {{ border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:20px; display:flex; justify-content:space-between; align-items:flex-end; gap:14px; flex-wrap:wrap; }}
    h1 {{ margin:0; font-size:23px; letter-spacing:-0.02em; }}
    h2 {{ font-size:12.5px; text-transform:uppercase; letter-spacing:0.07em; color:var(--muted); margin:24px 0 10px; }}
    .sub {{ margin:4px 0 0; color:var(--muted); font-size:13.5px; }}
    .pill {{ background:var(--green-soft); color:var(--green); font-size:12px; font-weight:650; padding:5px 11px; border-radius:999px; }}
    .nav-btn {{ text-decoration:none; background:var(--ink); color:#fff; font-size:12.5px; font-weight:600; padding:7px 13px; border-radius:8px; }}
    .hero {{ background:var(--card); border:1px solid var(--border); border-radius:16px; padding:20px; display:grid; grid-template-columns:1.35fr 1fr; gap:20px; box-shadow:0 2px 12px rgba(0,0,0,0.03); }}
    @media (max-width:860px) {{ .hero {{ grid-template-columns:1fr; }} }}
    .now-playing {{ display:inline-flex; align-items:center; gap:8px; background:var(--accent-soft); color:var(--accent); font-size:12.5px; font-weight:650; padding:4px 11px; border-radius:999px; margin-bottom:10px; }}
    audio {{ width:100%; height:44px; margin:8px 0 10px; }}
    .dl-row {{ display:flex; gap:8px; flex-wrap:wrap; }}
    .btn-dl {{ text-decoration:none; font-size:12px; font-weight:600; color:var(--ink); border:1px solid var(--border); padding:6px 11px; border-radius:8px; background:var(--subtle); }}
    .btn-dl.primary {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
    table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
    th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--border); }}
    th {{ color:var(--muted); font-weight:600; font-size:11.5px; }}
    .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; }}
    .jump-grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(185px, 1fr)); gap:8px; }}
    .chap-btn {{ display:flex; align-items:center; gap:7px; padding:8px 10px; border-radius:10px; border:1px solid var(--border); background:var(--card); color:var(--ink); cursor:pointer; font-size:12.5px; text-align:left; transition:all 0.15s; }}
    .chap-btn:hover {{ border-color:var(--accent); background:var(--accent-soft); }}
    .chap-btn.active {{ border-color:var(--accent); background:var(--accent); color:#fff; }}
    .chap-btn.tanglish-chip {{ border-color:#D97742; background:#FFF6F0; }}
    .chap-btn.tanglish-chip.active {{ background:var(--accent); color:#fff; }}
    .chap-btn .cnum {{ font-family:ui-monospace,monospace; font-size:11px; opacity:0.65; }}
    .chap-btn .cname {{ font-weight:600; flex:1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
    .chap-btn .ctime {{ font-family:ui-monospace,monospace; font-size:11px; opacity:0.75; }}
    .cards {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(490px, 1fr)); gap:14px; }}
    @media (max-width:560px) {{ .cards {{ grid-template-columns:1fr; }} }}
    .chap-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:15px 16px; transition:border-color 0.2s, box-shadow 0.2s; }}
    .chap-card.highlight-tanglish {{ border-color:#D97742; background:#FFFDFB; }}
    .chap-card.active-card {{ border-color:var(--accent); box-shadow:0 0 0 2px rgba(200,90,50,0.18); }}
    .chap-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; margin-bottom:10px; }}
    .chap-head h3 {{ margin:3px 0 2px; font-size:15.5px; }}
    .badge {{ display:inline-block; font-size:10.5px; font-weight:650; text-transform:uppercase; letter-spacing:0.04em; background:var(--subtle); color:var(--muted); padding:2px 7px; border-radius:999px; }}
    .highlight-tanglish .badge {{ background:var(--accent-soft); color:var(--accent); }}
    .meta {{ font-size:11.5px; color:var(--muted); }}
    .meta code {{ background:var(--subtle); padding:1px 5px; border-radius:4px; font-size:11px; }}
    .play-mini {{ border:1px solid var(--border); background:var(--subtle); color:var(--ink); font-size:12px; font-weight:600; padding:6px 10px; border-radius:8px; cursor:pointer; white-space:nowrap; }}
    .play-mini:hover {{ background:var(--ink); color:#fff; border-color:var(--ink); }}
    .turns {{ display:flex; flex-direction:column; gap:6px; font-size:13px; color:#2C2A27; }}
    .turn {{ padding:6px 8px; background:var(--bg); border-radius:7px; }}
    .spk {{ font-weight:650; color:var(--ink); }}
    .expr {{ font-size:11px; font-weight:600; color:var(--accent); background:var(--accent-soft); padding:1px 6px; border-radius:999px; margin-left:3px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>&#127806; {_html.escape(rep['title'])}</h1>
        <p class="sub">{_html.escape(rep['subtitle'])}</p>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <span class="pill">{rep['language_count']} Languages &middot; {_fmt_mmss(rep['total_duration_sec'])} Single Track &middot; {a_qc['integrated_lufs']} LUFS</span>
        <a class="nav-btn" href="/">Open VOICE GUY Studio</a>
      </div>
    </header>

    <div class="hero">
      <div>
        <div class="now-playing" id="nowPlaying">&#127897; Ready &mdash; Single Continuous 17-Language Master Track ({_fmt_mmss(rep['total_duration_sec'])})</div>
        <audio id="podcastAudio" controls preload="metadata" src="/samples/files/{rep['filename']}"></audio>
        <div class="dl-row">
          <a class="btn-dl primary" href="/samples/files/{rep['filename']}" download="{rep['filename']}">Download Full Single-Track MP3 ({rep['file_size_mb']} MB)</a>
          <a class="btn-dl" href="/samples/files/{rep['srt_filename']}" download="{rep['srt_filename']}">Download Synced Multilingual .SRT</a>
          <a class="btn-dl" href="/samples/files/{rep['raw_filename']}" download="{rep['raw_filename']}">Unmastered Raw Mix</a>
        </div>
      </div>
      <div>
        <div style="font-weight:700;font-size:13.5px;margin-bottom:6px;">Sound Engineer EBU R128 Broadcast QC</div>
        <table>
          <thead><tr><th>Metric</th><th>Before</th><th>Broadcast Master</th></tr></thead>
          <tbody>
            <tr><td>Integrated Loudness</td><td class="mono">{b_qc['integrated_lufs']} LUFS</td><td class="mono"><strong>{a_qc['integrated_lufs']} LUFS</strong></td></tr>
            <tr><td>True Peak</td><td class="mono">{b_qc['true_peak_dbtp']} dBTP</td><td class="mono"><strong>{a_qc['true_peak_dbtp']} dBTP</strong></td></tr>
            <tr><td>Loudness Range (LRA)</td><td class="mono">{b_qc['lra_lu']} LU</td><td class="mono">{a_qc['lra_lu']} LU</td></tr>
            <tr><td>SNR / Broadcast Spec</td><td class="mono">{b_qc['snr_db']} dB</td><td class="mono"><strong>{a_qc['snr_db']} dB &middot; {'Pass' if a_qc['broadcast_compliant'] else 'Check'}</strong></td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <h2>Jump to Any 30-Second Language Chapter Inside the Single Track</h2>
    <div class="jump-grid" id="jumpGrid">{"".join(jump_btns)}</div>

    <h2>Full 17-Language Podcast Transcripts, Native Voices &amp; Expressions</h2>
    <div class="cards">{"".join(chap_cards)}</div>
  </div>
  <script>
    const CHAPTERS = {chapters_json};
    const audio = document.getElementById('podcastAudio');
    const nowEl = document.getElementById('nowPlaying');

    function setActive(idx) {{
      document.querySelectorAll('.chap-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.idx) === idx));
      document.querySelectorAll('.chap-card').forEach(c => c.classList.toggle('active-card', c.id === 'chap-' + idx));
      const ch = CHAPTERS.find(x => x.index === idx);
      if (ch) nowEl.textContent = 'Playing Chapter ' + String(ch.index).padStart(2, '0') + ' / ' + CHAPTERS.length + ' — ' + ch.name;
    }}

    function jumpTo(sec, idx) {{
      audio.currentTime = Math.max(0, sec);
      audio.play();
      setActive(idx);
    }}

    audio.addEventListener('timeupdate', () => {{
      const t = audio.currentTime;
      const cur = CHAPTERS.find(c => t >= c.start - 0.15 && t < c.end + 0.15);
      if (cur) setActive(cur.index);
    }});
  </script>
</body>
</html>"""
    )


@app.get("/tamil-tanglish-masterclass", response_class=HTMLResponse, include_in_schema=False)
async def serve_tamil_tanglish_masterclass_page() -> HTMLResponse:
    """Serve the Masterclass Native Tamil & Chennai Tanglish Pongal Showcase & Forensic QC."""
    import html as _html

    report_path = SAMPLES_DIR / "tamil_tanglish_masterclass_report.json"
    if not report_path.exists():
        return HTMLResponse("<h1>Tamil & Tanglish Masterclass output not generated yet.</h1>")
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    cb = rep["combined_track"]
    b_cb = cb["before_qc"]
    a_cb = cb["after_qc"]
    dec_cb = cb.get("engineer_decisions", {})

    track_cards: list[str] = []
    for tr in rep.get("tracks", []):
        b = tr["before_qc"]
        a = tr["after_qc"]
        d = tr.get("engineer_decisions") or {}
        dec_line = (
            f"F0={d.get('speaker_f0_hz')}Hz &middot; HPF={d.get('hpf_hz')}Hz &middot; "
            f"Mud 325Hz={d.get('mud_carve_325hz_db')}dB &middot; "
            f"Pres {d.get('presence_lift_hz_db', [3100, 0])[0]}Hz=+{d.get('presence_lift_hz_db', [3100, 0])[1]}dB &middot; "
            f"Air=+{d.get('pultec_air_10500hz_db')}dB"
            if d
            else "Raw unmastered reference (before Vikram Masterclass forensic chain)"
        )
        turns_html = []
        for t in tr.get("turns", []):
            phon_note = ""
            if tr["id"] == "tanglish_chennai":
                phon_note = f'<div class="phon">Phonetic TTS Flow: {_html.escape(t["phonetic_text"])}</div>'
            turns_html.append(
                f'<div class="turn"><strong>{_html.escape(t["speaker"])}</strong> '
                f'<span class="expr">{_html.escape(t["expression"])}</span>: '
                f'{_html.escape(t["display_text"])}{phon_note}</div>'
            )

        hl = " card-hl" if tr["id"] in ("tamil_tn", "tanglish_chennai") else ""
        track_cards.append(
            f"""<article class="card{hl}">
              <div class="top">
                <div>
                  <h3>{_html.escape(tr['title'])}</h3>
                  <div class="meta"><code>{_html.escape(' + '.join(tr['voices']))}</code> &middot; {tr['duration_sec']}s &middot; {a['integrated_lufs']} LUFS &middot; {a['true_peak_dbtp']} dBTP</div>
                </div>
                <a class="btn-dl" href="/samples/files/{tr['filename']}" download="{tr['filename']}">Download MP3</a>
              </div>
              <div class="telemetry">
                <span>Mud: <strong>{b['spectral_balance_pct']['boxy_mud_250_600hz']}% &rarr; {a['spectral_balance_pct']['boxy_mud_250_600hz']}%</strong></span>
                <span>Presence: <strong>{b['spectral_balance_pct']['presence_2_5khz']}% &rarr; {a['spectral_balance_pct']['presence_2_5khz']}%</strong></span>
                <span>SNR: <strong>{a['snr_db']} dB</strong></span>
              </div>
              <div class="chain-note">{dec_line}</div>
              <audio controls preload="metadata" src="/samples/files/{tr['filename']}"></audio>
              {f'<div class="turns">{"".join(turns_html)}</div>' if turns_html else ''}
            </article>"""
        )

    return HTMLResponse(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VOICE GUY &mdash; Masterclass Native Tamil &amp; Chennai Tanglish Output</title>
  <style>
    :root {{ --bg:#FAF8F4; --card:#FFFFFF; --subtle:#F3EFE8; --border:#E4DDD2; --ink:#171614; --muted:#68635B; --accent:#C85A32; --accent-soft:#FDEEE7; --green:#1E6B47; --green-soft:#E7F5EE; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; padding:24px 20px 64px; background:var(--bg); color:var(--ink); font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; line-height:1.55; }}
    .wrap {{ max-width:1120px; margin:0 auto; }}
    header {{ border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:20px; display:flex; justify-content:space-between; align-items:flex-end; gap:12px; flex-wrap:wrap; }}
    h1 {{ margin:0; font-size:22px; letter-spacing:-0.02em; }}
    h2 {{ font-size:12.5px; text-transform:uppercase; letter-spacing:0.07em; color:var(--muted); margin:24px 0 10px; }}
    h3 {{ margin:0 0 3px; font-size:15.5px; }}
    .sub {{ margin:4px 0 0; color:var(--muted); font-size:13.5px; }}
    .pill {{ background:var(--green-soft); color:var(--green); font-size:12px; font-weight:650; padding:5px 11px; border-radius:999px; }}
    .nav-btn {{ text-decoration:none; background:var(--ink); color:#fff; font-size:12.5px; font-weight:600; padding:7px 13px; border-radius:8px; }}
    .hero {{ background:var(--card); border:1px solid #D97742; border-radius:16px; padding:20px; display:grid; grid-template-columns:1.35fr 1fr; gap:20px; }}
    @media (max-width:860px) {{ .hero {{ grid-template-columns:1fr; }} }}
    audio {{ width:100%; height:42px; margin:8px 0; }}
    .row {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:6px; }}
    .jump-btn {{ border:1px solid var(--accent); background:var(--accent-soft); color:var(--accent); font-size:12.5px; font-weight:650; padding:6px 12px; border-radius:8px; cursor:pointer; }}
    .jump-btn:hover {{ background:var(--accent); color:#fff; }}
    .btn-dl {{ text-decoration:none; font-size:12px; font-weight:600; color:var(--ink); border:1px solid var(--border); padding:6px 11px; border-radius:8px; background:var(--subtle); white-space:nowrap; }}
    .btn-dl.primary {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
    table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
    th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--border); }}
    th {{ color:var(--muted); font-size:11.5px; }}
    .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; }}
    .grid {{ display:grid; grid-template-columns:1fr; gap:14px; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px 18px; }}
    .card-hl {{ border-color:#D97742; }}
    .top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; flex-wrap:wrap; }}
    .meta {{ font-size:12px; color:var(--muted); }}
    .meta code {{ background:var(--subtle); padding:1px 5px; border-radius:4px; font-size:11px; }}
    .telemetry {{ display:flex; gap:14px; flex-wrap:wrap; font-size:12.5px; margin:8px 0 4px; color:var(--green); }}
    .chain-note {{ font-family:ui-monospace,monospace; font-size:11.5px; color:var(--muted); background:var(--bg); padding:6px 9px; border-radius:7px; margin-bottom:4px; }}
    .turns {{ display:flex; flex-direction:column; gap:6px; margin-top:8px; font-size:13px; }}
    .turn {{ background:var(--bg); padding:7px 9px; border-radius:8px; }}
    .expr {{ font-size:11px; font-weight:600; color:var(--accent); background:var(--accent-soft); padding:1px 6px; border-radius:999px; margin:0 3px; }}
    .phon {{ font-size:12px; color:var(--green); margin-top:3px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>&#127897; {_html.escape(rep['title'])}</h1>
        <p class="sub">{_html.escape(rep['subtitle'])}</p>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <span class="pill">Vikram Masterclass IQ &middot; {a_cb['integrated_lufs']} LUFS &middot; {a_cb['true_peak_dbtp']} dBTP</span>
        <a class="nav-btn" href="/pongal-podcast">17-Lang Podcast</a>
        <a class="nav-btn" href="/">Open Studio</a>
      </div>
    </header>

    <div class="hero">
      <div>
        <h3 style="margin-bottom:4px;">Combined Single Track: Pure Native Tamil + Authentic Chennai Tanglish ({cb['duration_sec']}s)</h3>
        <div class="meta">1.000x natural mora timing (ZERO speedup distortion) &middot; Frequency-carved Carnatic dawn bed &middot; 2-Pass Linear EBU R128</div>
        <audio id="mainAudio" controls preload="metadata" src="/samples/files/{cb['filename']}"></audio>
        <div class="row">
          <button class="jump-btn" onclick="seekMain({cb['tamil_start_sec']})">&#9654; Jump to Native Tamil (00:01)</button>
          <button class="jump-btn" onclick="seekMain({cb['tanglish_start_sec']})">&#9654; Jump to Chennai Tanglish ({int(cb['tanglish_start_sec'])//60:02d}:{int(cb['tanglish_start_sec'])%60:02d})</button>
          <a class="btn-dl primary" href="/samples/files/{cb['filename']}" download="{cb['filename']}">Download Master MP3</a>
          <a class="btn-dl" href="/samples/files/{cb['srt_filename']}" download="{cb['srt_filename']}">Download .SRT</a>
        </div>
      </div>
      <div>
        <div style="font-weight:700;font-size:13.5px;margin-bottom:6px;">Vikram Masterclass Forensic QC (Before &rarr; After)</div>
        <table>
          <thead><tr><th>Metric</th><th>Raw Mix</th><th>Masterclass</th></tr></thead>
          <tbody>
            <tr><td>Integrated Loudness</td><td class="mono">{b_cb['integrated_lufs']} LUFS</td><td class="mono"><strong>{a_cb['integrated_lufs']} LUFS</strong></td></tr>
            <tr><td>True Peak</td><td class="mono">{b_cb['true_peak_dbtp']} dBTP</td><td class="mono"><strong>{a_cb['true_peak_dbtp']} dBTP</strong></td></tr>
            <tr><td>Boxy Mud (250-600Hz)</td><td class="mono">{b_cb['spectral_balance_pct']['boxy_mud_250_600hz']}%</td><td class="mono"><strong>{a_cb['spectral_balance_pct']['boxy_mud_250_600hz']}%</strong></td></tr>
            <tr><td>Vocal Presence (2-5kHz)</td><td class="mono">{b_cb['spectral_balance_pct']['presence_2_5khz']}%</td><td class="mono"><strong>{a_cb['spectral_balance_pct']['presence_2_5khz']}%</strong></td></tr>
            <tr><td>Broadcast Spec</td><td class="mono">{'Pass' if b_cb['broadcast_compliant'] else 'Fail'}</td><td class="mono"><strong>{'Pass' if a_cb['broadcast_compliant'] else 'Check'}</strong></td></tr>
          </tbody>
        </table>
        <div class="chain-note" style="margin-top:8px;">Adaptive Decisions: HPF={dec_cb.get('hpf_hz')}Hz &middot; Mud={dec_cb.get('mud_carve_325hz_db')}dB &middot; Pres={dec_cb.get('presence_lift_hz_db')} &middot; {dec_cb.get('serial_compression')}</div>
      </div>
    </div>

    <h2>Individual Studio Stems &amp; Before/After Mastering A/B Comparison</h2>
    <div class="grid">{"".join(track_cards)}</div>
  </div>
  <script>
    function seekMain(s) {{
      const a = document.getElementById('mainAudio');
      a.currentTime = Math.max(0, s);
      a.play();
    }}
  </script>
</body>
</html>"""
    )


@app.get("/sfx-bgm-showcase", response_class=HTMLResponse, include_in_schema=False)
async def serve_sfx_bgm_showcase() -> HTMLResponse:
    """Serve the interactive Cinema SFX, Studio BGM & Always-On Self-Tuning Loop Showcase."""
    import html as _html

    report_path = SAMPLES_DIR / "sfx_bgm_showcase_report.json"
    if not report_path.exists():
        return HTMLResponse("<h1>SFX & BGM showcase not generated yet.</h1>")
    rep = json.loads(report_path.read_text(encoding="utf-8"))

    def _render_cards(items: list[dict[str, Any]], kind: str) -> str:
        cards: list[str] = []
        for it in items:
            meta_extra = (
                f"layers: <code>{_html.escape(', '.join(it.get('layers', [])))}</code>"
                if kind == "sfx"
                else f"mood: <code>{_html.escape(it.get('mood', ''))}</code> &middot; {it.get('bpm')} BPM &middot; vocal pocket carved"
            )
            trace_bits = " &rarr; ".join(
                f"Pass {t['iteration']}: {t['score']}/100" for t in it.get("trace", [])
            )
            cards.append(
                f"""<article class="card">
                  <div class="top">
                    <div>
                      <h3>{_html.escape(it['title'])}</h3>
                      <div class="meta">{meta_extra} &middot; {it['duration_sec']}s</div>
                    </div>
                    <span class="score">{it['quality_score']}/100</span>
                  </div>
                  <div class="telemetry">
                    <span>LUFS: <strong>{it['lufs']}</strong></span>
                    <span>Peak: <strong>{it['true_peak_dbtp']} dBTP</strong></span>
                    <span>Stereo Width: <strong>{it['stereo_width']}</strong></span>
                    <span>Phase Corr: <strong>{it['phase_correlation']}</strong></span>
                    <span>Loop: <strong>{trace_bits}</strong></span>
                  </div>
                  <audio controls preload="metadata" src="/samples/files/{it['filename']}"></audio>
                  <div class="dl"><a class="btn-dl" href="/samples/files/{it['filename']}" download="{it['filename']}">Download MP3</a></div>
                </article>"""
            )
        return "".join(cards)

    return HTMLResponse(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VOICE GUY &mdash; Cinema SFX, Studio BGM &amp; Self-Tuning Loop Showcase</title>
  <style>
    :root {{ --bg:#FAF8F4; --card:#FFFFFF; --subtle:#F3EFE8; --border:#E4DDD2; --ink:#171614; --muted:#68635B; --accent:#C85A32; --green:#1E6B47; --green-soft:#E7F5EE; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; padding:24px 20px 64px; background:var(--bg); color:var(--ink); font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; line-height:1.55; }}
    .wrap {{ max-width:1140px; margin:0 auto; }}
    header {{ border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:20px; display:flex; justify-content:space-between; align-items:flex-end; gap:12px; flex-wrap:wrap; }}
    h1 {{ margin:0; font-size:22px; letter-spacing:-0.02em; }}
    h2 {{ font-size:12.5px; text-transform:uppercase; letter-spacing:0.07em; color:var(--muted); margin:24px 0 12px; }}
    h3 {{ margin:0 0 3px; font-size:15px; }}
    .sub {{ margin:4px 0 0; color:var(--muted); font-size:13.5px; }}
    .pill {{ background:var(--green-soft); color:var(--green); font-size:12px; font-weight:650; padding:5px 11px; border-radius:999px; }}
    .nav-btn {{ text-decoration:none; background:var(--ink); color:#fff; font-size:12.5px; font-weight:600; padding:7px 13px; border-radius:8px; }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(490px, 1fr)); gap:14px; }}
    @media (max-width:560px) {{ .grid {{ grid-template-columns:1fr; }} }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:15px 17px; display:flex; flex-direction:column; gap:8px; }}
    .top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; }}
    .score {{ background:var(--green-soft); color:var(--green); font-family:ui-monospace,monospace; font-weight:700; font-size:12.5px; padding:4px 9px; border-radius:999px; white-space:nowrap; }}
    .meta {{ font-size:12px; color:var(--muted); }}
    .meta code {{ background:var(--subtle); padding:1px 5px; border-radius:4px; font-size:11px; }}
    .telemetry {{ display:flex; gap:12px; flex-wrap:wrap; font-size:12px; color:#333; background:var(--bg); padding:6px 9px; border-radius:8px; }}
    audio {{ width:100%; height:40px; }}
    .dl {{ display:flex; justify-content:flex-end; }}
    .btn-dl {{ text-decoration:none; font-size:11.5px; font-weight:600; color:var(--ink); border:1px solid var(--border); padding:4px 10px; border-radius:7px; background:var(--subtle); }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>&#127911; {_html.escape(rep['title'])}</h1>
        <p class="sub">{_html.escape(rep['subtitle'])}</p>
      </div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <span class="pill">Always-On Self-Tuning Loop ACTIVE &middot; {len(rep.get('sfx', []))} Cinema SFX &middot; {len(rep.get('bgm', []))} Studio BGMs</span>
        <a class="nav-btn" href="/">Open VOICE GUY Studio</a>
      </div>
    </header>

    <h2>Physical-Modeling Cinema &amp; Indian Foley SFX (Self-Tuned &amp; 2-Pass EBU R128 Mastered)</h2>
    <div class="grid">{_render_cards(rep.get('sfx', []), 'sfx')}</div>

    <h2>Studio Royalty-Free Background Music (BGM) Scores (Vocal Pocket Carved &amp; Self-Tuned)</h2>
    <div class="grid">{_render_cards(rep.get('bgm', []), 'bgm')}</div>
  </div>
</body>
</html>"""
    )


@app.get("/benchmark-10", response_class=HTMLResponse, include_in_schema=False)
async def serve_benchmark_10_page() -> HTMLResponse:
    """Serve the interactive 10-Run Complex Tuning & Soundtrack Benchmark Player & Table."""
    import html as _html

    report_path = SAMPLES_DIR / "benchmark_10" / "benchmark_10_report.json"
    if not report_path.exists():
        return HTMLResponse("<h1>10-Run Tuning Benchmark has not been run yet.</h1>")
    rep = json.loads(report_path.read_text(encoding="utf-8"))

    rows_html: list[str] = []
    cards_html: list[str] = []
    for r in rep.get("runs", []):
        name_esc = _html.escape(r["name"])
        cat_esc = _html.escape(r["category"])
        notes_esc = _html.escape(r["notes"])
        rows_html.append(
            f"""<tr>
              <td class="mono"><strong>{r['run']:02d}</strong></td>
              <td><strong>{name_esc}</strong><div class="tiny">{cat_esc}</div></td>
              <td class="mono">{r['before_score']} &rarr; <strong>{r['after_score']}</strong></td>
              <td class="mono">{r['lufs']} LUFS<div class="tiny">{r['true_peak_dbtp']} dBTP</div></td>
              <td class="mono">{r['mud_pct']}% / {r['presence_pct']}%</td>
              <td class="mono">{r['snr_db']} dB</td>
              <td class="mono">{'Pass' if r['compliant'] else 'Check'}</td>
              <td class="mono rating"><strong>{r['rating_10']:.2f} / 10</strong></td>
            </tr>"""
        )
        cards_html.append(
            f"""<article class="card">
              <div class="top">
                <div>
                  <span class="badge">Run {r['run']:02d} &middot; {cat_esc}</span>
                  <h3>{name_esc}</h3>
                  <div class="meta">{notes_esc} &middot; {r['duration_sec']}s &middot; {r['elapsed_sec']}s build</div>
                </div>
                <span class="score">{r['rating_10']:.2f} / 10</span>
              </div>
              <div class="telemetry">
                <span>Loop: <strong>{r['before_score']} &rarr; {r['after_score']}/100</strong></span>
                <span>LUFS: <strong>{r['lufs']}</strong></span>
                <span>Peak: <strong>{r['true_peak_dbtp']} dBTP</strong></span>
                <span>Mud/Pres: <strong>{r['mud_pct']}% / {r['presence_pct']}%</strong></span>
                <span>Width: <strong>{r['stereo_width']}</strong></span>
              </div>
              <audio controls preload="metadata" src="/samples/files/{r['filename']}"></audio>
              <div class="dl"><a class="btn-dl" href="/samples/files/{r['filename']}" download="{Path(r['filename']).name}">Download MP3</a></div>
            </article>"""
        )

    return HTMLResponse(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VOICE GUY &mdash; 10-Run Complex Tuning Benchmark ({rep['end_mean_rating_10']:.2f} / 10)</title>
  <style>
    :root {{ --bg:#FAF8F4; --card:#FFFFFF; --subtle:#F3EFE8; --border:#E4DDD2; --ink:#171614; --muted:#68635B; --accent:#C85A32; --accent-soft:#FDEEE7; --green:#1E6B47; --green-soft:#E7F5EE; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; padding:24px 20px 64px; background:var(--bg); color:var(--ink); font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; line-height:1.55; }}
    .wrap {{ max-width:1160px; margin:0 auto; }}
    header {{ border-bottom:1px solid var(--border); padding-bottom:16px; margin-bottom:20px; display:flex; justify-content:space-between; align-items:flex-end; gap:12px; flex-wrap:wrap; }}
    h1 {{ margin:0; font-size:22px; letter-spacing:-0.02em; }}
    h2 {{ font-size:12.5px; text-transform:uppercase; letter-spacing:0.07em; color:var(--muted); margin:24px 0 12px; }}
    h3 {{ margin:4px 0 2px; font-size:15px; }}
    .sub {{ margin:4px 0 0; color:var(--muted); font-size:13.5px; }}
    .nav-btn {{ text-decoration:none; background:var(--ink); color:#fff; font-size:12.5px; font-weight:600; padding:7px 13px; border-radius:8px; }}
    .summary {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(175px, 1fr)); gap:12px; margin-bottom:20px; }}
    .stat {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }}
    .stat.hl {{ border-color:var(--accent); background:var(--accent-soft); }}
    .stat .k {{ font-size:11.5px; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); }}
    .stat .v {{ font-size:22px; font-weight:750; margin-top:2px; }}
    .stat.hl .v {{ color:var(--accent); }}
    .tbl-wrap {{ background:var(--card); border:1px solid var(--border); border-radius:14px; overflow-x:auto; }}
    table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
    th, td {{ text-align:left; padding:9px 11px; border-bottom:1px solid var(--border); }}
    th {{ background:var(--subtle); color:var(--muted); font-size:11.5px; text-transform:uppercase; letter-spacing:0.04em; }}
    .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; }}
    .tiny {{ font-size:11px; color:var(--muted); }}
    .rating {{ color:var(--green); }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(490px, 1fr)); gap:14px; }}
    @media (max-width:560px) {{ .grid {{ grid-template-columns:1fr; }} }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:15px 17px; display:flex; flex-direction:column; gap:8px; }}
    .top {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; }}
    .badge {{ display:inline-block; font-size:10.5px; font-weight:650; text-transform:uppercase; background:var(--subtle); color:var(--muted); padding:2px 7px; border-radius:999px; }}
    .score {{ background:var(--green-soft); color:var(--green); font-family:ui-monospace,monospace; font-weight:700; font-size:13px; padding:4px 10px; border-radius:999px; white-space:nowrap; }}
    .meta {{ font-size:12px; color:var(--muted); }}
    .telemetry {{ display:flex; gap:12px; flex-wrap:wrap; font-size:12px; background:var(--bg); padding:6px 9px; border-radius:8px; }}
    audio {{ width:100%; height:40px; }}
    .dl {{ display:flex; justify-content:flex-end; }}
    .btn-dl {{ text-decoration:none; font-size:11.5px; font-weight:600; color:var(--ink); border:1px solid var(--border); padding:4px 10px; border-radius:7px; background:var(--subtle); }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>&#127942; VOICE GUY &mdash; 10-Run Complex Tuning &amp; Soundtrack Benchmark</h1>
        <p class="sub">10 progressively complex end-to-end tests across Tamil, Tanglish, Voice Cloning, Cinema SFX, Studio BGM, ACX Noise Rescue &amp; Global Languages.</p>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <a class="nav-btn" href="/">Open VOICE GUY Studio</a>
      </div>
    </header>

    <div class="summary">
      <div class="stat hl"><div class="k">End Mean Result</div><div class="v">{rep['end_mean_rating_10']:.2f} / 10</div></div>
      <div class="stat"><div class="k">Mean Loop Score</div><div class="v">{rep['mean_before_score_100']} &rarr; {rep['mean_after_score_100']}</div></div>
      <div class="stat"><div class="k">Broadcast / ACX Pass</div><div class="v">{rep['compliance_passed']}</div></div>
      <div class="stat"><div class="k">Mean Loudness / Peak</div><div class="v">{rep['mean_lufs']} LUFS</div><div class="tiny">Peak {rep['mean_true_peak_dbtp']} dBTP &middot; SNR {rep['mean_snr_db']} dB</div></div>
      <div class="stat"><div class="k">Range / Runtime</div><div class="v">{rep['min_rating_10']}–{rep['max_rating_10']}</div><div class="tiny">Total {rep['total_elapsed_sec']}s across 10 runs</div></div>
    </div>

    <h2>10-Run Objective Benchmark Scoreboard</h2>
    <div class="tbl-wrap">
      <table>
        <thead><tr><th>Run</th><th>Complex Soundtrack / Voiceover Test</th><th>Loop Score (/100)</th><th>Loudness / Peak</th><th>Mud / Pres</th><th>SNR</th><th>Spec</th><th>Rating (/10)</th></tr></thead>
        <tbody>{"".join(rows_html)}</tbody>
      </table>
    </div>

    <h2>Play All 10 Complex Benchmark Outputs</h2>
    <div class="grid">{"".join(cards_html)}</div>
  </div>
</body>
</html>"""
    )


# ==============================================================================
# Auto-Dubbing (ElevenLabs-Compatible)
# ==============================================================================


@app.post("/v1/dubbing")
async def create_dubbing(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    target_lang: str = Form(...),
    source_lang: str = Form(default="auto"),
    name: str = Form(default=""),
    voice_id: str = Form(default=""),
    clone_voice: bool = Form(default=False),
    wait: bool = Form(default=False),
) -> dict[str, Any]:
    saved = await _save_upload(file, settings.dubbing_dir / "inputs", prefix="src")
    info = get_media_info(saved)
    job = db.create_dubbing_job(
        name=name.strip() or (file.filename or saved.name),
        source_path=str(saved),
        is_video=info.has_video,
        source_lang=source_lang or "auto",
        target_lang=target_lang,
        voice_id=voice_id.strip(),
        clone_voice=clone_voice,
    )
    if wait:
        done = await run_dubbing_job_async(job["dubbing_id"])
        return done

    background_tasks.add_task(run_dubbing_job_async, job["dubbing_id"])
    return {
        "dubbing_id": job["dubbing_id"],
        "expected_duration_sec": round(info.duration, 2),
        "status": job["status"],
        "job": job,
    }


@app.get("/v1/dubbing")
async def list_dubbing() -> dict[str, Any]:
    return {"dubs": db.list_dubbing_jobs()}


@app.get("/v1/dubbing/{dubbing_id}")
async def get_dubbing(dubbing_id: str) -> dict[str, Any]:
    job = db.get_dubbing_job(dubbing_id)
    if not job:
        raise HTTPException(status_code=404, detail="Dubbing job not found.")
    return job


@app.get("/v1/dubbing/{dubbing_id}/audio/{language_code}")
async def get_dubbing_audio(dubbing_id: str, language_code: str) -> FileResponse:
    job = db.get_dubbing_job(dubbing_id)
    if not job or not job.get("output_path") or not Path(job["output_path"]).exists():
        raise HTTPException(status_code=404, detail="Dubbed media is not ready.")
    out = Path(job["output_path"])
    media_type = "video/mp4" if out.suffix.lower() == ".mp4" else "audio/mpeg"
    return FileResponse(str(out), media_type=media_type, filename=out.name)


@app.get("/v1/dubbing/{dubbing_id}/srt")
async def get_dubbing_srt(dubbing_id: str) -> PlainTextResponse:
    job = db.get_dubbing_job(dubbing_id)
    if not job or not job.get("srt_path") or not Path(job["srt_path"]).exists():
        raise HTTPException(status_code=404, detail="Dubbing subtitles not found.")
    return PlainTextResponse(Path(job["srt_path"]).read_text(encoding="utf-8"), media_type="text/plain")


# ==============================================================================
# Multi-Speaker Studio (Podcasts & Audiobooks)
# ==============================================================================


@app.get("/v1/studio/projects")
async def list_studio_projects() -> dict[str, Any]:
    return {"projects": db.list_studio_projects()}


@app.post("/v1/studio/projects")
async def create_studio_project(req: StudioProjectCreate) -> dict[str, Any]:
    return db.create_studio_project(
        name=req.name, description=req.description, default_voice_id=req.default_voice_id
    )


@app.get("/v1/studio/projects/{project_id}")
async def get_studio_project(project_id: str) -> dict[str, Any]:
    proj = db.get_studio_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Studio project not found.")
    return proj


@app.patch("/v1/studio/projects/{project_id}")
async def update_studio_project(project_id: str, req: StudioProjectUpdate) -> dict[str, Any]:
    proj = db.update_studio_project(project_id, **req.model_dump(exclude_none=True))
    if not proj:
        raise HTTPException(status_code=404, detail="Studio project not found.")
    return proj


@app.delete("/v1/studio/projects/{project_id}")
async def delete_studio_project(project_id: str) -> dict[str, Any]:
    if not db.delete_studio_project(project_id):
        raise HTTPException(status_code=404, detail="Studio project not found.")
    return {"status": "ok"}


@app.put("/v1/studio/projects/{project_id}/blocks")
async def save_studio_blocks(project_id: str, req: StudioBlocksSaveRequest) -> dict[str, Any]:
    proj = db.save_studio_blocks(project_id, [b.model_dump() for b in req.blocks])
    if not proj:
        raise HTTPException(status_code=404, detail="Studio project not found.")
    return proj


@app.post("/v1/studio/projects/{project_id}/blocks/{block_id}/preview")
async def preview_studio_block(project_id: str, block_id: str) -> FileResponse:
    proj = db.get_studio_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Studio project not found.")
    block = next((b for b in proj.get("blocks", []) if b["block_id"] == block_id), None)
    if not block:
        raise HTTPException(status_code=404, detail="Block not found.")
    res = await render_studio_block_async(project_id, block)
    return FileResponse(res["audio_path"], media_type="audio/wav")


@app.post("/v1/studio/projects/{project_id}/background")
async def upload_studio_background(
    project_id: str,
    file: UploadFile = File(...),
    bg_volume: float = Form(default=0.16),
) -> dict[str, Any]:
    proj = db.get_studio_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail="Studio project not found.")
    saved = await _save_upload(file, settings.studio_dir / project_id, prefix="bg")
    return db.update_studio_project(project_id, bg_music_path=str(saved), bg_volume=bg_volume)  # type: ignore[return-value]


@app.post("/v1/studio/projects/{project_id}/render")
async def render_studio_project(project_id: str, req: StudioRenderRequest) -> dict[str, Any]:
    try:
        res = await render_studio_project_async(
            project_id=project_id,
            output_format=req.output_format,
            master_loudness=req.master_loudness,
        )
        res["audio_url"] = f"/v1/history/{res['history_item_id']}/audio"
        res["srt_url"] = f"/v1/studio/projects/{project_id}/srt"
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/v1/studio/projects/{project_id}/srt")
async def get_studio_srt(project_id: str) -> PlainTextResponse:
    proj = db.get_studio_project(project_id)
    if not proj or not proj.get("last_srt_path") or not Path(proj["last_srt_path"]).exists():
        raise HTTPException(status_code=404, detail="Studio subtitles not found. Render project first.")
    return PlainTextResponse(Path(proj["last_srt_path"]).read_text(encoding="utf-8"), media_type="text/plain")


# ==============================================================================
# History & Audio Waveforms
# ==============================================================================


@app.get("/v1/history")
async def get_history(
    item_type: str | None = Query(default=None),
    page_size: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    items = db.list_history(item_type=item_type, limit=page_size)
    for it in items:
        it["audio_url"] = (
            f"/v1/history/{it['history_item_id']}/audio" if it.get("audio_path") else None
        )
    return {"history": items}


@app.get("/v1/history/{history_item_id}/audio")
async def get_history_audio(history_item_id: str) -> FileResponse:
    item = db.get_history_item(history_item_id)
    if not item or not item.get("audio_path") or not Path(item["audio_path"]).exists():
        raise HTTPException(status_code=404, detail="Audio file not found.")
    p = Path(item["audio_path"])
    mime = "video/mp4" if p.suffix.lower() == ".mp4" else normalize_output_format(p.suffix.lstrip("."))[1]
    return FileResponse(str(p), media_type=mime, filename=p.name)


@app.get("/v1/history/{history_item_id}/waveform")
async def get_history_waveform(
    history_item_id: str,
    bars: int = Query(default=72, ge=16, le=180),
) -> dict[str, Any]:
    item = db.get_history_item(history_item_id)
    if not item or not item.get("audio_path") or not Path(item["audio_path"]).exists():
        return {"peaks": [0.1] * bars}
    peaks = await asyncio.to_thread(compute_waveform_peaks, item["audio_path"], bars)
    return {"peaks": peaks}


@app.delete("/v1/history/{history_item_id}")
async def delete_history_item(history_item_id: str) -> dict[str, Any]:
    item = db.get_history_item(history_item_id)
    if not item:
        raise HTTPException(status_code=404, detail="History item not found.")
    if item.get("audio_path"):
        Path(item["audio_path"]).unlink(missing_ok=True)
    db.delete_history_item(history_item_id)
    return {"status": "ok"}
