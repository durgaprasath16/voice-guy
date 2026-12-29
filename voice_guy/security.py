"""Production security, rate limiting, upload validation, CORS, and AI safety guardrails for VOICE GUY."""

from __future__ import annotations

import hmac
import logging
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from fastapi import HTTPException, Request, UploadFile

logger = logging.getLogger("voice_guy.security")

ALLOWED_MEDIA_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".ogg",
    ".oga",
    ".opus",
    ".flac",
    ".m4a",
    ".aac",
    ".webm",
    ".mp4",
    ".mov",
    ".mkv",
}

ALLOWED_MEDIA_MIME_PREFIXES = ("audio/", "video/", "application/ogg", "application/octet-stream")

AI_GENERATION_PREFIXES = (
    "/v1/text-to-speech",
    "/v1/voices/add",
    "/v1/sound-generation",
    "/v1/speech-to-text",
    "/v1/dubbing",
    "/v1/audio-isolation",
    "/v1/speech-to-speech",
    "/v1/mastering",
    "/v1/audio-qc",
    "/v1/agents/",
)


def get_allowed_origins() -> list[str]:
    """Return strict CORS origin allow-list (never wildcard '*')."""
    raw = os.environ.get("VOICE_GUY_ALLOWED_ORIGINS", "").strip()
    if raw:
        origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip() and o.strip() != "*"]
        if origins:
            return origins
    return [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]


def get_configured_api_key() -> str:
    return os.environ.get("VOICE_GUY_API_KEY", "").strip()


def is_auth_enabled() -> bool:
    return bool(get_configured_api_key())


def get_max_upload_bytes() -> int:
    try:
        mb = int(os.environ.get("VOICE_GUY_MAX_UPLOAD_MB", "50"))
    except ValueError:
        mb = 50
    return max(1, min(500, mb)) * 1024 * 1024


def extract_client_key(request: Request) -> str:
    """Extract API token from standard ElevenLabs (`xi-api-key`), `X-API-Key`, or `Authorization: Bearer`."""
    key = request.headers.get("xi-api-key") or request.headers.get("x-api-key") or ""
    if not key:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()
    return key.strip()


def verify_api_key_if_configured(request: Request) -> None:
    """Enforce constant-time API key authentication whenever VOICE_GUY_API_KEY is set."""
    expected = get_configured_api_key()
    if not expected:
        return
    provided = extract_client_key(request)
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Provide a valid xi-api-key or Authorization Bearer token.",
        )


def _client_identifier(request: Request) -> str:
    """Build per-user/key + per-IP bucket identifier safely."""
    token = extract_client_key(request)
    if token:
        return f"key:{token[:12]}"
    # Only trust X-Forwarded-For if explicitly enabled behind a trusted reverse proxy
    if os.environ.get("VOICE_GUY_TRUST_PROXY", "").lower() in ("1", "true", "yes"):
        xff = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        if xff:
            return f"ip:{xff}"
    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter (per-minute + daily buckets)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._min_buckets: dict[str, deque[float]] = {}
        self._day_buckets: dict[str, deque[float]] = {}

    def reset(self) -> None:
        with self._lock:
            self._min_buckets.clear()
            self._day_buckets.clear()

    def check(self, request: Request) -> tuple[bool, int]:
        path = request.url.path
        is_ai = request.method in ("POST", "PUT") and any(
            path.startswith(p) for p in AI_GENERATION_PREFIXES
        )
        per_min_limit = int(
            os.environ.get(
                "VOICE_GUY_AI_LIMIT_PER_MIN" if is_ai else "VOICE_GUY_RATE_LIMIT_PER_MIN",
                "45" if is_ai else "180",
            )
        )
        daily_limit = int(
            os.environ.get(
                "VOICE_GUY_AI_DAILY_LIMIT" if is_ai else "VOICE_GUY_DAILY_LIMIT",
                "1500" if is_ai else "10000",
            )
        )
        if per_min_limit <= 0:
            return True, 0

        bucket_id = f"{'ai' if is_ai else 'api'}:{_client_identifier(request)}"
        now = time.monotonic()
        min_cutoff = now - 60.0
        day_cutoff = now - 86400.0

        with self._lock:
            m_q = self._min_buckets.setdefault(bucket_id, deque())
            while m_q and m_q[0] < min_cutoff:
                m_q.popleft()
            if len(m_q) >= per_min_limit:
                retry_after = max(1, int(60.0 - (now - m_q[0])) + 1)
                return False, retry_after

            d_q = self._day_buckets.setdefault(bucket_id, deque())
            while d_q and d_q[0] < day_cutoff:
                d_q.popleft()
            if daily_limit > 0 and len(d_q) >= daily_limit:
                return False, 3600

            m_q.append(now)
            d_q.append(now)
        return True, 0


rate_limiter = SlidingWindowRateLimiter()


def _looks_like_valid_media_bytes(head: bytes, ext: str) -> bool:
    """Validate audio/video magic bytes to block disguised HTML/JS/executable uploads."""
    if len(head) < 4:
        return False
    # Block obvious text/HTML/script payloads immediately
    low_head = head[:64].lstrip().lower()
    if low_head.startswith((b"<!doctype", b"<html", b"<script", b"<?php", b"#!/", b"mz")):
        return False

    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return True
    if head[:3] == b"ID3" or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return True
    if head[:4] == b"OggS":
        return True
    if head[:4] == b"fLaC":
        return True
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return True
    if head[:4] == b"\x1a\x45\xdf\xa3":  # EBML (WebM / MKV)
        return True
    if ext in (".aac", ".mp3") and head[0] == 0xFF and (head[1] & 0xF0) == 0xF0:
        return True
    return False


async def validate_and_save_upload(
    upload: UploadFile,
    directory: Path,
    prefix: str = "up",
) -> Path:
    """Validate extension, MIME type, size limit, and magic bytes, then save to a safe UUID path."""
    filename = upload.filename or ""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_MEDIA_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext or 'unknown'}'. Allowed audio/video formats: {', '.join(sorted(ALLOWED_MEDIA_EXTENSIONS))}.",
        )

    ctype = (upload.content_type or "application/octet-stream").lower().split(";")[0].strip()
    if not any(ctype.startswith(p) for p in ALLOWED_MEDIA_MIME_PREFIXES):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid media MIME type '{ctype}'. Upload a valid audio or video file.",
        )

    max_bytes = get_max_upload_bytes()
    content = await upload.read(max_bytes + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded media file is empty.")
    if len(content) > max_bytes:
        mb = max_bytes // (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"File exceeds maximum allowed upload size ({mb} MB).")

    if not _looks_like_valid_media_bytes(content[:64], ext):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file content does not match a valid audio or video media signature.",
        )

    directory.mkdir(parents=True, exist_ok=True)
    dst = directory / f"{prefix}_{uuid.uuid4().hex[:12]}{ext}"
    dst.write_bytes(content)
    return dst
