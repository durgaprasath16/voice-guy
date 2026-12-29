"""Pydantic schemas for VOICE GUY API (ElevenLabs v1 compatible + Voice Agent personas)."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class VoiceSettings(BaseModel):
    stability: float = Field(default=0.5, ge=0.0, le=1.0)
    similarity_boost: float = Field(default=0.78, ge=0.0, le=1.0)
    style: float = Field(default=0.5, ge=0.0, le=1.0)
    expression: str = Field(default="neutral")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch: float = Field(default=0.0, ge=-12.0, le=12.0)
    use_speaker_boost: bool = True


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=25000)
    model_id: str = Field(default="voice_guy_multilingual_v2")
    language_code: str | None = None
    voice_settings: VoiceSettings = Field(default_factory=VoiceSettings)
    output_format: str | None = None
    engine: str = Field(default="auto")


class SFXRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    duration_seconds: float | None = Field(default=4.0, ge=0.5, le=22.0)
    prompt_influence: float = Field(default=0.5, ge=0.0, le=1.0)
    output_format: str = Field(default="mp3")
    engine: str = Field(default="auto")


class AgentCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    role: str = Field(default="Custom Voice Agent", max_length=160)
    system_prompt: str = Field(default="", max_length=4000)
    first_message: str = Field(default="Hello! How can I help you today?", max_length=600)
    voice_id: str = Field(default="en-US-AvaMultilingualNeural")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch: float = Field(default=0.0, ge=-12.0, le=12.0)
    language: str = Field(default="en")
    knowledge: str = Field(default="", max_length=8000)


class AgentUpdateRequest(BaseModel):
    name: str | None = None
    role: str | None = None
    system_prompt: str | None = None
    first_message: str | None = None
    voice_id: str | None = None
    speed: float | None = None
    pitch: float | None = None
    language: str | None = None
    knowledge: str | None = None


class AgentTextTurnRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    session_id: str = Field(default="default")
    speak_reply: bool = Field(default=True)


class StudioProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    default_voice_id: str = Field(default="en-US-AndrewMultilingualNeural")


class StudioProjectUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    default_voice_id: str | None = None
    bg_volume: float | None = None


class StudioBlockInput(BaseModel):
    block_id: str | None = None
    speaker_name: str = "Narrator"
    voice_id: str = "en-US-AndrewMultilingualNeural"
    text: str = ""
    pause_ms: int = Field(default=350, ge=0, le=5000)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch: float = Field(default=0.0, ge=-12.0, le=12.0)
    style: str = "neutral"


class StudioBlocksSaveRequest(BaseModel):
    blocks: list[StudioBlockInput]


class StudioRenderRequest(BaseModel):
    output_format: str = "mp3"
    master_loudness: bool = True
