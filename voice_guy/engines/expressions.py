"""Inline Expressive Acting & Prosody Tag Engine for VOICE GUY.

Supports ElevenLabs-v3-style inline direction tags inside any script (including native languages
and cloned voices):
  - Beat/section tags: [whisper]...[/whisper], [dramatic]...[/dramatic], [excited]...[/excited],
    [cheerful]...[/cheerful], [sad]...[/sad], [calm]...[/calm], [angry]...[/angry], [storyteller]...[/storyteller]
  - Non-verbal organic cues: [pause], [pause 1.5s], [sighs], [laughs], [gasp], [clears throat]
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.signal as sps
import soundfile as sf

TAG_STYLE_NAMES = {
    "whisper",
    "dramatic",
    "excited",
    "cheerful",
    "sad",
    "calm",
    "angry",
    "storyteller",
    "news",
    "neutral",
}

_INLINE_TAG_RE = re.compile(
    r"\[(?P<close>/)?(?P<tag>whisper|dramatic|excited|cheerful|sad|calm|angry|storyteller|news|neutral|pause(?:\s+\d+(?:\.\d+)?s?)?|sighs?|laughs?|chuckles?|gasp|clears\s+throat)\]",
    re.IGNORECASE,
)


@dataclass
class ScriptBeat:
    kind: str  # "speech" | "cue"
    text: str = ""
    expression: str = "neutral"
    cue_name: str = ""
    cue_duration: float = 0.5


def has_inline_tags(text: str) -> bool:
    return bool(_INLINE_TAG_RE.search(text or ""))


def parse_expressive_script(text: str, default_expression: str = "neutral") -> list[ScriptBeat]:
    """Parse a script containing inline acting & cue tags into ordered expressive beats."""
    beats: list[ScriptBeat] = []
    current_expr = (default_expression or "neutral").strip().lower()
    pos = 0

    for m in _INLINE_TAG_RE.finditer(text):
        before = text[pos : m.start()].strip()
        if before:
            beats.append(ScriptBeat(kind="speech", text=before, expression=current_expr))

        raw_tag = m.group("tag").strip().lower()
        is_close = bool(m.group("close"))

        if raw_tag in TAG_STYLE_NAMES:
            current_expr = (default_expression or "neutral").strip().lower() if is_close else raw_tag
        elif raw_tag.startswith("pause"):
            dur_m = re.search(r"(\d+(?:\.\d+)?)", raw_tag)
            dur = max(0.15, min(5.0, float(dur_m.group(1)))) if dur_m else 0.55
            beats.append(ScriptBeat(kind="cue", cue_name="pause", cue_duration=dur))
        elif raw_tag.startswith("sigh"):
            beats.append(ScriptBeat(kind="cue", cue_name="sigh", cue_duration=0.65))
        elif raw_tag.startswith(("laugh", "chuckle")):
            beats.append(ScriptBeat(kind="cue", cue_name="laugh", cue_duration=0.72))
        elif raw_tag == "gasp":
            beats.append(ScriptBeat(kind="cue", cue_name="gasp", cue_duration=0.38))
        elif raw_tag.startswith("clears"):
            beats.append(ScriptBeat(kind="cue", cue_name="throat", cue_duration=0.45))

        pos = m.end()

    tail = text[pos:].strip()
    if tail:
        beats.append(ScriptBeat(kind="speech", text=tail, expression=current_expr))

    return beats


def synthesize_vocal_cue(cue_name: str, duration_sec: float, dst_wav: Path, sr: int = 24000) -> Path:
    """Synthesize subtle, natural organic breath/vocal cues (pause, sigh, laugh, gasp, throat)."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    n = max(120, int(round(duration_sec * sr)))
    rng = np.random.default_rng(abs(hash((cue_name, round(duration_sec, 2)))) % (2**32 - 1))
    t = np.linspace(0.0, duration_sec, n, dtype=np.float32)

    if cue_name == "pause":
        # Subtle natural room tone instead of dead digital zero
        sig = rng.standard_normal(n).astype(np.float32) * 0.0008
    elif cue_name == "sigh":
        noise = rng.standard_normal(n).astype(np.float32)
        sos = sps.butter(3, (320.0 / (sr * 0.5), 2400.0 / (sr * 0.5)), btype="bandpass", output="sos")
        breath = sps.sosfilt(sos, noise).astype(np.float32)
        env = np.maximum(0.0, np.sin(np.pi * (t / max(0.1, duration_sec)))) ** 1.3 * np.exp(-t * 1.4)
        glottal = np.sin(2 * np.pi * (155.0 - 45.0 * (t / max(0.1, duration_sec))) * t) * 0.08
        sig = (breath * 0.32 + glottal) * env
    elif cue_name == "gasp":
        noise = rng.standard_normal(n).astype(np.float32)
        sos = sps.butter(3, (900.0 / (sr * 0.5), 4200.0 / (sr * 0.5)), btype="bandpass", output="sos")
        inhale = sps.sosfilt(sos, noise).astype(np.float32)
        u = t / max(0.08, duration_sec)
        env = np.where(u < 0.72, (u / 0.72) ** 1.5, np.maximum(0.0, (1.0 - u) / 0.28))
        sig = inhale * env * 0.34
    elif cue_name == "laugh":
        # Rhythmic formant chuckle pulses ("ha-ha-ha")
        sig = np.zeros(n, dtype=np.float32)
        pulses = 4
        pulse_len = max(1, n // pulses)
        for i in range(pulses):
            s = i * pulse_len
            e = min(n, s + pulse_len)
            tp = np.arange(e - s, dtype=np.float32) / sr
            u = tp / max(0.05, (e - s) / sr)
            p_env = np.maximum(0.0, np.sin(np.pi * u)) ** 1.6 * (1.0 - 0.14 * i)
            f0 = 195.0 - 14.0 * i - 25.0 * u
            tone = (
                0.5 * np.sin(2 * np.pi * np.cumsum(f0) / sr)
                + 0.3 * np.sin(2 * np.pi * np.cumsum(f0 * 2.0) / sr)
                + 0.2 * np.sin(2 * np.pi * np.cumsum(f0 * 3.0) / sr)
            )
            breath = rng.standard_normal(e - s).astype(np.float32) * 0.25
            sos = sps.butter(2, (500.0 / (sr * 0.5), 2100.0 / (sr * 0.5)), btype="bandpass", output="sos")
            ha = sps.sosfilt(sos, tone * 0.55 + breath).astype(np.float32)
            sig[s:e] += ha * p_env * 0.42
    else:
        # Throat clear
        noise = rng.standard_normal(n).astype(np.float32)
        sos = sps.butter(3, (250.0 / (sr * 0.5), 1800.0 / (sr * 0.5)), btype="bandpass", output="sos")
        body = sps.sosfilt(sos, noise).astype(np.float32)
        env = np.maximum(0.0, np.sin(2 * np.pi * t / max(0.1, duration_sec))) ** 2
        sig = body * env * 0.28

    peak = float(np.max(np.abs(sig)))
    if peak > 0.45:
        sig = sig * (0.42 / peak)

    sf.write(str(dst_wav), sig.astype(np.float32), sr, subtype="PCM_16")
    return dst_wav
