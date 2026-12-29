"""All-Language Pronunciation, Code-Switch (Tanglish/Hinglish/Tenglish), and Prosody Guard Engine.

Ensures crisp, natural native pronunciation across Indian & global languages:
- Delegates Tamil & Chennai Tanglish to `tamil_phonetics.py`.
- Normalizes Hinglish (Hindi-English), Tenglish (Telugu-English), Kanglish, and common
  acronyms/symbols/punctuation across languages so neural TTS never stumbles or spells gibberish.
- Provides language-family safe prosody bounds (protecting mora-timed & tonal languages like
  Tamil, Malayalam, Telugu, Kannada, Japanese, Chinese, Thai, and Vietnamese from harsh speed/pitch distortion).
"""

from __future__ import annotations

import re

from voice_guy.engines.tamil_phonetics import (
    clamp_tamil_native_prosody,
    is_tanglish_text,
    normalize_tamil_for_tts,
    normalize_tanglish_for_native_tts,
)

# Common Hinglish Latin-Devanagari hybrid & abbreviation fixes
HINGLISH_LEXICON: list[tuple[str, str]] = [
    (r"\bpodcast[-\s]*में(?=\s|$|[.,!?;:])", "पॉडकास्ट में"),
    (r"\bfestival[-\s]*का(?=\s|$|[.,!?;:])", "फेस्टिवल का"),
    (r"\bvideo[-\s]*को(?=\s|$|[.,!?;:])", "वीडियो को"),
    (r"\bAI\b", "ए आई"),
    (r"\bVOICE GUY\b", "वॉयस गाय"),
]

# Universal TTS clarity normalization (acronyms, currency, symbols) for English/global scripts
UNIVERSAL_EN_CLARITY: list[tuple[str, str]] = [
    (r"\bLUFS\b", "L U F S"),
    (r"\bdBTP\b", "decibels true peak"),
    (r"\bSRT\b", "S R T"),
    (r"\bBGM\b", "background music"),
    (r"\bSFX\b", "sound effects"),
    (r"\b(\d+)\s*kHz\b", r"\1 kilohertz"),
    (r"\b(\d+)\s*Hz\b", r"\1 hertz"),
    (r"\b(\d+)\s*dB\b", r"\1 decibels"),
    (r"₹\s*(\d+)", r"\1 rupees"),
]

# Languages whose mora timing, geminates, or lexical tones degrade under aggressive pitch/speed shifts
PROSODY_SENSITIVE_LANGS = {"ta", "tanglish", "ml", "te", "kn", "ja", "zh", "th", "vi"}
INDIC_LANGS = {"hi", "mr", "bn", "gu", "ur", "ta", "te", "kn", "ml", "tanglish"}

# Natural conversational speaking rate bounds (characters per second) by language family
NATURAL_CPS_BOUNDS: dict[str, tuple[float, float]] = {
    "en": (10.0, 20.0),
    "ta": (6.5, 15.5),
    "tanglish": (6.5, 16.0),
    "hi": (8.0, 18.0),
    "te": (7.0, 16.0),
    "kn": (7.0, 16.0),
    "ml": (6.5, 15.5),
    "mr": (8.0, 17.5),
    "bn": (8.0, 17.5),
    "gu": (8.0, 17.5),
    "ur": (8.0, 18.0),
    "ja": (3.2, 8.5),
    "zh": (2.5, 6.8),
    "ko": (4.0, 9.5),
    "ar": (7.5, 16.5),
    "es": (10.5, 20.5),
    "fr": (10.5, 20.5),
    "de": (10.0, 19.5),
}


def normalize_text_for_language(text: str, language: str | None = None) -> tuple[str, str]:
    """Normalize script text for natural native pronunciation. Returns (clean_text, effective_lang)."""
    raw = (text or "").strip()
    if not raw:
        return "", (language or "en")

    lang = (language or "").lower().strip()
    if lang == "tanglish" or (lang in ("", "ta") and is_tanglish_text(raw)):
        return normalize_tanglish_for_native_tts(raw), "tanglish"

    if lang.startswith("ta"):
        return normalize_tamil_for_tts(raw), "ta"

    # Check Hindi / Hinglish
    has_deva = any(0x0900 <= ord(ch) <= 0x097F for ch in raw)
    if lang.startswith("hi") or has_deva:
        out = raw
        for pat, repl in HINGLISH_LEXICON:
            out = re.sub(pat, repl, out, flags=re.IGNORECASE)
        # Clean stray Latin-Devanagari hyphens
        out = re.sub(r"([A-Za-z]+)-([\u0900-\u097F]+)", r"\1 \2", out)
        return re.sub(r"\s+", " ", out).strip(), (lang.split("-")[0] or "hi")

    # Clean stray Latin-Indic hyphens for Telugu/Kannada/Malayalam/Bengali/Gujarati
    out = re.sub(r"([A-Za-z]+)-([\u0980-\u0D7F]+)", r"\1 \2", raw)

    # English / global acronym & unit pronunciation polish
    if not lang or lang.startswith("en"):
        for pat, repl in UNIVERSAL_EN_CLARITY:
            out = re.sub(pat, repl, out)

    out = re.sub(r"\s+", " ", out).strip()
    return out, (lang or "en")


def clamp_prosody_for_language(
    lang: str,
    speed: float,
    pitch_semitones: float,
    volume_pct: float,
) -> tuple[float, float, float]:
    """Apply language-aware prosody safety rails so articulation & tones stay 100% natural."""
    code = (lang or "en").lower().split("-")[0]
    if code in ("ta", "tanglish"):
        return clamp_tamil_native_prosody(speed, pitch_semitones, volume_pct)
    if code in PROSODY_SENSITIVE_LANGS:
        return (
            max(0.90, min(1.08, float(speed))),
            max(-0.75, min(0.75, float(pitch_semitones))),
            max(-14.0, min(10.0, float(volume_pct))),
        )
    if code in INDIC_LANGS:
        return (
            max(0.88, min(1.12, float(speed))),
            max(-1.2, min(1.2, float(pitch_semitones))),
            max(-16.0, min(10.0, float(volume_pct))),
        )
    return (
        max(0.65, min(1.35, float(speed))),
        max(-6.0, min(6.0, float(pitch_semitones))),
        max(-24.0, min(14.0, float(volume_pct))),
    )
