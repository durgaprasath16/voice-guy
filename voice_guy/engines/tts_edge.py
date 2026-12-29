"""Edge-TTS engine: 300+ free multilingual Microsoft neural voices, zero API key."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import edge_tts

# Drop-in compatibility map for standard ElevenLabs premade voice IDs and names
ELEVENLABS_VOICE_ALIASES: dict[str, dict[str, str]] = {
    "21m00Tcm4TlvDq8ikWAM": {"name": "Rachel", "edge_id": "en-US-AvaMultilingualNeural", "gender": "Female", "accent": "American", "description": "Calm, warm, clear narration voice"},
    "rachel": {"name": "Rachel", "edge_id": "en-US-AvaMultilingualNeural", "gender": "Female", "accent": "American", "description": "Calm, warm, clear narration voice"},
    "pNInz6obpgDQGcFmaJgB": {"name": "Adam", "edge_id": "en-US-AndrewMultilingualNeural", "gender": "Male", "accent": "American", "description": "Deep, authoritative storytelling voice"},
    "adam": {"name": "Adam", "edge_id": "en-US-AndrewMultilingualNeural", "gender": "Male", "accent": "American", "description": "Deep, authoritative storytelling voice"},
    "EXAVITQu4vr4xnSDxMaL": {"name": "Bella", "edge_id": "en-US-EmmaMultilingualNeural", "gender": "Female", "accent": "American", "description": "Soft, expressive conversational voice"},
    "bella": {"name": "Bella", "edge_id": "en-US-EmmaMultilingualNeural", "gender": "Female", "accent": "American", "description": "Soft, expressive conversational voice"},
    "ErXwobaYiN019PkySvjV": {"name": "Antoni", "edge_id": "en-US-BrianMultilingualNeural", "gender": "Male", "accent": "American", "description": "Well-rounded, crisp studio male voice"},
    "antoni": {"name": "Antoni", "edge_id": "en-US-BrianMultilingualNeural", "gender": "Male", "accent": "American", "description": "Well-rounded, crisp studio male voice"},
    "TxGEqnHWrfWFTfGW9XjX": {"name": "Josh", "edge_id": "en-US-ChristopherNeural", "gender": "Male", "accent": "American", "description": "Young, energetic creator voice"},
    "josh": {"name": "Josh", "edge_id": "en-US-ChristopherNeural", "gender": "Male", "accent": "American", "description": "Young, energetic creator voice"},
    "9BWtsMINqrJLrRacOk9x": {"name": "Aria", "edge_id": "en-US-AriaNeural", "gender": "Female", "accent": "American", "description": "Expressive, upbeat social & news voice"},
    "aria": {"name": "Aria", "edge_id": "en-US-AriaNeural", "gender": "Female", "accent": "American", "description": "Expressive, upbeat social & news voice"},
    "JBFqnCBsd6RMkjVDRZzb": {"name": "George", "edge_id": "en-GB-RyanNeural", "gender": "Male", "accent": "British", "description": "Warm British documentary narrator"},
    "george": {"name": "George", "edge_id": "en-GB-RyanNeural", "gender": "Male", "accent": "British", "description": "Warm British documentary narrator"},
    "XB0fDUnXU5powFXDhCwa": {"name": "Charlotte", "edge_id": "en-GB-SoniaNeural", "gender": "Female", "accent": "British", "description": "Refined British studio narrator"},
    "charlotte": {"name": "Charlotte", "edge_id": "en-GB-SoniaNeural", "gender": "Female", "accent": "British", "description": "Refined British studio narrator"},
    "N2lVS1w4EtoT3dr4eOWO": {"name": "Callum", "edge_id": "en-AU-WilliamNeural", "gender": "Male", "accent": "Australian", "description": "Crisp, engaging Australian voice"},
    "callum": {"name": "Callum", "edge_id": "en-AU-WilliamNeural", "gender": "Male", "accent": "Australian", "description": "Crisp, engaging Australian voice"},
    "onwK4e9ZLuTAKqWW03F9": {"name": "Daniel", "edge_id": "en-IN-PrabhatNeural", "gender": "Male", "accent": "Indian", "description": "Clear Indian English presenter voice"},
    "ananya": {"name": "Ananya", "edge_id": "en-IN-NeerjaNeural", "gender": "Female", "accent": "Indian", "description": "Warm, articulate Indian English voice"},
}

FALLBACK_EDGE_VOICES: list[dict[str, Any]] = [
    {"voice_id": "en-US-AndrewMultilingualNeural", "name": "Andrew (Multilingual)", "locale": "en-US", "language": "en", "gender": "Male"},
    {"voice_id": "en-US-AvaMultilingualNeural", "name": "Ava (Multilingual)", "locale": "en-US", "language": "en", "gender": "Female"},
    {"voice_id": "en-US-BrianMultilingualNeural", "name": "Brian (Multilingual)", "locale": "en-US", "language": "en", "gender": "Male"},
    {"voice_id": "en-US-EmmaMultilingualNeural", "name": "Emma (Multilingual)", "locale": "en-US", "language": "en", "gender": "Female"},
    {"voice_id": "en-US-AriaNeural", "name": "Aria (US)", "locale": "en-US", "language": "en", "gender": "Female"},
    {"voice_id": "en-US-GuyNeural", "name": "Guy (US)", "locale": "en-US", "language": "en", "gender": "Male"},
    {"voice_id": "en-US-JennyNeural", "name": "Jenny (US)", "locale": "en-US", "language": "en", "gender": "Female"},
    {"voice_id": "en-US-ChristopherNeural", "name": "Christopher (US)", "locale": "en-US", "language": "en", "gender": "Male"},
    {"voice_id": "en-GB-RyanNeural", "name": "Ryan (UK)", "locale": "en-GB", "language": "en", "gender": "Male"},
    {"voice_id": "en-GB-SoniaNeural", "name": "Sonia (UK)", "locale": "en-GB", "language": "en", "gender": "Female"},
    {"voice_id": "en-IN-NeerjaNeural", "name": "Neerja (India)", "locale": "en-IN", "language": "en", "gender": "Female"},
    {"voice_id": "en-IN-PrabhatNeural", "name": "Prabhat (India)", "locale": "en-IN", "language": "en", "gender": "Male"},
    {"voice_id": "es-ES-AlvaroNeural", "name": "Alvaro (Spanish)", "locale": "es-ES", "language": "es", "gender": "Male"},
    {"voice_id": "es-MX-DaliaNeural", "name": "Dalia (Spanish MX)", "locale": "es-MX", "language": "es", "gender": "Female"},
    {"voice_id": "fr-FR-HenriNeural", "name": "Henri (French)", "locale": "fr-FR", "language": "fr", "gender": "Male"},
    {"voice_id": "fr-FR-DeniseNeural", "name": "Denise (French)", "locale": "fr-FR", "language": "fr", "gender": "Female"},
    {"voice_id": "de-DE-ConradNeural", "name": "Conrad (German)", "locale": "de-DE", "language": "de", "gender": "Male"},
    {"voice_id": "de-DE-KatjaNeural", "name": "Katja (German)", "locale": "de-DE", "language": "de", "gender": "Female"},
    {"voice_id": "hi-IN-MadhurNeural", "name": "Madhur (Hindi)", "locale": "hi-IN", "language": "hi", "gender": "Male"},
    {"voice_id": "hi-IN-SwaraNeural", "name": "Swara (Hindi)", "locale": "hi-IN", "language": "hi", "gender": "Female"},
    {"voice_id": "ta-IN-ValluvarNeural", "name": "Valluvar (Tamil)", "locale": "ta-IN", "language": "ta", "gender": "Male"},
    {"voice_id": "ta-IN-PallaviNeural", "name": "Pallavi (Tamil)", "locale": "ta-IN", "language": "ta", "gender": "Female"},
    {"voice_id": "te-IN-MohanNeural", "name": "Mohan (Telugu)", "locale": "te-IN", "language": "te", "gender": "Male"},
    {"voice_id": "te-IN-ShrutiNeural", "name": "Shruti (Telugu)", "locale": "te-IN", "language": "te", "gender": "Female"},
    {"voice_id": "ja-JP-KeitaNeural", "name": "Keita (Japanese)", "locale": "ja-JP", "language": "ja", "gender": "Male"},
    {"voice_id": "ja-JP-NanamiNeural", "name": "Nanami (Japanese)", "locale": "ja-JP", "language": "ja", "gender": "Female"},
    {"voice_id": "ko-KR-InJoonNeural", "name": "InJoon (Korean)", "locale": "ko-KR", "language": "ko", "gender": "Male"},
    {"voice_id": "ko-KR-SunHiNeural", "name": "SunHi (Korean)", "locale": "ko-KR", "language": "ko", "gender": "Female"},
    {"voice_id": "zh-CN-YunxiNeural", "name": "Yunxi (Chinese)", "locale": "zh-CN", "language": "zh", "gender": "Male"},
    {"voice_id": "zh-CN-XiaoxiaoNeural", "name": "Xiaoxiao (Chinese)", "locale": "zh-CN", "language": "zh", "gender": "Female"},
    {"voice_id": "pt-BR-AntonioNeural", "name": "Antonio (Portuguese BR)", "locale": "pt-BR", "language": "pt", "gender": "Male"},
    {"voice_id": "it-IT-DiegoNeural", "name": "Diego (Italian)", "locale": "it-IT", "language": "it", "gender": "Male"},
    {"voice_id": "ar-SA-HamedNeural", "name": "Hamed (Arabic)", "locale": "ar-SA", "language": "ar", "gender": "Male"},
    {"voice_id": "ru-RU-DmitryNeural", "name": "Dmitry (Russian)", "locale": "ru-RU", "language": "ru", "gender": "Male"},
]

DEFAULT_LANG_VOICES: dict[str, dict[str, str]] = {
    "en": {"male": "en-US-AndrewMultilingualNeural", "female": "en-US-AvaMultilingualNeural"},
    "en-in": {"male": "en-IN-PrabhatNeural", "female": "en-IN-NeerjaExpressiveNeural"},
    "hi": {"male": "hi-IN-MadhurNeural", "female": "hi-IN-SwaraNeural"},
    "ta": {"male": "ta-IN-ValluvarNeural", "female": "ta-IN-PallaviNeural"},
    "te": {"male": "te-IN-MohanNeural", "female": "te-IN-ShrutiNeural"},
    "kn": {"male": "kn-IN-GaganNeural", "female": "kn-IN-SapnaNeural"},
    "ml": {"male": "ml-IN-MidhunNeural", "female": "ml-IN-SobhanaNeural"},
    "mr": {"male": "mr-IN-ManoharNeural", "female": "mr-IN-AarohiNeural"},
    "bn": {"male": "bn-IN-BashkarNeural", "female": "bn-IN-TanishaaNeural"},
    "gu": {"male": "gu-IN-NiranjanNeural", "female": "gu-IN-DhwaniNeural"},
    "ur": {"male": "ur-IN-SalmanNeural", "female": "ur-IN-GulNeural"},
    "es": {"male": "es-ES-AlvaroNeural", "female": "es-MX-DaliaNeural"},
    "fr": {"male": "fr-FR-HenriNeural", "female": "fr-FR-DeniseNeural"},
    "de": {"male": "de-DE-ConradNeural", "female": "de-DE-KatjaNeural"},
    "ja": {"male": "ja-JP-KeitaNeural", "female": "ja-JP-NanamiNeural"},
    "ko": {"male": "ko-KR-InJoonNeural", "female": "ko-KR-SunHiNeural"},
    "zh": {"male": "zh-CN-YunxiNeural", "female": "zh-CN-XiaoxiaoNeural"},
    "pt": {"male": "pt-BR-AntonioNeural", "female": "pt-BR-FranciscaNeural"},
    "it": {"male": "it-IT-DiegoNeural", "female": "it-IT-ElsaNeural"},
    "ar": {"male": "ar-SA-HamedNeural", "female": "ar-SA-ZariyahNeural"},
    "ru": {"male": "ru-RU-DmitryNeural", "female": "ru-RU-SvetlanaNeural"},
    "nl": {"male": "nl-NL-MaartenNeural", "female": "nl-NL-ColetteNeural"},
    "tr": {"male": "tr-TR-AhmetNeural", "female": "tr-TR-EmelNeural"},
    "pl": {"male": "pl-PL-MarekNeural", "female": "pl-PL-ZofiaNeural"},
    "id": {"male": "id-ID-ArdiNeural", "female": "id-ID-GadisNeural"},
    "vi": {"male": "vi-VN-NamMinhNeural", "female": "vi-VN-HoaiMyNeural"},
    "th": {"male": "th-TH-NiwatNeural", "female": "th-TH-PremwadeeNeural"},
}

# Expressive prosody presets applied cleanly to voiceovers & cloned voices
EXPRESSION_PROFILES: dict[str, dict[str, float]] = {
    "neutral": {"speed_mult": 1.00, "pitch_st": 0.0, "volume_pct": 0.0},
    "storyteller": {"speed_mult": 0.94, "pitch_st": -0.5, "volume_pct": 0.0},
    "dramatic": {"speed_mult": 0.88, "pitch_st": -1.8, "volume_pct": 8.0},
    "cheerful": {"speed_mult": 1.08, "pitch_st": 1.3, "volume_pct": 6.0},
    "excited": {"speed_mult": 1.14, "pitch_st": 1.9, "volume_pct": 10.0},
    "calm": {"speed_mult": 0.90, "pitch_st": -0.7, "volume_pct": -6.0},
    "sad": {"speed_mult": 0.85, "pitch_st": -1.4, "volume_pct": -10.0},
    "whisper": {"speed_mult": 0.88, "pitch_st": -0.3, "volume_pct": -16.0},
    "angry": {"speed_mult": 1.08, "pitch_st": 0.4, "volume_pct": 12.0},
    "news": {"speed_mult": 1.03, "pitch_st": 0.0, "volume_pct": 4.0},
}

_MARATHI_HINTS = ("ळ", "आहे", "तुम्ही", "माझे", "नमस्कार", "मराठी", "कसे", "स्वागत आहे")
_URDU_CHARS = set("ٹڈڑںےہگچپژ")


def detect_text_language(text: str) -> str | None:
    """Detect native language code from Unicode script ranges for authentic phonetic routing."""
    if not text:
        return None
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        if 0x0B80 <= cp <= 0x0BFF:
            counts["ta"] = counts.get("ta", 0) + 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["te"] = counts.get("te", 0) + 1
        elif 0x0C80 <= cp <= 0x0CFF:
            counts["kn"] = counts.get("kn", 0) + 1
        elif 0x0D00 <= cp <= 0x0D7F:
            counts["ml"] = counts.get("ml", 0) + 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["bn"] = counts.get("bn", 0) + 1
        elif 0x0A80 <= cp <= 0x0AFF:
            counts["gu"] = counts.get("gu", 0) + 1
        elif 0x0900 <= cp <= 0x097F:
            counts["deva"] = counts.get("deva", 0) + 1
        elif 0x0600 <= cp <= 0x06FF:
            counts["arab"] = counts.get("arab", 0) + 1
        elif 0x3040 <= cp <= 0x30FF:
            counts["ja"] = counts.get("ja", 0) + 1
        elif 0xAC00 <= cp <= 0xD7AF:
            counts["ko"] = counts.get("ko", 0) + 1
        elif 0x4E00 <= cp <= 0x9FFF:
            counts["zh"] = counts.get("zh", 0) + 1
        elif 0x0400 <= cp <= 0x04FF:
            counts["ru"] = counts.get("ru", 0) + 1
        elif 0x0E00 <= cp <= 0x0E7F:
            counts["th"] = counts.get("th", 0) + 1

    if not counts:
        return None

    # Japanese uses Kana + Kanji together; prefer ja if any Kana is present
    if counts.get("ja", 0) >= 2:
        return "ja"

    top_script = max(counts, key=lambda k: counts[k])
    if counts[top_script] < 2:
        return None

    if top_script == "deva":
        if any(h in text for h in _MARATHI_HINTS):
            return "mr"
        return "hi"
    if top_script == "arab":
        if any(ch in _URDU_CHARS for ch in text):
            return "ur"
        return "ar"
    return top_script


def infer_voice_gender(voice_id: str) -> str:
    low = (voice_id or "").lower()
    female_markers = (
        "ava", "emma", "aria", "jenny", "sonia", "neerja", "swara", "pallavi",
        "shruti", "sapna", "sobhana", "aarohi", "tanishaa", "dhwani", "gul",
        "dalia", "denise", "katja", "nanami", "sunhi", "xiaoxiao", "rachel",
        "bella", "charlotte", "ananya", "elsa", "zariyah", "svetlana",
    )
    return "female" if any(m in low for m in female_markers) else "male"


def get_expression_adjustments(
    expression: str = "neutral",
    style_intensity: float = 0.5,
) -> tuple[float, float, float]:
    """Return (speed_multiplier, pitch_semitones_delta, volume_pct) scaled by style_intensity."""
    key = (expression or "neutral").strip().lower()
    prof = EXPRESSION_PROFILES.get(key, EXPRESSION_PROFILES["neutral"])
    # Scale expression gently with style_intensity (0.5 = 100% nominal preset, 1.0 = 130%)
    scale = 0.65 + 0.65 * max(0.0, min(1.0, float(style_intensity)))
    speed_mult = 1.0 + (prof["speed_mult"] - 1.0) * scale
    pitch_delta = prof["pitch_st"] * scale
    vol_pct = prof["volume_pct"] * scale
    return speed_mult, pitch_delta, vol_pct


_VOICE_CACHE: list[dict[str, Any]] | None = None
_VOICE_CACHE_TS: float = 0.0
_CACHE_TTL = 3600.0


def resolve_edge_voice_id(voice_id: str) -> str:
    if not voice_id:
        return "en-US-AndrewMultilingualNeural"
    if voice_id in ELEVENLABS_VOICE_ALIASES:
        return ELEVENLABS_VOICE_ALIASES[voice_id]["edge_id"]
    lower = voice_id.lower()
    if lower in ELEVENLABS_VOICE_ALIASES:
        return ELEVENLABS_VOICE_ALIASES[lower]["edge_id"]
    if voice_id.startswith("edge:"):
        return voice_id.split(":", 1)[1]
    return voice_id


def pick_voice_for_language(lang_code: str, gender: str = "male") -> str:
    raw = (lang_code or "en").lower().replace("_", "-")
    g = "female" if (gender or "").lower().startswith("f") else "male"
    if raw in DEFAULT_LANG_VOICES:
        return DEFAULT_LANG_VOICES[raw][g]
    code = raw.split("-")[0]
    if code in DEFAULT_LANG_VOICES:
        return DEFAULT_LANG_VOICES[code][g]
    return DEFAULT_LANG_VOICES["en"][g]


async def list_edge_voices_async(force_refresh: bool = False) -> list[dict[str, Any]]:
    global _VOICE_CACHE, _VOICE_CACHE_TS
    if (
        not force_refresh
        and _VOICE_CACHE is not None
        and (time.time() - _VOICE_CACHE_TS) < _CACHE_TTL
    ):
        return _VOICE_CACHE

    voices: list[dict[str, Any]] = []
    seen_alias_names: set[str] = set()
    for alias_id, meta in ELEVENLABS_VOICE_ALIASES.items():
        if meta["name"] in seen_alias_names or len(alias_id) < 12:
            continue
        seen_alias_names.add(meta["name"])
        voices.append(
            {
                "voice_id": alias_id,
                "name": f"{meta['name']} (Premade)",
                "category": "premade",
                "engine": "edge-tts",
                "description": meta["description"],
                "labels": {
                    "accent": meta["accent"],
                    "gender": meta["gender"],
                    "language": "en",
                    "engine": "edge-tts",
                    "use_case": "narration",
                },
            }
        )

    try:
        raw = await asyncio.wait_for(edge_tts.list_voices(), timeout=12.0)
        for v in raw:
            short = v.get("ShortName", "")
            locale = v.get("Locale", "en-US")
            lang = locale.split("-")[0].lower()
            gender = v.get("Gender", "Neutral")
            friendly = v.get("FriendlyName", short)
            display = short.replace("Neural", "").split("-")[-1]
            display = f"{display} ({locale})"
            personalities = (v.get("VoiceTag") or {}).get("VoicePersonalities") or []
            categories = (v.get("VoiceTag") or {}).get("ContentCategories") or []
            desc_parts = [p for p in (personalities + categories) if p]
            voices.append(
                {
                    "voice_id": short,
                    "name": display,
                    "category": "premade",
                    "engine": "edge-tts",
                    "description": ", ".join(desc_parts) if desc_parts else friendly,
                    "labels": {
                        "locale": locale,
                        "language": lang,
                        "gender": gender,
                        "engine": "edge-tts",
                        "personalities": ", ".join(personalities[:3]),
                    },
                }
            )
    except Exception:
        for fv in FALLBACK_EDGE_VOICES:
            voices.append(
                {
                    "voice_id": fv["voice_id"],
                    "name": fv["name"],
                    "category": "premade",
                    "engine": "edge-tts",
                    "description": f"{fv['gender']} neural voice ({fv['locale']})",
                    "labels": {
                        "locale": fv["locale"],
                        "language": fv["language"],
                        "gender": fv["gender"],
                        "engine": "edge-tts",
                    },
                }
            )

    _VOICE_CACHE = voices
    _VOICE_CACHE_TS = time.time()
    return voices


def _format_rate(speed: float) -> str:
    pct = int(round((max(0.5, min(2.0, speed)) - 1.0) * 100))
    return f"{pct:+d}%"


def _format_pitch(pitch_semitones: float) -> str:
    hz = int(round(max(-12.0, min(12.0, pitch_semitones)) * 6.0))
    return f"{hz:+d}Hz"


def _format_volume(vol_pct: float) -> str:
    pct = int(round(max(-40.0, min(40.0, vol_pct))))
    return f"{pct:+d}%"


_SIBLING_FALLBACKS: dict[str, str] = {
    "en-US-AndrewMultilingualNeural": "en-US-GuyNeural",
    "en-US-AvaMultilingualNeural": "en-US-AriaNeural",
    "en-US-BrianMultilingualNeural": "en-US-ChristopherNeural",
    "en-US-EmmaMultilingualNeural": "en-US-JennyNeural",
}


async def _stream_edge_once(
    text: str,
    voice: str,
    rate_str: str,
    pitch_str: str,
    volume_str: str = "+0%",
) -> tuple[bytes, list[dict[str, Any]]]:
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate_str,
        pitch=pitch_str,
        volume=volume_str,
    )
    words: list[dict[str, Any]] = []
    audio_bytes = bytearray()
    async for chunk in communicate.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            audio_bytes.extend(chunk["data"])
        elif ctype == "WordBoundary":
            start_s = chunk.get("offset", 0) / 10_000_000.0
            dur_s = chunk.get("duration", 0) / 10_000_000.0
            words.append(
                {
                    "word": chunk.get("text", ""),
                    "start": round(start_s, 3),
                    "end": round(start_s + dur_s, 3),
                }
            )
    if not audio_bytes:
        raise RuntimeError(f"Edge-TTS returned empty audio for voice '{voice}'.")
    return bytes(audio_bytes), words


async def synthesize_edge_async(
    text: str,
    voice_id: str,
    out_mp3: Path,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    expression: str = "neutral",
    style: float = 0.5,
    language: str | None = None,
) -> dict[str, Any]:
    from voice_guy.engines.phonetics import (
        clamp_prosody_for_language,
        normalize_text_for_language,
    )
    from voice_guy.engines.tamil_phonetics import is_tanglish_text

    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    clean_text = text.strip()
    resolved = resolve_edge_voice_id(voice_id)

    raw_lang = (language or "").lower().strip()
    is_tanglish = raw_lang == "tanglish" or (
        is_tanglish_text(clean_text) and (raw_lang in ("", "ta", "tanglish") or resolved.startswith("ta-"))
    )

    # Native script & Tanglish/Hinglish auto-routing for authentic phonetic pronunciation
    if is_tanglish:
        clean_text, _ = normalize_text_for_language(clean_text, "tanglish")
        detected_lang = "ta"
        target_lang = "ta"
    else:
        detected_lang = detect_text_language(clean_text)
        target_lang = raw_lang.split("-")[0] or detected_lang

    voice_lang = resolved.split("-")[0].lower() if "-" in resolved else "en"
    if detected_lang and voice_lang != detected_lang:
        gender = infer_voice_gender(resolved)
        resolved = pick_voice_for_language(detected_lang, gender)
    elif target_lang and target_lang != "en" and voice_lang == "en" and "Multilingual" not in resolved:
        gender = infer_voice_gender(resolved)
        resolved = pick_voice_for_language(target_lang, gender)

    eff_lang = "tanglish" if is_tanglish else (detected_lang or target_lang or voice_lang)
    if not is_tanglish:
        clean_text, _ = normalize_text_for_language(clean_text, eff_lang)

    expr_speed_mult, expr_pitch_st, expr_vol_pct = get_expression_adjustments(expression, style)
    final_speed = max(0.5, min(2.0, speed * expr_speed_mult))
    final_pitch = max(-10.0, min(10.0, pitch_semitones + expr_pitch_st))

    # Protect mora-timed, Indic, and tonal languages from harsh PSOLA prosody distortion
    final_speed, final_pitch, expr_vol_pct = clamp_prosody_for_language(
        eff_lang, final_speed, final_pitch, expr_vol_pct
    )

    rate_str = _format_rate(final_speed)
    pitch_str = _format_pitch(final_pitch)
    volume_str = _format_volume(expr_vol_pct)

    candidates = [resolved]
    if resolved in _SIBLING_FALLBACKS:
        candidates.append(_SIBLING_FALLBACKS[resolved])
    elif resolved.startswith("en-"):
        candidates.append("en-US-GuyNeural")

    last_err: Exception | None = None
    for attempt in range(4):
        voice_try = candidates[0] if attempt < 2 else candidates[-1]
        try:
            audio_data, words = await _stream_edge_once(
                clean_text, voice_try, rate_str, pitch_str, volume_str
            )
            out_mp3.write_bytes(audio_data)
            return {
                "audio_path": str(out_mp3),
                "resolved_voice": voice_try,
                "detected_language": "tanglish" if is_tanglish else (detected_lang or target_lang or voice_lang),
                "expression": expression,
                "engine": "edge-tts",
                "words": words,
            }
        except Exception as exc:
            last_err = exc
            await asyncio.sleep(0.35 * (attempt + 1))

    raise RuntimeError(f"Edge-TTS synthesis failed after retries for '{resolved}': {last_err}") from last_err


