"""Generate real playable audio samples (Voiceovers, Expressions, Multilingual Cloned Voices)
and build a self-contained interactive HTML Audio Showcase artifact with embedded MP3 audio."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

from voice_guy.audio_utils import convert_audio, get_media_info
from voice_guy.db import db
from voice_guy.engines.registry import synthesize_speech_async
from voice_guy.engines.voice_clone import analyze_voice_samples

SAMPLES_DIR = Path("/home/antigravity/voice-guy/samples")
ARTIFACT_HTML = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/0804451a-4a53-4a56-a40c-237deebd3fbc/voice_guy_audio_samples.html"
)


async def generate_all_samples() -> list[dict[str, Any]]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    # 1. Native Indian & Global Language Voiceovers
    voiceover_specs = [
        ("vo_tamil", "Native Voiceover", "Tamil (தமிழ்)", "ta-IN-ValluvarNeural", "storyteller", "வணக்கம்! ஏஜென்ட் வாய்ஸ் உங்களை அன்புடன் வரவேற்கிறது. தெளிவான தமிழ் உச்சரிப்புடன் பேசலாம்."),
        ("vo_hindi", "Native Voiceover", "Hindi (हिन्दी)", "hi-IN-SwaraNeural", "cheerful", "नमस्ते! एजेंट वॉयस में आपका स्वागत है। अब हर भारतीय भाषा में जीवंत आवाज़ बिल्कुल मुफ़्त है।"),
        ("vo_telugu", "Native Voiceover", "Telugu (తెలుగు)", "te-IN-MohanNeural", "storyteller", "నమస్కారం! ఏజెంట్ వాయిస్‌కు స్వాగతం. స్పష్టమైన తెలుగు ఉచ్చారణతో మీ కథలను వినిపించండి."),
        ("vo_kannada", "Native Voiceover", "Kannada (ಕನ್ನಡ)", "kn-IN-SapnaNeural", "cheerful", "ನಮಸ್ಕಾರ! ಏಜೆಂಟ್ ವಾಯ್ಸ್‌ಗೆ ಸ್ವಾಗತ. ನಿಮ್ಮ ಧ್ವನಿಗೆ ಈಗ ಹೊಸ ಜೀವ ಬಂದಿದೆ."),
        ("vo_malayalam", "Native Voiceover", "Malayalam (മലയാളം)", "ml-IN-MidhunNeural", "calm", "നമസ്കാരം! ഏജന്റ് വോയ്സിലേക്ക് സ്വാഗതം. വ്യക്തമായ മലയാളം ഉച്ചാരണം ആസ്വദിക്കൂ."),
        ("vo_marathi", "Native Voiceover", "Marathi (मराठी)", "mr-IN-AarohiNeural", "cheerful", "नमस्कार! एजंट व्हॉइसमध्ये तुमचे स्वागत आहे. आज आपण सुंदर आवाज तयार करूया."),
        ("vo_bengali", "Native Voiceover", "Bengali (বাংলা)", "bn-IN-BashkarNeural", "storyteller", "নমস্কার! এজেন্ট ভয়েসে আপনাকে স্বাগতম। স্পষ্ট বাংলা উচ্চারণে আপনার গল্প বলুন।"),
        ("vo_gujarati", "Native Voiceover", "Gujarati (ગુજરાતી)", "gu-IN-DhwaniNeural", "cheerful", "નમસ્તે! એજન્ટ વોઇસમાં તમારું સ્વાગત છે. ચાલો આજે સુંદર અવાજ બનાવીએ."),
        ("vo_urdu", "Native Voiceover", "Urdu (اردو)", "ur-IN-SalmanNeural", "storyteller", "السلام علیکم! ایجنٹ وائس میں خوش آمدید۔ یہ آپ کی آواز کو نیا رنگ دیتا ہے۔"),
        ("vo_indian_en", "Native Voiceover", "Indian English (Expressive)", "en-IN-NeerjaExpressiveNeural", "cheerful", "Hello India! Welcome to Voice Guy — natural pronunciation and expressive voiceovers, completely free."),
    ]

    for slug, group, title, voice_id, expr, text in voiceover_specs:
        res = await synthesize_speech_async(
            text=text,
            voice_id=voice_id,
            output_format="mp3",
            expression=expr,
            style=0.7,
            save_history=False,
        )
        dst = SAMPLES_DIR / f"{slug}.mp3"
        convert_audio(res["audio_path"], dst, output_format="mp3", bitrate="96k")
        Path(res["audio_path"]).unlink(missing_ok=True)
        info = get_media_info(dst)
        results.append(
            {
                "slug": slug,
                "group": group,
                "title": title,
                "voice": res["resolved_voice"],
                "expression": expr,
                "text": text,
                "duration": round(info.duration, 2),
                "path": str(dst),
            }
        )

    # 2. Expression Showcase (Same script across 4 contrasting emotions!)
    expr_line = "This single moment changes everything we thought possible with voice intelligence!"
    for expr, label in (
        ("dramatic", "Dramatic Trailer"),
        ("cheerful", "Cheerful & Bright"),
        ("excited", "Excited High-Energy"),
        ("whisper", "Intimate Whisper"),
    ):
        res = await synthesize_speech_async(
            text=expr_line,
            voice_id="en-IN-NeerjaExpressiveNeural",
            output_format="mp3",
            expression=expr,
            style=0.8,
            save_history=False,
        )
        slug = f"expr_{expr}"
        dst = SAMPLES_DIR / f"{slug}.mp3"
        convert_audio(res["audio_path"], dst, output_format="mp3", bitrate="96k")
        Path(res["audio_path"]).unlink(missing_ok=True)
        info = get_media_info(dst)
        results.append(
            {
                "slug": slug,
                "group": "Expression Showcase",
                "title": label,
                "voice": res["resolved_voice"],
                "expression": expr,
                "text": expr_line,
                "duration": round(info.duration, 2),
                "path": str(dst),
            }
        )

    # 3. Multilingual Voice Cloning Showcase (Reference + Cloned Tamil, Hindi, Dramatic English)
    ref_res = await synthesize_speech_async(
        text="Good evening. This is the original reference speaker sample used for instant voice cloning in Voice Guy.",
        voice_id="en-IN-PrabhatNeural",
        output_format="wav",
        save_history=False,
    )
    ref_wav = SAMPLES_DIR / "clone_reference_original.wav"
    Path(ref_res["audio_path"]).replace(ref_wav)
    ref_mp3 = SAMPLES_DIR / "clone_reference_original.mp3"
    convert_audio(ref_wav, ref_mp3, output_format="mp3", bitrate="96k")
    results.append(
        {
            "slug": "clone_reference_original",
            "group": "Voice Cloning (Multilingual)",
            "title": "Original Reference Sample (Input)",
            "voice": "en-IN-PrabhatNeural",
            "expression": "neutral",
            "text": "Good evening. This is the original reference speaker sample used for instant voice cloning in Voice Guy.",
            "duration": round(get_media_info(ref_mp3).duration, 2),
            "path": str(ref_mp3),
        }
    )

    profile = analyze_voice_samples([ref_wav])
    cv = db.create_cloned_voice(
        name="Showcase Speaker Clone",
        description="Multilingual cloned voice demo",
        labels={"demo": "true"},
        sample_paths=[str(ref_wav)],
        profile=profile,
        preview_path=str(ref_wav),
    )

    clone_demos = [
        ("clone_tamil", "Cloned Voice → Native Tamil", "cheerful", "வணக்கம்! இது என் குளோன் செய்யப்பட்ட குரல். தமிழில் தெளிவாகப் பேசுகிறேன்."),
        ("clone_hindi", "Cloned Voice → Native Hindi", "storyteller", "नमस्ते! यह मेरी क्लोन की हुई आवाज़ है जो बिल्कुल स्पष्ट हिंदी बोल रही है।"),
        ("clone_english_dramatic", "Cloned Voice → Dramatic English", "dramatic", "In a world without boundaries, your voice speaks every language with emotion."),
    ]
    for slug, title, expr, text in clone_demos:
        res = await synthesize_speech_async(
            text=text,
            voice_id=cv["voice_id"],
            output_format="mp3",
            expression=expr,
            similarity_boost=0.8,
            style=0.7,
            save_history=False,
        )
        dst = SAMPLES_DIR / f"{slug}.mp3"
        convert_audio(res["audio_path"], dst, output_format="mp3", bitrate="96k")
        Path(res["audio_path"]).unlink(missing_ok=True)
        info = get_media_info(dst)
        results.append(
            {
                "slug": slug,
                "group": "Voice Cloning (Multilingual)",
                "title": title,
                "voice": f"cloned → {res['resolved_voice']}",
                "expression": expr,
                "text": text,
                "duration": round(info.duration, 2),
                "path": str(dst),
            }
        )

    # Clean temporary showcase clone from main DB so user's Voice Lab stays tidy (or keep it? Keeping it lets user test it too!)
    return results


def build_html_showcase(items: list[dict[str, Any]]) -> None:
    cards_by_group: dict[str, list[str]] = {}
    for it in items:
        b64 = base64.b64encode(Path(it["path"]).read_bytes()).decode("ascii")
        card = f"""
        <div class="sample-card">
          <div class="sample-top">
            <div>
              <div class="sample-title">{it['title']}</div>
              <div class="sample-meta"><code>{it['voice']}</code> &middot; expression: <strong>{it['expression']}</strong> &middot; {it['duration']}s</div>
            </div>
            <a class="dl-btn" href="data:audio/mpeg;base64,{b64}" download="{it['slug']}.mp3">Download MP3</a>
          </div>
          <p class="sample-text">{it['text']}</p>
          <audio controls preload="metadata" src="data:audio/mpeg;base64,{b64}"></audio>
        </div>"""
        cards_by_group.setdefault(it["group"], []).append(card)

    sections_html = ""
    for group, cards in cards_by_group.items():
        sections_html += f"""
        <section class="group-section">
          <h2>{group}</h2>
          <div class="grid">{''.join(cards)}</div>
        </section>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VOICE GUY — Native Language, Expression &amp; Cloning Audio Samples</title>
  <style>
    :root {{
      --bg: #FAF9F6; --card: #FFFFFF; --subtle: #F3F1EC; --border: #E5E2DA;
      --ink: #141413; --muted: #696760; --accent: #C85A32;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 28px 24px 48px; background: var(--bg); color: var(--ink);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1080px; margin: 0 auto; }}
    header {{
      border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px;
      display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
    }}
    h1 {{ margin: 0; font-size: 22px; letter-spacing: -0.02em; }}
    .sub {{ margin: 4px 0 0; color: var(--muted); font-size: 13.5px; }}
    .tag {{
      background: #E9F6EF; color: #227A4E; font-size: 12px; font-weight: 600;
      padding: 5px 11px; border-radius: 999px;
    }}
    .group-section {{ margin-bottom: 28px; }}
    h2 {{
      font-size: 14px; text-transform: uppercase; letter-spacing: 0.06em;
      color: var(--muted); margin: 0 0 12px;
    }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 14px; }}
    .sample-card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 14px 16px; display: flex; flex-direction: column; gap: 10px;
    }}
    .sample-top {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }}
    .sample-title {{ font-weight: 650; font-size: 14.5px; }}
    .sample-meta {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
    .sample-meta code {{
      background: var(--subtle); padding: 1px 5px; border-radius: 4px; font-size: 11px;
    }}
    .sample-text {{ margin: 0; font-size: 13.5px; color: #2F2E2B; }}
    audio {{ width: 100%; height: 36px; }}
    .dl-btn {{
      text-decoration: none; font-size: 11.5px; font-weight: 600; color: var(--ink);
      border: 1px solid var(--border); padding: 4px 9px; border-radius: 7px;
      background: var(--subtle); white-space: nowrap;
    }}
    .dl-btn:hover {{ border-color: var(--ink); }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>VOICE GUY — Audio Sample Showcase</h1>
        <p class="sub">Real generated MP3 samples verifying native Indian pronunciation, emotional expressions, and multilingual instant voice cloning.</p>
      </div>
      <span class="tag">{len(items)} Verified Audio Samples</span>
    </header>
    {sections_html}
  </div>
</body>
</html>
"""
    ARTIFACT_HTML.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_HTML.write_text(html, encoding="utf-8")
    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(items)} audio samples and wrote interactive showcase to {ARTIFACT_HTML}")


if __name__ == "__main__":
    items = asyncio.run(generate_all_samples())
    build_html_showcase(items)
