"""Generate Playable Cinema SFX, 8-Mood Studio BGM, and Always-On Self-Tuning Loop Showcase."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from voice_guy.engines.quality_loop import auto_tune_bgm_output, auto_tune_sfx_output

SAMPLES_DIR = Path("/home/antigravity/voice-guy/samples")

SFX_DEMOS: list[tuple[str, str, str, float]] = [
    (
        "sfx_pongal_temple",
        "Pongal Temple Dawn — Conch Shell + Bronze Temple Bell + Boiling Clay Pot + Fireworks",
        "conch horn and bronze temple bell followed by boiling pongal pot then celebration fireworks",
        9.0,
    ),
    (
        "sfx_hollywood_trailer",
        "Hollywood Action Trailer — Tension Riser → Cinematic Anvil Hit → Deep Cinema Braam",
        "tension riser followed by cinematic trailer hit then deep epic braam drone",
        7.5,
    ),
    (
        "sfx_haunted_cave",
        "Atmospheric Horror Foley — Creaking Wooden Door → Cavern Water Drops → Footsteps",
        "wooden door creak in hall followed by cave water drops then footsteps",
        8.0,
    ),
    (
        "sfx_doppler_flyby",
        "High-Speed Doppler Flyby — Physical Pitch-Shifted Jet / Race Car Stereo Pass",
        "high speed speeding race car doppler flyby pass",
        5.0,
    ),
    (
        "sfx_warrior_battle",
        "Epic Battle Scene — Horse Gallop → Katana Sword Unsheathe → Stadium Crowd Cheer",
        "horse gallop followed by sword unsheathe then stadium crowd cheer",
        8.5,
    ),
    (
        "sfx_magic_reveal",
        "Festive / Fantasy Reveal — Wide-Stereo Sparkling Magic Glissando & Chime",
        "bright magic sparkle shimmer festive chime reveal",
        5.5,
    ),
]

BGM_DEMOS: list[tuple[str, str, str, str, float]] = [
    (
        "bgm_carnatic_festive",
        "Carnatic Festive & Pongal Dawn (Shankarabharanam Flute + Tanpura + Mridangam)",
        "carnatic_festive",
        "Pongal Carnatic festive Indian dawn background music",
        16.0,
    ),
    (
        "bgm_tamil_heroic",
        "South Indian Cinema Heroic Mass Score (Cello/Brass Ostinato + Parai/Taiko Drums)",
        "tamil_cinema_heroic",
        "Tamil cinema heroic mass elevation BGM",
        16.0,
    ),
    (
        "bgm_lofi_podcast",
        "Lo-Fi Chill Podcast Groove (Rhodes Maj7 + Sub-Bass + Vocal Pocket Carved)",
        "lofi_podcast",
        "warm lofi chill podcast background music",
        16.0,
    ),
    (
        "bgm_cinematic_epic",
        "Hollywood Cinematic Trailer Underscore (Minor Strings + Taiko Drums)",
        "cinematic_epic",
        "epic cinematic orchestral trailer BGM",
        16.0,
    ),
    (
        "bgm_emotional_piano",
        "Emotional Felt Piano & Strings (Storytelling / Documentary Bed)",
        "emotional_piano",
        "emotional felt piano documentary storytelling BGM",
        16.0,
    ),
    (
        "bgm_suspense_thriller",
        "Dark Suspense & Mystery Thriller (Minor-2nd Tension + Sub Pulse)",
        "suspense_thriller",
        "dark suspense mystery thriller crime podcast BGM",
        16.0,
    ),
]


def run_showcase() -> dict[str, Any]:
    t0 = time.perf_counter()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    sfx_items: list[dict[str, Any]] = []
    bgm_items: list[dict[str, Any]] = []

    print("=== Generating Self-Tuned Cinema SFX Showcase ===", flush=True)
    for slug, title, prompt, dur in SFX_DEMOS:
        out_mp3 = SAMPLES_DIR / f"{slug}.mp3"
        res = auto_tune_sfx_output(
            prompt=prompt,
            duration_seconds=dur,
            prompt_influence=0.6,
            target_lufs=-16.0,
            target_score=90.0,
            max_iterations=3,
            output_format="mp3",
            save_history=False,
            out_path=out_mp3,
        )
        print(
            f"  [SFX] {slug:<22} score={res['quality_score']:>5.1f}/100 ({res['iterations_run']} pass) | "
            f"LUFS={res['qc']['integrated_lufs']:>6.1f} | TP={res['qc']['true_peak_dbtp']:>5.1f} | "
            f"width={res['stereo']['stereo_width_ratio']:.2f} | layers={','.join(res['layers'])}",
            flush=True,
        )
        sfx_items.append(
            {
                "slug": slug,
                "title": title,
                "prompt": prompt,
                "filename": out_mp3.name,
                "duration_sec": res["duration_sec"],
                "layers": res["layers"],
                "quality_score": res["quality_score"],
                "iterations_run": res["iterations_run"],
                "lufs": res["qc"]["integrated_lufs"],
                "true_peak_dbtp": res["qc"]["true_peak_dbtp"],
                "stereo_width": res["stereo"]["stereo_width_ratio"],
                "phase_correlation": res["stereo"]["phase_correlation"],
                "trace": res["tuning_trace"],
            }
        )

    print("\n=== Generating Self-Tuned Studio BGM Showcase ===", flush=True)
    for slug, title, mood, prompt, dur in BGM_DEMOS:
        out_mp3 = SAMPLES_DIR / f"{slug}.mp3"
        res = auto_tune_bgm_output(
            prompt=prompt,
            duration_seconds=dur,
            mood=mood,
            vocal_pocket=True,
            target_lufs=-16.0,
            target_score=90.0,
            max_iterations=3,
            output_format="mp3",
            save_history=False,
            out_path=out_mp3,
        )
        print(
            f"  [BGM] {slug:<22} score={res['quality_score']:>5.1f}/100 ({res['iterations_run']} pass) | "
            f"LUFS={res['qc']['integrated_lufs']:>6.1f} | TP={res['qc']['true_peak_dbtp']:>5.1f} | "
            f"width={res['stereo']['stereo_width_ratio']:.2f} | BPM={res['bpm']}",
            flush=True,
        )
        bgm_items.append(
            {
                "slug": slug,
                "title": title,
                "mood": mood,
                "bpm": res["bpm"],
                "filename": out_mp3.name,
                "duration_sec": res["duration_sec"],
                "quality_score": res["quality_score"],
                "iterations_run": res["iterations_run"],
                "lufs": res["qc"]["integrated_lufs"],
                "true_peak_dbtp": res["qc"]["true_peak_dbtp"],
                "stereo_width": res["stereo"]["stereo_width_ratio"],
                "phase_correlation": res["stereo"]["phase_correlation"],
                "trace": res["tuning_trace"],
            }
        )

    report = {
        "title": "VOICE GUY — Cinema SFX, Studio BGM & Always-On Self-Tuning Loop Showcase",
        "subtitle": "Physical-Modeling 44.1 kHz Stereo SFX + 8-Mood Vocal-Pocket BGM + Autonomous 0–100 Critic & Auto-Optimizer Loop",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "sfx": sfx_items,
        "bgm": bgm_items,
    }
    (SAMPLES_DIR / "sfx_bgm_showcase_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nShowcase complete in {report['elapsed_sec']}s!", flush=True)
    return report


if __name__ == "__main__":
    run_showcase()
