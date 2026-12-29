"""Sound Effects Generator (Text-to-SFX) for VOICE GUY.

Tier 1 (Optional Neural): HuggingFace AudioLDM2 when `diffusers` + `torch` are installed.
Tier 2 (Built-in Instant CPU DSP): Prompt-guided multi-layer acoustic & spectral synthesis
producing 44.1 kHz stereo sound effects across weather, nature, impacts, sci-fi, transitions,
UI chimes, alarms, cinematic braams, machinery, and ambient textures.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sps
import soundfile as sf

from voice_guy.config import detect_hardware

SR = 44100


def is_neural_sfx_installed() -> bool:
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def _seed_from_prompt(prompt: str) -> np.random.Generator:
    digest = hashlib.sha256(prompt.lower().strip().encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big") % (2**32 - 1)
    return np.random.default_rng(seed)


def _butter_filter(x: np.ndarray, cutoff: float | tuple[float, float], btype: str, order: int = 4) -> np.ndarray:
    nyq = SR * 0.5
    if isinstance(cutoff, tuple):
        wn = (max(20.0, cutoff[0]) / nyq, min(nyq * 0.96, cutoff[1]) / nyq)
        if wn[0] >= wn[1]:
            wn = (wn[0] * 0.5, min(0.95, wn[0] * 1.5))
    else:
        wn = max(20.0, min(nyq * 0.96, cutoff)) / nyq
    sos = sps.butter(order, wn, btype=btype, output="sos")
    return sps.sosfilt(sos, x).astype(np.float32)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float32)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    spec = np.fft.rfft(white)
    scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    peak = float(np.max(np.abs(out))) + 1e-8
    return out / peak


def _stereo_reverb(
    stereo: np.ndarray,
    wet: float = 0.28,
    decay: float = 0.45,
    space: str = "hall",
) -> np.ndarray:
    """Multi-tap early reflections + damped stereo diffusion reverberator for realistic acoustic depth."""
    space_profiles = {
        "close": ([0.011, 0.019, 0.031, 0.047], [0.013, 0.023, 0.037, 0.053], 0.52, 6200.0),
        "hall": ([0.019, 0.033, 0.053, 0.083, 0.127, 0.181], [0.023, 0.037, 0.059, 0.089, 0.137, 0.193], 0.68, 4800.0),
        "cave": ([0.029, 0.059, 0.097, 0.149, 0.223, 0.317], [0.031, 0.067, 0.107, 0.163, 0.239, 0.337], 0.76, 3400.0),
        "outdoor": ([0.041, 0.089, 0.157, 0.241], [0.047, 0.097, 0.173, 0.257], 0.58, 3800.0),
    }
    dl_s, dr_s, damp_step, lp_hz = space_profiles.get(space, space_profiles["hall"])
    n = stereo.shape[0]
    wet_buf = np.zeros_like(stereo)
    cur = decay
    for idx, (tl, tr) in enumerate(zip(dl_s, dr_s)):
        d_l = int(tl * SR)
        d_r = int(tr * SR)
        # Cross-feed slight opposite channel on later taps for natural wide stereo diffusion
        cross = 0.28 if idx >= 2 else 0.10
        if d_l < n:
            wet_buf[d_l:, 0] += (stereo[:-d_l, 0] * (1.0 - cross) + stereo[:-d_l, 1] * cross) * cur
        if d_r < n:
            wet_buf[d_r:, 1] += (stereo[:-d_r, 1] * (1.0 - cross) + stereo[:-d_r, 0] * cross) * cur
        cur *= damp_step

    # Natural air absorption on reverb tail (real spaces damp highs faster than lows)
    wet_buf[:, 0] = _butter_filter(wet_buf[:, 0], lp_hz, "lowpass", 2)
    wet_buf[:, 1] = _butter_filter(wet_buf[:, 1], lp_hz, "lowpass", 2)
    return stereo + wet_buf * wet


def _layer_rain(n: int, rng: np.random.Generator) -> np.ndarray:
    l = _butter_filter(_pink_noise(n, rng), (400.0, 9500.0), "bandpass", 3) * 0.45
    r = _butter_filter(_pink_noise(n, rng), (450.0, 9800.0), "bandpass", 3) * 0.45
    # Individual droplet impulses
    num_drops = max(30, int((n / SR) * 65))
    for _ in range(num_drops):
        pos = int(rng.integers(0, max(1, n - 400)))
        dur = int(rng.integers(90, 320))
        t = np.arange(dur, dtype=np.float32) / SR
        freq = float(rng.uniform(1800, 6200))
        drop = np.sin(2 * np.pi * freq * t) * np.exp(-t * rng.uniform(35, 90)) * rng.uniform(0.08, 0.25)
        pan = float(rng.uniform(0.15, 0.85))
        end = min(n, pos + dur)
        l[pos:end] += drop[: end - pos] * (1.0 - pan)
        r[pos:end] += drop[: end - pos] * pan
    return np.stack([l, r], axis=1)


def _layer_thunder(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    attack_pos = min(n - 1, int(0.08 * SR))
    env = np.exp(-np.maximum(0.0, t - 0.08) * (1.6 / max(0.8, n / SR / 3.0)))
    env[:attack_pos] = np.linspace(0.0, 1.0, attack_pos, dtype=np.float32) ** 2
    # Sharp lightning crack + rolling sub-bass rumble
    crack_env = np.exp(-np.maximum(0.0, t - 0.08) * 14.0)
    crack_env[:attack_pos] = 0.0
    l_noise = _pink_noise(n, rng)
    r_noise = _pink_noise(n, rng)
    mod = 0.65 + 0.35 * np.sin(2 * np.pi * 2.1 * t + 0.5) * np.sin(2 * np.pi * 0.7 * t)
    rumble_l = _butter_filter(l_noise, 190.0, "lowpass", 4) * env * mod * 1.4
    rumble_r = _butter_filter(r_noise, 185.0, "lowpass", 4) * env * mod * 1.4
    crack_l = _butter_filter(rng.standard_normal(n).astype(np.float32), (600.0, 5500.0), "bandpass", 2) * crack_env * 0.85
    crack_r = _butter_filter(rng.standard_normal(n).astype(np.float32), (650.0, 5200.0), "bandpass", 2) * crack_env * 0.85
    return _stereo_reverb(np.stack([rumble_l + crack_l, rumble_r + crack_r], axis=1), wet=0.45)


def _layer_wind(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    l = _pink_noise(n, rng)
    r = _pink_noise(n, rng)
    # Time-varying howling filter approximated by mixing two LFO-panned bands
    low_band = np.stack([_butter_filter(l, (120.0, 480.0), "bandpass", 3), _butter_filter(r, (130.0, 510.0), "bandpass", 3)], axis=1)
    mid_band = np.stack([_butter_filter(l, (450.0, 1450.0), "bandpass", 4), _butter_filter(r, (480.0, 1500.0), "bandpass", 4)], axis=1)
    gust1 = (0.45 + 0.55 * np.sin(2 * np.pi * 0.28 * t + 0.3) ** 2)[:, None]
    gust2 = (0.3 + 0.7 * np.sin(2 * np.pi * 0.19 * t + 1.4) ** 2)[:, None]
    return low_band * gust1 * 0.9 + mid_band * gust2 * 0.55


def _layer_ocean(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    swell = (0.25 + 0.75 * (0.5 - 0.5 * np.cos(2 * np.pi * (0.18 + 0.04) * t))) ** 1.7
    foam_env = np.roll(swell, int(0.35 * SR))
    l = _butter_filter(_pink_noise(n, rng), 650.0, "lowpass", 3) * swell + _butter_filter(_pink_noise(n, rng), (900.0, 6500.0), "bandpass", 2) * foam_env * 0.35
    r = _butter_filter(_pink_noise(n, rng), 680.0, "lowpass", 3) * swell + _butter_filter(_pink_noise(n, rng), (950.0, 6800.0), "bandpass", 2) * foam_env * 0.35
    return np.stack([l, r], axis=1)


def _layer_fire(n: int, rng: np.random.Generator) -> np.ndarray:
    l = _butter_filter(_pink_noise(n, rng), 260.0, "lowpass", 3) * 0.45
    r = _butter_filter(_pink_noise(n, rng), 280.0, "lowpass", 3) * 0.45
    num_pops = max(25, int((n / SR) * 35))
    for _ in range(num_pops):
        pos = int(rng.integers(0, max(1, n - 250)))
        dur = int(rng.integers(35, 160))
        pop = rng.standard_normal(dur).astype(np.float32) * np.exp(-np.linspace(0, 7, dur))
        pop = _butter_filter(pop, (1400.0, 9000.0), "bandpass", 2) * rng.uniform(0.3, 0.9)
        pan = float(rng.uniform(0.1, 0.9))
        end = min(n, pos + dur)
        l[pos:end] += pop[: end - pos] * (1 - pan)
        r[pos:end] += pop[: end - pos] * pan
    return np.stack([l, r], axis=1)


def _layer_explosion(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    # Pitch-dropping sub punch
    f_sub = 115.0 * np.exp(-t * 6.5) + 26.0
    phase = 2.0 * np.pi * np.cumsum(f_sub) / SR
    sub = np.sin(phase) * np.exp(-t * 2.2) * 1.15
    blast_env = np.exp(-t * (2.6 / max(0.5, n / SR / 2.2)))
    blast_l = _butter_filter(_pink_noise(n, rng), 2800.0, "lowpass", 3) * blast_env
    blast_r = _butter_filter(_pink_noise(n, rng), 2600.0, "lowpass", 3) * blast_env
    # Soft clipping saturation
    out = np.stack([np.tanh((sub + blast_l) * 1.4), np.tanh((sub + blast_r) * 1.4)], axis=1)
    return _stereo_reverb(out, wet=0.38)


def _layer_whoosh(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    dur = max(0.2, n / SR)
    u = t / dur
    env = np.maximum(0.0, np.sin(np.pi * u)) ** 1.8
    pan_l = np.cos(0.5 * np.pi * u)
    pan_r = np.sin(0.5 * np.pi * u)
    # Sweeping bandpass built via phase-modulated resonant bank
    noise = _pink_noise(n, rng)
    low = _butter_filter(noise, (160.0, 650.0), "bandpass", 3)
    mid = _butter_filter(noise, (650.0, 2400.0), "bandpass", 3)
    high = _butter_filter(noise, (2200.0, 6500.0), "bandpass", 3)
    w_low = np.exp(-((u - 0.30) ** 2) / 0.06)
    w_mid = np.exp(-((u - 0.50) ** 2) / 0.04)
    w_high = np.exp(-((u - 0.62) ** 2) / 0.03)
    body = (low * w_low + mid * w_mid * 1.2 + high * w_high * 0.9) * env
    return np.stack([body * pan_l, body * pan_r], axis=1)


def _layer_laser(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    dur = max(0.15, n / SR)
    freq = 2800.0 * np.exp(-t * (6.5 / min(dur, 1.2))) + 110.0
    fm = 120.0 * np.sin(2 * np.pi * 42.0 * t)
    phase = 2 * np.pi * np.cumsum(freq + fm) / SR
    env = np.exp(-t * (3.8 / min(dur, 1.5)))
    sig = (np.sin(phase) * 0.7 + np.sin(phase * 2.01) * 0.3) * env
    sig = np.tanh(sig * 1.6)
    stereo = np.stack([sig, np.roll(sig, 18)], axis=1)
    return _stereo_reverb(stereo, wet=0.24)


def _layer_riser(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    u = t / max(0.2, n / SR)
    freq = 65.0 * (2.0 ** (u * 4.2))
    phase1 = 2 * np.pi * np.cumsum(freq) / SR
    phase2 = 2 * np.pi * np.cumsum(freq * 1.008) / SR
    tonal = (np.sin(phase1) + 0.5 * np.sin(phase2) + 0.25 * np.sin(phase1 * 2.0)) * (u**1.6)
    air = _butter_filter(_pink_noise(n, rng), (900.0, 9000.0), "bandpass", 2) * (u**2.4) * 0.65
    # Crisp release tail at end
    tail = np.ones(n, dtype=np.float32)
    cut = max(1, int(n * 0.94))
    tail[cut:] = np.linspace(1.0, 0.0, n - cut, dtype=np.float32)
    l = (tonal * 0.55 + air) * tail
    r = (np.roll(tonal, 24) * 0.55 + _butter_filter(_pink_noise(n, rng), (950.0, 9200.0), "bandpass", 2) * (u**2.4) * 0.65) * tail
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.32)


def _layer_chime_ui(n: int, rng: np.random.Generator, is_click: bool = False) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    if is_click:
        env = np.exp(-t * 95.0)
        sig = (np.sin(2 * np.pi * 1650 * t) * 0.6 + np.sin(2 * np.pi * 3420 * t) * 0.4) * env
        return np.stack([sig, sig], axis=1)
    # Pleasant harmonic major-9th notification chime
    notes = [523.25, 659.25, 783.99, 1046.5]
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    for idx, f in enumerate(notes):
        onset = int(idx * 0.065 * SR)
        if onset >= n:
            break
        tl = np.arange(n - onset, dtype=np.float32) / SR
        env = np.exp(-tl * 2.8) * (1.0 - np.exp(-tl * 180.0))
        tone = (np.sin(2 * np.pi * f * tl) + 0.35 * np.sin(2 * np.pi * f * 2.0 * tl) * np.exp(-tl * 5.0)) * env * 0.35
        pan = 0.3 + 0.14 * idx
        l[onset:] += tone * (1.0 - pan * 0.5)
        r[onset:] += tone * (0.5 + pan * 0.5)
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.35)


def _layer_alarm(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    f = 680.0 + 340.0 * np.sin(2 * np.pi * 1.8 * t)
    phase = 2 * np.pi * np.cumsum(f) / SR
    sig = np.tanh((np.sin(phase) + 0.4 * np.sin(phase * 3.0)) * 1.4) * 0.65
    return _stereo_reverb(np.stack([sig, sig], axis=1), wet=0.2)


def _layer_braam_drone(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    dur = max(0.5, n / SR)
    attack = np.minimum(1.0, t / min(0.25, dur * 0.2))
    decay = np.exp(-np.maximum(0.0, t - 0.2) * (1.1 / max(0.8, dur / 2.5)))
    env = attack * decay
    base_f = 55.0
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    for detune, amp, pan in ((-0.4, 0.5, 0.3), (0.0, 0.65, 0.5), (0.45, 0.5, 0.7), (55.0, 0.35, 0.4), (110.2, 0.25, 0.6)):
        f = base_f + detune
        wave = sps.sawtooth(2 * np.pi * f * t) * amp
        l += wave * (1.0 - pan)
        r += wave * pan
    l = _butter_filter(l, 900.0, "lowpass", 3) * env
    r = _butter_filter(r, 950.0, "lowpass", 3) * env
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.45)


def _layer_footsteps(n: int, rng: np.random.Generator) -> np.ndarray:
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    step_interval = int(0.48 * SR)
    pos = int(0.08 * SR)
    side = 0
    while pos < n - 1000:
        dur = min(int(0.18 * SR), n - pos)
        t = np.arange(dur, dtype=np.float32) / SR
        thud = np.sin(2 * np.pi * (85.0 * np.exp(-t * 25.0) + 42.0) * t) * np.exp(-t * 24.0) * 0.7
        grit = _butter_filter(rng.standard_normal(dur).astype(np.float32), (800.0, 4200.0), "bandpass", 2) * np.exp(-t * 32.0) * 0.45
        step = thud + grit
        pan = 0.38 if side % 2 == 0 else 0.62
        l[pos : pos + dur] += step * (1 - pan)
        r[pos : pos + dur] += step * pan
        pos += int(step_interval * rng.uniform(0.92, 1.08))
        side += 1
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.22)


def _layer_glass_metal(n: int, rng: np.random.Generator, metallic: bool = False) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    num_modes = 14 if metallic else 22
    for i in range(num_modes):
        onset = 0 if metallic else int(rng.uniform(0.0, min(0.28, (n / SR) * 0.35)) * SR)
        if onset >= n:
            continue
        tl = np.arange(n - onset, dtype=np.float32) / SR
        freq = float(rng.uniform(420, 4600) if metallic else rng.uniform(2200, 9800))
        damp = float(rng.uniform(2.5, 9.0) if metallic else rng.uniform(9.0, 32.0))
        mode = np.sin(2 * np.pi * freq * tl) * np.exp(-tl * damp) * rng.uniform(0.08, 0.25)
        pan = float(rng.uniform(0.15, 0.85))
        l[onset:] += mode * (1 - pan)
        r[onset:] += mode * pan
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.35)


def _layer_birds(n: int, rng: np.random.Generator) -> np.ndarray:
    l = _butter_filter(_pink_noise(n, rng), (250.0, 1800.0), "bandpass", 2) * 0.08
    r = _butter_filter(_pink_noise(n, rng), (250.0, 1800.0), "bandpass", 2) * 0.08
    num_chirps = max(4, int((n / SR) * 3.5))
    for _ in range(num_chirps):
        pos = int(rng.integers(0, max(1, n - int(0.35 * SR))))
        dur = int(rng.uniform(0.09, 0.24) * SR)
        t = np.arange(dur, dtype=np.float32) / SR
        f0 = float(rng.uniform(2400, 5200))
        sweep = f0 + rng.uniform(-700, 1400) * np.sin(np.pi * t / (dur / SR))
        chirp = np.sin(2 * np.pi * np.cumsum(sweep) / SR) * (np.maximum(0.0, np.sin(np.pi * t / (dur / SR))) ** 1.5) * 0.28
        pan = float(rng.uniform(0.1, 0.9))
        end = min(n, pos + dur)
        l[pos:end] += chirp[: end - pos] * (1 - pan)
        r[pos:end] += chirp[: end - pos] * pan
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.3)


def _layer_generic_texture(prompt: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Rich fallback soundscape synthesized deterministically from any arbitrary prompt."""
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    u = t / max(0.2, n / SR)
    base_f = float(rng.uniform(90.0, 420.0))
    env = np.maximum(0.0, np.sin(np.pi * np.minimum(1.0, u))) ** 0.8
    tone = (
        np.sin(2 * np.pi * base_f * t) * 0.45
        + np.sin(2 * np.pi * base_f * 1.498 * t) * 0.28
        + np.sin(2 * np.pi * base_f * 2.01 * t) * 0.18
    ) * env
    tex_l = _butter_filter(_pink_noise(n, rng), (base_f * 1.2, min(8500.0, base_f * 14.0)), "bandpass", 3) * env * 0.45
    tex_r = _butter_filter(_pink_noise(n, rng), (base_f * 1.3, min(8500.0, base_f * 14.5)), "bandpass", 3) * env * 0.45
    return _stereo_reverb(np.stack([tone * 0.5 + tex_l, np.roll(tone, 32) * 0.5 + tex_r], axis=1), wet=0.35)


def _layer_heartbeat(n: int, rng: np.random.Generator) -> np.ndarray:
    sig = np.zeros(n, dtype=np.float32)
    beat_int = int(0.88 * SR)
    pos = int(0.08 * SR)
    while pos < n - int(0.25 * SR):
        for offset_s, freq, amp in ((0.0, 62.0, 0.9), (0.19, 52.0, 0.65)):
            p0 = pos + int(offset_s * SR)
            dur = min(int(0.16 * SR), n - p0)
            if dur <= 10:
                continue
            t = np.arange(dur, dtype=np.float32) / SR
            pulse = np.sin(2 * np.pi * (freq * np.exp(-t * 8.0) + 28.0) * t) * np.exp(-t * 19.0) * amp
            sig[p0 : p0 + dur] += pulse
        pos += beat_int
    return np.stack([sig, sig], axis=1)


def _layer_keyboard(n: int, rng: np.random.Generator) -> np.ndarray:
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    pos = int(0.04 * SR)
    while pos < n - 600:
        dur = min(int(0.035 * SR), n - pos)
        t = np.arange(dur, dtype=np.float32) / SR
        click = _butter_filter(rng.standard_normal(dur).astype(np.float32), (1600.0, 7200.0), "bandpass", 2) * np.exp(-t * 130.0)
        thock = np.sin(2 * np.pi * rng.uniform(220, 380) * t) * np.exp(-t * 90.0) * 0.45
        key = (click * 0.9 + thock) * rng.uniform(0.6, 1.0)
        pan = float(rng.uniform(0.25, 0.75))
        l[pos : pos + dur] += key * (1 - pan)
        r[pos : pos + dur] += key * pan
        pos += int(rng.uniform(0.075, 0.19) * SR)
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.14)


def _layer_door_knock(n: int, rng: np.random.Generator) -> np.ndarray:
    sig = np.zeros(n, dtype=np.float32)
    for idx, t0 in enumerate((0.12, 0.38, 0.64)):
        pos = int(t0 * SR)
        if pos >= n - 500:
            break
        dur = min(int(0.20 * SR), n - pos)
        t = np.arange(dur, dtype=np.float32) / SR
        wood = (
            np.sin(2 * np.pi * 165.0 * t) * 0.65
            + np.sin(2 * np.pi * 310.0 * t) * 0.35
            + np.sin(2 * np.pi * 620.0 * t) * 0.2
        ) * np.exp(-t * 28.0)
        tap = _butter_filter(rng.standard_normal(dur).astype(np.float32), (400.0, 2600.0), "bandpass", 2) * np.exp(-t * 45.0) * 0.4
        sig[pos : pos + dur] += (wood + tap) * (1.0 - 0.08 * idx)
    return _stereo_reverb(np.stack([sig, np.roll(sig, 14)], axis=1), wet=0.28)


def _layer_engine(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    u = t / max(0.3, n / SR)
    rpm_f = 42.0 + 48.0 * np.sin(np.pi * u) ** 1.4
    ph = 2 * np.pi * np.cumsum(rpm_f) / SR
    raw = (
        sps.sawtooth(ph) * 0.5
        + np.sin(ph * 2.0) * 0.4
        + np.sin(ph * 3.0) * 0.25
        + _butter_filter(_pink_noise(n, rng), (80.0, 750.0), "bandpass", 2) * 0.35
    )
    body = _butter_filter(np.tanh(raw * 1.3), 1100.0, "lowpass", 3)
    return np.stack([body, np.roll(body, 22)], axis=1)


def _layer_sonar_radar(n: int, rng: np.random.Generator) -> np.ndarray:
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    interval = int(1.65 * SR)
    pos = int(0.08 * SR)
    while pos < n - int(0.2 * SR):
        dur = min(int(1.2 * SR), n - pos)
        t = np.arange(dur, dtype=np.float32) / SR
        ping = (np.sin(2 * np.pi * 1320.0 * t) + 0.25 * np.sin(2 * np.pi * 2640.0 * t)) * np.exp(-t * 3.8) * 0.75
        l[pos : pos + dur] += ping
        r[pos : pos + dur] += np.roll(ping, 26)
        pos += interval
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.52)


def _layer_electric_glitch(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    hum = (np.sin(2 * np.pi * 120.0 * t) + 0.5 * np.sin(2 * np.pi * 240.0 * t)) * 0.18
    l = hum.copy()
    r = hum.copy()
    bursts = max(8, int((n / SR) * 10))
    for _ in range(bursts):
        pos = int(rng.integers(0, max(1, n - 2400)))
        dur = int(rng.integers(400, 2200))
        arc = _butter_filter(rng.standard_normal(dur).astype(np.float32), (1800.0, 9500.0), "bandpass", 2)
        arc = np.round(arc * 6.0) / 6.0 * np.exp(-np.linspace(0, 5, dur)) * 0.8
        pan = float(rng.uniform(0.1, 0.9))
        end = min(n, pos + dur)
        l[pos:end] += arc[: end - pos] * (1 - pan)
        r[pos:end] += arc[: end - pos] * pan
    return np.stack([l, r], axis=1)


def _layer_clock(n: int, rng: np.random.Generator) -> np.ndarray:
    sig = np.zeros(n, dtype=np.float32)
    step = int(0.5 * SR)
    pos = int(0.05 * SR)
    idx = 0
    while pos < n - 600:
        dur = min(int(0.04 * SR), n - pos)
        t = np.arange(dur, dtype=np.float32) / SR
        f = 2400.0 if idx % 2 == 0 else 1950.0
        tick = np.sin(2 * np.pi * f * t) * np.exp(-t * 140.0) * 0.85
        sig[pos : pos + dur] += tick
        pos += step
        idx += 1
    return _stereo_reverb(np.stack([sig, sig], axis=1), wet=0.18)


def _layer_crickets(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    carrier_l = np.sin(2 * np.pi * 4350.0 * t)
    carrier_r = np.sin(2 * np.pi * 4480.0 * t)
    chirp_env = (np.sin(2 * np.pi * 38.0 * t) > 0).astype(np.float32) * (np.sin(2 * np.pi * 2.1 * t) > 0.25).astype(np.float32)
    chirp_env2 = (np.sin(2 * np.pi * 36.0 * t + 0.8) > 0).astype(np.float32) * (np.sin(2 * np.pi * 1.8 * t + 1.1) > 0.3).astype(np.float32)
    bed = _butter_filter(_pink_noise(n, rng), 500.0, "lowpass", 2) * 0.12
    return np.stack([carrier_l * chirp_env * 0.35 + bed, carrier_r * chirp_env2 * 0.35 + bed], axis=1)


def _layer_applause(n: int, rng: np.random.Generator) -> np.ndarray:
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    claps = max(90, int((n / SR) * 95))
    for _ in range(claps):
        pos = int(rng.integers(0, max(1, n - 1800)))
        dur = int(rng.integers(450, 1500))
        t = np.arange(dur, dtype=np.float32) / SR
        clap = _butter_filter(rng.standard_normal(dur).astype(np.float32), (900.0, 4600.0), "bandpass", 2) * np.exp(-t * 48.0) * rng.uniform(0.15, 0.45)
        pan = float(rng.uniform(0.05, 0.95))
        end = min(n, pos + dur)
        l[pos:end] += clap[: end - pos] * (1 - pan)
        r[pos:end] += clap[: end - pos] * pan
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.35)


def _layer_phone_ring(n: int, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    cadence = ((t % 2.4) < 1.0).astype(np.float32)
    ring = (np.sin(2 * np.pi * 440.0 * t) + np.sin(2 * np.pi * 480.0 * t)) * (0.5 + 0.5 * np.sin(2 * np.pi * 20.0 * t)) * cadence * 0.45
    return _stereo_reverb(np.stack([ring, ring], axis=1), wet=0.18, space="close")


def _layer_temple_bell(n: int, rng: np.random.Generator) -> np.ndarray:
    """Physical modal bronze temple bell / gong with authentic inharmonic partials & stereo shimmer."""
    dur_total = n / SR
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    # Real bronze bell partial ratios (hum, prime, tierce, quint, nominal, superquint)
    partials = [
        (0.50, 0.40, 0.55),
        (1.00, 0.72, 0.85),
        (1.19, 0.48, 1.15),
        (1.50, 0.36, 1.55),
        (2.00, 0.55, 1.90),
        (2.756, 0.28, 2.75),
        (4.07, 0.16, 4.10),
        (5.404, 0.09, 5.60),
    ]
    strike_times = [0.05] if dur_total < 4.5 else [0.05, dur_total * 0.48]
    base_f = float(rng.choice([293.66, 329.63, 392.00]))
    for st_idx, st_s in enumerate(strike_times):
        onset = int(st_s * SR)
        if onset >= n - 500:
            break
        tl = np.arange(n - onset, dtype=np.float32) / SR
        # Metallic mallet strike transient
        strike_n = min(len(tl), int(0.035 * SR))
        strike = _butter_filter(rng.standard_normal(strike_n).astype(np.float32), (1800.0, 8800.0), "bandpass", 2)
        strike *= np.exp(-np.arange(strike_n, dtype=np.float32) / SR * 125.0) * 0.55
        l[onset : onset + strike_n] += strike * 0.9
        r[onset : onset + strike_n] += strike * 1.0
        for ratio, amp, damp in partials:
            f = base_f * ratio
            if f >= SR * 0.45:
                continue
            # Slight stereo beating pair (1.1 Hz) creates living bronze shimmer
            env = (1.0 - np.exp(-tl * 260.0)) * np.exp(-tl * damp)
            wave_l = np.sin(2 * np.pi * f * tl) * env * amp * 0.32
            wave_r = np.sin(2 * np.pi * (f + 1.15) * tl + 0.35) * env * amp * 0.32
            l[onset:] += wave_l
            r[onset:] += wave_r
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.48, decay=0.62, space="hall")


def _layer_door_creak(n: int, rng: np.random.Generator) -> np.ndarray:
    """Stick-slip wooden hinge friction physical model + resonant wood cavity + iron latch click."""
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    dur = max(0.3, n / SR)
    u = t / dur
    # Stick-slip impulse rate slows & speeds organically as the heavy door swings
    slip_rate = 38.0 + 54.0 * (np.maximum(0.0, np.sin(np.pi * u)) ** 1.3) + 14.0 * np.sin(2 * np.pi * 2.7 * t)
    phase = np.cumsum(slip_rate / SR)
    pulses = ((phase % 1.0) < 0.08).astype(np.float32) * (0.6 + 0.4 * rng.uniform(0.5, 1.0, n).astype(np.float32))
    env = np.maximum(0.0, np.sin(np.pi * np.minimum(1.0, u))) ** 0.7
    # Resonant wooden door cavity formants
    c1 = _butter_filter(pulses, (260.0, 420.0), "bandpass", 3) * 0.9
    c2 = _butter_filter(pulses, (620.0, 980.0), "bandpass", 3) * 1.1
    c3 = _butter_filter(pulses, (1350.0, 2100.0), "bandpass", 3) * 0.65
    creak = (c1 + c2 + c3) * env
    # Subtle metallic latch click near end
    latch_pos = int(n * 0.84)
    latch_len = min(int(0.06 * SR), n - latch_pos)
    if latch_len > 64:
        tl = np.arange(latch_len, dtype=np.float32) / SR
        latch = (np.sin(2 * np.pi * 2350 * tl) * 0.5 + _butter_filter(rng.standard_normal(latch_len).astype(np.float32), (1800, 7500), "bandpass", 2) * 0.6) * np.exp(-tl * 85.0)
        creak[latch_pos : latch_pos + latch_len] += latch * 0.55
    pan_l = 0.72 - 0.35 * u
    pan_r = 0.28 + 0.35 * u
    return _stereo_reverb(np.stack([creak * pan_l, creak * pan_r], axis=1), wet=0.34, space="hall")


def _layer_water_drop(n: int, rng: np.random.Generator) -> np.ndarray:
    """Authentic Minnaert bubble rising-pitch chirp droplets in a resonant cavern."""
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    num_drops = max(2, int((n / SR) * 1.35))
    for i in range(num_drops):
        pos = int(((i + 0.12) / num_drops + rng.uniform(-0.04, 0.04)) * n)
        pos = max(int(0.03 * SR), min(n - int(0.15 * SR), pos))
        dlen = min(int(0.095 * SR), n - pos)
        if dlen < 120:
            continue
        t = np.arange(dlen, dtype=np.float32) / SR
        # Rising pitch chirp (real collapsing air bubble resonance)
        f0 = float(rng.uniform(850.0, 1450.0))
        freq = f0 * (1.0 + 3.2 * (t / 0.095) ** 1.3)
        drop = np.sin(2 * np.pi * np.cumsum(freq) / SR) * (1.0 - np.exp(-t * 420.0)) * np.exp(-t * 54.0) * 0.85
        pan = float(rng.uniform(0.22, 0.78))
        l[pos : pos + dlen] += drop * (1.0 - pan)
        r[pos : pos + dlen] += drop * pan
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.58, decay=0.72, space="cave")


def _layer_fireworks(n: int, rng: np.random.Generator) -> np.ndarray:
    """3-stage celebration fireworks: whistling rocket launch -> crisp burst -> sub boom + stereo crackle."""
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    dur_total = n / SR
    num_bursts = max(1, int(round(dur_total / 2.2)))
    for b in range(num_bursts):
        base_pos = int((b / num_bursts) * max(1, n - int(1.4 * SR)))
        pan = float(rng.uniform(0.2, 0.8))
        # Stage 1: Ascending rocket whistle (~0.45s)
        w_len = min(int(0.42 * SR), n - base_pos)
        if w_len > 200:
            tw = np.arange(w_len, dtype=np.float32) / SR
            wf = 1100.0 + 1900.0 * (tw / 0.42) ** 1.2
            whistle = np.sin(2 * np.pi * np.cumsum(wf) / SR) * (tw / 0.42) * np.exp(-np.maximum(0.0, tw - 0.34) * 28.0) * 0.24
            hiss = _butter_filter(rng.standard_normal(w_len).astype(np.float32), (2400.0, 7200.0), "bandpass", 2) * 0.12
            sig_w = whistle + hiss
            l[base_pos : base_pos + w_len] += sig_w * (1.0 - pan)
            r[base_pos : base_pos + w_len] += sig_w * pan
        # Stage 2: Detonation crack + sub-bass boom
        boom_pos = base_pos + int(0.44 * SR)
        boom_len = min(int(1.6 * SR), n - boom_pos)
        if boom_len > 256:
            tb = np.arange(boom_len, dtype=np.float32) / SR
            sub = np.sin(2 * np.pi * np.cumsum(95.0 * np.exp(-tb * 8.0) + 32.0) / SR) * np.exp(-tb * 3.4) * 0.95
            crack = _butter_filter(rng.standard_normal(boom_len).astype(np.float32), (700.0, 6500.0), "bandpass", 2) * np.exp(-tb * 18.0) * 0.85
            burst = np.tanh((sub + crack) * 1.25) * 0.82
            l[boom_pos : boom_pos + boom_len] += burst * (1.0 - pan * 0.5)
            r[boom_pos : boom_pos + boom_len] += burst * (0.5 + pan * 0.5)
            # Stage 3: Cascading high-frequency stereo crackle sparkles
            for _ in range(38):
                sp = boom_pos + int(rng.uniform(0.08, min(1.25, boom_len / SR - 0.05)) * SR)
                sl = min(int(rng.integers(55, 190)), n - sp)
                if sl > 20:
                    spark = _butter_filter(rng.standard_normal(sl).astype(np.float32), (2600.0, 10500.0), "bandpass", 2)
                    spark *= np.exp(-np.linspace(0.0, 7.5, sl)) * rng.uniform(0.25, 0.7)
                    sp_pan = float(rng.uniform(0.08, 0.92))
                    l[sp : sp + sl] += spark * (1.0 - sp_pan)
                    r[sp : sp + sl] += spark * sp_pan
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.38, decay=0.58, space="outdoor")


def _layer_doppler_flyby(n: int, rng: np.random.Generator) -> np.ndarray:
    """True physical Doppler pitch shift + equal-power L->R stereo panning + rushing air wake."""
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    dur = max(0.5, n / SR)
    u = t / dur
    # Object moves past listener at x(t) from -1 to +1 at closest approach y=0.22
    x = (u - 0.5) * 4.5
    y = 0.28
    dist = np.sqrt(x * x + y * y)
    v_radial = (x / dist) * 0.22  # normalized Mach fraction
    doppler = 1.0 / (1.0 + v_radial)
    atten = (y / dist) ** 1.35

    base_f = 128.0 * doppler
    ph = 2 * np.pi * np.cumsum(base_f) / SR
    engine = (
        0.55 * sps.sawtooth(ph)
        + 0.35 * np.sin(ph * 2.0)
        + 0.22 * np.sin(ph * 3.01)
    )
    engine = _butter_filter(engine, 1650.0, "lowpass", 3)
    wind_wake = _butter_filter(_pink_noise(n, rng), (260.0, 3800.0), "bandpass", 2) * 0.75
    body = np.tanh((engine * 0.8 + wind_wake) * atten * 1.35)

    pan_angle = np.clip((u - 0.08) / 0.84, 0.0, 1.0) * (0.5 * np.pi)
    l = body * np.cos(pan_angle)
    r = body * np.sin(pan_angle)
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.24, space="outdoor")


def _layer_horse_gallop(n: int, rng: np.random.Generator) -> np.ndarray:
    """Authentic 4-beat galloping hooves rhythm on dirt/gravel with stereo movement."""
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    cycle_s = 0.56
    beat_offsets = [0.00, 0.11, 0.23, 0.36]
    cycle = 0
    while True:
        t_base = 0.05 + cycle * cycle_s
        if int(t_base * SR) >= n - 800:
            break
        u = min(1.0, t_base / max(0.5, n / SR))
        pan = 0.22 + 0.56 * u
        for b_idx, off in enumerate(beat_offsets):
            pos = int((t_base + off + rng.uniform(-0.008, 0.008)) * SR)
            dlen = min(int(0.085 * SR), n - pos)
            if dlen < 120 or pos < 0:
                continue
            tb = np.arange(dlen, dtype=np.float32) / SR
            hoof = np.sin(2 * np.pi * (140.0 * np.exp(-tb * 28.0) + 58.0) * tb) * np.exp(-tb * 36.0) * 0.72
            dirt = _butter_filter(rng.standard_normal(dlen).astype(np.float32), (900.0, 5200.0), "bandpass", 2) * np.exp(-tb * 48.0) * 0.48
            amp = 1.0 if b_idx == 3 else 0.76
            hit = (hoof + dirt) * amp
            l[pos : pos + dlen] += hit * (1.0 - pan)
            r[pos : pos + dlen] += hit * pan
        cycle += 1
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.22, space="outdoor")


def _layer_cinematic_hit(n: int, rng: np.random.Generator) -> np.ndarray:
    """Hollywood trailer impact: reverse pre-suck -> huge sub drop -> metallic anvil slam -> hall tail."""
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    dur = max(0.6, n / SR)
    hit_s = min(0.28, dur * 0.16)
    hit_i = int(hit_s * SR)

    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    # Reverse pre-whoosh suck into impact
    if hit_i > 128:
        pre_u = np.linspace(0.0, 1.0, hit_i, dtype=np.float32) ** 2.6
        pre = _butter_filter(_pink_noise(hit_i, rng), (400.0, 6200.0), "bandpass", 2) * pre_u * 0.65
        l[:hit_i] += pre * 0.9
        r[:hit_i] += np.roll(pre, 14) * 0.9

    # Massive sub drop + metallic slam at hit_i
    post_n = n - hit_i
    if post_n > 256:
        tp = np.arange(post_n, dtype=np.float32) / SR
        sub_f = 135.0 * np.exp(-tp * 9.5) + 30.0
        sub = np.sin(2 * np.pi * np.cumsum(sub_f) / SR) * np.exp(-tp * 1.9) * 1.25
        slam_l = _butter_filter(rng.standard_normal(post_n).astype(np.float32), (160.0, 4200.0), "bandpass", 2) * np.exp(-tp * 9.5) * 0.9
        slam_r = _butter_filter(rng.standard_normal(post_n).astype(np.float32), (180.0, 4500.0), "bandpass", 2) * np.exp(-tp * 9.5) * 0.9
        metal = (np.sin(2 * np.pi * 640.0 * tp) * 0.35 + np.sin(2 * np.pi * 1510.0 * tp) * 0.25) * np.exp(-tp * 5.2)
        l[hit_i:] += np.tanh((sub + slam_l + metal) * 1.35)
        r[hit_i:] += np.tanh((sub + slam_r + np.roll(metal, 19)) * 1.35)
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.48, decay=0.68, space="hall")


def _layer_magic_shimmer(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sparkling wide-stereo celesta/harp harmonic glissando for magic, reveal, or festive glow."""
    l = np.zeros(n, dtype=np.float32)
    r = np.zeros(n, dtype=np.float32)
    scale = [587.33, 659.25, 739.99, 880.00, 987.77, 1174.66, 1318.51, 1479.98, 1760.00, 2349.32]
    num_sparkles = max(12, int((n / SR) * 11))
    for i in range(num_sparkles):
        onset = int((i / num_sparkles) * max(1, n - int(0.45 * SR)))
        dlen = min(int(0.85 * SR), n - onset)
        if dlen < 120:
            continue
        t = np.arange(dlen, dtype=np.float32) / SR
        f = scale[i % len(scale)] * (1.0 + rng.uniform(-0.003, 0.003))
        bell = (np.sin(2 * np.pi * f * t) * 0.65 + np.sin(2 * np.pi * f * 2.0 * t) * 0.25 + np.sin(2 * np.pi * f * 3.0 * t) * 0.10)
        bell *= (1.0 - np.exp(-t * 220.0)) * np.exp(-t * 4.2) * 0.26
        pan = 0.12 + 0.76 * ((i % 7) / 6.0)
        l[onset : onset + dlen] += bell * (1.0 - pan)
        r[onset : onset + dlen] += bell * pan
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.46, decay=0.62, space="hall")


def _layer_sword_unsheathe(n: int, rng: np.random.Generator) -> np.ndarray:
    """Metallic steel scrape rising across resonant formants into a crystalline blade ring."""
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    dur = max(0.3, n / SR)
    u = t / dur
    scrape_env = (np.maximum(0.0, np.sin(np.pi * np.minimum(1.0, u / 0.65))) ** 1.2) * (u <= 0.65)
    noise = rng.standard_normal(n).astype(np.float32)
    f_scrape = 1400.0 + 3600.0 * np.minimum(1.0, u / 0.65)
    ring_mod = np.sin(2 * np.pi * np.cumsum(f_scrape) / SR)
    scrape = _butter_filter(noise * ring_mod, (1600.0, 8200.0), "bandpass", 3) * scrape_env * 0.85
    # High-Q metallic ring tail
    ring_env = np.exp(-np.maximum(0.0, t - dur * 0.22) * 3.2) * (t >= dur * 0.18)
    ring_l = (np.sin(2 * np.pi * 2480.0 * t) * 0.4 + np.sin(2 * np.pi * 4190.0 * t) * 0.3 + np.sin(2 * np.pi * 6310.0 * t) * 0.18) * ring_env * 0.42
    ring_r = (np.sin(2 * np.pi * 2486.0 * t) * 0.4 + np.sin(2 * np.pi * 4198.0 * t) * 0.3 + np.sin(2 * np.pi * 6322.0 * t) * 0.18) * ring_env * 0.42
    return _stereo_reverb(np.stack([scrape + ring_l, np.roll(scrape, 11) + ring_r], axis=1), wet=0.34, space="hall")


def _layer_bubble_boil(n: int, rng: np.random.Generator) -> np.ndarray:
    """Authentic boiling clay-pot / cauldron simmer + stochastic Minnaert rising bubbles (Pongal pot!)."""
    l = _butter_filter(_pink_noise(n, rng), (110.0, 720.0), "bandpass", 3) * 0.28
    r = _butter_filter(_pink_noise(n, rng), (120.0, 760.0), "bandpass", 3) * 0.28
    num_bubbles = max(18, int((n / SR) * 22))
    for _ in range(num_bubbles):
        pos = int(rng.integers(0, max(1, n - int(0.09 * SR))))
        dlen = int(rng.integers(int(0.025 * SR), int(0.075 * SR)))
        end = min(n, pos + dlen)
        tl = np.arange(end - pos, dtype=np.float32) / SR
        f0 = float(rng.uniform(280.0, 780.0))
        freq = f0 * (1.0 + 2.4 * (tl / max(0.02, (end - pos) / SR)))
        bub = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-tl * 42.0) * rng.uniform(0.18, 0.45)
        pan = float(rng.uniform(0.25, 0.75))
        l[pos:end] += bub * (1.0 - pan)
        r[pos:end] += bub * pan
    return _stereo_reverb(np.stack([l, r], axis=1), wet=0.22, space="close")


def _layer_conch_horn(n: int, rng: np.random.Generator) -> np.ndarray:
    """Traditional Indian conch shell (Shankh) / ceremonial war horn with organic breath vibrato."""
    t = np.linspace(0.0, n / SR, n, dtype=np.float32)
    dur = max(0.6, n / SR)
    u = t / dur
    env = (1.0 - np.exp(-t * 5.2)) * np.exp(-np.maximum(0.0, t - dur * 0.62) * 3.0)
    vib = 1.0 + 0.014 * np.sin(2 * np.pi * 4.8 * t) * np.minimum(1.0, u * 2.5)
    f0 = 311.13 * vib  # Resonant Eb4 Shankh fundamental
    ph = 2 * np.pi * np.cumsum(f0) / SR
    horn = (
        0.55 * np.sin(ph)
        + 0.34 * np.sin(ph * 2.0)
        + 0.22 * np.sin(ph * 3.0)
        + 0.14 * np.sin(ph * 4.0)
        + 0.08 * np.sin(ph * 5.0)
    )
    breath = _butter_filter(_pink_noise(n, rng), (600.0, 2600.0), "bandpass", 2) * 0.18
    sig = _butter_filter(np.tanh((horn + breath) * 1.15), 3200.0, "lowpass", 3) * env * 0.78
    return _stereo_reverb(np.stack([sig, np.roll(sig, 22)], axis=1), wet=0.45, decay=0.65, space="outdoor")


def _synthesize_sfx_neural(prompt: str, duration_sec: float, out_wav: Path) -> dict[str, Any]:
    import torch  # type: ignore
    from diffusers import AudioLDM2Pipeline  # type: ignore

    hw = detect_hardware()
    device = "cuda" if hw.device == "cuda" else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = AudioLDM2Pipeline.from_pretrained("cvssp/audioldm2", torch_dtype=dtype).to(device)
    audio = pipe(prompt, num_inference_steps=40, audio_length_in_s=duration_sec).audios[0]
    sf.write(str(out_wav), audio, 16000, subtype="PCM_16")
    return {
        "audio_path": str(out_wav),
        "engine": f"audioldm2 ({device})",
        "duration_sec": round(len(audio) / 16000.0, 2),
        "layers": ["neural-diffusion"],
    }


def _render_single_segment_layers(prompt: str, n: int, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
    p = prompt.lower()
    mix = np.zeros((n, 2), dtype=np.float32)
    layers: list[str] = []

    if any(k in p for k in ("temple bell", "bronze bell", "gong", "church bell", "pongal bell")):
        mix += _layer_temple_bell(n, rng)
        layers.append("temple-bell")
    if any(k in p for k in ("conch", "shankh", "war horn", "horn blast")):
        mix += _layer_conch_horn(n, rng)
        layers.append("conch-horn")
    if any(k in p for k in ("firework", "cracker", "rocket", "diwali")):
        mix += _layer_fireworks(n, rng)
        layers.append("fireworks")
    if any(k in p for k in ("boil", "bubbl", "cauldron", "pongal pot", "simmer", "cooking pot")):
        mix += _layer_bubble_boil(n, rng)
        layers.append("boiling-pot")
    if any(k in p for k in ("creak", "squeak", "hinge", "door open")):
        mix += _layer_door_creak(n, rng)
        layers.append("door-creak")
    if any(k in p for k in ("water drop", "droplet", "drip", "cave drop")):
        mix += _layer_water_drop(n, rng)
        layers.append("water-drop")
    if any(k in p for k in ("flyby", "pass by", "passing car", "jet", "race car", "doppler", "speeding")):
        mix += _layer_doppler_flyby(n, rng)
        layers.append("doppler-flyby")
    if any(k in p for k in ("horse", "gallop", "hoof", "hooves", "cavalry")):
        mix += _layer_horse_gallop(n, rng)
        layers.append("horse-gallop")
    if any(k in p for k in ("trailer hit", "cinema hit", "cinematic hit", "slam", "epic hit", "drop impact")):
        mix += _layer_cinematic_hit(n, rng)
        layers.append("cinematic-hit")
    if any(k in p for k in ("magic", "sparkle", "shimmer", "fairy", "glissando", "reveal", "festive chime")):
        mix += _layer_magic_shimmer(n, rng)
        layers.append("magic-shimmer")
    if any(k in p for k in ("sword unsheathe", "unsheathe", "blade draw", "katana")):
        mix += _layer_sword_unsheathe(n, rng)
        layers.append("sword-unsheathe")
    if any(k in p for k in ("rain", "storm", "drizzle", "shower")):
        mix += _layer_rain(n, rng)
        layers.append("rain")
    if any(k in p for k in ("thunder", "lightning", "storm")):
        mix += _layer_thunder(n, rng)
        layers.append("thunder")
    if any(k in p for k in ("wind", "breeze", "gale", "howl", "blizzard")):
        mix += _layer_wind(n, rng)
        layers.append("wind")
    if any(k in p for k in ("ocean", "wave", "sea", "beach", "surf", "river", "waterfall")) or ("water" in p and "drop" not in p and "drip" not in p):
        mix += _layer_ocean(n, rng)
        layers.append("ocean")
    if any(k in p for k in ("fire", "crackle", "campfire", "flame", "burn", "bonfire")) and "firework" not in p:
        mix += _layer_fire(n, rng)
        layers.append("fire")
    if any(k in p for k in ("explosion", "boom", "blast", "impact", "crash", "bomb", "punch", "thud")) and "cinematic-hit" not in layers:
        mix += _layer_explosion(n, rng)
        layers.append("impact")
    if any(k in p for k in ("whoosh", "swoosh", "swish", "transition", "pass")) and "doppler-flyby" not in layers:
        mix += _layer_whoosh(n, rng)
        layers.append("whoosh")
    if any(k in p for k in ("laser", "zap", "sci-fi", "scifi", "plasma", "beam", "blaster", "phaser")):
        mix += _layer_laser(n, rng)
        layers.append("sci-fi-laser")
    if any(k in p for k in ("riser", "build", "tension", "swell", "ascend", "cinematic intro")):
        mix += _layer_riser(n, rng)
        layers.append("riser")
    if any(k in p for k in ("keyboard", "typing", "typewriter")):
        mix += _layer_keyboard(n, rng)
        layers.append("keyboard")
    elif any(k in p for k in ("click", "tap", "button", "pop", "shutter", "camera")):
        mix += _layer_chime_ui(n, rng, is_click=True)
        layers.append("ui-click")
    import re as _re_kw

    if (any(k in p for k in ("chime", "bell", "notification", "success", "unlock", "coin")) or bool(_re_kw.search(r"\bding\b", p))) and "temple-bell" not in layers and "magic-shimmer" not in layers:
        mix += _layer_chime_ui(n, rng, is_click=False)
        layers.append("chime")
    if any(k in p for k in ("alarm", "siren", "alert", "warning", "emergency")):
        mix += _layer_alarm(n, rng)
        layers.append("alarm")
    if any(k in p for k in ("braam", "drone", "horror", "dark", "bass", "cinematic", "trailer", "space", "ambient", "hum")):
        mix += _layer_braam_drone(n, rng)
        layers.append("cinematic-drone")
    if any(k in p for k in ("footstep", "walk", "step", "run", "march")):
        mix += _layer_footsteps(n, rng)
        layers.append("footsteps")
    if any(k in p for k in ("glass", "shatter", "break", "crystal")):
        mix += _layer_glass_metal(n, rng, metallic=False)
        layers.append("glass")
    if any(k in p for k in ("metal", "sword", "clang", "anvil", "clash")) and "sword-unsheathe" not in layers:
        mix += _layer_glass_metal(n, rng, metallic=True)
        layers.append("metal")
    if any(k in p for k in ("bird", "forest", "jungle", "morning", "nature")):
        mix += _layer_birds(n, rng)
        layers.append("birds")
    if any(k in p for k in ("heartbeat", "heart", "pulse")):
        mix += _layer_heartbeat(n, rng)
        layers.append("heartbeat")
    if any(k in p for k in ("door", "knock", "wood")) and "door-creak" not in layers:
        mix += _layer_door_knock(n, rng)
        layers.append("door-knock")
    if (any(k in p for k in ("engine", "motor", "vehicle")) or bool(_re_kw.search(r"\b(?:car|rev|revving)\b", p))) and "doppler-flyby" not in layers:
        mix += _layer_engine(n, rng)
        layers.append("engine")
    if any(k in p for k in ("sonar", "radar", "submarine", "ping")):
        mix += _layer_sonar_radar(n, rng)
        layers.append("sonar-ping")
    if any(k in p for k in ("electric", "glitch", "cyber", "static", "robot")) or bool(_re_kw.search(r"\bsparks?\b", p)):
        mix += _layer_electric_glitch(n, rng)
        layers.append("electric-glitch")
    if any(k in p for k in ("clock", "tick", "countdown", "timer")):
        mix += _layer_clock(n, rng)
        layers.append("clock")
    if any(k in p for k in ("cricket", "night", "cicada")):
        mix += _layer_crickets(n, rng)
        layers.append("crickets")
    if any(k in p for k in ("applause", "clap", "crowd", "audience", "cheer", "stadium")):
        mix += _layer_applause(n, rng)
        layers.append("applause")
    if any(k in p for k in ("phone", "telephone", "ringtone", "ring")):
        mix += _layer_phone_ring(n, rng)
        layers.append("phone-ring")

    if not layers:
        mix += _layer_generic_texture(prompt, n, rng)
        layers.append("procedural-texture")
    return mix, layers


def _enhance_stereo_cinema_polish(mix: np.ndarray, stereo_width: float = 1.22) -> np.ndarray:
    """Clean DC/sub-25Hz rumble and apply phase-safe Mid/Side stereo cinema width polish."""
    mix[:, 0] = _butter_filter(mix[:, 0], 26.0, "highpass", 2)
    mix[:, 1] = _butter_filter(mix[:, 1], 26.0, "highpass", 2)
    mid = 0.5 * (mix[:, 0] + mix[:, 1])
    side = 0.5 * (mix[:, 0] - mix[:, 1]) * max(0.7, min(1.75, stereo_width))
    return np.stack([mid + side, mid - side], axis=1).astype(np.float32)


def generate_sound_effect(
    prompt: str,
    out_wav: Path,
    duration_seconds: float | None = None,
    prompt_influence: float = 0.5,
    engine: str = "auto",
    stereo_width: float = 1.22,
) -> dict[str, Any]:
    """Generate a high-quality 44.1 kHz stereo sound effect with physical-modeling foley & timeline sequencing."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    dur = float(duration_seconds) if duration_seconds else 4.0
    dur = max(0.5, min(22.0, dur))

    if engine == "neural" and is_neural_sfx_installed():
        return _synthesize_sfx_neural(prompt, dur, out_wav)

    p = prompt.lower()
    rng = _seed_from_prompt(prompt)
    n = int(round(dur * SR))

    # Multi-event timeline sequencing ("door creak followed by footsteps then thunder")
    import re as _re

    clauses = [c.strip() for c in _re.split(r"\b(?:followed by|and then|then)\b", p) if c.strip()]
    layers: list[str] = []
    if len(clauses) > 1:
        mix = np.zeros((n, 2), dtype=np.float32)
        seg_n = max(int(0.4 * SR), n // len(clauses))
        overlap = int(0.18 * SR)
        for idx, clause in enumerate(clauses):
            start = max(0, idx * seg_n - (overlap if idx > 0 else 0))
            end = n if idx == len(clauses) - 1 else min(n, start + seg_n + overlap)
            seg_len = max(128, end - start)
            seg_mix, seg_layers = _render_single_segment_layers(clause, seg_len, rng)
            fade = min(int(0.08 * SR), seg_len // 4)
            if fade > 1:
                seg_mix[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
                seg_mix[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
            mix[start : start + seg_len] += seg_mix
            for l in seg_layers:
                if l not in layers:
                    layers.append(l)
    else:
        mix, layers = _render_single_segment_layers(prompt, n, rng)

    # Apply spatial environment & tonal modifiers from prompt
    if any(k in p for k in ("cave", "cavern", "tunnel", "cathedral", "echo")):
        mix = _stereo_reverb(mix, wet=0.45, decay=0.70, space="cave")
    elif any(k in p for k in ("hall", "temple", "stadium", "arena")):
        mix = _stereo_reverb(mix, wet=0.35, decay=0.60, space="hall")

    if any(k in p for k in ("distant", "far", "muffled", "underwater", "soft", "subtle")):
        mix[:, 0] = _butter_filter(mix[:, 0], 1800.0, "lowpass", 3)
        mix[:, 1] = _butter_filter(mix[:, 1], 1800.0, "lowpass", 3)
    elif any(k in p for k in ("bright", "crisp", "sharp", "close")):
        mix[:, 0] += _butter_filter(mix[:, 0], 3500.0, "highpass", 2) * 0.28
        mix[:, 1] += _butter_filter(mix[:, 1], 3500.0, "highpass", 2) * 0.28

    mix = _enhance_stereo_cinema_polish(mix, stereo_width=stereo_width)

    fade_in = min(int(0.012 * SR), n // 6)
    fade_out = min(int(0.06 * SR), n // 4)
    if fade_in > 1:
        mix[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, None]
    if fade_out > 1:
        mix[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)[:, None]

    peak = float(np.max(np.abs(mix)))
    if peak > 1e-6:
        mix = np.tanh((mix / peak) * (1.05 + 0.25 * max(0.0, min(1.0, prompt_influence))))
        peak2 = float(np.max(np.abs(mix)))
        if peak2 > 1e-6:
            # Leave -1.2 dBTP headroom so MP3/AAC encoding never clips
            mix = mix * (0.87 / peak2)

    sf.write(str(out_wav), mix.astype(np.float32), SR, subtype="PCM_16")
    return {
        "audio_path": str(out_wav),
        "engine": "voice-guy-sfx-cinema-dsp",
        "duration_sec": round(dur, 2),
        "sample_rate": SR,
        "layers": layers,
    }
