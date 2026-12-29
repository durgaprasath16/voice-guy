"""Scribe-style Speech-to-Text engine powered by faster-whisper + acoustic speaker diarization."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sps
import soundfile as sf

from voice_guy.audio_utils import extract_audio_wav
from voice_guy.config import detect_hardware, settings

_MODEL_CACHE: dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()


def _get_whisper_model(model_size: str = "base") -> Any:
    size = model_size or settings.default_whisper_model
    with _MODEL_LOCK:
        if size not in _MODEL_CACHE:
            from faster_whisper import WhisperModel

            hw = detect_hardware()
            device = "cuda" if hw.device == "cuda" else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            download_root = str(settings.models_dir / "whisper")
            _MODEL_CACHE[size] = WhisperModel(
                size,
                device=device,
                compute_type=compute_type,
                cpu_threads=max(1, min(8, hw.cpu_count)),
                download_root=download_root,
            )
        return _MODEL_CACHE[size]


def _fmt_srt_ts(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_vtt_ts(seconds: float) -> str:
    return _fmt_srt_ts(seconds).replace(",", ".")


def segments_to_srt(segments: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start = _fmt_srt_ts(float(seg.get("start", 0.0)))
        end = _fmt_srt_ts(float(seg.get("end", 0.0)))
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        speaker = seg.get("speaker") or seg.get("speaker_id")
        line = f"[{speaker}] {text}" if speaker else text
        lines.append(f"{idx}\n{start} --> {end}\n{line}\n")
    return "\n".join(lines).strip() + "\n"


def segments_to_vtt(segments: list[dict[str, Any]]) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = _fmt_vtt_ts(float(seg.get("start", 0.0)))
        end = _fmt_vtt_ts(float(seg.get("end", 0.0)))
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        speaker = seg.get("speaker") or seg.get("speaker_id")
        line = f"<v {speaker}>{text}" if speaker else text
        lines.append(f"{start} --> {end}\n{line}\n")
    return "\n".join(lines).strip() + "\n"


def _segment_speaker_embedding(seg_audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Fast acoustic speaker signature: log-F0 + 8 log-Mel band profile + spectral centroid."""
    if len(seg_audio) < 640:
        return np.zeros(10, dtype=np.float32)

    # 1. Estimate median F0 via autocorrelation
    frame_len = int(0.032 * sr)
    hop = int(0.016 * sr)
    min_lag, max_lag = int(sr / 380.0), int(sr / 70.0)
    f0s: list[float] = []
    win = np.hanning(frame_len).astype(np.float32)
    rms_all = float(np.sqrt(np.mean(seg_audio * seg_audio)) + 1e-8)
    for start in range(0, len(seg_audio) - frame_len, hop):
        fr = seg_audio[start : start + frame_len]
        if float(np.sqrt(np.mean(fr * fr))) < rms_all * 0.3:
            continue
        fr = (fr - np.mean(fr)) * win
        ac = np.correlate(fr, fr, mode="full")[frame_len - 1 : frame_len + max_lag]
        if ac[0] <= 1e-9:
            continue
        ac /= ac[0]
        sl = ac[min_lag:max_lag]
        if len(sl) and float(np.max(sl)) > 0.32:
            lag = min_lag + int(np.argmax(sl))
            f0s.append(sr / max(1, lag))
    med_f0 = float(np.median(f0s)) if f0s else 150.0
    log_f0 = math.log2(max(65.0, med_f0) / 150.0) * 2.5

    # 2. 8-band spectral envelope + centroid
    freqs, _, Zxx = sps.stft(seg_audio, fs=sr, nperseg=512, noverlap=256)
    mag = np.mean(np.abs(Zxx), axis=1) + 1e-7
    centroid = float(np.sum(freqs * mag) / np.sum(mag)) / 2000.0
    edges = np.geomspace(100.0, 6800.0, 9)
    bands = []
    for i in range(8):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        bands.append(math.log10(float(np.mean(mag[m])) + 1e-7) if np.any(m) else 0.0)
    b_arr = np.array(bands, dtype=np.float32)
    b_arr -= np.mean(b_arr)

    return np.concatenate([[log_f0, centroid], b_arr]).astype(np.float32)


def _diarize_segments(
    audio_16k: np.ndarray,
    segments: list[dict[str, Any]],
    max_speakers: int = 4,
) -> list[dict[str, Any]]:
    """Assign Speaker 1..N labels by clustering acoustic speaker embeddings across segments."""
    if not segments:
        return segments
    if len(segments) == 1:
        segments[0]["speaker_id"] = "Speaker 1"
        segments[0]["speaker"] = "Speaker 1"
        return segments

    sr = 16000
    embs: list[np.ndarray] = []
    for seg in segments:
        s = max(0, int(float(seg["start"]) * sr))
        e = min(len(audio_16k), max(s + 800, int(float(seg["end"]) * sr)))
        embs.append(_segment_speaker_embedding(audio_16k[s:e], sr))

    # Online centroid clustering with acoustic separation threshold
    centroids: list[np.ndarray] = [embs[0].copy()]
    counts: list[int] = [1]
    labels: list[int] = [0]
    threshold = 1.05

    for emb in embs[1:]:
        dists = [float(np.linalg.norm(emb - c)) for c in centroids]
        best_idx = int(np.argmin(dists))
        if dists[best_idx] > threshold and len(centroids) < max_speakers:
            centroids.append(emb.copy())
            counts.append(1)
            labels.append(len(centroids) - 1)
        else:
            counts[best_idx] += 1
            centroids[best_idx] = centroids[best_idx] + (emb - centroids[best_idx]) / counts[best_idx]
            labels.append(best_idx)

    for seg, sp_idx in zip(segments, labels):
        label = f"Speaker {sp_idx + 1}"
        seg["speaker_id"] = label
        seg["speaker"] = label
        for w in seg.get("words") or []:
            w["speaker_id"] = label
    return segments


def transcribe_media(
    media_path: str | Path,
    language: str | None = None,
    model_size: str = "tiny",
    word_timestamps: bool = True,
    diarize: bool = False,
) -> dict[str, Any]:
    """Transcribe audio or video into ElevenLabs Scribe-compatible JSON + SRT/VTT with optional diarization."""
    src = Path(media_path)
    wav_16k = src.with_suffix(".stt16k.wav")
    extract_audio_wav(src, wav_16k, sample_rate=16000, mono=True)

    try:
        audio_np, _ = sf.read(str(wav_16k), dtype="float32", always_2d=False)
        if audio_np.ndim > 1:
            audio_np = audio_np.mean(axis=1)
        audio_np = np.ascontiguousarray(audio_np, dtype=np.float32)

        model = _get_whisper_model(model_size)
        lang_arg = None if not language or language.lower() == "auto" else language.split("-")[0]
        seg_iter, info = model.transcribe(
            audio_np,
            language=lang_arg,
            word_timestamps=word_timestamps,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350},
        )

        segments: list[dict[str, Any]] = []
        words: list[dict[str, Any]] = []
        full_parts: list[str] = []

        for seg in seg_iter:
            txt = seg.text.strip()
            if not txt:
                continue
            full_parts.append(txt)
            seg_words: list[dict[str, Any]] = []
            if word_timestamps and seg.words:
                for w in seg.words:
                    w_obj = {
                        "text": w.word.strip(),
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                        "type": "word",
                        "probability": round(float(getattr(w, "probability", 1.0)), 3),
                    }
                    seg_words.append(w_obj)
                    words.append(w_obj)

            segments.append(
                {
                    "id": seg.id,
                    "start": round(float(seg.start), 3),
                    "end": round(float(seg.end), 3),
                    "text": txt,
                    "words": seg_words,
                }
            )

        speakers_detected = 1
        if diarize and segments:
            segments = _diarize_segments(audio_np, segments)
            speakers_detected = len({s.get("speaker_id", "Speaker 1") for s in segments})

        full_text = " ".join(full_parts).strip()
        return {
            "language_code": getattr(info, "language", lang_arg or "en"),
            "language_probability": round(float(getattr(info, "language_probability", 1.0)), 3),
            "duration_sec": round(float(getattr(info, "duration", 0.0)), 2),
            "text": full_text,
            "words": words,
            "segments": segments,
            "diarized": diarize,
            "speakers_detected": speakers_detected,
            "srt": segments_to_srt(segments),
            "vtt": segments_to_vtt(segments),
            "engine": f"faster-whisper-{model_size}",
        }
    finally:
        wav_16k.unlink(missing_ok=True)
