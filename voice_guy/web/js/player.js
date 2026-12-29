// Persistent bottom waveform studio player for VOICE GUY

import { api } from "./api.js";

const RATES = [1.0, 1.25, 1.5, 0.85];

function fmtTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

export class StudioPlayer {
  constructor() {
    this.audio = document.getElementById("global-audio");
    this.playBtn = document.getElementById("player-play-btn");
    this.iconPlay = document.getElementById("player-icon-play");
    this.iconPause = document.getElementById("player-icon-pause");
    this.titleEl = document.getElementById("player-title");
    this.subEl = document.getElementById("player-sub");
    this.curEl = document.getElementById("player-current");
    this.durEl = document.getElementById("player-duration");
    this.rateBtn = document.getElementById("player-rate-btn");
    this.dlLink = document.getElementById("player-download");
    this.canvas = document.getElementById("player-waveform");
    this.ctx = this.canvas.getContext("2d");

    this.rateIdx = 0;
    this.peaks = Array.from({ length: 76 }, (_, i) => 0.14 + 0.18 * Math.abs(Math.sin(i * 0.25)));

    this._bindEvents();
    this.drawWaveform(0);
  }

  _bindEvents() {
    this.playBtn.addEventListener("click", () => {
      if (!this.audio.src) return;
      if (this.audio.paused) this.audio.play().catch(() => {});
      else this.audio.pause();
    });

    this.audio.addEventListener("play", () => this._syncPlayIcon(true));
    this.audio.addEventListener("pause", () => this._syncPlayIcon(false));
    this.audio.addEventListener("ended", () => {
      this._syncPlayIcon(false);
      this.drawWaveform(1);
    });
    this.audio.addEventListener("loadedmetadata", () => {
      this.durEl.textContent = fmtTime(this.audio.duration);
    });
    this.audio.addEventListener("timeupdate", () => {
      this.curEl.textContent = fmtTime(this.audio.currentTime);
      const frac = this.audio.duration ? this.audio.currentTime / this.audio.duration : 0;
      this.drawWaveform(frac);
    });

    this.canvas.addEventListener("click", (e) => {
      if (!this.audio.duration) return;
      const rect = this.canvas.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      this.audio.currentTime = frac * this.audio.duration;
      this.drawWaveform(frac);
    });

    this.rateBtn.addEventListener("click", () => {
      this.rateIdx = (this.rateIdx + 1) % RATES.length;
      const rate = RATES[this.rateIdx];
      this.audio.playbackRate = rate;
      this.rateBtn.textContent = `${rate.toFixed(rate % 1 === 0 ? 1 : 2)}×`;
    });
  }

  _syncPlayIcon(playing) {
    this.iconPlay.hidden = playing;
    this.iconPause.hidden = !playing;
  }

  async playTrack({ url, title, subtitle = "", historyItemId = "", filename = "voice_guy.mp3" }) {
    if (!url) return;
    this.titleEl.textContent = title || "Generated Audio";
    this.subEl.textContent = subtitle || "VOICE GUY";
    this.dlLink.href = url;
    this.dlLink.download = filename;
    this.dlLink.hidden = false;

    this.audio.src = url;
    this.audio.playbackRate = RATES[this.rateIdx];
    this.audio.play().catch(() => {});

    if (historyItemId) {
      try {
        const wf = await api.getWaveform(historyItemId);
        if (Array.isArray(wf.peaks) && wf.peaks.length) {
          this.peaks = wf.peaks;
        }
      } catch {
        // Keep subtle fallback bars
      }
    } else {
      this.peaks = Array.from({ length: 76 }, (_, i) => 0.2 + 0.65 * Math.abs(Math.sin(i * 0.42 + 1.1)));
    }
    this.drawWaveform(0);
  }

  drawWaveform(progress) {
    const c = this.canvas;
    const ctx = this.ctx;
    const w = c.width;
    const h = c.height;
    ctx.clearRect(0, 0, w, h);

    const bars = this.peaks.length;
    const step = w / bars;
    const barW = Math.max(2, step * 0.58);
    const activeCount = Math.floor(progress * bars);

    for (let i = 0; i < bars; i++) {
      const val = Math.max(0.08, Math.min(1, this.peaks[i]));
      const bh = Math.max(4, val * (h - 6));
      const x = i * step + (step - barW) * 0.5;
      const y = (h - bh) * 0.5;
      ctx.fillStyle = i <= activeCount ? "#C85A32" : "#D6D2C9";
      ctx.beginPath();
      ctx.roundRect(x, y, barW, bh, 2);
      ctx.fill();
    }
  }
}
