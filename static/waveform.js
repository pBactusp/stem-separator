/**
 * Lightweight high-DPI canvas waveform renderer with click-to-seek,
 * playhead cursor, and A-B loop region shading.
 */

const COLORS = {
  bass:  '#4da6ff',
  drums: '#e08a4b',
  other: '#8e94a0',
};

export class WaveformView {
  constructor(canvas, stem, onSeek) {
    this.canvas = canvas;
    this.stem = stem;
    this.onSeek = onSeek;
    this.peaks = [];
    this.progress = 0;
    this.loopA = null;
    this.loopB = null;
    this.loopOn = false;
    this.muted = false;

    const handlePointer = (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      if (this.onSeek) this.onSeek(frac);
    };

    let dragging = false;
    canvas.addEventListener('pointerdown', (e) => {
      dragging = true;
      canvas.setPointerCapture(e.pointerId);
      handlePointer(e);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (dragging) handlePointer(e);
    });
    canvas.addEventListener('pointerup', () => { dragging = false; });

    this._ro = new ResizeObserver(() => this.draw());
    this._ro.observe(canvas);
  }

  setPeaks(peaks) {
    this.peaks = peaks || [];
    this.draw();
  }

  setState({ progress, loopA, loopB, loopOn, muted }) {
    if (progress !== undefined) this.progress = progress;
    if (loopA !== undefined) this.loopA = loopA;
    if (loopB !== undefined) this.loopB = loopB;
    if (loopOn !== undefined) this.loopOn = loopOn;
    if (muted !== undefined) this.muted = muted;
    this.draw();
  }

  draw() {
    const canvas = this.canvas;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(canvas.clientWidth));
    const h = Math.max(1, Math.floor(canvas.clientHeight));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Loop region highlight
    if (this.loopA !== null && this.loopB !== null && this.loopB > this.loopA) {
      const x1 = this.loopA * w;
      const x2 = this.loopB * w;
      ctx.fillStyle = this.loopOn ? 'rgba(217, 119, 54, 0.16)' : 'rgba(148, 163, 184, 0.08)';
      ctx.fillRect(x1, 0, x2 - x1, h);
      ctx.strokeStyle = this.loopOn ? '#d97736' : '#5b606e';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x1, 0); ctx.lineTo(x1, h);
      ctx.moveTo(x2, 0); ctx.lineTo(x2, h);
      ctx.stroke();
    } else if (this.loopA !== null) {
      const x1 = this.loopA * w;
      ctx.strokeStyle = '#d97736';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x1, 0); ctx.lineTo(x1, h); ctx.stroke();
    }

    // Subtle center hairline
    const mid = h / 2;
    ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, mid); ctx.lineTo(w, mid);
    ctx.stroke();

    // Crisp flat waveform bars
    const peaks = this.peaks;
    if (peaks.length) {
      const color = COLORS[this.stem] || COLORS.bass;
      const maxPeak = Math.max(0.05, ...peaks);
      const barW = Math.max(1, w / peaks.length);
      const playedX = this.progress * w;
      for (let i = 0; i < peaks.length; i++) {
        const x = (i / peaks.length) * w;
        const amp = Math.min(1, peaks[i] / maxPeak);
        const bh = Math.max(2, amp * (h - 12));
        ctx.fillStyle = color;
        ctx.globalAlpha = this.muted ? 0.16 : (x <= playedX ? 0.92 : 0.34);
        ctx.fillRect(x, mid - bh / 2, Math.max(1, barW - 0.6), bh);
      }
      ctx.globalAlpha = 1;
    }

    // Crisp copper playhead cutting through all 3 lanes
    const px = Math.max(0, Math.min(w, this.progress * w));
    ctx.strokeStyle = '#d97736';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }
}
