/**
 * Sample-accurate Web Audio metronome locked to the song's tracked beat grid.
 *
 * - Uses per-beat timestamps (from DP drum beat tracking) when available,
 *   so clicks stay locked to the actual song from start to finish (zero drift,
 *   even on long tracks or human-drummer tempo variations), with downbeat
 *   accents aligned to Beat 1.
 * - Compensates for WSOLA pitch-worklet group delay so clicks stay locked
 *   to audible drums when slowing down with Lock Pitch enabled.
 * - Cancels future lookahead clicks on speed change / seek / stop and
 *   synthesizes fresh clicks directly to ctx.destination so speed changes
 *   never alter the metronome's pitch or timbre.
 */

export class Metronome {
  constructor(mixer) {
    this.mixer = mixer;
    this.enabled = false;
    this.volume = 0.65;
    this.sound = 'beep';       // 'beep' | 'click' | 'woodblock' | 'hihat'
    this.subdivision = 1;      // 1 (1/4), 2 (1/8), 3 (1/8T), 4 (1/16)
    this.baseBpm = 120.0;
    this.beatOffset = 0.0;
    this.rawBeats = [];
    this.downbeatPhase = 0;
    this.bpmMultiplier = 1.0;
    this._beats = [];          // effective beat timestamps (seconds)
    this._dbPhase = 0;

    this._gain = null;
    this._noiseBuf = null;
    this._timer = null;
    this._lastScheduledKey = -Infinity;
    this._lastStartTag = 0;
    this._pending = [];
  }

  setTrackGrid(bpm, beatOffset = 0.0, beats = null, downbeatPhase = 0, multiplier = 1.0) {
    this.baseBpm = Number.isFinite(bpm) && bpm > 20 ? bpm : 120.0;
    this.beatOffset = Number.isFinite(beatOffset) ? beatOffset : 0.0;
    if (Array.isArray(beats)) this.rawBeats = beats;
    if (Number.isInteger(downbeatPhase)) this.downbeatPhase = ((downbeatPhase % 4) + 4) % 4;
    this.bpmMultiplier = multiplier || 1.0;
    this._rebuildBeats();
    this.resetSchedule();
  }

  setMultiplier(multiplier) {
    this.bpmMultiplier = multiplier || 1.0;
    this._rebuildBeats();
    this.resetSchedule();
  }

  _rebuildBeats() {
    let arr = this.rawBeats.slice();
    let db = this.downbeatPhase;
    if (arr.length >= 2) {
      let m = this.bpmMultiplier;
      while (m < 0.99 && arr.length >= 4) {
        const start = db % 2;
        const next = [];
        for (let i = start; i < arr.length; i += 2) next.push(arr[i]);
        arr = next;
        db = Math.floor(db / 2) % 4;
        m *= 2;
      }
      while (m > 1.01) {
        const next = [];
        for (let i = 0; i < arr.length - 1; i++) {
          next.push(arr[i], 0.5 * (arr[i] + arr[i + 1]));
        }
        next.push(arr[arr.length - 1]);
        arr = next;
        db = (db * 2) % 4;
        m *= 0.5;
      }
    }
    this._beats = arr;
    this._dbPhase = db;
  }

  setEnabled(on) {
    this.enabled = Boolean(on);
    this.resetSchedule();
    if (this.enabled) this._startLoop();
    else this._stopLoop();
  }

  setVolume(vol) {
    this.volume = Math.max(0, Math.min(1, vol));
    if (this._gain && this.mixer.ctx) {
      this._gain.gain.setTargetAtTime(this.volume, this.mixer.ctx.currentTime, 0.01);
    }
  }

  setSound(sound) {
    this.sound = sound;
  }

  setSubdivision(sub) {
    this.subdivision = Math.max(1, Math.min(4, parseInt(sub, 10) || 1));
    this.resetSchedule();
  }

  _cancelFuture() {
    const ctx = this.mixer.ctx;
    const now = ctx ? ctx.currentTime : 0;
    for (const item of this._pending) {
      if (!ctx || item.when > now + 0.004) {
        try { item.gain.gain.cancelScheduledValues(now); item.gain.gain.setValueAtTime(0, now); } catch (_) {}
        try { item.node.stop(now); } catch (_) {}
      }
    }
    this._pending = [];
  }

  resetSchedule() {
    this._cancelFuture();
    this._lastScheduledKey = -Infinity;
    this._lastStartTag = 0;
  }

  _ensureNodes() {
    const ctx = this.mixer.ctx;
    if (!ctx) return false;
    if (!this._gain) {
      this._gain = ctx.createGain();
      this._gain.gain.value = this.volume;
      this._gain.connect(ctx.destination);
    }
    if (!this._noiseBuf) {
      const len = Math.floor(ctx.sampleRate * 0.06);
      const buf = ctx.createBuffer(1, len, ctx.sampleRate);
      const data = buf.getChannelData(0);
      for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
      this._noiseBuf = buf;
    }
    return true;
  }

  _startLoop() {
    if (this._timer) return;
    this._timer = setInterval(() => this._tick(), 20);
  }

  _stopLoop() {
    if (this._timer) {
      clearInterval(this._timer);
      this._timer = null;
    }
    this._cancelFuture();
  }

  /** Binary search: first index i in this._beats where beats[i] >= t. */
  _lowerBound(t) {
    const arr = this._beats;
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (arr[mid] < t) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  /** Enumerate [{songT, beatIdx, subIdx}] in [t0, t1] using tracked beats (or uniform fallback). */
  _eventsInRange(t0, t1) {
    const out = [];
    const sub = this.subdivision;
    const beats = this._beats;
    if (beats.length >= 2) {
      const startB = Math.max(0, this._lowerBound(t0) - 1);
      for (let b = startB; b < beats.length; b++) {
        const bT = beats[b];
        if (bT > t1) break;
        const nextT = b + 1 < beats.length
          ? beats[b + 1]
          : bT + (beats[b] - beats[b - 1]);
        const span = nextT - bT;
        for (let s = 0; s < sub; s++) {
          const songT = bT + (s / sub) * span;
          if (songT >= t0 && songT <= t1) {
            out.push({ songT, beatIdx: b, subIdx: s, key: b * sub + s });
          }
        }
      }
      return out;
    }
    // Fallback uniform grid if no tracked beats exist
    const subPeriod = (60.0 / (this.baseBpm * this.bpmMultiplier)) / sub;
    const i0 = Math.ceil((t0 - this.beatOffset) / subPeriod - 1e-6);
    const i1 = Math.floor((t1 - this.beatOffset) / subPeriod);
    for (let idx = i0; idx <= i1; idx++) {
      const songT = this.beatOffset + idx * subPeriod;
      if (songT >= 0 && songT <= this.mixer.duration) {
        const beatIdx = Math.floor(idx / sub);
        const subIdx = ((idx % sub) + sub) % sub;
        out.push({ songT, beatIdx, subIdx, key: idx });
      }
    }
    return out;
  }

  _tick() {
    if (!this.enabled || !this.mixer.playing || !this.mixer.ctx) {
      if (this._pending.length) this._cancelFuture();
      return;
    }
    if (!this._ensureNodes()) return;

    const ctx = this.mixer.ctx;
    const now = ctx.currentTime;
    if (this._pending.length > 32) {
      this._pending = this._pending.filter((it) => it.when > now - 0.1);
    }

    const startTag = this.mixer.startedAt + this.mixer.rate * 1e-4;
    if (startTag !== this._lastStartTag) {
      this._cancelFuture();
      this._lastStartTag = startTag;
      this._lastScheduledKey = -Infinity;
    }

    const lookahead = 0.12;
    const rate = this.mixer.rate;
    const latency = this.mixer.getAudioLatency();

    const useLoop = this.mixer.loopOn
      && this.mixer.loopA !== null
      && this.mixer.loopB !== null
      && this.mixer.loopB > this.mixer.loopA + 0.05;

    const elapsedAudio = (now - latency) - this.mixer.startedAt;
    const songStart = this.mixer.offset + elapsedAudio * rate;
    const songEnd = this.mixer.offset + (elapsedAudio + lookahead) * rate;

    if (!useLoop) {
      const t0 = Math.max(0, songStart);
      const t1 = Math.min(this.mixer.duration, songEnd);
      if (t1 <= t0) return;
      for (const ev of this._eventsInRange(t0, t1)) {
        if (ev.key <= this._lastScheduledKey) continue;
        const when = this.mixer.startedAt + (ev.songT - this.mixer.offset) / rate + latency;
        if (when >= now - 0.005) {
          this._scheduleHit(Math.max(now, when), ev.beatIdx, ev.subIdx);
        }
        this._lastScheduledKey = ev.key;
      }
    } else {
      const loopA = this.mixer.loopA;
      const loopB = this.mixer.loopB;
      const span = loopB - loopA;
      const posInLoop = loopA + (((songStart - loopA) % span + span) % span);
      const windowSong = lookahead * rate;
      const t1 = Math.min(loopB - 1e-4, posInLoop + windowSong);
      for (const ev of this._eventsInRange(posInLoop, t1)) {
        const when = now + (ev.songT - posInLoop) / rate;
        const bucket = Math.round(when * 200);
        if (bucket <= this._lastScheduledKey) continue;
        this._scheduleHit(when, ev.beatIdx, ev.subIdx);
        this._lastScheduledKey = bucket;
      }
    }
  }

  _scheduleHit(when, beatIdx, subIdx) {
    const isBeat = subIdx === 0;
    const isAccent = isBeat && ((((beatIdx - this._dbPhase) % 4) + 4) % 4 === 0);
    const level = isAccent ? 2 : (isBeat ? 1 : 0);

    if (this.sound === 'woodblock') this._playWoodblock(when, level);
    else if (this.sound === 'hihat') this._playHiHat(when, level);
    else if (this.sound === 'beep') this._playBeep(when, level);
    else this._playClick(when, level);
  }

  _track(node, gain, when) {
    this._pending.push({ node, gain, when });
  }

  _playClick(when, level) {
    const ctx = this.mixer.ctx;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    const freq = level === 2 ? 1750 : (level === 1 ? 1150 : 800);
    const amp = level === 2 ? 0.9 : (level === 1 ? 0.6 : 0.32);
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(freq, when);
    osc.frequency.exponentialRampToValueAtTime(freq * 0.45, when + 0.028);
    g.gain.setValueAtTime(0.0001, when);
    g.gain.linearRampToValueAtTime(amp, when + 0.002);
    g.gain.exponentialRampToValueAtTime(0.0001, when + 0.032);
    osc.connect(g);
    g.connect(this._gain);
    osc.start(when);
    osc.stop(when + 0.036);
    this._track(osc, g, when);
  }

  _playWoodblock(when, level) {
    const ctx = this.mixer.ctx;
    const osc = ctx.createOscillator();
    const filt = ctx.createBiquadFilter();
    const g = ctx.createGain();
    const freq = level === 2 ? 1050 : (level === 1 ? 780 : 600);
    const amp = level === 2 ? 0.95 : (level === 1 ? 0.65 : 0.35);
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq * 1.15, when);
    osc.frequency.exponentialRampToValueAtTime(freq, when + 0.015);
    filt.type = 'bandpass';
    filt.frequency.value = freq;
    filt.Q.value = 4.5;
    g.gain.setValueAtTime(0.0001, when);
    g.gain.linearRampToValueAtTime(amp, when + 0.002);
    g.gain.exponentialRampToValueAtTime(0.0001, when + 0.065);
    osc.connect(filt);
    filt.connect(g);
    g.connect(this._gain);
    osc.start(when);
    osc.stop(when + 0.07);
    this._track(osc, g, when);
  }

  _playHiHat(when, level) {
    const ctx = this.mixer.ctx;
    const src = ctx.createBufferSource();
    src.buffer = this._noiseBuf;
    const filt = ctx.createBiquadFilter();
    filt.type = 'highpass';
    filt.frequency.value = level === 2 ? 6500 : (level === 1 ? 8000 : 9500);
    const g = ctx.createGain();
    const amp = level === 2 ? 0.85 : (level === 1 ? 0.55 : 0.28);
    const dur = level === 2 ? 0.05 : 0.032;
    g.gain.setValueAtTime(0.0001, when);
    g.gain.linearRampToValueAtTime(amp, when + 0.0015);
    g.gain.exponentialRampToValueAtTime(0.0001, when + dur);
    src.connect(filt);
    filt.connect(g);
    g.connect(this._gain);
    src.start(when);
    src.stop(when + dur + 0.005);
    this._track(src, g, when);
  }

  _playBeep(when, level) {
    const ctx = this.mixer.ctx;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    const freq = level === 2 ? 1320 : (level === 1 ? 880 : 660);
    const amp = level === 2 ? 0.65 : (level === 1 ? 0.42 : 0.22);
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, when);
    g.gain.setValueAtTime(0.0001, when);
    g.gain.linearRampToValueAtTime(amp, when + 0.003);
    g.gain.exponentialRampToValueAtTime(0.0001, when + 0.045);
    osc.connect(g);
    g.connect(this._gain);
    osc.start(when);
    osc.stop(when + 0.05);
    this._track(osc, g, when);
  }
}
