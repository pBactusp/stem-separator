/**
 * Sample-accurate synchronized 3-stem Web Audio mixer.
 * All three AudioBufferSourceNodes start on the exact same AudioContext clock.
 */

const STEMS = ['bass', 'drums', 'other'];

export class StemMixer {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.gains = {};
    this.buffers = {};
    this.sources = {};
    this.duration = 0;

    this.playing = false;
    this.offset = 0;        // song seconds at last start/pause
    this.startedAt = 0;     // ctx.currentTime when started
    this.rate = 1.0;
    this.preservePitch = true;
    this.pitchSemitones = 0;
    this.pitchNode = null;
    this._workletReady = null;
    this.masterVol = 1.0;

    this.loopA = null;      // seconds
    this.loopB = null;      // seconds
    this.loopOn = false;

    this.state = {
      bass:  { volume: 1.0, mute: false, solo: false },
      drums: { volume: 1.0, mute: false, solo: false },
      other: { volume: 1.0, mute: false, solo: false },
    };
  }

  async _ensureCtx() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.masterVol;
      this.masterGain.connect(this.ctx.destination);
      for (const s of STEMS) {
        const g = this.ctx.createGain();
        g.connect(this.masterGain);
        this.gains[s] = g;
      }
      if (this.ctx.audioWorklet) {
        this._workletReady = this.ctx.audioWorklet.addModule('/static/pitch-worklet.js')
          .then(() => {
            this.pitchNode = new AudioWorkletNode(this.ctx, 'pitch-shift-processor', {
              numberOfInputs: 1,
              numberOfOutputs: 1,
              outputChannelCount: [2],
            });
            this.masterGain.disconnect();
            this.masterGain.connect(this.pitchNode);
            this.pitchNode.connect(this.ctx.destination);
            this._updatePitchRatio();
          })
          .catch(() => {
            this.pitchNode = null;
          });
      }
    }
    if (this._workletReady) await this._workletReady;
  }

  _currentPitchShift() {
    const deliberateRatio = Math.pow(2, this.pitchSemitones / 12);
    const shift = this.preservePitch ? (deliberateRatio / this.rate) : deliberateRatio;
    return Math.max(0.25, Math.min(4.0, shift));
  }

  /** Group delay (seconds) introduced by the WSOLA pitch worklet when active. */
  getAudioLatency() {
    if (!this.pitchNode || !this.ctx) return 0;
    const ratio = this._currentPitchShift();
    if (Math.abs(ratio - 1.0) < 0.001) return 0;
    const hop = 1024;
    const searchRange = 512;
    const delaySamples = Math.ceil(hop * ratio) + searchRange + 16 + hop;
    return delaySamples / this.ctx.sampleRate;
  }

  _updatePitchRatio() {
    if (!this.pitchNode || !this.ctx) return;
    const clamped = this._currentPitchShift();
    this.pitchNode.parameters.get('pitchRatio').setValueAtTime(clamped, this.ctx.currentTime);
  }

  async loadSong(key, onProgress) {
    this.stop();
    await this._ensureCtx();
    this.buffers = {};
    let loaded = 0;
    await Promise.all(STEMS.map(async (stem) => {
      const resp = await fetch(`/api/songs/${encodeURIComponent(key)}/stem/${stem}`);
      if (!resp.ok) throw new Error(`Failed to load ${stem} stem`);
      const arr = await resp.arrayBuffer();
      this.buffers[stem] = await this.ctx.decodeAudioData(arr);
      loaded++;
      if (onProgress) onProgress(loaded / STEMS.length);
    }));
    this.duration = this.buffers.bass.duration;
    this.offset = 0;
    this.loopA = null;
    this.loopB = null;
    this.loopOn = false;
    this._applyGains();
  }

  effectiveGain(stem) {
    const anySolo = STEMS.some((s) => this.state[s].solo);
    const st = this.state[stem];
    if (st.mute) return 0;
    if (anySolo && !st.solo) return 0;
    return st.volume;
  }

  isEffectivelyMuted(stem) {
    return this.effectiveGain(stem) === 0;
  }

  _applyGains() {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    for (const s of STEMS) {
      this.gains[s].gain.setTargetAtTime(this.effectiveGain(s), now, 0.015);
    }
    this.masterGain.gain.setTargetAtTime(this.masterVol, now, 0.015);
  }

  setStemVolume(stem, vol) {
    this.state[stem].volume = Math.max(0, Math.min(1.5, vol));
    this._applyGains();
  }

  toggleMute(stem) {
    this.state[stem].mute = !this.state[stem].mute;
    this._applyGains();
  }

  toggleSolo(stem) {
    this.state[stem].solo = !this.state[stem].solo;
    this._applyGains();
  }

  applyMixPreset(name) {
    for (const s of STEMS) {
      this.state[s].volume = 1.0;
      this.state[s].mute = false;
      this.state[s].solo = false;
    }
    if (name === 'no-bass') this.state.bass.mute = true;
    else if (name === 'no-drums') this.state.drums.mute = true;
    else if (name === 'no-rhythm') { this.state.bass.mute = true; this.state.drums.mute = true; }
    else if (name === 'iso-bass') this.state.bass.solo = true;
    else if (name === 'iso-drums') this.state.drums.solo = true;
    this._applyGains();
  }

  setMasterVolume(vol) {
    this.masterVol = Math.max(0, Math.min(1.2, vol));
    this._applyGains();
  }

  setRate(rate) {
    const pos = this.currentTime();
    this.rate = Math.max(0.5, Math.min(1.5, rate));
    this._updatePitchRatio();
    if (this.playing) {
      this._startFrom(pos);
    }
  }

  setPreservePitch(enabled) {
    this.preservePitch = Boolean(enabled);
    this._updatePitchRatio();
  }

  setPitchSemitones(semitones) {
    this.pitchSemitones = Math.max(-12, Math.min(12, semitones));
    this._updatePitchRatio();
  }

  setLoop(a, b, on) {
    this.loopA = a;
    this.loopB = b;
    this.loopOn = Boolean(on && a !== null && b !== null && b > a + 0.05);
    if (this.playing) {
      this._startFrom(this.currentTime());
    }
  }

  currentTime() {
    if (!this.duration) return 0;
    if (!this.playing) return Math.max(0, Math.min(this.duration, this.offset));
    let pos = this.offset + (this.ctx.currentTime - this.startedAt) * this.rate;
    if (this.loopOn && this.loopA !== null && this.loopB !== null && this.loopB > this.loopA) {
      const span = this.loopB - this.loopA;
      if (pos >= this.loopB) {
        pos = this.loopA + ((pos - this.loopA) % span);
      }
    } else if (pos >= this.duration) {
      this.stop();
      return 0;
    }
    return Math.max(0, Math.min(this.duration, pos));
  }

  _stopSources() {
    for (const s of STEMS) {
      if (this.sources[s]) {
        try { this.sources[s].stop(); } catch (_) {}
        try { this.sources[s].disconnect(); } catch (_) {}
        delete this.sources[s];
      }
    }
  }

  _startFrom(pos) {
    this._ensureCtx();
    if (this.ctx.state === 'suspended') this.ctx.resume();
    this._stopSources();
    const startPos = Math.max(0, Math.min(this.duration - 0.01, pos));
    const when = this.ctx.currentTime + 0.02;
    const useLoop = this.loopOn && this.loopA !== null && this.loopB !== null && this.loopB > this.loopA + 0.05;
    const effStart = useLoop && (startPos < this.loopA || startPos >= this.loopB) ? this.loopA : startPos;

    for (const s of STEMS) {
      const src = this.ctx.createBufferSource();
      src.buffer = this.buffers[s];
      src.playbackRate.value = this.rate;
      if (useLoop) {
        src.loop = true;
        src.loopStart = this.loopA;
        src.loopEnd = this.loopB;
      }
      src.connect(this.gains[s]);
      src.start(when, effStart);
      this.sources[s] = src;
    }
    this.offset = effStart;
    this.startedAt = when;
    this.playing = true;
    this._applyGains();
    this._updatePitchRatio();
  }

  play() {
    if (!this.buffers.bass) return;
    if (this.playing) return;
    this._startFrom(this.offset);
  }

  pause() {
    if (!this.playing) return;
    this.offset = this.currentTime();
    this._stopSources();
    this.playing = false;
  }

  togglePlay() {
    if (this.playing) this.pause();
    else this.play();
  }

  stop() {
    this._stopSources();
    this.playing = false;
    this.offset = 0;
  }

  seek(sec) {
    const target = Math.max(0, Math.min(this.duration, sec));
    this.offset = target;
    if (this.playing) {
      this._startFrom(target);
    }
  }
}
