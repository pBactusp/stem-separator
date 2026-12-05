/**
 * Real-time stereo WSOLA (Waveform Similarity Overlap-Add) pitch shifter
 * with 4-point cubic Hermite interpolation.
 *
 * Unlike unaligned granular delay lines (which cause chorus/comb-filtering),
 * WSOLA cross-correlates each incoming grain against the outgoing overlap tail
 * and shifts the splice point to lock waveform phase, keeping bass fundamentals
 * solid and drums punchy. Automatically bypasses when pitchRatio is ~1.0.
 */
class PitchShiftProcessor extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [{
      name: 'pitchRatio',
      defaultValue: 1.0,
      minValue: 0.25,
      maxValue: 4.0,
      automationRate: 'k-rate',
    }];
  }

  constructor() {
    super();
    this.bufSize = 32768;
    this.mask = this.bufSize - 1;
    this.inL = new Float32Array(this.bufSize);
    this.inR = new Float32Array(this.bufSize);
    this.writeIdx = 0;

    // Output hop = 1024 (~23 ms @ 44.1 kHz), grain = 2048 (~46 ms, 50% Hann overlap)
    this.hop = 1024;
    this.winLen = this.hop * 2;
    this.searchRange = 512; // +-11.6 ms phase-alignment search

    // Precompute Hann window (first half rises 0->1, second half falls 1->0)
    this.hann = new Float32Array(this.winLen);
    for (let i = 0; i < this.winLen; i++) {
      this.hann[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / this.winLen));
    }

    // Ring buffer of synthesized output samples
    this.outL = new Float32Array(this.winLen * 2);
    this.outR = new Float32Array(this.winLen * 2);
    this.outWrite = 0;
    this.outRead = 0;
    this.outAvail = 0;

    // Outgoing tail of previous grain (unwindowed resampled mono) for WSOLA correlation
    this.prevTail = new Float32Array(this.hop);
    this.samplesSinceHop = 0;
    this.primed = false;
  }

  _cubic(buf, pos) {
    const size = this.bufSize;
    const mask = this.mask;
    const p = ((pos % size) + size) % size;
    const i1 = p | 0;
    const f = p - i1;
    const y0 = buf[(i1 - 1) & mask];
    const y1 = buf[i1];
    const y2 = buf[(i1 + 1) & mask];
    const y3 = buf[(i1 + 2) & mask];
    const c0 = y1;
    const c1 = 0.5 * (y2 - y0);
    const c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    const c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    return ((c3 * f + c2) * f + c1) * f + c0;
  }

  _synthGrain(ratio) {
    const hop = this.hop;
    const winLen = this.winLen;
    const outMask = this.outL.length - 1;
    const grainSpan = winLen * ratio;
    // Anchor far enough behind writeIdx so search + grainSpan stay inside valid history
    const safety = Math.ceil(grainSpan) + this.searchRange + 16;
    const baseStart = this.writeIdx - safety;

    // WSOLA phase-lock search: compare candidate resampled grain heads against prevTail
    let bestOffset = 0;
    let bestScore = -1e30;
    const stride = 4;     // check every 4th sample for speed
    const stepOff = 8;    // search step in input samples
    const minOff = -this.searchRange;
    const maxOff = this.searchRange;

    for (let off = minOff; off <= maxOff; off += stepOff) {
      let dot = 0.0;
      let ener = 1e-6;
      const start = baseStart + off;
      for (let i = 0; i < hop; i += stride) {
        const pos = start + i * ratio;
        const idx = ((pos % this.bufSize) + this.bufSize) & this.mask;
        const s = 0.5 * (this.inL[idx] + this.inR[idx]);
        dot += s * this.prevTail[i];
        ener += s * s;
      }
      // Normalized correlation (cosine similarity)
      const score = dot / Math.sqrt(ener);
      if (score > bestScore) {
        bestScore = score;
        bestOffset = off;
      }
    }

    // Refine around bestOffset at 2-sample resolution
    for (let off = bestOffset - 6; off <= bestOffset + 6; off += 2) {
      if (off < minOff || off > maxOff) continue;
      let dot = 0.0;
      let ener = 1e-6;
      const start = baseStart + off;
      for (let i = 0; i < hop; i += stride) {
        const pos = start + i * ratio;
        const idx = ((pos % this.bufSize) + this.bufSize) & this.mask;
        const s = 0.5 * (this.inL[idx] + this.inR[idx]);
        dot += s * this.prevTail[i];
        ener += s * s;
      }
      const score = dot / Math.sqrt(ener);
      if (score > bestScore) {
        bestScore = score;
        bestOffset = off;
      }
    }

    const grainStart = baseStart + bestOffset;

    // Clear the second half of the target region before overlap-adding
    for (let i = hop; i < winLen; i++) {
      const oi = (this.outWrite + i) & outMask;
      this.outL[oi] = 0.0;
      this.outR[oi] = 0.0;
    }

    // Resample grain with 4-point cubic interpolation and Hann overlap-add
    for (let i = 0; i < winLen; i++) {
      const pos = grainStart + i * ratio;
      const sL = this._cubic(this.inL, pos);
      const sR = this._cubic(this.inR, pos);
      const w = this.hann[i];
      const oi = (this.outWrite + i) & outMask;
      this.outL[oi] += sL * w;
      this.outR[oi] += sR * w;
      if (i >= hop) {
        this.prevTail[i - hop] = 0.5 * (sL + sR);
      }
    }

    this.outWrite = (this.outWrite + hop) & outMask;
    this.outAvail += hop;
  }

  process(inputs, outputs, parameters) {
    const input = inputs[0];
    const output = outputs[0];
    if (!input || !input.length || !output || !output.length) return true;

    const inL = input[0];
    const inR = input[1] || input[0];
    const outL = output[0];
    const outR = output[1] || output[0];
    const ratio = parameters.pitchRatio[0];
    const bypass = Math.abs(ratio - 1.0) < 0.001;
    const outMask = this.outL.length - 1;

    for (let i = 0; i < outL.length; i++) {
      const sL = inL[i];
      const sR = inR[i];
      this.inL[this.writeIdx] = sL;
      this.inR[this.writeIdx] = sR;
      this.writeIdx = (this.writeIdx + 1) & this.mask;

      if (bypass) {
        outL[i] = sL;
        outR[i] = sR;
        this.primed = false;
        this.outAvail = 0;
        this.samplesSinceHop = 0;
      } else {
        if (!this.primed) {
          this.outL.fill(0);
          this.outR.fill(0);
          this.prevTail.fill(0);
          this.outWrite = 0;
          this.outRead = 0;
          this.outAvail = 0;
          this.samplesSinceHop = 0;
          this._synthGrain(ratio);
          this.primed = true;
        }
        this.samplesSinceHop++;
        if (this.samplesSinceHop >= this.hop) {
          this.samplesSinceHop = 0;
          this._synthGrain(ratio);
        }
        if (this.outAvail > 0) {
          outL[i] = this.outL[this.outRead];
          outR[i] = this.outR[this.outRead];
          this.outRead = (this.outRead + 1) & outMask;
          this.outAvail--;
        } else {
          outL[i] = 0.0;
          outR[i] = 0.0;
        }
      }
    }

    return true;
  }
}

registerProcessor('pitch-shift-processor', PitchShiftProcessor);
