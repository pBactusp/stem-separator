"""Pure-NumPy BPM, per-beat tracking, downbeat alignment, and key/scale detection.

Runs on separated stems for higher accuracy than full-mix analysis:
  - Beat tracking uses the Drums stem (fallback to full mix if quiet), with a
    fine comb-filter tempo estimate + Ellis (2007) dynamic programming beat
    tracker so the metronome stays locked from start to finish (even across
    long tracks or live-drummer tempo drift).
  - Key/scale uses Bass + Everything Else (excluding drum transients).
"""
from __future__ import annotations

import numpy as np

from . import audio

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Krumhansl-Schmuckler key profiles (major and minor)
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)


def _onset_envelope(mono: np.ndarray, sr: int = audio.SR, n_fft: int = 2048, hop: int = 512) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (full_onset_env, low_kick_env, fps) across the entire track."""
    n = mono.shape[0]
    fps = sr / hop
    if n < n_fft:
        z = np.zeros(1, dtype=np.float64)
        return z, z, fps

    n_frames = 1 + (n - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    band_all = (freqs >= 45.0) & (freqs <= 8000.0)
    band_low = (freqs >= 40.0) & (freqs <= 160.0)

    # Process in blocks of 2048 frames to keep memory tiny on long songs
    env_all = np.zeros(n_frames, dtype=np.float64)
    env_low = np.zeros(n_frames, dtype=np.float64)
    prev_log = None
    block = 2048
    for f0 in range(0, n_frames, block):
        f1 = min(n_frames, f0 + block)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(f0, f1)[:, None]
        mag = np.abs(np.fft.rfft(mono[idx] * win, axis=-1))
        log_mag = np.log1p(10.0 * mag)
        if prev_log is None:
            diff = np.maximum(0.0, np.diff(log_mag, axis=0, prepend=log_mag[:1]))
        else:
            diff = np.maximum(0.0, np.diff(log_mag, axis=0, prepend=prev_log))
        prev_log = log_mag[-1:]
        env_all[f0:f1] = diff[:, band_all].mean(axis=1)
        env_low[f0:f1] = diff[:, band_low].mean(axis=1)

    # Subtract local moving average to sharpen drum transients
    k = max(3, int(round(0.25 * fps)))
    kernel = np.ones(k, dtype=np.float64) / k
    env_all = np.maximum(0.0, env_all - np.convolve(env_all, kernel, mode="same"))
    env_low = np.maximum(0.0, env_low - np.convolve(env_low, kernel, mode="same"))
    return env_all, env_low, fps


def _dp_beat_track(env: np.ndarray, period: float, tightness: float = 120.0) -> np.ndarray:
    """Ellis (2007) dynamic programming beat tracker on onset envelope ``env``.

    Returns sorted array of beat frame indices.
    """
    n = env.size
    if n < 4 or period < 4.0:
        return np.array([], dtype=np.int64)

    # Smooth onset envelope slightly (~20 ms Gaussian) for clean peak locking
    g = np.exp(-0.5 * (np.arange(-3, 4) / 1.4) ** 2)
    g /= g.sum()
    obs = np.convolve(env, g, mode="same")
    std = float(obs.std())
    if std > 1e-9:
        obs = obs / std

    lo = max(1, int(round(0.5 * period)))
    hi = min(n - 1, int(round(2.0 * period)))
    lags = np.arange(lo, hi + 1)
    # Quadratic log-tempo penalty around the nominal period
    penalties = -tightness * (np.log(lags / period) ** 2)

    cumscore = np.copy(obs)
    backlink = np.full(n, -1, dtype=np.int32)
    for t in range(lo, n):
        t_min = max(0, t - hi)
        t_max = t - lo
        seg = cumscore[t_min:t_max + 1]
        # Align penalty slice: lag = t - prev_t
        p_slice = penalties[hi - (t - t_min):hi - (t - t_max) + 1][::-1]
        scores = seg + p_slice
        best_rel = int(np.argmax(scores))
        best_prev = t_min + best_rel
        if scores[best_rel] > 0.0:
            cumscore[t] = obs[t] + scores[best_rel]
            backlink[t] = best_prev

    # Backtrack from the strongest beat near the end of the track
    tail_start = max(0, n - int(round(2.5 * period)))
    cur = tail_start + int(np.argmax(cumscore[tail_start:]))
    beats = []
    while cur >= 0:
        beats.append(cur)
        cur = int(backlink[cur])
    beats.reverse()
    return np.array(beats, dtype=np.int64)


def detect_bpm_and_beats(drums: np.ndarray, mix: np.ndarray | None = None, sr: int = audio.SR) -> dict:
    """Estimate accurate BPM, per-beat timestamps (seconds), and downbeat phase."""
    src = drums.mean(axis=0)
    if float(np.sqrt(np.mean(src * src))) < 0.01 and mix is not None:
        src = mix.mean(axis=0)

    env, env_low, fps = _onset_envelope(src, sr=sr)
    if env.size < int(4 * fps) or float(env.max()) < 1e-6:
        return {"bpm": 120.0, "beat_offset": 0.0, "beats": [], "downbeat_phase": 0}

    # 1. Coarse BPM via FFT autocorrelation (65–185 BPM)
    n = env.size
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    e = env - env.mean()
    f = np.fft.rfft(e, n=nfft)
    ac = np.fft.irfft(f * np.conj(f), n=nfft)[:n]
    if ac[0] <= 0:
        return {"bpm": 120.0, "beat_offset": 0.0, "beats": [], "downbeat_phase": 0}
    ac /= ac[0]

    min_lag = max(1, int(np.floor(60.0 * fps / 185.0)))
    max_lag = min(n // 2, int(np.ceil(60.0 * fps / 65.0)))
    if max_lag <= min_lag + 2:
        return {"bpm": 120.0, "beat_offset": 0.0, "beats": [], "downbeat_phase": 0}

    lags = np.arange(min_lag, max_lag + 1)
    bpms = 60.0 * fps / lags
    scores = np.zeros_like(lags, dtype=np.float64)
    for idx_i, lag in enumerate(lags):
        s = ac[lag]
        if 2 * lag < n:
            s += 0.5 * ac[2 * lag]
        if 3 * lag < n:
            s += 0.25 * ac[3 * lag]
        if 4 * lag < n:
            s += 0.2 * ac[4 * lag]
        prior = np.exp(-0.5 * ((np.log2(bpms[idx_i] / 118.0)) / 0.65) ** 2)
        scores[idx_i] = s * (0.65 + 0.35 * prior)

    best_i = int(np.argmax(scores))
    coarse_bpm = float(bpms[best_i])

    # 2. Fine BPM refinement (0.05 BPM grid around coarse peak using harmonic DFT magnitude)
    cand_bpms = np.linspace(max(60.0, coarse_bpm - 2.0), min(200.0, coarse_bpm + 2.0), 81)
    t_sec = np.arange(n, dtype=np.float64) / fps
    best_bpm = coarse_bpm
    best_mag = -1.0
    for b in cand_bpms:
        freq_hz = b / 60.0
        # Evaluate fundamental + 2nd harmonic of beat frequency across full track
        c1 = np.abs(np.dot(env, np.exp(-2j * np.pi * freq_hz * t_sec)))
        c2 = np.abs(np.dot(env, np.exp(-2j * np.pi * 2.0 * freq_hz * t_sec)))
        m = float(c1 + 0.35 * c2)
        if m > best_mag:
            best_mag = m
            best_bpm = float(b)

    # 3. Dynamic programming beat tracking locked to actual drum transients
    period = 60.0 * fps / best_bpm
    beat_frames = _dp_beat_track(env, period, tightness=140.0)
    beat_times = beat_frames / fps

    # Recompute median BPM from actual tracked beat intervals (captures exact studio tempo)
    if beat_times.size >= 8:
        diffs = np.diff(beat_times)
        valid = diffs[(diffs > 0.25) & (diffs < 1.2)]
        if valid.size >= 4:
            med_period = float(np.median(valid))
            best_bpm = float(np.clip(60.0 / med_period, 60.0, 200.0))

    # 4. Estimate downbeat phase (0..3) using low-frequency kick energy on each beat
    downbeat_phase = 0
    if beat_frames.size >= 8:
        phase_scores = []
        for ph in range(4):
            idxs = beat_frames[ph::4]
            # Average low-band energy in a +-1 frame window around each candidate downbeat
            vals = [float(env_low[max(0, i - 1):min(n, i + 2)].max()) for i in idxs]
            phase_scores.append(float(np.mean(vals)) if vals else 0.0)
        downbeat_phase = int(np.argmax(phase_scores))

    beat_offset = float(beat_times[0]) if beat_times.size else 0.0
    return {
        "bpm": round(best_bpm, 2),
        "beat_offset": round(beat_offset, 4),
        "beats": [round(float(t), 4) for t in beat_times],
        "downbeat_phase": downbeat_phase,
    }


def detect_key(bass: np.ndarray, other: np.ndarray, sr: int = audio.SR) -> dict:
    """Estimate musical key (root 0..11, major/minor) from harmonic stems."""
    harm = 0.6 * bass.mean(axis=0) + 0.4 * other.mean(axis=0)
    n_fft = 8192
    hop = 4096
    n = min(harm.shape[0], 180 * sr)
    if n < n_fft:
        return {"key_root": 0, "key_mode": "major", "key_name": "C major", "key_confidence": 0.0}

    harm = harm[:n]
    n_frames = 1 + (n - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    power = (np.abs(np.fft.rfft(harm[idx] * win, axis=-1)) ** 2).mean(axis=0)

    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mask = (freqs >= 55.0) & (freqs <= 4000.0)
    f_sel = freqs[mask]
    p_sel = power[mask]
    midi = 69.0 + 12.0 * np.log2(f_sel / 440.0)
    pcs = np.round(midi).astype(int) % 12
    chroma = np.zeros(12, dtype=np.float64)
    for pc in range(12):
        chroma[pc] = float(p_sel[pcs == pc].sum())

    if float(chroma.sum()) <= 1e-12:
        return {"key_root": 0, "key_mode": "major", "key_name": "C major", "key_confidence": 0.0}
    chroma /= chroma.sum()

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        a0 = a - a.mean()
        b0 = b - b.mean()
        d = float(np.linalg.norm(a0) * np.linalg.norm(b0))
        return float(np.dot(a0, b0) / d) if d > 1e-12 else 0.0

    best_score = -2.0
    second_score = -2.0
    best_root = 0
    best_mode = "major"
    for root in range(12):
        for mode, prof in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
            shifted = np.roll(prof, root)
            c = corr(chroma, shifted)
            if c > best_score:
                second_score = best_score
                best_score = c
                best_root = root
                best_mode = mode
            elif c > second_score:
                second_score = c

    conf = max(0.0, min(1.0, (best_score - second_score) * 4.0 + 0.5 * max(0.0, best_score)))
    return {
        "key_root": best_root,
        "key_mode": best_mode,
        "key_name": f"{NOTE_NAMES[best_root]} {best_mode}",
        "key_confidence": round(conf, 2),
    }


def analyze_stems(stems: dict[str, np.ndarray], mix: np.ndarray | None = None) -> dict:
    bpm_info = detect_bpm_and_beats(stems["drums"], mix=mix)
    key_info = detect_key(stems["bass"], stems["other"])
    return {**bpm_info, **key_info}
