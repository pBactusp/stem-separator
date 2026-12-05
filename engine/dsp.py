"""NumPy signal-processing helpers shared by all model runners.

The STFT/iSTFT here reproduce ``torch.stft`` / ``torch.istft`` with
``center=True, pad_mode='reflect', window=hann (periodic), normalized=False``,
which is what BS-RoFormer (and most MSST models) use internally. Parity with
torch is checked in ``tests/test_dsp.py``.
"""
from __future__ import annotations

import numpy as np


def hann(n: int) -> np.ndarray:
    """Periodic Hann window (same as torch.hann_window(n))."""
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype(np.float32)


def stft(x: np.ndarray, n_fft: int = 2048, hop: int = 512,
         window: str = "hann", normalized: bool = False) -> np.ndarray:
    """x: (..., samples) float32 -> complex64 (..., n_fft//2+1, frames)."""
    pad = n_fft // 2
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    x2 = np.pad(x2, ((0, 0), (pad, pad)), mode="reflect")
    n_frames = 1 + (x2.shape[-1] - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    win = hann(n_fft) if window == "hann" else np.ones(n_fft, dtype=np.float32)
    frames = x2[:, idx] * win  # (B, frames, n_fft)
    spec = np.fft.rfft(frames, axis=-1).astype(np.complex64)  # (B, frames, F)
    if normalized:
        spec /= np.float32(np.sqrt(n_fft))
    spec = np.swapaxes(spec, -1, -2)
    return spec.reshape(*lead, spec.shape[-2], spec.shape[-1])


def istft(spec: np.ndarray, length: int, n_fft: int = 2048, hop: int = 512,
          window: str = "hann", normalized: bool = False) -> np.ndarray:
    """spec: complex (..., F, frames) -> float32 (..., length)."""
    lead = spec.shape[:-2]
    s2 = spec.reshape(-1, spec.shape[-2], spec.shape[-1])
    if normalized:
        s2 = s2 * np.float32(np.sqrt(n_fft))
    n_frames = s2.shape[-1]
    win = hann(n_fft) if window == "hann" else np.ones(n_fft, dtype=np.float32)
    frames = np.fft.irfft(np.swapaxes(s2, -1, -2), n=n_fft, axis=-1).astype(np.float32)
    frames *= win
    total = n_fft + hop * (n_frames - 1)
    out = np.zeros((s2.shape[0], total), dtype=np.float32)
    env = np.zeros(total, dtype=np.float32)
    wsq = win * win
    for t in range(n_frames):
        s = t * hop
        out[:, s:s + n_fft] += frames[:, t]
        env[s:s + n_fft] += wsq
    pad = n_fft // 2
    out = out[:, pad:pad + length]
    env = env[pad:pad + length]
    out /= np.where(env > 1e-11, env, 1.0)
    if out.shape[-1] < length:
        out = np.pad(out, ((0, 0), (0, length - out.shape[-1])))
    return out.reshape(*lead, length)


def chunk_plan(length: int, chunk: int, overlap: int) -> tuple[int, list[int]]:
    """Return (border, starts) for overlap-add over a reflect-padded signal.

    ``overlap`` is the number of chunks covering each sample (MSST
    ``num_overlap``): step = chunk // overlap.
    """
    step = max(1, chunk // max(1, overlap))
    border = chunk - step
    padded = length + 2 * border
    starts = list(range(0, max(1, padded - border), step))
    # drop starts that would only cover the trailing border
    starts = [s for s in starts if s < border + length]
    return border, starts


def fade_window(chunk: int, fade: int, first: bool, last: bool) -> np.ndarray:
    w = np.ones(chunk, dtype=np.float32)
    if fade > 0:
        if not first:
            w[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        if not last:
            w[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return w


def overlap_add(mix: np.ndarray, chunk: int, overlap: int, fn, n_out: int,
                progress=None, fade_frac: float = 0.1) -> np.ndarray:
    """Generic chunked processing.

    mix: (channels, samples). fn(chunk_audio (C, chunk)) -> (n_out, C, chunk).
    Returns (n_out, channels, samples). ``progress(i, n)`` is called after each
    chunk and may raise to cancel.
    """
    ch, length = mix.shape
    border, starts = chunk_plan(length, chunk, overlap)
    if border > 0 and length > border + 1:
        padded = np.pad(mix, ((0, 0), (border, border)), mode="reflect")
    else:
        padded = np.pad(mix, ((0, 0), (border, border)))
    total = padded.shape[1]
    out = np.zeros((n_out, ch, total), dtype=np.float32)
    weight = np.zeros(total, dtype=np.float32)
    fade = int(chunk * fade_frac) if overlap > 1 else 0
    n = len(starts)
    for k, s in enumerate(starts):
        part = padded[:, s:s + chunk]
        clen = part.shape[1]
        if clen < chunk:
            mode = "reflect" if clen > chunk // 2 else "constant"
            part = np.pad(part, ((0, 0), (0, chunk - clen)), mode=mode)
        y = fn(np.ascontiguousarray(part, dtype=np.float32))
        w = fade_window(chunk, fade, first=(k == 0), last=(k == n - 1))[:clen]
        out[:, :, s:s + clen] += y[:, :, :clen] * w
        weight[s:s + clen] += w
        if progress:
            progress(k + 1, n)
    out /= np.maximum(weight, 1e-8)
    return out[:, :, border:border + length]
