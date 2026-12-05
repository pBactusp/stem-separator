"""Audio decoding / encoding.

Decoding uses PyAV (pip wheels bundle FFmpeg's libraries for Windows, Linux
and macOS), so no separate FFmpeg executable is needed. Output is always
float32 stereo at 44.1 kHz, the rate every bundled model was trained on.
"""
from __future__ import annotations

import hashlib
import io
import os
import zipfile
from pathlib import Path

import numpy as np

SR = 44100
MAX_SECONDS = 30 * 60  # refuse absurdly long inputs (memory)


class AudioError(Exception):
    pass


def probe(path: str | os.PathLike) -> dict:
    import av
    try:
        with av.open(str(path)) as c:
            streams = [s for s in c.streams if s.type == "audio"]
            if not streams:
                raise AudioError("The file contains no audio track.")
            s = streams[0]
            dur = None
            if s.duration is not None and s.time_base is not None:
                dur = float(s.duration * s.time_base)
            elif c.duration is not None:
                dur = c.duration / 1_000_000
            title = (c.metadata or {}).get("title") or (s.metadata or {}).get("title")
            return {
                "duration": dur,
                "sample_rate": s.rate,
                "channels": s.channels,
                "codec": s.codec_context.name,
                "title": title,
            }
    except AudioError:
        raise
    except Exception as e:  # av.error.* are diverse
        raise AudioError(f"Could not read this file as audio/video ({e.__class__.__name__}).") from e


def decode(path: str | os.PathLike, progress=None, cancel=None) -> np.ndarray:
    """Decode any FFmpeg-readable audio/video file -> float32 (2, n) @ 44.1 kHz."""
    import av
    try:
        container = av.open(str(path))
    except Exception as e:
        raise AudioError(f"Could not open file ({e.__class__.__name__}: {e}).") from e
    with container:
        streams = [s for s in container.streams if s.type == "audio"]
        if not streams:
            raise AudioError("The file contains no audio track.")
        stream = streams[0]
        stream.thread_type = "AUTO"
        channels = stream.channels or 2
        # Only change the channel layout when there are >2 channels; mono is
        # duplicated by hand below to avoid FFmpeg's -3 dB centre mix.
        layout = None if channels <= 2 else "stereo"
        rs = av.AudioResampler(format="fltp", layout=layout, rate=SR)
        dur = None
        if stream.duration is not None and stream.time_base is not None:
            dur = float(stream.duration * stream.time_base)
        elif container.duration:
            dur = container.duration / 1_000_000
        parts: list[np.ndarray] = []
        got = 0
        last_pct = -1
        for packet in container.demux(stream):
            for frame in packet.decode():
                for f in rs.resample(frame):
                    a = f.to_ndarray()
                    parts.append(a)
                    got += a.shape[1]
                if got > MAX_SECONDS * SR:
                    raise AudioError(f"Audio is longer than {MAX_SECONDS // 60} minutes.")
            if cancel and cancel():
                raise InterruptedError
            if progress and dur:
                pct = int(100 * got / (dur * SR))
                if pct != last_pct:
                    last_pct = pct
                    progress(min(got / (dur * SR), 1.0))
        for f in rs.resample(None):
            parts.append(f.to_ndarray())
    if not parts:
        raise AudioError("No audio could be decoded from this file.")
    audio = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    if audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)
    elif audio.shape[0] > 2:
        audio = audio[:2]
    if audio.shape[1] < SR // 2:
        raise AudioError("Audio is too short (less than half a second).")
    return np.ascontiguousarray(audio)


def write_audio(path: str | os.PathLike, audio: np.ndarray, fmt: str = "wav",
                subtype: str | None = None) -> None:
    """audio: (2, n) float32. WAV defaults to 32-bit float (no clipping)."""
    import soundfile as sf
    fmt = fmt.lower()
    if fmt == "wav":
        sf.write(str(path), audio.T, SR, format="WAV", subtype=subtype or "FLOAT")
    elif fmt == "flac":
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.0:  # FLAC is integer PCM: avoid hard clipping
            audio = audio / peak
        sf.write(str(path), audio.T, SR, format="FLAC", subtype=subtype or "PCM_24")
    else:
        raise ValueError(fmt)


def encode_bytes(audio: np.ndarray, fmt: str = "wav", subtype: str | None = None) -> bytes:
    buf = io.BytesIO()
    import soundfile as sf
    if fmt == "wav":
        sf.write(buf, audio.T, SR, format="WAV", subtype=subtype or "FLOAT")
    else:
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak
        sf.write(buf, audio.T, SR, format="FLAC", subtype=subtype or "PCM_24")
    return buf.getvalue()


def read_wav(path: str | os.PathLike) -> np.ndarray:
    import soundfile as sf
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SR:
        raise AudioError(f"Unexpected sample rate {sr}")
    return np.ascontiguousarray(data.T)


def pcm_hash(audio: np.ndarray) -> str:
    """Content hash of decoded PCM (independent of container/filename)."""
    h = hashlib.sha256()
    h.update(str(audio.shape).encode())
    q = np.clip(np.round(audio * 32767.0), -32768, 32767).astype("<i2")
    h.update(q.tobytes())
    return h.hexdigest()


def file_hash(path: str | os.PathLike, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
