"""Local filesystem cache for separated stems and song metadata.

Each processed song lives in ``cache/<key>/`` containing:
  - ``bass.wav``, ``drums.wav``, ``other.wav`` (32-bit float WAV, lossless)
  - ``meta.json`` (title, duration, preset, providers, waveform peaks, timestamp)
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np

from . import audio

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = ROOT / "cache"
KEY_RE = re.compile(r"^[0-9a-f]{24}$")


def make_key(pcm_hash: str, pipeline_version: str, preset: str, preset_cfg: dict) -> str:
    h = hashlib.sha256()
    h.update(pcm_hash.encode("utf-8"))
    h.update(b"|")
    h.update(pipeline_version.encode("utf-8"))
    h.update(b"|")
    h.update(preset.encode("utf-8"))
    h.update(b"|")
    h.update(json.dumps(preset_cfg, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:24]


def compute_peaks(wav: np.ndarray, n_bins: int = 1200) -> list[float]:
    """Compute mono peak envelope in [0, 1] for fast frontend waveform rendering."""
    mono = np.mean(np.abs(wav), axis=0)
    n = mono.shape[0]
    if n == 0:
        return []
    bins = min(n_bins, n)
    # Pad so reshape is exact
    step = int(np.ceil(n / bins))
    pad = step * bins - n
    if pad > 0:
        mono = np.pad(mono, (0, pad))
    peaks = mono.reshape(bins, step).max(axis=1)
    # Quantize to 3 decimals to keep meta.json small (~8 KB per stem)
    return [round(float(v), 3) for v in peaks]


class SongCache:
    def __init__(self, cache_dir: Path = DEFAULT_CACHE_DIR):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, key: str) -> Path:
        if not KEY_RE.match(key):
            raise ValueError("Invalid cache key")
        p = (self.dir / key).resolve()
        if not p.is_relative_to(self.dir.resolve()):
            raise ValueError("Invalid cache path")
        return p

    def has(self, key: str) -> bool:
        try:
            d = self._entry_dir(key)
        except ValueError:
            return False
        if not (d / "meta.json").is_file():
            return False
        return all((d / f"{s}.flac").is_file() or (d / f"{s}.wav").is_file() for s in ("bass", "drums", "other"))

    def get_meta(self, key: str) -> dict | None:
        if not self.has(key):
            return None
        with open(self._entry_dir(key) / "meta.json", encoding="utf-8") as f:
            return json.load(f)

    def stem_path(self, key: str, stem: str) -> Path:
        if stem not in ("bass", "drums", "other"):
            raise ValueError(f"Invalid stem: {stem}")
        d = self._entry_dir(key)
        for ext in (".flac", ".wav"):
            p = d / f"{stem}{ext}"
            if p.is_file():
                return p
        raise FileNotFoundError(d / f"{stem}.flac")

    def save(self, key: str, stems: dict[str, np.ndarray], meta: dict) -> dict:
        d = self._entry_dir(key)
        tmp = self.dir / f".tmp_{key}_{int(time.time() * 1000)}"
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            # Keep all 3 stems on a shared gain scale if any sample exceeds [-1, 1]
            peak = max((float(np.max(np.abs(stems[s]))) for s in ("bass", "drums", "other") if stems[s].size), default=0.0)
            scale = (0.999 / peak) if peak > 1.0 else 1.0
            peaks = {}
            for s in ("bass", "drums", "other"):
                wav = stems[s] * scale if scale != 1.0 else stems[s]
                audio.write_audio(tmp / f"{s}.flac", wav, fmt="flac", subtype="PCM_16")
                peaks[s] = compute_peaks(wav)
            full_meta = {
                **meta,
                "key": key,
                "created_at": time.time(),
                "peaks": peaks,
            }
            with open(tmp / "meta.json", "w", encoding="utf-8") as f:
                json.dump(full_meta, f)
            if d.exists():
                shutil.rmtree(d)
            tmp.rename(d)
            return full_meta
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise

    def list_songs(self) -> list[dict]:
        items: list[dict] = []
        for entry in self.dir.iterdir():
            if not entry.is_dir() or not KEY_RE.match(entry.name):
                continue
            mp = entry / "meta.json"
            if not mp.is_file():
                continue
            try:
                with open(mp, encoding="utf-8") as f:
                    m = json.load(f)
                # Omit peaks array in list view for compact payloads
                items.append({k: v for k, v in m.items() if k != "peaks"})
            except Exception:
                continue
        items.sort(key=lambda x: x.get("created_at", 0), reverse=True)
        return items

    def delete(self, key: str) -> bool:
        d = self._entry_dir(key)
        if d.exists():
            shutil.rmtree(d)
            return True
        return False

    def clear_all(self) -> int:
        count = 0
        for entry in list(self.dir.iterdir()):
            if entry.is_dir() and (KEY_RE.match(entry.name) or entry.name.startswith(".tmp_")):
                shutil.rmtree(entry, ignore_errors=True)
                count += 1
        return count

    def total_size_bytes(self) -> int:
        total = 0
        for p in self.dir.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
        return total
