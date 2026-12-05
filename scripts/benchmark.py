"""Repeatable separation quality & performance benchmark on MUSDB18-HQ.

Evaluates:
  - Bass SDR (dB)
  - Drums SDR (dB)
  - Bass-free backing track SDR (X - B_hat vs X - B_true)
  - Residual bass bleed (dB of true bass energy remaining in X - B_hat; lower is better)
  - Drum-free backing track SDR (X - D_hat vs X - D_true)
  - Remaining-instruments ("other" = vocals+other) SDR: residual (X - B - D) vs direct sum
  - Processing time, realtime factor, and peak process RSS (MB)

Usage:
    .venv\\Scripts\\python.exe scripts\\benchmark.py --data dev\\data\\musdb18hq\\test --tracks 8 --seconds 30
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import audio, hardware, runners, separator  # noqa: E402


def sdr_db(est: np.ndarray, ref: np.ndarray, eps: float = 1e-8) -> float:
    """Global Signal-to-Distortion Ratio in dB (matching ZFTurbo/MSST cSDR)."""
    num = float(np.sum(ref.astype(np.float64) ** 2))
    den = float(np.sum((ref.astype(np.float64) - est.astype(np.float64)) ** 2))
    if num < eps:
        return float("nan")
    return 10.0 * np.log10((num + eps) / (den + eps))


def residual_bleed_db(backing_est: np.ndarray, target_ref: np.ndarray, eps: float = 1e-10) -> float:
    """Measure how much of ``target_ref`` (e.g. true bass) leaks into ``backing_est`` (e.g. X - B_hat).

    Projects ``backing_est`` onto ``target_ref`` and reports the ratio of projected
    energy to true target energy in dB (e.g. -25 dB means 99.7% of bass energy removed;
    lower / more negative is better).
    """
    t = target_ref.astype(np.float64)
    b = backing_est.astype(np.float64)
    t_pow = float(np.sum(t * t))
    if t_pow < eps:
        return float("nan")
    proj = float(np.sum(b * t)) / t_pow
    # Energy of the component of backing_est parallel to target_ref relative to target_ref
    bleed_ratio = proj * proj
    return 10.0 * np.log10(max(bleed_ratio, eps))


def load_track_segment(track_dir: Path, seconds: float, offset_frac: float = 0.25) -> dict[str, np.ndarray]:
    """Load (mix, bass, drums, other_all) stereo 44.1 kHz float32 segment from a MUSDB18-HQ track folder."""
    info = sf.info(str(track_dir / "mixture.wav"))
    n_frames = int(min(info.frames, seconds * info.samplerate))
    start = int(max(0, min(info.frames - n_frames, info.frames * offset_frac)))
    out = {}
    for name in ("mixture", "bass", "drums", "vocals", "other"):
        wav, sr = sf.read(str(track_dir / f"{name}.wav"), start=start, frames=n_frames, dtype="float32", always_2d=True)
        assert sr == audio.SR, f"Expected {audio.SR} Hz, got {sr}"
        out[name] = np.ascontiguousarray(wav.T)
    out["backing_nobass"] = out["mixture"] - out["bass"]
    out["backing_nodrums"] = out["mixture"] - out["drums"]
    out["rest"] = out["vocals"] + out["other"]
    return out


def pick_tracks(test_dir: Path, max_tracks: int) -> list[Path]:
    dirs = sorted([p for p in test_dir.iterdir() if p.is_dir() and (p / "mixture.wav").exists()])
    if len(dirs) <= max_tracks:
        return dirs
    # Deterministic evenly spaced sample across alphabetically sorted artists/genres
    idx = np.linspace(0, len(dirs) - 1, max_tracks, dtype=int)
    return [dirs[i] for i in idx]


CONFIGS = {
    "scnet_int8_ov2": {
        "passes": [{"model": "scnet_int8", "overlap": 2, "tta": False, "weights": {"bass": 1.0, "drums": 1.0}}],
        "residual_other": True,
    },
    "scnet_int8_ov4": {
        "passes": [{"model": "scnet_int8", "overlap": 4, "tta": False, "weights": {"bass": 1.0, "drums": 1.0}}],
        "residual_other": True,
    },
    "bsr_fp16_ov2_resid": {
        "passes": [{"model": "bs_roformer_sw_fp16", "overlap": 2, "tta": False, "weights": {"bass": 1.0, "drums": 1.0}}],
        "residual_other": True,
    },
    "bsr_fp16_ov2_direct": {
        "passes": [{"model": "bs_roformer_sw_fp16", "overlap": 2, "tta": False, "weights": {"bass": 1.0, "drums": 1.0}}],
        "residual_other": False,
    },
    "bsr_fp16_ov4": {
        "passes": [{"model": "bs_roformer_sw_fp16", "overlap": 4, "tta": False, "weights": {"bass": 1.0, "drums": 1.0}}],
        "residual_other": True,
    },
    "bsr_fp16_ov4_tta": {
        "passes": [{"model": "bs_roformer_sw_fp16", "overlap": 4, "tta": True, "weights": {"bass": 1.0, "drums": 1.0}}],
        "residual_other": True,
    },
    "htdemucs_ft_bass_drums": {
        "passes": [
            {"model": "htdemucs_ft_bass_fp16", "overlap": 2, "tta": False, "weights": {"bass": 1.0}},
            {"model": "htdemucs_ft_drums_fp16", "overlap": 2, "tta": False, "weights": {"drums": 1.0}},
        ],
        "residual_other": True,
    },
    "ens_bsr75_htd25": {
        "passes": [
            {"model": "bs_roformer_sw_fp16", "overlap": 4, "tta": True, "weights": {"bass": 0.75, "drums": 1.0}},
            {"model": "htdemucs_ft_bass_fp16", "overlap": 2, "tta": False, "weights": {"bass": 0.25}},
        ],
        "residual_other": True,
    },
    "ens_bsr50_htd50": {
        "passes": [
            {"model": "bs_roformer_sw_fp16", "overlap": 2, "tta": False, "weights": {"bass": 0.5, "drums": 1.0}},
            {"model": "htdemucs_ft_bass_fp16", "overlap": 2, "tta": False, "weights": {"bass": 0.5}},
        ],
        "residual_other": True,
    },
    "ens_bsr_htd_drums75_25": {
        "passes": [
            {"model": "bs_roformer_sw_fp16", "overlap": 2, "tta": False, "weights": {"bass": 0.75, "drums": 0.75}},
            {"model": "htdemucs_ft_bass_fp16", "overlap": 2, "tta": False, "weights": {"bass": 0.25}},
            {"model": "htdemucs_ft_drums_fp16", "overlap": 2, "tta": False, "weights": {"drums": 0.25}},
        ],
        "residual_other": True,
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="MUSDB18-HQ test directory")
    ap.add_argument("--tracks", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS.keys()))
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "results.json")
    args = ap.parse_args()

    tracks = pick_tracks(args.data, args.tracks)
    print(f"Benchmarking {len(args.configs)} configs on {len(tracks)} tracks ({args.seconds:.0f}s each):")
    for t in tracks:
        print(f"  - {t.name}")

    # Pre-load segments so I/O isn't mixed into inference timing
    segments = [(t.name, load_track_segment(t, args.seconds)) for t in tracks]
    proc = psutil.Process()
    results = {}

    for cname in args.configs:
        cfg = CONFIGS[cname]
        per_track = []
        peak_rss_mb = 0.0
        t_cfg = time.perf_counter()
        for tname, seg in segments:
            res = separator.separate_audio(
                seg["mixture"],
                device_id=args.device,
                preset_override=cfg,
            )
            rss_mb = proc.memory_info().rss / (1024 * 1024)
            peak_rss_mb = max(peak_rss_mb, rss_mb)
            stems = res["stems"]
            nobass_est = seg["mixture"] - stems["bass"]
            nodrums_est = seg["mixture"] - stems["drums"]
            m = {
                "track": tname,
                "bass_sdr": sdr_db(stems["bass"], seg["bass"]),
                "drums_sdr": sdr_db(stems["drums"], seg["drums"]),
                "nobass_sdr": sdr_db(nobass_est, seg["backing_nobass"]),
                "bass_bleed_db": residual_bleed_db(nobass_est, seg["bass"]),
                "nodrums_sdr": sdr_db(nodrums_est, seg["backing_nodrums"]),
                "rest_sdr": sdr_db(stems["other"], seg["rest"]),
                "elapsed": res["elapsed"],
                "providers": res["providers"],
            }
            per_track.append(m)
            gc.collect()

        def med(key):
            vals = [x[key] for x in per_track if not np.isnan(x[key])]
            return float(np.median(vals)) if vals else float("nan")

        def avg(key):
            vals = [x[key] for x in per_track if not np.isnan(x[key])]
            return float(np.mean(vals)) if vals else float("nan")

        summary = {
            "bass_sdr_med": med("bass_sdr"),
            "drums_sdr_med": med("drums_sdr"),
            "nobass_sdr_med": med("nobass_sdr"),
            "bass_bleed_db_med": med("bass_bleed_db"),
            "nodrums_sdr_med": med("nodrums_sdr"),
            "rest_sdr_med": med("rest_sdr"),
            "avg_sec_per_seg": avg("elapsed"),
            "rtf": avg("elapsed") / args.seconds,
            "peak_rss_mb": peak_rss_mb,
            "providers": per_track[0]["providers"],
            "tracks": per_track,
        }
        results[cname] = summary
        print(
            f"{cname:24s} | bass={summary['bass_sdr_med']:5.2f} dB | drums={summary['drums_sdr_med']:5.2f} dB | "
            f"noBass={summary['nobass_sdr_med']:5.2f} dB | bleed={summary['bass_bleed_db_med']:6.2f} dB | "
            f"rest={summary['rest_sdr_med']:5.2f} dB | {summary['avg_sec_per_seg']:5.1f}s (RTF {summary['rtf']:.2f}) | "
            f"RSS {peak_rss_mb:.0f} MB",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
