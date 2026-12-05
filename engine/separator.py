"""Core separation pipeline: preset execution, ensemble blending, TTA,
mixture-consistent residual calculation, and CLI entry point.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio, dsp, hardware, runners

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "models"
PERF_FILE = ROOT / "cache" / "perf.json"

# Baseline per-chunk timings measured on RTX 4070 SUPER (DirectML) & i9-13900 (CPU).
BASELINE_PERF = {
    "scnet_int8": {"gpu_chunk": 0.29, "gpu_load": 3.8, "cpu_chunk": 0.96, "cpu_load": 0.3},
    "bs_roformer_sw_fp16": {"gpu_chunk": 0.61, "gpu_load": 2.8, "cpu_chunk": 5.40, "cpu_load": 1.8},
    "htdemucs_ft_bass_fp16": {"gpu_chunk": 1.28, "gpu_load": 3.6, "cpu_chunk": 1.28, "cpu_load": 3.6},
}


def _load_perf_cache() -> dict:
    try:
        if PERF_FILE.is_file():
            return json.loads(PERF_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _record_perf(model_id: str, device_id: str, sec_per_chunk: float) -> None:
    if sec_per_chunk <= 0 or sec_per_chunk > 300:
        return
    try:
        PERF_FILE.parent.mkdir(parents=True, exist_ok=True)
        data = _load_perf_cache()
        key = f"{model_id}|{device_id}"
        prev = data.get(key)
        # Exponential moving average so repeated runs refine accuracy
        data[key] = round(sec_per_chunk if prev is None else 0.5 * prev + 0.5 * sec_per_chunk, 4)
        PERF_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


def estimate_time(
    duration_sec: float,
    preset: str = "high",
    device_id: str | None = "auto",
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> dict:
    """Estimate separation wall-clock time in seconds for ``duration_sec`` on ``device_id``."""
    duration_sec = max(1.0, float(duration_sec))
    manifest = runners.load_manifest(model_dir)
    pcfg = manifest["presets"].get(preset)
    if pcfg is None:
        raise ValueError(f"Unknown preset: {preset}")

    requested = hardware.resolve_device(device_id)
    perf_cache = _load_perf_cache()
    n_samples = int(duration_sec * audio.SR)
    total_sec = 0.0
    calibrated = True
    pass_notes = []

    for p in pcfg["passes"]:
        mid = p["model"]
        spec = manifest["models"][mid]
        eff_dev, _ = _select_device_for_model(spec, requested)
        is_gpu = eff_dev["type"] == "gpu"
        overlap = int(p.get("overlap", 2))
        tta_mult = 2 if p.get("tta", False) else 1
        _, starts = dsp.chunk_plan(n_samples, int(spec["chunk_samples"]), overlap)
        n_chunks = len(starts) * tta_mult

        base = BASELINE_PERF.get(mid, {"gpu_chunk": 0.7, "gpu_load": 3.0, "cpu_chunk": 3.0, "cpu_load": 2.0})
        load_s = base["gpu_load"] if is_gpu else base["cpu_load"]
        cached = perf_cache.get(f"{mid}|{eff_dev['id']}")
        if cached is not None:
            sec_per_chunk = float(cached)
        else:
            calibrated = False
            if is_gpu:
                sec_per_chunk = base["gpu_chunk"] * hardware.gpu_time_multiplier(eff_dev)
            else:
                sec_per_chunk = base["cpu_chunk"] * hardware.cpu_time_multiplier()

        pass_sec = load_s + n_chunks * sec_per_chunk
        total_sec += pass_sec
        pass_notes.append({
            "model": spec["name"],
            "device": eff_dev["name"],
            "provider": hardware.pretty(eff_dev["provider"]),
            "chunks": n_chunks,
            "seconds": round(pass_sec, 1),
        })

    return {
        "preset": preset,
        "duration_sec": round(duration_sec, 1),
        "device_name": requested["name"],
        "device_type": requested["type"],
        "estimated_seconds": round(total_sec, 1),
        "calibrated": calibrated,
        "passes": pass_notes,
    }


def _select_device_for_model(spec: dict, requested: dict) -> tuple[dict, str | None]:
    """Return (effective_device, warning_or_none).

    Falls back to CPU if the model is known incompatible with DirectML.
    """
    if requested["provider"] == "DmlExecutionProvider" and not spec.get("dml_compatible", True):
        cpu = hardware.resolve_device("cpu")
        return cpu, f"{spec['name']} uses CPU (DirectML unsupported for this graph)."
    return requested, None


def _run_model_pass(
    runner: runners.ModelRunner,
    mix: np.ndarray,
    overlap: int,
    tta: bool,
    device: dict,
    on_status: Callable[[dict], None] | None,
    cancel: Callable[[], bool] | None,
    pass_idx: int,
    n_passes: int,
) -> tuple[dict[str, np.ndarray], str, list[str]]:
    """Load model, run inference (optionally with stereo-flip TTA), unload.

    Handles GPU OOM by automatically retrying on CPU.
    """
    warnings: list[str] = []
    eff_dev, warn = _select_device_for_model(runner.spec, device)
    if warn:
        warnings.append(warn)

    def emit(stage: str, chunk: int = 0, total_chunks: int = 0, provider: str = ""):
        if on_status:
            on_status({
                "stage": stage,
                "model": runner.spec["name"],
                "model_id": runner.id,
                "provider": provider or hardware.pretty(eff_dev["provider"]),
                "device_name": eff_dev["name"],
                "pass_index": pass_idx + 1,
                "total_passes": n_passes,
                "chunk": chunk,
                "total_chunks": total_chunks,
            })

    def execute_on(dev: dict) -> tuple[dict[str, np.ndarray], str]:
        emit("loading_model", provider=hardware.pretty(dev["provider"]))
        runner.load(dev)
        active = hardware.pretty(runner.active_provider)
        sub_runs = 2 if tta else 1

        def make_prog(sub_idx: int):
            def _p(i: int, n: int):
                emit("separating", chunk=sub_idx * n + i, total_chunks=sub_runs * n, provider=active)
            return _p

        t_inf = time.perf_counter()
        stems = runner.separate(mix, overlap=overlap, progress=make_prog(0), cancel=cancel)
        if tta:
            flipped = mix[::-1].copy()
            stems_f = runner.separate(flipped, overlap=overlap, progress=make_prog(1), cancel=cancel)
            for k in stems:
                stems[k] = 0.5 * (stems[k] + stems_f[k][::-1])
        dt_inf = time.perf_counter() - t_inf
        _, starts = dsp.chunk_plan(mix.shape[1], runner.chunk, overlap)
        n_chunks = max(1, len(starts) * sub_runs)
        _record_perf(runner.id, dev["id"], dt_inf / n_chunks)
        return stems, active

    try:
        try:
            stems, active = execute_on(eff_dev)
        except runners.Cancelled:
            raise
        except Exception as e:
            if eff_dev["provider"] != "CPUExecutionProvider":
                warnings.append(f"GPU inference failed for {runner.spec['name']} ({type(e).__name__}); fell back to CPU.")
                runner.unload()
                eff_dev = hardware.resolve_device("cpu")
                stems, active = execute_on(eff_dev)
            else:
                raise
    finally:
        runner.unload()
        gc.collect()

    return stems, active, warnings


def separate_audio(
    mix: np.ndarray,
    preset: str = "high",
    device_id: str | None = "auto",
    model_dir: Path = DEFAULT_MODEL_DIR,
    on_status: Callable[[dict], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    preset_override: dict | None = None,
) -> dict:
    """Run full separation pipeline on stereo 44.1 kHz float32 ``mix`` (2, N).

    Returns::
        {
            "stems": {"bass": (2, N), "drums": (2, N), "other": (2, N)},
            "providers": [...],
            "models": [...],
            "warnings": [...],
            "elapsed": float,
        }
    """
    t0 = time.perf_counter()
    manifest = runners.load_manifest(model_dir)
    pcfg = preset_override or manifest["presets"].get(preset)
    if pcfg is None:
        raise ValueError(f"Unknown preset: {preset}")

    requested_dev = hardware.resolve_device(device_id)
    passes = pcfg["passes"]
    n_passes = len(passes)

    accum = {"bass": np.zeros_like(mix), "drums": np.zeros_like(mix)}
    wsum = {"bass": 0.0, "drums": 0.0}
    direct_other = None
    providers_used: list[str] = []
    models_used: list[str] = []
    warnings: list[str] = []

    for idx, p in enumerate(passes):
        if cancel and cancel():
            raise runners.Cancelled()
        spec = manifest["models"][p["model"]]
        runner = runners.make_runner(spec, model_dir)
        if not runner.path.exists():
            raise FileNotFoundError(f"Missing model file: {runner.path}. Run setup or download models first.")
        stems, active, warns = _run_model_pass(
            runner=runner,
            mix=mix,
            overlap=int(p.get("overlap", 2)),
            tta=bool(p.get("tta", False)),
            device=requested_dev,
            on_status=on_status,
            cancel=cancel,
            pass_idx=idx,
            n_passes=n_passes,
        )
        providers_used.append(active)
        models_used.append(spec["name"])
        warnings.extend(warns)

        for target, w in p.get("weights", {}).items():
            if target in stems and w > 0:
                accum[target] += stems[target] * float(w)
                wsum[target] += float(w)

        if not pcfg.get("residual_other", True) and direct_other is None:
            # Sum all non-bass, non-drum predicted stems from the first multi-stem model
            rem_keys = [k for k in stems if k not in ("bass", "drums")]
            if rem_keys:
                direct_other = sum(stems[k] for k in rem_keys)

    bass = accum["bass"] / max(wsum["bass"], 1e-8)
    drums = accum["drums"] / max(wsum["drums"], 1e-8)
    if pcfg.get("residual_other", True) or direct_other is None:
        other = mix - bass - drums
    else:
        other = direct_other

    return {
        "stems": {
            "bass": np.ascontiguousarray(bass, dtype=np.float32),
            "drums": np.ascontiguousarray(drums, dtype=np.float32),
            "other": np.ascontiguousarray(other, dtype=np.float32),
        },
        "providers": providers_used,
        "models": models_used,
        "warnings": warnings,
        "elapsed": time.perf_counter() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="BassLab CLI stem separator")
    ap.add_argument("input", type=Path, help="Input audio/video file")
    ap.add_argument("out_dir", type=Path, help="Output directory for bass/drums/other WAVs")
    ap.add_argument("--preset", default="high", choices=["fast", "high", "max"])
    ap.add_argument("--device", default="auto", help="auto, cpu, gpu, or device id (e.g. dml:0)")
    ap.add_argument("--format", default="wav", choices=["wav", "flac"])
    args = ap.parse_args()

    print(f"Decoding {args.input} ...")
    mix = audio.decode(args.input)
    print(f"  {mix.shape[1] / audio.SR:.2f}s stereo @ {audio.SR} Hz")

    def on_status(s):
        if s["stage"] == "loading_model":
            print(f"  [pass {s['pass_index']}/{s['total_passes']}] Loading {s['model']} on {s['provider']} ...")
        elif s["stage"] == "separating":
            print(f"\r  [pass {s['pass_index']}/{s['total_passes']}] {s['model']} ({s['provider']}): "
                  f"chunk {s['chunk']}/{s['total_chunks']}", end="", flush=True)
            if s["chunk"] == s["total_chunks"]:
                print()

    res = separate_audio(mix, preset=args.preset, device_id=args.device, on_status=on_status)
    for w in res["warnings"]:
        print(f"  WARNING: {w}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, wav in res["stems"].items():
        p = args.out_dir / f"{name}.{args.format}"
        audio.write_audio(p, wav, fmt=args.format)
        print(f"  wrote {p}")

    # Verify mixture reconstruction
    recon_err = float(np.max(np.abs((res["stems"]["bass"] + res["stems"]["drums"] + res["stems"]["other"]) - mix)))
    print(f"Done in {res['elapsed']:.2f}s (reconstruction max abs err: {recon_err:.2e})")


if __name__ == "__main__":
    main()
