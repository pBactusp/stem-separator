"""Report BassLab's installed disk footprint (excluding dev/, cache/, output/, tmp/, dist/)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_TOP = {".git", "dev", "cache", "output", "tmp", "dist", "benchmarks", "tests", "__pycache__"}


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def fmt_mb(n: int) -> str:
    return f"{n / (1024 * 1024):8.1f} MB"


def main() -> None:
    with open(ROOT / "models" / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    active_model_files = set()
    for pcfg in manifest["presets"].values():
        for p in pcfg["passes"]:
            active_model_files.add(manifest["models"][p["model"]]["file"])

    rows: list[tuple[str, int]] = []
    # Active models individually
    for mf in sorted(active_model_files):
        p = ROOT / "models" / mf
        rows.append((f"models/{mf}", p.stat().st_size if p.is_file() else 0))

    # Optional/unused models (if any)
    extra_models = 0
    for p in (ROOT / "models").glob("*.onnx"):
        if p.name not in active_model_files:
            extra_models += p.stat().st_size

    venv_bytes = dir_size(ROOT / ".venv")
    rows.append((".venv (Python runtime deps + bundled FFmpeg/PyAV + yt-dlp)", venv_bytes))

    tools_bytes = dir_size(ROOT / "tools")
    if tools_bytes:
        rows.append(("tools/", tools_bytes))

    app_bytes = 0
    for item in ROOT.iterdir():
        if item.name in EXCLUDED_TOP or item.name in (".venv", "models", "tools"):
            continue
        app_bytes += dir_size(item)
    app_bytes += (ROOT / "models" / "manifest.json").stat().st_size
    rows.append(("Application source, scripts & frontend assets", app_bytes))

    total = sum(sz for _, sz in rows)
    print("BassLab Installed Size Breakdown (excluding user Python & song cache):")
    print("-" * 78)
    for label, sz in rows:
        print(f"  {label:<60s} {fmt_mb(sz)}")
    print("-" * 78)
    print(f"  {'TOTAL INSTALLED FOOTPRINT':<60s} {fmt_mb(total)} ({total / (1024**3):.3f} GB)")
    if extra_models:
        print(f"  (Note: {extra_models / (1024**2):.1f} MB of unused candidate models in models/ excluded)")

    # Top packages inside .venv/Lib/site-packages
    sp = ROOT / ".venv" / "Lib" / "site-packages"
    if not sp.exists():
        cands = list((ROOT / ".venv" / "lib").glob("python*/site-packages"))
        sp = cands[0] if cands else sp
    if sp.exists():
        pkg_sizes = sorted(
            ((p.name, dir_size(p)) for p in sp.iterdir() if not p.name.endswith(".dist-info")),
            key=lambda x: -x[1],
        )[:10]
        print("\nLargest Python packages in .venv:")
        for name, sz in pkg_sizes:
            print(f"  {name:<40s} {fmt_mb(sz)}")

    if total > 2 * 1024**3:
        print("\nERROR: Exceeds 2 GB hard limit!")
        sys.exit(1)
    elif total < 1024**3:
        print("\nPASS: Under preferred 1 GB target!")
    else:
        print("\nOK: Under 2 GB hard limit (above 1 GB preferred target).")


if __name__ == "__main__":
    main()
