"""Build distributable ZIP archive(s) for BassLab into dist/."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = ROOT / "dist"

INCLUDE_FILES = [
    "app.py",
    "setup.py",
    "requirements.txt",
    "start.bat",
    "start.sh",
    "README.md",
    "ARCHITECTURE.md",
    "FINDINGS.md",
    "LICENSES.md",
    "AGENTS.md",
    "models/manifest.json",
]

INCLUDE_DIRS = ["engine", "static", "scripts"]


def build_zip(with_models: bool = False, with_wheels: bool = False) -> Path:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    if with_models and with_wheels:
        name = "BassLab-windows-ready.zip"
    elif with_models:
        name = "BassLab-with-models.zip"
    else:
        name = "BassLab-portable.zip"
    out_path = DIST_DIR / name

    wheel_tmp = ROOT / "tmp" / "wheelhouse_build"
    if with_wheels:
        if wheel_tmp.exists():
            shutil.rmtree(wheel_tmp)
        wheel_tmp.mkdir(parents=True, exist_ok=True)
        print("Downloading Windows Python wheels for offline-ready bundle...")
        r = subprocess.run(
            [sys.executable, "-m", "pip", "download", "--disable-pip-version-check",
             "-d", str(wheel_tmp), "-r", str(ROOT / "requirements.txt")],
            check=False,
        )
        if r.returncode != 0:
            shutil.rmtree(wheel_tmp, ignore_errors=True)
            raise RuntimeError("pip download failed while building wheelhouse.")

    try:
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for rel in INCLUDE_FILES:
                p = ROOT / rel
                if p.is_file():
                    zf.write(p, arcname=f"BassLab/{rel}")

            for d in INCLUDE_DIRS:
                for p in (ROOT / d).rglob("*"):
                    if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                        if p.name == "benchmark.py":
                            continue
                        rel = p.relative_to(ROOT).as_posix()
                        zf.write(p, arcname=f"BassLab/{rel}")

            if with_models:
                with open(ROOT / "models" / "manifest.json", encoding="utf-8") as f:
                    manifest = json.load(f)
                active = {p["model"] for pcfg in manifest["presets"].values() for p in pcfg["passes"]}
                for mid in sorted(active):
                    mf = manifest["models"][mid]["file"]
                    p = ROOT / "models" / mf
                    if p.is_file():
                        zf.write(p, arcname=f"BassLab/models/{mf}", compress_type=zipfile.ZIP_STORED)

            if with_wheels:
                for whl in sorted(wheel_tmp.glob("*.whl")):
                    zf.write(whl, arcname=f"BassLab/wheels/{whl.name}", compress_type=zipfile.ZIP_STORED)
    finally:
        if with_wheels and wheel_tmp.exists():
            shutil.rmtree(wheel_tmp, ignore_errors=True)

    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Created {out_path} ({mb:.1f} MB)")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-models", action="store_true", help="Bundle active ONNX models inside the ZIP")
    ap.add_argument("--ready", action="store_true", help="Bundle models + Python wheels for minimal/offline setup")
    args = ap.parse_args()
    build_zip(with_models=args.with_models or args.ready, with_wheels=args.ready)


if __name__ == "__main__":
    main()
