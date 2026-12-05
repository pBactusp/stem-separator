"""First-run automatic setup for BassLab (invoked by start.bat / start.sh)."""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
REQ_FILE = ROOT / "requirements.txt"
MARKER = VENV_DIR / ".deps_sha256"


def venv_python() -> Path:
    return VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def req_hash() -> str:
    return hashlib.sha256(REQ_FILE.read_bytes()).hexdigest()


def ensure_venv() -> Path:
    py = venv_python()
    if not py.is_file():
        print("Creating local Python virtual environment (.venv)...")
        venv.create(str(VENV_DIR), with_pip=True)
    return py


def ensure_deps(py: Path) -> None:
    want = req_hash()
    if MARKER.is_file() and MARKER.read_text(encoding="utf-8").strip() == want:
        return
    print("Installing BassLab Python dependencies (first run only)...")
    cmd = [str(py), "-m", "pip", "install", "--disable-pip-version-check"]
    wheels_dir = ROOT / "wheels"
    if wheels_dir.is_dir():
        cmd.extend(["--find-links", str(wheels_dir)])
    cmd.extend(["-r", str(REQ_FILE)])
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise RuntimeError("Dependency installation failed. Check your internet connection and try again.")
    MARKER.write_text(want, encoding="utf-8")


def main() -> None:
    if sys.version_info < (3, 10):
        print(f"ERROR: BassLab requires Python 3.10 or newer (found {sys.version.split()[0]}).")
        sys.exit(1)

    ap = argparse.ArgumentParser()
    ap.add_argument("-y", "--yes", action="store_true", help="Auto-approve model downloads")
    args = ap.parse_args()

    py = ensure_venv()
    ensure_deps(py)

    cmd = [str(py), str(ROOT / "scripts" / "download_models.py")]
    if args.yes:
        cmd.append("--yes")
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print("Warning: some models are missing; only presets with downloaded models will be active.")


if __name__ == "__main__":
    main()
