"""Download and SHA-256 verify BassLab ONNX models listed in models/manifest.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest().lower()


def download_file(url: str, dest: Path, expected_size: int | None = None) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "BassLab/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or expected_size or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 18)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = 100.0 * done / total
                print(f"\r  {done / 1e6:6.1f} / {total / 1e6:6.1f} MB ({pct:5.1f}%)", end="", flush=True)
    print()
    tmp.replace(dest)


def required_models(manifest: dict, presets: list[str] | None = None, include_all: bool = False) -> list[dict]:
    if include_all:
        return list(manifest["models"].values())
    wanted = set()
    for pid, pcfg in manifest["presets"].items():
        if presets and pid not in presets:
            continue
        for p in pcfg["passes"]:
            wanted.add(p["model"])
    return [manifest["models"][m] for m in wanted]


def ensure_models(presets: list[str] | None = None, include_all: bool = False, yes: bool = False) -> bool:
    with open(MODELS_DIR / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    specs = required_models(manifest, presets=presets, include_all=include_all)

    missing = []
    for s in specs:
        p = MODELS_DIR / s["file"]
        if not p.is_file():
            missing.append(s)
        elif s.get("sha256"):
            got = sha256_file(p)
            if got != s["sha256"].lower():
                print(f"Checksum mismatch for {s['file']} (re-downloading).")
                missing.append(s)

    if not missing:
        print("All required AI models are present and verified.")
        return True

    total_mb = sum(s["size_bytes"] for s in missing) / (1024 * 1024)
    print(f"\nMissing {len(missing)} AI model(s) ({total_mb:.1f} MB total):")
    for s in missing:
        print(f"  - {s['name']} ({s['size_bytes'] / (1024 * 1024):.1f} MB)")

    if not yes:
        ans = input("\nDownload missing models now? [Y/n]: ").strip().lower()
        if ans and ans not in ("y", "yes"):
            print("Download skipped. Some presets will be unavailable until models are downloaded.")
            return False

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for s in missing:
        dest = MODELS_DIR / s["file"]
        print(f"\nDownloading {s['name']} ...")
        download_file(s["url"], dest, s.get("size_bytes"))
        if s.get("sha256"):
            print("  Verifying SHA-256 checksum...", end=" ", flush=True)
            got = sha256_file(dest)
            if got != s["sha256"].lower():
                dest.unlink(missing_ok=True)
                raise RuntimeError(f"Checksum verification failed for {s['file']}!")
            print("OK")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Download BassLab ONNX models")
    ap.add_argument("--presets", nargs="*", choices=["fast", "high", "max"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("-y", "--yes", action="store_true")
    args = ap.parse_args()
    ok = ensure_models(presets=args.presets, include_all=args.all, yes=args.yes)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
