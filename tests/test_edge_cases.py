"""Tests for CPU-only inference, Unicode/spaced paths, and mid-inference cancellation."""
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import audio, runners, separator  # noqa: E402


def main():
    d = ROOT / "tmp" / "Spaced Folder 日本語"
    d.mkdir(parents=True, exist_ok=True)
    try:
        t = np.arange(44100 * 5, dtype=np.float32) / 44100.0
        mix = np.stack([0.2 * np.sin(2 * np.pi * 60 * t) + 0.15 * np.sin(2 * np.pi * 440 * t)] * 2, axis=0)
        p = d / "my song — bass test.wav"
        sf.write(str(p), mix.T, 44100, subtype="FLOAT")

        # 1. CPU-only separation on Unicode/spaced path
        dec = audio.decode(p)
        res = separator.separate_audio(dec, preset="fast", device_id="cpu")
        assert res["providers"] == ["CPU"], res["providers"]
        recon = float(np.max(np.abs(res["stems"]["bass"] + res["stems"]["drums"] + res["stems"]["other"] - dec)))
        assert recon < 1e-5, recon
        print(f"CPU-only + Unicode path OK in {res['elapsed']:.2f}s (recon err {recon:.2e})")

        # 2. Cancellation mid-inference
        calls = [0]

        def cancel_after_one():
            calls[0] += 1
            return calls[0] > 1

        try:
            separator.separate_audio(dec, preset="high", device_id="auto", cancel=cancel_after_one)
            raise AssertionError("Should have been cancelled")
        except runners.Cancelled:
            print("Cancellation mid-inference OK")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("ALL EDGE-CASE TESTS PASSED")


if __name__ == "__main__":
    main()
