"""DSP parity tests. Run with the dev venv (needs torch):
    dev\\venv\\Scripts\\python.exe tests\\test_dsp.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import dsp  # noqa: E402


def test_stft_matches_torch():
    import torch
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 176400)).astype(np.float32) * 0.1
    ref = torch.stft(torch.from_numpy(x), n_fft=2048, hop_length=512, win_length=2048,
                     window=torch.hann_window(2048), center=True, return_complex=True).numpy()
    ours = dsp.stft(x)
    assert ours.shape == ref.shape, (ours.shape, ref.shape)
    err = np.abs(ours - ref).max()
    print("stft max err", err)
    assert err < 1e-3
    back = dsp.istft(ours, 176400)
    tback = torch.istft(torch.from_numpy(ref), n_fft=2048, hop_length=512, win_length=2048,
                        window=torch.hann_window(2048), center=True, length=176400).numpy()
    print("istft vs torch", np.abs(back - tback).max(), "roundtrip", np.abs(back - x).max())
    assert np.abs(back - tback).max() < 1e-4
    assert np.abs(back - x).max() < 1e-4


def test_overlap_add_identity():
    rng = np.random.default_rng(1)
    for n in (1000, 50_000, 176400, 500_123):
        x = rng.standard_normal((2, n)).astype(np.float32)
        for ov in (1, 2, 4):
            y = dsp.overlap_add(x, 44100, ov, lambda c: c[None], 1)[0]
            err = np.abs(y - x).max()
            assert err < 1e-5, (n, ov, err)
    print("overlap_add identity ok")


if __name__ == "__main__":
    test_overlap_add_identity()
    test_stft_matches_torch()
    print("OK")
