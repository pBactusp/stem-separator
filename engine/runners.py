"""Model runners. Each runner wraps one ONNX file and turns a full-length
stereo mixture into a dict of stems using overlap-add chunking.

Runners do no normalisation of the outputs, so stems stay at the scale of
the input mixture (required for mixture-consistent reconstruction).
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np

from . import dsp, hardware


class Cancelled(Exception):
    pass


class ModelRunner:
    kind = "base"

    def __init__(self, spec: dict, model_dir: Path):
        self.spec = spec
        self.id = spec["id"]
        self.path = model_dir / spec["file"]
        self.stems: list[str] = spec["stems"]
        self.chunk: int = int(spec["chunk_samples"])
        self.session = None
        self.device = None

    # -- session management -------------------------------------------------
    def load(self, device: dict):
        if self.session is not None and self.device and self.device["id"] == device["id"]:
            return
        self.unload()
        self.session = hardware.make_session(str(self.path), device)
        self.device = device
        self.active_provider = self.session.get_providers()[0]

    def unload(self):
        self.session = None
        self.device = None
        gc.collect()

    # -- inference -----------------------------------------------------------
    def run_chunk(self, chunk: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def separate(self, mix: np.ndarray, overlap: int = 2, progress=None, cancel=None) -> dict[str, np.ndarray]:
        def prog(i, n):
            if cancel and cancel():
                raise Cancelled()
            if progress:
                progress(i, n)
        out = dsp.overlap_add(mix, self.chunk, overlap, self.run_chunk, len(self.stems), progress=prog)
        return {s: out[k] for k, s in enumerate(self.stems)}


class RoformerRunner(ModelRunner):
    """BS-RoFormer / Mel-RoFormer exported with STFT outside the graph.

    ONNX I/O: spec_real/spec_imag [1, 2, F, T] -> out_spec_real/imag [1, S, 2, F, T].
    """
    kind = "roformer"

    def __init__(self, spec, model_dir):
        super().__init__(spec, model_dir)
        self.n_fft = spec.get("n_fft", 2048)
        self.hop = spec.get("hop_length", 512)

    def run_chunk(self, chunk: np.ndarray) -> np.ndarray:
        spec = dsp.stft(chunk, self.n_fft, self.hop)[None]  # (1, 2, F, T)
        r, i = self.session.run(None, {
            "spec_real": np.ascontiguousarray(spec.real, dtype=np.float32),
            "spec_imag": np.ascontiguousarray(spec.imag, dtype=np.float32),
        })
        out = (r[0] + 1j * i[0]).astype(np.complex64)  # (S, 2, F, T)
        return dsp.istft(out, chunk.shape[-1], self.n_fft, self.hop)


class DemucsRunner(ModelRunner):
    """HTDemucs exported as waveform -> waveform (STFT inside the graph).

    ONNX I/O: mix [1, 2, N] -> stems [1, S, 2, N]. Follows demucs' own
    apply_model: input standardised by the mono reference std, triangular
    overlap weights are approximated by the shared overlap-add.
    """
    kind = "demucs"

    def run_chunk(self, chunk: np.ndarray) -> np.ndarray:
        name_in = self.session.get_inputs()[0].name
        y = self.session.run(None, {name_in: chunk[None].astype(np.float32)})[0]
        return y[0]

    def separate(self, mix, overlap=4, progress=None, cancel=None):
        ref = mix.mean(0)
        mean, std = float(ref.mean()), float(ref.std()) + 1e-8
        norm = (mix - mean) / std
        res = super().separate(norm, overlap, progress, cancel)
        return {k: v * std + mean / len(self.stems) for k, v in res.items()}


class SCNetRunner(ModelRunner):
    """SCNet exported with STFT outside the graph (audiojs/scnet format).

    ONNX I/O: mix_spec [1, 4, 2049, 476] -> stems_spec [1, 16, 2049, 476].
    STFT: n_fft=4096, hop=1024, rectangular window, normalized=True, center=True.
    Input audio is standardised by mono mean/std (matching MSST demix).
    """
    kind = "scnet"

    def __init__(self, spec, model_dir):
        super().__init__(spec, model_dir)
        self.n_fft = spec.get("n_fft", 4096)
        self.hop = spec.get("hop_length", 1024)

    def run_chunk(self, chunk: np.ndarray) -> np.ndarray:
        n = chunk.shape[-1]
        pad = self.hop - (n % self.hop)
        if ((n + pad) // self.hop) % 2 == 0:
            pad += self.hop
        padded = np.pad(chunk, ((0, 0), (0, pad)), mode="constant")
        spec = dsp.stft(padded, self.n_fft, self.hop, window="rect", normalized=True)  # (2, F, T)
        # Pack [L_re, L_im, R_re, R_im] -> (1, 4, F, T)
        inp = np.stack([spec[0].real, spec[0].imag, spec[1].real, spec[1].imag], axis=0)[None]
        name_in = self.session.get_inputs()[0].name
        y = self.session.run(None, {name_in: np.ascontiguousarray(inp, dtype=np.float32)})[0][0]
        # (16, F, T) -> (4, 2, 2, F, T) = (stems, channels, re/im, F, T)
        y = y.reshape(len(self.stems), 2, 2, y.shape[1], y.shape[2])
        cspec = (y[:, :, 0] + 1j * y[:, :, 1]).astype(np.complex64)
        wav = dsp.istft(cspec, padded.shape[-1], self.n_fft, self.hop, window="rect", normalized=True)
        return wav[:, :, :n]

    def separate(self, mix, overlap=4, progress=None, cancel=None):
        ref = mix.mean(0)
        mean, std = float(ref.mean()), float(ref.std()) + 1e-8
        norm = (mix - mean) / std
        res = super().separate(norm, overlap, progress, cancel)
        return {k: v * std for k, v in res.items()}


RUNNERS = {"roformer": RoformerRunner, "demucs": DemucsRunner, "scnet": SCNetRunner}


def load_manifest(model_dir: Path) -> dict:
    with open(model_dir / "manifest.json", encoding="utf-8") as f:
        return json.load(f)


def make_runner(spec: dict, model_dir: Path) -> ModelRunner:
    return RUNNERS[spec["kind"]](spec, model_dir)
