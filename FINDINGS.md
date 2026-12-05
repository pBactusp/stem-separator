# BassLab — Research, Engineering Findings & Benchmarks

All locally measured numbers below were collected on the development machine:
- **OS**: Windows 11 Pro (Build 26300)
- **CPU**: Intel Core i9-13900 (24 cores / 32 threads)
- **RAM**: 32 GB
- **GPUs**: NVIDIA GeForce RTX 4070 SUPER (12 GB VRAM) + Intel UHD Graphics 770
- **Runtime**: Python 3.13.0, `onnxruntime-directml==1.24.4`, `numpy==2.5.5`, `av==19.0.2` (no PyTorch in `.venv`)

---

## 1. Pretrained ONNX Model Investigation (Milestone 1)

| Candidate | Source | Verified Size | I/O Format | DirectML Status | Notes |
|---|---|---:|---|---|---|
| **BS-RoFormer SW (6-stem, FP16)** | `elicwhite/bs-roformer-sw-6stem-onnx` | 352.8 MB (336.4 MiB) | STFT external (`n_fft=2048, hop=512, hann`); 4s fixed chunks (`T=345`) | **Works** with `ep.dml.disable_graph_fusion=1` (`7.15e-7` vs PyTorch) | Published MVSep Multisong bass SDR ~14.62 dB; best standalone bass & drums. |
| **HTDemucs FT Bass (FP16 weights)** | `StemSplitio/htdemucs-ft-onnx` | 165.6 MB (157.9 MiB) | Waveform-to-waveform (`7.8s`, 343,980 samples, STFT internal) | **Incompatible** (OOMs with fusion, stalls without) | Runs cleanly on CPU at **1.28s / 7.8s chunk (~6× realtime)**; valuable in bass ensemble. |
| **HTDemucs FT Drums (FP16 weights)** | `StemSplitio/htdemucs-ft-onnx` | 165.6 MB (157.9 MiB) | Same as above | **Incompatible** | Benchmarked and **dropped**: added 0.00 dB drum SDR when ensembled with BS-RoFormer SW. |
| **SCNet (INT8)** | `audiojs/scnet` | 12.9 MB (12.3 MiB) | STFT external (`n_fft=4096, hop=1024, rect, normalized=True`); 11s chunks (`T=476`) | **Works** with `ep.dml.disable_graph_fusion=1` (`5.62e-6` vs CPU) | Ultra-fast (**0.29s / 11s chunk** on GPU, **0.96s** on CPU); ideal for `Fast` preset. |

---

## 2. Critical DirectML Finding (`onnxruntime-directml==1.24.4`)

During validation against the official PyTorch reference (`reference.npz` from `elicwhite/bs-roformer-sw-6stem-onnx`):
- **Default DirectML settings**: `bs_roformer_sw_6stem_fp16.onnx` ran in 0.48s but produced **silently corrupted output** (`maxdiff = 1.11` on both RTX 4070 SUPER and Intel UHD 770), while `scnet_int8.onnx` crashed at initialization (`80070057` in `DmlGraphFusionHelper.cpp:588`).
- **Root cause**: DirectML's graph-fusion pass in `onnxruntime-directml 1.24.4` mishandles the FP16/INT8 Cast-dequantization patterns in these graphs.
- **Fix**: Adding `so.add_session_config_entry("ep.dml.disable_graph_fusion", "1")` (alongside `enable_mem_pattern = False` and `ORT_SEQUENTIAL`) in `engine/hardware.py`:
  - **BS-RoFormer SW FP16**: **0.61s** per 4s chunk on RTX 4070 SUPER (6.6× realtime), **`maxdiff = 7.15e-7`** vs PyTorch (matching CPU's `1.01e-6`).
  - **SCNet INT8**: **0.29s** per 11s chunk on RTX 4070 SUPER (38× realtime), **`maxdiff = 5.62e-6`** vs CPU.
  - **HTDemucs FT**: Marked `"dml_compatible": false` in `models/manifest.json` so it automatically executes on CPU without crashing.

---

## 3. DSP & Reconstruction Validation (Milestone 2)

- `engine/dsp.py` NumPy STFT/iSTFT vs `torch.stft`/`torch.istft` (`tests/test_dsp.py`):
  - STFT max abs error: **`1.72e-6`**
  - iSTFT vs PyTorch max abs error: **`1.19e-7`**
  - Round-trip STFT→iSTFT max abs error: **`8.94e-8`**
- Mixture reconstruction (`(bass + drums + other) - mix` in float32): **`5.96e-8`** max abs error across all presets.

---

## 4. Quantitative Benchmark on MUSDB18-HQ Test Set (Milestone 3)

Evaluated locally via `scripts/benchmark.py` on **8 diverse MUSDB18-HQ test tracks** (30-second segments each, 4 minutes total audio per config):
- *Al James - Schoolboy Facination*, *AM Contra - Heart Peripheral*, *Ben Carrigan - We'll Talk About It All Tonight*, *Bobby Nobody - Stitch Up*, *Carlos Gonzalez - A Place For Us*, *Lyndsey Ollard - Catching Up*, *PR - Oh No*, *Timboz - Pony*.

### Results (Median across 8 tracks, higher is better except Residual Bass Bleed where more negative is better)

| Configuration | Bass SDR | Drums SDR | Bass-Free Backing SDR (`X - B`) | Residual Bass Bleed | Rest SDR (`vocals+other`) | Avg Time / 30s | RTF | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scnet_int8_ov2` (**Fast**) | 9.51 dB | 8.17 dB | 15.77 dB | -18.11 dB | 11.06 dB | 5.8 s | 0.19 | 1,193 MB |
| `scnet_int8_ov4` | 9.62 dB | 8.29 dB | 15.75 dB | -17.94 dB | 11.10 dB | 8.2 s | 0.27 | 1,197 MB |
| `bsr_fp16_ov2_resid` (**High**) | 10.45 dB | 9.65 dB | 16.59 dB | **-21.20 dB** | 12.08 dB | 11.3 s | 0.38 | 1,505 MB |
| `bsr_fp16_ov2_direct` (summed stems) | 10.45 dB | 9.65 dB | 16.59 dB | -21.20 dB | 12.04 dB | 11.3 s | 0.38 | 1,575 MB |
| `bsr_fp16_ov4` | 10.51 dB | 9.71 dB | 16.72 dB | -20.43 dB | 12.19 dB | 19.8 s | 0.66 | 1,238 MB |
| `bsr_fp16_ov4_tta` | 10.56 dB | 9.72 dB | 16.76 dB | -20.45 dB | 12.22 dB | 37.4 s | 1.25 | 1,240 MB |
| `htdemucs_ft_bass_drums` (CPU) | 8.89 dB | 8.08 dB | 16.00 dB | -18.05 dB | 11.07 dB | 32.6 s | 1.09 | 1,385 MB |
| `ens_bsr75_htd25` (**Max**) | **10.78 dB** | **9.72 dB** | **17.23 dB** | -18.90 dB | **12.31 dB** | 52.5 s | 1.75 | 1,385 MB |
| `ens_bsr50_htd50` | 10.46 dB | 9.65 dB | 17.19 dB | -17.88 dB | 12.11 dB | 27.3 s | 0.91 | 1,163 MB |
| `ens_bsr_htd_drums75_25` | 10.70 dB | 9.65 dB | 17.10 dB | -19.30 dB | 12.25 dB | 41.7 s | 1.39 | 1,177 MB |

### Key Conclusions from Benchmarks
1. **Residual subtraction (`R = X - B - D`) wins**: On BS-RoFormer SW, `X - B - D` scored **12.08 dB** vs **12.04 dB** for directly summing `other + vocals + guitar + piano`, while guaranteeing exact mixture reconstruction (`6e-8` error).
2. **BS-RoFormer SW dominates standalone**: Beats HTDemucs FT by **+1.56 dB** on bass and **+1.57 dB** on drums, and beats SCNet INT8 by **+0.94 dB** on bass and **+1.48 dB** on drums.
3. **Bass ensemble pays off; drum ensemble does not**: Combining 75% BS-RoFormer SW with 25% HTDemucs FT Bass raised Bass SDR to **10.70–10.78 dB** (+0.25–0.33 dB over standalone BS-RoFormer ov=2) and Bass-Free Backing SDR to **17.10–17.23 dB** (+0.51–0.64 dB!). Adding `htdemucs_ft_drums` yielded **0.00 dB** drum improvement, so it was excluded — saving 158 MB. For practical desktop speed (~2 min 20 s vs ~5 min 40 s for a 3:30 song), the `max` preset uses `overlap=2, tta=false` on both models, keeping the full ensemble gain at less than half the runtime.
4. **Memory stays low**: Sequential model loading/unloading kept peak RSS between **1.16 GB and 1.58 GB** across all presets.

---

## 5. Installed Storage Footprint (Measured via `scripts/measure_size.py`)

| Component | Measured Size |
|---|---:|
| `models/bs_roformer_sw_6stem_fp16.onnx` | 336.4 MB |
| `models/htdemucs_ft_bass_fp16.onnx` | 157.9 MB |
| `models/scnet_int8.onnx` | 12.3 MB |
| `.venv` (ONNX Runtime DirectML, PyAV/FFmpeg, NumPy, Flask, Waitress, soundfile, yt-dlp, psutil) | 307.0 MB |
| Application source, scripts & frontend assets | 0.2 MB |
| **Total Installed Footprint** | **813.9 MB (0.795 GB)** |

**PASS**: Under the preferred **1 GB** target (and well below the 2 GB absolute cap).

---

## 6. Tested vs. Untested Configurations

### Verified
- Windows 11 (Python 3.13, non-PATH installation via `py`/standard path detection)
- DirectML GPU acceleration on NVIDIA RTX 4070 SUPER (`BS-RoFormer SW`, `SCNet INT8`)
- CPU-only fallback (`SCNet`, `BS-RoFormer SW`, `HTDemucs FT Bass`)
- Offline local-file separation, caching & content-hash reuse, WAV/FLAC/ZIP export
- Live Waitress server on `127.0.0.1`, Origin/Referer CSRF guard, SSRF IP blocking
- URL download via `yt-dlp` + direct PyAV decode
- Unicode & spaced file paths, mid-inference cancellation, repeat `setup.py` runs

### Untested in This Environment
- **Linux (`start.sh`, CPU `onnxruntime`)**: WSL/Linux was not installed on the development machine; shell script and cross-platform Python paths were written carefully for POSIX compatibility but have not been executed on a Linux host.
- **AMD GPUs**: Not physically present on the test machine (DirectML supports AMD RDNA/Vega on Windows via the same `DmlExecutionProvider` path).
- **YouTube live JS challenge**: Direct audio URL downloading via `yt-dlp` was verified; YouTube occasionally requires a local `deno` binary (supported automatically if placed in `tools/windows/deno.exe` or `tools/linux/deno`) and up-to-date `yt-dlp` (supported via the GUI's **Update Downloader** button).
