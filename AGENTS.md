# AGENTS.md — Persistent Guide for Coding Agents

## Project Overview
**BassLab** is a 100% local, browser-based AI music stem separator optimized for **bass** (priority 1) and **drums** (priority 2) practice. Target users are non-technical musicians who extract a ZIP and double-click `start.bat` (Windows) or `start.sh` (Linux).

## Hard Constraints (Do Not Violate)
- **No PyTorch** in runtime `.venv` (`requirements.txt`). Inference uses `onnxruntime-directml` (Windows) / `onnxruntime` (Linux) + `numpy`.
- **No frontend build system** (no Node.js, npm, React, Vite, CDNs, or external fonts). Frontend is plain HTML/CSS + vanilla ES modules in `static/`.
- **No separate FFmpeg binary required**: `av` (PyAV) bundles FFmpeg C libraries in its wheel and decodes all audio/video formats directly.
- **Storage budget**: Keep total installed size (`.venv` + active `models/*.onnx` + app files, excluding `dev/` and `cache/`) under **1 GB** (hard cap 2 GB). Run `scripts/measure_size.py` after any dependency or model change.
- **Localhost security**: Server binds strictly to `127.0.0.1`. Keep Origin/Referer checks, SSRF IP blocking in `engine/downloader.py`, filename sanitization, and path containment checks intact.

## Critical Technical Notes
1. **DirectML Graph Fusion Bug (`onnxruntime-directml==1.24.4`)**:
   - `engine/hardware.py` sets `so.add_session_config_entry("ep.dml.disable_graph_fusion", "1")`, `so.enable_mem_pattern = False`, and `so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL`.
   - **Never remove `ep.dml.disable_graph_fusion=1`**: without it, `bs_roformer_sw_6stem_fp16.onnx` produces silently corrupted garbage (`maxdiff=1.11`) on DirectML, and `scnet_int8.onnx` crashes on init. With it, both run at full GPU speed with `<6e-6` parity vs CPU/PyTorch.
   - `htdemucs_ft_*_fp16.onnx` is marked `"dml_compatible": false` in `models/manifest.json` because HTDemucs OOMs/stalls on DirectML; it automatically runs on CPU (~6x realtime on desktop CPUs).
2. **STFT / iSTFT Parity**:
   - `engine/dsp.py` implements `torch.stft` / `torch.istft` parity in NumPy for both BS-RoFormer (Hann window, `n_fft=2048, hop=512, normalized=False`) and SCNet (rectangular window, `n_fft=4096, hop=1024, normalized=True`).
   - Run `dev\venv\Scripts\python.exe tests\test_dsp.py` after any change to `engine/dsp.py`.
3. **Mixture Consistency & FLAC Cache**:
   - Stems are never independently normalized; `other = mix - bass - drums` ensures exact reconstruction (`max abs err ~6e-8` in float32).
   - `engine/cache.py` stores cached stems as 16-bit lossless FLAC (scaling all 3 stems together only if any sample exceeds `1.0`) and remains backward-compatible with `.wav` cache entries.
4. **Sequential Execution**:
   - `engine/jobs.py` runs one job at a time and `engine/separator.py` unloads each ONNX session before loading the next so peak RAM/VRAM stays low.
5. **Frontend Audio DSP & Metronome**:
   - `static/pitch-worklet.js` implements a real-time stereo WSOLA + cubic Hermite pitch shifter downstream of `masterGain`; `static/metronome.js` schedules from `engine/analysis.py`'s DP-tracked `beats[]` array directly onto `ctx.destination` with `mixer.getAudioLatency()` compensation.
   - `engine/separator.py` (`estimate_time`) calibrates per-device chunk speeds into `cache/perf.json`.

## Key Commands
- Run runtime backend tests: `.venv\Scripts\python.exe tests\test_backend.py`
- Run DSP parity tests (needs `dev\venv` with torch): `dev\venv\Scripts\python.exe tests\test_dsp.py`
- Run CLI separation: `.venv\Scripts\python.exe -m engine.separator <input> <out_dir> --preset high`
- Measure installed size: `.venv\Scripts\python.exe scripts\measure_size.py`
- Build distributable ZIP: `.venv\Scripts\python.exe scripts\package.py [--with-models]`
