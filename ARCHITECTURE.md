# BassLab Architecture

## Design Goals
1. **Highest possible bass & drum separation quality** within a <1 GB installed footprint.
2. **Zero PyTorch / CUDA Toolkit / Node.js** dependencies in the user installation.
3. **Offline-first**: after initial setup, all local-file separation, playback, caching, and export work completely offline.
4. **Maintainable & relocatable**: plain Python + plain HTML/CSS/ES modules, filesystem JSON cache, isolated `yt-dlp` subprocess.

## System Overview

```text
Browser (static/index.html, app.js, mixer.js, waveform.js, pitch-worklet.js, metronome.js)
   │  HTTP (127.0.0.1 only) + Server-Sent Events (/api/jobs/<id>/events)
   ▼
app.py (Flask + Waitress)
   ├── engine/jobs.py       Single-worker background job queue, cancellation, SSE fan-out
   ├── engine/downloader.py Isolated yt-dlp subprocess + SSRF URL validation
   ├── engine/audio.py      PyAV (bundled FFmpeg libs) decode -> 44.1 kHz stereo float32; soundfile WAV/FLAC export
   ├── engine/analysis.py   Pure-NumPy DP drum beat tracker, downbeat phase, and chroma key/scale detection
   ├── engine/separator.py  Preset execution, TTA, ensemble blending, time estimator, mixture-consistent residual (X - B - D)
   │     ├── engine/runners.py   RoformerRunner, SCNetRunner, DemucsRunner (ONNX Runtime)
   │     ├── engine/dsp.py       NumPy STFT/iSTFT (torch parity) + reflect-padded overlap-add
   │     └── engine/hardware.py  DirectML/CUDA/ROCm/OpenVINO/CPU detection & session config
   └── engine/cache.py      Content-hash filesystem cache (16-bit lossless FLAC stems + precomputed peaks + beat/key metadata)
```

## Key Architectural Decisions

### 1. Audio Decoding via PyAV Instead of External FFmpeg Binary
- **Decision**: Use `av` (PyAV), whose prebuilt wheels bundle FFmpeg's C libraries (~68 MB total) across Windows and Linux.
- **Why**: Saves ~80–120 MB compared to shipping standalone `ffmpeg.exe` + `ffprobe.exe`, eliminates platform binary management, and decodes MP3, WAV, FLAC, M4A, AAC, OGG, OPUS, MP4, MKV, MOV, WebM directly into float32 NumPy arrays with zero intermediate lossy transcoding.
- **URL downloads**: `yt-dlp` downloads the best native audio stream (`-f bestaudio/best`) directly (WebM/Opus, M4A/AAC, etc.), and PyAV decodes it directly without needing FFmpeg to re-encode.

### 2. ONNX Runtime + DirectML with Graph Fusion Disabled
- **Windows**: `onnxruntime-directml` accelerates NVIDIA, AMD, and Intel GPUs without CUDA Toolkit (~71 MB).
- **Critical workaround**: In `onnxruntime-directml 1.24.4`, DirectML's graph fusion pass silently corrupts `bs_roformer_sw_6stem_fp16.onnx` (`maxdiff = 1.11`) and crashes `scnet_int8.onnx`. Setting `ep.dml.disable_graph_fusion = "1"` restores bit-accurate GPU execution (`maxdiff = 7.15e-7` vs PyTorch on BS-RoFormer; `5.62e-6` vs CPU on SCNet) at 6.6× and 38× realtime on an RTX 4070 SUPER.
- **Per-model GPU compatibility**: `htdemucs_ft_bass_fp16.onnx` is marked `dml_compatible: false` in `models/manifest.json` and automatically runs on CPU (~6× realtime), while GPU-compatible models run on DirectML. Any unexpected GPU/OOM failure automatically retries on CPU.
- **Linux**: `requirements.txt` installs standard `onnxruntime` (CPU) to avoid multi-gigabyte CUDA/ROCm runtime libraries; users with CUDA/ROCm/OpenVINO EPs installed are automatically detected by `engine/hardware.py`.

### 3. Mixture-Consistent Residual (`R = X - B - D`) & Lossless FLAC Cache
- User-facing stems are **Bass (`B`)**, **Drums (`D`)**, and **Everything Else (`R = X - B - D`)**.
- All stems remain on a shared gain scale so `B + D + R` reconstructs `X` cleanly (`~6e-8` in float32).
- Cached stems are stored as lossless **16-bit FLAC** (~45–60 MB per 4-minute song, ~4.5× smaller than 32-bit float WAV) with backward-compatible reading of `.wav` cache entries; exports support 24-bit FLAC (default) and 32-bit float WAV.
- See `FINDINGS.md` for quantitative comparison of `X - B - D` vs directly summing predicted non-bass/non-drum stems.

### 4. Synchronized Web Audio Mixer, WSOLA Pitch/Speed, & Beat-Locked Metronome
- `engine/cache.py` precomputes a 1,200-bin peak envelope per stem when saving to cache (~24 KB in `meta.json`), so waveforms render immediately on load.
- `engine/analysis.py` runs pure-NumPy Ellis (2007) dynamic-programming beat tracking on the separated **Drums** stem (producing per-beat `beats[]` timestamps + `downbeat_phase`) and Krumhansl-Schmuckler chroma key detection on **Bass + Everything Else**.
- `static/mixer.js` decodes all three stems into `AudioBuffer`s and starts all three `AudioBufferSourceNode`s on the exact same `AudioContext.currentTime`, feeding a single downstream `AudioWorkletNode` (`static/pitch-worklet.js`, WSOLA + 4-point cubic Hermite interpolation, auto-bypassed at ratio `1.0`) for synchronized `±12 st` pitch shifting and speed-independent pitch locking.
- `static/metronome.js` schedules synthesized clicks directly onto `AudioContext.destination` (bypassing pitch/speed processing) from the tracked `beats[]` array, compensating for WSOLA worklet group delay (`mixer.getAudioLatency()`).

### 5. Localhost Security Model
- Waitress binds exclusively to `127.0.0.1`.
- Mutating requests (`POST`, `DELETE`) enforce same-origin `Origin`/`Referer` headers.
- URL downloads resolve DNS and block private, loopback, link-local, multicast, and reserved IP ranges (SSRF protection).
- Subprocesses (`yt-dlp`) use list arguments only (`shell=False`).
- Cache keys are strictly validated against `^[0-9a-f]{24}$` with `Path.resolve().is_relative_to()` containment checks.
