# BassLab — Local AI Music Stem Separator

BassLab is a lightweight, 100% local AI stem separator designed for musicians practicing **bass** and **drums**. It splits any audio or video file into three synchronized tracks — **Bass**, **Drums**, and **Everything Else** — right in your browser, with no cloud servers, accounts, or subscriptions.

## Quick Start

### Requirements
- **Windows 10/11** or **Linux** (64-bit desktop)
- **Python 3.10 or newer** installed ([python.org/downloads](https://www.python.org/downloads/) — on Windows, check *"Add python.exe to PATH"*, though BassLab also auto-detects standard installs)
- ~820 MB of free disk space (plus space for your cached songs)
- Internet connection for first-time setup only (and optional URL downloads)

### Running BassLab
1. Extract the `BassLab` ZIP archive anywhere on your computer.
2. **Windows**: Double-click `start.bat`.
   **Linux**: Run `./start.sh` in a terminal (or `chmod +x start.sh && ./start.sh`).
3. On the first run, BassLab automatically creates a local `.venv`, installs its lightweight Python dependencies, and asks to download the pretrained ONNX models (~507 MB total) with SHA-256 verification.
4. Your default browser opens automatically to `http://127.0.0.1:5173`.
5. To stop BassLab, click **Shut Down** in the top-right corner or close the terminal window.

Subsequent launches reuse the local setup and work **completely offline** for local files.

## Features
- **Local File Input**: Drag-and-drop or browse MP3, WAV, FLAC, M4A, AAC, OGG, OPUS, MP4, MKV, MOV, WebM.
- **URL Input**: Paste YouTube, SoundCloud, Bandcamp, or direct audio/video links (powered by `yt-dlp`, with a one-click **Update Downloader** button in the header).
- **Three Quality Presets**:
  - **Fast** (`SCNet INT8`, 12 MB): Ultra-fast separation for quick rehearsal.
  - **High Quality** (`BS-RoFormer SW FP16`, 336 MB): State-of-the-art standalone bass & drum separation.
  - **Maximum Quality** (`BS-RoFormer SW` 75% + `HTDemucs FT Bass` 25% ensemble): Highest bass isolation and minimal bass bleed in backing tracks (~2 min 20 s for a 3:30 song on a desktop GPU).
- **Hardware Acceleration**: Automatic GPU acceleration on Windows (NVIDIA, AMD, and Intel GPUs via DirectML — no CUDA Toolkit required) with automatic CPU fallback.
- **Practice Mixer**: Sample-accurate synchronized Web Audio playback, interactive waveforms, per-stem volume/mute/solo, quick practice presets (*No bass*, *No drums*, *Solo bass*, etc.), A–B section looping, playback speed with optional **Lock pitch** (real-time WSOLA + cubic interpolation), **±12 semitone pitch shift**, double-click-to-reset sliders, and a collapsible sidebar.
- **BPM, Key & Metronome**: Automatic tempo, per-beat drum grid, and musical key/scale detection (updating live with speed and pitch), `½×` / `2×` tempo toggles, and a beat-locked Web Audio metronome with independent volume, 4 tick sounds (*Beep*, *Click*, *Woodblock*, *Hi-Hat*), and subdivisions (`1/4`, `1/8`, `1/8T`, `1/16`).
- **Device-Aware Time Estimates**: Shows an estimated separation time for the selected quality preset, device, and track duration, automatically calibrating to your PC's actual speed after the first run.
- **Lossless Export & Compact Cache**: Export individual stems, custom mixes, bass-free/drum-free backing tracks, or all stems as a ZIP archive in 24-bit FLAC (default) or 32-bit float WAV. Processed songs are cached locally as lossless 16-bit FLAC (~45–60 MB per song) by audio content hash so reopening is instant.

## Keyboard Shortcuts
| Key | Action |
|---|---|
| `Space` | Play / Pause |
| `←` / `→` | Seek ±5 seconds |
| `[` / `]` | Set Loop Start (A) / End (B) |
| `L` | Toggle A–B Loop |
| `K` | Toggle Metronome |
| `1` / `2` / `3` | Mute Bass / Drums / Everything Else |
| `Shift + 1/2/3` | Solo Bass / Drums / Everything Else |
| Double-click slider | Reset slider to default |

## Known Limitations
- **HTDemucs on Windows GPU**: `HTDemucs FT Bass` (used only in *Maximum Quality* mode) runs on CPU because DirectML does not support its ONNX graph; `BS-RoFormer SW` and `SCNet` run on DirectML GPU.
- **YouTube Downloads**: YouTube periodically updates its anti-bot/JS challenges. If a YouTube URL fails, click **Update Downloader** in the top bar (and optionally place a `deno` binary in `tools/windows/` or `tools/linux/`). Local-file separation is never affected.
- **Linux Testing**: Linux support (`start.sh` and CPU `onnxruntime`) is implemented using cross-platform APIs, but was not directly executed on a Linux host during development (developed and tested on Windows 11).

## CLI Usage (Optional)
```bash
.venv/Scripts/python -m engine.separator path/to/song.mp3 output_dir/ --preset high
```
