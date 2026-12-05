# BassLab

**100% local AI music stem separator built for bass and drum practice.**

Split any song or video into **Bass**, **Drums**, and **Everything else** right on your computer—no cloud servers, no accounts, no subscriptions, and offline for local files after first launch.

---

## Get Started (3 Steps)

1. **Install Python 3.10+** (if you don't already have it): download from [python.org/downloads](https://www.python.org/downloads/). On Windows, check **"Add python.exe to PATH"** during setup.
2. **Download BassLab** from the **[Latest Release](https://github.com/pBactusp/stem-separator/releases/latest)** and extract the ZIP anywhere on your computer.
3. **Launch it**:
   - **Windows**: Double-click `start.bat`.
   - **Linux**: Run `chmod +x start.sh && ./start.sh`.

On the first run, BassLab automatically sets up a local `.venv` (~10–15 seconds with the ready-to-run ZIP) and opens in your browser. To stop BassLab, click **Shut down** in the top-right corner or close the terminal window.

### Which download should I pick?
- **`BassLab-windows-ready.zip` (~582 MB, recommended)**: Includes all AI models and Windows Python packages—fastest first launch with minimal setup. *(Also works on Linux: it reuses the bundled AI models and automatically fetches only the Linux Python packages on first run.)*
- **`BassLab-portable.zip` (~0.1 MB)**: Source and launcher only; automatically downloads dependencies and AI models (~507 MB) on first launch.

---

## Features

- **URL & Local File Input**: Paste a YouTube, SoundCloud, Bandcamp, or direct audio/video link (via `yt-dlp`, with a one-click **Update yt-dlp** button), or drag-and-drop local files (`MP3`, `WAV`, `FLAC`, `M4A`, `AAC`, `OGG`, `OPUS`, `MP4`, `MKV`, `MOV`, `WebM`).
- **Three Quality Presets**:
  - **Fast**: Quick separation for rapid rehearsal (~15–25 s for a 3:30 song on a desktop GPU, ~35–60 s on CPU).
  - **High Quality**: Clean bass and drum isolation for everyday practice (~1 min for a 3:30 song on a desktop GPU).
  - **Maximum Quality**: Multi-pass separation for the cleanest bass isolation and lowest bass bleed (~2 min 15 s on a desktop GPU).
- **Device-Aware Time Estimates**: Shows an estimated separation time for the selected quality, device, and track duration, calibrating automatically to your PC after the first run.
- **Practice Mixer**:
  - Sample-accurate synchronized Web Audio playback across **Bass**, **Drums**, and **Everything else**
  - Interactive waveforms, per-stem volume/mute/solo, and quick practice presets (*Original*, *No bass*, *No drums*, *No bass & drums*, *Solo bass*, *Solo drums*)
  - **A–B section looping**
  - **Speed control** (`0.50×`–`1.50×`) with independent **Lock pitch** (real-time WSOLA + cubic interpolation)
  - **Pitch shift** (`-12` to `+12` semitones)
  - Double-click any slider to reset to default, and collapse the sidebar for a full-width waveform view
- **BPM, Scale & Metronome**:
  - Automatic tempo, per-beat drum grid, and musical key/scale detection (updating live as you change speed or pitch), with `½×` / `2×` BPM buttons
  - Beat-locked Web Audio metronome with independent volume, 4 tick sounds (*Beep*, *Click*, *Woodblock*, *Hi-Hat*), and subdivisions (`1/4`, `1/8`, `1/8T`, `1/16`)
- **Lossless Export & Compact Library**:
  - Export individual stems, custom mixes, bass-free / drum-free backing tracks, or all stems in a ZIP as **24-bit FLAC** (default) or **32-bit float WAV**
  - Processed songs stay cached locally as lossless 16-bit FLAC (~45–60 MB per song) so reopening is instant
- **GPU Acceleration**: Automatic Windows GPU acceleration (NVIDIA, AMD, and Intel via DirectML—no CUDA Toolkit required) with automatic CPU fallback.

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `Space` | Play / Pause |
| `←` / `→` | Seek ±5 seconds |
| `[` / `]` | Set Loop Start (A) / End (B) |
| `L` | Toggle A–B Loop |
| `K` | Toggle Metronome |
| `1` / `2` / `3` | Mute Bass / Drums / Everything else |
| `Shift + 1 / 2 / 3` | Solo Bass / Drums / Everything else |
| Double-click slider | Reset slider to default |

---

## Known Limitations

- **Maximum Quality on Windows GPU**: The secondary bass pass in *Maximum Quality* runs on CPU because DirectML does not support its graph; the primary model runs on DirectML GPU.
- **YouTube Downloads**: YouTube periodically updates its anti-bot/JS challenges. If a link fails, click **Update yt-dlp** in the top bar (and optionally place a `deno` binary in `tools/windows/` or `tools/linux/`). Local-file separation is never affected.
- **Linux Testing**: Linux support (`start.sh` and CPU `onnxruntime`) is built with cross-platform APIs, but was developed and tested on Windows 11.

---

## CLI & Packaging (Optional)

Run separation from the command line:
```bash
.venv/Scripts/python -m engine.separator path/to/song.mp3 output_dir/ --preset high
```

Build distributable ZIP archives into `dist/`:
```bash
.venv/Scripts/python scripts/package.py            # portable (~0.1 MB)
.venv/Scripts/python scripts/package.py --ready    # bundled models + Windows wheels (~582 MB)
```

For technical design, benchmark measurements, and model licenses, see [ARCHITECTURE.md](ARCHITECTURE.md), [FINDINGS.md](FINDINGS.md), and [LICENSES.md](LICENSES.md).
