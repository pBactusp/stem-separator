# Licenses & Attribution

BassLab is intended for private, non-commercial personal use and private sharing. Below are the licenses, sources, and checksums of all third-party libraries and pretrained AI models used.

## Pretrained AI Models

| Model | File | Size | SHA-256 | Source | License / Provenance |
|---|---|---:|---|---|---|
| **BS-RoFormer SW (6-stem, FP16 ONNX)** | `bs_roformer_sw_6stem_fp16.onnx` | 352,778,874 B (336.4 MiB) | `d3d2bac77a7023282cb5f35a5807179e34076b60589867b572275f1a8ec36444` | [elicwhite/bs-roformer-sw-6stem-onnx](https://huggingface.co/elicwhite/bs-roformer-sw-6stem-onnx) | Architecture ([lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer)), MSST inference ([ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)), and ONNX export ([elicwhite/bs-roformer-web](https://github.com/elicwhite/bs-roformer-web)) are **MIT**. Pretrained weights were originally rehosted by `jarredou` without an explicit license or training provenance; suitable for private/non-commercial use, verify before public commercial redistribution. |
| **HTDemucs FT Bass (FP16 weights ONNX)** | `htdemucs_ft_bass_fp16.onnx` | 165,612,636 B (157.9 MiB) | `b533037176b14b2df31c92a5d5b3d5660d0811b9b360d3db761964768b079961` | [StemSplitio/htdemucs-ft-onnx](https://huggingface.co/StemSplitio/htdemucs-ft-onnx) | **MIT** — original model by Meta Research ([facebookresearch/demucs](https://github.com/facebookresearch/demucs), Rouard et al., ICASSP 2023); ONNX export by [StemSplit/demucs-onnx](https://github.com/StemSplit/demucs-onnx) (MIT). |
| **SCNet (INT8 ONNX)** | `scnet_int8.onnx` | 12,900,277 B (12.3 MiB) | `98228931494151762a1c4ab1ec7899a894b1f81fd4a509921a9d2f9bacc50845` | [audiojs/scnet](https://huggingface.co/audiojs/scnet) | **MIT** — original code & weights by [starrytong/SCNet](https://github.com/starrytong/SCNet) (Tong et al., ICASSP 2024; MIT confirmed in [starrytong/SCNet#35](https://github.com/starrytong/SCNet/issues/35)); ONNX export by `audiojs` (MIT). Trained on MUSDB18-HQ. |

## Runtime Python Dependencies

| Package | Version | License | Purpose |
|---|---|---|---|
| `onnxruntime-directml` / `onnxruntime` | 1.24.4 | MIT | Neural network inference (CPU & Windows DirectML GPU) |
| `numpy` | 2.5.5 | BSD-3-Clause | Signal processing (STFT/iSTFT, overlap-add, mixing) |
| `Flask` | 3.1.3 | BSD-3-Clause | Local HTTP API and static asset server |
| `waitress` | 3.0.2 | ZPL-2.1 | Production-grade pure-Python local WSGI server |
| `av` (PyAV) | 19.0.2 | BSD-3-Clause (bundles FFmpeg LGPL/GPL libs) | Audio/video decoding across all common formats |
| `soundfile` | 0.14.0 | BSD-3-Clause (bundles libsndfile LGPL-2.1) | Lossless 32-bit float WAV and 24-bit FLAC export |
| `psutil` | 7.2.2 | BSD-3-Clause | Physical CPU core detection |
| `yt-dlp` | 2026.11.23 | Unlicense | Optional URL audio downloading |

## Benchmark Dataset (Development Only — Not Distributed)
- **MUSDB18-HQ** (Rafii et al., 2019, Zenodo record 3338373) — Non-commercial educational/research license. Used strictly locally for development benchmarking; never bundled or redistributed with BassLab.
