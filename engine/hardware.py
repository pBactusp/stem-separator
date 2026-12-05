"""Execution-provider detection and ONNX Runtime session creation."""
from __future__ import annotations

import os
import platform
import threading

import onnxruntime as ort

_lock = threading.Lock()
_device_cache: list[dict] | None = None

# Providers we know how to drive, in order of preference.
GPU_PROVIDERS = ["DmlExecutionProvider", "CUDAExecutionProvider", "ROCMExecutionProvider",
                 "MIGraphXExecutionProvider", "OpenVINOExecutionProvider"]
PRETTY = {
    "CPUExecutionProvider": "CPU",
    "DmlExecutionProvider": "DirectML",
    "CUDAExecutionProvider": "CUDA",
    "ROCMExecutionProvider": "ROCm",
    "MIGraphXExecutionProvider": "MIGraphX",
    "OpenVINOExecutionProvider": "OpenVINO",
}


def list_devices() -> list[dict]:
    """Return selectable devices: [{id, provider, name, type, vram_mb, options}]."""
    global _device_cache
    with _lock:
        if _device_cache is not None:
            return _device_cache
        devs: list[dict] = []
        avail = ort.get_available_providers()
        cpu_name = platform.processor() or "CPU"
        ep_devices = []
        try:
            ep_devices = ort.get_ep_devices()
        except Exception:
            pass
        for d in ep_devices:
            md = dict(d.device.metadata)
            if d.ep_name == "CPUExecutionProvider":
                cpu_name = md.get("Description", cpu_name)
            elif d.ep_name == "DmlExecutionProvider":
                idx = int(md.get("DxgiAdapterNumber", len(devs)))
                vram = md.get("DxgiVideoMemory", "").replace(" MB", "")
                devs.append({
                    "id": f"dml:{idx}",
                    "provider": "DmlExecutionProvider",
                    "name": md.get("Description", f"GPU {idx}"),
                    "type": "gpu",
                    "vram_mb": int(vram) if vram.isdigit() else None,
                    "options": {"device_id": idx},
                })
        if "DmlExecutionProvider" in avail and not any(x["provider"] == "DmlExecutionProvider" for x in devs):
            devs.append({"id": "dml:0", "provider": "DmlExecutionProvider", "name": "Default GPU",
                         "type": "gpu", "vram_mb": None, "options": {"device_id": 0}})
        for p in ("CUDAExecutionProvider", "ROCMExecutionProvider", "MIGraphXExecutionProvider"):
            if p in avail:
                devs.append({"id": f"{PRETTY[p].lower()}:0", "provider": p, "name": f"{PRETTY[p]} GPU 0",
                             "type": "gpu", "vram_mb": None, "options": {"device_id": 0}})
        if "OpenVINOExecutionProvider" in avail:
            devs.append({"id": "openvino:GPU", "provider": "OpenVINOExecutionProvider",
                         "name": "Intel GPU (OpenVINO)", "type": "gpu", "vram_mb": None,
                         "options": {"device_type": "GPU"}})
        # Discrete GPUs first, then by VRAM.
        devs.sort(key=lambda x: -(x["vram_mb"] or 0))
        devs.append({"id": "cpu", "provider": "CPUExecutionProvider", "name": cpu_name,
                     "type": "cpu", "vram_mb": None, "options": {}})
        _device_cache = devs
        return devs


def resolve_device(device_id: str | None) -> dict:
    devs = list_devices()
    if device_id in (None, "", "auto"):
        return devs[0]
    for d in devs:
        if d["id"] == device_id:
            return d
    if device_id == "gpu":
        gpus = [d for d in devs if d["type"] == "gpu"]
        if gpus:
            return gpus[0]
    return devs[-1]  # CPU


def cpu_threads() -> int:
    n = os.cpu_count() or 4
    # Physical cores are usually best for ORT intra-op parallelism.
    try:
        import psutil
        n = psutil.cpu_count(logical=False) or n
    except Exception:
        pass
    return max(1, n)


def make_session(model_path: str, device: dict) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    prov = device["provider"]
    if prov == "CPUExecutionProvider":
        so.intra_op_num_threads = cpu_threads()
        providers = ["CPUExecutionProvider"]
    else:
        if prov == "DmlExecutionProvider":
            # Required by the DirectML EP; disabling DML graph fusion avoids
            # silent corruption on BS-RoFormer and OOM/param errors on HTDemucs/SCNet
            # in onnxruntime-directml 1.24.x.
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
        providers = [(prov, device.get("options") or {}), "CPUExecutionProvider"]
    return ort.InferenceSession(model_path, so, providers=providers)


def pretty(provider: str) -> str:
    return PRETTY.get(provider, provider)


def gpu_time_multiplier(device: dict) -> float:
    """Rough inference-time multiplier relative to our measured RTX 4070 SUPER baseline.

    > 1.0 means slower than RTX 4070 SUPER; < 1.0 means faster.
    """
    name = (device.get("name") or "").lower()
    vram = device.get("vram_mb") or 0
    # Integrated GPUs (Intel UHD/Iris/Arc iGPU, AMD Radeon(TM) Graphics)
    if any(k in name for k in ("uhd graphics", "hd graphics", "iris", "vega 8", "vega 7", "radeon(tm) graphics")) or (0 < vram <= 1024):
        return 6.0
    # Flagship GPUs
    if any(k in name for k in ("4090", "5090", "5080", "4080", "7900 xtx")):
        return 0.72
    # High-end GPUs (baseline tier)
    if any(k in name for k in ("4070", "5070", "3090", "3080", "7900 xt", "7800 xt", "6900", "6800")):
        return 1.0
    # Mid-range GPUs
    if any(k in name for k in ("4060", "3070", "3060 ti", "2080", "7700", "7600", "6700", "6600")):
        return 1.45
    # Entry-level discrete GPUs
    if any(k in name for k in ("3060", "3050", "2070", "2060", "1660", "1650", "1080", "1070", "1060", "6500", "5700", "5600", "arc a")):
        return 2.1
    # Fallback by VRAM if name unrecognized
    if vram >= 16000:
        return 0.8
    if vram >= 10000:
        return 1.05
    if vram >= 6000:
        return 1.6
    return 2.5


def cpu_time_multiplier() -> float:
    """Rough CPU inference-time multiplier relative to our measured i9-13900 baseline."""
    cores = cpu_threads()
    # Sub-linear scaling due to memory bandwidth saturation
    mult = (20.0 / max(2, cores)) ** 0.55
    return max(0.75, min(3.2, mult))

