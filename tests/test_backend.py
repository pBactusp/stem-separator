"""Backend API, security, caching, and export tests (runs offline on .venv)."""
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as app_mod  # noqa: E402
from engine import downloader  # noqa: E402


def make_test_wav_bytes(seconds: float = 4.0) -> bytes:
    t = np.arange(int(44100 * seconds), dtype=np.float32) / 44100.0
    bass = 0.25 * np.sin(2 * np.pi * 65 * t)
    other = 0.15 * np.sin(2 * np.pi * 440 * t)
    mix = np.stack([bass + other, bass + other], axis=0)
    buf = io.BytesIO()
    sf.write(buf, mix.T, 44100, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def main():
    flask_app = app_mod.create_app(port=5173)
    client = flask_app.test_client()

    # 1. Health & info
    r = client.get("/api/health")
    assert r.status_code == 200 and r.get_json()["ok"] is True

    r = client.get("/api/info")
    assert r.status_code == 200
    info = r.get_json()
    assert len(info["devices"]) >= 1
    assert "fast" in info["presets"] and "high" in info["presets"] and "max" in info["presets"]
    print("info ok:", [d["id"] for d in info["devices"]])

    # 1b. Time estimate endpoint across devices & presets
    for dev in ("auto", "cpu"):
        for pre in ("fast", "high", "max"):
            re_est = client.get(f"/api/estimate?preset={pre}&device={dev}&duration=210")
            assert re_est.status_code == 200
            ed = re_est.get_json()
            assert ed["estimated_seconds"] > 0
            print(f"  est {dev:4s} / {pre:4s}: {ed['estimated_seconds']:6.1f}s ({ed['device_name']}, cal={ed['calibrated']})")

    # 2. Cross-origin guard
    r = client.post("/api/cache/clear", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403, r.status_code
    print("CORS/Origin guard ok")

    # 3. SSRF guard on URLs
    for bad in ("http://127.0.0.1:8080/x.mp3", "http://localhost/a.mp3", "file:///etc/passwd", "http://192.168.1.1/a"):
        r = client.post("/api/separate/url", json={"url": bad, "preset": "fast", "device": "auto"})
        assert r.status_code == 400, (bad, r.status_code)
    print("SSRF guard ok")

    # 4. Upload + separate (fast preset) + Unicode filename
    wav_bytes = make_test_wav_bytes(4.0)
    r = client.post(
        "/api/separate/file",
        data={"file": (io.BytesIO(wav_bytes), "Café Bass — Test 01.wav"), "preset": "fast", "device": "auto"},
        content_type="multipart/form-data",
    )
    assert r.status_code == 202, r.get_data(as_text=True)
    jid = r.get_json()["id"]

    for _ in range(120):
        j = client.get(f"/api/jobs/{jid}").get_json()
        if j["status"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.25)
    assert j["status"] == "done", j
    key = j["cache_key"]
    assert key and not j["cache_hit"]
    print(f"separate ok in {j['elapsed']}s, key={key}")

    # 5. Cache hit on identical content with different filename
    r = client.post(
        "/api/separate/file",
        data={"file": (io.BytesIO(wav_bytes), "different_name.wav"), "preset": "fast", "device": "auto"},
        content_type="multipart/form-data",
    )
    jid2 = r.get_json()["id"]
    for _ in range(40):
        j2 = client.get(f"/api/jobs/{jid2}").get_json()
        if j2["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert j2["status"] == "done" and j2["cache_hit"] is True and j2["cache_key"] == key
    print("cache hit ok")

    # 6. Song metadata + peaks + stems + exports (WAV, FLAC, ZIP)
    meta = client.get(f"/api/songs/{key}").get_json()
    assert len(meta["peaks"]["bass"]) > 100
    for s in ("bass", "drums", "other"):
        r = client.get(f"/api/songs/{key}/stem/{s}")
        assert r.status_code == 200 and len(r.data) > 1000

    r = client.get(f"/api/songs/{key}/export?mode=mix&bass=0&drums=1&other=1&format=flac&label=no-bass")
    assert r.status_code == 200 and r.data[:4] == b"fLaC"

    r = client.get(f"/api/songs/{key}/export?mode=zip&format=wav")
    assert r.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r.data)) as zf:
        names = zf.namelist()
        assert len(names) == 3, names
    print("exports (WAV/FLAC/ZIP) ok")

    # 7. Delete song
    r = client.delete(f"/api/songs/{key}")
    assert r.status_code == 200
    assert client.get(f"/api/songs/{key}").status_code == 404
    print("delete song ok")
    print("ALL BACKEND TESTS PASSED")


if __name__ == "__main__":
    main()
