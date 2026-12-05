"""BassLab local HTTP server (Flask + Waitress, bound exclusively to 127.0.0.1)."""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import signal
import socket
import threading
import time
import uuid
import webbrowser
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from flask import Flask, Response, jsonify, request, send_file, send_from_directory

from engine import analysis, audio, cache, downloader, hardware, jobs, runners, separator

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
STATIC_DIR = ROOT / "static"
TMP_DIR = ROOT / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTS = {
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus",
    ".mp4", ".mkv", ".mov", ".webm", ".wma", ".aiff", ".aif",
}


def safe_filename(name: str, fallback: str = "audio") -> str:
    """Unicode-preserving safe filename stem (strips path separators & control chars)."""
    name = os.path.basename(name or "").strip()
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(". ")
    return name[:120] or fallback


def create_app(port: int = 5173) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB upload cap

    song_cache = cache.SongCache(ROOT / "cache")
    job_mgr = jobs.JobManager(song_cache, MODELS_DIR)
    allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    @app.before_request
    def guard_origin():
        if request.method in ("POST", "DELETE", "PUT"):
            origin = request.headers.get("Origin")
            if origin and origin not in allowed_origins:
                return jsonify({"error": "Cross-origin requests are not allowed."}), 403
            ref = request.headers.get("Referer")
            if not origin and ref:
                p = urlparse(ref)
                if f"{p.scheme}://{p.netloc}" not in allowed_origins:
                    return jsonify({"error": "Cross-origin requests are not allowed."}), 403
        return None

    @app.after_request
    def security_headers(resp):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        return resp

    @app.get("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"ok": True})

    @app.get("/api/info")
    def info():
        manifest = runners.load_manifest(MODELS_DIR)
        models_status = {}
        for mid, spec in manifest["models"].items():
            p = MODELS_DIR / spec["file"]
            models_status[mid] = {
                "name": spec["name"],
                "present": p.is_file(),
                "size_bytes": p.stat().st_size if p.is_file() else spec["size_bytes"],
                "dml_compatible": spec.get("dml_compatible", True),
            }
        presets = {}
        for pid, pcfg in manifest["presets"].items():
            req_models = [p["model"] for p in pcfg["passes"]]
            presets[pid] = {
                "label": pcfg["label"],
                "description": pcfg["description"],
                "ready": all(models_status[m]["present"] for m in req_models),
                "models": [manifest["models"][m]["name"] for m in req_models],
            }
        return jsonify({
            "devices": hardware.list_devices(),
            "presets": presets,
            "models": models_status,
            "cache_bytes": song_cache.total_size_bytes(),
            "ytdlp_version": downloader.ytdlp_version(),
        })

    @app.get("/api/estimate")
    def estimate():
        preset = request.args.get("preset", "high")
        device = request.args.get("device", "auto")
        try:
            dur = float(request.args.get("duration", "210"))
        except ValueError:
            dur = 210.0
        try:
            res = separator.estimate_time(dur, preset=preset, device_id=device, model_dir=MODELS_DIR)
            return jsonify(res)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

    @app.post("/api/separate/file")
    def separate_file():
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded."}), 400
        f = request.files["file"]
        if not f.filename:
            return jsonify({"error": "No file selected."}), 400
        ext = Path(f.filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTS:
            return jsonify({"error": f"Unsupported file type '{ext}'."}), 400

        preset = request.form.get("preset", "high")
        device = request.form.get("device", "auto")
        manifest = runners.load_manifest(MODELS_DIR)
        if preset not in manifest["presets"]:
            return jsonify({"error": "Invalid preset."}), 400

        title = Path(f.filename).stem
        tmp_path = TMP_DIR / f"upload_{uuid.uuid4().hex[:10]}{ext or '.bin'}"
        f.save(str(tmp_path))
        job = job_mgr.submit_file(tmp_path, title=title, preset=preset, device=device)
        return jsonify(job), 202

    @app.post("/api/separate/url")
    def separate_url():
        data = request.get_json(silent=True) or {}
        url = (data.get("url") or "").strip()
        preset = data.get("preset", "high")
        device = data.get("device", "auto")
        manifest = runners.load_manifest(MODELS_DIR)
        if preset not in manifest["presets"]:
            return jsonify({"error": "Invalid preset."}), 400
        try:
            job = job_mgr.submit_url(url=url, preset=preset, device=device)
        except downloader.DownloadError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify(job), 202

    @app.get("/api/jobs/<jid>")
    def get_job(jid: str):
        j = job_mgr.get(jid)
        if not j:
            return jsonify({"error": "Job not found."}), 404
        return jsonify(j)

    @app.post("/api/jobs/<jid>/cancel")
    def cancel_job(jid: str):
        if not job_mgr.cancel(jid):
            return jsonify({"error": "Job not found."}), 404
        return jsonify({"ok": True})

    @app.get("/api/jobs/<jid>/events")
    def job_events(jid: str):
        q = job_mgr.subscribe(jid)
        if q is None:
            return jsonify({"error": "Job not found."}), 404

        def stream():
            try:
                while True:
                    try:
                        snap = q.get(timeout=15)
                        yield f"data: {json.dumps(snap)}\n\n"
                        if snap["status"] in ("done", "error", "cancelled"):
                            break
                    except Exception:
                        yield ": keepalive\n\n"
            finally:
                job_mgr.unsubscribe(jid, q)

        return Response(stream(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/songs")
    def list_songs():
        return jsonify({
            "songs": song_cache.list_songs(),
            "cache_bytes": song_cache.total_size_bytes(),
        })

    @app.get("/api/songs/<key>")
    def get_song(key: str):
        meta = song_cache.get_meta(key)
        if not meta:
            return jsonify({"error": "Song not found."}), 404
        # Backfill BPM, beat grid & key for songs cached before analysis was added
        if "beats" not in meta or "key_root" not in meta:
            try:
                stems = {s: audio.read_wav(song_cache.stem_path(key, s)) for s in ("bass", "drums", "other")}
                musical = analysis.analyze_stems(stems)
                meta.update(musical)
                with open(song_cache._entry_dir(key) / "meta.json", "w", encoding="utf-8") as f:
                    json.dump(meta, f)
            except Exception:
                pass
        return jsonify(meta)

    @app.delete("/api/songs/<key>")
    def delete_song(key: str):
        try:
            ok = song_cache.delete(key)
        except ValueError:
            return jsonify({"error": "Invalid key."}), 400
        if not ok:
            return jsonify({"error": "Song not found."}), 404
        return jsonify({"ok": True, "cache_bytes": song_cache.total_size_bytes()})

    @app.post("/api/cache/clear")
    def clear_cache():
        n = song_cache.clear_all()
        return jsonify({"ok": True, "removed": n, "cache_bytes": song_cache.total_size_bytes()})

    @app.get("/api/songs/<key>/stem/<stem>")
    def get_stem(key: str, stem: str):
        try:
            p = song_cache.stem_path(key, stem)
        except (ValueError, FileNotFoundError):
            return jsonify({"error": "Stem not found."}), 404
        mime = "audio/flac" if p.suffix.lower() == ".flac" else "audio/wav"
        return send_file(p, mimetype=mime, conditional=True)

    @app.get("/api/songs/<key>/export")
    def export_song(key: str):
        meta = song_cache.get_meta(key)
        if not meta:
            return jsonify({"error": "Song not found."}), 404
        mode = request.args.get("mode", "mix")
        fmt = request.args.get("format", "wav").lower()
        if fmt not in ("wav", "flac"):
            return jsonify({"error": "Invalid format."}), 400
        base = safe_filename(meta.get("title", "song"))

        if mode == "stem":
            stem = request.args.get("stem", "bass")
            try:
                p = song_cache.stem_path(key, stem)
            except (ValueError, FileNotFoundError):
                return jsonify({"error": "Stem not found."}), 404
            if p.suffix.lower() == f".{fmt}":
                mime = "audio/flac" if fmt == "flac" else "audio/wav"
                return send_file(p, mimetype=mime, as_attachment=True,
                                 download_name=f"{base} - {stem}.{fmt}")
            wav = audio.read_wav(p)
            data = audio.encode_bytes(wav, fmt=fmt)
            mime = "audio/flac" if fmt == "flac" else "audio/wav"
            return send_file(io.BytesIO(data), mimetype=mime, as_attachment=True,
                             download_name=f"{base} - {stem}.{fmt}")

        if mode == "zip":
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
                for s in ("bass", "drums", "other"):
                    p = song_cache.stem_path(key, s)
                    if p.suffix.lower() == f".{fmt}":
                        zf.write(p, arcname=f"{base} - {s}.{fmt}")
                    else:
                        zf.writestr(f"{base} - {s}.{fmt}", audio.encode_bytes(audio.read_wav(p), fmt=fmt))
            buf.seek(0)
            return send_file(buf, mimetype="application/zip", as_attachment=True,
                             download_name=f"{base} - stems.zip")

        if mode == "mix":
            def gain(name: str) -> float:
                try:
                    return max(0.0, min(2.0, float(request.args.get(name, "1.0"))))
                except ValueError:
                    return 1.0

            gb, gd, go = gain("bass"), gain("drums"), gain("other")
            label = safe_filename(request.args.get("label", "mix"), fallback="mix")
            mix = (audio.read_wav(song_cache.stem_path(key, "bass")) * gb
                   + audio.read_wav(song_cache.stem_path(key, "drums")) * gd
                   + audio.read_wav(song_cache.stem_path(key, "other")) * go)
            peak = float(np.max(np.abs(mix))) if mix.size else 0.0
            if peak > 0.99:
                mix = mix * (0.99 / peak)
            data = audio.encode_bytes(mix, fmt=fmt)
            mime = "audio/wav" if fmt == "wav" else "audio/flac"
            return send_file(io.BytesIO(data), mimetype=mime, as_attachment=True,
                             download_name=f"{base} - {label}.{fmt}")

        return jsonify({"error": "Invalid export mode."}), 400

    @app.post("/api/tools/update-ytdlp")
    def update_ytdlp():
        try:
            res = downloader.update_ytdlp()
            return jsonify(res)
        except downloader.DownloadError as e:
            return jsonify({"error": str(e)}), 500

    @app.post("/api/shutdown")
    def shutdown():
        def _stop():
            time.sleep(0.3)
            os.kill(os.getpid(), signal.SIGTERM)
        threading.Thread(target=_stop, daemon=True).start()
        return jsonify({"ok": True})

    return app


def pick_port(preferred: int = 5173) -> int:
    for p in [preferred] + list(range(preferred + 1, preferred + 20)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    ap = argparse.ArgumentParser(description="BassLab local server")
    ap.add_argument("--port", type=int, default=5173)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    port = pick_port(args.port)
    url = f"http://127.0.0.1:{port}"
    app = create_app(port=port)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    print(f"BassLab running at {url}  (Ctrl+C to stop)", flush=True)
    from waitress import serve
    serve(app, host="127.0.0.1", port=port, threads=8, channel_timeout=300)


if __name__ == "__main__":
    main()
