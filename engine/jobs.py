"""Background job queue with real progress, cancellation, and SSE fan-out."""
from __future__ import annotations

import queue
import shutil
import threading
import time
import uuid
from pathlib import Path

from . import analysis, audio, cache, downloader, hardware, runners, separator

ROOT = Path(__file__).resolve().parents[1]


class JobManager:
    def __init__(self, song_cache: cache.SongCache, model_dir: Path = ROOT / "models"):
        self.cache = song_cache
        self.model_dir = model_dir
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._subs: dict[str, list[queue.Queue]] = {}
        self._work: queue.Queue[dict] = queue.Queue()
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    def submit_file(self, temp_path: Path, title: str, preset: str, device: str) -> dict:
        return self._enqueue({
            "source_type": "file",
            "temp_path": temp_path,
            "title": title,
            "preset": preset,
            "device": device,
        })

    def submit_url(self, url: str, preset: str, device: str) -> dict:
        url = downloader.validate_url(url)
        return self._enqueue({
            "source_type": "url",
            "url": url,
            "title": url,
            "preset": preset,
            "device": device,
        })

    def _enqueue(self, spec: dict) -> dict:
        jid = uuid.uuid4().hex[:12]
        job = {
            "id": jid,
            "status": "queued",
            "stage": "queued",
            "title": spec["title"],
            "source_type": spec["source_type"],
            "preset": spec["preset"],
            "device": spec["device"],
            "progress": 0.0,
            "detail": "Waiting in queue...",
            "model": "",
            "provider": "",
            "pass_index": 0,
            "total_passes": 0,
            "chunk": 0,
            "total_chunks": 0,
            "elapsed": 0.0,
            "eta": None,
            "warnings": [],
            "error": None,
            "cache_key": None,
            "cache_hit": False,
            "started_at": None,
        }
        with self._lock:
            self._jobs[jid] = job
            self._cancels[jid] = threading.Event()
            self._subs[jid] = []
        spec["id"] = jid
        self._work.put(spec)
        return dict(job)

    def get(self, jid: str) -> dict | None:
        with self._lock:
            j = self._jobs.get(jid)
            if not j:
                return None
            out = dict(j)
            if out["started_at"] and out["status"] not in ("done", "error", "cancelled"):
                out["elapsed"] = round(time.time() - out["started_at"], 1)
            return out

    def cancel(self, jid: str) -> bool:
        with self._lock:
            ev = self._cancels.get(jid)
            j = self._jobs.get(jid)
            if not ev or not j:
                return False
            ev.set()
            if j["status"] == "queued":
                j["status"] = "cancelled"
                j["stage"] = "cancelled"
                j["detail"] = "Cancelled."
                self._notify_locked(jid, j)
            return True

    def subscribe(self, jid: str) -> queue.Queue | None:
        with self._lock:
            if jid not in self._jobs:
                return None
            q: queue.Queue = queue.Queue(maxsize=64)
            self._subs[jid].append(q)
            q.put_nowait(dict(self._jobs[jid]))
            return q

    def unsubscribe(self, jid: str, q: queue.Queue) -> None:
        with self._lock:
            lst = self._subs.get(jid)
            if lst and q in lst:
                lst.remove(q)

    def _update(self, jid: str, **fields) -> None:
        with self._lock:
            j = self._jobs[jid]
            j.update(fields)
            if j["started_at"] and j["status"] not in ("done", "error", "cancelled"):
                j["elapsed"] = round(time.time() - j["started_at"], 1)
            self._notify_locked(jid, j)

    def _notify_locked(self, jid: str, job: dict) -> None:
        snap = dict(job)
        for q in list(self._subs.get(jid, [])):
            try:
                q.put_nowait(snap)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(snap)
                except Exception:
                    pass

    def _run_loop(self) -> None:
        while True:
            spec = self._work.get()
            try:
                self._execute(spec)
            except Exception:
                pass
            finally:
                self._work.task_done()

    def _execute(self, spec: dict) -> None:
        jid = spec["id"]
        cancel_ev = self._cancels[jid]
        is_cancelled = cancel_ev.is_set
        t0 = time.time()
        temp_dir: Path | None = None
        temp_file: Path | None = spec.get("temp_path")

        if is_cancelled():
            self._update(jid, status="cancelled", stage="cancelled", detail="Cancelled.")
            return

        self._update(jid, status="running", started_at=t0)
        try:
            # 1. Acquire audio file (download if URL)
            if spec["source_type"] == "url":
                temp_dir = ROOT / "tmp" / f"dl_{jid}"
                self._update(jid, stage="downloading", detail="Downloading audio...", progress=0.0)
                dl_path, dl_title = downloader.download_audio(
                    spec["url"],
                    temp_dir,
                    progress=lambda p: self._update(
                        jid, stage="downloading", progress=round(p * 0.15, 4),
                        detail=f"Downloading audio ({int(p * 100)}%)...",
                    ),
                    cancel=is_cancelled,
                )
                temp_file = dl_path
                spec["title"] = dl_title
                self._update(jid, title=dl_title)

            assert temp_file is not None
            if is_cancelled():
                raise runners.Cancelled()

            # 2. Decode to 44.1 kHz stereo float32
            self._update(jid, stage="decoding", progress=0.15 if spec["source_type"] == "url" else 0.0,
                         detail="Decoding audio...")
            base_p = 0.15 if spec["source_type"] == "url" else 0.0
            mix = audio.decode(
                temp_file,
                progress=lambda p: self._update(
                    jid, stage="decoding", progress=round(base_p + p * 0.05, 4),
                    detail=f"Decoding audio ({int(p * 100)}%)...",
                ),
                cancel=is_cancelled,
            )
            duration = mix.shape[1] / audio.SR

            # 3. Cache check
            manifest = runners.load_manifest(self.model_dir)
            preset = spec["preset"]
            pcfg = manifest["presets"][preset]
            key = cache.make_key(audio.pcm_hash(mix), manifest["pipeline_version"], preset, pcfg)
            if self.cache.has(key):
                self._update(
                    jid,
                    status="done",
                    stage="done",
                    progress=1.0,
                    detail="Loaded from local cache.",
                    cache_key=key,
                    cache_hit=True,
                    elapsed=round(time.time() - t0, 2),
                    eta=0.0,
                )
                return

            # 4. Run AI inference
            inf_start = [None]
            pass_chunk_start = [None]

            def on_status(s: dict):
                stage = s["stage"]
                p_idx = s["pass_index"]
                n_pass = max(1, s["total_passes"])
                if stage == "loading_model":
                    pass_chunk_start[0] = None
                    frac = (p_idx - 1) / n_pass
                    self._update(
                        jid,
                        stage="loading_model",
                        model=s["model"],
                        provider=s["provider"],
                        pass_index=p_idx,
                        total_passes=n_pass,
                        chunk=0,
                        total_chunks=0,
                        progress=round(0.20 + frac * 0.75, 4),
                        detail=f"Preparing pass {p_idx}/{n_pass} on {s['provider']}...",
                    )
                elif stage == "separating":
                    now = time.time()
                    if inf_start[0] is None:
                        inf_start[0] = now
                    if pass_chunk_start[0] is None:
                        pass_chunk_start[0] = now
                    c, tc = s["chunk"], max(1, s["total_chunks"])
                    pass_frac = c / tc
                    overall_inf = ((p_idx - 1) + pass_frac) / n_pass
                    eta = None
                    if c >= 1 and tc > c:
                        # Estimate remaining time in current pass from actual chunk rate
                        dt_pass = now - pass_chunk_start[0]
                        if dt_pass > 0.1:
                            eta_pass = (dt_pass / c) * (tc - c)
                            # Scale gently if more passes remain
                            eta = round(eta_pass if p_idx == n_pass else eta_pass * (n_pass - p_idx + 1), 1)
                    self._update(
                        jid,
                        stage="separating",
                        model=s["model"],
                        provider=s["provider"],
                        pass_index=p_idx,
                        total_passes=n_pass,
                        chunk=c,
                        total_chunks=tc,
                        progress=round(0.20 + overall_inf * 0.75, 4),
                        eta=eta,
                        detail=f"Separating ({s['provider']}) — chunk {c}/{tc}",
                    )

            res = separator.separate_audio(
                mix,
                preset=preset,
                device_id=spec["device"],
                model_dir=self.model_dir,
                on_status=on_status,
                cancel=is_cancelled,
            )

            # 5. Analyze BPM & Key, then save to cache
            self._update(jid, stage="saving", progress=0.96, detail="Detecting BPM & key, saving stems...", eta=None)
            musical = analysis.analyze_stems(res["stems"], mix=mix)
            self.cache.save(key, res["stems"], {
                "title": spec["title"],
                "source_type": spec["source_type"],
                "duration": round(duration, 3),
                "sample_rate": audio.SR,
                "preset": preset,
                "models": res["models"],
                "providers": res["providers"],
                "warnings": res["warnings"],
                "elapsed": round(res["elapsed"], 2),
                **musical,
            })

            self._update(
                jid,
                status="done",
                stage="done",
                progress=1.0,
                detail="Separation complete.",
                warnings=res["warnings"],
                cache_key=key,
                elapsed=round(time.time() - t0, 2),
                eta=0.0,
            )
        except (runners.Cancelled, InterruptedError):
            self._update(jid, status="cancelled", stage="cancelled", detail="Cancelled by user.", eta=None)
        except (audio.AudioError, downloader.DownloadError, FileNotFoundError) as e:
            self._update(jid, status="error", stage="error", error=str(e), detail=str(e), eta=None)
        except Exception as e:
            self._update(jid, status="error", stage="error", error=f"Unexpected error: {e}", detail=str(e), eta=None)
        finally:
            if temp_dir and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            if spec["source_type"] == "file" and temp_file and temp_file.exists():
                try:
                    temp_file.unlink()
                except OSError:
                    pass
