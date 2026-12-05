"""Isolated URL audio downloader built on yt-dlp.

- Runs yt-dlp as a subprocess (list args, no shell) so downloader failures or
  updates never affect local-file separation.
- Validates URLs and blocks private/loopback/link-local targets (SSRF guard).
- Downloads the best available native audio stream without lossy transcoding;
  PyAV decodes the downloaded file directly.
"""
from __future__ import annotations

import ipaddress
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
PCT_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")
TITLE_DEST_RE = re.compile(r"\[download\]\s+Destination:\s+(.+)")


class DownloadError(Exception):
    pass


def validate_url(url: str) -> str:
    url = (url or "").strip()
    if not url or len(url) > 2048:
        raise DownloadError("Please enter a valid URL.")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise DownloadError("Only http:// and https:// URLs are supported.")
    host = parsed.hostname
    if not host:
        raise DownloadError("URL is missing a hostname.")
    if host.lower() in ("localhost", "localhost.localdomain"):
        raise DownloadError("Local network addresses are not allowed.")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as e:
        raise DownloadError(f"Could not resolve hostname '{host}'. Check your internet connection.") from e
    for _, _, _, _, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                or ip.is_reserved or ip.is_unspecified):
            raise DownloadError("Private or local network URLs are blocked for security.")
    return url


def _find_deno() -> str | None:
    plat = "windows" if os.name == "nt" else "linux"
    exe = "deno.exe" if os.name == "nt" else "deno"
    local = ROOT / "tools" / plat / exe
    if local.is_file():
        return str(local)
    return None


def _friendly_error(stderr_text: str) -> str:
    low = stderr_text.lower()
    if "drm" in low or "widevine" in low:
        return "This content is DRM-protected and cannot be downloaded."
    if "private video" in low or "sign in" in low or "login required" in low or "members-only" in low:
        return "This content requires authentication or is private and cannot be downloaded."
    if "unavailable" in low or "removed" in low or "not available" in low:
        return "This audio/video is unavailable or has been removed."
    if "unsupported url" in low:
        return "This URL is not supported by yt-dlp."
    if "timed out" in low or "unable to download webpage" in low or "getaddrinfo" in low:
        return "Network error while downloading. Check your internet connection."
    lines = [ln.strip() for ln in stderr_text.splitlines() if "ERROR:" in ln]
    if lines:
        return lines[-1].replace("ERROR:", "").strip()
    return "Download failed. You can try updating yt-dlp in the settings panel."


def download_audio(
    url: str,
    dest_dir: Path,
    progress: Callable[[float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> tuple[Path, str]:
    """Download best audio stream from ``url`` into ``dest_dir``.

    Returns ``(downloaded_file_path, title)``.
    """
    url = validate_url(url)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(dest_dir / "%(title).120B.%(ext)s")

    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--no-playlist",
        "--no-part",
        "--newline",
        "--no-warnings",
        "--restrict-filenames",
        "-f", "bestaudio/best",
        "-o", out_tmpl,
        "--print", "after_move:BASSLAB_FILE:%(filepath)s",
        "--print", "BASSLAB_TITLE:%(title)s",
    ]
    deno = _find_deno()
    if deno:
        cmd.extend(["--js-runtimes", f"deno:{deno}"])
    cmd.append(url)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    filepath: Path | None = None
    title: str | None = None
    stderr_lines: list[str] = []

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel and cancel():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                raise InterruptedError("Download cancelled")
            line = line.strip()
            if line.startswith("BASSLAB_FILE:"):
                filepath = Path(line[len("BASSLAB_FILE:"):].strip())
            elif line.startswith("BASSLAB_TITLE:"):
                title = line[len("BASSLAB_TITLE:"):].strip()
            else:
                m = PCT_RE.search(line)
                if m and progress:
                    progress(min(float(m.group(1)) / 100.0, 1.0))
        stderr_text = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
    except InterruptedError:
        raise
    except Exception as e:
        proc.kill()
        raise DownloadError(f"Download error: {e}") from e

    if rc != 0:
        raise DownloadError(_friendly_error(stderr_text))

    if filepath is None or not filepath.is_file():
        files = [p for p in dest_dir.iterdir() if p.is_file()]
        if not files:
            raise DownloadError("Download finished, but no audio file was saved.")
        filepath = max(files, key=lambda p: p.stat().st_size)

    return filepath, (title or filepath.stem)


def ytdlp_version() -> str:
    try:
        r = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--version"],
            capture_output=True, text=True, timeout=10,
        )
        return r.stdout.strip() or "unknown"
    except Exception:
        return "not installed"


def update_ytdlp() -> dict:
    """Update yt-dlp independently via pip without touching other dependencies."""
    old_ver = ytdlp_version()
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--upgrade", "--no-deps", "yt-dlp"],
        capture_output=True, text=True, timeout=120,
    )
    if r.returncode != 0:
        raise DownloadError(f"Failed to update yt-dlp: {r.stderr.strip()[-300:]}")
    new_ver = ytdlp_version()
    return {"previous": old_ver, "current": new_ver, "updated": new_ver != old_ver}
