"""Video ingest: ffmpeg discovery, probing, audio extraction, URL download."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

_WINGET = Path(r"C:\Users\Scott\AppData\Local\Microsoft\WinGet\Packages"
               r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin")


def ff(tool):
    """Path to ffmpeg/ffprobe: $VD_FFMPEG_DIR, then PATH, then the local winget install."""
    exe = tool + (".exe" if os.name == "nt" else "")
    if os.environ.get("VD_FFMPEG_DIR"):
        return str(Path(os.environ["VD_FFMPEG_DIR"]) / exe)
    found = shutil.which(tool)
    if found:
        return found
    if (_WINGET / exe).exists():
        return str(_WINGET / exe)
    raise FileNotFoundError(f"{tool} not found; set VD_FFMPEG_DIR")


def probe(video):
    out = subprocess.run([ff("ffprobe"), "-v", "error", "-print_format", "json", "-show_format",
                          "-show_streams", str(video)], check=True, capture_output=True, text=True).stdout
    info = json.loads(out)
    meta = {"duration_s": round(float(info["format"]["duration"]), 2)}
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if v:
        num, den = v.get("avg_frame_rate", "0/1").split("/")
        meta.update(fps=round(float(num) / float(den), 3) if float(den) else None,
                    width=int(v["width"]), height=int(v["height"]))
    return meta


def load_audio(video, sr=44100):
    """Decode the audio track to float32 stereo (n, 2) at `sr`."""
    raw = subprocess.run([ff("ffmpeg"), "-v", "error", "-i", str(video), "-vn", "-ac", "2", "-ar", str(sr),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy(), sr


def download(url, dest_dir, start=None, end=None):
    """Fetch a video URL into dest_dir. YouTube and similar go through yt-dlp; plain files via httpx."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if any(h in url for h in ("youtube.com", "youtu.be", "vimeo.com")) or start is not None:
        cmd = ["yt-dlp", "--no-playlist", "-f", "bv*[height<=720]+ba/b[height<=720]/b",
               "--merge-output-format", "mp4", "-o", str(dest_dir / "input.%(ext)s")]
        if start is not None:
            cmd += ["--download-sections", f"*{start}-{end if end is not None else 'inf'}",
                    "--force-keyframes-at-cuts"]
        subprocess.run(cmd + [url], check=True)
        return next(dest_dir.glob("input.*"))
    import httpx
    path = dest_dir / ("input" + (Path(url.split("?")[0]).suffix or ".mp4"))
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    return path


def cut(video, dest_dir, start=None, end=None):
    """Re-encode the [start, end] section of a local video into dest_dir (frame-accurate)."""
    out = Path(dest_dir) / ("input" + Path(video).suffix)
    cmd = [ff("ffmpeg"), "-y", "-v", "error"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(video)]
    if end is not None:
        cmd += ["-t", str(end - (start or 0))]
    subprocess.run(cmd + ["-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", str(out)], check=True)
    return out


def save_wav(path, x, sr):
    sf.write(str(path), x, sr)
