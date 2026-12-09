"""Public backend for the web interface (https://scottgoldin.com/vocaldetector).

A separate Modal app from `modal_app.py`, so the two can be deployed independently. It takes a browser
upload, stores it in the `vocaldetector-inputs` volume under a random name, and runs the already-deployed
`vocaldetector` / `VocalDetector.detect` on it as `vol:<name>`.

Deploy:  modal deploy web/modal_web.py
Test:    curl -F file=@clip.mp4 -F start=30 -F end=60 -H "Origin: http://localhost:8000" <url>/jobs

HTTP API (no auth; CORS-restricted, capped; see the constants below):
  POST /jobs   multipart: file=<video>, start=<s, optional>, end=<s, optional>  -> {"job_id": "..."}
  GET  /jobs/{id}  -> {"status": "running"} | {"status": "done", "result": {...}} | {"status": "error", "error": "..."}
  GET  /limits     -> the caps below and today's usage
"""
import time
from pathlib import Path

import modal

# ---- cost and abuse limits (this is a public GPU endpoint) -------------------------------------------
MAX_UPLOAD_MB = 300            # request body cap
MAX_CLIP_S = 300.0             # analysed length (end - start) cap, checked with ffprobe before spawning
MAX_ACTIVE_JOBS = 3            # jobs running or queued at once, across all visitors
MAX_JOBS_PER_DAY = 40          # all visitors, UTC day
MAX_JOBS_PER_IP_PER_DAY = 5    # per client IP (stored as a salted hash), UTC day
JOB_TIMEOUT_S = 1800           # a job that takes longer is abandoned
STALE_INPUT_S = 3 * 3600       # the sweeper deletes uploads older than this (normally deleted when the job ends)
ALLOWED_ORIGINS = ["https://scottgoldin.com", "https://www.scottgoldin.com"]
ALLOWED_ORIGIN_REGEX = r"http://(localhost|127\.0\.0\.1)(:\d+)?"   # local development
# -------------------------------------------------------------------------------------------------------

APP = "vocaldetector-web"
INPUTS = "/inputs"
PREFIX = "web-"                # uploaded files are named web-<random>.<ext>
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}

image = (modal.Image.debian_slim(python_version="3.12")
         .apt_install("ffmpeg")
         .pip_install("fastapi[standard]", "python-multipart"))

app = modal.App(APP, image=image)
inputs = modal.Volume.from_name("vocaldetector-inputs", create_if_missing=True)
state = modal.Dict.from_name("vocaldetector-web-state", create_if_missing=True)


def _today():
    return time.strftime("%Y-%m-%d", time.gmtime())


def _active():
    """Job ids still running; prunes entries whose job has ended (or that are older than the timeout)."""
    jobs = state.get("active", {})
    now = time.time()
    live = {}
    for job_id, t0 in jobs.items():
        if now - t0 > JOB_TIMEOUT_S + 600:
            continue
        try:
            modal.FunctionCall.from_id(job_id).get(timeout=0)
            continue  # finished
        except TimeoutError:
            live[job_id] = t0
        except Exception:
            continue  # failed or unknown
    if live != jobs:
        state["active"] = live
    return live


def _remove_input(name):
    try:
        inputs.remove_file(f"/{name}")
    except Exception:
        pass


@app.function(volumes={INPUTS: inputs}, timeout=JOB_TIMEOUT_S + 300)
def run_job(name: str, start: float | None, end: float | None) -> dict:
    """Run the GPU detector on an uploaded file, then delete the upload whatever happens."""
    try:
        det = modal.Cls.from_name("vocaldetector", "VocalDetector")()
        result = det.detect.remote(f"vol:{name}", start, end)
        result["video"]["file"] = "upload"   # don't echo internal storage names
        return result
    finally:
        _remove_input(name)


@app.function(volumes={INPUTS: inputs}, schedule=modal.Period(hours=3))
def sweep_inputs():
    """Backstop: delete uploads left behind by crashed requests."""
    inputs.reload()
    now = time.time()
    for p in Path(INPUTS).glob(f"{PREFIX}*"):
        if now - p.stat().st_mtime > STALE_INPUT_S:
            _remove_input(p.name)


@app.function(volumes={INPUTS: inputs}, timeout=600)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def api():
    import hashlib
    import json
    import os
    import secrets
    import subprocess

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware

    web = FastAPI(title="JamCut Vocal Detector (public)")
    web.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_origin_regex=ALLOWED_ORIGIN_REGEX,
                       allow_methods=["GET", "POST"], allow_headers=["*"], max_age=3600)
    state.put("salt", secrets.token_hex(16), skip_if_exists=True)
    salt = state["salt"]

    def client_key(req: Request):
        fwd = req.headers.get("x-forwarded-for", "")
        ip = fwd.split(",")[0].strip() or (req.client.host if req.client else "unknown")
        return hashlib.sha256((salt + ip).encode()).hexdigest()[:16]

    def usage():
        return state.get(f"day:{_today()}", 0)

    @web.get("/health")
    def health():
        return {"ok": True}

    @web.get("/limits")
    def limits():
        return {"max_upload_mb": MAX_UPLOAD_MB, "max_clip_s": MAX_CLIP_S, "max_active_jobs": MAX_ACTIVE_JOBS,
                "max_jobs_per_day": MAX_JOBS_PER_DAY, "max_jobs_per_ip_per_day": MAX_JOBS_PER_IP_PER_DAY,
                "jobs_today": usage(), "active_jobs": len(_active())}

    @web.post("/jobs")
    async def submit(req: Request):
        # cheap checks first, before reading the body
        size = int(req.headers.get("content-length") or 0)
        if size > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB). Trim or compress it first.")
        ip_key = f"ip:{_today()}:{client_key(req)}"
        if usage() >= MAX_JOBS_PER_DAY:
            raise HTTPException(429, "The daily job limit for this demo has been reached. Try again tomorrow (UTC).")
        if state.get(ip_key, 0) >= MAX_JOBS_PER_IP_PER_DAY:
            raise HTTPException(429, f"You've used today's {MAX_JOBS_PER_IP_PER_DAY} jobs. Try again tomorrow (UTC).")
        if len(_active()) >= MAX_ACTIVE_JOBS:
            raise HTTPException(503, "The detector is busy with other visitors' jobs. Try again in a few minutes.")

        form = await req.form(max_files=1, max_fields=4)
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(400, "No video file in the request (field 'file').")
        ext = Path(upload.filename or "").suffix.lower()
        if ext not in VIDEO_EXT:
            ext = ".mp4"

        def num(k):
            v = form.get(k)
            if v in (None, "", "null"):
                return None
            try:
                x = float(v)
            except ValueError:
                raise HTTPException(400, f"'{k}' must be a number of seconds.")
            if not (0 <= x < 24 * 3600):
                raise HTTPException(400, f"'{k}' is out of range.")
            return x
        start, end = num("start"), num("end")

        name = f"{PREFIX}{secrets.token_urlsafe(12)}{ext}"
        dest = Path(INPUTS) / name
        written = 0
        try:
            with open(dest, "wb") as f:
                while chunk := await upload.read(1 << 20):
                    written += len(chunk)
                    if written > MAX_UPLOAD_MB * 1024 * 1024:
                        raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB).")
                    f.write(chunk)
            try:
                out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
                                      "-show_streams", str(dest)], check=True, capture_output=True, text=True,
                                     timeout=60).stdout
                info = json.loads(out)
                duration = float(info["format"]["duration"])
                has_audio = any(s.get("codec_type") == "audio" for s in info["streams"])
                has_video = any(s.get("codec_type") == "video" for s in info["streams"])
            except Exception:
                raise HTTPException(400, "Couldn't read that file as a video.")
            if not has_audio:
                raise HTTPException(400, "That video has no audio track.")
            if not has_video:
                raise HTTPException(400, "That file has no video track.")
            s = start or 0.0
            e = min(end, duration) if end is not None else duration
            if s >= e:
                raise HTTPException(400, "Start must be before end (and inside the video).")
            if e - s > MAX_CLIP_S + 0.5:
                raise HTTPException(400, f"Clip is {e - s:.0f} s; the limit is {MAX_CLIP_S:.0f} s. Set start/end.")
            if e - s < 3:
                raise HTTPException(400, "Clip is too short (under 3 s).")
            inputs.commit()
        except BaseException:
            dest.unlink(missing_ok=True)
            inputs.commit()
            raise

        trim = start is not None or end is not None
        call = run_job.spawn(name, s if trim else None, e if trim else None)
        state[f"day:{_today()}"] = usage() + 1
        state[ip_key] = state.get(ip_key, 0) + 1
        active = state.get("active", {})
        active[call.object_id] = time.time()
        state["active"] = active
        state[f"job:{call.object_id}"] = time.time()  # only jobs created here can be polled
        return {"job_id": call.object_id, "clip_s": round(e - s, 2)}

    @web.get("/jobs/{job_id}")
    def status(job_id: str):
        if not job_id.startswith("fc-") or len(job_id) > 64 or not state.contains(f"job:{job_id}"):
            raise HTTPException(404, "unknown job id")
        try:
            call = modal.FunctionCall.from_id(job_id)
        except Exception:
            raise HTTPException(404, "unknown job id")
        try:
            return {"status": "done", "result": call.get(timeout=0)}
        except TimeoutError:
            return {"status": "running"}
        except Exception as e:  # the job itself failed
            msg = str(e).splitlines()[0][:300] if str(e) else ""
            return {"status": "error", "error": f"{type(e).__name__}: {msg}"}

    return web
