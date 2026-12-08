"""Modal deployment: async vocal-detection job API on an L4 GPU.

One-time:   modal token new
            modal run modal_app.py::download_weights
Deploy:     modal deploy modal_app.py
Smoke test: modal run modal_app.py --url "https://www.youtube.com/watch?v=WgqaxMOKfnI" --start 30 --end 90

HTTP API (proxy-auth protected: send Modal-Key / Modal-Secret headers from a Modal proxy auth token):
  POST /jobs        {"url": "...", "start": 30, "end": 330}   -> {"job_id": "..."}
  GET  /jobs/{id}   -> {"status": "running"} | {"status": "done", "result": {...schema v1...}}
                       | {"status": "error", "error": "..."}
"""
from pathlib import Path

import modal

APP = "vocaldetector"
WEIGHTS = "/weights"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    # one resolve with exact pins: separate steps let pip move torch past torchaudio (ABI mismatch)
    .pip_install("torch==2.11.0", "torchaudio==2.11.0", "numpy", "scipy", "soundfile", "pyyaml", "demucs",
                 "torchcrepe", "transformers", "scikit-learn", "httpx", "yt-dlp", "fastapi[standard]",
                 # stage B (who): onnxruntime-gpu 1.22 = CUDA 12 + cuDNN 9, same as torch cu128
                 "insightface", "onnxruntime-gpu==1.22.0", "opencv-python-headless", "scenedetect",
                 extra_index_url="https://download.pytorch.org/whl/cu128")
    .env({"TORCH_HOME": f"{WEIGHTS}/torch", "HF_HOME": f"{WEIGHTS}/hf", "INSIGHTFACE_HOME": f"{WEIGHTS}/insightface",
          "PYTHONPATH": "/root/src"})
    .add_local_dir(Path(__file__).parent / "src", "/root/src")
)

app = modal.App(APP, image=image)
weights = modal.Volume.from_name("vocaldetector-weights", create_if_missing=True)
# uploaded inputs: `modal run modal_app.py --file x.mp4` puts files here; jobs reference them as "vol:<name>"
inputs = modal.Volume.from_name("vocaldetector-inputs", create_if_missing=True)
INPUTS = "/inputs"


@app.function(volumes={WEIGHTS: weights}, timeout=1800)  # CPU is enough to fetch weights
def download_weights():
    """Populate the weights volume once (Demucs, CREPE ships in the wheel, AST from HF, InsightFace buffalo_l)."""
    from vocaldetector.pipeline import Detector
    Detector()
    weights.commit()
    return "ok"


@app.cls(gpu="L4", volumes={WEIGHTS: weights, INPUTS: inputs}, timeout=1800, scaledown_window=300)
class VocalDetector:
    @modal.enter()
    def load(self):
        from vocaldetector.pipeline import Detector
        self.det = Detector()

    @modal.method()
    def detect(self, url: str, start: float | None = None, end: float | None = None) -> dict:
        import tempfile

        from vocaldetector import ingest
        with tempfile.TemporaryDirectory() as tmp:
            if url.startswith("vol:"):  # file uploaded to the inputs volume (YouTube blocks datacenter IPs)
                inputs.reload()
                src = Path(INPUTS) / url[4:]
                if not src.is_file() or Path(INPUTS).resolve() not in src.resolve().parents:
                    raise FileNotFoundError(url)
                video = ingest.cut(str(src), tmp, start, end) if start is not None or end is not None else str(src)
            else:
                video = ingest.download(url, tmp, start, end)
            result = self.det.run(video, clip_id=Path(video).stem)
        result["video"]["file"] = url
        if start is not None:
            result["video"]["source_start_s"] = start
        return result


@app.function(image=image)
@modal.asgi_app(requires_proxy_auth=True)
def api():
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    web = FastAPI(title="JamCut Vocal Detector")

    class Job(BaseModel):
        url: str
        start: float | None = None
        end: float | None = None

    @web.post("/jobs")
    def submit(job: Job):
        call = VocalDetector().detect.spawn(job.url, job.start, job.end)
        return {"job_id": call.object_id}

    @web.get("/jobs/{job_id}")
    def status(job_id: str):
        try:
            call = modal.FunctionCall.from_id(job_id)
        except Exception:
            raise HTTPException(404, "unknown job id")
        try:
            return {"status": "done", "result": call.get(timeout=0)}
        except TimeoutError:
            return {"status": "running"}
        except Exception as e:  # the job itself failed
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}

    @web.get("/health")
    def health():
        return {"ok": True}

    return web


@app.local_entrypoint()
def main(url: str = "", file: str = "", start: float = None, end: float = None,
         out: str = "work/modal_result.json"):
    """Pass --url (http/YouTube) or --file (a local video, uploaded to the inputs volume first)."""
    import json
    if file:
        name = Path(file).name
        with inputs.batch_upload(force=True) as b:
            b.put_file(file, f"/{name}")
        url = f"vol:{name}"
        print(f"uploaded {file} -> {url}")
    res = VocalDetector().detect.remote(url, start, end)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    n = sum(s["label"] == "sing" for s in res["segments"])
    print(f"{n} sing segments, runtime {res['generator']['params']['runtime_s']}s -> {out}")
