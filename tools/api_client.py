"""Submit a video URL to the deployed Modal API and wait for the result.

  python -I tools/api_client.py URL [--start S --end E] [-o out.json]
         [--api https://scogold--vocaldetector-api.us-east.modal.run] [--keys ModalSecrets.txt.txt]

Credentials (Modal proxy auth token): env MODAL_KEY / MODAL_SECRET, or a gitignored file with lines
"Modal-Key: ..." and "Modal-Secret: ...".
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_API = "https://scogold--vocaldetector-api.us-east.modal.run"


def headers(keys_file):
    h = {"Content-Type": "application/json"}
    if os.environ.get("MODAL_KEY"):
        h["Modal-Key"], h["Modal-Secret"] = os.environ["MODAL_KEY"], os.environ["MODAL_SECRET"]
        return h
    for name in ([keys_file] if keys_file else ["ModalSecrets.txt", "ModalSecrets.txt.txt"]):
        p = Path(name)
        if p.exists():
            for line in p.read_text().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    h[k.strip()] = v.strip()
            return h
    sys.exit("no credentials: set MODAL_KEY/MODAL_SECRET or pass --keys")


def call(url, h, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers=h,
                                 method="POST" if body else "GET")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("-o", "--out", default="work/api_result.json")
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--keys")
    ap.add_argument("--poll", type=float, default=5)
    a = ap.parse_args()
    h = headers(a.keys)
    job = call(f"{a.api}/jobs", h, {"url": a.url, "start": a.start, "end": a.end})["job_id"]
    print(f"job {job}", flush=True)
    t0 = time.time()
    while True:
        r = call(f"{a.api}/jobs/{job}", h)
        if r["status"] != "running":
            break
        time.sleep(a.poll)
    print(f"{r['status']} after {time.time() - t0:.0f}s")
    if r["status"] == "error":
        sys.exit(r["error"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r["result"], indent=1))
    segs = r["result"]["segments"]
    print(f"{sum(s['label'] == 'sing' for s in segs)} sing, {sum(s['label'] == 'speech' for s in segs)} speech "
          f"-> {a.out}")


if __name__ == "__main__":
    main()
