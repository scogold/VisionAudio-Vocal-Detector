"""Run the detector locally.

  python -I -m vocaldetector.cli VIDEO [VIDEO ...] -o OUT_DIR [--features DIR] [--config FILE] [--profile fast]

Writes OUT_DIR/<stem>.json (schema v1) and, with --features, DIR/<stem>.npz (for eval/tune.py).
Set PYTHONPATH=src (or pip install -e .) first.
"""
import argparse
import json
from pathlib import Path

from .pipeline import Detector, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--features")
    ap.add_argument("--config")
    ap.add_argument("--profile", default="accurate", help="accurate (default) or fast; see config.yaml profiles")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.features:
        Path(a.features).mkdir(parents=True, exist_ok=True)
    det = Detector(load_config(a.config, a.profile))
    for v in a.videos:
        stem = Path(v).stem
        dest = out / f"{stem}.json"
        if a.skip_existing and dest.exists():
            continue
        res = det.run(v, clip_id=stem, features_out=Path(a.features) / f"{stem}.npz" if a.features else None)
        dest.write_text(json.dumps(res, indent=1))
        n = sum(s["label"] == "sing" for s in res["segments"])
        print(f"{stem}: {n} sing segs, {len(res['segments']) - n} speech, {res['generator']['params']['runtime_s']}s",
              flush=True)


if __name__ == "__main__":
    main()
