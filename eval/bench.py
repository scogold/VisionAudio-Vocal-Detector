"""Per-stage speed benchmark: runs the full detector on some clips and prints where the time goes.

  .venv/Scripts/python -I eval/bench.py dataset/videos/bs_01*.mp4 dataset/videos/kglw_01*.mp4 -o work/bench/base

Model load is timed separately; the first clip also pays CUDA/cuDNN warm-up, so it is run twice
unless --no-warmup. Predictions are written to -o so accuracy can be scored with eval/evaluate.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
import yaml  # noqa: E402

from vocaldetector.pipeline import Detector, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("-o", "--out", default="work/bench/run")
    ap.add_argument("--config", default=None)
    ap.add_argument("--profile", default="accurate")
    ap.add_argument("--no-faces", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--features", help="also cache features here (<clip>.npz, <clip>_faces.npz) for re-fitting")
    ap.add_argument("--set", action="append", default=[], metavar="a.b=value",
                    help="override a config value, e.g. --set faces.fps=5 --set parallel=false")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config, a.profile)
    for kv in a.set:
        k, v = kv.split("=", 1)
        *path, last = k.split(".")
        d = cfg
        for p in path:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(v)

    t0 = time.perf_counter()
    det = Detector(cfg, faces=not a.no_faces)
    load_s = time.perf_counter() - t0
    if not a.no_warmup:
        det.run(a.videos[0])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    rows = []
    for v in a.videos:
        fo = None
        if a.features:
            Path(a.features).mkdir(parents=True, exist_ok=True)
            fo = Path(a.features) / f"{Path(v).stem}.npz"
        res = det.run(v, features_out=fo)
        p = res["generator"]["params"]
        rows.append((Path(v).stem, res["video"]["duration_s"], p["runtime_s"], p["timing"]))
        (out / f"{Path(v).stem}.json").write_text(json.dumps(res, indent=1))
        print(f"{Path(v).stem}: {p['runtime_s']}s", flush=True)

    stages = list(dict.fromkeys(k for *_, tm in rows for k in tm))
    dur = sum(r[1] for r in rows)
    tot = sum(r[2] for r in rows)
    print(f"\nmodel load {load_s:.1f}s | {len(rows)} clips, {dur / 60:.1f} min of video in {tot:.1f}s "
          f"= {dur / tot:.1f}x realtime")
    if torch.cuda.is_available():
        print(f"peak GPU memory (torch) {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"\n{'stage':<14}{'s/clip':>8}{'share':>8}")
    summ = {}
    for s in stages:
        x = sum(tm.get(s, 0) for *_, tm in rows) / len(rows)
        summ[s] = round(x, 2)
        print(f"{s:<14}{x:>8.2f}{x / (tot / len(rows)):>8.0%}")
    other = tot / len(rows) - sum(summ.values())
    print(f"{'(untimed)':<14}{other:>8.2f}")
    (out / "_bench.json").write_text(json.dumps({"overrides": a.set, "load_s": round(load_s, 1),
                                                 "x_realtime": round(dur / tot, 2),
                                                 "per_clip_s": round(tot / len(rows), 2), "stages": summ,
                                                 "clips": [r[:3] for r in rows]}, indent=1))


if __name__ == "__main__":
    main()
