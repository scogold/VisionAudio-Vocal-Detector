"""Score predicted label files against reference labels (schema v1).

  python -I eval/evaluate.py PRED_DIR [REF_DIR=dataset/labels] [--clips PREFIX,...] [--json OUT]

WHEN metrics (10 ms timeline, reference `rejected` segments ignored):
  P/R/F1          frame precision/recall/F1 of "someone is singing"
  F1@c            same, ignoring frames within ±0.25 s of a reference sing boundary (collar)
  bnd             share of reference sing-region boundaries with a predicted boundary within ±0.25 s
  sp->sing        share of reference speech-only time predicted as singing (lower is better)
WHO metrics are added in a later milestone.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

RES = 0.01
COLLAR = 0.25


def timeline(segs, dur, label):
    x = np.zeros(int(round(dur / RES)) + 1, bool)
    for s in segs:
        if s.get("label") == label and s.get("review") != "rejected":
            x[int(s["start"] / RES):int(np.ceil(s["end"] / RES))] = True
    return x


def edges(x):
    d = np.diff(x.astype(int))
    return np.where(d != 0)[0] + 1


def score(pred, ref):
    dur = float(ref["video"]["duration_s"])
    rs, rp = timeline(ref["segments"], dur, "sing"), timeline(ref["segments"], dur, "speech")
    ps = timeline(pred["segments"], dur, "sing")
    n = min(len(rs), len(ps))
    rs, rp, ps = rs[:n], rp[:n], ps[:n]
    tp, fp, fn = (rs & ps).sum(), (~rs & ps).sum(), (rs & ~ps).sum()
    re, pe = edges(rs), edges(ps)
    keep = np.ones(n, bool)
    c = int(COLLAR / RES)
    for e in re:
        keep[max(0, e - c):e + c] = False
    tpc, fpc, fnc = (rs & ps & keep).sum(), (~rs & ps & keep).sum(), (rs & ~ps & keep).sum()
    bnd = np.mean([np.any(np.abs(pe - e) <= c) for e in re]) if len(re) else np.nan
    sp = rp & ~rs
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tpc": int(tpc), "fpc": int(fpc), "fnc": int(fnc),
            "bnd_hit": float(np.sum([np.any(np.abs(pe - e) <= c) for e in re])), "bnd_n": len(re),
            "sp_n": int(sp.sum()), "sp_fp": int((sp & ps).sum()),
            "P": tp / max(tp + fp, 1), "R": tp / max(tp + fn, 1),
            "F1": 2 * tp / max(2 * tp + fp + fn, 1), "F1c": 2 * tpc / max(2 * tpc + fpc + fnc, 1),
            "bnd": bnd, "sp2sing": (sp & ps).sum() / sp.sum() if sp.sum() else np.nan}


def total(rows):
    S = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tpc", "fpc", "fnc", "bnd_hit", "bnd_n", "sp_n", "sp_fp")}
    return {"P": S["tp"] / max(S["tp"] + S["fp"], 1), "R": S["tp"] / max(S["tp"] + S["fn"], 1),
            "F1": 2 * S["tp"] / max(2 * S["tp"] + S["fp"] + S["fn"], 1),
            "F1c": 2 * S["tpc"] / max(2 * S["tpc"] + S["fpc"] + S["fnc"], 1),
            "bnd": S["bnd_hit"] / S["bnd_n"] if S["bnd_n"] else np.nan,
            "sp2sing": S["sp_fp"] / S["sp_n"] if S["sp_n"] else np.nan}


def fmt(m):
    f = lambda v: "  -  " if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    return "  ".join(f(m[k]) for k in ("P", "R", "F1", "F1c", "bnd", "sp2sing"))


def evaluate(pred_dir, ref_dir, prefixes=None):
    rows = {}
    for p in sorted(Path(pred_dir).glob("*.json")):
        ref = Path(ref_dir) / p.name
        if not ref.exists() or p.name.startswith("_"):
            continue
        if prefixes and not any(p.stem.startswith(x) for x in prefixes):
            continue
        rows[p.stem] = score(json.loads(p.read_text()), json.loads(ref.read_text()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("ref", nargs="?", default="dataset/labels")
    ap.add_argument("--clips")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = evaluate(a.pred, a.ref, a.clips.split(",") if a.clips else None)
    if not rows:
        sys.exit("no matching prediction/reference pairs")
    print(f"{'clip':28s}  P      R      F1     F1@c   bnd    sp->sing")
    for k, r in rows.items():
        print(f"{k:28s}  {fmt(r)}")
    tot = total(list(rows.values()))
    print(f"{'ALL':28s}  {fmt(tot)}")
    if a.json:
        Path(a.json).write_text(json.dumps({"clips": rows, "total": tot}, indent=1, default=float))


if __name__ == "__main__":
    main()
