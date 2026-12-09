"""Score predicted label files against reference labels (schema v1).

  python -I eval/evaluate.py PRED_DIR [REF_DIR=dataset/labels] [--clips PREFIX,...] [--json OUT]

WHEN metrics (10 ms timeline, reference `rejected` segments ignored):
  P/R/F1          frame precision/recall/F1 of "someone is singing"
  F1@c            same, ignoring frames within ±0.25 s of a reference sing boundary (collar)
  bnd             share of reference sing-region boundaries with a predicted boundary within ±0.25 s
  sp->sing        share of reference speech-only time predicted as singing (lower is better)
WHO metrics (predicted person ids mapped 1:1 to reference performers by Hungarian matching on co-sung
time, as in diarization scoring; `unknown`/`crowd` are never matched):
  attr            frames with exactly one known reference singer where the prediction sings: share where the
                  mapped predicted person is active
  unk             share of those frames where the prediction sings but names nobody
  base            share of those frames sung by the clip's most frequent reference singer (guess-one baseline)
  multiF1         person-set F1 on frames with >= 2 known reference singers
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

RES = 0.01
COLLAR = 0.25


def timeline(segs, dur, label):
    x = np.zeros(int(round(dur / RES)) + 1, bool)
    for s in segs:
        if s.get("label") == label and s.get("review") != "rejected":
            x[int(s["start"] / RES):int(np.ceil(s["end"] / RES))] = True
    return x


SPECIAL = {"unknown", "crowd"}


def person_timelines(segs, dur, n):
    """-> ({named person: bool timeline}, timeline of unknown/crowd singing) for sing segments."""
    named, unk = {}, np.zeros(n, bool)
    for s in segs:
        if s.get("label") != "sing" or s.get("review") == "rejected":
            continue
        x = unk if s["person"] in SPECIAL else named.setdefault(s["person"], np.zeros(n, bool))
        x[int(s["start"] / RES):int(np.ceil(s["end"] / RES))] = True
    return named, unk


def score_who(pred, ref, n):
    dur = float(ref["video"]["duration_s"])
    n_full = int(round(dur / RES)) + 1
    R, ref_unk = person_timelines(ref["segments"], dur, n_full)
    P, _ = person_timelines(pred["segments"], dur, n_full)
    R = {k: v[:n] for k, v in R.items()}
    P = {k: v[:n] for k, v in P.items()}
    ref_unk = ref_unk[:n]
    pred_any = timeline(pred["segments"], dur, "sing")[:n]
    rk, pk = list(R), list(P)
    mapped = {}  # ref person -> pred person
    if rk and pk:
        M = np.array([[(R[r] & P[q]).sum() for q in pk] for r in rk])
        for i, j in zip(*linear_sum_assignment(-M)):
            if M[i, j] > 0:
                mapped[rk[i]] = pk[j]
    inv = {v: k for k, v in mapped.items()}
    zero = np.zeros(n, bool)
    rcount = np.sum([R[r] for r in rk], 0) if rk else np.zeros(n, int)
    pnamed = np.any([P[q] for q in pk], 0) if pk else zero
    single = (rcount == 1) & ~ref_unk & pred_any
    top = max(rk, key=lambda r: R[r].sum()) if rk else None
    attr_hit = sum(int((single & R[r] & P[mapped[r]]).sum()) for r in mapped)
    base_hit = int((single & R[top]).sum()) if top else 0
    unk = int((single & ~pnamed).sum())
    multi = rcount >= 2
    tp = sum(int((multi & R[r] & P[mapped[r]]).sum()) for r in mapped)
    fn = int(sum((multi & R[r]).sum() for r in rk)) - tp
    fp = sum(int((multi & P[q] & ~R.get(inv.get(q), zero)).sum()) for q in pk)
    d, m = int(single.sum()), 2 * tp + fp + fn
    return {"single_n": d, "attr_hit": attr_hit, "unk_n": unk, "base_hit": base_hit,
            "m_tp": tp, "m_fp": fp, "m_fn": fn, "n_pred": len(pk), "n_ref": len(rk),
            "attr": attr_hit / d if d else np.nan, "unk": unk / d if d else np.nan,
            "base": base_hit / d if d else np.nan, "multiF1": 2 * tp / m if m else np.nan}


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
            "bnd": bnd, "sp2sing": (sp & ps).sum() / sp.sum() if sp.sum() else np.nan,
            **score_who(pred, ref, n)}


def total(rows):
    S = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tpc", "fpc", "fnc", "bnd_hit", "bnd_n", "sp_n", "sp_fp")}
    return {"P": S["tp"] / max(S["tp"] + S["fp"], 1), "R": S["tp"] / max(S["tp"] + S["fn"], 1),
            "F1": 2 * S["tp"] / max(2 * S["tp"] + S["fp"] + S["fn"], 1),
            "F1c": 2 * S["tpc"] / max(2 * S["tpc"] + S["fpc"] + S["fnc"], 1),
            "bnd": S["bnd_hit"] / S["bnd_n"] if S["bnd_n"] else np.nan,
            "sp2sing": S["sp_fp"] / S["sp_n"] if S["sp_n"] else np.nan,
            **total_who(rows)}


def total_who(rows):
    S = {k: sum(r[k] for r in rows) for k in ("single_n", "attr_hit", "unk_n", "base_hit", "m_tp", "m_fp", "m_fn",
                                              "n_pred", "n_ref")}
    d, m = S["single_n"], 2 * S["m_tp"] + S["m_fp"] + S["m_fn"]
    return {"attr": S["attr_hit"] / d if d else np.nan, "unk": S["unk_n"] / d if d else np.nan,
            "base": S["base_hit"] / d if d else np.nan, "multiF1": 2 * S["m_tp"] / m if m else np.nan,
            "n_pred": S["n_pred"], "n_ref": S["n_ref"]}


def fmt_who(m):
    f = lambda v: "  -  " if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    return "  ".join(f(m[k]) for k in ("attr", "unk", "base", "multiF1")) + f"  {m['n_pred']:>5d}/{m['n_ref']}"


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
    print(f"\n{'clip (WHO)':28s}  attr   unk    base   multiF1  #pred/#ref")
    for k, r in rows.items():
        print(f"{k:28s}  {fmt_who(r)}")
    print(f"{'ALL':28s}  {fmt_who(tot)}")
    if a.json:
        Path(a.json).write_text(json.dumps({"clips": rows, "total": tot}, indent=1, default=float))


if __name__ == "__main__":
    main()
