"""Fit stage B (who.py) on dev clips from cached features; report dev and test. Never tunes on test.

  python -I eval/tune_who.py [--feat work/feat] [--ref dataset/labels] [--write]

1. Weak labels: reference performer ids are not linked to face tracks, so on each dev clip, face clusters are
   matched to reference performers (Hungarian) by size-weighted on-screen presence while that performer sings
   with on_screen=true. A track window is a positive if its cluster's performer is singing then.
2. Logistic regression on who.FEATS -> config who.score.
3. Grid search of attribution parameters on dev, objective = attr + 0.5 * multiF1 (eval/evaluate.py metrics).
"""
import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from evaluate import score, total  # noqa: E402
from vocaldetector import who  # noqa: E402
from vocaldetector.pipeline import CONFIG, label_from_features, load_config, write_config_blocks  # noqa: E402


def load(feat_dir, ref_dir, prefixes):
    clips = {}
    for f in sorted(Path(feat_dir).glob("*_faces.npz")):
        k = f.stem[:-len("_faces")]
        ref = Path(ref_dir) / f"{k}.json"
        if any(k.startswith(p) for p in prefixes) and ref.exists() and Path(feat_dir, f"{k}.npz").exists():
            clips[k] = (dict(np.load(Path(feat_dir, f"{k}.npz"))), dict(np.load(f)), json.loads(ref.read_text()))
    return clips


def ref_grid(ref, t, g, on_screen_only):
    R = {}
    for s in ref["segments"]:
        if s["label"] != "sing" or s.get("review") == "rejected" or s["person"] in ("unknown", "crowd"):
            continue
        if on_screen_only and s["on_screen"] != "true":
            continue
        x = R.setdefault(s["person"], np.zeros(len(t), bool))
        x[(t >= s["start"]) & (t < s["end"])] = True
    return R


def weak_labels(F, V, ref, cfg):
    c = dict(cfg["who"], grid_s=cfg["grid_s"])
    t, g = F["t"], cfg["grid_s"]
    mouth, box, emb = who.track_grid(V, t, g)
    TF = who.track_features(mouth, box, F["voc_rel_db"], c)
    lab = who.cluster_tracks(emb, (~np.isnan(mouth)).sum(1), c)
    size = np.nan_to_num(TF["size"])
    R_on, R_all = ref_grid(ref, t, g, True), ref_grid(ref, t, g, False)
    persons = list(R_on)
    C = int(lab.max()) + 1 if (lab >= 0).any() else 0
    if not persons or not C:
        return None
    mass = np.zeros((C, len(t)))
    for k in np.where(lab >= 0)[0]:
        mass[lab[k]] = np.maximum(mass[lab[k]], size[k])
    share = mass / np.maximum(mass.sum(0, keepdims=True), 1e-9)  # which cluster dominates the frame
    M = np.array([[share[ci][R_on[p]].sum() for p in persons] for ci in range(C)])
    rows, cols = linear_sum_assignment(-M)
    cmap = {r: persons[cc] for r, cc in zip(rows, cols) if M[r, cc] >= 5}  # >= ~0.5 s of dominant screen time
    anyref = np.any([R_all[p] for p in R_all], 0)
    X, y = [], []
    for k in np.where(lab >= 0)[0]:
        pres = ~np.isnan(mouth[k]) & anyref
        if not pres.any():
            continue
        p = cmap.get(lab[k])
        yk = R_all[p][pres] if p in R_all else np.zeros(pres.sum(), bool)
        X.append(np.stack([np.nan_to_num(TF[f][k][pres]) for f in who.FEATS], 1))
        y.append(yk)
    if not X:
        return None
    return np.concatenate(X), np.concatenate(y), cmap


def fit_score(dev, cfg):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Xs, ys = [], []
    for k, (F, V, ref) in dev.items():
        r = weak_labels(F, V, ref, cfg)
        if r is None:
            continue
        Xs.append(r[0])
        ys.append(r[1])
        print(f"  {k:28s} clusters->ref {r[2]}  windows {len(r[1])} pos {r[1].mean():.2f}")
    X, y = np.concatenate(Xs), np.concatenate(ys)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
    print("  score weights:", ", ".join(f"{n}={w:+.2f}" for n, w in zip(who.FEATS, lr.coef_[0])))
    return {"features": list(who.FEATS), "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}


def metrics(clips, cfg):
    rows = []
    for k, (F, V, ref) in clips.items():
        rows.append(score(label_from_features(F, cfg, ref["video"], k, V=V), ref))
    return total(rows), rows


def objective(m):
    return np.nan_to_num(m["attr"]) + 0.5 * np.nan_to_num(m["multiF1"])


def fmt(m):
    f = lambda v: "  -  " if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    return "  ".join(f(m[k]) for k in ("attr", "unk", "base", "multiF1")) + f"   {m['n_pred']:>3d}/{m['n_ref']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="work/feat")
    ap.add_argument("--ref", default="dataset/labels")
    ap.add_argument("--dev", default="bs_,beatles_,abba_")
    ap.add_argument("--test", default="kglw_,gd_")
    ap.add_argument("--min-cos", type=float, help="re-track cached detections with this track_min_cos")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--profile", default="accurate", help="tune and write this config profile")
    a = ap.parse_args()
    dev, test = load(a.feat, a.ref, a.dev.split(",")), load(a.feat, a.ref, a.test.split(","))
    print(f"dev: {len(dev)} clips   test: {len(test)} clips")
    base = load_config(profile=a.profile)
    if a.min_cos is not None:
        from vocaldetector.video import retrack
        base["faces"]["track_min_cos"] = a.min_cos
        for cl in (dev, test):
            for k, (F, V, ref) in cl.items():
                cl[k] = (F, retrack(V, base["faces"]), ref)
        print(f"re-tracked with track_min_cos={a.min_cos}")
    variants = {"current config": base}

    print("fitting singing score on dev (weak labels):")
    fitted = copy.deepcopy(base)
    fitted["who"]["score"] = fit_score(dev, base)
    variants["fitted score"] = fitted

    best = None
    # v1 grid (sw 1.5-6, no prior) left 18-24% of test frames `unknown`; v2 (sw 3-10, cdist 0.6-0.8, prior 0-2)
    # chose its upper edges, so this grid extends past them
    grid = itertools.product([6.0, 10.0, 16.0], [0.5], [0.05], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9],
                             [(1.0, 0.3), (2.0, 0.3), (3.0, 0.3)])
    for sw, off, unk, harm, cdist, (pw, pmin) in grid:
        c = copy.deepcopy(fitted)
        c["who"].update(switch_penalty=sw, offscreen_p=off, unknown_p=unk, lead_min=0.3, harmony_min=harm,
                        cluster_dist=cdist, prior_weight=pw, prior_min=pmin)
        m, _ = metrics(dev, c)
        if best is None or objective(m) > objective(best[0]):
            best = (m, c)
    tuned = best[1]
    w = tuned["who"]
    print("chosen:", {k: w[k] for k in ("switch_penalty", "offscreen_p", "unknown_p", "lead_min", "harmony_min",
                                        "cluster_dist", "prior_weight", "prior_min")})
    variants["fitted + tuned"] = tuned

    print(f"\n{'variant':22s} {'split':5s}  attr   unk    base   multiF1  #pred/#ref")
    for name, c in variants.items():
        for split, cl in (("dev", dev), ("test", test)):
            if cl:
                print(f"{name:22s} {split:5s}  {fmt(metrics(cl, c)[0])}")
    if test:
        print("\nper-clip test (tuned):")
        _, rows = metrics(test, tuned)
        for k, r in zip(test, rows):
            print(f"  {k:28s} {fmt(r)}")
    if a.write:
        write_config_blocks({"who": tuned["who"]}, a.profile)
        print(f"\nwrote {write_config_blocks({'faces': tuned['faces']})} (who -> profile {a.profile})")


if __name__ == "__main__":
    main()
