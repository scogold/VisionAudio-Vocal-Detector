"""Fit the WHEN combiner + thresholds + confidence calibration on the dev split; report dev and test.

  python -I eval/tune.py [--feat work/feat] [--ref dataset/labels] [--dev bs_,beatles_,abba_]
                         [--test kglw_,gd_] [--write]

Needs cached features from:  python -I -m vocaldetector.cli <videos> -o work/pred --features work/feat
Prints an ablation table (gate -> +CREPE -> +AST rules -> learned combiner) on dev and test.
With --write, stores the tuned combiner/thresholds/calibration in src/vocaldetector/config.yaml.
Test clips are never used for fitting or threshold selection.
"""
import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import fmt, score, total  # noqa: E402

from vocaldetector.features import feature_names  # noqa: E402
from vocaldetector.pipeline import CONFIG, label_from_features, load_config, write_config_blocks  # noqa: E402

LAB = {"none": 0, "sing": 1, "speech": 2}


def load(feat_dir, ref_dir, prefixes):
    clips = {}
    for f in sorted(Path(feat_dir).glob("*.npz")):
        if f.stem.endswith("_faces") or not any(f.stem.startswith(p) for p in prefixes):
            continue
        ref = Path(ref_dir) / f"{f.stem}.json"
        if ref.exists():
            d = np.load(f)
            clips[f.stem] = ({k: d[k] for k in d.files}, json.loads(ref.read_text()))
    return clips


def window_targets(F, ref):
    y = np.zeros(len(F["t"]), int)
    for s in ref["segments"]:
        if s.get("review") == "rejected" or s["label"] not in ("sing", "speech"):
            continue
        m = (F["t"] >= s["start"]) & (F["t"] < s["end"])
        if s["label"] == "sing":
            y[m] = 1
        else:
            y[m & (y != 1)] = 2
    return y


def predict_all(clips, cfg):
    return {k: label_from_features(F, cfg, ref["video"], k) for k, (F, ref) in clips.items()}


def metrics(clips, cfg):
    preds = predict_all(clips, cfg)
    return total([score(preds[k], ref) for k, (_, ref) in clips.items()]), preds


BND_WEIGHT = 0.5  # boundary precision is priority 2 in the brief; at 0.1 the grid traded it for frame F1


def objective(m):
    sp = 0 if np.isnan(m["sp2sing"]) else m["sp2sing"]
    bnd = 0 if np.isnan(m["bnd"]) else m["bnd"]
    return m["F1c"] + BND_WEIGHT * bnd - 0.5 * sp


def fit_combiner(clips):
    names = feature_names(next(iter(clips.values()))[0])
    X = np.concatenate([np.stack([F[n] for n in names], 1) for F, _ in clips.values()])
    y = np.concatenate([window_targets(F, ref) for F, ref in clips.values()])
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=0.5, max_iter=2000).fit(sc.transform(X), y)
    classes = [k for k, v in sorted(LAB.items(), key=lambda kv: kv[1]) if v in lr.classes_]
    coef, icpt = lr.coef_, lr.intercept_
    if coef.shape[0] == 1:  # binary case (no speech in dev): expand to two rows
        coef, icpt = np.vstack([-coef / 2, coef / 2]), np.array([-icpt[0] / 2, icpt[0] / 2])
    comb = {"features": names, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": coef.tolist(), "intercept": icpt.tolist(), "classes": classes}
    if "speech" not in classes:  # keep the 3-class interface
        comb["coef"].append([0.0] * len(names))
        comb["intercept"].append(-20.0)
        comb["classes"].append("speech")
    top = sorted(zip(names, lr.coef_[list(lr.classes_).index(1)] if 1 in lr.classes_ else lr.coef_[0]),
                 key=lambda x: -abs(x[1]))[:8]
    return comb, top


def calibrate(clips, preds):
    xs, ys = [], []
    for k, (F, ref) in clips.items():
        rs = [s for s in ref["segments"] if s["label"] == "sing" and s.get("review") != "rejected"]
        for s in preds[k]["segments"]:
            if s["label"] != "sing":
                continue
            ov = sum(max(0, min(s["end"], r["end"]) - max(s["start"], r["start"])) for r in rs)
            xs.append(s["confidence"])
            ys.append(1.0 if ov / (s["end"] - s["start"]) >= 0.5 else 0.0)
    iso = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip").fit(xs, ys)
    grid = np.linspace(0, 1, 21)
    return {"x": grid.round(3).tolist(), "y": np.round(iso.predict(grid), 3).tolist()}


def main():
    global BND_WEIGHT
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="work/feat")
    ap.add_argument("--ref", default="dataset/labels")
    ap.add_argument("--dev", default="bs_,beatles_,abba_")
    ap.add_argument("--test", default="kglw_,gd_")
    ap.add_argument("--bnd-weight", type=float, default=BND_WEIGHT, help="boundary-hit weight in the dev objective")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--profile", default="accurate", help="tune and write this config profile")
    a = ap.parse_args()
    BND_WEIGHT = a.bnd_weight
    dev, test = load(a.feat, a.ref, a.dev.split(",")), load(a.feat, a.ref, a.test.split(","))
    print(f"dev: {len(dev)} clips   test: {len(test)} clips")
    base = load_config(profile=a.profile)
    base["when"]["combiner"] = None
    base["when"]["calibration"] = None

    def variant(**h):
        c = copy.deepcopy(base)
        c["when"]["heuristic"].update(h)
        return c
    no_speech = dict(speech_min=9.0, harmonica_over_sing=1e9)
    ablation = {"gate only": variant(min_pitched=0.0, **no_speech),
                "gate+CREPE": variant(**no_speech),
                "gate+CREPE+AST rules": base}

    # learned combiner on dev, then grid search thresholds on dev
    comb, top = fit_combiner(dev)
    print("top combiner weights (sing):", ", ".join(f"{n}={w:+.2f}" for n, w in top))
    best = None
    for on, off_d, sm, gap in itertools.product([0.35, 0.45, 0.55, 0.65], [0.0, 0.1, 0.2],
                                                [0.3, 0.5, 0.9], [0.3, 0.5, 0.8]):
        c = copy.deepcopy(base)
        c["when"].update(combiner=comb, on_threshold=on, off_threshold=on - off_d,
                         label_smooth_s=sm, merge_gap_s=gap)
        m, _ = metrics(dev, c)
        if best is None or objective(m) > objective(best[0]):
            best = (m, c)
    tuned = best[1]
    _, dev_preds = metrics(dev, tuned)
    tuned["when"]["calibration"] = calibrate(dev, dev_preds)
    w = tuned["when"]
    print(f"chosen: on={w['on_threshold']} off={w['off_threshold']} smooth={w['label_smooth_s']} gap={w['merge_gap_s']}")
    ablation["learned combiner (tuned)"] = tuned

    print(f"\n{'variant':28s} {'split':5s}  P      R      F1     F1@c   bnd    sp->sing")
    for name, c in ablation.items():
        for split, cl in (("dev", dev), ("test", test)):
            if cl:
                print(f"{name:28s} {split:5s}  {fmt(metrics(cl, c)[0])}")
    if test:
        print("\nper-clip test (tuned):")
        tp = predict_all(test, tuned)
        for k, (_, ref) in test.items():
            print(f"  {k:28s} {fmt(score(tp[k], ref))}")

    if a.write:
        cfg = load_config(profile=a.profile)
        cfg["when"].update({k: tuned["when"][k] for k in
                            ("combiner", "on_threshold", "off_threshold", "label_smooth_s", "merge_gap_s", "calibration")})
        print(f"\nwrote {write_config_blocks({'when': cfg['when']}, a.profile)} (profile {a.profile})")


if __name__ == "__main__":
    main()
