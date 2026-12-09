"""Learned router for stage A, simulated on cached features (no GPU): decide per chunk whether the expensive
audio models (Demucs separation, CREPE, AST on the stem, two-voice) need to run at all.

  python -I eval/tune_router.py [--chunk 2] [--recall 0.99] [--write]

Router input = features available *before* separation: AST on the mix (16 classes, mean and max over the
chunk) plus mix loudness relative to the clip. Target = the chunk overlaps reference singing. A logistic
regression is fit on dev; its threshold is the highest one that keeps >= --recall of dev reference sing
time inside routed chunks (+- --pad chunks). Skipped chunks get P(none)=1, everything else is the normal
stage A. Reports the share of audio skipped and WHEN metrics with/without the router, dev and test.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from evaluate import fmt, score, total  # noqa: E402
from tune import load, window_targets  # noqa: E402
from vocaldetector import router  # noqa: E402
from vocaldetector.pipeline import CONFIG, label_from_features, load_config  # noqa: E402


def chunk_xy(F, ref, chunk_s, g):
    X = router.chunk_features(F, chunk_s, g)
    y = window_targets(F, ref) == 1
    k = int(round(chunk_s / g))
    n = len(X)
    Y = np.array([y[i * k:(i + 1) * k].any() for i in range(n)])
    W = np.array([y[i * k:(i + 1) * k].sum() for i in range(n)])  # sing windows per chunk (for time recall)
    return X, Y, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="work/feat")
    ap.add_argument("--ref", default="dataset/labels")
    ap.add_argument("--chunk", type=float, default=2.0)
    ap.add_argument("--pad", type=int, default=1, help="also route this many chunks either side")
    ap.add_argument("--recall", type=float, default=0.99)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    cfg = load_config()
    g = cfg["grid_s"]
    dev = load(a.feat, a.ref, ["bs_", "beatles_", "abba_"])
    test = load(a.feat, a.ref, ["kglw_", "gd_"])
    D = [chunk_xy(F, ref, a.chunk, g) for F, ref in dev.values()]
    X = np.concatenate([d[0] for d in D])
    Y = np.concatenate([d[1] for d in D])
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(sc.transform(X), Y)
    rcfg = {"chunk_s": a.chunk, "pad_chunks": a.pad, "features": router.FEATURES,
            "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}

    def routed(F, thr):
        return router.route(F, dict(rcfg, threshold=thr), g)

    # threshold: highest that keeps >= recall of dev sing time
    best = 0.0
    for thr in np.linspace(0.02, 0.9, 89):
        kept = tot = 0
        for F, ref in dev.values():
            y = window_targets(F, ref) == 1
            kept += (y & routed(F, thr)).sum()
            tot += y.sum()
        if kept / tot >= a.recall:
            best = thr
    rcfg["threshold"] = round(float(best), 3)
    print(f"router threshold {best:.2f} (dev sing-time recall >= {a.recall})")

    def report(name, clips):
        on = copy.deepcopy(cfg)
        on["router"] = rcfg
        base = total([score(label_from_features(F, cfg, r["video"], k), r) for k, (F, r) in clips.items()])
        rout = total([score(label_from_features(F, on, r["video"], k), r) for k, (F, r) in clips.items()])
        y_all = np.concatenate([window_targets(F, r) == 1 for F, r in clips.values()])
        m_all = np.concatenate([routed(F, best) for F, _ in clips.values()])
        print(f"\n{name}: routed (expensive models run) {m_all.mean():.0%} of audio, "
              f"skipped {1 - m_all.mean():.0%}; sing-time recall {(y_all & m_all).sum() / y_all.sum():.3f}")
        print("  no router  " + fmt(base))
        print("  router     " + fmt(rout))

    report("dev", dev)
    report("test", test)
    top = sorted(zip(router.FEATURES, lr.coef_[0]), key=lambda x: -abs(x[1]))[:6]
    print("\ntop router weights:", ", ".join(f"{n}={w:+.2f}" for n, w in top))
    if a.write:
        doc = yaml.safe_load(CONFIG.read_text())
        doc["router"] = rcfg
        CONFIG.write_text(yaml.safe_dump(doc, sort_keys=False))
        print(f"wrote router block to {CONFIG}")


if __name__ == "__main__":
    main()
