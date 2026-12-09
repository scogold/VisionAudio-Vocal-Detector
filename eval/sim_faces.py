"""Simulate cheaper face-analysis policies on cached 10 fps detections (work/feat/<clip>_faces.npz), no GPU.

  python -I eval/sim_faces.py

A policy keeps a subset of the analysed frames:
  fps        rate inside the frames we look at (10 = cached rate; 5 = every 2nd frame, ...)
  gate       only look at fps-rate frames inside stage-A sing segments +- pad seconds ...
  out_fps    ... and at this rate elsewhere (0 = skip), so identity clusters still see everyone.
Detections on dropped frames are removed, tracks are re-linked, and WHO is re-scored on dev and test.
Cost proxy = share of frames run through the face models (detector runs once per frame; ArcFace/landmarks
once per face, so the detection share is reported too).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from evaluate import score, total  # noqa: E402
from tune_who import fmt, load  # noqa: E402
from vocaldetector import video  # noqa: E402
from vocaldetector.pipeline import label_from_features, load_config  # noqa: E402

POLICIES = [  # (name, fps, gate, pad, out_fps)
    ("baseline 10 fps", 10, False, 0, 0),
    ("5 fps", 5, False, 0, 0),
    ("3.3 fps", 10 / 3, False, 0, 0),
    ("2 fps", 2, False, 0, 0),
    ("gate 10 fps, out 0", 10, True, 1.0, 0),
    ("gate 10 fps, out 1", 10, True, 1.0, 1),
    ("gate 5 fps, out 1", 5, True, 1.0, 1),
    ("gate 5 fps, out 0", 5, True, 1.0, 0),
    ("gate 3.3 fps, out 1", 10 / 3, True, 1.0, 1),
]


def keep_mask(times, fps, sing_spans, gate, pad, out_fps, base_fps=10):
    """Bool per time: is this frame analysed under the policy? times are on the cached base_fps grid."""
    i = np.round(times * base_fps).astype(int)
    on = (i % max(1, round(base_fps / fps))) == 0
    if not gate:
        return on
    ins = np.zeros(len(times), bool)
    for a, b in sing_spans:
        ins |= (times >= a - pad) & (times <= b + pad)
    out = (i % max(1, round(base_fps / out_fps))) == 0 if out_fps else np.zeros(len(times), bool)
    return (ins & on) | (~ins & out)


def apply(V, keep_fn, cfg_faces, fps):
    V = dict(V)
    m = keep_fn(V["t"])
    for k in ("t", "shot", "track", "box", "score", "mouth", "emb"):
        V[k] = V[k][m]
    c = dict(cfg_faces, track_gap_s=max(cfg_faces["track_gap_s"], 1.5 / fps))  # don't break tracks at low fps
    return video.retrack(V, c), m.mean()


def main():
    cfg = load_config()
    clips = {**load("work/feat", "dataset/labels", ["bs_", "beatles_", "abba_"]),
             **load("work/feat", "dataset/labels", ["kglw_", "gd_"])}
    dev = {k for k in clips if not k.startswith(("kglw_", "gd_"))}
    spans = {}
    for k, (F, V, ref) in clips.items():
        a = label_from_features(F, cfg, ref["video"], k, V=None)
        spans[k] = [(s["start"], s["end"]) for s in a["segments"] if s["label"] == "sing"]
    print(f"{'policy':<22}{'frames':>7}{'dets':>6}   dev: attr   unk  base  multiF1 pred/ref"
          f"   test: attr   unk  base  multiF1 pred/ref")
    for name, fps, gate, pad, out_fps in POLICIES:
        rows = {"dev": [], "test": []}
        fr, de = [], []
        for k, (F, V, ref) in clips.items():
            dur = ref["video"]["duration_s"]
            grid = np.arange(0, dur, 0.1)
            kf = lambda tt: keep_mask(tt, fps, spans[k], gate, pad, out_fps)
            V2, dshare = apply(V, kf, cfg["faces"], fps if not gate else min(fps, out_fps or fps))
            fr.append(kf(grid).mean())
            de.append(dshare)
            rows["dev" if k in dev else "test"].append(
                score(label_from_features(F, cfg, ref["video"], k, V=V2), ref))
        print(f"{name:<22}{np.mean(fr):>7.0%}{np.mean(de):>6.0%}   {fmt(total(rows['dev']))}"
              f"   {fmt(total(rows['test']))}", flush=True)


if __name__ == "__main__":
    main()
