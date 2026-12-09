"""Rebuild detector output from cached features (no models): work/feat/<clip>.npz (+ <clip>_faces.npz).

  python -I eval/predict_cached.py [-o work/pred_who] [--feat work/feat] [--ref dataset/labels] [--no-faces]

Video metadata comes from the reference label file. Used to iterate on stage B (who.py) quickly.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vocaldetector.pipeline import label_from_features, load_config  # noqa: E402


def predict(feat_dir, ref_dir, cfg, faces=True):
    out = {}
    for f in sorted(Path(feat_dir).glob("*.npz")):
        if f.stem.endswith("_faces"):
            continue
        ref = Path(ref_dir) / f"{f.stem}.json"
        fv = f.with_name(f.stem + "_faces.npz")
        if not ref.exists():
            continue
        F = dict(np.load(f))
        V = dict(np.load(fv)) if faces and fv.exists() else None
        out[f.stem] = label_from_features(F, cfg, json.loads(ref.read_text())["video"], f.stem, V=V)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="work/pred_who")
    ap.add_argument("--feat", default="work/feat")
    ap.add_argument("--ref", default="dataset/labels")
    ap.add_argument("--no-faces", action="store_true")
    ap.add_argument("--profile", default="accurate")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for k, res in predict(a.feat, a.ref, load_config(profile=a.profile), not a.no_faces).items():
        Path(a.out, f"{k}.json").write_text(json.dumps(res, indent=1))
        print(k, len(res["performers"]), "performers,", sum(s["label"] == "sing" for s in res["segments"]), "sing segs")


if __name__ == "__main__":
    main()
