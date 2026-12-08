"""Cache stage-B face tracks for clips: <video> -> <out_dir>/<stem>_faces.npz (see vocaldetector.video).

Usage: .venv/Scripts/python -I tools/extract_faces.py dataset/videos/*.mp4 [-o work/feat] [--skip-existing]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vocaldetector import ingest  # noqa: E402
from vocaldetector.models import Faces  # noqa: E402
from vocaldetector.pipeline import load_config  # noqa: E402
from vocaldetector.video import face_tracks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("-o", "--out", default="work/feat")
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    cfg = load_config()["faces"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    faces = Faces(cfg)
    for v in a.videos:
        dest = out / f"{Path(v).stem}_faces.npz"
        if a.skip_existing and dest.exists():
            continue
        t0 = time.time()
        r = face_tracks(v, ingest.probe(v)["duration_s"], faces, cfg)
        np.savez_compressed(dest, **r)
        print(f"{Path(v).stem}: {len(r['t'])} dets, {r['track'].max() + 1 if len(r['track']) else 0} tracks, "
              f"{len(r['shots'])} shots, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
