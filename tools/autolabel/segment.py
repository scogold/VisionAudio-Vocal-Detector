"""Stage 2: candidate vocal-activity segments from the Demucs vocal stem curves.

Reads work/<clip>/curves.npz, writes work/<clip>/candidates.json and prints a compact timeline.
Method: frame RMS (40 ms win, 20 ms hop) of the vocal stem, median-smoothed (0.3 s),
hysteresis threshold relative to the clip's 99.5th-percentile vocal level
(on > ref-ON_DB, stay > ref-OFF_DB, and absolute floor ABS_FLOOR_DB dBFS),
then merge gaps < 0.5 s and drop segments < 0.3 s (schema rules).

Usage: .venv/Scripts/python -I tools/autolabel/segment.py <clip_id> [...]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work"

PARAMS = {"ref_percentile": 99.5, "on_db_below_ref": 20.0, "off_db_below_ref": 27.0,
          "abs_floor_dbfs": -48.0, "median_smooth_s": 0.3, "merge_gap_s": 0.5, "min_seg_s": 0.3,
          "min_band_ratio": 0.5}


def candidates(clip_id, p=PARAMS):
    d = np.load(WORK / clip_id / "curves.npz")
    hop = float(d["hop_s"])
    v = median_filter(d["voc_db"], size=max(1, int(p["median_smooth_s"] / hop)) | 1)
    a = median_filter(d["acc_db"], size=max(1, int(p["median_smooth_s"] / hop)) | 1)
    band = median_filter(d["voc_band"][:len(v)], size=15)
    band = np.pad(band, (0, len(v) - len(band)), mode="edge")
    ref = np.percentile(v, p["ref_percentile"])
    on = np.maximum(ref - p["on_db_below_ref"], p["abs_floor_dbfs"])
    off = np.maximum(ref - p["off_db_below_ref"], p["abs_floor_dbfs"] - 4)
    active = np.zeros(len(v), bool)
    state = False
    for i, x in enumerate(v):
        state = (x > on and band[i] > p["min_band_ratio"]) or (state and x > off)
        active[i] = state
    # backward pass so onsets also use the lower threshold
    for i in range(len(v) - 2, -1, -1):
        if active[i + 1] and not active[i] and v[i] > off:
            active[i] = True
    segs = []
    i = 0
    while i < len(active):
        if active[i]:
            j = i
            while j < len(active) and active[j]:
                j += 1
            segs.append([i * hop, j * hop + 0.02])
            i = j
        else:
            i += 1
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < p["merge_gap_s"]:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    out = []
    for s, e in merged:
        if e - s < p["min_seg_s"]:
            continue
        i0, i1 = int(s / hop), max(int(s / hop) + 1, int(e / hop))
        out.append({"start": round(s, 1), "end": round(e, 1),
                    "voc_rel_db": round(float(np.mean(v[i0:i1]) - ref), 1),
                    "acc_db": round(float(np.mean(a[i0:i1])), 1),
                    "acc_rel_db": round(float(np.mean(a[i0:i1]) - np.percentile(a, 75)), 1)})
    for k in range(len(out)):  # rounding can create tiny overlaps/gaps; keep ordering sane
        if k and out[k]["start"] < out[k - 1]["end"]:
            out[k]["start"] = out[k - 1]["end"]
    out = [o for o in out if o["end"] - o["start"] >= p["min_seg_s"]]
    return out, float(ref)


def main(ids):
    for cid in ids:
        segs, ref = candidates(cid)
        (WORK / cid / "candidates.json").write_text(json.dumps({"ref_db": ref, "params": PARAMS, "segments": segs}, indent=1))
        tot = sum(s["end"] - s["start"] for s in segs)
        print(f"== {cid}: {len(segs)} candidates, {tot:.0f}s vocal, ref {ref:.1f} dBFS")
        print("  ".join(f"{s['start']}-{s['end']}({s['voc_rel_db']:.0f}/{s['acc_rel_db']:.0f})" for s in segs))


if __name__ == "__main__":
    main(sys.argv[1:])
