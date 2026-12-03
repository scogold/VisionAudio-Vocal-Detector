"""Stage 3 (v2, autolabel-v1): audio candidates + analysis + visual annotations -> dataset/labels/<clip>.json

Changes vs build.py (v0), from the review of the first 8 clips:
  * Voicing gate: candidates with voiced < MIN_VOICED (autocorr pitch share), or flat >= MAX_FLAT
    (dead-steady tone) together with voiced < FLAT_MAX_VOICED, are dropped unless a rule says "keep": true.
  * Harmony: analyze.py two-voice regions (H >= 0.3) where the rules give only one singer get an
    extra overlapping "unknown" harmony segment (audio evidence) unless the rule sets "no_auto_harmony".
    Rules can attribute the second voice explicitly by listing two sing assigns.
  * on_screen per segment from the annotation "view" list (who is framed when, from frame sheets),
    with view boundaries snapped to the nearest detected shot cut (<= SNAP_S):
    share of the segment the person is framed >= 0.9 -> "true", <= 0.1 -> "false", else "partial";
    if the view list covers < 50% of the segment -> fall back to the assign's on_screen.
Annotation file: as build.py, plus
  "view": ["0-9.5:p1", "9.5-12:p2,p3", "12-15:-", ...]   ("-" = no performer framed / crowd)
Usage: .venv/Scripts/python -I tools/autolabel/build2.py <clip_id> [...]
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work"
ANN = Path(__file__).resolve().parent / "annotations"
LABELS = ROOT / "dataset" / "labels"

WEAK_DB = -17.0
WEAK_FACTOR = 0.85
MERGE_GAP = 0.5
MIN_SEG = 0.3
MIN_VOICED = 0.35
MAX_FLAT = 0.95
FLAT_MAX_VOICED = 0.6  # steady-tone rule only for weakly voiced audio: clean 1960s vocals are also very steady
SNAP_S = 1.5
AUTO_H_CONF = 0.35
DEFAULT_ASSIGN = {"person": "unknown", "label": "sing", "role": "unknown", "on_screen": "unknown",
                  "confidence": 0.3, "evidence": "audio", "notes": "audio-only; not attributed"}


def parse_view(view, shots, dur):
    cuts = np.array([s["start"] for s in shots[1:]])
    def snap(x):
        if len(cuts) == 0:
            return x
        k = np.argmin(np.abs(cuts - x))
        return float(cuts[k]) if abs(cuts[k] - x) <= SNAP_S else x
    out = []
    for v in view:
        rng, who = v.split(":")
        a, b = (float(z) for z in rng.split("-"))
        people = set() if who.strip() in ("-", "") else {w.strip() for w in who.split(",")}
        out.append((0.0 if a <= 0 else snap(a), dur if b >= dur - 0.5 else snap(b), people))
    return out


def on_screen_for(person, s, e, view):
    grid = np.arange(s, e, 0.1) + 0.05
    cov = np.zeros(len(grid), bool)
    vis = np.zeros(len(grid), bool)
    for a, b, people in view:
        m = (grid >= a) & (grid < b)
        cov |= m
        if person in people:
            vis |= m
    if len(grid) == 0 or cov.mean() < 0.5:
        return None
    share = vis[cov].mean()
    return "true" if share >= 0.9 else "false" if share <= 0.1 else "partial"


def build(clip_id):
    meta = json.loads((WORK / clip_id / "meta.json").read_text())
    cands = json.loads((WORK / clip_id / "candidates.json").read_text())
    ana = json.loads((WORK / clip_id / "analysis.json").read_text())
    shots = json.loads((WORK / clip_id / "shots.json").read_text())
    ann = json.loads((ANN / f"{clip_id}.json").read_text(encoding="utf-8"))
    dur = meta["duration_s"]
    rules = sorted(ann.get("rules", []), key=lambda r: r["start"])
    default = {**DEFAULT_ASSIGN, **ann.get("default", {})}
    hregs = ana["harmony_regions"]
    view = parse_view(ann.get("view", []), shots, dur)
    perf_ids = {p["id"] for p in ann["performers"]}

    pieces, dropped = [], []
    for c, a_ in zip(cands["segments"], ana["candidates"]):
        s, e = c["start"], min(c["end"], dur)
        cuts = {s, e} | {x for r in rules for x in (r["start"], r["end"]) if s < x < e}
        cuts |= {x for h in hregs for x in (h["start"], h["end"]) if s < x < e}
        cuts = sorted(cuts)
        bad_audio = a_["voiced"] < MIN_VOICED or (a_["flat"] >= MAX_FLAT and a_["voiced"] < FLAT_MAX_VOICED)
        for a, b in zip(cuts, cuts[1:]):
            mid = (a + b) / 2
            hit = [r for r in rules if r["start"] <= mid < r["end"]]
            if any(r.get("drop") for r in hit):
                continue
            if bad_audio and not any(r.get("keep") for r in hit):
                dropped.append((a, b))
                continue
            in_h = [h for h in hregs if h["start"] <= mid < h["end"]]
            assigns = [x for r in hit for x in r.get("assign", [])
                       if in_h or not x.get("only_in_harmony")] or [default]
            for asg in assigns:
                pieces.append((a, b, {k: v for k, v in asg.items() if k != "only_in_harmony"}, c["voc_rel_db"]))
            singers = {x["person"] for x in assigns if x["label"] == "sing"}
            if in_h and len(singers) == 1 and "unknown" not in singers and \
                    not any(r.get("no_auto_harmony") for r in hit):
                pieces.append((a, b, {"person": "unknown", "label": "sing", "role": "harmony",
                                      "on_screen": "unknown", "confidence": AUTO_H_CONF, "evidence": "audio",
                                      "notes": f"two-voice detector H={in_h[0]['H']}; second voice not visibly attributable"},
                               c["voc_rel_db"]))

    pieces.sort(key=lambda p: (p[2]["person"], p[2]["label"], p[0]))
    merged = []
    for a, b, asg, db in pieces:
        key = (asg["person"], asg["label"])
        if merged and merged[-1]["key"] == key and a - merged[-1]["end"] < MERGE_GAP:
            merged[-1]["end"] = max(merged[-1]["end"], b)
            merged[-1]["parts"].append((a, b, asg, db))
        else:
            merged.append({"key": key, "start": a, "end": b, "parts": [(a, b, asg, db)]})

    t_an = np.load(WORK / clip_id / "analysis.npz")
    tt, res, good = t_an["t"], t_an["res"], t_an["good"]

    segs = []
    for m in merged:
        s, e = round(m["start"], 1), round(m["end"], 1)
        if e - s < MIN_SEG:
            continue
        cover = {}
        for a, b, asg, db in m["parts"]:
            k = json.dumps(asg, sort_keys=True)
            cover[k] = cover.get(k, 0) + (b - a)
        asg = json.loads(max(cover, key=cover.get))
        tot = sum(b - a for a, b, _, _ in m["parts"])
        conf = sum((b - a) * x.get("confidence", 0.5) * (WEAK_FACTOR if db < WEAK_DB else 1.0)
                   for a, b, x, db in m["parts"]) / tot
        person = asg["person"]
        osc = asg.get("on_screen", "unknown")
        if person in perf_ids and not asg.get("on_screen_fixed"):
            v = on_screen_for(person, s, e, view)
            if v is not None:
                osc = v
        if person in perf_ids and osc == "false" and asg["label"] == "sing":
            conf *= 0.9  # attribution not visually confirmed in this segment
        mk = (tt >= s) & (tt < e) & ~np.isnan(res)
        h = float(good[mk].mean()) if mk.sum() >= 4 else None
        notes = asg.get("notes", "")
        if h is not None:
            notes = (notes + "; " if notes else "") + f"H={h:.2f}"
        seg = {"start": s, "end": e, "person": person, "label": asg["label"]}
        if asg["label"] == "sing":
            seg["role"] = asg.get("role", "unknown")
        seg.update({"on_screen": osc, "confidence": round(min(conf, 0.95), 2),
                    "evidence": asg.get("evidence", "audio"), "review": "unreviewed", "notes": notes})
        segs.append(seg)
    segs.sort(key=lambda x: (x["start"], x["person"]))
    segs = [{"id": f"s{i}", **sg} for i, sg in enumerate(segs, 1)]

    shots_o = [{"start": round(x["start"], 1), "end": round(x["end"], 1)} for x in shots]
    shots_o[-1]["end"] = dur
    for a, b in zip(shots_o, shots_o[1:]):
        b["start"] = a["end"]
    shots_o = [x for x in shots_o if x["end"] > x["start"]]

    out = {
        "schema_version": "1.0",
        "clip_id": clip_id,
        "video": {"file": f"videos/{clip_id}.mp4", **meta},
        "generator": {
            "kind": "ai",
            "name": "autolabel-v1",
            "models": ["htdemucs (demucs 4, vocal stem separation, CUDA)",
                       "PySceneDetect ContentDetector (shots)",
                       "two-harmonic-series poly detector (adapted from review harmony_poly2.py)",
                       "autocorrelation voicing check",
                       "claude-opus-5-5 (visual attribution from 3 s frame contact sheets + dense frames at hand-offs)"],
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "params": {
                "vad": "RMS energy on Demucs vocal stem with hysteresis",
                **cands["params"],
                "ref_db": round(cands["ref_db"], 1),
                "voicing_gate": {"min_voiced": MIN_VOICED, "max_flat": MAX_FLAT, "flat_rule_only_below_voiced": FLAT_MAX_VOICED},
                "harmony": {"H_thr": ana["H_thr"], "window_s": 1.0, "auto_unknown_conf": AUTO_H_CONF},
                "on_screen": {"rule": "share framed >=0.9 true, <=0.1 false, else partial", "snap_to_shot_s": SNAP_S},
                "shot_detector": {"threshold": 27.0, "min_scene_len_frames": 8},
                "frame_sample_every_s": 3.0,
                "weak_audio_db": WEAK_DB, "weak_audio_conf_factor": WEAK_FACTOR,
                "stage_position": "audience view",
                "dropped_by_voicing_gate_s": round(sum(b - a for a, b in dropped), 1),
                "attribution_notes": ann.get("notes", ""),
                "scripts": "tools/autolabel/{prep,segment,analyze,build2}.py",
            },
        },
        "performers": ann["performers"],
        "shots": shots_o,
        "segments": segs,
    }
    (LABELS / f"{clip_id}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    sing = [x for x in segs if x["label"] == "sing"]
    ov = sum(1 for x in sing if any(y is not x and y["person"] != x["person"] and y["start"] < x["end"]
                                    and x["start"] < y["end"] for y in sing))
    print(f"{clip_id}: perf={len(ann['performers'])} segs={len(segs)} sing={len(sing)} "
          f"speech={sum(x['label'] == 'speech' for x in segs)} overlapping={ov} "
          f"unknown={sum(x['person'] == 'unknown' for x in segs)} "
          f"mean_conf={sum(x['confidence'] for x in segs) / max(1, len(segs)):.2f} dropped={len(dropped)}")


if __name__ == "__main__":
    for cid in sys.argv[1:]:
        build(cid)
