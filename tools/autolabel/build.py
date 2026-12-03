"""Stage 3: combine audio candidates (segment.py) with the visual attribution notes
(tools/autolabel/annotations/<clip>.json, written after looking at frame contact sheets)
into dataset/labels/<clip>.json (schema v1.0).

Annotation file format:
{
  "performers": [ {id, desc, instrument, stage_position, is_vocalist}, ... ],
  "rules": [
    {"start": s, "end": e,
     "assign": [ {"person": "p1", "label": "sing", "role": "lead", "on_screen": "true",
                  "confidence": 0.8, "evidence": "audio+visual", "notes": "..."}, ... ]
     # or "drop": true  -> candidate audio in this range is treated as non-vocal (bleed/noise)
    }, ...
  ],
  "default": {...assign-like dict used for candidate audio not covered by any rule...},
  "notes": "free text"
}
Each candidate segment is split at rule boundaries; every assign entry yields one segment, so
several entries = simultaneous singers (overlapping segments, one per person).
Timing always comes from the audio candidates; rules only attribute.
Weak audio (mean vocal level < WEAK_DB below the clip reference) scales confidence by WEAK_FACTOR.

Usage: .venv/Scripts/python -I tools/autolabel/build.py <clip_id> [...]
"""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work"
ANN = Path(__file__).resolve().parent / "annotations"
LABELS = ROOT / "dataset" / "labels"

WEAK_DB = -17.0
WEAK_FACTOR = 0.85
MERGE_GAP = 0.5
MIN_SEG = 0.3
DEFAULT_ASSIGN = {"person": "unknown", "label": "sing", "role": "unknown", "on_screen": "unknown",
                  "confidence": 0.35, "evidence": "audio", "notes": "audio-only; not attributed"}


def build(clip_id):
    meta = json.loads((WORK / clip_id / "meta.json").read_text())
    cands = json.loads((WORK / clip_id / "candidates.json").read_text())
    shots = json.loads((WORK / clip_id / "shots.json").read_text())
    ann = json.loads((ANN / f"{clip_id}.json").read_text(encoding="utf-8"))
    dur = meta["duration_s"]
    rules = sorted(ann.get("rules", []), key=lambda r: r["start"])
    default = {**DEFAULT_ASSIGN, **ann.get("default", {})}

    pieces = []  # (start, end, assign, voc_rel_db)
    for c in cands["segments"]:
        s, e = c["start"], min(c["end"], dur)
        cuts = sorted({s, e} | {x for r in rules for x in (r["start"], r["end"]) if s < x < e})
        for a, b in zip(cuts, cuts[1:]):
            mid = (a + b) / 2
            hit = [r for r in rules if r["start"] <= mid < r["end"]]
            if any(r.get("drop") for r in hit):
                continue
            assigns = [x for r in hit for x in r.get("assign", [])] or [default]
            for asg in assigns:
                pieces.append((a, b, asg, c["voc_rel_db"]))

    # group by (person,label,role,on_screen,notes) identity of the assign, merge small gaps
    pieces.sort(key=lambda p: (p[2]["person"], p[2]["label"], p[0]))
    merged = []
    for a, b, asg, db in pieces:
        key = (asg["person"], asg["label"])
        if merged and merged[-1]["key"] == key and a - merged[-1]["end"] < MERGE_GAP:
            m = merged[-1]
            m["end"] = max(m["end"], b)
            m["parts"].append((a, b, asg, db))
        else:
            merged.append({"key": key, "start": a, "end": b, "parts": [(a, b, asg, db)]})

    segs = []
    for m in merged:
        s, e = round(m["start"], 1), round(m["end"], 1)
        if e - s < MIN_SEG:
            continue
        # dominant assign (longest coverage) supplies the descriptive fields
        cover = {}
        for a, b, asg, db in m["parts"]:
            k = json.dumps(asg, sort_keys=True)
            cover[k] = cover.get(k, 0) + (b - a)
        asg = json.loads(max(cover, key=cover.get))
        tot = sum(b - a for a, b, _, _ in m["parts"])
        conf = sum((b - a) * x.get("confidence", 0.5) * (WEAK_FACTOR if db < WEAK_DB else 1.0)
                   for a, b, x, db in m["parts"]) / tot
        seg = {"start": s, "end": e, "person": asg["person"], "label": asg["label"]}
        if asg["label"] == "sing":
            seg["role"] = asg.get("role", "unknown")
        seg.update({"on_screen": asg.get("on_screen", "unknown"), "confidence": round(conf, 2),
                    "evidence": asg.get("evidence", "audio"), "review": "unreviewed",
                    "notes": asg.get("notes", "")})
        segs.append(seg)
    segs.sort(key=lambda x: (x["start"], x["person"]))
    for i, sg in enumerate(segs, 1):
        sg["id"] = f"s{i}"
    segs = [{"id": sg.pop("id"), **sg} for sg in segs]

    shots = [{"start": round(x["start"], 1), "end": round(x["end"], 1)} for x in shots]
    shots[-1]["end"] = dur
    for a, b in zip(shots, shots[1:]):
        b["start"] = a["end"]
    shots = [x for x in shots if x["end"] > x["start"]]

    out = {
        "schema_version": "1.0",
        "clip_id": clip_id,
        "video": {"file": f"videos/{clip_id}.mp4", **meta},
        "generator": {
            "kind": "ai",
            "name": "autolabel-v0",
            "models": ["htdemucs (demucs 4, vocal stem separation, CUDA)",
                       "PySceneDetect ContentDetector (shots)",
                       "claude-opus-5-5 (visual attribution from 3 s frame contact sheets)"],
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "params": {
                "vad": "RMS energy on Demucs vocal stem with hysteresis",
                **cands["params"],
                "ref_db": round(cands["ref_db"], 1),
                "shot_detector": {"threshold": 27.0, "min_scene_len_frames": 8},
                "frame_sample_every_s": 3.0,
                "weak_audio_db": WEAK_DB, "weak_audio_conf_factor": WEAK_FACTOR,
                "attribution_notes": ann.get("notes", ""),
                "scripts": "tools/autolabel/{prep,segment,build}.py",
            },
        },
        "performers": ann["performers"],
        "shots": shots,
        "segments": segs,
    }
    (LABELS / f"{clip_id}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    n_multi = sum(1 for x in segs if x["label"] == "sing" and any(
        y is not x and y["label"] == "sing" and y["start"] < x["end"] and x["start"] < y["end"] for y in segs))
    sing = [x for x in segs if x["label"] == "sing"]
    print(f"{clip_id}: performers={len(ann['performers'])} segs={len(segs)} sing={len(sing)} "
          f"sing_overlapping={n_multi} mean_conf={sum(x['confidence'] for x in segs) / max(1, len(segs)):.2f}")


if __name__ == "__main__":
    for cid in sys.argv[1:]:
        build(cid)
