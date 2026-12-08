"""Validate vocal-label JSON files against schema v1.0 (see schema.md).

Usage: python -I dataset/labels/validate_labels.py <label.json> [...]
Exits nonzero if any file has errors. Warnings do not fail.
"""
import csv
import json
import sys
from pathlib import Path

SCHEMA_VERSION = "1.0"
GEN_KINDS = {"ai", "human", "detector"}
STAGE_POS = {"left", "center", "right", "rear", "unknown"}
LABELS = {"sing", "speech", "crowd_sing"}
ROLES = {"lead", "harmony", "backing", "unknown"}
ON_SCREEN = {"true", "false", "partial", "unknown"}
EVIDENCE = {"audio", "visual", "audio+visual"}
REVIEW = {"unreviewed", "accepted", "corrected", "rejected"}
SPECIAL_PERSONS = {"unknown", "crowd"}
MERGE_GAP_S = 0.5
MIN_SEG_S = 0.3
EPS = 1e-6

CLIPS_CSV = Path(__file__).resolve().parent.parent / "clips.csv"


def load_clip_ids():
    if not CLIPS_CSV.exists():
        return None
    with open(CLIPS_CSV, newline="", encoding="utf-8") as f:
        return {row["clip_id"] for row in csv.DictReader(f)}


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate(path, clip_ids):
    errors, warnings = [], []
    err, warn = errors.append, warnings.append
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return [f"cannot read/parse: {e}"], []
    if not isinstance(data, dict):
        return ["top level must be an object"], []

    if data.get("schema_version") != SCHEMA_VERSION:
        err(f"schema_version must be {SCHEMA_VERSION!r}")

    clip_id = data.get("clip_id")
    if not isinstance(clip_id, str) or not clip_id:
        err("clip_id missing")
    elif not Path(path).name.startswith("_") and clip_ids is not None and clip_id not in clip_ids:
        err(f"clip_id {clip_id!r} not in clips.csv")

    video = data.get("video")
    duration = video.get("duration_s") if isinstance(video, dict) else None
    if not is_num(duration) or duration <= 0:
        err("video.duration_s must be a positive number")
        duration = None

    gen = data.get("generator")
    kind = gen.get("kind") if isinstance(gen, dict) else None
    if kind not in GEN_KINDS:
        err(f"generator.kind must be one of {sorted(GEN_KINDS)}")

    def check_range(where, s, e):
        if not (is_num(s) and is_num(e)):
            err(f"{where}: start/end must be numbers")
            return False
        if s < 0 or s >= e:
            err(f"{where}: need 0 <= start < end (got {s}, {e})")
            return False
        if duration is not None and e > duration + EPS:
            err(f"{where}: end {e} exceeds duration {duration}")
            return False
        return True

    # performers
    perf_ids = set()
    performers = data.get("performers")
    if not isinstance(performers, list):
        err("performers must be a list")
        performers = []
    for i, p in enumerate(performers):
        where = f"performers[{i}]"
        if not isinstance(p, dict):
            err(f"{where}: must be an object")
            continue
        pid = p.get("id")
        if not isinstance(pid, str) or not pid or pid in SPECIAL_PERSONS:
            err(f"{where}: invalid id {pid!r}")
        elif pid in perf_ids:
            err(f"{where}: duplicate id {pid!r}")
        else:
            perf_ids.add(pid)
        if not isinstance(p.get("desc"), str) or not p.get("desc"):
            err(f"{where}: desc required")
        if p.get("stage_position") not in STAGE_POS:
            err(f"{where}: stage_position must be one of {sorted(STAGE_POS)}")
        if "is_vocalist" in p and not isinstance(p["is_vocalist"], bool):
            err(f"{where}: is_vocalist must be boolean")

    # shots (optional)
    shots = data.get("shots")
    if shots is not None:
        if not isinstance(shots, list):
            err("shots must be a list")
        else:
            prev_end = None
            for i, sh in enumerate(shots):
                where = f"shots[{i}]"
                if not isinstance(sh, dict) or not check_range(where, sh.get("start"), sh.get("end")):
                    if not isinstance(sh, dict):
                        err(f"{where}: must be an object")
                    prev_end = None
                    continue
                if prev_end is not None and abs(sh["start"] - prev_end) > EPS:
                    err(f"{where}: not contiguous with previous shot ({prev_end} -> {sh['start']})")
                prev_end = sh["end"]

    # segments
    segments = data.get("segments")
    if not isinstance(segments, list):
        err("segments must be a list")
        segments = []
    seg_ids = set()
    valid = []  # (person, label, start, end, id)
    for i, sg in enumerate(segments):
        where = f"segments[{i}]"
        if not isinstance(sg, dict):
            err(f"{where}: must be an object")
            continue
        sid = sg.get("id")
        where = f"segment {sid!r}" if sid else where
        if not isinstance(sid, str) or not sid:
            err(f"{where}: id required")
        elif sid in seg_ids:
            err(f"{where}: duplicate id")
        else:
            seg_ids.add(sid)
        ok_range = check_range(where, sg.get("start"), sg.get("end"))
        if ok_range and sg["end"] - sg["start"] < MIN_SEG_S - EPS:
            warn(f"{where}: shorter than {MIN_SEG_S}s")
        person = sg.get("person")
        if person not in perf_ids and person not in SPECIAL_PERSONS:
            err(f"{where}: person {person!r} is not a declared performer, 'unknown' or 'crowd'")
        label = sg.get("label")
        if label not in LABELS:
            err(f"{where}: label must be one of {sorted(LABELS)}")
        if label == "sing":
            if sg.get("role") not in ROLES:
                err(f"{where}: role must be one of {sorted(ROLES)} for sing segments")
        elif "role" in sg:
            warn(f"{where}: role only applies to sing segments")
        if sg.get("on_screen") not in ON_SCREEN:
            err(f"{where}: on_screen must be one of {sorted(ON_SCREEN)}")
        conf = sg.get("confidence")
        if conf is None:
            if kind in ("ai", "detector"):
                err(f"{where}: confidence required for generator.kind={kind}")
        elif not is_num(conf) or not 0 <= conf <= 1:
            err(f"{where}: confidence must be a number in [0, 1]")
        if "evidence" in sg and sg["evidence"] not in EVIDENCE:
            err(f"{where}: evidence must be one of {sorted(EVIDENCE)}")
        if "review" in sg and sg["review"] not in REVIEW:
            err(f"{where}: review must be one of {sorted(REVIEW)}")
        if ok_range and person and label in LABELS and sg.get("review") != "rejected":
            valid.append((person, label, sg["start"], sg["end"], sid))

    # same person + same label: no overlaps, warn on small gaps
    # (rejected segments stay in the file as an audit trail; like evaluation, they are ignored here)
    valid.sort()
    for a, b in zip(valid, valid[1:]):
        if a[:2] != b[:2]:
            continue
        if b[2] < a[3] - EPS:
            err(f"segments {a[4]!r} and {b[4]!r} overlap for person {a[0]!r} label {a[1]!r}")
        elif b[2] - a[3] < MERGE_GAP_S - EPS and a[0] not in SPECIAL_PERSONS:
            warn(f"segments {a[4]!r} and {b[4]!r}: gap < {MERGE_GAP_S}s, should be merged")

    return errors, warnings


def main(argv):
    if not argv:
        print(__doc__.strip())
        return 2
    clip_ids = load_clip_ids()
    failed = False
    for path in argv:
        errors, warnings = validate(path, clip_ids)
        for w in warnings:
            print(f"WARN  {path}: {w}")
        if errors:
            failed = True
            for e in errors:
                print(f"ERROR {path}: {e}")
        else:
            print(f"OK    {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
