"""Apply Label Review Team consensus (2 of 3 votes) to a label file.

Usage: python -I tools/review/apply_consensus.py <labels.json> <reviews_dir> [-o OUT] [--dry-run]

Reads r1_*.json (proposals) and r2_*.json (votes) from reviews_dir. See agents/README.md.
Default writes in place, after saving the original to <reviews_dir>/original.json
(only if that doesn't exist yet). Writes <reviews_dir>/consensus_report.txt.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

THRESHOLD = 2  # votes needed out of 3


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("reviews_dir")
    ap.add_argument("-o", "--out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    rdir = Path(a.reviews_dir)
    labels = load(a.labels)
    r1 = {d["reviewer"]: d for d in map(load, sorted(rdir.glob("r1_*.json")))}
    r2 = {d["reviewer"]: d for d in map(load, sorted(rdir.glob("r2_*.json")))}
    reviewers = sorted(r1)
    report = [f"clip {labels.get('clip_id')}: reviewers r1={reviewers} r2={sorted(r2)}"]
    if len(r1) != 3 or set(r2) != set(r1):
        report.append("WARNING: expected 3 reviewers with both rounds complete")

    # collect changes and tally votes
    changes = {}
    for rev, d in r1.items():
        for ch in d.get("changes", []):
            cid = ch["cid"]
            if cid in changes:
                sys.exit(f"duplicate cid {cid!r}")
            changes[cid] = (rev, ch)
    tally = {}
    for cid, (author, ch) in changes.items():
        # author counts as agree unless they explicitly withdraw it in round 2
        withdrawn = r2.get(author, {}).get("votes", {}).get(cid) == "disagree"
        agree = [] if withdrawn else [author]
        if withdrawn:
            report.append(f"WITHDRAWN by author: {cid}")
        for rev in reviewers:
            if rev != author and r2.get(rev, {}).get("votes", {}).get(cid) == "agree":
                agree.append(rev)
        tally[cid] = agree
    passed = {cid for cid, v in tally.items() if len(v) >= THRESHOLD}
    for cid in sorted(changes):
        report.append(f"  {cid:14s} {changes[cid][1]['action']:17s} votes={len(tally[cid])} "
                      f"{'PASS' if cid in passed else 'fail'}  ({changes[cid][1].get('reason', '')})")

    out = copy.deepcopy(labels)
    segs = {s["id"]: s for s in out["segments"]}
    perfs = {p["id"]: p for p in out["performers"]}

    # resolve field conflicts: (target, field) -> best cid
    def field_claims(kind):
        claims = {}
        for cid in passed:
            ch = changes[cid][1]
            if ch["action"] == kind:
                key = ch.get("segment_id") or ch.get("performer_id")
                for f, val in ch.get("set", {}).items():
                    claims.setdefault((key, f), []).append((len(tally[cid]), cid, val))
        return claims

    # delete vs modify on the same segment: more votes wins, tie -> neither
    blocked_mods, blocked_dels = set(), set()
    for cid in passed:
        ch = changes[cid][1]
        if ch["action"] != "delete":
            continue
        sid = ch["segment_id"]
        mods = [c for c in passed if changes[c][1]["action"] == "modify" and changes[c][1].get("segment_id") == sid]
        if not mods:
            continue
        dv, mv = len(tally[cid]), max(len(tally[c]) for c in mods)
        if dv > mv:
            blocked_mods.update(mods)
            report.append(f"CONFLICT on {sid}: delete {cid} ({dv}) beats modify {mods} ({mv})")
        elif mv > dv:
            blocked_dels.add(cid)
            report.append(f"CONFLICT on {sid}: modify {mods} ({mv}) beats delete {cid} ({dv})")
        else:
            blocked_mods.update(mods)
            blocked_dels.add(cid)
            report.append(f"CONFLICT tie on {sid}: delete {cid} vs modify {mods}; neither applied")
    passed -= blocked_mods | blocked_dels

    corrected, rejected = set(), set()
    for kind, table in (("modify", segs), ("modify_performer", perfs)):
        for (key, f), cl in field_claims(kind).items():
            cl.sort(key=lambda x: -x[0])
            distinct = {json.dumps(v, sort_keys=True) for _, _, v in cl}
            top = [c for c in cl if c[0] == cl[0][0]]
            if len(distinct) > 1 and len(top) > 1 and f == "confidence" and all(is_num(v) for _, _, v in top):
                val = round(sum(v for _, _, v in top) / len(top), 3)
                report.append(f"MERGE {key}.confidence: mean of {[c for _, c, _ in top]} = {val}")
                cl = [(cl[0][0], "mean", val)]
            elif len(distinct) > 1 and len(top) > 1 and f == "notes":
                val = " | ".join(dict.fromkeys(str(v) for _, _, v in top if v))
                cl = [(cl[0][0], "joined", val)]
            elif len(distinct) > 1 and cl[0][0] == cl[1][0]:
                report.append(f"CONFLICT tie on {key}.{f}: {[c for _, c, _ in cl]}; not applied")
                continue
            if key not in table:
                report.append(f"SKIP {cl[0][1]}: unknown id {key}")
                continue
            table[key][f] = cl[0][2]
            if kind == "modify":
                corrected.add(key)

    for cid in sorted(passed):
        ch = changes[cid][1]
        if ch["action"] == "delete":
            if ch["segment_id"] in segs:
                rejected.add(ch["segment_id"])
            else:
                report.append(f"SKIP {cid}: unknown segment {ch['segment_id']}")
        elif ch["action"] == "add_performer":
            p = ch["performer"]
            if p["id"] in perfs:
                report.append(f"SKIP {cid}: performer {p['id']} exists")
            else:
                out["performers"].append(p)
                perfs[p["id"]] = p

    def clashes(seg):
        # same person + same label overlap with a live (non-rejected) segment
        for o in out["segments"]:
            if o["id"] in rejected or o.get("review") == "rejected":
                continue
            if (o["person"], o["label"]) == (seg["person"], seg["label"]) and \
                    seg["start"] < o["end"] and o["start"] < seg["end"] and seg["person"] not in ("unknown", "crowd"):
                return o["id"]
        return None

    n = 1 + max((int(i[1:]) for i in segs if i[1:].isdigit()), default=0)
    adds = sorted((c for c in passed if changes[c][1]["action"] == "add"), key=lambda c: (-len(tally[c]), c))
    for cid in adds:
        ch = changes[cid][1]
        other = clashes(ch["segment"])
        if other:
            report.append(f"SKIP {cid}: add overlaps {other} for same person/label")
            continue
        s = dict(ch["segment"], id=f"s{n}", review="corrected")
        s.setdefault("notes", f"added by review ({cid})")
        n += 1
        out["segments"].append(s)

    accept_counts = {}
    for d in r1.values():
        for sid in d.get("accept", []):
            accept_counts[sid] = accept_counts.get(sid, 0) + 1
    for sid, s in segs.items():
        if s.get("label") != "sing":
            s.pop("role", None)  # e.g. a sing segment relabelled as speech
        if sid in rejected:
            s["review"] = "rejected"
        elif sid in corrected:
            s["review"] = "corrected"
        elif accept_counts.get(sid, 0) >= THRESHOLD:
            s["review"] = "accepted"

    out["segments"].sort(key=lambda s: (s["start"], s["id"]))
    reviews = sorted(s.get("review", "unreviewed") for s in out["segments"])
    report.append("result: " + ", ".join(f"{k}={reviews.count(k)}" for k in sorted(set(reviews))))
    text = "\n".join(report)
    print(text)
    if a.dry_run:
        return
    (rdir / "consensus_report.txt").write_text(text + "\n", encoding="utf-8")
    dest = Path(a.out) if a.out else Path(a.labels)
    if not a.out and not (rdir / "original.json").exists():
        (rdir / "original.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
