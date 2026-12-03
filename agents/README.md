# Label Review Team

Three Opus reviewers check the AI-generated labels in `dataset/labels/<clip_id>.json` and agree on the final labels by majority vote (2 of 3).

| Agent | Focus (all three review the whole file and vote on everything) |
|---|---|
| `label-review-timing` | **When**: missed or false vocal segments, boundary precision, sing vs speech vs crowd_sing, gap and min-length rules |
| `label-review-identity` | **Who**: performer roster, person attribution across camera cuts, `on_screen`, stage_position |
| `label-review-harmony` | **Together**: simultaneous singers, lead/harmony/backing roles, plus a skeptical pass over low-confidence segments |

## Protocol (per clip)

Work files live in `dataset/labels/reviews/<clip_id>/`.

**Round 1: independent review.** Each reviewer works without reading the others' files and writes `r1_<agent-name>.json`:

```json
{
  "clip_id": "abba_01_switzerland1979",
  "reviewer": "label-review-timing",
  "round": 1,
  "accept": ["s1", "s4"],
  "changes": [
    {"cid": "timing-1", "action": "modify", "segment_id": "s2",
     "set": {"end": 33.2}, "reason": "harmony continues to end of chorus", "evidence": ["frame 32.5s: p2 mouth open at mic"]},
    {"cid": "timing-2", "action": "delete", "segment_id": "s5", "reason": "guitar feedback, not vocals", "evidence": ["..."]},
    {"cid": "timing-3", "action": "add", "segment": {"start": 210.0, "end": 214.5, "person": "p1", "label": "speech", "on_screen": "true", "confidence": 0.8, "evidence": "visual"}, "reason": "...", "evidence": ["..."]},
    {"cid": "timing-4", "action": "add_performer", "performer": {"id": "p4", "desc": "...", "stage_position": "right"}, "reason": "...", "evidence": ["..."]},
    {"cid": "timing-5", "action": "modify_performer", "performer_id": "p1", "set": {"desc": "..."}, "reason": "...", "evidence": ["..."]}
  ]
}
```

- `accept`: segment ids the reviewer checked and agrees with as they are.
- `cid` values must be unique across the team; prefix them with your focus word (`timing-`, `identity-`, `harmony-`).
- An `add` segment has no `id`; one is assigned when it's applied.

**Round 2: vote.** After all three round-1 files exist, each reviewer reads the other two and writes `r2_<agent-name>.json`:

```json
{"clip_id": "...", "reviewer": "label-review-identity", "round": 2,
 "votes": {"timing-1": "agree", "timing-2": "disagree", "harmony-3": "agree"},
 "comments": {"timing-2": "frame 201s shows p3 singing off-mic"}}
```

A reviewer's own changes count as `agree` automatically. Vote on every change made by the others. To **withdraw** one of your own round-1 changes (e.g. another reviewer's evidence changed your mind), vote `disagree` on your own cid in round 2.

**Apply.** `python -I tools/review/apply_consensus.py dataset/labels/<clip_id>.json dataset/labels/reviews/<clip_id>`
- A change passes when 2 or more of 3 reviewers agree.
- If two passing changes set the same field of the same segment to different values, the one with more votes wins. On a tie, neither is applied and the conflict is reported.
- Segments that a passing change modified get `review: "corrected"`. A passing delete sets `review: "rejected"`; the segment is kept for the audit trail. Added segments get `review: "corrected"`. Untouched segments that 2 or more reviewers listed in `accept` get `review: "accepted"`.
- The original file is saved to `reviews/<clip_id>/original.json` and a `consensus_report.txt` is written. The result must pass `dataset/labels/validate_labels.py`.

## Running it

Claude Code loads subagent definitions from `.claude/agents/`. These live in `./agents/`, so copy them there (or ask Claude to) to make them invocable by name. Otherwise the main session can start each one with its file contents as the prompt. Run the 3 round-1 reviews in parallel, then the 3 round-2 votes in parallel, then apply.
