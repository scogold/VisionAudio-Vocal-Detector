# Label schema v1.0

One JSON file per clip: `dataset/labels/<clip_id>.json`, where `clip_id` matches `dataset/clips.csv`.
Labels are AI-generated to start; provenance and confidence are recorded so they can be spot-checked later.
Validate with: `python -I dataset/labels/validate_labels.py dataset/labels/*.json`

## Structure

```json
{
  "schema_version": "1.0",
  "clip_id": "abba_01_switzerland1979",
  "video": {"file": "videos/abba_01_switzerland1979.mp4", "duration_s": 300.0, "fps": 25, "width": 1280, "height": 720},
  "generator": {
    "kind": "ai",
    "name": "autolabel-v0",
    "models": ["<model ids used>"],
    "created_at": "2026-12-03T12:00:00Z",
    "params": {}
  },
  "performers": [
    {"id": "p1", "desc": "blonde woman, white jumpsuit", "instrument": "none",
     "stage_position": "left", "is_vocalist": true}
  ],
  "shots": [{"start": 0.0, "end": 7.3}, {"start": 7.3, "end": 15.1}],
  "segments": [
    {"id": "s1", "start": 12.4, "end": 31.0, "person": "p1",
     "label": "sing", "role": "lead", "on_screen": "true",
     "confidence": 0.86, "evidence": "audio+visual",
     "review": "unreviewed", "notes": ""}
  ]
}
```

## Fields

| Field | Required | Values / meaning |
|---|---|---|
| `schema_version` | yes | `"1.0"` |
| `clip_id` | yes | Must exist in `clips.csv` |
| `video.duration_s` | yes | Clip length in seconds; other `video` fields optional |
| `generator.kind` | yes | `ai` \| `human` \| `detector` |
| `generator.name`, `models`, `created_at`, `params` | optional | Provenance |
| `performers[].id` | yes | `p1..pN`, unique within the clip only (no cross-clip identity) |
| `performers[].desc` | yes | Appearance description (clothes, hair, instrument) |
| `performers[].stage_position` | yes | `left` \| `center` \| `right` \| `rear` \| `unknown`. Where they stand **on stage**, not on screen, so it survives camera cuts |
| `performers[].instrument`, `is_vocalist` | optional | |
| `shots` | optional | Camera-cut boundaries from an automatic detector; contiguous, within the clip |
| `segments[].id` | yes | Unique within the file |
| `segments[].start`, `end` | yes | Seconds (0.1 s precision) relative to the **clip file** start; `0 ≤ start < end ≤ duration_s` |
| `segments[].person` | yes | A performer id, `unknown` (vocals heard, not attributable), or `crowd` |
| `segments[].label` | yes | `sing` \| `speech` \| `crowd_sing` |
| `segments[].role` | `sing` only | `lead` \| `harmony` \| `backing` \| `unknown` |
| `segments[].on_screen` | yes | `true` \| `false` \| `partial` \| `unknown`: whether the person is visible |
| `segments[].confidence` | when kind is `ai`/`detector` | 0–1 |
| `segments[].evidence` | optional | `audio` \| `visual` \| `audio+visual` |
| `segments[].review` | optional (default `unreviewed`) | `unreviewed` \| `accepted` \| `corrected` \| `rejected` |
| `segments[].notes` | optional | Free text |

## Segmentation conventions

1. **One segment per person.** Simultaneous singers get separate, overlapping segments. Overlap is allowed across people, never for the same person with the same label.
2. **Uncovered time = no vocals** (instrumental or silence).
3. Merge gaps **< 0.5 s** (breaths, line breaks) within one person's singing.
4. Minimum segment length **0.3 s**.
5. Segments may span camera cuts; do not split at shot boundaries.
