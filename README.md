# VisionAudio Vocal Detector

Given a video of a musical performance, find **when someone is singing** and **who** is singing.
Output follows the label schema in [`dataset/labels/schema.md`](dataset/labels/schema.md): segments with
`start`, `end`, `person`, `label` (`sing` / `speech` / `crowd_sing`), `role`, `on_screen`, and `confidence`.

> Status: **milestone 2 (in progress)**. WHEN is audio-only (milestone 1). WHO now attributes each sing
> window to face-identity clusters (`p1..pN` with a bounding box and stage position), including a second
> simultaneous singer as `harmony`. The Modal deployment runs both stages.

## How it works (current)

1. **Vocal separation**: Demucs `htdemucs` splits the audio into a vocal stem and the accompaniment.
2. **Per-0.1 s features**:
   - vocal-stem loudness gate
   - CREPE pitch periodicity and stability (sung notes are sustained and pitched; noise and bleed are not)
   - AST (AudioSet) probabilities for singing, speech, crowd, harmonica, music and more, on both the stem and the mix
   - a DSP two-voice (harmony) score
3. **Combiner**: a logistic regression trained on the dev clips scores each 0.1 s window as none, sing or speech. Hysteresis and smoothing are applied, then the schema rules (merge gaps < 0.5 s, minimum length 0.3 s), then boundaries are snapped to the 20 ms gate edges.
4. **Confidence** is calibrated with isotonic regression on the dev clips.

### WHO (stage B: `video.py`, `who.py`)

1. **Shots and faces**: PySceneDetect cuts; InsightFace `buffalo_l` (SCRFD detector, ArcFace identity,
   68-point landmarks) on frames sampled at 10 fps. Detections are linked into tracks within a shot. The
   mouth opening (inner-lip gap ÷ mouth width) is recorded per face.
2. **"Is this face singing?" score** per track per 0.1 s: mouth opening, mouth motion, correlation of mouth
   opening with the **separated vocal stem's** loudness, face size, and mouth relative to the other faces.
   A logistic regression is fitted on dev (`eval/tune_who.py`). Reference labels don't say which face
   track is which performer, so face clusters are matched to reference performers by on-screen dominance
   while they sing (weak labels).
3. **Identities**: tracks are clustered across shots by ArcFace similarity.
4. **Attribution**: within each run of sing segments, a Viterbi pass over {persons, unknown} picks the lead
   per window with a switching cost. A per-clip prior (how much each person has been *seen* singing) lets
   off-screen windows go to a known singer instead of `unknown`. Where the two-voice score is high, the best
   other visible singer is added as `harmony`.

## Results (WHO)

Predicted persons are mapped 1:1 to reference performers by Hungarian matching on co-sung time (as in
diarization scoring). **attr**: on frames with exactly one known reference singer, the share where the
mapped predicted person is singing. **base**: the same frames if you always name the clip's main singer,
an oracle baseline that can't do simultaneous singers. **multiF1**: person-set F1 on frames with ≥ 2
reference singers.

| variant | split | attr | unknown | base | multiF1 | #pred / #ref persons |
|---|---|---|---|---|---|---|
| hand-set face score | test | 0.627 | 0.061 | 0.844 | 0.615 | 83 / 21 |
| fitted score, no prior (v1) | test | 0.633 | 0.244 | 0.844 | 0.633 | 25 / 21 |
| **fitted + prior + tuned** | dev | 0.773 | 0.000 | 0.754 | 0.716 | 91 / 33 |
| **fitted + prior + tuned** | test | **0.842** | 0.000 | 0.844 | **0.784** | 46 / 21 |

What this means:
- **Single singer**: about level with the main-singer baseline on test (0.842 vs 0.844); ahead on 5 of 8
  test clips (gd_02 only by 0.999 vs 0.997), level on kglw_02, and behind on gd_01 (one singer split into
  2 clusters) and gd_04.
- **Simultaneous singers**: 0.78 set-F1, which the baseline can't do at all.
- **Wide shots are weak.** Faces are tiny and mouth opening is unreliable; most good attributions come from
  close-ups. The fitted face score leans almost entirely on mouth opening.
- **Too many persons** (46 predicted vs 21 real on test): low-threshold harmony picks up extra face clusters.
- **Boxes**: `bbox` is the segment's median face box; for `on_screen: partial` segments it shows where the
  singer was when visible, not in every frame.
- WHEN moved slightly with stage B on (test F1 0.927 → 0.929), because the merge-gaps-under-0.5 s rule is
  re-applied per person.

## Results (WHEN, 10 ms frames)

Dev = 12 clips (Billy Strings, Beatles, ABBA); test = 8 clips (King Gizzard, Grateful Dead). Tuning used dev only.

| variant | split | P | R | F1 | F1 ±0.25 s collar | boundary hit ±0.25 s | speech→sing |
|---|---|---|---|---|---|---|---|
| loudness gate only | dev | 0.850 | 0.963 | 0.903 | 0.905 | 0.914 | 0.829 |
| + CREPE pitch | dev | 0.877 | 0.863 | 0.870 | 0.873 | 0.822 | 0.628 |
| + AST rules | dev | 0.967 | 0.847 | 0.903 | 0.912 | 0.786 | 0.090 |
| **learned combiner** | dev | 0.963 | 0.954 | **0.958** | 0.966 | 0.888 | **0.044** |
| loudness gate only | test | 0.933 | 0.957 | 0.944 | 0.952 | 0.910 | 0.997 |
| **learned combiner** | test | 0.944 | 0.912 | 0.927 | 0.936 | 0.858 | **0.000** |

Caveat: the reference labels are AI-generated, and their timing came from the same vocal-stem loudness gate.
That is why "gate only" scores well on the test set, especially the consensus-reviewed clips. On the speech
error, though, the gate fails badly: it calls nearly all speech singing (0.83 on dev, 0.997 on test), which
the combiner fixes.

## Usage

```bash
python -m venv .venv && .venv/Scripts/pip install -e .[deploy]     # Windows paths; use bin/ on Linux/macOS
.venv/Scripts/python -I -m vocaldetector.cli video.mp4 -o out/ [--features feat/]
.venv/Scripts/python -I eval/evaluate.py out/ dataset/labels
.venv/Scripts/python -I eval/tune.py [--write]                       # needs cached --features
.venv/Scripts/python -I tools/extract_faces.py dataset/videos/*.mp4 -o work/feat   # cache face tracks
.venv/Scripts/python -I eval/tune_who.py [--write]                   # fit/tune WHO on dev, report test
.venv/Scripts/python -I eval/predict_cached.py -o work/pred_who      # rebuild output from caches
```

### Modal API

```bash
modal token new
modal run modal_app.py::download_weights
modal deploy modal_app.py
# POST {url, start?, end?} -> {"job_id"}; GET /jobs/{id} -> running | done(result) | error
curl -X POST "$URL/jobs" -H "Modal-Key: $KEY" -H "Modal-Secret: $SECRET" \
     -H "Content-Type: application/json" -d '{"url":"https://.../video.mp4"}'
```

## Repo map

- `src/vocaldetector/`: the detector (`pipeline.py`, `features.py`, `when.py`, `models.py`, `config.yaml`)
- `modal_app.py`: GPU deployment and async job API
- `eval/`: scoring and tuning
- `dataset/`: clip manifest, download script, label schema, validator, AI-generated labels and review records (videos not committed)
- `tools/autolabel/`: the pipeline that produced the reference labels
- `tools/review/`: the consensus script for the 3-reviewer label review
- `tools/visualize/`: renders labels onto a video
- `agents/`, `.claude/agents/`: Claude Code subagent definitions for the label review team
