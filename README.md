# VisionAudio Vocal Detector

Given a video of a musical performance, find **when someone is singing** and **who** is singing.
Output follows the label schema in [`dataset/labels/schema.md`](dataset/labels/schema.md): segments with
`start`, `end`, `person`, `label` (`sing` / `speech` / `crowd_sing`), `role`, `on_screen`, and `confidence`.

> Status: **milestone 3 complete**. WHEN is audio-only. WHO attributes each sing window to face-identity
> clusters (`p1..pN` with a bounding box and stage position), including a second simultaneous singer as
> `harmony`. Milestone 3 (efficiency): **3.0x -> 6.8x realtime** locally at the same accuracy (9.6x with
> `--profile fast`). See [Efficiency](#efficiency) and the full log in [`docs/efficiency.md`](docs/efficiency.md).
> The Modal deployment (accurate profile) and the [web interface](https://scottgoldin.com/vocaldetector/) are live.

## How it works (current)

1. **Vocal separation**: Demucs `htdemucs` splits the audio into a vocal stem and the accompaniment.
2. **Per-0.1 s features**:
   - vocal-stem loudness gate
   - CREPE pitch periodicity and stability (sung notes are sustained and pitched; noise and bleed are not)
   - AST (AudioSet) probabilities for singing, speech, crowd, harmonica, music and more, on both the stem and the mix
   - a DSP two-voice (harmony) score
3. **Combiner**: a logistic regression trained on the dev clips scores each 0.1 s window as none, sing or speech. Hysteresis and smoothing are applied, then gaps < 0.3 s are merged (tuned on dev), segments < 0.3 s dropped, and boundaries snapped to the 20 ms gate edges. Stage B later re-applies the schema's 0.5 s merge rule per person to sing segments.
4. **Confidence** is calibrated with isotonic regression on the dev clips.

### WHO (stage B: `video.py`, `who.py`)

1. **Shots and faces**: PySceneDetect's content detector on 256 px frames (run in a background thread
   during the audio stage); InsightFace `buffalo_l` (SCRFD detector, ArcFace identity, 68-point landmarks)
   at 5 fps, **only inside stage-A sing segments ±1 s**. Detections are linked into tracks within a shot;
   a face that overlaps the same face in the previous frame reuses its ArcFace embedding for up to 1 s. The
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

All 20 clips now have 3-reviewer consensus labels (the 12 dev clips were reviewed in milestone 2), and both
stages were re-fitted on the corrected dev labels. The first two rows are from development, against the
earlier dev labels.

| variant | split | attr | unknown | base | multiF1 | #pred / #ref persons |
|---|---|---|---|---|---|---|
| hand-set face score | test | 0.627 | 0.061 | 0.844 | 0.615 | 83 / 21 |
| fitted score, no prior (v1) | test | 0.633 | 0.244 | 0.844 | 0.633 | 25 / 21 |
| **fitted + prior + tuned** | dev | 0.762 | 0.000 | 0.750 | 0.689 | 87 / 33 |
| **fitted + prior + tuned** | test | **0.838** | 0.000 | 0.844 | **0.771** | 49 / 21 |

What this means:
- **Single singer**: about level with the main-singer baseline on test (0.838 vs 0.844); ahead on 5 of 8
  test clips (gd_02 only by 0.999 vs 0.997), level on kglw_02, and behind on gd_01 (one singer split into
  3 clusters) and gd_04.
- **Simultaneous singers**: 0.77 set-F1, which the baseline can't do at all.
- **Wide shots are weak.** Faces are tiny and mouth opening is unreliable; most good attributions come from
  close-ups. The fitted face score leans almost entirely on mouth opening.
- **Too many persons** (49 predicted vs 21 real on test): low-threshold harmony picks up extra face clusters.
- **Boxes**: `bbox` is the segment's median face box; for `on_screen: partial` segments it shows where the
  singer was when visible, not in every frame.
- WHEN shifts slightly with stage B on (test F1 0.915 → 0.922, boundary hit 0.835 → 0.828), because the
  merge-gaps-under-0.5 s rule is re-applied per person.

## Results (WHEN, 10 ms frames)

Dev = 12 clips (Billy Strings, Beatles, ABBA); test = 8 clips (King Gizzard, Grateful Dead). Tuning used dev
only. Re-fitted on the consensus dev labels; the tuning objective is F1@collar + **0.5** × boundary hit −
0.5 × speech→sing. Boundary precision is priority 2, and at the earlier weight of 0.1 the re-fit chose 0.9 s
smoothing, which cut boundary hit to 0.852 on dev and 0.799 on test.

| variant | split | P | R | F1 | F1 ±0.25 s collar | boundary hit ±0.25 s | speech→sing |
|---|---|---|---|---|---|---|---|
| loudness gate only | dev | 0.838 | 0.970 | 0.899 | 0.901 | 0.886 | 0.883 |
| + CREPE pitch | dev | 0.873 | 0.873 | 0.873 | 0.877 | 0.813 | 0.684 |
| + AST rules | dev | 0.967 | 0.863 | 0.912 | 0.922 | 0.785 | 0.061 |
| **learned combiner** | dev | 0.967 | 0.954 | **0.960** | 0.969 | 0.864 | **0.028** |
| loudness gate only | test | 0.934 | 0.955 | 0.944 | 0.953 | 0.905 | 1.000 |
| + CREPE pitch | test | 0.944 | 0.897 | 0.920 | 0.930 | 0.847 | 0.959 |
| + AST rules | test | 0.953 | 0.872 | 0.911 | 0.923 | 0.810 | 0.000 |
| **learned combiner** | test | 0.946 | 0.886 | 0.915 | 0.924 | 0.835 | **0.000** |

Milestone 1, fitted on the unreviewed dev labels, scored test F1 0.927 and boundary hit 0.858. The re-fit
on corrected dev labels scores a little lower on test.

Caveat: the reference labels are AI-generated, and their timing came from the same vocal-stem loudness gate.
That is why "gate only" scores best on the test set (F1 0.944): test WHEN partly measures agreement with that
gate. On the speech error, though, the gate fails badly: it calls nearly all speech singing (0.88 on dev,
1.000 on test), which the combiner fixes.

## Efficiency

Profiled first (`eval/bench.py`, per-stage timing in every output under `generator.params.timing`): the
face models were 59% of the time and Demucs only 3%. Changes, each checked against dev accuracy:

| change | effect |
|---|---|
| cascade: faces analysed only where stage A heard singing, at 5 fps | face frames -72% |
| batched landmarks/ArcFace, small faces dropped before the per-face models, ArcFace reused within a track | 51% of embeddings reused |
| shot detection on ffmpeg-decoded 256 px frames, in a thread during the audio stage | 8.3 s -> hidden |
| two-voice (CPU) in a thread during the face models; frame decode prefetched | 7.0 s -> hidden |
| `fast` profile: AST on its native 2 s input (the HF extractor pads to 10.24 s) in fp16, models re-fitted | AST 14.5 -> 1.6 s |

| profile | s / 5-min clip | x realtime | dev F1 | dev bnd | dev attr | test F1 | test bnd | test attr |
|---|---|---|---|---|---|---|---|---|
| milestone 2 | 99.0 | 3.0x | 0.964 | 0.849 | 0.762 | 0.922 | 0.828 | 0.838 |
| **accurate** (default) | 43.9 | **6.8x** | 0.967 | 0.850 | 0.758 | 0.924 | 0.828 | 0.832 |
| `--profile fast` | 31.2 | **9.6x** | 0.961 | 0.830 | 0.752 | 0.913 | 0.795 | 0.833 |

Tried and rejected: a learned router that skips the audio models on chunks the mix-level tagger thinks have no
vocals. It skipped ~30% of dev audio at no cost, but missed up to 10% of singing on the jam-band test clips,
and could only save ~15 s/clip. Details, all numbers, and the remaining ideas: [`docs/efficiency.md`](docs/efficiency.md).

On the Modal L4 the gain is smaller: 83 s for a 5-min clip warm, against 86 s for milestone 2. The face stage
shrank to ~15 s, but there the fp32 audio models dominate (AST 44 s; the L4 has about half the 5080's fp32
throughput). The `fast` profile's fp16 AST is the fix, so serving it on Modal is the next step.

## Usage

```bash
python -m venv .venv && .venv/Scripts/pip install -e .[deploy]     # Windows paths; use bin/ on Linux/macOS
.venv/Scripts/python -I -m vocaldetector.cli video.mp4 -o out/ [--features feat/] [--profile fast]
.venv/Scripts/python -I eval/bench.py dataset/videos/*.mp4 -o work/bench/x [--profile fast] [--set faces.fps=10]
.venv/Scripts/python -I eval/sim_faces.py                            # simulate face-sampling policies from cache
.venv/Scripts/python -I eval/tune_router.py                          # simulate the (rejected) audio router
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

### Web interface

Live at **https://scottgoldin.com/vocaldetector/**: upload a video (or open a bundled example), and the
result plays back on your own file with the singer's box drawn over it, a lane per performer, and a
clickable segment list.

- `web/site/`: the static page (plain HTML/CSS/JS, no build). `config.js` holds the backend URL.
  Run locally with `python -m http.server 8765 -d web/site` (the backend allows `localhost` origins).
- `web/modal_web.py`: the public backend, a separate Modal app (`vocaldetector-web`) that stores the upload
  in the `vocaldetector-inputs` volume and calls the deployed `VocalDetector.detect`. No auth, so it has
  caps at the top of the file: 300 MB uploads, 5 min clips (ffprobe-checked), 3 jobs at once, 40 jobs a day,
  5 per IP a day, CORS limited to scottgoldin.com and localhost; uploads are deleted when the job ends.
  Deploy with `modal deploy web/modal_web.py`.
- `web/publish.sh <scottgoldin.com checkout>`: copies `web/site/` into that Pages repo's `vocaldetector/`
  folder; commit and push there.

## Repo map

- `src/vocaldetector/`: the detector (`pipeline.py`, `features.py`, `when.py`, `models.py`, `config.yaml`)
- `modal_app.py`: GPU deployment and async job API
- `web/`: public web interface and its backend
- `eval/`: scoring and tuning
- `dataset/`: clip manifest, download script, label schema, validator, AI-generated labels and review records (videos not committed)
- `tools/autolabel/`: the pipeline that produced the reference labels
- `tools/review/`: the consensus script for the 3-reviewer label review
- `tools/visualize/`: renders labels onto a video
- `agents/`, `.claude/agents/`: Claude Code subagent definitions for the label review team
