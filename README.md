# VisionAudio Vocal Detector

Given a video of a musical performance, find **when someone is singing** and **who** is singing.
Output follows the label schema in [`dataset/labels/schema.md`](dataset/labels/schema.md): segments with
`start`, `end`, `person`, `label` (`sing` / `speech` / `crowd_sing`), `role`, `on_screen`, and `confidence`.

> Status: **milestone 1** — audio-only WHEN detection (singing vs speech vs nothing) with a learned
> combiner, evaluation harness, and Modal async API. WHO (face tracks + active-singer model + voice
> re-ID) is next; until then every segment's `person` is `"unknown"`.

## How it works (current)

1. **Vocal separation**: Demucs `htdemucs` splits the audio into a vocal stem and the accompaniment.
2. **Per-0.1 s features**:
   - vocal-stem loudness gate
   - CREPE pitch periodicity and stability (sung notes are sustained and pitched; noise and bleed are not)
   - AST (AudioSet) probabilities for singing, speech, crowd, harmonica, music and more, on both the stem and the mix
   - a DSP two-voice (harmony) score
3. **Combiner**: a logistic regression trained on the dev clips scores each 0.1 s window as none, sing or speech. Hysteresis and smoothing are applied, then the schema rules (merge gaps < 0.5 s, minimum length 0.3 s), then boundaries are snapped to the 20 ms gate edges.
4. **Confidence** is calibrated with isotonic regression on the dev clips.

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
