# Efficiency log (milestone 3)

Running record of every efficiency measurement and decision, in order, including what did not work.
Hardware for local numbers: Windows 11, single consumer NVIDIA GPU, torch cu128, onnxruntime-gpu 1.22.
Clips are 5 minutes. "x realtime" = seconds of video processed per second of compute.
Accuracy guardrail for keeping a change: dev WHEN F1 drops <= 0.005 and dev WHO attr drops <= 0.01
(milestone 2 full pipeline: dev F1 0.964, attr 0.762; test F1 0.922, attr 0.838). Settings are chosen on
dev only.

## Step 0 - profile before optimising

Added per-stage timing (`src/vocaldetector/timing.py`, stored in every output as `generator.params.timing`)
and `eval/bench.py`. Baseline, 6 clips (bs_01, beatles_02, abba_01, bs_03, kglw_01, gd_02), all models
on every second, faces at 10 fps:

| stage | s / clip | share |
|---|---|---|
| face_models (InsightFace det + ArcFace + landmarks) | 58.44 | 59% |
| shots (PySceneDetect, full-res decode) | 8.21 | 8% |
| ast_stem | 7.33 | 7% |
| ast_mix | 7.28 | 7% |
| two_voice (CPU) | 5.08 | 5% |
| crepe | 4.41 | 4% |
| demucs | 3.04 | 3% |
| frame_decode | 2.61 | 3% |
| tracking | 0.97 | 1% |
| other (probe, audio load, gate, decisions) | 1.66 | 2% |
| **total** | **99.0** | 3.0x realtime |

Model load 11.9 s; peak torch GPU memory 5.58 GiB. Per clip the face stage ranged 58-94 s (more faces on
screen = more ArcFace/landmark calls). Modal L4 end-to-end, milestone 2: 85.8 s for kglw_01.

**Lesson:** the intuition was that the audio models (Demucs especially) were the expensive part. The profile
says vision is ~70% of the time and Demucs is 3%.

## Experiment - learned audio router (the original idea), rejected

`eval/tune_router.py`, `src/vocaldetector/router.py`. A logistic regression over 2 s chunks of
pre-separation features (AST on the mix, 18 classes x mean/max) decides whether Demucs, CREPE, AST-on-stem
and two-voice need to run. Threshold = highest keeping the target recall of dev reference sing time;
skipped chunks are forced to "none". Simulated on cached features (no GPU).

| dev recall target | pad | dev skipped | dev F1 (0.960) | dev bnd (0.864) | test skipped | test sing recall | test F1 (0.915) |
|---|---|---|---|---|---|---|---|
| 0.99 | 1 | 33% | 0.958 | 0.853 | 43% | 0.899 | 0.886 |
| 0.995 | 1 | 31% | 0.960 | 0.863 | 40% | 0.915 | 0.894 |
| 0.995 | 2 | 29% | 0.961 | 0.856 | 40% | 0.905 | 0.883 |
| 0.999 | 1 | 27% | 0.960 | 0.864 | 25% | 0.941 | 0.903 |
| 0.999 | 2 | 26% | 0.961 | 0.864 | 32% | 0.944 | 0.901 |

Top router weights: ast_mix_sing_mean +1.77, ast_mix_singing_mean +1.48, musical_instrument_mean -1.04.
**Why rejected:** perfect-looking on dev, but on the jam-band test clips (King Gizzard, Grateful Dead) the
mix-level tagger cannot hear vocals buried under instruments, so up to 10% of singing would never reach the
detector - priority 1 is not missing singing. And the models it can skip add up to only ~15-20 s/clip.
**Lesson:** a router is only as general as its cheap features, and should be pointed at the stage the
profile says is expensive.

## Step 1 - cascade the other way: audio decides when vision runs

Stage A (audio) runs first; face analysis runs only inside detected sing segments +-1 s
(`faces.gate`, `video.merge_spans`, ffmpeg seeks to each span: `video.span_frames`).
Simulated first on cached 10 fps detections (`eval/sim_faces.py`, re-scores WHO on all 20 clips):

| policy | frames analysed | dev attr | dev multiF1 | dev persons (ref 33) | test attr | test multiF1 | test persons (ref 21) |
|---|---|---|---|---|---|---|---|
| baseline 10 fps, all frames | 100% | 0.762 | 0.689 | 87 | 0.838 | 0.771 | 49 |
| 5 fps | 50% | 0.776 | 0.702 | 84 | 0.831 | 0.772 | 44 |
| 3.3 fps | 33% | 0.751 | 0.682 | 62 | 0.859 | 0.756 | 34 |
| 2 fps | 20% | 0.753 | 0.681 | 49 | 0.851 | 0.729 | 26 |
| gate, 10 fps | 56% | 0.758 | 0.703 | 84 | 0.829 | 0.783 | 47 |
| gate 10 fps + 1 fps outside | 61% | 0.764 | 0.688 | 82 | 0.830 | 0.765 | 53 |
| gate 5 fps + 1 fps outside | 33% | 0.762 | 0.694 | 75 | 0.831 | 0.770 | 43 |
| **gate, 5 fps (chosen)** | **28%** | **0.776** | **0.702** | **79** | 0.831 | 0.773 | 42 |
| gate 3.3 fps + 1 fps outside | 23% | 0.759 | 0.680 | 60 | 0.859 | 0.758 | 36 |

Chosen on dev: best dev attr and multiF1 at 28% of the frames. Fewer frames also means fewer spurious
face clusters (87 -> 79 predicted persons).

**Live run, all 20 clips** (`work/bench/gated`): face_models 58.4 -> 17.6 s/clip; whole pipeline
99 -> 57.5 s/clip = **3.0x -> 5.2x realtime**. Accuracy vs milestone 2 (same scorer, dev / test):

| | dev F1 | dev bnd | dev attr | dev multiF1 | test F1 | test attr | test multiF1 | persons dev/test |
|---|---|---|---|---|---|---|---|---|
| milestone 2 | 0.964 | 0.849 | 0.762 | 0.689 | 0.922 | 0.838 | 0.771 | 87 / 49 |
| gated 5 fps | 0.964 | 0.838 | **0.743** | 0.693 | 0.923 | 0.833 | 0.765 | 75 / 44 |

WHEN is unchanged, but dev attr fell 0.019 - outside the 0.01 guardrail, although the simulation predicted
+0.014. **Lesson:** the simulation subsampled the cached OpenCV 10 fps frames; the live path decodes with
ffmpeg at 5 fps from each span start, so frame times and pixels differ slightly, and the singing-score
model was fitted on the old feature distribution. Fix: re-fit stage B on dev using the new pipeline's own
cached output (next).

## Steps 1b-3 - cheaper face calls, cheaper shots, overlap CPU and GPU work

After gating, the face stage was still the largest. Three changes (`models.Faces`, `video.py`, `pipeline.py`):

1. **Cheaper face calls.** InsightFace's `app.get` ran detector -> per-face landmark model (also estimating
   head pose, never used) -> per-face ArcFace, and small faces were filtered only afterwards. Now: detector,
   drop faces < 24 px *before* the per-face models, one batched landmark call per frame without the pose
   step, and **ArcFace only when needed**: a face overlapping (IoU >= 0.6) a face of the previous frame in
   the same shot reuses that embedding for up to 1 s (`faces.embed_every_s`). Over 20 clips: 34,649 faces,
   16,914 embedded, **17,735 reused (51%)**.
2. **Shot detection on small frames.** PySceneDetect decoded every frame at full resolution into Python and
   then downscaled to ~256 px itself. Now ffmpeg decodes straight to 256 px and feeds the same
   `ContentDetector` (`video.shots_small`): 8.3 -> 5.1 s.
3. **Overlap.** Shot detection (CPU/ffmpeg) runs in a thread while the GPU runs Demucs/CREPE/AST; the
   CPU-only two-voice harmony analysis runs in a thread while the GPU runs the face models; frame decoding is
   prefetched in a thread. Time the main thread spent waiting: shots 0.00 s, two-voice 0.00 s - both fully
   hidden. (Per-stage times now overlap, so they sum to more than the wall time.)

**All 20 clips** (`work/bench/m3`, `--features work/feat_m3`): **43.9 s/clip = 6.8x realtime** (baseline
99 s, 3.0x). Stage seconds/clip: face_detect 8.9, face_landmarks 6.0, face_embed 4.9, ast_stem 7.2,
ast_mix 7.2, two_voice 7.0 (hidden), shots 5.1 (hidden), crepe 4.4, demucs 3.2.

| | dev F1 | dev bnd | dev attr | dev multiF1 | test F1 | test attr | test multiF1 | persons dev/test |
|---|---|---|---|---|---|---|---|---|
| milestone 2 | 0.964 | 0.849 | 0.762 | 0.689 | 0.922 | 0.838 | 0.771 | 87 / 49 |
| steps 1-3 | **0.967** | 0.850 | **0.758** | 0.698 | 0.924 | 0.832 | 0.772 | 78 / 46 |

Within the guardrail (dev attr -0.004) with **no re-fit**. Re-fitting stage B on the new features
(`tune_who.py --feat work/feat_m3`, dev only) gave dev attr 0.768 but only by moving switch_penalty 10 -> 16,
and test multiF1 fell 0.772 -> 0.747 - not kept: a +0.01 dev gain from one knob is within noise.
**Lesson:** the 5 fps-only run (0.743) and this run (0.758) differ only by embedding reuse and decode details,
so dev attr moves ~0.015 from small perturbations; the guardrail should be read with that noise in mind.

## Step 4 - AST was 80% padding

The Hugging Face AST feature extractor pads every input to 1024 frames (10.24 s), the length the model was
trained on. Our windows are 2 s, so ~1214 tokens go through the transformer where ~230 carry audio
(attention cost grows with the square). `ast.native_length` cuts the input to 2 s and keeps the first
positional embeddings; `ast.fp16` runs it in half precision. Changes AST outputs, so the stage-A combiner
must be re-fit on dev before it can be switched on.

**Result** (`work/bench/ast`, all 20 clips): ast_stem + ast_mix **14.5 -> 1.6 s/clip (9x)**; whole pipeline
**31.6 s/clip = 9.5x realtime**. Combiner re-fit on dev (`tune.py --feat work/feat_ast --write`), stage A only:

| | dev F1 | dev bnd | test F1 | test bnd |
|---|---|---|---|---|
| milestone 2 AST (padded to 10.24 s) | 0.960 | 0.864 | 0.915 | 0.835 |
| native 2 s AST, fp16, re-fit | 0.957 | 0.860 | 0.910 | 0.826 |

Dev F1 -0.003, inside the guardrail, so it ships. The combiner still leans on the same evidence (top
weights: ast_mix_sing +1.91, ast_stem_sing +1.45, voc_rel_db +0.75).
**Lesson:** read the preprocessing of a pretrained model. The cost was not in the network design but in a
library default (pad to the training length) that silently made every input 5x longer than the audio.

**But the full pipeline told a different story.** A clean 20-clip run with the new AST and combiner
(`work/bench/final`, **31.2 s/clip = 9.6x realtime**) moved the stage-A sing segments slightly, and stage B
(tuned on the old segments) lost accuracy downstream: dev attr 0.758 -> 0.732, full-pipeline dev boundary hit
0.850 -> 0.830. Re-fitting stage B on dev for the new upstream (`tune_who.py --feat work/feat_final`) brought
dev attr back to 0.752 - exactly at the guardrail - and improved multi-singer F1, but the boundary loss
remained. **Lesson:** a change that passes its own stage's check can still cost accuracy two stages later;
benchmark the whole pipeline, not the component.

## Decision - two profiles instead of one compromise

Boundary precision is priority 2 in the brief and speed is priority 7, so the faster setting is not forced
on everyone. `config.yaml` now has profiles (`load_config(profile=)`, `--profile` in the CLI, `bench.py`,
`tune.py`, `tune_who.py`, `predict_cached.py`); each profile carries its own dev-fitted combiner and
attribution settings.

| profile | s / 5-min clip | x realtime | dev F1 | dev bnd | dev attr | dev multiF1 | test F1 | test bnd | test attr | test multiF1 |
|---|---|---|---|---|---|---|---|---|---|---|
| milestone 2 | 99.0 | 3.0x | 0.964 | 0.849 | 0.762 | 0.689 | 0.922 | 0.828 | 0.838 | 0.771 |
| **accurate** (default) | 43.9 | **6.8x** | 0.967 | 0.850 | 0.758 | 0.698 | 0.924 | 0.828 | 0.832 | 0.772 |
| **fast** | 31.2 | **9.6x** | 0.961 | 0.830 | 0.752 | 0.703 | 0.913 | 0.795 | 0.833 | 0.783 |

Both rows reproduce exactly from cached features (`predict_cached.py --profile ...`). Peak torch GPU memory
is unchanged at 5.58 GiB; model load 3.7 s warm.

## Where the time goes now (accurate profile, s/clip; threads overlap)

face_detect 8.9, face_landmarks 6.0, face_embed 4.9 | ast 14.5 (1.6 in fast) | crepe 4.4 | demucs 3.2 |
two_voice 7.0 and shots 5.1 run in background threads, fully hidden.

## Deployed on Modal (L4), accurate profile

kglw_01 (5 min), three runs: **82.5 / 83.0 / 91.4 s** (cold-container wall 113 s), against 85.8 s for
milestone 2. So the local 2.3x did not carry over to the L4. Stage seconds on the L4 (warm):

| stage | L4 | local RTX 5080 (6-clip mean) |
|---|---|---|
| ast_stem + ast_mix | 22.0 + 22.0 | 7.3 + 7.3 |
| crepe | 12-20 | 4.4 |
| demucs | 7.3-8.5 | 3.2 |
| face_detect + landmarks + embed | 10.7 + 3.6 + 0.7 = 15 | 8.9 + 6.0 + 4.9 |
| two_voice, shots (hidden in threads) | 10.3, 8.1 | 7.0, 5.1 |

The face-stage work that milestone 3 cut is now about 15 s on the L4. What is left is the fp32 audio models: AST
alone is 44 s, about 3x slower than on the 5080. Giving the container 4 CPU cores (`cpu=4.0`) changed nothing,
so the limit is the L4's fp32 throughput, not CPU-side feature extraction. The setting was reverted.

The fix is the one the `fast` profile already has. AST in fp16 at native length takes 1.6 s/clip locally,
and the L4's fp16 tensor cores are about 4x its fp32 rate. **Next step:** let the API pick a profile, or
validate fp16 alone in `accurate` on dev.

## Still open (ranked by expected payoff)

0. On Modal, AST fp32 dominates (44 s of 83 s): see above.
1. Face detector is now the largest single cost (8.9 s): lower `det_size` 640 -> 480 for close-up shots,
   or skip detection on frames inside a shot where nothing moved (track-and-verify).
2. Landmark crops/alignment run in Python per face (skimage similarity transform): batch them in numpy.
3. CREPE `full` -> `tiny`/`small`, hop 10 -> 20 ms (4.4 s).
4. Modal: memory snapshots for cold start (cold wall 113 s vs 83 s warm), and $/hour.
5. ONNX/TensorRT export only if one model still dominates after the above.
