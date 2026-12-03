# JamCut Vocal Detector

Given a video of a musical performance (one or more people; type, setting, genre, duration, etc. unknown in advance), output **when someone is singing** and **who is singing**: a list of `{time range, person}`. The person format is flexible (description string, bounding box, rough coordinates, or a track ID).

## Priorities (descending)

1. Correctness of classifying singing time ranges
2. Precision of those time ranges
3. Identifying a single person singing (time range => 1 person)
4. Identifying multiple performers singing simultaneously (time range => [persons])
5. Avoiding classifying speaking/non-singing moments as singing
6. Handling a variety of video/performance types
7. Speed and cost to run

## Constraints

- Commit to a GitHub repo.
- Never commit model weights or video files.
- Time budget: 4-6 hours.

## Dataset

- `dataset/clips.csv`: manifest with columns `clip_id, artist, youtube_id, start, end, multi_singer, source_title`.
  - `multi_singer` is a pre-download guess, not verified.
- `dataset/download_clips.sh [yt-dlp path] [ffmpeg dir]`: downloads 5-minute clips into `dataset/videos/` (gitignored).
- yt-dlp: `C:\Users\Scott\Downloads\yt-dlp.exe`
- ffmpeg (installed via winget; not on PATH in existing shells): `C:\Users\Scott\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin`

## Approach / Design

- Label format: see `dataset/labels/schema.md` (validate with `python -I dataset/labels/validate_labels.py <files>`).
- Detector package: `src/vocaldetector/` (installed editable into `.venv`; run with `.venv/Scripts/python -I -m vocaldetector.cli`). Config + tuned weights: `src/vocaldetector/config.yaml`.
- Open-weight models only (Demucs, torchcrepe, AST; faces/TalkNet/ECAPA planned). Deployed on Modal (`modal_app.py`), async job API: URL in → job id → JSON.
- Eval: `eval/evaluate.py` (scores), `eval/tune.py` (fits combiner on dev = bs_/beatles_/abba_, reports test = kglw_/gd_; never tune on test).
- Reference timing came from the same loudness gate stage A starts from, so test WHEN scores are partly circular.

## Repo

- GitHub: https://github.com/scogold/VisionAudio-Vocal-Detector (remote `origin`). The project brief file is gitignored.

## Notes

TBD — add as decisions are made.
