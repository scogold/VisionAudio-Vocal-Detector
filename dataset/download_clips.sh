#!/usr/bin/env bash
# Downloads 5-minute clips listed in clips.csv into dataset/videos/.
# Usage: bash dataset/download_clips.sh [path/to/yt-dlp] [ffmpeg dir]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
YTDLP="${1:-yt-dlp}"
FFMPEG_DIR="${2:-}"
OUT="$HERE/videos"
mkdir -p "$OUT"

ff_args=()
[ -n "$FFMPEG_DIR" ] && ff_args=(--ffmpeg-location "$FFMPEG_DIR")

tail -n +2 "$HERE/clips.csv" | tr -d '\r' | while IFS=, read -r clip_id artist yid start end multi title; do
  if [ -f "$OUT/$clip_id.mp4" ]; then echo "skip $clip_id"; continue; fi
  echo ">>> $clip_id ($artist) $yid $start-$end"
  "$YTDLP" "${ff_args[@]}" --no-playlist \
    -f "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/b" \
    --merge-output-format mp4 \
    --download-sections "*$start-$end" --force-keyframes-at-cuts \
    -o "$OUT/$clip_id.%(ext)s" \
    "https://www.youtube.com/watch?v=$yid" </dev/null \
    || echo "FAILED $clip_id" >> "$OUT/failed.txt"
done
