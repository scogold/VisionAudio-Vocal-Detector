# overlay_labels.py

Renders a label file (`dataset/labels/schema.md`, v1.0) on top of its video clip, so labels can be spot-checked by eye.
Needs only the Python 3.12 standard library and ffmpeg/ffprobe.

```
python -I tools/visualize/overlay_labels.py <video.mp4> <labels.json> -o <out.mp4> [--start S --end E] [--ffmpeg-dir DIR]
```

Example (first 40 s):

```
python -I tools/visualize/overlay_labels.py dataset/videos/kglw_01_kexp.mp4 dataset/labels/kglw_01_kexp.json -o work/viz/kglw_01_kexp.mp4 --start 0 --end 40
```

Options: `--ffmpeg-dir` defaults to the winget Gyan FFmpeg 9.1 bin dir and falls back to PATH. `--font`/`--font-bold` (Arial by default),
`--crf` (23), `--preset` (veryfast), `--keep-graph` (keep the generated `<out>.filtergraph.txt` for debugging).

## What the overlay shows

- **Timeline strip (bottom):** one lane per performer, plus `unknown` / `crowd` lanes when used. The bars cover the whole window.
  Colors: sing lead = green, harmony = pale green, backing = dark green, sing with unknown role = yellow-green, speech = blue, crowd_sing = orange.
  Fill opacity scales with confidence; a thin full-color outline keeps the hue readable when the fill is faint.
  A red playhead moves with the video. White ticks mark shot cuts. The axis shows clip time.
- **Now-active panel (top-left):** one block per active segment. It shows `p1 SING lead  conf 0.86  on_screen:true  [audio+visual]`,
  then `stage:<pos>  <desc>` (and notes). Low-confidence lines are dimmer. When nothing is active, a small grey "no vocals" appears.
- **CUT flash:** a yellow "CUT" label and a white frame border for 0.3 s at each shot boundary.
- **Header (top-right):** clip_id, generator kind:name, and the rendered window.

## Notes

- `--start/--end` use input seeking (`-ss`/`-t` before `-i`). All overlay times are shifted by `start`, so they stay in sync.
- The filtergraph is written to a file and passed with `-/filter_complex <file>` (ffmpeg 7 and later) or `-filter_complex_script` (older ffmpeg).
  This avoids Windows command-length limits.
- Text escaping is done in `ff_escape_value()`, which handles both escaping levels, the option value and the filtergraph.
  drawtext runs with `expansion=none`, so `%`, `:`, `,`, `'`, `;` and `[]` in descriptions and notes render as written.
- The audio is re-encoded to AAC (192k) to keep sync exact after the seek. The video is re-encoded with libx264.
