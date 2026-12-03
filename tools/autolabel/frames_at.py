"""Dense frame check: grab frames at given times (or a range with a step) into one labelled sheet.

Usage: .venv/Scripts/python -I tools/autolabel/frames_at.py <clip_id> <name> t1 t2 ... | a:b:step
Writes work/<clip>/dense_<name>.jpg (4 columns, 400 px wide tiles).
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FFMPEG = r"C:\Users\Scott\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin\ffmpeg.exe"


def main(clip, name, specs):
    times = []
    for s in specs:
        if ":" in s:
            a, b, st = (float(z) for z in s.split(":"))
            times += list(np.arange(a, b + 1e-6, st))
        else:
            times.append(float(s))
    mp4 = ROOT / "dataset" / "videos" / f"{clip}.mp4"
    tiles = []
    for t in times:
        out = subprocess.run([FFMPEG, "-v", "error", "-ss", f"{t:.2f}", "-i", str(mp4), "-frames:v", "1",
                              "-vf", "scale=400:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                             capture_output=True).stdout
        im = cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR) if out else None
        if im is None:
            continue
        cv2.rectangle(im, (0, 0), (90, 26), (0, 0, 0), -1)
        cv2.putText(im, f"{t:.1f}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        tiles.append(im)
    h, w = tiles[0].shape[:2]
    tiles = [cv2.resize(i, (w, h)) for i in tiles]
    while len(tiles) % 4:
        tiles.append(np.zeros((h, w, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    p = ROOT / "work" / clip / f"dense_{name}.jpg"
    cv2.imwrite(str(p), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(p)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
