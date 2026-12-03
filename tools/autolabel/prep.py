"""Stage 1 of autolabel: per-clip audio/visual preprocessing.

For each completed dataset/videos/<clip_id>.mp4 (skips .part etc.):
  - ffprobe metadata            -> work/<clip>/meta.json
  - 44.1 kHz stereo wav          -> work/<clip>/mix.wav
  - Demucs htdemucs vocal stem   -> work/<clip>/vocals.wav, accomp.wav
  - vocal-activity frame curves  -> work/<clip>/curves.npz
  - shot cuts (PySceneDetect)    -> work/<clip>/shots.json
  - frame contact sheets          -> work/<clip>/sheets/*.jpg (for visual review)

Usage (from project root):
  .venv/Scripts/python -I tools/autolabel/prep.py [clip_id ...]
With no ids, processes every completed .mp4 that has no work/<clip>/done marker.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
VIDEOS = ROOT / "dataset" / "videos"
WORK = ROOT / "work"
FFBIN = Path(r"C:\Users\Scott\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin")
FFMPEG = str(FFBIN / "ffmpeg.exe")
FFPROBE = str(FFBIN / "ffprobe.exe")

HOP_S = 0.02
WIN_S = 0.04
FRAME_EVERY_S = 3.0
SHEET_COLS, SHEET_ROWS = 4, 4


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def probe(mp4):
    out = subprocess.run([FFPROBE, "-v", "error", "-print_format", "json", "-show_format",
                          "-show_streams", str(mp4)], check=True, capture_output=True, text=True).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    num, den = v.get("avg_frame_rate", "0/1").split("/")
    fps = float(num) / float(den) if float(den) else None
    return {"duration_s": round(float(info["format"]["duration"]), 2),
            "fps": round(fps, 3) if fps else None,
            "width": int(v["width"]), "height": int(v["height"])}


def separate(mix_wav, out_dir):
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    model = get_model("htdemucs")
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    wav, sr = sf.read(str(mix_wav), dtype="float32", always_2d=True)
    assert sr == model.samplerate
    x = torch.from_numpy(wav.T.copy())
    ref = x.mean(0)
    x = (x - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        src = apply_model(model, x[None].to(dev), device=dev, shifts=1, split=True, overlap=0.25)[0]
    src = src * (ref.std() + 1e-8) + ref.mean()
    vi = model.sources.index("vocals")
    voc = src[vi].cpu().numpy().T
    acc = (src.sum(0) - src[vi]).cpu().numpy().T
    sf.write(str(out_dir / "vocals.wav"), voc, sr)
    sf.write(str(out_dir / "accomp.wav"), acc, sr)
    return voc, acc, sr


def rms_db(x, sr):
    mono = x.mean(1) if x.ndim == 2 else x
    hop, win = int(HOP_S * sr), int(WIN_S * sr)
    n = 1 + max(0, (len(mono) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = mono[idx]
    return 10 * np.log10((fr ** 2).mean(1) + 1e-10)


def spectral_flatness_voc(x, sr):
    """Fraction of vocal-stem energy in 150-4000 Hz band, per hop (helps reject bleed of cymbals/noise)."""
    mono = x.mean(1) if x.ndim == 2 else x
    hop, win = int(HOP_S * sr), 2048
    n = 1 + max(0, (len(mono) - win) // hop)
    out = np.zeros(n, dtype=np.float32)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    band = (freqs > 150) & (freqs < 4000)
    w = np.hanning(win).astype(np.float32)
    for start in range(0, n, 4096):
        stop = min(n, start + 4096)
        idx = np.arange(win)[None, :] + hop * np.arange(start, stop)[:, None]
        spec = np.abs(np.fft.rfft(mono[idx] * w, axis=1)) ** 2
        out[start:stop] = spec[:, band].sum(1) / (spec.sum(1) + 1e-12)
    return out


def shots(mp4, duration):
    from scenedetect import ContentDetector, detect
    scenes = detect(str(mp4), ContentDetector(threshold=27.0, min_scene_len=8))
    cuts = sorted({round(s[0].get_seconds(), 1) for s in scenes} - {0.0})
    cuts = [c for c in cuts if 0 < c < duration]
    bounds = [0.0] + cuts + [duration]
    return [{"start": a, "end": b} for a, b in zip(bounds, bounds[1:]) if b > a]


def sheets(mp4, out_dir, duration):
    import cv2
    fdir = out_dir / "frames"
    fdir.mkdir(exist_ok=True)
    run([FFMPEG, "-y", "-i", str(mp4), "-vf", f"fps=1/{FRAME_EVERY_S},scale=400:-2",
         "-q:v", "4", str(fdir / "f_%04d.jpg")])
    frames = sorted(fdir.glob("f_*.jpg"))
    sdir = out_dir / "sheets"
    sdir.mkdir(exist_ok=True)
    per = SHEET_COLS * SHEET_ROWS
    for si in range(0, len(frames), per):
        imgs = []
        for k, f in enumerate(frames[si:si + per]):
            im = cv2.imread(str(f))
            t = (si + k) * FRAME_EVERY_S + FRAME_EVERY_S / 2  # fps filter samples mid-interval
            cv2.rectangle(im, (0, 0), (90, 26), (0, 0, 0), -1)
            cv2.putText(im, f"{t:.1f}", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            imgs.append(im)
        h, w = imgs[0].shape[:2]
        while len(imgs) < per:
            imgs.append(np.zeros((h, w, 3), np.uint8))
        imgs = [cv2.resize(i, (w, h)) for i in imgs]
        rows = [np.hstack(imgs[r * SHEET_COLS:(r + 1) * SHEET_COLS]) for r in range(SHEET_ROWS)]
        cv2.imwrite(str(sdir / f"sheet_{si // per:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def process(clip_id):
    mp4 = VIDEOS / f"{clip_id}.mp4"
    out = WORK / clip_id
    out.mkdir(parents=True, exist_ok=True)
    meta = probe(mp4)
    (out / "meta.json").write_text(json.dumps(meta))
    mix = out / "mix.wav"
    run([FFMPEG, "-y", "-i", str(mp4), "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(mix)])
    print(clip_id, "separating", flush=True)
    voc, acc, sr = separate(mix, out)
    np.savez_compressed(out / "curves.npz", hop_s=HOP_S, voc_db=rms_db(voc, sr), acc_db=rms_db(acc, sr),
                        voc_band=spectral_flatness_voc(voc, sr))
    print(clip_id, "shots", flush=True)
    (out / "shots.json").write_text(json.dumps(shots(mp4, meta["duration_s"])))
    print(clip_id, "sheets", flush=True)
    sheets(mp4, out, meta["duration_s"])
    (out / "done").write_text("ok")
    print(clip_id, "done", flush=True)


def main(ids):
    if not ids:
        ids = sorted(p.stem for p in VIDEOS.glob("*.mp4") if p.name.endswith(".mp4")
                     and not (WORK / p.stem / "done").exists())
    for cid in ids:
        try:
            process(cid)
        except Exception as e:  # keep going with other clips
            print(cid, "FAILED", repr(e), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
