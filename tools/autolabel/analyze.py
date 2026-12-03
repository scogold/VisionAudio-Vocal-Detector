"""Stage 2b: per-candidate voicing + two-voice (harmony) analysis on the Demucs vocal stem.

Adapted from the review team's work/review/harmony_poly2.py + poly_stats.py (two harmonic-series
explanation of spectral peaks) and t_pitch.py (autocorrelation voicing).

Writes work/<clip>/analysis.npz (frame-level H track) and work/<clip>/analysis.json:
  candidates[i]: {start, end, voiced, flat, H}
     voiced = share of 10 ms frames with autocorr peak > 0.5 (real singing ~0.63-0.92, noise 0.02-0.20)
     flat   = share of pitch steps < 0.03 semitone (very steady tones: harmonica / sustained instrument)
     H      = share of analysed frames with a credible 2nd harmonic series (solo 0-0.2, harmony 0.4-0.8)
  harmony_regions: runs where 1 s-window H (3-window median) >= H_THR, within vocal candidates.
Prints a compact report.

Usage: .venv/Scripts/python -I tools/autolabel/analyze.py <clip_id> [...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, resample_poly, stft

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work"
H_THR = 0.3
CANDS = 90 * 2 ** (np.arange(0, np.log2(700 / 90) * 48) / 48)
FMAX = 2000


def load_mono(clip):
    x, sr = sf.read(str(WORK / clip / "vocals.wav"), dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    return x, sr


def voicing(x, sr, segs):
    y = resample_poly(x, 1, 4)
    fs = sr // 4
    win, hop = int(0.04 * fs), int(0.01 * fs)
    lo, hi = int(fs / 1000), int(fs / 80)
    w = np.hanning(win)
    out = []
    for s in segs:
        seg = y[int(s["start"] * fs):int(s["end"] * fs)]
        n = max(0, (len(seg) - win) // hop)
        if n < 3:
            out.append((0.0, 0.0))
            continue
        idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
        fr = seg[idx] * w
        rms = np.sqrt((fr ** 2).mean(1))
        spec = np.fft.rfft(fr, 2 * win, axis=1)
        ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :win]
        ac = ac / (ac[:, :1] + 1e-12)
        k = lo + np.argmax(ac[:, lo:hi], axis=1)
        pk = ac[np.arange(n), k]
        f0 = np.where((pk > 0.5) & (rms > 1e-3), fs / k, np.nan)
        v = ~np.isnan(f0)
        st = 12 * np.log2(f0 / 100)
        d = np.abs(np.diff(st))
        d = d[~np.isnan(d)]
        small = d[d < 1.0]
        out.append((float(v.mean()), float(np.mean(small < 0.03)) if len(small) else 0.0))
    return out


def explain(pf, pe, used):
    best = (0, None, None)
    for c in CANDS:
        h = pf / c
        hr = np.round(h)
        ok = (hr >= 1) & (hr <= 12) & (np.abs(h - hr) < 0.03) & ~used
        hs = set(hr[ok].astype(int))
        if not (1 in hs or (2 in hs and 3 in hs)):
            continue
        nh = int(FMAX // c)
        if len([k for k in hs if k <= nh]) / max(nh, 1) < 0.4:
            continue
        e = pe[ok].sum()
        if e > best[0]:
            best = (e, c, ok)
    return best


def poly(x, sr, segs):
    y = resample_poly(x, 160, int(sr / 100))
    fs = 16000
    f, t, Z = stft(y, fs, nperseg=4096, noverlap=4096 - 800, boundary=None)
    P = np.abs(Z) ** 2
    db = 10 * np.log10(P.sum(0) + 1e-12)
    active = db > np.percentile(db, 95) - 22
    inseg = np.zeros(len(t), bool)
    for s in segs:
        inseg |= (t >= s["start"]) & (t < s["end"])
    res = np.full(len(t), np.nan)
    f1s = np.full(len(t), np.nan)
    f2s = np.full(len(t), np.nan)
    sel = (f > 90) & (f < FMAX)
    for T in np.where(active & inseg)[0]:
        spec = 10 * np.log10(P[:, T] + 1e-12)
        pk, _ = find_peaks(spec * sel - 1e3 * (~sel), prominence=6, height=spec[sel].max() - 35)
        if len(pk) < 2:
            continue
        pf, pe = f[pk], P[pk, T]
        tot = pe.sum()
        e1, c1, ok1 = explain(pf, pe, np.zeros(len(pk), bool))
        if c1 is None:
            continue
        f1s[T] = c1
        e2, c2, _ = explain(pf, pe, ok1)
        if c2 is not None and abs(1200 * np.log2(c2 / c1)) > 80:
            res[T], f2s[T] = e2 / tot, c2
        else:
            res[T] = 0.0
    iv = np.abs(1200 * np.log2(np.where(np.isnan(f2s), 1, f2s) / np.where(np.isnan(f1s), 1, f1s)))
    good = (res > 0.15) & (iv > 250) & (np.abs(iv - 1200) > 60) & (np.abs(iv - 1902) > 60) & (iv < 2000)
    return t, res, good


def hstat(t, res, good, a, b):
    m = (t >= a) & (t < b) & ~np.isnan(res)
    return (float(good[m].mean()), int(m.sum())) if m.sum() >= 4 else (None, int(m.sum()))


def analyze(clip):
    cand = json.loads((WORK / clip / "candidates.json").read_text())["segments"]
    x, sr = load_mono(clip)
    vo = voicing(x, sr, cand)
    t, res, good = poly(x, sr, cand)
    np.savez_compressed(WORK / clip / "analysis.npz", t=t, res=res, good=good)
    rows = []
    for s, (v, fl) in zip(cand, vo):
        h, n = hstat(t, res, good, s["start"], s["end"])
        rows.append({**s, "voiced": round(v, 2), "flat": round(fl, 2), "H": None if h is None else round(h, 2)})
    # harmony regions: 1 s windows
    dur = float(t[-1])
    win = np.arange(0, dur, 1.0)
    hw = np.array([(hstat(t, res, good, a, a + 1)[0] or 0.0) for a in win])
    hs = median_filter(hw, 3)
    incand = np.array([any(c["start"] <= a + 0.5 < c["end"] for c in cand) for a in win])
    on = (hs >= H_THR) & incand
    regs = []
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and (on[j] or (j + 1 < len(on) and on[j + 1])):
                j += 1
            if j - i >= 2:
                regs.append({"start": float(win[i]), "end": float(min(win[j - 1] + 1, dur)),
                             "H": round(float(hw[i:j].mean()), 2)})
            i = j
        else:
            i += 1
    (WORK / clip / "analysis.json").write_text(json.dumps({"candidates": rows, "harmony_regions": regs,
                                                          "H_thr": H_THR}, indent=1))
    print(f"== {clip}")
    print("  ".join(f"{r['start']}-{r['end']}[v{r['voiced']:.2f} f{r['flat']:.2f} H{r['H'] if r['H'] is not None else '-'} a{r['acc_rel_db']:.0f}]" for r in rows))
    print("harmony:", " ".join(f"{g['start']:.0f}-{g['end']:.0f}({g['H']})" for g in regs))


if __name__ == "__main__":
    for c in sys.argv[1:]:
        analyze(c)
