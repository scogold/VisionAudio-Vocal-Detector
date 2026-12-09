"""Per-window audio features on a fixed grid (default 0.1 s), shared by inference and tuning.

Ported from tools/autolabel/{prep,segment,analyze}.py (loudness gate, band ratio, two-voice H score)
plus CREPE periodicity/pitch stability and AST sound-type probabilities.
"""
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks, resample_poly, stft

from .models import SING_GROUP, SPEECH_GROUP
from .timing import Timer

HOP20 = 0.02


def _frames(mono, sr, hop_s, win_s):
    hop, win = int(hop_s * sr), int(win_s * sr)
    n = 1 + max(0, (len(mono) - win) // hop)
    return mono[np.arange(win)[None, :] + hop * np.arange(n)[:, None]]


def rms_db(mono, sr):
    fr = _frames(mono, sr, HOP20, 0.04)
    return 10 * np.log10((fr ** 2).mean(1) + 1e-10)


def band_ratio(mono, sr):
    """Share of energy in 150-4000 Hz per 20 ms hop (rejects cymbal/noise bleed)."""
    hop, win = int(HOP20 * sr), 2048
    n = 1 + max(0, (len(mono) - win) // hop)
    out = np.zeros(n, np.float32)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    band = (freqs > 150) & (freqs < 4000)
    w = np.hanning(win).astype(np.float32)
    for s in range(0, n, 4096):
        e = min(n, s + 4096)
        spec = np.abs(np.fft.rfft(mono[np.arange(win)[None, :] + hop * np.arange(s, e)[:, None]] * w, axis=1)) ** 2
        out[s:e] = spec[:, band].sum(1) / (spec.sum(1) + 1e-12)
    return out


def gate(voc_db, band, p):
    """Hysteresis loudness gate on the vocal stem (20 ms resolution). Returns bool array and ref dB."""
    k = max(1, int(p["median_smooth_s"] / HOP20)) | 1
    v = median_filter(voc_db, size=k)
    band = np.pad(median_filter(band[:len(v)], size=15), (0, max(0, len(v) - len(band))), mode="edge")
    ref = np.percentile(v, p["ref_percentile"])
    on = max(ref - p["on_db_below_ref"], p["abs_floor_dbfs"])
    off = max(ref - p["off_db_below_ref"], p["abs_floor_dbfs"] - 4)
    act = np.zeros(len(v), bool)
    st = False
    for i, x in enumerate(v):
        st = (x > on and band[i] > p["min_band_ratio"]) or (st and x > off)
        act[i] = st
    for i in range(len(v) - 2, -1, -1):
        if act[i + 1] and not act[i] and v[i] > off:
            act[i] = True
    return act, v - ref


# ---- two-voice (harmony) score, ported from tools/autolabel/analyze.py ----
_CANDS = 90 * 2 ** (np.arange(0, np.log2(700 / 90) * 48) / 48)
_FMAX = 2000


def _explain(pf, pe, used):
    best = (0, None, None)
    for c in _CANDS:
        h = pf / c
        hr = np.round(h)
        ok = (hr >= 1) & (hr <= 12) & (np.abs(h - hr) < 0.03) & ~used
        hs = set(hr[ok].astype(int))
        if not (1 in hs or (2 in hs and 3 in hs)):
            continue
        nh = int(_FMAX // c)
        if len([k for k in hs if k <= nh]) / max(nh, 1) < 0.4:
            continue
        e = pe[ok].sum()
        if e > best[0]:
            best = (e, c, ok)
    return best


def two_voice(mono, sr, active_fn):
    """-> (t, good) where good marks STFT frames with a credible second harmonic series."""
    y = resample_poly(mono, 160, sr // 100)
    f, t, Z = stft(y, 16000, nperseg=4096, noverlap=4096 - 800, boundary=None)
    P = np.abs(Z) ** 2
    db = 10 * np.log10(P.sum(0) + 1e-12)
    loud = db > np.percentile(db, 95) - 22
    res = np.full(len(t), np.nan)
    f1s, f2s = np.full(len(t), np.nan), np.full(len(t), np.nan)
    sel = (f > 90) & (f < _FMAX)
    for T in np.where(loud & active_fn(t))[0]:
        spec = 10 * np.log10(P[:, T] + 1e-12)
        pk, _ = find_peaks(spec * sel - 1e3 * (~sel), prominence=6, height=spec[sel].max() - 35)
        if len(pk) < 2:
            continue
        pf, pe = f[pk], P[pk, T]
        e1, c1, ok1 = _explain(pf, pe, np.zeros(len(pk), bool))
        if c1 is None:
            continue
        f1s[T] = c1
        e2, c2, _ = _explain(pf, pe, ok1)
        if c2 is not None and abs(1200 * np.log2(c2 / c1)) > 80:
            res[T], f2s[T] = e2 / pe.sum(), c2
        else:
            res[T] = 0.0
    iv = np.abs(1200 * np.log2(np.where(np.isnan(f2s), 1, f2s) / np.where(np.isnan(f1s), 1, f1s)))
    good = (res > 0.15) & (iv > 250) & (np.abs(iv - 1200) > 60) & (np.abs(iv - 1902) > 60) & (iv < 2000)
    return t, np.where(np.isnan(res), np.nan, good.astype(float))


def _to_grid(t_src, values, t_grid, ctx_s):
    """Mean of `values` (nan ignored) in a ±ctx_s window around each grid time."""
    out = np.zeros((len(t_grid),) + values.shape[1:], np.float32)
    lo = np.searchsorted(t_src, t_grid - ctx_s)
    hi = np.searchsorted(t_src, t_grid + ctx_s)
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b > a:
            out[i] = np.nan_to_num(np.nanmean(values[a:b], axis=0)) if np.any(~np.isnan(values[a:b])) else 0
    return out


def extract(mix, voc, acc, sr, models, cfg, timer=None, defer_two_voice=False):
    """All per-window features. Returns dict of arrays (length = n grid windows) + metadata.
    With defer_two_voice: returns (F, job); job() -> the two_voice grid feature (F has zeros until then)."""
    T = timer or Timer()
    g = cfg["grid_s"]
    vm, am, mm = voc.mean(1), acc.mean(1), mix.mean(1)
    dur = len(mm) / sr
    t = np.arange(0, dur, g) + g / 2
    # 20 ms curves
    with T("gate"):
        vdb, adb = rms_db(vm, sr), rms_db(am, sr)
        act, vrel = gate(vdb, band_ratio(vm, sr), cfg["when"]["gate"])
    t20 = np.arange(len(vdb)) * HOP20 + 0.02
    F = {"t": t,
         "gate": _to_grid(t20, act.astype(float), t, g / 2),
         "voc_rel_db": _to_grid(t20, vrel, t, g / 2),
         "acc_rel_db": _to_grid(t20, adb - np.percentile(adb, 75), t, g / 2)}
    # CREPE
    with T("crepe"):
        f0, per = models.pitch(vm, sr)
    tc = np.arange(len(per)) * cfg["crepe"]["hop_s"]
    thr = cfg["when"]["heuristic"]["pitched_periodicity"]
    rms_c = np.interp(tc, t20, vdb)
    pitched = ((per > thr) & (rms_c > np.percentile(vdb, 99.5) - 40)).astype(float)
    F["periodicity"] = _to_grid(tc, per, t, 0.25)
    F["pitched"] = _to_grid(tc, pitched, t, 0.25)
    cents = np.where(pitched > 0, 1200 * np.log2(np.maximum(f0, 1) / 100), np.nan)
    dc = np.abs(np.diff(cents, prepend=np.nan))
    F["pitch_jump"] = _to_grid(tc, np.where(dc < 600, dc, np.nan), t, 0.25)   # small = stable/sustained
    # AST on stem and mix
    with T("ast_stem"):
        ta, ps = models.tagger(vm, sr)
    with T("ast_mix"):
        _, pm = models.tagger(mm, sr)
    names = models.tagger.names
    for src, P in (("stem", ps), ("mix", pm)):
        G = _to_grid(ta, P, t, cfg["ast"]["hop_s"])
        for j, n in enumerate(names):
            F[f"ast_{src}_{n.split(',')[0].lower().replace(' ', '_')}"] = G[:, j]
        F[f"ast_{src}_sing"] = G[:, [names.index(n) for n in SING_GROUP if n in names]].max(1)
        F[f"ast_{src}_speech"] = G[:, [names.index(n) for n in SPEECH_GROUP if n in names]].max(1)
    # two-voice H (CPU only; can be deferred so it runs alongside the face models)
    act_t = lambda tt: np.interp(tt, t20, act.astype(float)) > 0.5

    def two_voice_job():
        th, good = two_voice(vm, sr, act_t)
        return _to_grid(th, good, t, 0.5)
    F["_gate20"] = act            # kept for boundary refinement, not a model feature
    if defer_two_voice:
        F["two_voice"] = np.zeros(len(t), np.float32)  # placeholder until the job runs
        return F, two_voice_job
    with T("two_voice"):
        F["two_voice"] = two_voice_job()
    return F


def feature_names(F):
    return sorted(k for k in F if not k.startswith("_") and k != "t")
