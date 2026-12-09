"""Stage A: decide, per grid window, none / sing / speech; then build segments with confidences."""
import numpy as np

from .features import HOP20

LABELS = ["none", "sing", "speech"]


def window_probs(F, cfg):
    """-> (n, 3) probabilities for none/sing/speech. With a `router` config, windows it routes off are none."""
    P = _window_probs(F, cfg)
    if cfg.get("router"):
        from .router import route
        P = P.copy()
        P[~route(F, cfg["router"], cfg["grid_s"])] = [1.0, 0.0, 0.0]
    return P


def _window_probs(F, cfg):
    c = cfg["when"]
    comb = c.get("combiner")
    if comb:
        X = np.stack([F[n] for n in comb["features"]], 1)
        X = (X - np.array(comb["mean"])) / np.array(comb["scale"])
        z = X @ np.array(comb["coef"]).T + np.array(comb["intercept"])
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        order = [comb["classes"].index(l) for l in LABELS]
        return p[:, order]
    h = c["heuristic"]
    act = F["gate"] >= h["min_gate"]
    sing_p, speech_p = F["ast_stem_sing"], F["ast_stem_speech"]
    harm = F.get("ast_stem_harmonica", np.zeros_like(sing_p))
    # talking between songs happens over quiet/absent accompaniment; shouted verses do not
    quiet_band = (F["acc_rel_db"] <= h["speech_max_acc_rel_db"]) | (F["ast_mix_music"] <= h["speech_max_music"])
    speech = act & quiet_band & (speech_p >= h["speech_min"]) & (speech_p > h["speech_over_sing"] * sing_p)
    instrument = harm > np.maximum(h["harmonica_over_sing"] * sing_p, 0.3)
    sing = act & ~speech & ~instrument & (F["pitched"] >= h["min_pitched"])
    # soft scores for confidence: pitched-ness and AST evidence
    ps = np.where(sing, np.clip(0.45 + 0.35 * F["pitched"] + 0.3 * sing_p, 0, 0.99), 0.05)
    pp = np.where(speech, np.clip(0.4 + 0.5 * speech_p, 0, 0.99), 0.02)
    pn = np.clip(1 - ps - pp, 0.01, 1)
    p = np.stack([pn, ps, pp], 1)
    return p / p.sum(1, keepdims=True)


def _majority(lab, k):
    if k <= 1:
        return lab
    out = lab.copy()
    r = k // 2
    for i in range(len(lab)):
        w = lab[max(0, i - r):i + r + 1]
        out[i] = np.bincount(w, minlength=3).argmax()
    return out


def decide(P, cfg):
    c = cfg["when"]
    if c.get("combiner"):
        # hysteresis on P(sing); speech where it is the argmax
        lab = np.zeros(len(P), int)
        on = False
        for i, p in enumerate(P[:, 1]):
            on = p >= c["on_threshold"] or (on and p >= c["off_threshold"])
            lab[i] = 1 if on else (2 if P[i].argmax() == 2 else 0)
    else:
        lab = P.argmax(1)
    return _majority(lab, int(round(c["label_smooth_s"] / cfg["grid_s"])) | 1)


def _runs(mask):
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            yield i, j
            i = j
        else:
            i += 1


def _snap(x, edges, d):
    if len(edges) == 0:
        return x
    k = np.argmin(np.abs(edges - x))
    return float(edges[k]) if abs(edges[k] - x) <= d else x


def segments(F, P, lab, cfg):
    """Runs of each label -> merged, min-length, edge-snapped segments with mean confidence."""
    c, g = cfg["when"], cfg["grid_s"]
    dur = float(F["t"][-1] + g / 2)
    g20 = F["_gate20"].astype(int)
    edges = np.where(np.diff(g20) != 0)[0] * HOP20 + HOP20 + 0.02
    cal = c.get("calibration")
    out = []
    for li, name in ((1, "sing"), (2, "speech")):
        runs = [[a, b] for a, b in _runs(lab == li)]
        merged = []
        for a, b in runs:
            if merged and (a - merged[-1][1]) * g < c["merge_gap_s"]:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        for a, b in merged:
            s, e = a * g, min(b * g, dur)
            s, e = _snap(s, edges, c["boundary_snap_s"]), _snap(e, edges, c["boundary_snap_s"])
            if e - s < c["min_seg_s"]:
                continue
            conf = float(P[a:b, li].mean())
            if cal:
                conf = float(np.interp(conf, cal["x"], cal["y"]))
            out.append({"start": round(s, 2), "end": round(min(e, dur), 2), "label": name,
                        "confidence": round(conf, 3),
                        "two_voice": round(float(F["two_voice"][a:b].mean()), 2)})
    # sing and speech come from one label track so they cannot overlap except via snapping/merging
    out.sort(key=lambda x: x["start"])
    for k in range(1, len(out)):
        if out[k]["start"] < out[k - 1]["end"]:
            out[k]["start"] = out[k - 1]["end"]
    return [o for o in out if o["end"] - o["start"] >= c["min_seg_s"]]
