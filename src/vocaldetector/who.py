"""Stage B: WHO is singing. Face tracks (video.py) + audio features (features.py) + WHEN sing segments
-> performers (face-identity clusters) and per-person sing segments with role, on_screen and bbox.

1. Per track, per 0.1 s grid window: mouth-open level, mouth motion, correlation of mouth opening with the
   vocal-stem loudness, face size, mouth relative to the other visible faces -> linear "is singing" score.
2. Tracks are clustered across shots into persons by ArcFace similarity (average linkage, cosine).
3. Within each chain of sing segments (one song or so), Viterbi over {persons, unknown} picks the lead singer
   per window; staying is free, switching costs `switch_penalty`. Off-screen persons get a flat emission,
   so the last confident singer is carried through cutaways.
4. Where the two-voice score is high, the best other visible person with a high score is added as harmony.
"""
import numpy as np

FEATS = ["mouth", "mouth_std", "corr", "size", "mouth_rel", "nvis_inv"]


def _roll(a, w):
    """Centred moving sum over 2*w+1 windows along axis 1 (nan treated as 0)."""
    a = np.nan_to_num(a)
    c = np.cumsum(np.pad(a, ((0, 0), (w + 1, w))), 1)
    return c[:, 2 * w + 1:] - c[:, :-2 * w - 1]


def track_grid(V, t_grid, g):
    """Dense (K tracks x N windows) arrays: mouth (nan if absent), box, and per-track mean embeddings."""
    keep = V["track"] >= 0
    tr, t = V["track"][keep], V["t"][keep]
    K, N = (int(tr.max()) + 1 if len(tr) else 0), len(t_grid)
    i = np.clip(np.floor(t / g).astype(int), 0, N - 1)
    mouth = np.full((K, N), np.nan, np.float32)
    box = np.full((K, N, 4), np.nan, np.float32)
    mouth[tr, i] = V["mouth"][keep]
    box[tr, i] = V["box"][keep]
    emb = np.zeros((K, V["emb"].shape[1]), np.float32)
    np.add.at(emb, tr, V["emb"][keep].astype(np.float32))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
    # fill single-window holes (10 fps detections vs 0.1 s grid jitter)
    for arr in (mouth,):
        hole = np.isnan(arr[:, 1:-1]) & ~np.isnan(arr[:, :-2]) & ~np.isnan(arr[:, 2:])
        arr[:, 1:-1][hole] = ((arr[:, :-2] + arr[:, 2:]) / 2)[hole]
    for d in range(4):
        b = box[:, :, d]
        hole = np.isnan(b[:, 1:-1]) & ~np.isnan(b[:, :-2]) & ~np.isnan(b[:, 2:])
        b[:, 1:-1][hole] = b[:, :-2][hole]
    return mouth, box, emb


def track_features(mouth, box, voc_db, cfg):
    """-> dict of (K, N) feature arrays (nan where the track is absent)."""
    pres = ~np.isnan(mouth)
    m0 = np.where(pres, mouth, 0.0)
    ws = max(1, int(round(cfg["motion_win_s"] / cfg["grid_s"])))
    wc = max(1, int(round(cfg["corr_win_s"] / cfg["grid_s"])))
    n = _roll(pres.astype(float), ws)
    s1, s2 = _roll(m0, ws), _roll(m0 ** 2, ws)
    mstd = np.sqrt(np.clip(s2 / np.maximum(n, 1) - (s1 / np.maximum(n, 1)) ** 2, 0, None))
    y = np.broadcast_to(np.nan_to_num(voc_db, nan=-80.0), mouth.shape)
    y0 = np.where(pres, y, 0.0)
    nc = _roll(pres.astype(float), wc)
    sx, sy = _roll(m0, wc), _roll(y0, wc)
    sxx, syy, sxy = _roll(m0 ** 2, wc), _roll(y0 ** 2, wc), _roll(m0 * y0, wc)
    nn = np.maximum(nc, 1)
    cov = sxy / nn - sx * sy / nn ** 2
    vx, vy = sxx / nn - (sx / nn) ** 2, syy / nn - (sy / nn) ** 2
    corr = np.where(nc >= 5, cov / np.sqrt(np.clip(vx * vy, 1e-12, None)), 0.0)
    size = box[:, :, 3] - box[:, :, 1]
    nvis = pres.sum(0, keepdims=True)
    mmax = np.nanmax(np.where(pres, mouth, -np.inf), 0, keepdims=True)
    F = {"mouth": mouth, "mouth_std": mstd, "corr": np.clip(corr, -1, 1), "size": size,
         "mouth_rel": mouth / np.maximum(mmax, 1e-3), "nvis_inv": np.broadcast_to(1.0 / np.maximum(nvis, 1), mouth.shape)}
    return {k: np.where(pres, v, np.nan) for k, v in F.items()}


def singing_score(TF, sc):
    """Linear score over FEATS with standardisation (same layout as the WHEN combiner) -> probability."""
    X = np.stack([np.nan_to_num(TF[k]) for k in sc["features"]], -1)
    z = ((X - np.array(sc["mean"])) / np.array(sc["scale"])) @ np.array(sc["coef"]) + sc["intercept"]
    p = 1 / (1 + np.exp(-z))
    return np.where(np.isnan(TF["mouth"]), np.nan, p)


def cluster_tracks(emb, n_obs, cfg):
    """Track embeddings -> person index per track (-1 for tracks too short to identify)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    ok = n_obs >= cfg["cluster_min_obs"]
    lab = np.full(len(emb), -1)
    idx = np.where(ok)[0]
    if len(idx) == 1:
        lab[idx] = 0
    elif len(idx) > 1:
        Z = linkage(emb[idx], "average", metric="cosine")
        lab[idx] = fcluster(Z, cfg["cluster_dist"], "distance") - 1
    return lab


def person_grid(score, mouth, box, lab):
    """Collapse tracks into persons: per (person, window) max score, visibility and the box of that track."""
    P = int(lab.max()) + 1 if (lab >= 0).any() else 0
    N = score.shape[1]
    ps = np.full((P, N), np.nan)
    pb = np.full((P, N, 4), np.nan)
    for k in np.where(lab >= 0)[0]:
        c = lab[k]
        s = score[k]
        better = ~np.isnan(s) & ~(s <= ps[c])
        ps[c][better] = s[better]
        pb[c][better] = box[k][better]
    return ps, pb


def viterbi(em, penalty):
    """em: (S, T) log emissions -> best state path with a constant switch cost."""
    S, T = em.shape
    dp = em[:, 0].copy()
    back = np.zeros((S, T), int)
    for t in range(1, T):
        best = dp.argmax()
        stay, switch = dp, dp[best] - penalty
        back[:, t] = np.where(stay >= switch, np.arange(S), best)
        dp = np.maximum(stay, switch) + em[:, t]
    path = np.zeros(T, int)
    path[-1] = dp.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    return path


def _chains(segs, gap):
    chains = []
    for s in segs:
        if chains and s["start"] - chains[-1][-1]["end"] <= gap:
            chains[-1].append(s)
        else:
            chains.append([s])
    return chains


def singer_prior(ps, sing_segs, cfg):
    """Per person: how much confident on-screen singing they show across the clip's sing windows, scaled so
    the clip's main singer is 1. Lets an off-screen window go to a known singer instead of `unknown`."""
    g = cfg["grid_s"]
    P, N = ps.shape
    m = np.zeros(N, bool)
    for s in sing_segs:
        m[int(s["start"] / g):int(np.ceil(s["end"] / g))] = True
    w = np.nansum(np.where(ps[:, m] >= cfg["lead_min"], ps[:, m], 0.0), 1) if P else np.zeros(0)
    return w / w.max() if P and w.max() > 0 else np.zeros(P)


def attribute(ps, two_voice, sing_segs, cfg):
    """-> lead[N] (person index, -1 unknown, -2 no singing) and harm[N] (person index or -1)."""
    g = cfg["grid_s"]
    P, N = ps.shape
    lead = np.full(N, -2)
    harm = np.full(N, -1)
    eps = 1e-3
    prior = singer_prior(ps, sing_segs, cfg)
    off_em = np.log(cfg["offscreen_p"]) + cfg.get("prior_weight", 0.0) * np.log(np.clip(prior, eps, 1))
    for chain in _chains(sing_segs, cfg["chain_gap_s"]):
        idx = np.concatenate([np.arange(int(s["start"] / g), min(N, int(np.ceil(s["end"] / g)))) for s in chain])
        if not len(idx):
            continue
        sub = ps[:, idx]
        vis = ~np.isnan(sub)
        em_p = np.where(vis, np.log(np.clip(sub, eps, 1)), off_em[:, None])
        em_u = np.full((1, len(idx)), np.log(cfg["unknown_p"]))
        path = viterbi(np.vstack([em_p, em_u]), cfg["switch_penalty"]) if P else np.full(len(idx), 0)
        who = np.where(path >= P, -1, path)
        # a person who is never confidently seen singing (in this chain, or anywhere in the clip) is not a
        # credible lead
        for c in np.unique(who[who >= 0]):
            m = who == c
            if not np.any(vis[c, m] & (sub[c, m] >= cfg["lead_min"])) and prior[c] < cfg.get("prior_min", 2.0):
                who[m] = -1
        lead[idx] = who
        for j, i in enumerate(idx):
            if two_voice[i] < cfg["two_voice_min"] or P < 2:
                continue
            cand = np.where(vis[:, j], sub[:, j], -1.0)
            if who[j] >= 0:
                cand[who[j]] = -1.0
            c = int(cand.argmax())
            if cand[c] >= cfg["harmony_min"]:
                harm[i] = c
    return lead, harm


def _runs(x):
    i, n = 0, len(x)
    while i < n:
        j = i
        while j < n and x[j] == x[i]:
            j += 1
        yield i, j, x[i]
        i = j


def _stage(cx):
    return "left" if cx < 0.4 else "right" if cx > 0.6 else "center"


def build(F, V, sing_segs, cfg):
    """Everything in stage B. Returns (performers, segments) in schema form (segments sorted by start)."""
    c = dict(cfg["who"], grid_s=cfg["grid_s"])
    g = c["grid_s"]
    t = F["t"]
    mouth, box, emb = track_grid(V, t, g)
    if not len(mouth):
        return [], [_seg(s["start"], s["end"], "unknown", "unknown", "unknown", s["confidence"] * 0.5, None, s)
                    for s in sing_segs]
    TF = track_features(mouth, box, F["voc_rel_db"], c)
    score = singing_score(TF, c["score"])
    lab = cluster_tracks(emb, (~np.isnan(mouth)).sum(1), c)
    ps, pb = person_grid(score, mouth, box, lab)
    lead, harm = attribute(ps, F["two_voice"], sing_segs, c)

    # performers = persons who sing somewhere, numbered by sung time
    sung = {}
    for p in list(lead[lead >= 0]) + list(harm[harm >= 0]):
        sung[p] = sung.get(p, 0) + 1
    order = sorted(sung, key=lambda p: -sung[p])
    pid = {p: f"p{n + 1}" for n, p in enumerate(order)}
    performers = []
    nvis = (~np.isnan(ps)).sum(0)
    for p in order:
        vis = ~np.isnan(ps[p])
        cx = (pb[p, :, 0] + pb[p, :, 2]) / 2
        wide = vis & (nvis >= 3)
        x = float(np.nanmedian(cx[wide] if wide.sum() >= 5 else cx[vis]))
        k = int(np.nanargmax(np.where(vis, pb[p, :, 3] - pb[p, :, 1], -1)))  # biggest view = best thumbnail
        b = pb[p, k]
        performers.append({"id": pid[p], "desc": f"face cluster, stage {_stage(x)}, on screen {vis.sum() * g:.0f} s, "
                                                  f"sings {sung[p] * g:.0f} s",
                           "stage_position": _stage(x), "is_vocalist": True,
                           "bbox": {"t": round(float(t[k]), 2),
                                    "xywh": [round(float(b[0]), 3), round(float(b[1]), 3),
                                             round(float(b[2] - b[0]), 3), round(float(b[3] - b[1]), 3)]}})

    segs = []
    for s in sing_segs:
        a, b_ = int(s["start"] / g), min(len(t), int(np.ceil(s["end"] / g)))
        for track_arr, role in ((lead, "lead"), (harm, "harmony")):
            for i, j, p in _runs(track_arr[a:b_]):
                if (role == "harmony" and p < 0) or p == -2:
                    continue
                st, en = max(s["start"], (a + i) * g), min(s["end"], (a + j) * g)
                if p < 0:
                    segs.append(_seg(st, en, "unknown", role, "unknown", s["confidence"] * 0.5, None, s))
                    continue
                vis = ~np.isnan(ps[p, a + i:a + j])
                share = vis.mean()
                on = "true" if share >= 0.9 else "false" if share <= 0.1 else "partial"
                conf = s["confidence"] * float(np.nanmean(ps[p, a + i:a + j])) if vis.any() else s["confidence"] * c["offscreen_p"]
                bb = np.nanmedian(pb[p, a + i:a + j][vis], 0) if vis.any() else None
                segs.append(_seg(st, en, pid[p], role, on, conf, bb, s))
    return performers, _tidy(segs, c)


def _seg(st, en, person, role, on, conf, bb, src):
    d = {"start": round(float(st), 2), "end": round(float(en), 2), "person": person, "label": "sing", "role": role,
         "on_screen": on, "confidence": round(float(np.clip(conf, 0, 1)), 3),
         "evidence": "audio" if person == "unknown" else "audio+visual",
         "two_voice": src.get("two_voice")}
    if bb is not None:
        d["bbox"] = [round(float(bb[0]), 3), round(float(bb[1]), 3), round(float(bb[2] - bb[0]), 3),
                     round(float(bb[3] - bb[1]), 3)]
    return d


def _tidy(segs, c):
    """Schema rules per (person, role): merge gaps < merge_gap_s, drop < min_seg_s."""
    out = []
    keyf = lambda s: (s["person"], s["role"])
    for key in sorted({keyf(s) for s in segs}):
        cur = None
        for s in sorted((s for s in segs if keyf(s) == key), key=lambda s: s["start"]):
            if cur and s["start"] - cur["end"] < c["merge_gap_s"]:
                w1, w2 = cur["end"] - cur["start"], s["end"] - s["start"]
                cur["confidence"] = round((cur["confidence"] * w1 + s["confidence"] * w2) / (w1 + w2), 3)
                cur["end"] = s["end"]
                if cur["on_screen"] != s["on_screen"]:
                    cur["on_screen"] = "partial"
            else:
                if cur:
                    out.append(cur)
                cur = dict(s)
        if cur:
            out.append(cur)
    # one person never holds lead and harmony at the same time: lead wins
    leads = [s for s in out if s["role"] == "lead"]
    res = []
    for s in out:
        if s["role"] == "harmony" and any(l["person"] == s["person"] and l["start"] < s["end"] and s["start"] < l["end"]
                                          for l in leads):
            continue
        res.append(s)
    return sorted([s for s in res if s["end"] - s["start"] >= c["min_seg_s"]], key=lambda s: (s["start"], s["role"]))
