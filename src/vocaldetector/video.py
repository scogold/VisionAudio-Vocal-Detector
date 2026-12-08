"""Stage B, visual side: camera shots, sampled-frame face detection, and face tracks within a shot.

Output of `face_tracks` (also what is cached as <stem>_faces.npz):
  t[n], shot[n], track[n]  per detection: time (s), shot index, track id (-1 = dropped)
  box[n,4]                 x1, y1, x2, y2 normalised to frame size
  score[n], mouth[n]       detector score; inner-lip gap / mouth width
  emb[n,512] float16       unit ArcFace embedding
  shots[k,2]               shot start/end (s)
  frame_wh[2], fps         analysed frame size (px) and sampling rate
"""
import numpy as np


def shots(video, duration, cfg):
    """Camera cuts (PySceneDetect ContentDetector, same settings as tools/autolabel/prep.py) -> [(start, end)]."""
    from scenedetect import ContentDetector, detect
    scenes = detect(str(video), ContentDetector(threshold=cfg["shot_threshold"], min_scene_len=8))
    cuts = sorted({round(s[0].get_seconds(), 1) for s in scenes} - {0.0})
    bounds = [0.0] + [c for c in cuts if 0 < c < duration] + [duration]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]


def sample_frames(video, fps, max_h):
    """Yield (t, BGR frame) about every 1/fps s, decoding sequentially and only retrieving kept frames."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    nxt = 0.0
    try:
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t + 1e-3 < nxt:
                continue
            ok, fr = cap.retrieve()
            if not ok:
                continue
            while nxt <= t + 1e-3:  # fixed 1/fps grid, so the rate doesn't drift with the source frame rate
                nxt += 1.0 / fps
            if fr.shape[0] > max_h:
                fr = cv2.resize(fr, (int(fr.shape[1] * max_h / fr.shape[0]), max_h), interpolation=cv2.INTER_AREA)
            yield t, fr
    finally:
        cap.release()


def _iou(a, b):
    """a: (4,), b: (m, 4) -> (m,)"""
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def track(t, shot, box, emb, cfg):
    """Greedy within-shot linking: a detection joins the best live track by IoU (or by ArcFace similarity
    for fast moves); otherwise starts a new one. Tracks shorter than min_track_s get id -1."""
    n = len(t)
    tid = np.full(n, -1)
    live = {}  # id -> (last det index)
    nid = 0
    for ft in np.unique(t):
        idx = np.where(t == ft)[0]
        live = {k: j for k, j in live.items() if shot[j] == shot[idx[0]] and ft - t[j] <= cfg["track_gap_s"]}
        cands = []
        for i in idx:
            for k, j in live.items():
                iou = _iou(box[j], box[i:i + 1])[0]
                sim = float(emb[j] @ emb[i])
                # overlap alone is not enough: a missed camera cut can put a different face in the same place
                if (iou >= cfg["track_iou"] and sim >= cfg.get("track_min_cos", -1.0)) or sim >= cfg["track_cos"]:
                    cands.append((iou + sim, i, k))
        used_i, used_k = set(), set()
        for _, i, k in sorted(cands, reverse=True):
            if i in used_i or k in used_k:
                continue
            tid[i] = k
            used_i.add(i)
            used_k.add(k)
        for i in idx:
            if tid[i] < 0:
                tid[i] = nid
                nid += 1
            live[tid[i]] = i
    for k in np.unique(tid):
        m = tid == k
        if t[m].max() - t[m].min() < cfg["min_track_s"]:
            tid[m] = -1
    _, tid[tid >= 0] = np.unique(tid[tid >= 0], return_inverse=True)  # compact ids
    return tid


def face_tracks(video, duration, faces, cfg, start=None, end=None):
    """Run shots + face detection + tracking on a video -> dict of arrays (see module docstring)."""
    sh = shots(video, duration, cfg)
    starts = np.array([a for a, _ in sh])
    T, B, S, E, M = [], [], [], [], []
    wh = (0, 0)
    for ft, fr in sample_frames(video, cfg["fps"], cfg["max_height"]):
        if start is not None and ft < start:
            continue
        if end is not None and ft > end:
            break
        h, w = fr.shape[:2]
        wh = (w, h)
        for box, score, emb, mouth in faces(fr):
            if box[3] - box[1] < cfg["min_face_px"]:
                continue
            T.append(ft)
            B.append(box / np.array([w, h, w, h], np.float32))
            S.append(score)
            E.append(emb)
            M.append(mouth)
    t = np.array(T, np.float64)
    box = np.array(B, np.float32).reshape(-1, 4)
    emb = np.array(E, np.float32).reshape(-1, 512)
    shot = np.searchsorted(starts, t, side="right") - 1
    tid = track(t, shot, box, emb, cfg) if len(t) else np.zeros(0, int)
    return {"t": t, "shot": shot, "track": tid, "box": box, "score": np.array(S, np.float32),
            "mouth": np.array(M, np.float32), "emb": emb.astype(np.float16),
            "shots": np.array(sh, np.float64).reshape(-1, 2), "frame_wh": np.array(wh), "fps": cfg["fps"]}


def retrack(V, cfg):
    """Re-link cached detections with the current tracking config (no detector run) -> new V."""
    V = dict(V)
    if len(V["t"]):
        V["track"] = track(V["t"], V["shot"], V["box"], V["emb"].astype(np.float32), cfg)
    return V
