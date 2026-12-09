"""Stage B, visual side: camera shots, sampled-frame face detection, and face tracks within a shot.

Output of `face_tracks` (also what is cached as <stem>_faces.npz):
  t[n], shot[n], track[n]  per detection: time (s), shot index, track id (-1 = dropped)
  box[n,4]                 x1, y1, x2, y2 normalised to frame size
  score[n], mouth[n]       detector score; inner-lip gap / mouth width
  emb[n,512] float16       unit ArcFace embedding
  shots[k,2]               shot start/end (s)
  frame_wh[2], fps         analysed frame size (px) and sampling rate
"""
import time

import numpy as np

from .timing import Timer


def shots(video, duration, cfg):
    """Camera cuts (PySceneDetect ContentDetector, same settings as tools/autolabel/prep.py) -> [(start, end)]."""
    from scenedetect import ContentDetector, detect
    scenes = detect(str(video), ContentDetector(threshold=cfg["shot_threshold"], min_scene_len=8))
    cuts = sorted({round(s[0].get_seconds(), 1) for s in scenes} - {0.0})
    bounds = [0.0] + [c for c in cuts if 0 < c < duration] + [duration]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]


def shots_small(video, duration, cfg, src_fps, src_wh, width=256):
    """Same ContentDetector as shots(), fed by ffmpeg decoding straight to `width` px (PySceneDetect's own
    auto-downscale lands at ~256 px too, but only after a full-resolution decode into Python)."""
    import subprocess

    from scenedetect import ContentDetector
    from scenedetect.common import FrameTimecode

    from .ingest import ff
    w = width
    h = int(round(src_wh[1] * w / src_wh[0] / 2)) * 2
    n = w * h * 3
    det = ContentDetector(threshold=cfg["shot_threshold"], min_scene_len=8)
    cmd = [ff("ffmpeg"), "-v", "error", "-i", str(video), "-an", "-vf", f"scale={w}:{h}:flags=area",
           "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=n * 8)
    cuts, i = [], 0
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            fr = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            cuts += [c.get_seconds() for c in det.process_frame(FrameTimecode(i, src_fps), fr)]
            i += 1
    finally:
        p.stdout.close()
        p.wait()
    cuts = sorted({round(c, 1) for c in cuts} - {0.0})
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


def merge_spans(spans, pad, duration):
    """Pad (start, end) spans, clip to the video, and merge overlaps."""
    out = []
    for a, b in sorted((max(0.0, a - pad), min(duration, b + pad)) for a, b in spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        elif b > a:
            out.append([a, b])
    return [tuple(s) for s in out]


def span_frames(video, spans, fps, max_h, src_wh):
    """Yield (t, BGR frame) at `fps` inside each (start, end) span only. ffmpeg seeks to each span and does the
    rate and scale conversion itself, so frames outside the spans are never handed to Python (and are mostly
    not decoded: input seeking jumps to the keyframe before the span)."""
    import subprocess

    from .ingest import ff
    w0, h0 = src_wh
    h = min(h0, max_h) // 2 * 2
    w = int(round(w0 * h / h0 / 2)) * 2
    n = w * h * 3
    for a, b in spans:
        cmd = [ff("ffmpeg"), "-v", "error", "-ss", f"{a:.3f}", "-i", str(video), "-t", f"{b - a:.3f}", "-an",
               "-vf", f"fps={fps},scale={w}:{h}:flags=area", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=n * 4)
        try:
            i = 0
            while True:
                buf = p.stdout.read(n)
                if len(buf) < n:
                    break
                yield a + i / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                i += 1
        finally:
            p.stdout.close()
            p.wait()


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


def prefetch(gen, depth=8):
    """Run a frame generator in a background thread (decode overlaps GPU inference; ffmpeg pipe reads
    release the GIL)."""
    import queue
    import threading
    q = queue.Queue(depth)
    END = object()

    def work():
        try:
            for x in gen:
                q.put(x)
        finally:
            q.put(END)
    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not END:
        yield x


def _reuse(prev, box, ft, shot_i, cfg):
    """For each new box, the index of a previous-frame detection (same shot, high IoU, embedding fresh enough)
    whose ArcFace embedding can be reused, or -1."""
    out = np.full(len(box), -1)
    every = cfg.get("embed_every_s", 0)
    if not every or not prev or prev["shot"] != shot_i or ft - prev["t"] > cfg["track_gap_s"]:
        return out
    taken = set()
    for i in np.argsort(-(box[:, 2] - box[:, 0])):  # bigger faces first
        iou = _iou(box[i], prev["box"])
        for j in np.argsort(-iou):
            if iou[j] < cfg.get("reuse_iou", 0.6):
                break
            if j not in taken and ft - prev["emb_t"][j] < every:
                out[i] = j
                taken.add(j)
                break
    return out


def face_tracks(video, duration, faces, cfg, start=None, end=None, timer=None, spans=None, src_wh=None,
                shot_list=None):
    """Run shots + face detection + tracking on a video -> dict of arrays (see module docstring).
    With `spans` (and the source frame size `src_wh`), faces are only analysed inside those time spans.
    `shot_list` = precomputed shots (e.g. from a thread that ran alongside the audio stage).
    With cfg.embed_every_s, a face that overlaps (IoU >= reuse_iou) a face of the previous analysed frame in
    the same shot reuses that ArcFace embedding until it is embed_every_s old (detector and mouth landmarks
    still run on every frame)."""
    tm = timer or Timer()
    if shot_list is None:
        with tm("shots"):
            sh = shots(video, duration, cfg)
    else:
        sh = shot_list
    starts = np.array([a for a, _ in sh])
    T, B, S, E, M = [], [], [], [], []
    wh = (0, 0)
    if spans is not None:
        frames = span_frames(video, spans, cfg["fps"], cfg["max_height"], src_wh)
    else:
        frames = sample_frames(video, cfg["fps"], cfg["max_height"])
    frames = prefetch(frames)
    prev, n_emb, n_reuse = None, 0, 0
    while True:
        t0 = time.perf_counter()
        nxt = next(frames, None)
        tm.add("frame_wait", time.perf_counter() - t0)
        if nxt is None:
            break
        ft, fr = nxt
        if start is not None and ft < start:
            continue
        if end is not None and ft > end:
            break
        h, w = fr.shape[:2]
        wh = (w, h)
        shot_i = int(np.searchsorted(starts, ft, side="right") - 1)
        t0 = time.perf_counter()
        bx, sc, kp = faces.detect(fr)
        t1 = time.perf_counter()
        mo = faces.mouth(fr, bx)
        t2 = time.perf_counter()
        nb = bx / np.array([w, h, w, h], np.float32)
        ru = _reuse(prev, nb, ft, shot_i, cfg)
        em = np.zeros((len(bx), 512), np.float32)
        emb_t = np.full(len(bx), ft)
        need = np.where(ru < 0)[0]
        if len(need):
            em[need] = faces.embed(fr, kp[need])
        for i in np.where(ru >= 0)[0]:
            em[i], emb_t[i] = prev["emb"][ru[i]], prev["emb_t"][ru[i]]
        t3 = time.perf_counter()
        tm.add("face_detect", t1 - t0)
        tm.add("face_landmarks", t2 - t1)
        tm.add("face_embed", t3 - t2)
        n_emb += len(need)
        n_reuse += len(bx) - len(need)
        prev = {"t": ft, "shot": shot_i, "box": nb, "emb": em, "emb_t": emb_t}
        for i in range(len(bx)):
            T.append(ft)
            B.append(nb[i])
            S.append(sc[i])
            E.append(em[i])
            M.append(mo[i])
    t = np.array(T, np.float64)
    box = np.array(B, np.float32).reshape(-1, 4)
    emb = np.array(E, np.float32).reshape(-1, 512)
    shot = np.searchsorted(starts, t, side="right") - 1
    with tm("tracking"):
        tid = track(t, shot, box, emb, cfg) if len(t) else np.zeros(0, int)
    out = {"t": t, "shot": shot, "track": tid, "box": box, "score": np.array(S, np.float32),
           "mouth": np.array(M, np.float32), "emb": emb.astype(np.float16),
           "shots": np.array(sh, np.float64).reshape(-1, 2), "frame_wh": np.array(wh), "fps": cfg["fps"]}
    if spans is not None:
        out["spans"] = np.array(spans, np.float64).reshape(-1, 2)
    out["n_embedded"], out["n_reused"] = n_emb, n_reuse
    return out


def retrack(V, cfg):
    """Re-link cached detections with the current tracking config (no detector run) -> new V."""
    V = dict(V)
    if len(V["t"]):
        V["track"] = track(V["t"], V["shot"], V["box"], V["emb"].astype(np.float32), cfg)
    return V
