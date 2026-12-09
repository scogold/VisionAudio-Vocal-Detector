"""End-to-end detector: video file -> schema v1 label dict (dataset/labels/schema.md).

Stage A (audio, when.py): none / sing / speech per 0.1 s window -> segments.
Stage B (video, video.py + who.py): face tracks -> who sings each sing window -> per-person segments.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from . import __version__, ingest, video, when, who
from .features import extract
from .models import Faces, Pitch, Separator, Tagger
from .timing import Timer

CONFIG = Path(__file__).with_name("config.yaml")


def load_config(path=None, profile=None):
    """Config dict. A profile (e.g. "fast") replaces whole top-level blocks with those under profiles.<name>."""
    cfg = yaml.safe_load(Path(path or CONFIG).read_text())
    profiles = cfg.pop("profiles", {}) or {}
    if profile and profile != "accurate":
        if profile not in profiles:
            raise ValueError(f"unknown profile {profile!r}; have: accurate, {', '.join(profiles)}")
        cfg.update(profiles[profile])
    cfg["profile"] = profile or "accurate"
    return cfg


def write_config_blocks(blocks, profile=None, path=None):
    """Store tuned top-level blocks (e.g. {"who": {...}}) in config.yaml, into profiles.<profile> for a
    non-default profile. Edits the raw file so other profiles are kept."""
    p = Path(path or CONFIG)
    doc = yaml.safe_load(p.read_text())
    target = doc if not profile or profile == "accurate" else doc.setdefault("profiles", {}).setdefault(profile, {})
    target.update(blocks)
    p.write_text(yaml.safe_dump(doc, sort_keys=False, width=200))
    return p


class Models:
    def __init__(self, cfg, faces=True):
        self.sep = Separator()
        self.pitch = Pitch(cfg["crepe"])
        self.tagger = Tagger(cfg["ast"])
        self.faces = Faces(cfg["faces"]) if faces and cfg.get("faces") else None


class Detector:
    def __init__(self, cfg=None, faces=True):
        self.cfg = cfg or load_config()
        self.models = Models(self.cfg, faces)

    def features(self, video_path, timer=None, defer_two_voice=False):
        T = timer or Timer()
        with T("audio_load"):
            mix, sr = ingest.load_audio(video_path, self.models.sep.sr)
        with T("demucs"):
            voc, acc = self.models.sep.vocals(mix, sr)
        return extract(mix, voc, acc, sr, self.models, self.cfg, timer=T, defer_two_voice=defer_two_voice)

    def run(self, video_path, clip_id=None, features_out=None):
        t0 = time.time()
        T = Timer()
        video_path = Path(video_path)
        with T("probe"):
            meta = ingest.probe(video_path)
        fc = self.cfg.get("faces") or {}
        faces_on = self.models.faces is not None and bool(meta.get("width"))
        par = bool(self.cfg.get("parallel")) and faces_on
        pool = ThreadPoolExecutor(2) if par else None

        def timed(name, fn, *a):  # wall time of a background task (no CUDA sync: it would wait on other work)
            def go():
                s = time.perf_counter()
                try:
                    return fn(*a)
                finally:
                    T.add(name, time.perf_counter() - s)
            return go
        shots_job = None
        if faces_on and fc.get("shots_small"):
            args = (video_path, meta["duration_s"], fc, meta.get("fps") or 25.0, (meta["width"], meta["height"]))
            shots_job = pool.submit(timed("shots", video.shots_small, *args)) if par else None
            shot_list = None if par else timed("shots", video.shots_small, *args)()
        if par:
            F, tv_job = self.features(video_path, timer=T, defer_two_voice=True)
            tv_future = pool.submit(timed("two_voice", tv_job))
        else:
            F = self.features(video_path, timer=T)
        V = None
        if faces_on:
            spans = None
            if fc.get("gate"):  # cascade: only look for singers where stage A heard singing
                P = when.window_probs(F, self.cfg)
                sing = [(s["start"], s["end"]) for s in when.segments(F, P, when.decide(P, self.cfg), self.cfg)
                        if s["label"] == "sing"]
                spans = video.merge_spans(sing, fc.get("gate_pad_s", 1.0), meta["duration_s"])
            if shots_job is not None:
                s = time.perf_counter()
                shot_list = shots_job.result()
                T.add("wait_shots", time.perf_counter() - s)
            V = video.face_tracks(video_path, meta["duration_s"], self.models.faces, fc, timer=T,
                                  spans=spans, src_wh=(meta["width"], meta["height"]),
                                  shot_list=shot_list if fc.get("shots_small") else None)
        if par:
            s = time.perf_counter()
            F["two_voice"] = tv_future.result()
            T.add("wait_two_voice", time.perf_counter() - s)
            pool.shutdown()
        if features_out:
            features_out = Path(features_out)
            np.savez_compressed(features_out, **F)
            if V is not None:
                np.savez_compressed(features_out.with_name(features_out.stem + "_faces.npz"), **V)
        with T("decide_who"):
            out = label_from_features(F, self.cfg, {"file": video_path.name, **meta}, clip_id or video_path.stem,
                                      runtime_s=None, V=V)
        out["generator"]["params"]["runtime_s"] = round(time.time() - t0, 1)
        out["generator"]["params"]["timing"] = T.rounded()
        if V is not None:
            out["generator"]["params"]["faces"] = {"detections": int(len(V["t"])),
                                                   "embedded": int(V.get("n_embedded", len(V["t"]))),
                                                   "reused": int(V.get("n_reused", 0))}
        return out


def label_from_features(F, cfg, video_meta, clip_id, runtime_s=None, V=None):
    """Everything after the models: decisions, segments, schema JSON. Used by eval/tune.py on cached features.
    With face tracks V (and a `who` config), sing segments are attributed to performers; otherwise person=unknown."""
    P = when.window_probs(F, cfg)
    lab = when.decide(P, cfg)
    segs = when.segments(F, P, lab, cfg)
    performers, shots = [], None
    sing = [s for s in segs if s["label"] == "sing"]
    if V is not None and cfg.get("who"):
        performers, sing = who.build(F, V, sing, cfg)
        shots = [{"start": round(float(a), 2), "end": round(float(b), 2)} for a, b in V["shots"]]
    else:
        sing = [dict(s, person="unknown", role="unknown", on_screen="unknown", evidence="audio") for s in sing]
    out_segs = []
    for s in sorted(sing + [s for s in segs if s["label"] == "speech"], key=lambda s: (s["start"], s["end"])):
        seg = {"id": f"s{len(out_segs) + 1}", "start": s["start"], "end": s["end"],
               "person": s.get("person", "unknown"), "label": s["label"],
               "on_screen": s.get("on_screen", "unknown"), "confidence": s["confidence"],
               "evidence": s.get("evidence", "audio"), "review": "unreviewed",
               "notes": f"two_voice={s['two_voice']}"}
        if s["label"] == "sing":
            seg["role"] = s.get("role", "unknown")
        if "bbox" in s:
            seg["bbox"] = s["bbox"]  # [x, y, w, h], normalised, median over the segment
        out_segs.append(seg)
    models = ["demucs:htdemucs", f"torchcrepe:{cfg['crepe']['model']}", cfg["ast"]["model"]]
    if V is not None:
        models.append(f"insightface:{cfg['faces']['model']}")
    out = {
        "schema_version": "1.0",
        "clip_id": clip_id,
        "video": video_meta,
        "generator": {
            "kind": "detector", "name": "vocaldetector", "version": __version__,
            "models": models,
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "params": {"profile": cfg.get("profile", "accurate"),
                       "when": "combiner" if cfg["when"].get("combiner") else "heuristic",
                       "who": "faces" if V is not None else None,
                       "runtime_s": None if runtime_s is None else round(runtime_s, 1)},
        },
        "performers": performers,
        "segments": out_segs,
    }
    if shots:
        out["shots"] = shots
    return out
