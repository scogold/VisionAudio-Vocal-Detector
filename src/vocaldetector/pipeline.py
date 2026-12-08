"""End-to-end detector: video file -> schema v1 label dict (dataset/labels/schema.md).

Stage A (audio, when.py): none / sing / speech per 0.1 s window -> segments.
Stage B (video, video.py + who.py): face tracks -> who sings each sing window -> per-person segments.
"""
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from . import __version__, ingest, video, when, who
from .features import extract
from .models import Faces, Pitch, Separator, Tagger

CONFIG = Path(__file__).with_name("config.yaml")


def load_config(path=None):
    return yaml.safe_load(Path(path or CONFIG).read_text())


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

    def features(self, video_path):
        mix, sr = ingest.load_audio(video_path, self.models.sep.sr)
        voc, acc = self.models.sep.vocals(mix, sr)
        return extract(mix, voc, acc, sr, self.models, self.cfg)

    def run(self, video_path, clip_id=None, features_out=None):
        t0 = time.time()
        video_path = Path(video_path)
        meta = ingest.probe(video_path)
        F = self.features(video_path)
        V = None
        if self.models.faces is not None and meta.get("width"):
            V = video.face_tracks(video_path, meta["duration_s"], self.models.faces, self.cfg["faces"])
        if features_out:
            features_out = Path(features_out)
            np.savez_compressed(features_out, **F)
            if V is not None:
                np.savez_compressed(features_out.with_name(features_out.stem + "_faces.npz"), **V)
        return label_from_features(F, self.cfg, {"file": video_path.name, **meta}, clip_id or video_path.stem,
                                   runtime_s=time.time() - t0, V=V)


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
            "params": {"when": "combiner" if cfg["when"].get("combiner") else "heuristic",
                       "who": "faces" if V is not None else None,
                       "runtime_s": None if runtime_s is None else round(runtime_s, 1)},
        },
        "performers": performers,
        "segments": out_segs,
    }
    if shots:
        out["shots"] = shots
    return out
