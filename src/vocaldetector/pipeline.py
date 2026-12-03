"""End-to-end detector: video file -> schema v1 label dict (dataset/labels/schema.md)."""
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from . import __version__, ingest, when
from .features import extract, feature_names
from .models import Pitch, Separator, Tagger

CONFIG = Path(__file__).with_name("config.yaml")


def load_config(path=None):
    return yaml.safe_load(Path(path or CONFIG).read_text())


class Models:
    def __init__(self, cfg):
        self.sep = Separator()
        self.pitch = Pitch(cfg["crepe"])
        self.tagger = Tagger(cfg["ast"])


class Detector:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.models = Models(self.cfg)

    def features(self, video):
        mix, sr = ingest.load_audio(video, self.models.sep.sr)
        voc, acc = self.models.sep.vocals(mix, sr)
        return extract(mix, voc, acc, sr, self.models, self.cfg)

    def run(self, video, clip_id=None, features_out=None):
        t0 = time.time()
        video = Path(video)
        meta = ingest.probe(video)
        F = self.features(video)
        if features_out:
            np.savez_compressed(features_out, **{k: v for k, v in F.items()})
        return label_from_features(F, self.cfg, {"file": video.name, **meta}, clip_id or video.stem,
                                   runtime_s=time.time() - t0)


def label_from_features(F, cfg, video_meta, clip_id, runtime_s=None):
    """Everything after the models: decisions, segments, schema JSON. Used by eval/tune.py on cached features."""
    P = when.window_probs(F, cfg)
    lab = when.decide(P, cfg)
    segs = when.segments(F, P, lab, cfg)
    out_segs = []
    for i, s in enumerate(segs, 1):
        seg = {"id": f"s{i}", "start": s["start"], "end": s["end"], "person": "unknown",
               "label": s["label"], "on_screen": "unknown", "confidence": s["confidence"],
               "evidence": "audio", "review": "unreviewed",
               "notes": f"two_voice={s['two_voice']}"}
        if s["label"] == "sing":
            seg["role"] = "unknown"
        out_segs.append(seg)
    return {
        "schema_version": "1.0",
        "clip_id": clip_id,
        "video": video_meta,
        "generator": {
            "kind": "detector", "name": "vocaldetector", "version": __version__,
            "models": ["demucs:htdemucs", f"torchcrepe:{cfg['crepe']['model']}", cfg["ast"]["model"]],
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "params": {"when": "combiner" if cfg["when"].get("combiner") else "heuristic",
                       "runtime_s": None if runtime_s is None else round(runtime_s, 1)},
        },
        "performers": [],
        "segments": out_segs,
    }
