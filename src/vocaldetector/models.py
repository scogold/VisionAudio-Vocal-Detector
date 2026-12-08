"""Model wrappers, loaded once per process: Demucs (separation), CREPE (pitch), AST (sound type),
InsightFace buffalo_l (face detection, ArcFace identity, 68-point landmarks)."""
import os

import numpy as np
import torch
from scipy.signal import resample_poly

AST_CLASSES = ["Singing", "Choir", "Male singing", "Female singing", "Child singing", "Chant",
               "Speech", "Narration, monologue", "Conversation", "Crowd", "Cheering", "Applause",
               "Harmonica", "Music", "Guitar", "Musical instrument"]
SING_GROUP = ["Singing", "Choir", "Male singing", "Female singing", "Child singing", "Chant"]
SPEECH_GROUP = ["Speech", "Narration, monologue", "Conversation"]


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class Separator:
    def __init__(self):
        from demucs.pretrained import get_model
        self.model = get_model("htdemucs").eval().to(device())
        self.sr = self.model.samplerate

    @torch.no_grad()
    def vocals(self, mix, sr):
        """mix: (n, 2) float32 at self.sr -> (vocals, accompaniment) as (n, 2)."""
        from demucs.apply import apply_model
        assert sr == self.sr
        x = torch.from_numpy(mix.T.copy())
        ref = x.mean(0)
        mu, sd = ref.mean(), ref.std() + 1e-8
        src = apply_model(self.model, ((x - mu) / sd)[None].to(device()), device=device(),
                          shifts=1, split=True, overlap=0.25)[0] * sd + mu
        vi = self.model.sources.index("vocals")
        voc = src[vi]
        return voc.cpu().numpy().T, (src.sum(0) - voc).cpu().numpy().T


class Pitch:
    def __init__(self, cfg):
        self.cfg = cfg

    @torch.no_grad()
    def __call__(self, mono, sr):
        """-> (f0 Hz, periodicity) at cfg.hop_s, 16 kHz analysis."""
        import torchcrepe
        y = resample_poly(mono, 160, sr // 100).astype(np.float32)
        hop = int(self.cfg["hop_s"] * 16000)
        f0, per = torchcrepe.predict(torch.from_numpy(y)[None], 16000, hop, self.cfg["fmin"], self.cfg["fmax"],
                                     self.cfg["model"], return_periodicity=True, batch_size=2048,
                                     device=device())
        return f0[0].cpu().numpy(), per[0].cpu().numpy()


class Tagger:
    def __init__(self, cfg):
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        self.cfg = cfg
        self.fe = ASTFeatureExtractor.from_pretrained(cfg["model"])
        self.model = ASTForAudioClassification.from_pretrained(cfg["model"]).eval().to(device())
        lab = {v: int(k) for k, v in self.model.config.id2label.items()}
        self.names = [c for c in AST_CLASSES if c in lab]
        self.idx = [lab[c] for c in self.names]

    @torch.no_grad()
    def __call__(self, mono, sr):
        """-> (times[centre], probs[n, len(names)]) on windows of cfg.window_s every cfg.hop_s."""
        y = resample_poly(mono, 160, sr // 100).astype(np.float32)
        win, hop = int(self.cfg["window_s"] * 16000), int(self.cfg["hop_s"] * 16000)
        starts = list(range(0, max(1, len(y) - win + 1), hop))
        times, out = [], []
        for b in range(0, len(starts), self.cfg["batch"]):
            chunk = [y[s:s + win] for s in starts[b:b + self.cfg["batch"]]]
            feats = self.fe(chunk, sampling_rate=16000, return_tensors="pt")["input_values"].to(device())
            out.append(torch.sigmoid(self.model(feats).logits)[:, self.idx].cpu().numpy())
            times += [(s + win / 2) / 16000 for s in starts[b:b + self.cfg["batch"]]]
        return np.array(times), np.concatenate(out)


class Faces:
    """InsightFace buffalo_l: SCRFD detector + ArcFace embedding + 68-point landmarks (for the mouth).

    Weights are fetched on first use into $INSIGHTFACE_HOME (default ~/.insightface); never committed."""
    MODULES = ["detection", "recognition", "landmark_3d_68"]

    def __init__(self, cfg):
        import onnxruntime as ort
        from insightface.app import FaceAnalysis
        # onnxruntime-gpu 1.22 is built for CUDA 12 + cuDNN 9, the same as torch's cu128 wheels: reuse torch's DLLs
        if torch.cuda.is_available() and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        gpu = torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers()
        self.app = FaceAnalysis(name=cfg["model"], root=os.environ.get("INSIGHTFACE_HOME", "~/.insightface"),
                                allowed_modules=self.MODULES,
                                providers=(["CUDAExecutionProvider"] if gpu else []) + ["CPUExecutionProvider"])
        self.app.prepare(ctx_id=0 if gpu else -1, det_thresh=cfg["det_thresh"],
                         det_size=(cfg["det_size"], cfg["det_size"]))

    def __call__(self, frame):
        """BGR frame -> list of (bbox[x1,y1,x2,y2] px, det_score, unit embedding[512], mouth_open)."""
        out = []
        for f in self.app.get(frame):
            lm = f.landmark_3d_68[:, :2]
            width = np.linalg.norm(lm[54] - lm[48]) + 1e-6
            gap = np.mean(np.abs(lm[[67, 66, 65], 1] - lm[[61, 62, 63], 1]))  # inner lips, bottom - top
            emb = f.embedding / (np.linalg.norm(f.embedding) + 1e-8)
            out.append((f.bbox.astype(np.float32), float(f.det_score), emb.astype(np.float32), float(gap / width)))
        return out
