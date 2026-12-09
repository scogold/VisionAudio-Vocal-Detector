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
        self.model = ASTForAudioClassification.from_pretrained(cfg["model"]).eval()
        if cfg.get("native_length"):
            self._shorten(int(round(cfg["window_s"] * 100)))
        self.model.to(device())
        self.fp16 = bool(cfg.get("fp16")) and device() == "cuda"
        lab = {v: int(k) for k, v in self.model.config.id2label.items()}
        self.names = [c for c in AST_CLASSES if c in lab]
        self.idx = [lab[c] for c in self.names]

    def _shorten(self, frames):
        """AST was trained on 1024-frame (10.24 s) inputs; the HF extractor zero-pads our short windows up to that,
        so most of the compute is spent on padding. Cut the input to the window's real length and keep the
        positional embeddings of the first time steps (where the audio sat inside the padded input)."""
        emb = self.model.audio_spectrogram_transformer.embeddings
        c = self.model.config
        f_out = (c.num_mel_bins - c.patch_size) // c.frequency_stride + 1
        t_old = (c.max_length - c.patch_size) // c.time_stride + 1
        frames = max(frames, c.patch_size)
        t_new = (frames - c.patch_size) // c.time_stride + 1
        pos = emb.position_embeddings.data
        grid = pos[:, 2:].reshape(1, f_out, t_old, -1)[:, :, :t_new].reshape(1, f_out * t_new, -1)
        emb.position_embeddings = torch.nn.Parameter(torch.cat([pos[:, :2], grid], 1))
        c.max_length = frames
        self.fe.max_length = frames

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
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
                logits = self.model(feats).logits.float()
            out.append(torch.sigmoid(logits)[:, self.idx].cpu().numpy())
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
        self.det = self.app.models["detection"]
        self.rec = self.app.models["recognition"]
        self.lmk = self.app.models["landmark_3d_68"]
        self.min_px = cfg.get("min_face_px", 0)

    def __call__(self, frame):
        """BGR frame -> list of (bbox[x1,y1,x2,y2] px, det_score, unit embedding[512], mouth_open).
        One-shot convenience wrapper over detect / mouth / embed."""
        box, score, kps = self.detect(frame)
        return list(zip(box, score, self.embed(frame, kps), self.mouth(frame, box)))

    def detect(self, frame):
        """-> boxes (m, 4) px, scores (m,), 5-point keypoints (m, 5, 2). Faces under min_face_px tall are
        dropped here, before the per-face models run on them."""
        b, k = self.det.detect(frame, max_num=0, metric="default")
        if len(b) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
        keep = (b[:, 3] - b[:, 1]) >= self.min_px
        return b[keep, :4].astype(np.float32), b[keep, 4].astype(np.float32), k[keep].astype(np.float32)

    def embed(self, frame, kps):
        """Unit ArcFace embeddings (m, 512), all faces of the frame in one batch."""
        from insightface.utils import face_align
        if len(kps) == 0:
            return np.zeros((0, 512), np.float32)
        crops = [face_align.norm_crop(frame, landmark=k, image_size=self.rec.input_size[0]) for k in kps]
        e = self.rec.get_feat(crops).astype(np.float32)
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)

    def mouth(self, frame, boxes):
        """Mouth opening (inner-lip gap / mouth width) per face from the 68-point model, one batch per frame.
        Same crop and decoding as insightface Landmark.get, minus the unused head-pose estimate."""
        import cv2
        from insightface.utils import face_align
        if len(boxes) == 0:
            return np.zeros(0, np.float32)
        L = self.lmk
        S = L.input_size[0]
        crops, Ms = [], []
        for b in boxes:
            w, h = b[2] - b[0], b[3] - b[1]
            a, M = face_align.transform(frame, ((b[2] + b[0]) / 2, (b[3] + b[1]) / 2), S, S / (max(w, h) * 1.5), 0)
            crops.append(a)
            Ms.append(M)
        blob = cv2.dnn.blobFromImages(crops, 1.0 / L.input_std, (S, S), (L.input_mean,) * 3, swapRB=True)
        try:
            preds = L.session.run(L.output_names, {L.input_name: blob})[0]
        except Exception:  # model exported with a fixed batch of 1
            preds = np.concatenate([L.session.run(L.output_names, {L.input_name: blob[i:i + 1]})[0]
                                    for i in range(len(blob))])
        out = np.zeros(len(boxes), np.float32)
        for i, (p, M) in enumerate(zip(preds, Ms)):
            p = p.reshape((-1, 3)) if p.shape[0] >= 3000 else p.reshape((-1, 2))
            p = p[-L.lmk_num:].copy()
            p[:, :2] = (p[:, :2] + 1) * (S // 2)
            lm = face_align.trans_points(p, cv2.invertAffineTransform(M))[:, :2]
            width = np.linalg.norm(lm[54] - lm[48]) + 1e-6
            gap = np.mean(np.abs(lm[[67, 66, 65], 1] - lm[[61, 62, 63], 1]))  # inner lips, bottom - top
            out[i] = gap / width
        return out
