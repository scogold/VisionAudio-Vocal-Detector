"""Stage-A router: from cheap pre-separation features (AST on the mix), decide per chunk whether the expensive
audio models need to run. Fit by eval/tune_router.py; config block `router:`.

route() returns a bool per grid window (True = run the full stage A there). Windows routed off are
forced to P(none) = 1 in when.window_probs, so the decision is identical whether the expensive features
were actually skipped (live) or are present in a cache (simulation).
"""
import numpy as np

from .models import AST_CLASSES


def _key(name):
    return f"ast_mix_{name.split(',')[0].lower().replace(' ', '_')}"


FEATURES = [f"{_key(n)}_{agg}" for n in AST_CLASSES + ["sing", "speech"] for agg in ("mean", "max")]


def chunk_features(F, chunk_s, g):
    """-> (n_chunks, len(FEATURES)) from the grid features F (only ast_mix_* are read)."""
    k = int(round(chunk_s / g))
    n = int(np.ceil(len(F["t"]) / k))
    cols = []
    for name in AST_CLASSES + ["sing", "speech"]:
        x = F[_key(name)] if name not in ("sing", "speech") else F[f"ast_mix_{name}"]
        x = np.pad(x, (0, n * k - len(x)), mode="edge").reshape(n, k)
        cols += [x.mean(1), x.max(1)]
    return np.stack(cols, 1)


def route(F, rc, g):
    """-> bool per grid window: True where the expensive stage-A models must run."""
    X = chunk_features(F, rc["chunk_s"], g)
    z = ((X - np.array(rc["mean"])) / np.array(rc["scale"])) @ np.array(rc["coef"]) + rc["intercept"]
    on = 1 / (1 + np.exp(-z)) >= rc["threshold"]
    p = rc.get("pad_chunks", 1)
    if p:
        on = np.convolve(on.astype(int), np.ones(2 * p + 1, int), mode="same") > 0
    k = int(round(rc["chunk_s"] / g))
    return np.repeat(on, k)[:len(F["t"])]
