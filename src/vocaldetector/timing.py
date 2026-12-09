"""Per-stage wall-clock timing. GPU work is synchronised at stage edges so each stage is charged its own time."""
import time
from contextlib import contextmanager


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


class Timer:
    def __init__(self):
        self.s = {}

    @contextmanager
    def __call__(self, name):
        _sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            _sync()
            self.s[name] = self.s.get(name, 0.0) + time.perf_counter() - t0

    def add(self, name, secs):
        self.s[name] = self.s.get(name, 0.0) + secs

    def rounded(self):
        return {k: round(v, 2) for k, v in self.s.items()}
