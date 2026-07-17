"""Small utilities: reproducible seeding, device selection, caching, timing."""
from __future__ import annotations

import json
import time
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if available) Torch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except Exception:
        pass


def get_device():
    """Return the best available Torch device: MPS on Apple Silicon, else CPU.

    On a MacBook Air M4 this returns an 'mps' device. In environments without
    Metal (e.g. a Linux CI box) it cleanly falls back to CPU.
    """
    try:
        import torch
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    except Exception:
        return "cpu"


@contextmanager
def timer(label: str):
    """Context manager that prints how long a block took."""
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    print(f"  [{label}] {dt:0.1f}s")


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
