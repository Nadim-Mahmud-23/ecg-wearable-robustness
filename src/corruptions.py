"""
Wearable-style corruptions applied to 12-lead ECG arrays.

Each corruption takes X of shape (N, 12, L) in mV-ish units and a severity
value, and returns a corrupted copy of the same shape. These simulate the
domain shift between clean hospital 12-lead ECG (what foundation models are
benchmarked on) and the single-lead, noisy, lower-bandwidth signals a wrist or
patch wearable actually produces.

Registry: CORRUPTIONS maps name -> function(X, severity, rng) -> X'.
Use apply_corruption(X, name, severity, seed) as the single entry point.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

from . import config as C


def _ensure_rng(seed):
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- #
# Individual corruptions
# --------------------------------------------------------------------------- #
def single_lead(X, severity=0.0, rng=None):
    """Keep Lead I only; zero the other 11 leads (the wearable reality).

    Most ECG foundation models expect a 12-lead tensor, so we keep the shape
    and zero the unavailable leads rather than dropping them.
    """
    out = np.zeros_like(X)
    out[:, C.LEAD_I_INDEX, :] = X[:, C.LEAD_I_INDEX, :]
    return out


def baseline_wander(X, severity=0.15, rng=None):
    """Add low-frequency (~0.3 Hz) baseline drift of amplitude `severity` mV."""
    rng = _ensure_rng(rng)
    N, n_leads, L = X.shape
    t = np.arange(L) / C.SAMPLING_RATE
    freqs = rng.uniform(0.15, 0.5, size=(N, 1))
    phase = rng.uniform(0, 2 * np.pi, size=(N, 1))
    drift = severity * np.sin(2 * np.pi * freqs * t[None, :] + phase)  # (N, L)
    return X + drift[:, None, :]


def powerline(X, severity=0.05, rng=None):
    """Add 50 Hz mains interference of amplitude `severity` mV."""
    rng = _ensure_rng(rng)
    N, n_leads, L = X.shape
    t = np.arange(L) / C.SAMPLING_RATE
    phase = rng.uniform(0, 2 * np.pi, size=(N, 1))
    hum = severity * np.sin(2 * np.pi * 50.0 * t[None, :] + phase)  # (N, L)
    return X + hum[:, None, :]


def emg_motion(X, severity=0.06, rng=None):
    """Add band-limited high-frequency noise bursts (muscle / motion artifact)."""
    rng = _ensure_rng(rng)
    N, n_leads, L = X.shape
    noise = rng.normal(0, severity, size=(N, n_leads, L))
    # High-pass the noise so it sits in the EMG band (>20 Hz).
    b, a = butter(2, 20.0 / (C.SAMPLING_RATE / 2), btype="high")
    noise = filtfilt(b, a, noise, axis=-1)
    # Apply in random bursts covering ~40% of the trace.
    mask = np.zeros((N, 1, L))
    n_bursts = 3
    for _ in range(n_bursts):
        start = rng.integers(0, L - L // 6, size=(N, 1))
        for i in range(N):
            s = int(start[i, 0])
            mask[i, 0, s:s + L // 6] = 1.0
    return X + noise * mask


def gaussian(X, severity=0.03, rng=None):
    """Add white Gaussian noise of standard deviation `severity` mV."""
    rng = _ensure_rng(rng)
    return X + rng.normal(0, severity, size=X.shape)


def lowpass_resample(X, severity=30.0, rng=None):
    """Simulate reduced wearable bandwidth via a low-pass at `severity` Hz.

    This emulates the loss of high-frequency morphology when a low-cost
    wearable samples/filters more aggressively than a clinical machine.
    """
    nyq = C.SAMPLING_RATE / 2
    cutoff = min(severity, nyq - 1.0)
    b, a = butter(4, cutoff / nyq, btype="low")
    return filtfilt(b, a, X, axis=-1).astype(X.dtype)


# --------------------------------------------------------------------------- #
# Registry + entry point
# --------------------------------------------------------------------------- #
CORRUPTIONS = {
    "single_lead": single_lead,
    "baseline_wander": baseline_wander,
    "powerline": powerline,
    "emg_motion": emg_motion,
    "gaussian": gaussian,
    "lowpass_resample": lowpass_resample,
}


def apply_corruption(X, name: str, severity: float, seed: int = C.SEED):
    """Apply a named corruption at a given severity. Returns a new array."""
    if name not in CORRUPTIONS:
        raise KeyError(f"Unknown corruption '{name}'. "
                       f"Options: {list(CORRUPTIONS)}")
    return CORRUPTIONS[name](X.copy(), severity, rng=seed).astype(np.float32)


def iter_corruption_configs(grid=None, eval_single_lead_once=None):
    """Yield (corruption_name, severity_name, severity_value) over the grid."""
    grid = grid or C.CORRUPTION_GRID
    if eval_single_lead_once is None:
        eval_single_lead_once = C.EVAL_SINGLE_LEAD_ONCE
    for cname, sevs in grid.items():
        if cname == "single_lead" and eval_single_lead_once:
            yield (cname, "applied", sevs[0][1])
        else:
            for sev_name, sev_val in sevs:
                yield (cname, sev_name, sev_val)
