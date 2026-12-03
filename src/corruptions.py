"""
Wearable-style corruptions at 500 Hz, applied to the TEST split only.

All additive noise is specified by its signal-to-noise ratio (dB), computed per
record and per lead against the clean signal power, as in the MIT-BIH Noise
Stress Test Database protocol (Moody et al. 1984):

    noise_scaled = noise * sqrt(P_signal / (10**(SNR/10) * P_noise))

Noise types
-----------
bw, em, ma  : real recorded baseline wander, electrode motion and muscle artefact
              from NSTDB (360 Hz, resampled to 500 Hz); an independent random
              segment (random channel, random offset) per record and lead.
pl50, pl60  : 50 / 60 Hz mains interference, random phase per record.
white       : white Gaussian noise.
lowpass     : 4th-order zero-phase Butterworth low-pass (bandwidth reduction).
lead subset : keep the listed leads, zero the rest (12-lead tensor preserved).

Condition keys
--------------
"clean", "<noise>@<snr>dB", "<noise>@<snr>dB#r<k>" (extra realisation k),
"lowpass@<hz>Hz", "<leadcfg>" (e.g. "leadI"), "<leadcfg>+<noise>@<snr>dB".
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

from . import config as C

_NSTDB = None


def _nstdb():
    global _NSTDB
    if _NSTDB is None:
        from .data import load_nstdb
        _NSTDB = load_nstdb()
    return _NSTDB


def _signal_power(X):
    xc = X - X.mean(-1, keepdims=True)
    return (xc ** 2).mean(-1)                                  # (N, leads)


def _scale_to_snr(X, noise, snr_db, present):
    Ps = _signal_power(X)
    Pn = (noise ** 2).mean(-1) + 1e-12
    k = np.sqrt(Ps / (10 ** (snr_db / 10.0) * Pn))
    out = noise * k[..., None]
    mask = np.zeros(X.shape[1], dtype=bool)
    mask[present] = True
    out[:, ~mask, :] = 0.0
    return out


def additive_noise(X, kind, snr_db, rng, present=None):
    N, nl, L = X.shape
    present = list(range(nl)) if present is None else present
    t = np.arange(L) / C.FS
    if kind in ("bw", "em", "ma"):
        src = _nstdb()[kind]                                   # (2, T)
        T = src.shape[1]
        ch = rng.integers(0, 2, size=(N, nl))
        off = rng.integers(0, T - L, size=(N, nl))
        idx = off[..., None] + np.arange(L)[None, None, :]
        noise = src[ch[..., None], idx]
        noise = noise - noise.mean(-1, keepdims=True)
    elif kind in ("pl50", "pl60"):
        f = 50.0 if kind == "pl50" else 60.0
        ph = rng.uniform(0, 2 * np.pi, size=(N, 1, 1))
        noise = np.broadcast_to(np.sin(2 * np.pi * f * t[None, None, :] + ph),
                                (N, nl, L)).copy()
    elif kind == "white":
        noise = rng.standard_normal((N, nl, L))
    else:
        raise KeyError(kind)
    return (X + _scale_to_snr(X, noise.astype(np.float32), snr_db, present)).astype(np.float32)


def lowpass(X, cutoff_hz):
    b, a = butter(4, cutoff_hz / (C.FS / 2), btype="low")
    return filtfilt(b, a, X, axis=-1).astype(np.float32)


def lead_subset(X, leads):
    out = np.zeros_like(X)
    out[:, leads, :] = X[:, leads, :]
    return out


# --------------------------------------------------------------------------- #
# Condition registry
# --------------------------------------------------------------------------- #
def noise_conditions():
    conds = [f"{k}@{s}dB" for k in C.NOISE_TYPES for s in C.SNR_LEVELS_DB]
    conds += [f"lowpass@{h}Hz" for h in C.LOWPASS_HZ]
    conds += [f"{k}@{C.REALISATION_SNR_DB}dB#r{r}" for k in C.REALISATION_TYPES
              for r in range(1, C.N_EXTRA_REALISATIONS + 1)]
    return conds


def lead_conditions():
    leads = [k for k in C.LEAD_CONFIGS if k != "12lead"]
    comp = [f"{l}+{k}@{s}dB" for l, k, s in C.COMPOSITE]
    return leads + comp


def present_leads(cond: str):
    """Lead indices present under a condition (12-lead unless a lead config is named)."""
    head = cond.split("+")[0]
    return C.LEAD_CONFIGS.get(head, C.LEAD_CONFIGS["12lead"])


def _seed_for(cond, base):
    # deterministic, condition-specific seed (stable across runs and encoders)
    return (base + sum(ord(ch) * (i + 1) for i, ch in enumerate(cond))) % (2 ** 31)


def apply_condition(X, cond: str, base_seed: int = C.SEED):
    """Return the corrupted float32 copy of X (N, 12, L) for a condition key."""
    X = np.asarray(X, dtype=np.float32)
    if cond == "clean":
        return X.copy()
    rng = np.random.default_rng(_seed_for(cond, base_seed))
    parts = cond.split("+")
    head = parts[0]
    if head in C.LEAD_CONFIGS:
        leads = C.LEAD_CONFIGS[head]
        Xc = lead_subset(X, leads)
        if len(parts) == 2:
            kind, snr = parts[1].split("@")
            Xc = additive_noise(Xc, kind, float(snr[:-2]), rng, present=leads)
        return Xc
    kind, level = cond.split("#")[0].split("@")
    if kind == "lowpass":
        return lowpass(X, float(level[:-2]))
    return additive_noise(X, kind, float(level[:-2]), rng)
