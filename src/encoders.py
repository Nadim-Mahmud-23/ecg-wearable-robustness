"""
Frozen encoders that map (N, 12, L) ECG -> (N, D) embeddings.

Three encoders are provided:

1. HandcraftedEncoder   - per-lead statistical + spectral band-power features.
                          Fast, no weights, a strong classical baseline.
2. RandomConvEncoder    - ROCKET-inspired stack of *random, frozen* 1-D conv
                          kernels + global pooling. Runs on MPS. A recognised
                          random-feature baseline for time series.
3. RealFMEncoder        - a template. Subclass it to wrap a pretrained ECG
                          foundation model (HuBERT-ECG / ST-MEM / ECG-FM, ...)
                          and you get the full "foundation-model" study.

All encoders expose .name and .encode(X) -> np.ndarray of shape (N, D).
The whole point of freezing them is that embeddings are extracted *once*; every
downstream probe and corruption then operates on cheap fixed vectors.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from . import config as C
from .utils import get_device


class BaseEncoder(ABC):
    name: str = "base"

    @abstractmethod
    def encode(self, X: np.ndarray) -> np.ndarray:
        """X: (N, 12, L) -> embeddings (N, D)."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# 1. Handcrafted spectral + statistical features
# --------------------------------------------------------------------------- #
class HandcraftedEncoder(BaseEncoder):
    name = "handcrafted"

    # Frequency bands (Hz) for band-power features.
    BANDS = [(0.0, 1.0), (1.0, 4.0), (4.0, 15.0), (15.0, 40.0)]

    def encode(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        N, n_leads, L = X.shape
        fs = C.SAMPLING_RATE

        # Time-domain stats (vectorised over N and leads).
        mean = X.mean(-1)
        std = X.std(-1)
        ptp = X.max(-1) - X.min(-1)
        rms = np.sqrt((X ** 2).mean(-1))
        # Robust higher-order shape descriptors.
        x0 = X - mean[..., None]
        denom = (std[..., None] ** 3 + 1e-8)
        skew = (x0 ** 3).mean(-1) / denom.squeeze(-1)
        denom4 = (std[..., None] ** 4 + 1e-8)
        kurt = (x0 ** 4).mean(-1) / denom4.squeeze(-1)

        # Frequency-domain band powers via rFFT.
        freqs = np.fft.rfftfreq(L, d=1.0 / fs)
        psd = np.abs(np.fft.rfft(X, axis=-1)) ** 2  # (N, leads, F)
        total = psd.sum(-1) + 1e-8
        band_feats = []
        for lo, hi in self.BANDS:
            sel = (freqs >= lo) & (freqs < hi)
            bp = psd[..., sel].sum(-1) / total   # relative band power, (N, leads)
            band_feats.append(bp)

        feats = [mean, std, ptp, rms, skew, kurt] + band_feats  # each (N, leads)
        F = np.concatenate([f.reshape(N, -1) for f in feats], axis=1)
        return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# 1b. Raw down-sampled waveform (classic naive baseline)
# --------------------------------------------------------------------------- #
class RawDownsampleEncoder(BaseEncoder):
    """Flattened, decimated raw waveform across all 12 leads.

    A standard naive baseline ('raw signal + linear classifier'). It is
    information-rich on clean 12-lead data but, because it concatenates every
    lead, it is highly fragile when leads disappear (single-lead) -- a
    different robustness profile from the other encoders, which is exactly what
    makes rank-stability interesting.
    """
    name = "raw_downsample"

    def __init__(self, decim: int = 8):
        self.decim = decim

    def encode(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        Xd = X[:, :, ::self.decim]                      # (N, 12, L/decim)
        return Xd.reshape(X.shape[0], -1).astype(np.float32)


# --------------------------------------------------------------------------- #
# 2. ROCKET-inspired random convolutional encoder (frozen)
# --------------------------------------------------------------------------- #
class RandomConvEncoder(BaseEncoder):
    name = "random_conv"

    def __init__(self, out_channels=128, seed=C.SEED, batch_size=256):
        import torch
        import torch.nn as nn

        self.torch = torch
        self.device = get_device()
        self.batch_size = batch_size

        g = torch.Generator().manual_seed(seed)

        def conv(cin, cout, k, dilation):
            pad = (k - 1) // 2 * dilation
            m = nn.Conv1d(cin, cout, kernel_size=k, padding=pad, dilation=dilation)
            # Deterministic random init, then freeze.
            with torch.no_grad():
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * 0.1)
                m.bias.copy_(torch.randn(m.bias.shape, generator=g) * 0.05)
            for p in m.parameters():
                p.requires_grad_(False)
            return m

        self.net = nn.Sequential(
            conv(C.N_LEADS, 64, 7, 1), nn.ReLU(),
            conv(64, out_channels, 7, 2), nn.ReLU(),
            conv(out_channels, out_channels, 7, 4), nn.ReLU(),
        ).to(self.device).eval()
        self.out_dim = out_channels * 2  # avg-pool + max-pool concatenated

    def _normalize(self, x):
        # Per-record, per-lead z-score (ROCKET-style input normalisation).
        m = x.mean(-1, keepdim=True)
        s = x.std(-1, keepdim=True) + 1e-6
        return (x - m) / s

    def encode(self, X: np.ndarray) -> np.ndarray:
        torch = self.torch
        X = np.asarray(X, dtype=np.float32)
        embs = []
        with torch.no_grad():
            for i in range(0, len(X), self.batch_size):
                xb = torch.from_numpy(X[i:i + self.batch_size]).to(self.device)
                xb = self._normalize(xb)
                h = self.net(xb)                       # (B, Ch, L')
                avg = h.mean(-1)                        # (B, Ch)
                mx = h.max(-1).values                   # (B, Ch)
                emb = torch.cat([avg, mx], dim=-1)      # (B, 2*Ch)
                embs.append(emb.cpu().numpy())
        return np.concatenate(embs, axis=0).astype(np.float32)


# --------------------------------------------------------------------------- #
# 3. Real foundation-model template  (plug in HuBERT-ECG / ST-MEM / ECG-FM)
# --------------------------------------------------------------------------- #
class RealFMEncoder(BaseEncoder):
    """Template wrapper for a pretrained ECG foundation model.

    To turn this study into the full 'foundation-model' version, implement
    _load_model() and encode(). The only contract is:

        encode(X: np.ndarray (N, 12, L)) -> np.ndarray (N, D)

    Everything else in the pipeline (probes, corruptions, metrics) is agnostic
    to how the embedding was produced, so adding an FM is a drop-in change.

    --- Worked example: HuBERT-ECG (HuggingFace) ----------------------------
        # pip install transformers safetensors
        # The HuBERT-ECG repo (github.com/Edoardo-BS/HuBERT-ECG) publishes
        # base/large checkpoints. Load the model, run a forward pass, and
        # mean-pool the last hidden state over time:
        #
        #   from transformers import AutoModel
        #   self.model = AutoModel.from_pretrained(repo_id, trust_remote_code=True)
        #   self.model.to(self.device).eval()
        #   ...
        #   with torch.no_grad():
        #       out = self.model(xb)                 # xb: (B, 12, L) or (B, L)
        #       hidden = out.last_hidden_state       # (B, T, H)
        #       emb = hidden.mean(dim=1)             # (B, H)
        #
        # NOTE: each FM has its own expected input (sampling rate, lead order,
        # normalisation, single- vs multi-lead). Check the model card and adapt
        # _preprocess() below. Many ECG FMs expect 500 Hz; if so, resample the
        # 100 Hz PTB-XL signals first (scipy.signal.resample) or load the
        # records500/ variant.
    -------------------------------------------------------------------------
    """

    def __init__(self, name="ecg_fm", repo_id=None, expected_fs=None,
                 batch_size=64):
        self.name = name
        self.repo_id = repo_id
        self.expected_fs = expected_fs
        self.batch_size = batch_size
        self.device = get_device()
        self.model = None  # call _load_model() in your subclass

    def _load_model(self):
        raise NotImplementedError(
            "RealFMEncoder is a template. Subclass it and implement _load_model() "
            "and encode() for your chosen ECG foundation model. See the docstring "
            "for a HuBERT-ECG example, and README.md for pointers to ECG-FM and "
            "ST-MEM checkpoints."
        )

    def _preprocess(self, X: np.ndarray) -> np.ndarray:
        """Adapt PTB-XL (100 Hz, 12-lead) to the FM's expected input."""
        # Example: resample to the FM's rate if needed.
        if self.expected_fs and self.expected_fs != C.SAMPLING_RATE:
            from scipy.signal import resample
            new_len = int(X.shape[-1] * self.expected_fs / C.SAMPLING_RATE)
            X = resample(X, new_len, axis=-1)
        return X.astype(np.float32)

    def encode(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "Implement encode() in your RealFMEncoder subclass (see docstring)."
        )


# --------------------------------------------------------------------------- #
# 4. HuBERT-ECG: a real, frozen ECG foundation model
# --------------------------------------------------------------------------- #
# Reference:
#   Coppola et al., "HuBERT-ECG as a self-supervised foundation model for broad
#   and scalable cardiac application", medRxiv 2024.11.14.24317328.
#   Weights: https://huggingface.co/Edoardo-BS/hubert-ecg-small  (CC BY-NC 4.0)
#   Code:    https://github.com/Edoar-do/HuBERT-ECG
#
# The exact preprocessing below is a faithful replication of the repo's own
# utilities (hubert_ecg/utils.py :: ecg_preprocessing / apply_filter / scaling
# and hubert_ecg/dataset.py :: crop -> flatten -> decimate). Keeping it byte-for
# -byte compatible with the pretraining pipeline is the single most important
# correctness step; a wrong normalisation silently collapses AUROC to chance.
#
# Pipeline (per record), starting from the canonical (12, 1000) 100 Hz / mV
# tensor that every encoder in this study consumes:
#   1. Band-pass FIR filter 0.05-47 Hz (order = 0.3*fs), per lead   [apply_filter]
#   2. Resample to 500 Hz                                           [ecg_preprocessing]
#   3. Per-lead min-max scaling to [-1, 1]                          [scaling]
#   4. Crop a 5 s window (2500 samples @ 500 Hz)                    [ECGDataset]
#   5. Flatten the (12, 2500) window to 1-D in lead order (30000,)  [ECGDataset]
#   6. Decimate by 5  ->  6000 samples (12 leads x 500 @ 100 Hz)    [ECGDataset]
# The 6000-vector is the model's input_values. We mean-pool the last hidden
# state over time to a fixed 512-d embedding. By default we average the
# embeddings of the two non-overlapping 5 s windows (0-5 s and 5-10 s), which is
# the repo's documented test-time-augmentation scheme (dataset.return_full_length).

# The exact Hugging Face revision the study was run against (pinned for
# reproducibility; see RUN_SUMMARY.md).
HUBERT_ECG_REVISIONS = {
    "Edoardo-BS/hubert-ecg-small": "eca1c5af82da493a86a2bf0a89733234c9c3617d",
    "Edoardo-BS/hubert-ecg-base": "8ffa1ad3593366ca45f5351d75317d4ff8f14465",
}


def _hubert_apply_filter(ecg_signal: np.ndarray, band_pass, fs: int) -> np.ndarray:
    """Band-pass FIR filter -- exact port of hubert_ecg.utils.apply_filter."""
    from biosppy.signals.tools import filter_signal
    order = int(0.3 * fs)
    out, _, _ = filter_signal(
        signal=ecg_signal, ftype="FIR", band="bandpass",
        order=order, frequency=band_pass, sampling_rate=fs,
    )
    return out


def _hubert_scaling(seq: np.ndarray, smooth: float = 1e-8) -> np.ndarray:
    """Per-lead min-max scaling to [-1, 1] -- exact port of utils.scaling.

    seq: (..., 12, L). Scaling is over the last axis, independently per lead.
    """
    mn = np.min(seq, axis=-1, keepdims=True)
    mx = np.max(seq, axis=-1, keepdims=True)
    return 2.0 * (seq - mn) / (mx - mn + smooth) - 1.0


class HubertECGEncoder(BaseEncoder):
    """Frozen HuBERT-ECG foundation-model encoder.

    Contract is identical to the other encoders: encode((N, 12, L)) -> (N, D)
    with D = hidden_size = 512. The model is loaded once, all parameters are
    frozen (requires_grad=False), and every forward pass runs under
    torch.no_grad() with model.eval() -- no fine-tuning ever happens.
    """

    def __init__(self, repo_id: str = "Edoardo-BS/hubert-ecg-small",
                 revision: str | None = None, batch_size: int = 128,
                 chunk_records: int = 256, window_mode: str = "two_windows",
                 name: str | None = None):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.repo_id = repo_id
        self.revision = revision or HUBERT_ECG_REVISIONS.get(repo_id)
        self.batch_size = batch_size
        self.chunk_records = chunk_records
        assert window_mode in ("two_windows", "first", "center")
        self.window_mode = window_mode
        # e.g. "hubert_ecg_small" so cache keys / tables read cleanly.
        self.name = name or ("hubert_ecg_" + repo_id.split("/")[-1].replace("hubert-ecg-", ""))
        self.device = get_device()

        # HuBERT-ECG operates on the 100 Hz path: 5 s x 12 leads = 6000 samples.
        self.samples_5s_500hz = 2500      # 5 s @ 500 Hz, per lead
        self.decimate_factor = 5          # 500 Hz -> 100 Hz
        self.band_pass = [0.05, 47.0]

        model = AutoModel.from_pretrained(
            repo_id, revision=self.revision, trust_remote_code=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model.to(self.device)
        self.out_dim = int(model.config.hidden_size)

    # -- preprocessing ----------------------------------------------------- #
    def _to_model_windows(self, X: np.ndarray):
        """(chunk, 12, L@100Hz mV) -> list of (chunk, 6000) window inputs."""
        from scipy.signal import resample, decimate
        n, n_leads, L = X.shape
        fs = C.SAMPLING_RATE  # 100

        # 1. band-pass filter every lead of every record in one vectorised call
        Xf = _hubert_apply_filter(
            X.reshape(n * n_leads, L).astype(np.float64), self.band_pass, fs)
        Xf = Xf.reshape(n, n_leads, L)

        # 2. resample 100 Hz -> 500 Hz
        new_len = int(round(L * (500.0 / fs)))
        Xr = resample(Xf, new_len, axis=-1)

        # 3. per-lead min-max scaling to [-1, 1]
        Xs = _hubert_scaling(Xr)

        # 4. choose 5 s window(s) of 2500 samples @ 500 Hz
        w = self.samples_5s_500hz
        if self.window_mode == "two_windows":
            starts = [0, w] if Xs.shape[-1] >= 2 * w else [0]
        elif self.window_mode == "center":
            starts = [max(0, (Xs.shape[-1] - w) // 2)]
        else:  # "first"
            starts = [0]

        windows = []
        for s in starts:
            win = Xs[:, :, s:s + w]                       # (n, 12, 2500)
            if win.shape[-1] < w:                         # pad short tail crop
                win = np.pad(win, ((0, 0), (0, 0), (0, w - win.shape[-1])))
            # 5. flatten to 1-D in lead order, then 6. decimate 500->100 Hz
            flat = win.reshape(n, -1)                     # (n, 30000)
            dec = decimate(flat, self.decimate_factor, axis=-1)  # (n, 6000)
            windows.append(np.ascontiguousarray(dec, dtype=np.float32))
        return windows

    def _embed_window(self, inp: np.ndarray) -> np.ndarray:
        """(n, 6000) -> (n, D) mean-pooled last hidden state."""
        torch = self.torch
        outs = []
        with torch.no_grad():
            for i in range(0, len(inp), self.batch_size):
                xb = torch.from_numpy(inp[i:i + self.batch_size]).to(self.device)
                hidden = self.model(xb).last_hidden_state   # (b, T, D)
                emb = hidden.mean(dim=1)                     # (b, D)
                outs.append(emb.float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    def encode(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        embs = []
        for c in range(0, len(X), self.chunk_records):
            chunk = X[c:c + self.chunk_records]
            windows = self._to_model_windows(chunk)
            win_embs = [self._embed_window(w) for w in windows]   # each (n, D)
            embs.append(np.mean(win_embs, axis=0))                # average windows
        out = np.concatenate(embs, axis=0).astype(np.float32)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# --------------------------------------------------------------------------- #
# Convenience factory
# --------------------------------------------------------------------------- #
def build_default_encoders():
    """The encoders that run with zero external downloads."""
    return [HandcraftedEncoder(), RawDownsampleEncoder(), RandomConvEncoder()]
