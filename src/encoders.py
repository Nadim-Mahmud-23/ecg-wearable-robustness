"""
Frozen feature extractors (v2).  Contract:

    enc.encode(X, present) -> (N, D) float32
        X       : (N, 12, 5000) float array, 500 Hz, mV; absent leads are zero
        present : list of lead indices actually recorded (e.g. [0] for lead I)

Every encoder applies its authors' own preprocessing at the native 500 Hz rate.
Encoders that can natively use a lead subset (ECGFounder single-lead model,
ST-MEM with lead-specific embeddings, HuBERT-ECG lead-frame pooling) use
`present`; the others see the zero-filled 12-lead tensor, which is what a
12-lead model receives when deployed on a single-lead device.

No encoder is ever trained here except the supervised xresnet1d reference,
which is trained once on the PTB-XL training folds (src/train_xresnet.py) and
then frozen like the others.
"""
from __future__ import annotations

import sys
from abc import ABC, abstractmethod

import numpy as np
from scipy.signal import butter, filtfilt, firwin, iirnotch, resample_poly, sosfiltfilt

from . import config as C
from .utils import get_device

CHUNK = 256


class BaseEncoder(ABC):
    name = "base"
    single_lead_only = False       # True -> only valid when len(present) == 1
    family = "baseline"

    @abstractmethod
    def _encode(self, X: np.ndarray, present: list) -> np.ndarray: ...

    def encode(self, X, present=None):
        present = list(range(12)) if present is None else list(present)
        outs = []
        for i in range(0, len(X), CHUNK):
            xb = np.asarray(X[i:i + CHUNK], dtype=np.float32)
            outs.append(np.asarray(self._encode(xb, present), dtype=np.float32))
        out = np.concatenate(outs, 0)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def valid_for(self, present) -> bool:
        return (len(present) == 1) if self.single_lead_only else True


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
class HandcraftedEncoder(BaseEncoder):
    """Per-lead time-domain statistics + relative band powers (12 x 11 = 132-d)."""
    name = "handcrafted"
    BANDS = [(0.0, 1.0), (1.0, 4.0), (4.0, 15.0), (15.0, 40.0), (40.0, 150.0)]

    def _encode(self, X, present):
        mean, std = X.mean(-1), X.std(-1)
        ptp = X.max(-1) - X.min(-1)
        rms = np.sqrt((X ** 2).mean(-1))
        x0 = X - mean[..., None]
        skew = (x0 ** 3).mean(-1) / (std ** 3 + 1e-8)
        kurt = (x0 ** 4).mean(-1) / (std ** 4 + 1e-8)
        freqs = np.fft.rfftfreq(X.shape[-1], 1.0 / C.FS)
        psd = np.abs(np.fft.rfft(X, axis=-1)) ** 2
        tot = psd.sum(-1) + 1e-8
        bands = [psd[..., (freqs >= lo) & (freqs < hi)].sum(-1) / tot for lo, hi in self.BANDS]
        F = [mean, std, ptp, rms, skew, kurt] + bands
        return np.concatenate([f.reshape(len(X), -1) for f in F], 1)


class RawDownsampleEncoder(BaseEncoder):
    """Flattened raw waveform decimated to 12.5 Hz (12 x 125 = 1500-d). Floor."""
    name = "raw_downsample"

    def _encode(self, X, present):
        return X[:, :, ::40].reshape(len(X), -1)


class RandomConvEncoder(BaseEncoder):
    """ROCKET-style frozen random 1-D conv stack at 100 Hz (avg+max pool, 256-d)."""
    family = "random"

    def __init__(self, seed=C.SEED, out_channels=128):
        import torch
        import torch.nn as nn
        self.torch, self.device = torch, get_device()
        self.name = "random_conv" if seed == C.SEED else f"random_conv_s{seed}"
        self.seed = seed
        g = torch.Generator().manual_seed(seed)

        def conv(cin, cout, k, d):
            m = nn.Conv1d(cin, cout, k, padding=(k - 1) // 2 * d, dilation=d)
            with torch.no_grad():
                m.weight.copy_(torch.randn(m.weight.shape, generator=g) * 0.1)
                m.bias.copy_(torch.randn(m.bias.shape, generator=g) * 0.05)
            m.requires_grad_(False)
            return m
        self.net = nn.Sequential(conv(12, 64, 7, 1), nn.ReLU(), conv(64, out_channels, 7, 2),
                                 nn.ReLU(), conv(out_channels, out_channels, 7, 4),
                                 nn.ReLU()).to(self.device).eval()

    def _encode(self, X, present):
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(X).to(self.device)
            x = torch.nn.functional.avg_pool1d(x, 5)                    # 500 -> 100 Hz
            x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)
            h = self.net(x)
            return torch.cat([h.mean(-1), h.amax(-1)], -1).cpu().numpy()


# --------------------------------------------------------------------------- #
# HuBERT-ECG (Coppola et al. 2024) -- exact port of the repository pipeline
# --------------------------------------------------------------------------- #
class HubertECGEncoder(BaseEncoder):
    """Frozen HuBERT-ECG, mean-pooled last hidden state, two 5 s windows averaged.

    Pipeline (hubert_ecg/utils.py::ecg_preprocessing + dataset.py):
      FIR band-pass 0.05-47 Hz (order 0.3*fs, zero-phase, as biosppy.filter_signal)
      -> (already 500 Hz) -> per-lead min-max scaling to [-1, 1]
      -> 5 s window (12 x 2500) -> flatten in lead order -> decimate x5 -> 6000.

    missing_mode controls absent (zeroed) leads, which the repo's min-max scaling
    maps to a constant -1:
      "repo"     : unchanged repository behaviour (absent leads = -1)
      "zero"     : absent leads set to 0 after scaling
      "leadpool" : repository input, but mean-pool only the frames that cover the
                   present leads (the flattened input is lead-ordered)
    """
    family = "foundation"

    def __init__(self, repo_id="Edoardo-BS/hubert-ecg-small", missing_mode="repo",
                 batch_size=64):
        import torch
        from transformers import AutoModel
        self.torch, self.device, self.bs = torch, get_device(), batch_size
        size = repo_id.split("-")[-1]
        self.name = f"hubert_{size}" + ("" if missing_mode == "repo" else f"_{missing_mode}")
        self.missing_mode = missing_mode
        self.repo_id = repo_id
        self.revision = C.HUBERT_REVISIONS[repo_id]
        m = AutoModel.from_pretrained(repo_id, revision=self.revision, trust_remote_code=True)
        m.eval().requires_grad_(False)
        self.model = m.to(self.device)
        order = int(0.3 * C.FS)
        order += order % 2 == 0
        self.fir = firwin(numtaps=order, cutoff=[0.05 / (C.FS / 2), 47.0 / (C.FS / 2)],
                          pass_zero=False)

    def _windows(self, X, present):
        from scipy.signal import decimate
        Xf = filtfilt(self.fir, [1.0], X.astype(np.float64), axis=-1)
        mn, mx = Xf.min(-1, keepdims=True), Xf.max(-1, keepdims=True)
        Xs = 2.0 * (Xf - mn) / (mx - mn + 1e-8) - 1.0
        if self.missing_mode == "zero":
            absent = [i for i in range(12) if i not in present]
            Xs[:, absent, :] = 0.0
        wins = []
        for s in (0, 2500):
            flat = Xs[:, :, s:s + 2500].reshape(len(X), -1)
            wins.append(np.ascontiguousarray(decimate(flat, 5, axis=-1), dtype=np.float32))
        return wins

    def _encode_both(self, X, present):
        """Return (mean over all frames, mean over present-lead frames) from ONE
        forward pass; the two only differ in pooling."""
        torch = self.torch
        full, lp = [], []
        for w in self._windows(X, present):
            of, ol = [], []
            with torch.no_grad():
                for i in range(0, len(w), self.bs):
                    h = self.model(torch.from_numpy(w[i:i + self.bs]).to(self.device)).last_hidden_state
                    of.append(h.mean(1).float().cpu().numpy())
                    if len(present) < 12:
                        T = h.shape[1]
                        idx = sorted({t for k in present
                                      for t in range(int(np.floor(k * T / 12)),
                                                     int(np.ceil((k + 1) * T / 12)))})
                        ol.append(h[:, idx, :].mean(1).float().cpu().numpy())
                    else:
                        ol.append(of[-1])
            full.append(np.concatenate(of))
            lp.append(np.concatenate(ol))
        return np.mean(full, 0), np.mean(lp, 0)

    def _encode(self, X, present):
        f, l = self._encode_both(X, present)
        return l if self.missing_mode == "leadpool" else f

    def encode_both(self, X, present):
        """Chunked (repo-pooled, lead-pooled) embeddings; valid for missing_mode='repo'."""
        assert self.missing_mode == "repo"
        present = list(present)
        F_, L_ = [], []
        for i in range(0, len(X), CHUNK):
            f, l = self._encode_both(np.asarray(X[i:i + CHUNK], dtype=np.float32), present)
            F_.append(f); L_.append(l)
        clean = lambda a: np.nan_to_num(np.concatenate(a).astype(np.float32), nan=0.0,
                                        posinf=0.0, neginf=0.0)
        return clean(F_), clean(L_)


# --------------------------------------------------------------------------- #
# ECGFounder (Li et al., NEJM AI 2025) -- 12-lead and single-lead checkpoints
# --------------------------------------------------------------------------- #
def _ecgfounder_preprocess(X):
    """Exact port of ECGFounder util.filter_bandpass + z-score (fs = 500)."""
    b, a = iirnotch(50, 30, C.FS)
    X = filtfilt(b, a, X.astype(np.float64), axis=-1)
    b, a = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=C.FS)
    X = filtfilt(b, a, X, axis=-1)
    k = int(0.4 * C.FS) + 1
    k += k % 2 == 0
    # exact scipy.signal.medfilt (zero-padded edges) via a fast moving median
    import bottleneck as bn
    p = k // 2
    base = bn.move_median(np.pad(X, ((0, 0), (0, 0), (p, p))), window=k, axis=-1)[..., k - 1:]
    X = X - base
    mu = X.mean(axis=(1, 2), keepdims=True)
    sd = X.std(axis=(1, 2), keepdims=True)
    return ((X - mu) / (sd + 1e-8)).astype(np.float32)


class ECGFounderEncoder(BaseEncoder):
    family = "foundation"

    def __init__(self, n_leads=12, batch_size=64):
        import torch
        sys.path.insert(0, str(C.THIRD_PARTY / "ECGFounder"))
        from net1d import Net1D
        self.torch, self.device, self.bs = torch, get_device(), batch_size
        self.n_leads = n_leads
        self.single_lead_only = n_leads == 1
        self.name = "ecgfounder_12lead" if n_leads == 12 else "ecgfounder_1lead"
        m = Net1D(in_channels=n_leads, base_filters=64, ratio=1,
                  filter_list=[64, 160, 160, 400, 400, 1024, 1024],
                  m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2,
                  groups_width=16, verbose=False, use_bn=False, use_do=False,
                  n_classes=150, return_features=True)
        pth = C.ECGFOUNDER_12 if n_leads == 12 else C.ECGFOUNDER_1
        sd = torch.load(pth, map_location="cpu", weights_only=False)["state_dict"]
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not [k for k in missing if not k.startswith("dense")], missing
        m.eval().requires_grad_(False)
        self.model = m.to(self.device)

    def _encode(self, X, present):
        torch = self.torch
        Xin = X[:, present[:1], :] if self.n_leads == 1 else X
        Xp = _ecgfounder_preprocess(Xin)
        outs = []
        with torch.no_grad():
            for i in range(0, len(Xp), self.bs):
                _, feat = self.model(torch.from_numpy(Xp[i:i + self.bs]).to(self.device))
                outs.append(feat.float().cpu().numpy())
        return np.concatenate(outs)


# --------------------------------------------------------------------------- #
# ST-MEM (Na et al., ICLR 2024)
# --------------------------------------------------------------------------- #
class STMEMEncoder(BaseEncoder):
    """Frozen ST-MEM ViT-B encoder (repo eval pipeline: 250 Hz, HP 0.67 / LP 40 Hz
    5th-order Butterworth, three 9 s crops, per-crop standardisation, mean of the
    encoder output over leads and patches, crops averaged).

    native=True feeds only the present leads with their own lead embeddings
    (ST-MEM's lead-indicating design); native=False feeds the zero-filled 12 leads.
    """
    family = "foundation"

    def __init__(self, native=True, batch_size=32):
        import torch
        sys.path.insert(0, str(C.THIRD_PARTY / "ST-MEM"))
        from models.encoder.st_mem_vit import st_mem_vit_base
        self.torch, self.device, self.bs = torch, get_device(), batch_size
        self.native = native
        self.name = "st_mem" if native else "st_mem_zerofill"
        m = st_mem_vit_base(num_leads=12, num_classes=None)
        ck = torch.load(C.STMEM_ENCODER, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not [k for k in missing if not k.startswith("head")], missing
        m.eval().requires_grad_(False)
        self.model = m.to(self.device)
        self.hp = butter(5, 0.67, btype="highpass", fs=250, output="sos")
        self.lp = butter(5, 40, btype="lowpass", fs=250, output="sos")

    def _forward(self, x, lead_idx):
        """ST_MEM_ViT.forward_encoding restricted to the given lead embeddings."""
        torch = self.torch
        from einops import rearrange
        m = self.model
        xe = m.to_patch_embedding(x)
        b, nl, n, _ = xe.shape
        xe = xe + m.pos_embedding[:, 1:n + 1, :].unsqueeze(1)
        sep = m.sep_embedding[None, None, None, :]
        ls = sep.expand(b, nl, -1, -1) + m.pos_embedding[:, :1, :].unsqueeze(1)
        rs = sep.expand(b, nl, -1, -1) + m.pos_embedding[:, -1:, :].unsqueeze(1)
        xe = torch.cat([ls, xe, rs], dim=2)
        le = torch.stack([m.lead_embeddings[i] for i in lead_idx]).unsqueeze(0)
        xe = xe + le.unsqueeze(2).expand(b, -1, n + 2, -1)
        xe = rearrange(xe, "b c n p -> b (c n) p")
        for i in range(m.depth):
            xe = getattr(m, f"block{i}")(xe)
        xe = rearrange(xe, "b (c n) p -> b c n p", c=nl)[:, :, 1:-1, :]
        return m.norm(xe.mean(dim=(1, 2)))

    def _encode(self, X, present):
        torch = self.torch
        leads = present if self.native else list(range(12))
        x = resample_poly(X[:, leads, :].astype(np.float64), 1, 2, axis=-1)   # 250 Hz
        x = sosfiltfilt(self.lp, sosfiltfilt(self.hp, x, axis=-1), axis=-1)
        # centre 9 s crop (the repo's eval averages three crops; one crop is used
        # here for compute reasons -- see Methods)
        crops = [x[..., 125:125 + 2250]]
        embs = []
        for cr in crops:
            cr = (cr - cr.mean(axis=(1, 2), keepdims=True)) / (cr.std(axis=(1, 2), keepdims=True) + 1e-8)
            cr = cr.astype(np.float32)
            outs = []
            with torch.no_grad():
                for i in range(0, len(cr), self.bs):
                    outs.append(self._forward(torch.from_numpy(cr[i:i + self.bs]).to(self.device),
                                              leads).float().cpu().numpy())
            embs.append(np.concatenate(outs))
        return np.mean(embs, 0)


# --------------------------------------------------------------------------- #
# Supervised reference: xresnet1d50 trained on PTB-XL (see src/train_xresnet.py)
# --------------------------------------------------------------------------- #
class XResNetEncoder(BaseEncoder):
    family = "supervised"

    def __init__(self, seed=C.SEED):
        import torch
        from .xresnet import xresnet1d50
        self.torch, self.device = torch, get_device()
        self.name = "xresnet1d50" if seed == C.SEED else f"xresnet1d50_s{seed}"
        ck = torch.load(C.WEIGHTS_DIR / f"xresnet1d50_ptbxl_s{seed}.pt", map_location="cpu",
                        weights_only=False)
        m = xresnet1d50(c_in=12, n_out=len(C.SUPERCLASSES))
        m.load_state_dict(ck["state_dict"])
        m.eval().requires_grad_(False)
        self.model = m.to(self.device)
        self.mu = ck["mu"].astype(np.float32)     # per-lead train mean/std (100 Hz)
        self.sd = ck["sd"].astype(np.float32)

    def _encode(self, X, present):
        torch = self.torch
        x = X.reshape(len(X), 12, -1, 5).mean(-1)                   # 500 -> 100 Hz
        x = (x - self.mu[None, :, None]) / self.sd[None, :, None]
        absent = [i for i in range(12) if i not in present]
        x[:, absent, :] = 0.0
        feats = []
        with torch.no_grad():
            xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device)
            for s in range(0, 1000 - 250 + 1, 125):                  # 2.5 s windows, 50% overlap
                feats.append(self.model.features(xt[..., s:s + 250]).cpu().numpy())
        return np.mean(feats, 0)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def build(name: str) -> BaseEncoder:
    if name == "handcrafted":
        return HandcraftedEncoder()
    if name == "raw_downsample":
        return RawDownsampleEncoder()
    if name.startswith("random_conv"):
        return RandomConvEncoder(seed=int(name.split("_s")[1]) if "_s" in name else C.SEED)
    if name.startswith("hubert_"):
        parts = name.split("_")
        mode = parts[2] if len(parts) > 2 else "repo"
        return HubertECGEncoder(f"Edoardo-BS/hubert-ecg-{parts[1]}", missing_mode=mode)
    if name == "ecgfounder_12lead":
        return ECGFounderEncoder(12)
    if name == "ecgfounder_1lead":
        return ECGFounderEncoder(1)
    if name in ("st_mem", "st_mem_zerofill"):
        return STMEMEncoder(native=(name == "st_mem"))
    if name.startswith("xresnet1d50"):
        return XResNetEncoder(seed=int(name.split("_s")[1]) if "_s" in name else C.SEED)
    raise KeyError(name)
