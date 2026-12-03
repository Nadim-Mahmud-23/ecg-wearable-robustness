"""Train the supervised xresnet1d50 reference on PTB-XL folds 1-8 (12-lead, 100 Hz,
2.5 s random crops, BCE), select the epoch by fold-9 macro AUROC on sliding-window
predictions, and save it.  Usage:  python -m src.train_xresnet --seed 1234
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from . import config as C
from .data import load_ptbxl, get_splits
from .utils import get_device, set_seed
from .xresnet import xresnet1d50


def _to100(X):
    return np.asarray(X, dtype=np.float32).reshape(len(X), 12, -1, 5).mean(-1)


def _predict(model, X, dev):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(X[i:i + 256]).to(dev)
            p = torch.stack([torch.sigmoid(model(xb[..., s:s + 250]))
                             for s in range(0, 751, 125)]).mean(0)
            outs.append(p.cpu().numpy())
    return np.concatenate(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    set_seed(args.seed)
    dev = get_device()
    X, Y, meta = load_ptbxl()
    sp = get_splits(meta)
    Xtr, Xva = _to100(X[sp["train"]]), _to100(X[sp["val"]])
    Ytr, Yva = Y[sp["train"]].astype(np.float32), Y[sp["val"]]
    mu = Xtr.mean(axis=(0, 2))
    sd = Xtr.std(axis=(0, 2)) + 1e-6
    Xtr = (Xtr - mu[None, :, None]) / sd[None, :, None]
    Xva = (Xva - mu[None, :, None]) / sd[None, :, None]

    model = xresnet1d50(12, Y.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    bs = 128
    steps = args.epochs * int(np.ceil(len(Xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, total_steps=steps)
    lossf = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(args.seed)
    Xtr_t = torch.from_numpy(Xtr)
    Ytr_t = torch.from_numpy(Ytr)
    best, best_state = -1, None
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            st = rng.integers(0, 1000 - 250 + 1, size=len(idx))
            gi = torch.from_numpy(st[:, None] + np.arange(250)[None, :])        # (b, 250)
            xb = torch.take_along_dim(Xtr_t[idx], gi[:, None, :].expand(-1, 12, -1), dim=2).to(dev)
            loss = lossf(model(xb), Ytr_t[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        pva = _predict(model, Xva, dev)
        auc = np.mean([roc_auc_score(Yva[:, k], pva[:, k]) for k in range(Yva.shape[1])])
        print(f"epoch {ep:02d} loss {loss.item():.4f} val macroAUROC {auc:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if auc > best:
            best = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    out = C.WEIGHTS_DIR / f"xresnet1d50_ptbxl_s{args.seed}.pt"
    torch.save({"state_dict": best_state, "mu": mu, "sd": sd, "val_auroc": best,
                "epochs": args.epochs, "seed": args.seed}, out)
    print(f"saved {out} (best val macro AUROC {best:.4f})")


if __name__ == "__main__":
    main()
