"""
Idempotent embedding extraction.  Cache key:
    embeddings/{dataset}__{split}__{condition}__{encoder}.npy   (float16)

Required keys per dataset (ptbxl, chapman):
    train, val : clean, leadI, leadII            (probe fitting: naive + matched)
    test       : clean, every noise condition, every lead/composite condition
CinC 2017 : test only, condition "leadI" (the device's single lead).

Encoder variants that only differ from a parent in how ABSENT leads are handled
(hubert_*_zero / _leadpool, st_mem_native) alias the parent's cache for
conditions in which all 12 leads are present.

Usage:  python -m src.extract --datasets ptbxl chapman cinc --encoders hubert_small ...
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from . import config as C
from . import corruptions as K
from . import data as D
from .encoders import build

ALIAS_PARENT = {"hubert_small_zero": "hubert_small", "hubert_small_leadpool": "hubert_small"}
LEAD_ONLY = {"ecgfounder_1lead"}            # meaningless on 12-lead input


def path(dataset, split, cond, enc):
    return C.EMBEDDINGS_DIR / f"{dataset}__{split}__{cond.replace('/', '-')}__{enc}.npy"


def load(dataset, split, cond, enc):
    p = path(dataset, split, cond, enc)
    if not p.exists() and enc in ALIAS_PARENT and len(K.present_leads(cond)) == 12:
        p = path(dataset, split, cond, ALIAS_PARENT[enc])
    return np.load(p).astype(np.float32)


def exists(dataset, split, cond, enc):
    if path(dataset, split, cond, enc).exists():
        return True
    return (enc in ALIAS_PARENT and len(K.present_leads(cond)) == 12
            and path(dataset, split, cond, ALIAS_PARENT[enc]).exists())


def required(dataset, enc_name=None):
    """(split, condition) keys an encoder needs.  Noise-grid conditions are only
    computed for C.GRID_ENCODERS; the lead-handling variants and ST-MEM are
    evaluated on clean, lead/composite and device conditions."""
    if dataset == "cinc":
        return [("test", "leadI")]
    req = [(s, c) for s in ("train", "val") for c in ("clean", "leadI", "leadII")]
    test = ["clean"] + K.lead_conditions()
    if enc_name is None or any(enc_name == g for g in C.GRID_ENCODERS):
        test += K.noise_conditions()
    return req + [("test", c) for c in test]


def probe_train_index(dataset, n_train):
    """Fixed random subset (C.PROBE_TRAIN_N) of the training split used to fit probes."""
    p = C.DATA_PROCESSED / f"{dataset}_probe_train_idx.npy"
    if p.exists():
        return np.load(p)
    rng = np.random.default_rng(C.SEED)
    idx = np.sort(rng.choice(n_train, size=min(C.PROBE_TRAIN_N, n_train), replace=False))
    np.save(p, idx)
    return idx


def applicable(enc_name, cond):
    n = len(K.present_leads(cond))
    if enc_name in LEAD_ONLY and n != 1:
        return False
    if enc_name in ALIAS_PARENT and n == 12:
        return False                     # served by the parent's cache
    return True


def _dataset_arrays(dataset):
    if dataset == "cinc":
        X1, Y, meta = D.load_cinc2017()
        X = np.zeros((len(X1), 12, C.SIGNAL_LENGTH), dtype=np.float16)
        X[:, 0] = X1[:, 0]
        return {"test": X}
    X, Y, meta = D.LOADERS[dataset]()
    sp = D.get_splits(meta)
    sp["train"] = sp["train"][probe_train_index(dataset, len(sp["train"]))]
    return {k: np.asarray(X[np.sort(v)]) for k, v in sp.items()}


def _save(p, emb):
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, emb.astype(np.float16))
    tmp.replace(p)


def run(datasets, encoders, verbose=True):
    """Condition-major loop: each (split, condition) signal set is built once and
    passed through every encoder that still needs it (one copy of the data in
    memory, all models resident)."""
    built = {}
    for ds in datasets:
        keys = []
        for en in encoders:
            for k in required(ds, en):
                if k not in keys:
                    keys.append(k)
        arrs = None
        for s_, c in keys:
            need = [en for en in encoders if (s_, c) in required(ds, en)
                    and applicable(en, c) and not exists(ds, s_, c, en)]
            if not need:
                continue
            if arrs is None:
                arrs = _dataset_arrays(ds)
            t0 = time.time()
            Xc = arrs[s_] if ds == "cinc" else K.apply_condition(arrs[s_], c)
            t_corr = time.time() - t0
            # HuBERT repo + lead-pooled variants share one forward pass
            paired = "hubert_small" in need and "hubert_small_leadpool" in need
            if paired:
                need = [en for en in need if en != "hubert_small_leadpool"]
            for en in need:
                if en not in built:
                    built[en] = build(en)
                t1 = time.time()
                if paired and en == "hubert_small":
                    emb, emb_lp = built[en].encode_both(Xc, K.present_leads(c))
                    _save(path(ds, s_, c, "hubert_small_leadpool"), emb_lp)
                else:
                    emb = built[en].encode(Xc, K.present_leads(c))
                _save(path(ds, s_, c, en), emb)
                if verbose:
                    print(f"[{ds}] {s_:5s} {c:22s} {en:22s} {emb.shape} "
                          f"{len(Xc) / (time.time() - t1):6.0f} rec/s", flush=True)
            if verbose:
                print(f"[{ds}] {s_} {c}: corruption {t_corr:.1f}s, total {time.time() - t0:.0f}s",
                      flush=True)
            del Xc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ptbxl", "chapman", "cinc"])
    ap.add_argument("--encoders", nargs="+", required=True)
    a = ap.parse_args()
    run(a.datasets, a.encoders)
