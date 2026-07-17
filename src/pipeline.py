"""
Prediction pipeline: from raw signals to cached per-condition probability matrices.

This is the only compute-heavy stage. For one dataset it:

  1. extracts (and disk-caches) clean *train* embeddings per encoder, then fits a
     single linear probe on them  (train-clean, exactly as the study requires);
  2. extracts (and caches) clean *test* embeddings and predicts;
  3. for every corruption x severity, applies the corruption to the TEST split
     only, extracts (and caches) test embeddings, and predicts.

Everything downstream -- metrics, bootstrap CIs, rank-flip probabilities, figures
-- consumes the returned probability matrices and never touches an encoder again.
Because embeddings are cached idempotently, re-running is cheap and resumable.

The encoders are frozen: each encoder does a forward pass only (model.eval(),
torch.no_grad(), requires_grad=False); no backbone is ever trained. The probe is
the only thing fit, and it is fit once, on clean training data.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import config as C
from . import corruptions, metrics
from .embedding_cache import get_embeddings
from .probes import LinearProbe


@dataclass
class PredictionSet:
    """All predictions + context needed for the analysis stage of one dataset."""
    dataset: str
    class_names: list
    Yte: np.ndarray                       # (Nte, K)
    patient_te: Optional[np.ndarray]      # (Nte,) patient ids for grouped bootstrap
    sex_te: np.ndarray                    # (Nte,)
    age_group_te: np.ndarray              # (Nte,) string bins
    preds: dict = field(default_factory=dict)          # {cond: {enc: (Nte,K)}}
    clean_results: dict = field(default_factory=dict)  # {enc: {auroc,auprc,ece}}
    clean_scores: dict = field(default_factory=dict)   # {enc: auroc}
    timing: dict = field(default_factory=dict)         # {enc: seconds}
    n_train: int = 0


def _corruption_conditions():
    """List of (cond_key, cname, sev_name, sev_val), cond_key like 'gaussian@mild'."""
    out = []
    for cname, sev_name, sev_val in corruptions.iter_corruption_configs():
        out.append((f"{cname}@{sev_name}", cname, sev_name, sev_val))
    return out


def generate_predictions(dataset: str, X: np.ndarray, Y: np.ndarray,
                         meta: pd.DataFrame, splits: dict, encoder_list,
                         verbose: bool = True) -> PredictionSet:
    tr, te = splits["train"], splits["test"]
    Xtr, Ytr = X[tr], Y[tr]
    Xte, Yte = X[te], Y[te]
    meta_te = meta.iloc[te].reset_index(drop=True)

    patient_te = (meta_te["patient_id"].to_numpy()
                  if "patient_id" in meta_te.columns else None)
    sex_te = meta_te["sex"].to_numpy()
    age_group_te = np.where(meta_te["age"].to_numpy() < C.AGE_SPLIT,
                            f"age<{C.AGE_SPLIT}", f"age>={C.AGE_SPLIT}")

    ps = PredictionSet(dataset=dataset, class_names=list(map(str, range(Y.shape[1]))),
                       Yte=Yte, patient_te=patient_te, sex_te=sex_te,
                       age_group_te=age_group_te, n_train=len(tr))

    conds = _corruption_conditions()
    # Pre-apply each corruption to the test split once (shared across encoders).
    corrupted_test = {"clean": Xte}
    for cond_key, cname, sev_name, sev_val in conds:
        corrupted_test[cond_key] = corruptions.apply_corruption(
            Xte, cname, sev_val, seed=C.SEED)

    for enc in encoder_list:
        t0 = time.time()
        if verbose:
            print(f"\n[{dataset}] encoder = {enc.name}")

        # --- probe: train once on clean train embeddings --------------------
        Etr = get_embeddings(enc, Xtr, dataset, "train", "clean", "na", verbose)
        probe = LinearProbe().fit(Etr, Ytr)

        # --- clean test -----------------------------------------------------
        Ete = get_embeddings(enc, Xte, dataset, "test", "clean", "na", verbose)
        yp = probe.predict_proba(Ete)
        ps.preds.setdefault("clean", {})[enc.name] = yp
        ps.clean_results[enc.name] = dict(
            auroc=metrics.macro_auroc(Yte, yp),
            auprc=metrics.macro_auprc(Yte, yp),
            ece=metrics.macro_ece(Yte, yp))
        ps.clean_scores[enc.name] = ps.clean_results[enc.name]["auroc"]

        # --- corruption sweep (test only) -----------------------------------
        for cond_key, cname, sev_name, sev_val in conds:
            Xc = corrupted_test[cond_key]
            Ec = get_embeddings(enc, Xc, dataset, "test", cname, sev_name, verbose)
            ps.preds.setdefault(cond_key, {})[enc.name] = probe.predict_proba(Ec)

        ps.timing[enc.name] = time.time() - t0
        if verbose:
            print(f"    clean AUROC={ps.clean_scores[enc.name]:.4f} "
                  f"({ps.timing[enc.name]:.1f}s)")

    return ps
