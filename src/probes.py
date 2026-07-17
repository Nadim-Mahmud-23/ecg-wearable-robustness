"""
Linear probe on top of frozen embeddings.

A probe is just standardisation + one logistic regression per diagnostic
superclass (multi-label). It trains in seconds on cached embeddings, which is
what keeps the whole study inside a laptop time budget. The probe is trained
ONCE on clean training embeddings, then evaluated on clean and corrupted test
embeddings -- exactly the right design for measuring robustness to deployment
shift (train clean, test shifted).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class LinearProbe:
    def __init__(self, C_reg: float = 1.0, max_iter: int = 1000):
        self.C_reg = C_reg
        self.max_iter = max_iter
        self.scaler = StandardScaler()
        self.models = []          # one per label (or None if single-class)
        self.constant_prob = []   # fallback prevalence for single-class labels

    def fit(self, emb: np.ndarray, Y: np.ndarray) -> "LinearProbe":
        Z = self.scaler.fit_transform(emb)
        n_labels = Y.shape[1]
        self.models = []
        self.constant_prob = []
        for k in range(n_labels):
            yk = Y[:, k].astype(int)
            if yk.min() == yk.max():
                # Degenerate label in this split: predict its prevalence.
                self.models.append(None)
                self.constant_prob.append(float(yk.mean()))
            else:
                m = LogisticRegression(C=self.C_reg, max_iter=self.max_iter)
                m.fit(Z, yk)
                self.models.append(m)
                self.constant_prob.append(None)
        return self

    def predict_proba(self, emb: np.ndarray) -> np.ndarray:
        Z = self.scaler.transform(emb)
        n = Z.shape[0]
        probs = np.zeros((n, len(self.models)), dtype=np.float32)
        for k, m in enumerate(self.models):
            if m is None:
                probs[:, k] = self.constant_prob[k]
            else:
                probs[:, k] = m.predict_proba(Z)[:, 1]
        return probs
