"""Linear probe: standardisation + one L2-regularised logistic regression per class.
The regularisation strength C is chosen on the validation split (macro AUROC),
and a per-class operating threshold (Youden J) is fixed on the same validation
split, so that test-time sensitivity/specificity reflect a pre-specified threshold."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import config as C
from .metrics import macro_auroc, youden_threshold


class LinearProbe:
    def __init__(self, c_grid=None, max_iter=3000):
        self.c_grid = c_grid or C.PROBE_C_GRID
        self.max_iter = max_iter

    def _fit_c(self, Z, Y, c):
        ms = []
        for k in range(Y.shape[1]):
            m = LogisticRegression(C=c, max_iter=self.max_iter)
            m.fit(Z, Y[:, k])
            ms.append(m)
        return ms

    def _proba(self, ms, Z):
        return np.stack([m.predict_proba(Z)[:, 1] for m in ms], 1)

    def fit(self, Etr, Ytr, Eva, Yva):
        self.scaler = StandardScaler().fit(Etr)
        Ztr, Zva = self.scaler.transform(Etr), self.scaler.transform(Eva)
        best = (-1, None, None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for c in self.c_grid:
                ms = self._fit_c(Ztr, Ytr, c)
                pva = self._proba(ms, Zva)
                auc = macro_auroc(Yva, pva)
                if auc > best[0]:
                    best = (auc, c, ms, pva)
        self.val_auroc, self.C, self.models, pva = best
        self.thresholds = np.array([youden_threshold(Yva[:, k], pva[:, k])
                                    for k in range(Yva.shape[1])])
        return self

    def predict_proba(self, E):
        return self._proba(self.models, self.scaler.transform(E))
