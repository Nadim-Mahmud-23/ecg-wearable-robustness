"""
Idempotent, on-disk cache for frozen-encoder embeddings.

Embedding extraction (especially the HuBERT-ECG foundation model) is the only
expensive step in the whole study; every downstream operation -- probe fitting,
metrics, bootstrap, figures -- runs on cached fixed-length vectors and is cheap.

Cache key
---------
    embeddings/{dataset}__{split}__{corruption}__{severity}__{encoder}.npy

* dataset    : "ptbxl" | "chapman"
* split      : "train" | "test" (probes are trained on clean train only)
* corruption : "clean" for the uncorrupted signal, else the corruption name
* severity   : "na" for clean, else the severity level ("mild"/.../"applied")
* encoder    : encoder.name  (includes the seed for random_conv variants, e.g.
               "random_conv_s7", so multi-seed runs never collide)

Extraction is idempotent: if the .npy already exists it is loaded and the
encoder is never called. Delete the file (or the whole embeddings/ dir) to force
re-extraction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config as C


def _safe(token: str) -> str:
    return str(token).replace("/", "-").replace("__", "_")


def embedding_path(dataset: str, split: str, corruption: str,
                   severity: str, encoder_name: str) -> Path:
    fname = "__".join([_safe(dataset), _safe(split), _safe(corruption),
                       _safe(severity), _safe(encoder_name)]) + ".npy"
    return C.EMBEDDINGS_DIR / fname


def get_embeddings(encoder, X: np.ndarray, dataset: str, split: str,
                   corruption: str = "clean", severity: str = "na",
                   verbose: bool = True) -> np.ndarray:
    """Return cached embeddings for (dataset, split, corruption, severity, encoder).

    If the cache file exists it is returned unchanged; otherwise ``encoder.encode(X)``
    is run once and the result is written to disk before being returned.
    ``X`` must already be the (possibly-corrupted) signal that the key describes.
    """
    path = embedding_path(dataset, split, corruption, severity, encoder.name)
    if path.exists():
        if verbose:
            print(f"    [cache hit ] {path.name}")
        return np.load(path)
    if verbose:
        print(f"    [extracting] {path.name}  (X={X.shape})")
    emb = np.asarray(encoder.encode(X), dtype=np.float32)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:      # file handle -> np.save won't re-append ".npy"
        np.save(f, emb)
    tmp.replace(path)   # atomic: a half-written file never looks like a cache hit
    return emb


def is_cached(dataset: str, split: str, corruption: str,
              severity: str, encoder_name: str) -> bool:
    return embedding_path(dataset, split, corruption, severity, encoder_name).exists()
