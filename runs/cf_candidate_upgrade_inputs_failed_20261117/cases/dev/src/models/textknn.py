from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class TextKNN:
    """Item-item content CF: S_ij = max(cos(e_i, e_j), 0)^p kept for each item's top-k text neighbors, scores = X S."""

    def __init__(self, emb: np.ndarray, k: int = 100, p: float = 6.0, block: int = 2048):
        E = emb.astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
        n = len(E)
        rows, cols, vals = [], [], []
        for s in range(0, n, block):
            S = E[s : s + block] @ E.T
            S[np.arange(len(S)), np.arange(s, s + len(S))] = -1.0
            idx = np.argpartition(-S, k, axis=1)[:, :k]
            rows.append(np.repeat(np.arange(s, s + len(S)), k))
            cols.append(idx.ravel())
            vals.append((np.maximum(np.take_along_axis(S, idx, axis=1), 0.0) ** p).ravel())
        self.S = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.X: sp.csr_matrix | None = None

    def fit(self, X: sp.csr_matrix) -> "TextKNN":
        self.X = (X > 0).astype(np.float32).tocsr()
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return (self.X[users] @ self.S).toarray()
