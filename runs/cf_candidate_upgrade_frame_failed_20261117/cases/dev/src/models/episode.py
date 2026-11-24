from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.data import N_ITEMS, Histories

DAY_MS = 86_400_000


class EpisodeKNN:
    """Item-item graph from pairs a user interacted with within `window_days` of each other, cosine-normalized, top-k per item."""

    def __init__(self, window_days: float = 90.0, k: int = 100, decay_days: float | None = None):
        self.window, self.k = window_days * DAY_MS, k
        self.decay = decay_days * DAY_MS if decay_days else None
        self.S: sp.csr_matrix | None = None
        self.X: sp.csr_matrix | None = None

    def fit(self, hist: Histories) -> "EpisodeKNN":
        rows, cols, wts = [], [], []
        for it, ts in zip(hist.items, hist.times):
            if len(it) < 2:
                continue
            i, j = np.triu_indices(len(it), 1)
            dt = np.abs(ts[j] - ts[i]).astype(np.float64)
            near = dt <= self.window
            rows.append(it[i[near]])
            cols.append(it[j[near]])
            wts.append(np.exp(-dt[near] / self.decay) if self.decay else np.ones(near.sum()))
        r, c = np.concatenate(rows), np.concatenate(cols)
        C = sp.coo_matrix((np.concatenate(wts).astype(np.float32), (r, c)), shape=(N_ITEMS, N_ITEMS)).tocsr()
        C = (C + C.T).tocsr()
        deg = np.sqrt(np.asarray(C.sum(1)).ravel()) + 1e-6
        C = sp.diags(1 / deg) @ C @ sp.diags(1 / deg)
        self.S = self._topk(C.tocsr())
        self.X = (hist.csr() > 0).astype(np.float32)
        return self

    def _topk(self, C: sp.csr_matrix) -> sp.csr_matrix:
        rows, cols, vals = [], [], []
        for a in range(C.shape[0]):
            s, e = C.indptr[a], C.indptr[a + 1]
            if e == s:
                continue
            v, idx = C.data[s:e], C.indices[s:e]
            if len(v) > self.k:
                keep = np.argpartition(-v, self.k)[: self.k]
                v, idx = v[keep], idx[keep]
            rows.append(np.full(len(v), a))
            cols.append(idx)
            vals.append(v)
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=C.shape)

    def score(self, users: np.ndarray) -> np.ndarray:
        return (self.X[users] @ self.S).toarray()
