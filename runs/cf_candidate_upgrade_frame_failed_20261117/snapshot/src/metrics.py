from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import scipy.sparse as sp


def recall_at_k(topk: np.ndarray, gt: Sequence[np.ndarray], k: int = 20) -> float:
    """sum_u |TopK_u ∩ GT_u| / sum_u min(|GT_u|, K), over users with non-empty GT."""
    hits = denom = 0
    for rec, g in zip(topk, gt):
        if len(g) == 0:
            continue
        hits += len(np.intersect1d(rec[:k], g, assume_unique=True))
        denom += min(len(g), k)
    return hits / denom


def ndcg_at_k(topk: np.ndarray, gt: Sequence[np.ndarray], k: int = 20) -> float:
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    tot, n = 0.0, 0
    for rec, g in zip(topk, gt):
        if len(g) == 0:
            continue
        rel = np.isin(rec[:k], g)
        tot += (rel * disc).sum() / disc[: min(len(g), k)].sum()
        n += 1
    return tot / n


def topk_from_scores(
    score_fn: Callable[[np.ndarray], np.ndarray],
    users: np.ndarray,
    exclude: sp.csr_matrix,
    k: int = 20,
    batch: int = 2048,
) -> np.ndarray:
    out = np.empty((len(users), k), dtype=np.int64)
    for s in range(0, len(users), batch):
        ub = users[s : s + batch]
        sc = np.asarray(score_fn(ub), dtype=np.float32).copy()
        ex = exclude[ub]
        sc[np.repeat(np.arange(len(ub)), np.diff(ex.indptr)), ex.indices] = -np.inf
        part = np.argpartition(-sc, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sc, part, axis=1), axis=1)
        out[s : s + batch] = np.take_along_axis(part, order, axis=1)
    return out
