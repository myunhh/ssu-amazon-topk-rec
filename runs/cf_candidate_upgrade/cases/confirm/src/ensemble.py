from __future__ import annotations

import itertools
import json
from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

from src.metrics import recall_at_k, topk_from_scores


def zscore_unseen(sc: np.ndarray, seen: sp.csr_matrix) -> np.ndarray:
    sc = sc.astype(np.float32).copy()
    rows = np.repeat(np.arange(sc.shape[0]), np.diff(seen.indptr))
    sc[rows, seen.indices] = np.nan
    mu, sd = np.nanmean(sc, axis=1, keepdims=True), np.nanstd(sc, axis=1, keepdims=True) + 1e-6
    out = (sc - mu) / sd
    out[rows, seen.indices] = 0.0
    return out


def combined_fn(scorers, weights: Sequence[float], X: sp.csr_matrix):
    def fn(users: np.ndarray) -> np.ndarray:
        seen = X[users]
        return sum(w * zscore_unseen(s.score(users), seen) for s, w in zip(scorers, weights) if w != 0)

    return fn


def grid_search_weights(
    scorers, X: sp.csr_matrix, gt: Sequence[np.ndarray], users: np.ndarray, grid: Sequence[float], n_users: int
) -> list[float]:
    sub = np.sort(np.random.default_rng(0).choice(users, n_users, replace=False))
    seen = X[sub]
    cache = [zscore_unseen(s.score(sub), seen) for s in scorers]
    best_r, best_w = -1.0, [1.0] * len(scorers)
    tried: set[tuple[float, ...]] = set()
    for combo in itertools.product(grid, repeat=len(scorers)):
        total = sum(combo)
        if combo[0] == 0 or total == 0:
            continue
        key = tuple(round(w / total, 6) for w in combo)
        if key in tried:
            continue
        tried.add(key)
        sc = sum(w * c for w, c in zip(combo, cache))
        tk = topk_from_scores(lambda ub, sc=sc: sc[np.searchsorted(sub, ub)], sub, X)
        r = recall_at_k(tk, [gt[u] for u in sub])
        print(json.dumps({"weights": combo, "recall20_subset": r}), flush=True)
        if r > best_r:
            best_r, best_w = r, list(combo)
    return best_w
