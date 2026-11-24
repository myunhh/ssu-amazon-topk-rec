from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from src.data import Histories
from src.new_baselines.common import popularity, rank_unseen, ranked


class ItemKNN:
    def __init__(self, histories: Histories, n_items: int, neighbors: int = 100, shrink: float = 0):
        if neighbors < 1 or not np.isfinite(shrink) or shrink < 0:
            raise ValueError("neighbors must be positive and shrink finite/nonnegative")
        self.histories = histories
        self.X = (histories.csr(n_items) > 0).astype(np.float32).tocsr()
        self.popularity = np.asarray(self.X.sum(axis=0)).ravel()
        norms = np.sqrt(self.popularity)
        item_users = self.X.T.tocsr()
        rows, columns, values = [], [], []
        for start in range(0, n_items, 512):
            gram = (item_users[start : start + 512] @ self.X).tocsr()
            gram.sort_indices()
            for offset in range(gram.shape[0]):
                item = start + offset
                lo, hi = gram.indptr[offset : offset + 2]
                ids, counts = gram.indices[lo:hi], gram.data[lo:hi]
                keep = (ids != item) & (counts > 0)
                ids, counts = ids[keep], counts[keep]
                similarity = counts / (norms[item] * norms[ids] + shrink)
                selected = ranked(ids, similarity, neighbors)
                rows.append(np.full(len(selected), item, dtype=np.int32))
                columns.append(selected)
                values.append(similarity[np.searchsorted(ids, selected)])
        self.S = sp.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(n_items, n_items), dtype=np.float32,
        )

    def score(self, users: np.ndarray) -> np.ndarray:
        scores = (self.X[users] @ self.S).toarray()
        cold = np.diff(self.X.indptr)[users] == 0
        scores[cold] = self.popularity
        return scores

    def recommend(self, users: np.ndarray, k: int) -> np.ndarray:
        output = np.empty((len(users), k), dtype=np.int64)
        for start in range(0, len(users), 256):
            batch = users[start : start + 256]
            for offset, (user, scores) in enumerate(zip(batch, self.score(batch), strict=True)):
                output[start + offset] = rank_unseen(scores, self.histories.items[user], k)
        return output


def quotas(k: int, weights: tuple[int, ...]) -> np.ndarray:
    exact = k * np.asarray(weights, dtype=np.float64) / sum(weights)
    result = np.floor(exact).astype(np.int64)
    remaining = k - int(result.sum())
    order = np.argsort(-(exact - result), kind="stable")
    result[order[:remaining]] += 1
    return result


class TGH:
    """Observed-only TGH adaptation: supplied embeddings, unseen-only semantic padding."""

    def __init__(self, histories: Histories, embeddings: np.ndarray, variant: int, alpha: float = 0.5):
        if variant not in (1, 2) or not np.isfinite(alpha) or alpha < 0:
            raise ValueError("TGH requires variant 1/2 and finite nonnegative alpha")
        if embeddings.ndim != 2 or min(embeddings.shape) < 1 or not np.isfinite(embeddings).all():
            raise ValueError("embeddings must be a finite nonempty matrix")
        self.histories, self.variant, self.alpha = histories, variant, alpha
        self.embeddings = np.array(embeddings, dtype=np.float32, copy=True)
        norm = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.embeddings /= np.maximum(norm, 1e-8)
        self.n_items = len(embeddings)
        self.popularity = popularity(histories, self.n_items)
        pairs = [items for items in histories.items if len(items) > 1]
        sources = np.concatenate([items[:-1] for items in pairs]) if pairs else np.empty(0, dtype=np.int64)
        targets = np.concatenate([items[1:] for items in pairs]) if pairs else np.empty(0, dtype=np.int64)
        self.edges = sp.csr_matrix(
            (np.ones(len(sources), dtype=np.float32), (sources, targets)),
            shape=(self.n_items, self.n_items),
        )
        self.edges.sort_indices()
        self.edge_weights = self.edges.copy()
        self.edge_weights.data = np.log1p(self.edge_weights.data)
        for item in range(self.n_items):
            lo, hi = self.edge_weights.indptr[item : item + 2]
            if lo != hi:
                self.edge_weights.data[lo:hi] /= self.edge_weights.data[lo:hi].max()
        self.last = np.array([items[-1] if len(items) else -1 for items in histories.items])
        self.previous = np.array([items[-2] if len(items) > 1 else -1 for items in histories.items])
        self.rings = lru_cache(maxsize=128)(self._build_rings)

    def _build_rings(self, source: int) -> tuple[np.ndarray, ...]:
        visited = np.zeros(self.n_items, dtype=bool)
        visited[source] = True
        frontier = np.array([source], dtype=np.int64)
        rings = []
        for _ in range(3 if self.variant == 1 else 2):
            neighbors = [
                self.edges.indices[self.edges.indptr[item] : self.edges.indptr[item + 1]]
                for item in frontier
            ]
            reached = np.unique(np.concatenate(neighbors)) if neighbors else np.empty(0, dtype=np.int64)
            frontier = reached[~visited[reached]]
            visited[frontier] = True
            rings.append(frontier)
        return tuple(rings)

    def _source_picks(
        self, source: int, scores: np.ndarray, seen: np.ndarray, budgets: np.ndarray,
    ) -> list[int]:
        total = int(budgets.sum())
        if not total:
            return []
        excluded = np.zeros(self.n_items, dtype=bool)
        excluded[seen] = True
        result, overflow = [], []
        for hop, (ring, budget) in enumerate(zip(self.rings(source), budgets, strict=False)):
            ids = ring[~excluded[ring]]
            values = scores[ids]
            if hop == 0 and self.alpha:
                lo, hi = self.edge_weights.indptr[source : source + 2]
                edge_ids = self.edge_weights.indices[lo:hi]
                positions = np.searchsorted(edge_ids, ids)
                values = values + self.alpha * self.edge_weights.data[lo:hi][positions]
            picks = ranked(ids, values, total).tolist()
            borrowed = min(len(overflow), max(0, int(budget) - len(picks)))
            result.extend(overflow[:borrowed])
            overflow = overflow[borrowed:]
            count = int(budget) - borrowed
            result.extend(picks[:count])
            overflow.extend(picks[count:])
        result.extend(overflow[: total - len(result)])
        if len(result) < total:
            excluded_ids = np.concatenate((seen, np.asarray(result, dtype=np.int64)))
            result.extend(rank_unseen(scores, excluded_ids, total - len(result)).tolist())
        return result

    def recommend(self, users: np.ndarray, k: int) -> np.ndarray:
        if k < 1:
            raise ValueError("k must be positive")
        budgets = quotas(k, (7, 2, 1) if self.variant == 1 else (5, 1, 3, 1))
        output = np.empty((len(users), k), dtype=np.int64)
        for start in range(0, len(users), 128):
            batch = users[start : start + 128]
            first_scores = self.embeddings[np.maximum(self.last[batch], 0)] @ self.embeddings.T
            second_scores = (
                self.embeddings[np.maximum(self.previous[batch], 0)] @ self.embeddings.T
                if self.variant == 2 else None
            )
            for offset, user in enumerate(batch):
                seen = self.histories.items[user]
                if self.n_items - len(np.unique(seen)) < k:
                    raise ValueError(f"user {user} has fewer than {k} unseen items")
                if not len(seen):
                    output[start + offset] = rank_unseen(self.popularity, seen, k)
                    continue
                scores = first_scores[offset]
                if self.variant == 1:
                    picks = self._source_picks(int(self.last[user]), scores, seen, budgets)
                else:
                    picks = self._source_picks(int(self.last[user]), scores, seen, budgets[:2])
                    if self.previous[user] >= 0:
                        excluded = np.concatenate((seen, np.asarray(picks, dtype=np.int64)))
                        picks.extend(self._source_picks(
                            int(self.previous[user]), second_scores[offset], excluded, budgets[2:],
                        ))
                    if len(picks) < k:
                        excluded = np.concatenate((seen, np.asarray(picks, dtype=np.int64)))
                        picks.extend(rank_unseen(scores, excluded, k - len(picks)).tolist())
                output[start + offset] = picks
        return output
