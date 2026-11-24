from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.models.ease import spd_inverse_inplace


def cosine_gram(emb: np.ndarray, p: float) -> np.ndarray:
    """Dense item-item gram: mean-centered cosine, clipped at 0, raised to the power p."""
    E = emb.astype(np.float32) - emb.mean(0, dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    C = E @ E.T
    np.maximum(C, 0.0, out=C)
    np.power(C, p, out=C)
    return C


def group_gram(codes: np.ndarray) -> sp.csr_matrix:
    """Sparse same-group gram with entries 1/sqrt(group size); code -1 (missing) matches nothing."""
    ok = codes >= 0
    M = sp.csr_matrix((np.ones(ok.sum(), np.float32), (np.flatnonzero(ok), codes[ok])),
                      shape=(len(codes), int(codes.max()) + 1))
    M = M @ sp.diags(np.maximum(np.asarray(M.sum(0)).ravel(), 1.0) ** -0.25)
    return (M @ M.T).tocsr()


class ContentGramEASE:
    """EASE solved on G = X^T X + content, so content similarity enters the inversion instead of a late blend.

    `rho` adds rho * diag(X^T X) to the ridge (EDLAE-style per-item regularization).
    """

    def __init__(self, lam: float = 500.0, rho: float = 0.0):
        self.lam, self.rho = lam, rho
        self.B: np.ndarray | None = None
        self.X: sp.csr_matrix | None = None

    def fit(self, X: sp.csr_matrix, content: np.ndarray) -> "ContentGramEASE":
        """`content` is the weighted sum of content grams; its buffer is consumed."""
        self.X = (X > 0).astype(np.float32).tocsr()
        G = content
        G += (self.X.T @ self.X).toarray()
        counts = np.asarray(self.X.sum(0)).ravel()
        G[np.diag_indices_from(G)] += self.lam + self.rho * counts
        P = spd_inverse_inplace(G)
        P /= -np.diag(P)
        P[np.diag_indices_from(P)] = 0.0
        self.B = P
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.asarray(self.X[users] @ self.B)
