from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import lapack


def spd_inverse_inplace(G: np.ndarray, block: int = 2048) -> np.ndarray:
    """Cholesky-based inverse of a symmetric PD float32 matrix reusing G's buffer (peak ~1x matrix memory)."""
    c, info = lapack.spotrf(G.T, lower=False, overwrite_a=True, clean=False)
    if info != 0:
        raise np.linalg.LinAlgError(f"spotrf failed: {info}")
    P, info = lapack.spotri(c, lower=False, overwrite_c=True)
    if info != 0:
        raise np.linalg.LinAlgError(f"spotri failed: {info}")
    n = P.shape[0]
    for s in range(0, n, block):
        e = min(s + block, n)
        diag = P[s:e, s:e]
        P[s:e, s:e] = np.triu(diag) + np.triu(diag, 1).T
        P[e:, s:e] = P[s:e, e:].T
    return P.T


class EASE:
    """Steck 2019: B = I - P / diag(P), P = (X^T X + lambda I)^-1, diag(B) = 0."""

    def __init__(self, lam: float = 500.0):
        self.lam = lam
        self.B: np.ndarray | None = None
        self.X: sp.csr_matrix | None = None

    def fit(self, X: sp.csr_matrix) -> "EASE":
        self.X = X.astype(np.float32).tocsr()
        G = (self.X.T @ self.X).toarray().astype(np.float32, copy=False)
        G[np.diag_indices_from(G)] += self.lam
        P = spd_inverse_inplace(G)
        P /= -np.diag(P)
        P[np.diag_indices_from(P)] = 0.0
        self.B = P
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.asarray(self.X[users] @ self.B)


class Popularity:
    def fit(self, X: sp.csr_matrix) -> "Popularity":
        self.pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.pop, (len(users), len(self.pop)))
