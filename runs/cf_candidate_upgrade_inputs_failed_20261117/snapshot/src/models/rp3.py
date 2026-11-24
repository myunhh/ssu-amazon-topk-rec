from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class RP3Beta:
    """Paudel et al. 2017: W_ij = sum_u P(i->u)^alpha P(u->j)^alpha / deg(j)^beta, diag(W) = 0."""

    def __init__(self, alpha: float = 1.0, beta: float = 0.5):
        self.alpha, self.beta = alpha, beta
        self.W: np.ndarray | None = None
        self.X: sp.csr_matrix | None = None

    def fit(self, X: sp.csr_matrix) -> "RP3Beta":
        self.X = X.astype(np.float32).tocsr()
        Xb = (self.X > 0).astype(np.float32)
        deg_u = np.asarray(Xb.sum(1)).ravel()
        deg_i = np.asarray(Xb.sum(0)).ravel()
        p_ui = sp.diags(1.0 / np.maximum(deg_u, 1)) @ Xb
        p_iu = sp.diags(1.0 / np.maximum(deg_i, 1)) @ Xb.T
        if self.alpha != 1.0:
            p_ui = p_ui.power(self.alpha)
            p_iu = p_iu.power(self.alpha)
        W = (p_iu @ p_ui).toarray().astype(np.float32)
        W /= np.maximum(deg_i, 1).astype(np.float32) ** self.beta
        np.fill_diagonal(W, 0.0)
        self.W = W
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.asarray(self.X[users] @ self.W)
