from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


def norm_adj(X: sp.csr_matrix) -> torch.Tensor:
    n_u, n_i = X.shape
    A = sp.bmat([[None, X], [X.T, None]]).tocoo().astype(np.float32)
    deg = np.asarray(A.sum(1)).ravel()
    dinv = np.power(np.maximum(deg, 1e-12), -0.5)
    vals = dinv[A.row] * A.data * dinv[A.col]
    idx = torch.from_numpy(np.vstack([A.row, A.col]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(vals), (n_u + n_i, n_u + n_i)).coalesce()


class LightGCN(nn.Module):
    def __init__(self, n_users: int, n_items: int, d: int = 64, layers: int = 3):
        super().__init__()
        self.n_users, self.n_items, self.layers = n_users, n_items, layers
        self.emb = nn.Embedding(n_users + n_items, d)
        nn.init.normal_(self.emb.weight, std=0.1)

    def propagate(self, adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.emb.weight
        acc = x
        for _ in range(self.layers):
            x = torch.sparse.mm(adj, x)
            acc = acc + x
        out = acc / (self.layers + 1)
        return out[: self.n_users], out[self.n_users :]


def fit_lightgcn(
    X: sp.csr_matrix,
    d: int = 64,
    layers: int = 3,
    lr: float = 1e-3,
    reg: float = 1e-4,
    batch: int = 4096,
    epochs: int = 300,
    eval_fn=None,
    eval_every: int = 10,
    patience: int = 3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """BPR training. eval_fn(user_emb, item_emb) -> recall; early-stops on it when given."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    adj = norm_adj(X)
    model = LightGCN(*X.shape, d=d, layers=layers)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    coo = X.tocoo()
    pu, pi = coo.row.astype(np.int64), coo.col.astype(np.int64)
    n_items = X.shape[1]
    best, best_state, bad, log = -1.0, None, 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        perm = rng.permutation(len(pu))
        losses = []
        for s in range(0, len(perm), batch):
            b = perm[s : s + batch]
            u, i = torch.from_numpy(pu[b]), torch.from_numpy(pi[b])
            j = torch.from_numpy(rng.integers(0, n_items, len(b)))
            ue, ie = model.propagate(adj)
            eu, ei, ej = ue[u], ie[i], ie[j]
            loss = -torch.nn.functional.logsigmoid((eu * ei).sum(1) - (eu * ej).sum(1)).mean()
            e0 = model.emb.weight
            l2 = (e0[u].pow(2).sum() + e0[X.shape[0] + i].pow(2).sum() + e0[X.shape[0] + j].pow(2).sum()) / len(b)
            opt.zero_grad(set_to_none=True)
            (loss + reg * l2).backward()
            opt.step()
            losses.append(loss.item())
        rec = {"epoch": ep, "loss": float(np.mean(losses)), "sec": round(time.time() - t0, 1)}
        if eval_fn is not None and ep % eval_every == 0:
            with torch.no_grad():
                ue, ie = model.propagate(adj)
            rec["recall20"] = eval_fn(ue.numpy(), ie.numpy())
            if rec["recall20"] > best:
                best, bad = rec["recall20"], 0
                best_state = (ue.numpy().copy(), ie.numpy().copy())
            else:
                bad += 1
        log.append(rec)
        print(rec, flush=True)
        if eval_fn is not None and bad >= patience:
            break
    if best_state is None:
        with torch.no_grad():
            ue, ie = model.propagate(adj)
        best_state = (ue.numpy(), ie.numpy())
    return best_state[0], best_state[1], log
