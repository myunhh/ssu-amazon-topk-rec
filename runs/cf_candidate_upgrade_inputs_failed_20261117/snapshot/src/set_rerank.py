"""Listwise set-Transformer reranker over each user's candidate rows (idea C).

Features = the XGBoost reranker's columns (submission 26), quantile-transformed to [0, 1] with quantiles fit
on the split-0 frame, plus a NaN indicator per column. Each row -> MLP -> d; self-attention across the
user's candidates (no positional information, so it is a set model); per-row logit. Loss: multi-positive
listwise softmax (mean log-softmax of the positives among the user's candidates).

Training data and folds are those of src/attn2_rerank.cv_aug: split-0 + split-k rows of train-fold users,
predictions on split-0 rows of test-fold users. Output raw scores are the per-user softmax of the logits so the usual item
calibration applies unchanged.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from src import attn2_rerank as A
from src.train import pick_device

N_Q = 128


def quantiles(X: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(0)
    sub = np.asarray(X[rng.choice(len(X), 500_000, replace=False)])
    return np.stack([np.nanquantile(sub[:, j], np.linspace(0, 1, N_Q)) for j in range(sub.shape[1])], 0)


def transform(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    out = np.empty((len(X), 2 * X.shape[1]), np.float16)
    for j in range(X.shape[1]):
        x = np.asarray(X[:, j], np.float32)
        nan = np.isnan(x)
        q = np.searchsorted(Q[j], np.where(nan, 0, x)) / N_Q
        out[:, j] = np.where(nan, 0.0, q)
        out[:, X.shape[1] + j] = nan
    return out


class SetRanker(nn.Module):
    def __init__(self, n_in: int, d: int = 128, layers: int = 2, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.row_head = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, 1))  # context-free path
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, x, pad):
        h = self.enc(self.inp(x), src_key_padding_mask=pad)
        return (self.out(h) + self.row_head(x)).squeeze(-1)


class Lists:
    """Rows grouped by user (frame rows are contiguous per user after a stable sort)."""

    def __init__(self, F: np.ndarray, y: np.ndarray | None, u: np.ndarray):
        o = np.argsort(u, kind="stable")
        self.o = o
        self.F = F[o]
        self.y = None if y is None else y[o]
        us = u[o]
        cut = np.flatnonzero(np.diff(us)) + 1
        self.starts = np.concatenate([[0], cut])
        self.ends = np.concatenate([cut, [len(us)]])

    def batch(self, idx, device):
        L = int((self.ends[idx] - self.starts[idx]).max())
        x = np.zeros((len(idx), L, self.F.shape[1]), np.float32)
        pad = np.ones((len(idx), L), bool)
        y = np.zeros((len(idx), L), np.float32)
        for r, k in enumerate(idx):
            a, b = self.starts[k], self.ends[k]
            x[r, : b - a] = self.F[a:b]
            pad[r, : b - a] = False
            if self.y is not None:
                y[r, : b - a] = self.y[a:b]
        t = lambda z: torch.from_numpy(z).to(device)
        return t(x), t(pad), t(y)


def fit_predict(train: Lists, test: Lists, cfg: dict, seed: int, device) -> np.ndarray:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SetRanker(train.F.shape[1], cfg["d"], cfg["layers"], cfg["heads"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    has_pos = np.array([train.y[a:b].sum() > 0 for a, b in zip(train.starts, train.ends)])
    lists = np.flatnonzero(has_pos)
    n_steps = cfg["epochs"] * int(np.ceil(len(lists) / cfg["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=n_steps, pct_start=0.1)
    for ep in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        perm = rng.permutation(lists)
        losses = []
        for s in range(0, len(perm), cfg["batch"]):
            x, pad, y = train.batch(perm[s : s + cfg["batch"]], device)
            lg = model(x, pad).masked_fill(pad, float("-inf"))
            lp = torch.log_softmax(lg, 1).masked_fill(pad, 0.0)
            loss = -((lp * y).sum(1) / y.sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        print(json.dumps({"seed": seed, "epoch": ep + 1, "loss": float(np.mean(losses)), "sec": round(time.time() - t0)}),
              flush=True)
    model.eval()
    out = np.zeros(len(test.F), np.float32)
    with torch.no_grad():
        for s in range(0, len(test.starts), 256):
            idx = np.arange(s, min(s + 256, len(test.starts)))
            x, pad, _ = test.batch(idx, device)
            lg = model(x, pad).float().cpu().numpy()
            for r, k in enumerate(idx):
                a, b = test.starts[k], test.ends[k]
                out[a:b] = lg[r, : b - a]
    res = np.empty_like(out)
    res[test.o] = out
    return res  # listwise logits (no absolute scale)


def list_softmax(lg: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Per-user softmax over the candidate list: P(row is the user's positive), a probability scale that the
    item calibration can act on (sigmoid of unanchored listwise logits saturates and creates ties)."""
    import pandas as pd
    mx = pd.Series(lg).groupby(u).transform("max").to_numpy()
    e = np.exp(lg - mx)
    return e / pd.Series(e).groupby(u).transform("sum").to_numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--k", type=int, nargs="*", default=[1, 2])
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--device", default=None, help="cpu to leave the GPU to attention training")
    a = vars(p.parse_args())
    device = torch.device(a.pop("device")) if a.get("device") else pick_device()
    a.pop("device", None)
    frames = ["s0", *[f"s{k}" for k in a["k"]]]
    Q = quantiles(A.load_X("s0", a["extra"]))
    data = {}
    for f in frames:
        F = transform(A.load_X(f, a["extra"]), Q)
        data[f] = (F, np.load(A.fdir(f) / "label.npy"), np.load(A.fdir(f) / "user.npy"))
        print(json.dumps({"transformed": f, "rows": len(F)}), flush=True)
    u0 = data["s0"][2]
    raw = np.zeros(len(u0))
    A.PRED.mkdir(parents=True, exist_ok=True)
    for fold in (0, 1):
        preds = []
        for s in range(a["seeds"]):
            path = A.PRED / f"{a['name']}_fold{fold}_seed{s}.npy"
            if not path.exists():
                parts = [(F[u % 2 != fold], y[u % 2 != fold], u[u % 2 != fold] + 100_000 * j)
                         for j, (F, y, u) in enumerate(data[f] for f in frames)]
                tr = Lists(np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts]),
                           np.concatenate([q[2] for q in parts]))
                del parts
                m = u0 % 2 == fold
                te = Lists(data["s0"][0][m], None, u0[m])
                np.save(path, fit_predict(tr, te, a, s, device))
                del tr, te
            preds.append(np.load(path))
        raw[u0 % 2 == fold] = np.mean(preds, 0)
    raw = list_softmax(raw, u0)
    A.evaluate(a["name"], raw, {"setup": "set_transformer", **{k: v for k, v in a.items() if k != "name"},
                                 "paired_ref": None})


if __name__ == "__main__":
    main()
