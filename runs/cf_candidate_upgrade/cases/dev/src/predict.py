from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import N_USERS, Histories, load_test_users, load_train, split
from src.ensemble import combined_fn, grid_search_weights
from src.metrics import ndcg_at_k, recall_at_k, topk_from_scores
from src.models.ease import EASE
from src.models.rp3 import RP3Beta
from src.models.textknn import TextKNN
from src.train import ARTIFACTS, load_checkpoint, pad_batch, pick_device
from src.train_vae import load_vae, vae_scores


class AttnScorer:
    def __init__(self, ckpt: str, hist: Histories, device):
        self.model, cfg = load_checkpoint(Path(ckpt), device)
        self.hist, self.max_len, self.device = hist, cfg["max_len"], device

    @torch.no_grad()
    def score(self, users: np.ndarray) -> np.ndarray:
        h = self.hist
        items, ratings = pad_batch([h.items[u][-self.max_len :] for u in users], [h.ratings[u][-self.max_len :] for u in users])
        lg = self.model(torch.from_numpy(items).to(self.device), torch.from_numpy(ratings).to(self.device))
        return lg.float().cpu().numpy()


class EmbScorer:
    def __init__(self, path: str):
        self.U, self.I = np.load(Path(path) / "user_emb.npy"), np.load(Path(path) / "item_emb.npy")

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.U[users] @ self.I.T


class VAEScorer:
    def __init__(self, ckpt: str, X: sp.csr_matrix, device):
        self.model, self.device = load_vae(Path(ckpt), device), device
        self.X = X.copy()
        self.X.data[:] = 1.0

    def score(self, users: np.ndarray) -> np.ndarray:
        return vae_scores(self.model, self.X, users, self.device)


def build_scorer(spec: str, hist: Histories, X: sp.csr_matrix, device):
    kind, arg = spec.split(":", 1)
    if kind == "attn":
        return AttnScorer(arg, hist, device)
    if kind == "ease":
        lam, _, decay = arg.partition(":")
        m = EASE(float(lam)).fit(X)
        if decay:
            m.X = hist.csr(decay=float(decay))
        return m
    if kind == "rp3":
        alpha, beta = (float(v) for v in arg.split(":"))
        return RP3Beta(alpha, beta).fit(X)
    if kind == "text":
        k, p = arg.split(":")
        return TextKNN(np.load(ARTIFACTS / "item_text.npy"), int(k), float(p)).fit(X)
    if kind == "vae":
        return VAEScorer(arg, X, device)
    if kind == "lightgcn":
        return EmbScorer(arg)
    raise ValueError(f"unknown component {spec}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["val", "test"], required=True)
    p.add_argument("--component", action="append", required=True, help="attn:<ckpt> | ease:<lambda>[:<recency decay>] | rp3:<alpha>:<beta> | text:<k>:<p> | vae:<ckpt> | lightgcn:<dir>")
    p.add_argument("--weights", default=None, help="comma-separated; default 1 each")
    p.add_argument("--grid", default=None, help="val mode: comma-separated weight values searched per component")
    p.add_argument("--grid-users", dest="grid_users", type=int, default=8000)
    p.add_argument("--out", default="submission.csv")
    p.add_argument("--split-seed", dest="split_seed", type=int, default=0)
    p.add_argument("--split", default="random", choices=["random", "temporal", "earliest"])
    p.add_argument("--val-frac", dest="val_frac", type=float, default=0.1)
    a = p.parse_args()
    df = load_train()
    if a.mode == "val":
        tr, va = split(df, a.split, a.val_frac, a.split_seed)
        hist, gt = Histories.from_df(tr), Histories.from_df(va).items
        users = np.arange(N_USERS)
    else:
        hist, gt = Histories.from_df(df), None
        users = load_test_users()
    X = hist.csr()
    device = pick_device()
    scorers = [build_scorer(s, hist, X, device) for s in a.component]
    weights = [float(w) for w in a.weights.split(",")] if a.weights else [1.0] * len(scorers)

    if a.mode == "val" and a.grid:
        grid = [float(v) for v in a.grid.split(",")]
        weights = grid_search_weights(scorers, X, gt, users, grid, a.grid_users)

    tk = topk_from_scores(combined_fn(scorers, weights, X), users, X, batch=1024)
    if a.mode == "val":
        print(json.dumps({"components": a.component, "weights": weights,
                          "recall20": recall_at_k(tk, gt), "ndcg20": ndcg_at_k(tk, gt)}), flush=True)
    else:
        pd.DataFrame({"user_id": users, "item_id": [" ".join(map(str, r)) for r in tk]}).to_csv(a.out, index=False)
        print(json.dumps({"components": a.component, "weights": weights, "wrote": a.out}), flush=True)


if __name__ == "__main__":
    main()
