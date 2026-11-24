from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data import N_USERS, Histories, load_train, split
from src.metrics import recall_at_k, topk_from_scores
from src.models.lightgcn import fit_lightgcn


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--reg", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=32768)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--eval-every", dest="eval_every", type=int, default=10)
    p.add_argument("--split-seed", dest="split_seed", type=int, default=0)
    p.add_argument("--full", action="store_true", help="train on all of train.csv for --epochs")
    p.add_argument("--split", default="random", choices=["random", "temporal", "earliest"])
    p.add_argument("--val-frac", dest="val_frac", type=float, default=0.1)
    a = p.parse_args()
    df = load_train()
    eval_fn = None
    if a.full:
        X = Histories.from_df(df).csr()
    else:
        tr, va = split(df, a.split, a.val_frac, a.split_seed)
        X, gt = Histories.from_df(tr).csr(), Histories.from_df(va).items
        users = np.arange(N_USERS)

        def eval_fn(U, I):
            return recall_at_k(topk_from_scores(lambda ub: U[ub] @ I.T, users, X), gt)

    U, I, log = fit_lightgcn(
        X, a.d, a.layers, a.lr, a.reg, a.batch, a.epochs, eval_fn=eval_fn, eval_every=a.eval_every
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "user_emb.npy", U)
    np.save(out / "item_emb.npy", I)
    (out / "summary.json").write_text(json.dumps({"args": vars(a), "log": log}, indent=1))


if __name__ == "__main__":
    main()
