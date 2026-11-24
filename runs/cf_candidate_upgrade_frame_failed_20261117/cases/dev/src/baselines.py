from __future__ import annotations

import argparse
import json
import time

import numpy as np

from src.data import N_USERS, Histories, load_train, split
from src.metrics import ndcg_at_k, recall_at_k, topk_from_scores
from src.models.ease import EASE, Popularity


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lams", default="200,500,1000,3000")
    p.add_argument("--split-seed", dest="split_seed", type=int, default=0)
    p.add_argument("--split", default="random", choices=["random", "temporal", "earliest"])
    a = p.parse_args()
    tr, va = split(load_train(), a.split, 0.1, a.split_seed)
    X, gt = Histories.from_df(tr).csr(), Histories.from_df(va).items
    users = np.arange(N_USERS)
    overlap = X.multiply(Histories.from_df(va).csr()).sum()
    print(json.dumps({"train_rows": len(tr), "val_rows": len(va), "train_val_overlap": float(overlap)}), flush=True)
    tk = topk_from_scores(Popularity().fit(X).score, users, X)
    print(json.dumps({"model": "popularity", "recall20": recall_at_k(tk, gt), "ndcg20": ndcg_at_k(tk, gt)}), flush=True)
    for lam in (float(x) for x in a.lams.split(",")):
        t0 = time.time()
        m = EASE(lam).fit(X)
        tk = topk_from_scores(m.score, users, X)
        rec = {"model": f"ease_{lam:g}", "recall20": recall_at_k(tk, gt), "ndcg20": ndcg_at_k(tk, gt)}
        print(json.dumps({**rec, "sec": round(time.time() - t0, 1)}), flush=True)
        del m


if __name__ == "__main__":
    main()
