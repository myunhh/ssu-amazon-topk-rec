from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import ElasticNet

from src import sim_deploy as S
from src.candidate_expansion import data_world, keys, membership
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir

OUT = Path("runs/slim_v1")
CONFIGS = {"l01_r100": (0.1, 100.0), "l01_r500": (0.1, 500.0), "l1_r100": (1.0, 100.0)}


def fit(world: str, name: str, neighbors: int = 400) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    directory = OUT / world / name
    directory.mkdir(parents=True, exist_ok=True)
    train, _ = data_world(world)
    X = Histories.from_df(train).csr()
    l1, l2 = CONFIGS[name]
    identity = {"world": world, "l1": l1, "l2": l2, "neighbors": neighbors,
                "train_sha256": digest(data_dir() / "train.csv"),
                "observed_rows_sha256": hashlib.sha256(pd.util.hash_pandas_object(train, index=False).to_numpy().tobytes()).hexdigest(),
                "source_sha256": digest(Path(__file__)), "split_source_sha256": digest(Path("src/data.py")),
                "objective": "0.5 squared_error + l1 absolute_sum + 0.5 l2 squared_norm, nonnegative and zero diagonal",
                "method": "SLIM approximation restricted to top cosine co-occurrence neighbors"}
    manifest = directory / "fit.json"
    target = directory / "weights.npz"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["weights_sha256"] != digest(target):
            raise ValueError("SLIM cache identity mismatch")
        return X, sp.load_npz(target)
    started = time.monotonic()
    csc = X.tocsc()
    gram = (csc.T @ csc).tocsc()
    count = np.asarray(X.sum(0)).ravel()

    def fit_item(item: int):
        sl = slice(gram.indptr[item], gram.indptr[item + 1])
        candidates = gram.indices[sl]
        keep = candidates != item
        candidates = candidates[keep]
        similarity = gram.data[sl][keep] / np.sqrt(np.maximum(count[candidates] * count[item], 1))
        if len(candidates) > neighbors:
            candidates = candidates[np.argpartition(-similarity, neighbors - 1)[:neighbors]]
        candidates = np.sort(candidates)
        if not len(candidates):
            return candidates, np.empty(0, dtype=np.float32), 0
        learner = ElasticNet(alpha=(l1 + l2) / N_USERS, l1_ratio=l1 / (l1 + l2),
                             fit_intercept=False, positive=True, max_iter=200, tol=1e-4,
                             copy_X=True, selection="cyclic")
        learner.fit(csc[:, candidates], csc[:, item].toarray().ravel())
        nonzero = learner.coef_ > 0
        return candidates[nonzero], learner.coef_[nonzero].astype(np.float32), learner.n_iter_

    rows, columns, coefficients, iterations = [], [], [], []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for item, (neighbors_, weights, n_iter) in enumerate(executor.map(fit_item, range(N_ITEMS))):
            rows.append(neighbors_)
            columns.append(np.full(len(weights), item, dtype=np.int32))
            coefficients.append(weights)
            iterations.append(n_iter)
            if (item + 1) % 1000 == 0:
                print(json.dumps({"world": world, "config": name, "fitted_items": item + 1,
                                  "seconds": round(time.monotonic() - started)}), flush=True)
    W = sp.csr_matrix((np.concatenate(coefficients), (np.concatenate(rows), np.concatenate(columns))),
                      shape=(N_ITEMS, N_ITEMS))
    if W.diagonal().any() or (W.data < 0).any() or not np.isfinite(W.data).all():
        raise ValueError("invalid SLIM coefficients")
    sp.save_npz(target, W)
    result = {"identity": identity, "weights_sha256": digest(target), "nonzero": W.nnz,
              "max_iterations": int(max(iterations)), "at_iteration_limit": int(np.sum(np.array(iterations) >= 200)),
              "seconds": time.monotonic() - started}
    manifest.write_text(json.dumps(result, indent=2))
    print(json.dumps({"trained": name, "world": world, **result}), flush=True)
    return X, W


def evaluate(world: str, name: str, X: sp.csr_matrix, W: sp.csr_matrix) -> None:
    directory = OUT / world / name
    _, heldout = data_world(world)
    if heldout is None:
        raise ValueError("cannot evaluate hidden test labels")
    truth = np.sort(keys(heldout.user_id.to_numpy(), heldout.item_id.to_numpy()))
    counts = np.bincount(heldout.user_id, minlength=N_USERS)
    denominator = int(np.minimum(counts, 20).sum())
    old = S.fpath(world)
    old_keys = np.sort(keys(np.load(old / "user.npy"), np.load(old / "item.npy")))
    top = np.empty((N_USERS, 100), dtype=np.int32)
    for start in range(0, N_USERS, 256):
        users = np.arange(start, min(start + 256, N_USERS))
        score = (X[users] @ W).toarray()
        seen = X[users]
        score[np.repeat(np.arange(len(users)), np.diff(seen.indptr)), seen.indices] = -np.inf
        selected = np.argpartition(-score, 99, axis=1)[:, :100]
        order = np.argsort(-np.take_along_axis(score, selected, axis=1), axis=1, kind="stable")
        top[users] = np.take_along_axis(selected, order, axis=1)
    query = keys(np.arange(N_USERS)[:, None], top)
    relevant = membership(truth, query)
    novel = ~membership(old_keys, query)
    np.save(directory / "top100.npy", top)
    result = {"world": world, "configuration": name, "hits20": int(relevant[:, :20].sum()),
              "recall20": float(relevant[:, :20].sum() / denominator), "denominator": denominator,
              "new_true20": int((relevant[:, :20] & novel[:, :20]).sum()),
              "new_true50": int((relevant[:, :50] & novel[:, :50]).sum()),
              "new_true100": int((relevant & novel).sum()), "new_rows100": int(novel.sum()),
              "top100_sha256": digest(directory / "top100.npy")}
    (directory / "evaluation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world", default="s0")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS))
    args = parser.parse_args()
    for name in args.configs:
        X, W = fit(args.world, name)
        evaluate(args.world, name, X, W)
        del X, W
        gc.collect()


if __name__ == "__main__":
    main()
