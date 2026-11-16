from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from src import sim_deploy as S
from src.context_cache import digest, observed
from src.data import N_ITEMS, N_USERS, Histories, load_train, split
from src.models.textknn import TextKNN

OUT = Path("runs/candidate_v1")


def membership(sorted_keys: np.ndarray, query: np.ndarray) -> np.ndarray:
    if not len(sorted_keys):
        return np.zeros(query.shape, dtype=bool)
    position = np.searchsorted(sorted_keys, query)
    return (position < len(sorted_keys)) & (sorted_keys[np.minimum(position, len(sorted_keys) - 1)] == query)


def keys(users: np.ndarray, items: np.ndarray) -> np.ndarray:
    return users.astype(np.int64) * N_ITEMS + items.astype(np.int64)


def data_world(world: str):
    train = observed(world)
    if world == "test":
        return train, None
    if world.startswith("g"):
        return S.inner_split(int(world[1:]))
    return split(load_train(), "random", 0.2, int(world[1:]))


def review_path(world: str) -> str:
    if world == "test":
        return "item_review_full.npy"
    if world == "s0":
        return "item_review_val20.npy"
    if world.startswith("g"):
        return str((S.jdir(int(world[1:])) / "item_review.npy").resolve())
    return str((Path("runs/boost_v1") / f"split{world[1:]}" / "item_review.npy").resolve())


def screen(world: str, source: str) -> None:
    from src import rerank as R

    directory = OUT / "retrieval" / f"{world}_{source}"
    directory.mkdir(parents=True, exist_ok=True)
    train, heldout = data_world(world)
    if heldout is None:
        raise ValueError("screening requires held-out interactions")
    history = Histories.from_df(train)
    matrix = history.csr()
    t0 = time.monotonic()
    if source == "cg":
        model = R.fit_cg(history, review_path(world))
        feature_path = Path("artifacts/item_bge.npy")
    else:
        feature_path = Path("artifacts") / f"item_{source}.npy"
        embedding = np.load(feature_path).astype(np.float32)
        if source == "clip":
            embedding[np.linalg.norm(embedding, axis=1) < 0.99] = 0
        model = TextKNN(embedding, 100, 6.0).fit(matrix)
    print(json.dumps({"stage": "retriever_fitted", "world": world, "source": source,
                      "seconds": round(time.monotonic() - t0)}), flush=True)
    top = np.empty((N_USERS, 100), dtype=np.int32)
    for start in range(0, N_USERS, 256):
        users = np.arange(start, min(start + 256, N_USERS))
        score = model.score(users)
        seen = matrix[users]
        score[np.repeat(np.arange(len(users)), np.diff(seen.indptr)), seen.indices] = -np.inf
        chosen = np.argpartition(-score, 99, axis=1)[:, :100]
        order = np.argsort(-np.take_along_axis(score, chosen, axis=1), axis=1, kind="stable")
        top[users] = np.take_along_axis(chosen, order, axis=1)
    del model
    gc.collect()
    path = S.fpath(world)
    old_keys = np.sort(keys(np.load(path / "user.npy"), np.load(path / "item.npy")))
    truth = np.sort(keys(heldout.user_id.to_numpy(), heldout.item_id.to_numpy()))
    query = keys(np.arange(N_USERS)[:, None], top)
    is_true = membership(truth, query)
    is_old = membership(old_keys, query)
    old_positive = np.bincount(np.load(path / "user.npy"), weights=np.load(path / "label.npy"), minlength=N_USERS)
    target_counts = np.bincount(heldout.user_id, minlength=N_USERS)
    denominator = int(np.minimum(target_counts, 20).sum())
    comparisons = []
    for k in (20, 50, 100):
        novel = ~is_old[:, :k]
        novel_hits = (novel & is_true[:, :k]).sum(1)
        comparisons.append({"k": k, "retrieved_true": int(is_true[:, :k].sum()),
                            "retrieved_true_over_denominator": float(is_true[:, :k].sum() / denominator),
                            "new_rows": int(novel.sum()), "new_true": int(novel_hits.sum()),
                            "new_true_precision": float(novel_hits.sum() / max(novel.sum(), 1)),
                            "rescued_zero_candidate_users": int(((old_positive == 0) & (novel_hits > 0)).sum()),
                            "union_oracle20": float(np.minimum(old_positive + novel_hits, 20).sum() / denominator)})
    np.save(directory / "top100.npy", top)
    result = {"world": world, "source": source, "denominator": denominator,
              "standalone_recall20": float(is_true[:, :20].sum() / denominator),
              "old_oracle20": float(np.minimum(old_positive, 20).sum() / denominator),
              "comparisons": comparisons, "seconds": time.monotonic() - t0,
              "feature_sha256": digest(feature_path), "top100_sha256": digest(directory / "top100.npy"),
              "source_sha256": digest(Path(__file__)), "claim": "coverage diagnostic, not final ranking improvement"}
    (directory / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["screen"])
    parser.add_argument("--world", default="s0")
    parser.add_argument("--sources", nargs="+", default=["cg", "clip", "bge_large_rich"])
    args = parser.parse_args()
    for source in args.sources:
        screen(args.world, source)


if __name__ == "__main__":
    main()
