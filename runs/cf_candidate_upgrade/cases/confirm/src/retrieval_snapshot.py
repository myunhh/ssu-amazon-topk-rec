from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import sim_deploy as S
from src.candidate_expansion import data_world, keys, membership
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, data_dir


def evaluate(path: Path, output: Path, world: str) -> dict:
    top = np.load(path)
    if top.shape != (N_USERS, 100) or not np.issubdtype(top.dtype, np.integer):
        raise ValueError("expected integer top100 array for every user")
    if (top < 0).any() or (top >= N_ITEMS).any() or (np.diff(np.sort(top, axis=1), axis=1) == 0).any():
        raise ValueError("invalid or repeated recommendations")
    train, heldout = data_world(world)
    if heldout is None:
        raise ValueError("coverage evaluation requires actual heldout interactions")
    query = keys(np.arange(N_USERS)[:, None], top)
    if membership(np.sort(keys(train.user_id.to_numpy(), train.item_id.to_numpy())), query).any():
        raise ValueError("seen item in saved recommendations")
    truth = np.sort(keys(heldout.user_id.to_numpy(), heldout.item_id.to_numpy()))
    frame = S.fpath(world)
    users, items, labels = (np.load(frame / f"{part}.npy") for part in ("user", "item", "label"))
    old_keys = keys(users, items)
    if not np.array_equal(membership(truth, old_keys), labels):
        raise ValueError("cached labels do not match actual heldout data")
    is_true, is_old = membership(truth, query), membership(np.sort(old_keys), query)
    old_positive = np.bincount(users, weights=labels, minlength=N_USERS)
    denominator = int(np.minimum(np.bincount(heldout.user_id, minlength=N_USERS), 20).sum())
    results = []
    for count in (20, 50, 100):
        novel = ~is_old[:, :count]
        added = (novel & is_true[:, :count]).sum(1)
        results.append({"k": count, "retrieved_true": int(is_true[:, :count].sum()),
                        "new_rows": int(novel.sum()), "new_true": int(added.sum()),
                        "rescued_zero_candidate_users": int(((old_positive == 0) & (added > 0)).sum()),
                        "union_oracle20": float(np.minimum(old_positive + added, 20).sum() / denominator)})
    inputs = [Path(__file__), Path("src/candidate_expansion.py"), Path("src/context_cache.py"), Path("src/data.py"),
              Path("src/sim_deploy.py"), Path("src/boost_cv.py"), data_dir() / "train.csv", path,
              *(frame / f"{part}.npy" for part in ("user", "item", "label"))]
    record = {"world": world, "recommendations": str(path), "denominator": denominator,
              "standalone_hits20": int(is_true[:, :20].sum()), "comparisons": results,
              "inputs": {str(source): digest(source) for source in inputs},
              "scope": "actual heldout coverage only; neither trained ranker nor Public improvement"}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world", default="s0")
    args = parser.parse_args()
    evaluate(args.path, args.output, args.world)
