"""T6 M4 (R610): recompute the diagnostic tables E2 and E3 of refine-logs/EXPERIMENT_PLAN_T6.md.

CPU only, read-only on runs/cf_candidate_upgrade and runs/attn2_v1. Output: runs/t6_order_blend/diagnostics.json.
Run with cwd and PYTHONPATH at runs/cf_candidate_upgrade/execution.

E2: hits of stored Top20 files by the order distance from each truth pair to the nearest user holding the item.
E3: truth pairs that order-neighbour retrieval adds beyond the base candidates, by recipe and depth (dev).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

import cf_cases as C
import t6_features as F
import t6_order_blend as B
from src.data import N_ITEMS, N_USERS
from src.gpu import ordering

OUT = C.REPO / "runs/t6_order_blend/diagnostics.json"
SYSTEMS = {"dev": {"order_main": "order_observed/bag3_main.csv", "order_full": "order_observed/bag3_full.csv",
                   "base_main": "base_observed/bag3_main.csv", "none_main_seed0": "order_none/bag1_main.csv",
                   "shuffled_main_seed0": "order_shuffled/bag1_main.csv"},
           "confirm": {"order_main": "order_observed/bag3_main.csv", "order_full": "order_observed/bag3_full.csv",
                       "base_main": "base_observed/bag3_main.csv"}}
RECIPES = {"r128_inverse": (128, False, "observed"), "r128_inverse_shuffled": (128, False, "shuffled"),
           "r128_uniform": (128, True, "observed"), "r128_uniform_shuffled": (128, True, "shuffled"),
           "r512_uniform": (512, True, "observed")}
DEPTHS = (50, 100, 200)
LABELS = [*(bucket[0] for bucket in B.BUCKETS), ">128"]


def load_case(name: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    case = C.ROOT / "cases" / name
    observed = pd.read_csv(case / "data/train.csv")
    truth = pd.read_csv(C.ROOT / "evaluation" / f"{name}.csv")
    reviews = [json.loads(line) for line in (case / "data/train_reviews.jsonl").open()]
    users = np.array([row["user_id"] for row in reviews], np.int32)
    items = np.array([row["item_id"] for row in reviews], np.int32)
    indexes = {mode: ordering.make_index(users, items, observed.user_id.to_numpy(), observed.item_id.to_numpy(),
                                         mode, len(observed) + len(truth)) for mode in ordering.MODES}
    return observed, truth, indexes


def distance_table(name: str) -> dict:
    _, truth, indexes = load_case(name)
    index = indexes["observed"]
    near = F.near_features(index.rank, index.holders, index.ranked_users, truth.user_id.to_numpy(), truth.item_id.to_numpy())
    closest = np.maximum(near[:, 0], near[:, 1])
    distance = np.where(closest > 0, np.rint(1 / np.maximum(closest, 1e-9)), -1).astype(np.int64)
    buckets = B.bucket_names(distance)
    both8 = near[:, 2] > 0
    truth_keys = truth.user_id.to_numpy(np.int64) * N_ITEMS + truth.item_id.to_numpy(np.int64)
    rows = {"truth_pairs": {**{label: int((buckets == label).sum()) for label in LABELS}, "total": len(truth), "both_within8": int(both8.sum())}}
    for system, relative in SYSTEMS[name].items():
        table = pd.read_csv(C.ROOT / "cases" / name / "results" / relative, dtype={"item_id": str})
        top = np.array([[int(i) for i in row.split()] for row in table.item_id], np.int64)
        chosen = np.sort((table.user_id.to_numpy(np.int64)[:, None] * N_ITEMS + top).ravel())
        hit = chosen[np.minimum(np.searchsorted(chosen, truth_keys), len(chosen) - 1)] == truth_keys
        rows[system] = {**{label: int(hit[buckets == label].sum()) for label in LABELS}, "total": int(hit.sum()),
                        "both_within8": int(hit[both8].sum())}
    return rows


def retrieval_table() -> dict:
    """New truth pairs from order-neighbour retrieval beyond the base candidate proxy runs/attn2_v1/frames/s0 (dev split)."""
    observed, truth, indexes = load_case("dev")
    frame = C.REPO / "runs/attn2_v1/frames/s0"
    base = np.sort(np.load(frame / "user.npy").astype(np.int64) * N_ITEMS + np.load(frame / "item.npy"))
    truth_keys = np.sort(truth.user_id.to_numpy(np.int64) * N_ITEMS + truth.item_id.to_numpy(np.int64))
    result = {"base_rows": len(base), "base_truth": int(np.isin(base, truth_keys).sum())}
    for recipe, (radius, uniform, mode) in RECIPES.items():
        rank = indexes[mode].rank
        ordered = np.flatnonzero(rank >= 0)
        ordered = ordered[np.argsort(rank[ordered], kind="stable")]
        count = len(ordered)
        position = np.full(N_USERS, -1, np.int64)
        position[ordered] = np.arange(count)
        matrix = sp.csr_matrix((np.ones(len(observed), np.float32), (position[observed.user_id.to_numpy()], observed.item_id.to_numpy())),
                               shape=(count, N_ITEMS))
        history = sp.diags(1 / np.sqrt(np.maximum(np.diff(matrix.indptr), 1))) @ matrix
        offsets = np.r_[np.arange(-radius, 0), np.arange(1, radius + 1)]
        graph = sp.diags([np.full(count - abs(d), 1.0 if uniform else 1.0 / (1 + abs(d)), np.float32) for d in offsets],
                         offsets, shape=(count, count), format="csr")
        new_rows, new_truth = np.zeros(len(DEPTHS), np.int64), np.zeros(len(DEPTHS), np.int64)
        for start in range(0, count, 512):
            stop = min(start + 512, count)
            scores = (graph[start:stop] @ history).toarray()
            seen = matrix[start:stop]
            scores[np.repeat(np.arange(stop - start), np.diff(seen.indptr)), seen.indices] = 0
            top = np.argsort(-scores, axis=1, kind="stable")[:, :DEPTHS[-1]]
            valid = np.take_along_axis(scores, top, axis=1) > 0
            keys = ordered[start:stop, None].astype(np.int64) * N_ITEMS + top
            fresh = valid & ~np.isin(keys, base)
            right = fresh & np.isin(keys, truth_keys)
            for column, depth in enumerate(DEPTHS):
                new_rows[column] += fresh[:, :depth].sum()
                new_truth[column] += right[:, :depth].sum()
        result[recipe] = {str(depth): {"new_rows": int(rows), "new_truth": int(found)}
                          for depth, rows, found in zip(DEPTHS, new_rows, new_truth)}
        print(json.dumps({recipe: result[recipe]}), flush=True)
    return result


def main() -> None:
    report = {"E2_distance_buckets": {name: distance_table(name) for name in ("dev", "confirm")}}
    print(json.dumps(report), flush=True)
    report["E3_retrieval_dev"] = retrieval_table()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    C.record(OUT, report)


if __name__ == "__main__":
    main()
