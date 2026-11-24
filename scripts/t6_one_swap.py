"""Fixed dev-only T6/T3 swap screen. Run with PYTHONPATH=. python scripts/t6_one_swap.py."""
import json

import cf_cases as C
import numpy as np
import pandas as pd
from t6_order_blend import nearest_holder_distance

from src.candidate_expansion import membership
from src.data import N_ITEMS, N_USERS


def top20(path):
    table = pd.read_csv(path).sort_values("user_id")
    if not np.array_equal(table.user_id, np.arange(N_USERS)):
        raise ValueError(f"unexpected users: {path}")
    items = np.array([row.split() for row in table.item_id], dtype=np.int32)
    if (items.shape != (N_USERS, 20) or items.min() < 0 or items.max() >= N_ITEMS
            or (np.diff(np.sort(items, axis=1), axis=1) == 0).any()):
        raise ValueError(f"invalid Top20: {path}")
    return items


def swap(t3, t6, order, observed):
    if not np.array_equal(np.sort(order), np.arange(N_USERS)):
        raise ValueError("missing observed user order")
    users = np.repeat(np.arange(N_USERS), 20)

    def distances(items):
        pairs = pd.DataFrame({"user_id": users, "item_id": items.ravel()})
        values = nearest_holder_distance(order, observed, pairs, N_USERS).reshape(items.shape)
        if (values == 0).any():
            raise ValueError("a recommended item was already observed")
        return values

    d3, d6 = distances(t3), distances(t6)
    common = t3[:, :, None] == t6[:, None, :]
    rank = np.arange(20)
    # The existing >128 evaluation bucket also includes items without any observed holder (-1).
    src = np.where(~common.any(axis=2) & ((d3 > 128) | (d3 == -1)), rank, 20).min(axis=1)
    dst = np.where(~common.any(axis=1) & (rank >= 15) & ((d6 > 2) | (d6 == -1)), rank, -1).max(axis=1)
    rows = np.flatnonzero(src < dst)
    updated = t6.copy()
    updated[rows, dst[rows]] = t3[rows, src[rows]]
    assert np.all((updated != t6).sum(axis=1) <= 1)
    assert not (np.diff(np.sort(updated, axis=1), axis=1) == 0).any()
    return updated, rows, dst[rows]


def main():
    case = C.ROOT / "cases/dev"
    ref = case / "results/order_observed"
    t3 = top20(ref / "bag3_main.csv")
    t6 = top20(case / "results/t6_near6/bag3_main.csv")
    order = C.user_order(case)
    observed = pd.read_csv(case / "data/train.csv", usecols=["user_id", "item_id"])
    changed, users, slots = swap(t3, t6, order, observed)

    truth = pd.read_csv(C.ROOT / "evaluation/dev.csv", usecols=["user_id", "item_id"])
    keys = np.sort(truth.user_id.to_numpy(np.int64) * N_ITEMS + truth.item_id.to_numpy())
    assert len(keys) == len(np.unique(keys))
    den = np.minimum(np.bincount(truth.user_id, minlength=N_USERS), 20)
    base_key = np.arange(N_USERS, dtype=np.int64)[:, None] * N_ITEMS
    before = membership(keys, base_key + t6)
    after = membership(keys, base_key + changed)
    assert np.array_equal(before.sum(axis=1), np.load(C.REPO / "runs/t6_features/dev/near6_bag3_hits.npy"))
    assert np.array_equal(membership(keys, base_key + t3).sum(axis=1), np.load(ref / "bag3_main_hits.npy"))
    added, lost = int(after[users, slots].sum()), int(before[users, slots].sum())
    delta = after.sum(axis=1) - before.sum(axis=1)
    assert added - lost == delta.sum()
    print(json.dumps({"split": "dev", "users": N_USERS, "modified_users": len(users),
                      "added_hits": added, "removed_hits": lost, "both_hits": int((after[users, slots] & before[users, slots]).sum()),
                      "baseline_hits": int(before.sum()), "swap_hits": int(after.sum()), "delta_hits": int(delta.sum()),
                      "denominator": int(den.sum()), "delta_recall": float(delta.sum() / den.sum()),
                      "block128_ci95_delta_recall": C.block_interval(delta, den, order, 20261118),
                      "dev_gate_hits": 62, "passed": bool(delta.sum() >= 62)}, indent=2))


if __name__ == "__main__":
    main()
