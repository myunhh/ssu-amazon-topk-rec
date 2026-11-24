from __future__ import annotations

import argparse
import sys

import pandas as pd

from src.data import N_ITEMS, Histories, load_test_users, load_train


def validate(path: str, k: int = 20) -> list[str]:
    sub = pd.read_csv(path, dtype={"item_id": str})
    errors: list[str] = []
    if list(sub.columns) != ["user_id", "item_id"]:
        errors.append(f"columns must be ['user_id', 'item_id'], got {list(sub.columns)}")
        return errors
    test_users = set(load_test_users().tolist())
    got = sub["user_id"].tolist()
    if len(got) != len(set(got)):
        errors.append("duplicate user_id rows")
    missing = test_users - set(got)
    if missing:
        errors.append(f"{len(missing)} test users missing")
    seen = Histories.from_df(load_train()).items
    for u, row in zip(sub["user_id"], sub["item_id"]):
        items = [int(x) for x in str(row).split()]
        if len(items) != k or len(set(items)) != k:
            errors.append(f"user {u}: needs {k} unique items, got {len(items)} ({len(set(items))} unique)")
        elif not all(0 <= i < N_ITEMS for i in items):
            errors.append(f"user {u}: item id out of range")
        elif set(items) & set(seen[u].tolist()):
            errors.append(f"user {u}: recommends items already in train")
        if len(errors) >= 20:
            break
    return errors


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path")
    errs = validate(p.parse_args().path)
    print("OK" if not errs else "\n".join(errs))
    sys.exit(1 if errs else 0)
