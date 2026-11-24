from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import N_ITEMS, data_dir, load_train, split

WORLDS = ("g1", "g2", "g3", "s0", "s1", "s2", "test")
LOCK = Path(os.environ.get("REC_WORLD_LOCK", "src/gpu/worlds.lock.json"))


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def keys(users: np.ndarray, items: np.ndarray) -> np.ndarray:
    return users.astype(np.int64) * N_ITEMS + items.astype(np.int64)


@functools.cache
def _train() -> pd.DataFrame:
    return load_train()


@functools.cache
def _csv_digest() -> str:
    return digest(data_dir() / "train.csv")


@functools.cache
def _split(world: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """s{k}: random 20% hold-out of the train table; g{j}: the same hold-out of s0's observed part. Treat as read-only."""
    if world.startswith("g"):
        return split(_split("s0")[0], "random", 0.2, 100 + int(world[1:]))
    return split(_train(), "random", 0.2, int(world[1:]))


def data_world(world: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if world not in WORLDS and not (world == "s3" and "REC_WORLD_LOCK" in os.environ):
        raise ValueError(f"unknown world: {world}")
    return (_train(), None) if world == "test" else _split(world)


def _keys_digest(frame: pd.DataFrame) -> str:
    ordered = np.sort(keys(frame["user_id"].to_numpy(), frame["item_id"].to_numpy()))
    return hashlib.sha256(ordered.astype("<i8", copy=False).tobytes()).hexdigest()


def identity(world: str) -> dict:
    observed, heldout = data_world(world)
    return {"train_csv_sha256": _csv_digest(),
            "observed_rows": len(observed), "observed_keys_sha256": _keys_digest(observed),
            "heldout_rows": None if heldout is None else len(heldout),
            "heldout_keys_sha256": None if heldout is None else _keys_digest(heldout)}


def verify(world: str) -> dict:
    found = identity(world)
    if json.loads(LOCK.read_text()).get(world) != found:
        raise ValueError(f"world {world} differs from {LOCK}")
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["lock", "verify"])
    args = parser.parse_args()
    if args.command == "lock":
        LOCK.write_text(json.dumps({world: identity(world) for world in WORLDS}, indent=2))
    for world in WORLDS:
        print(json.dumps({"world": world, **(verify(world) if args.command == "verify" else identity(world))}), flush=True)
