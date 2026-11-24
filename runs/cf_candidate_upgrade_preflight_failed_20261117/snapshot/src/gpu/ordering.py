"""Competition-specific file-order features. No fitting; held-out rows never enter the index."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data import N_ITEMS, N_USERS, data_dir
from src.gpu import worlds
from src.gpu.bundle import FRAMES, partial

LOCK = Path(os.environ.get("REC_ORDERING_LOCK", "src/gpu/ordering.lock.json"))
ROOT = Path("runs/gpu_ladder")
RADII = (2, 8, 32, 128)
NAMES = [*(f"order_support_r{radius}" for radius in RADII), "order_nearest"]
MODES = ("observed", "shuffled")
SHUFFLE_SEED = 20261116
CHUNK = 250_000
BUCKETS = ("1", "2", "3-8", "9-32", "33-128", ">128", "none")


@dataclass(frozen=True)
class Reviews:
    user: np.ndarray
    item: np.ndarray
    identity: dict


@dataclass(frozen=True)
class OrderIndex:
    rank: np.ndarray
    holders: np.ndarray
    ranked_users: int
    density: float
    n_items: int


def verify_reviews(path: Path | None = None) -> Reviews:
    expected = json.loads(LOCK.read_text())
    path = data_dir() / expected["file"] if path is None else path
    if path.stat().st_size != expected["bytes"]:
        raise ValueError("review file size differs from ordering.lock.json")
    users, items = (np.empty(expected["rows"], dtype=np.int32) for _ in range(2))
    sha = hashlib.sha256()
    count = 0
    with path.open("rb") as handle:
        for line in handle:
            sha.update(line)
            row = json.loads(line.decode("utf-8"))
            u, i = row["user_id"], row["item_id"]
            if count >= len(users) or type(u) is not int or type(i) is not int or not (0 <= u < N_USERS and 0 <= i < N_ITEMS):
                raise ValueError("invalid review rows or user/item IDs")
            users[count], items[count] = u, i
            count += 1
    if count != expected["rows"] or sha.hexdigest() != expected["sha256"] or len(np.unique(users)) != expected["users"]:
        raise ValueError("review byte order or row population differs from ordering.lock.json")
    keys = np.sort(worlds.keys(users, items))
    pairs_sha = hashlib.sha256(keys.astype("<i8", copy=False).tobytes()).hexdigest()
    if pairs_sha != worlds.verify("test")["observed_keys_sha256"]:
        raise ValueError("review pairs differ from the locked train.csv pairs")
    return Reviews(users, items, expected)


def make_index(review_users: np.ndarray, review_items: np.ndarray, observed_users: np.ndarray,
               observed_items: np.ndarray, mode: str, reference_rows: int,
               n_users: int = N_USERS, n_items: int = N_ITEMS) -> OrderIndex:
    if mode not in MODES:
        raise ValueError(f"unknown ordering mode: {mode}")
    if reference_rows < max(1, len(observed_users)) or n_users < 1 or n_items < 1:
        raise ValueError("invalid reference population or catalog dimensions")
    for users, items in ((review_users, review_items), (observed_users, observed_items)):
        if users.ndim != 1 or items.shape != users.shape or not np.issubdtype(users.dtype, np.integer) or not np.issubdtype(items.dtype, np.integer):
            raise ValueError("user/item columns must be aligned integer vectors")
        if np.any((users < 0) | (users >= n_users)) or np.any((items < 0) | (items >= n_items)):
            raise ValueError("user/item IDs outside the catalog")
    if not len(review_users):
        raise ValueError("empty review sequence")
    observed = np.sort(observed_users.astype(np.int64) * n_items + observed_items)
    if np.any(np.diff(observed) == 0):
        raise ValueError("duplicate observed user/item pair")
    review_keys = review_users.astype(np.int64) * n_items + review_items
    selected = np.isin(review_keys, observed)
    if not np.array_equal(np.sort(review_keys[selected]), observed):
        raise ValueError("observed pairs are missing or duplicated in the review sequence")
    user, first = np.unique(review_users[selected], return_index=True)
    ordered = user[np.argsort(first, kind="stable")]
    if mode == "shuffled":
        ordered = np.array(sorted(user.tolist(), key=lambda u: (hashlib.sha256(f"{SHUFFLE_SEED}:{u}".encode()).digest(), u)), dtype=np.int32)
    rank = np.full(n_users, -1, np.int32)
    rank[ordered] = np.arange(len(ordered), dtype=np.int32)
    holders = np.sort(observed_items.astype(np.int64) * n_users + rank[observed_users])
    return OrderIndex(rank, holders, len(ordered), len(observed) / reference_rows, n_items)


def feature_values(index: OrderIndex, users: np.ndarray, items: np.ndarray) -> np.ndarray:
    if users.ndim != 1 or items.shape != users.shape or not np.issubdtype(users.dtype, np.integer) or not np.issubdtype(items.dtype, np.integer):
        raise ValueError("candidate columns must be aligned integer vectors")
    if np.any((users < 0) | (users >= len(index.rank))) or np.any((items < 0) | (items >= index.n_items)):
        raise ValueError("candidate IDs outside the catalog")
    result = np.zeros((len(users), len(NAMES)), np.float32)
    ranked = index.rank[users] >= 0
    if not ranked.any() or not len(index.holders):
        return result
    rank = index.rank[users[ranked]].astype(np.int64)
    stride = len(index.rank)
    base = items[ranked].astype(np.int64) * stride
    query = base + rank
    insertion = np.searchsorted(index.holders, query)
    right = index.holders[np.minimum(insertion, len(index.holders) - 1)]
    if np.any((insertion < len(index.holders)) & (right == query)):
        raise ValueError("candidate contains an observed user/item pair")
    values = np.zeros((len(rank), len(NAMES)), np.float32)
    for column, radius in enumerate(RADII):
        low, high = np.maximum(rank - radius, 0), np.minimum(rank + radius, index.ranked_users - 1)
        count = np.searchsorted(index.holders, base + high, side="right") - np.searchsorted(index.holders, base + low)
        denominator = (high - low) * index.density
        values[:, column] = np.divide(count, denominator, out=np.zeros(len(rank), np.float64), where=denominator > 0)
    left = index.holders[np.maximum(insertion - 1, 0)]
    left_distance = np.where((insertion > 0) & (left // stride == base // stride), query - left, stride)
    right_distance = np.where((insertion < len(index.holders)) & (right // stride == base // stride), right - query, stride)
    distance = np.minimum(left_distance, right_distance)
    values[:, -1] = np.divide(1.0, distance, out=np.zeros(len(rank), np.float64), where=distance < stride)
    result[ranked] = values
    return result


def atomic_json(path: Path, value: dict) -> None:
    temporary = partial(path)
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def world_index(reviews: Reviews, world: str, mode: str) -> OrderIndex:
    observed, _ = worlds.data_world(world)
    return make_index(reviews.user, reviews.item, observed.user_id.to_numpy(), observed.item_id.to_numpy(),
                      mode, reviews.identity["rows"])


def build(reviews: Reviews, world: str, mode: str) -> Path:
    world_identity = worlds.verify(world)
    frame = FRAMES[world]
    inputs = {str(frame / f"{part}.npy"): worlds.digest(frame / f"{part}.npy") for part in ("user", "item")}
    identity = {"world": world, "world_identity": world_identity, "inputs": inputs, "reviews": reviews.identity,
                "mode": mode, "radii": list(RADII), "shuffle_seed": SHUFFLE_SEED,
                "density_normalization": "observed_review_rows/full_review_rows",
                "source_sha256": worlds.digest(Path(__file__))}
    directory = ROOT / f"ordering_{mode}" / world
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["names"] != NAMES or saved["sha256"] != worlds.digest(target):
            raise ValueError(f"changed ordering feature identity or content: {directory}")
        print(json.dumps({"ordering": mode, "world": world, "cached": True}), flush=True)
        return target
    index = world_index(reviews, world, mode)
    users, items = (np.load(frame / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if users.shape != items.shape or users.ndim != 1 or np.any(np.diff(users) < 0):
        raise ValueError("unaligned or unsorted candidate columns")
    directory.mkdir(parents=True, exist_ok=True)
    temporary = partial(target)
    try:
        output = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
        for start in range(0, len(users), CHUNK):
            stop = min(start + CHUNK, len(users))
            output[start:stop] = feature_values(index, users[start:stop], items[start:stop])
        output.flush()
        del output
        if any(worlds.digest(Path(path)) != sha for path, sha in inputs.items()):
            raise ValueError("candidate inputs changed during feature construction")
        if worlds.digest(data_dir() / "train.csv") != world_identity["train_csv_sha256"]:
            raise ValueError("train.csv changed during feature construction")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    atomic_json(manifest, {"identity": identity, "names": NAMES, "sha256": worlds.digest(target),
                           "rows": len(users), "ranked_users": index.ranked_users, "density": index.density})
    print(json.dumps({"ordering": mode, "world": world, "rows": len(users), "features": len(NAMES),
                      "ranked_users": index.ranked_users, "density": index.density}), flush=True)
    return target


def buckets(nearest: np.ndarray) -> np.ndarray:
    distance = np.rint(np.divide(1.0, nearest, out=np.zeros(nearest.shape), where=nearest > 0)).astype(np.int32)
    return np.where(nearest > 0, np.searchsorted([1, 2, 8, 32, 128], distance), len(BUCKETS) - 1)


def probe(reviews: Reviews, world: str, mode: str) -> dict:
    if world == "test":
        raise ValueError("test has no held-out labels for a probe")
    target = build(reviews, world, mode)
    values = np.load(target, mmap_mode="r")
    users, items = (np.load(FRAMES[world] / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    _, heldout = worlds.data_world(world)
    truth_keys = np.sort(worlds.keys(heldout.user_id.to_numpy(), heldout.item_id.to_numpy()))
    index = world_index(reviews, world, mode)
    truth_nearest = feature_values(index, heldout.user_id.to_numpy(), heldout.item_id.to_numpy())[:, -1]
    truth_bins = np.bincount(buckets(truth_nearest), minlength=len(BUCKETS))
    rows, positives = np.zeros(len(BUCKETS), np.int64), np.zeros(len(BUCKETS), np.int64)
    for start in range(0, len(values), CHUNK):
        stop = min(start + CHUNK, len(values))
        group = buckets(values[start:stop, -1])
        labels = np.isin(worlds.keys(users[start:stop], items[start:stop]), truth_keys)
        rows += np.bincount(group, minlength=len(BUCKETS))
        positives += np.bincount(group[labels], minlength=len(BUCKETS))
    if np.any(positives > truth_bins):
        raise ValueError("candidate duplicates or inconsistent ordering probe")
    result = {"world": world, "mode": mode, "diagnostic_only": True,
              "feature_manifest_sha256": worlds.digest(target.parent / "manifest.json"),
              "buckets": {name: {"candidate_rows": int(rows[j]), "candidate_positives": int(positives[j]),
                                  "precision": float(positives[j] / rows[j]) if rows[j] else None,
                                  "heldout_pairs": int(truth_bins[j]), "outside_candidates": int(truth_bins[j] - positives[j])}
                          for j, name in enumerate(BUCKETS)}}
    atomic_json(target.parent / "probe.json", result)
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify")
    for command in ("build", "probe"):
        child = commands.add_parser(command)
        child.add_argument("--mode", choices=MODES, required=True)
        child.add_argument("--worlds", nargs="+", choices=worlds.WORLDS, required=True)
    args = parser.parse_args()
    reviews = verify_reviews()
    if args.command == "verify":
        print(json.dumps({"ordering_inputs": "verified", **reviews.identity}), flush=True)
        return
    for world in args.worlds:
        (build if args.command == "build" else probe)(reviews, world, args.mode)


if __name__ == "__main__":
    main()
