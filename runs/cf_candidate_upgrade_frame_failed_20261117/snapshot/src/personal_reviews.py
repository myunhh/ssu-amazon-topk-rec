from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src import sim_deploy as S
from src.candidate_expansion import data_world
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, data_dir

OUT = Path("runs/leaderboard_push_20261114/personal_reviews")
REVIEW = Path("artifacts/review_minilm.npz")
TEXT = Path("artifacts/item_text.npy")
NAMES = [f"own_review_{target}_{stat}" for target in ("text", "reviews")
         for stat in ("max", "mean", "top3", "positive_mean")]


def review_indices(observed_keys: np.ndarray, archive_keys: np.ndarray) -> np.ndarray:
    order = np.argsort(archive_keys)
    keys = archive_keys[order]
    if len(np.unique(keys)) != len(keys) or len(np.unique(observed_keys)) != len(observed_keys):
        raise ValueError("duplicate interaction review keys")
    index = np.searchsorted(keys, observed_keys)
    if (index >= len(keys)).any() or not np.array_equal(keys[index], observed_keys):
        raise ValueError("observed interaction is missing its review")
    return order[index]


def normalize(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def similarity_features(candidates: np.ndarray, reviews: np.ndarray, ratings: np.ndarray) -> np.ndarray:
    result = np.zeros((len(candidates), 4), dtype=np.float32)
    if not len(reviews):
        return result
    similarity = candidates @ reviews.T
    result[:, 0], result[:, 1] = similarity.max(1), similarity.mean(1)
    k = min(3, len(reviews))
    result[:, 2] = np.partition(similarity, -k, axis=1)[:, -k:].mean(1)
    positive = ratings >= 4
    result[:, 3] = similarity[:, positive].mean(1) if positive.any() else result[:, 1]
    return result


def build(world: str) -> Path:
    directory = OUT / "features" / world
    directory.mkdir(parents=True, exist_ok=True)
    frame = S.fpath(world)
    paths = [Path(__file__), Path("src/data.py"), Path("src/sim_deploy.py"), Path("src/boost_cv.py"),
             Path("src/candidate_expansion.py"), Path("src/context_cache.py"), REVIEW, TEXT,
             data_dir() / "train.csv", frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "names": NAMES, "inputs": {str(path): digest(path) for path in paths}}
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed personal review features")
        return target
    started = time.monotonic()
    train, _ = data_world(world)
    train = train.sort_values(["user_id", "item_id"], kind="stable")
    user, item, rating = (train[name].to_numpy() for name in ("user_id", "item_id", "rating"))
    with np.load(REVIEW) as archive:
        indices = review_indices(S.keys_of(user, item), S.keys_of(archive["user"], archive["item"]))
        reviews = normalize(archive["emb"][indices].astype(np.float32))
    text = normalize(np.load(TEXT).astype(np.float32))
    if text.shape != (N_ITEMS, reviews.shape[1]) or not np.isfinite(reviews).all() or not np.isfinite(text).all():
        raise ValueError("invalid or incompatible review/text vectors")
    item_reviews = np.zeros_like(text)
    np.add.at(item_reviews, item, reviews)
    item_reviews = normalize(item_reviews)
    users, items = (np.load(frame / f"{name}.npy", mmap_mode="r") for name in ("user", "item"))
    if len(users) != len(items) or (np.diff(users) < 0).any():
        raise ValueError("unaligned or unsorted candidate rows")
    candidate_bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    review_bounds = np.searchsorted(user, np.arange(N_USERS + 1))
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
    for uid in range(N_USERS):
        sl = slice(candidate_bounds[uid], candidate_bounds[uid + 1])
        rs = slice(review_bounds[uid], review_bounds[uid + 1])
        candidates = items[sl]
        output[sl, :4] = similarity_features(text[candidates], reviews[rs], rating[rs])
        output[sl, 4:] = similarity_features(item_reviews[candidates], reviews[rs], rating[rs])
        if uid % 8000 == 0:
            print(json.dumps({"personal_reviews": world, "users": uid,
                              "seconds": round(time.monotonic() - started)}), flush=True)
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite personal review features")
    del output
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "names": NAMES, "sha256": digest(target),
                                   "observed_rows": len(train), "seconds": time.monotonic() - started,
                                   "review_scope": "both user and item profiles use observed interactions only"}, indent=2))
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0"])
    args = parser.parse_args()
    for world in args.worlds:
        build(world)
