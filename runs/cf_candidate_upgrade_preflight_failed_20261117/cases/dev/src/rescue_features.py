from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src import rerank as R
from src import sim_deploy as S
from src.candidate_expansion import data_world, keys, membership
from src.context_cache import digest
from src.context_features import (
    PREF_NAMES,
    TIME_NAMES,
    DailyActivity,
    Preferences,
    department_code,
    material_vector,
)
from src.data import N_ITEMS, N_USERS, Histories, data_dir, load_item_meta
from src.semantic_probe import unseen_moments

ROOT = Path("runs/leaderboard_push_20261114/freedom/bge_clip_drop80_aux0")
OUT = Path("runs/leaderboard_push_20261114/rescue/features")
GRAPH_NAMES = ["graph_z", "graph_dot", "graph_cosine", "graph_rank"]
TEXT_NAMES = ["text_max", "text_mean", "text_top3", "text_positive_mean"]
STAT_NAMES = ["item_logpop", "item_mean_rating", "meta_avg_rating", "meta_log_nrating", "price",
              "user_len", "user_mean_rating", "store_share", "leaf_share", "cat3_share", "price_rel", "old_candidate"]
NAMES = GRAPH_NAMES + TEXT_NAMES + list(PREF_NAMES) + list(TIME_NAMES) + STAT_NAMES
K = 100


def summarize(similarity: np.ndarray, ratings: np.ndarray) -> np.ndarray:
    if not similarity.shape[1]:
        return np.zeros((len(similarity), 4), dtype=np.float32)
    count = min(3, similarity.shape[1])
    mean = similarity.mean(1)
    positive = ratings >= 4
    return np.stack([similarity.max(1), mean, np.partition(similarity, -count, axis=1)[:, -count:].mean(1),
                     similarity[:, positive].mean(1) if positive.any() else mean], axis=1)


def choose_unseen(scores: np.ndarray, seen, k: int = K) -> np.ndarray:
    result = scores.copy()
    rows = np.repeat(np.arange(len(scores)), np.diff(seen.indptr))
    result[rows, seen.indices] = -np.inf
    return np.argsort(-result, axis=1, kind="stable")[:, :k]


def build(world: str) -> Path:
    directory = OUT / world
    directory.mkdir(parents=True, exist_ok=True)
    model = ROOT / world
    manifest, completion = (json.loads((model / f"{part}.json").read_text()) for part in ("manifest", "completion"))
    for source, checksum in manifest["sources"].items():
        if digest(Path(source)) != checksum:
            raise ValueError("neural model source changed")
    vectors_path = model / "final_vectors.npy"
    if completion["epochs"] != 100 or completion["final_vectors_sha256"] != digest(vectors_path):
        raise ValueError("rescue requires the fixed completed100-epoch graph")
    if completion["checkpoint_sha256"] != digest(model / "last.pt"):
        raise ValueError("neural checkpoint changed")
    if manifest["train_sha256"] != digest(data_dir() / "train.csv"):
        raise ValueError("neural training data changed")
    old = S.fpath(world)
    paths = [Path(__file__), Path("src/rerank.py"), Path("src/context_features.py"),
             Path("src/candidate_expansion.py"), Path("src/context_cache.py"), Path("src/semantic_probe.py"),
             Path("src/data.py"), Path("src/sim_deploy.py"), Path("src/boost_cv.py"),
             data_dir() / "train.csv", data_dir() / "item_meta.jsonl", Path("artifacts/item_bge_large_rich.npy"),
             Path("artifacts/item_clip.npy"), vectors_path, model / "last.pt", model / "manifest.json",
             model / "completion.json", old / "user.npy", old / "item.npy"]
    identity = {"world": world, "k": K, "features": NAMES, "inputs": {str(path): digest(path) for path in paths}}
    report = directory / "manifest.json"
    if report.exists():
        saved = json.loads(report.read_text())
        if saved["identity"] != identity or any(digest(directory / part) != sha for part, sha in saved["outputs"].items()):
            raise ValueError("changed rescue feature cache")
        return directory
    started = time.monotonic()
    train, heldout = data_world(world)
    history = Histories.from_df(train)
    matrix = history.csr()
    vectors = np.load(vectors_path)
    if vectors.shape != (N_USERS + N_ITEMS, 64) or not np.isfinite(vectors).all():
        raise ValueError("invalid learned vectors")
    left, right = vectors[:N_USERS], vectors[N_USERS:]
    means, stds = unseen_moments(left, right, matrix)
    left_norm, right_norm = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
    top = np.empty((N_USERS, K), dtype=np.int32)
    partial = directory / "X.partial.npy"
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(N_USERS * K, len(NAMES)))
    for start in range(0, N_USERS, 256):
        stop = min(start + 256, N_USERS)
        scores = left[start:stop] @ right.T
        chosen = choose_unseen(scores, matrix[start:stop])
        top[start:stop] = chosen
        score = np.take_along_axis(scores, chosen, axis=1)
        features = np.stack([(score - means[start:stop, None]) / stds[start:stop, None], score,
                             score / np.maximum(left_norm[start:stop, None] * right_norm[chosen], 1e-8),
                             np.broadcast_to(np.arange(K), score.shape)], axis=2)
        output[start * K:stop * K, :4] = features.reshape(-1, 4)
    users = np.repeat(np.arange(N_USERS, dtype=np.int32), K)
    items = top.ravel()
    candidate_keys = keys(users, items)
    if membership(np.sort(keys(train.user_id.to_numpy(), train.item_id.to_numpy())), candidate_keys).any():
        raise ValueError("seen rescue candidates")
    old_keys = np.sort(keys(np.load(old / "user.npy"), np.load(old / "item.npy")))
    old_candidate = membership(old_keys, candidate_keys)
    text = np.load("artifacts/item_bge_large_rich.npy")
    text /= np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-8)
    metadata = load_item_meta()
    if [row["item_id"] for row in metadata] != list(range(N_ITEMS)):
        raise ValueError("metadata order mismatch")
    department = np.array([department_code(str((row.get("details") or {}).get("Department", ""))) for row in metadata])
    material = np.stack([material_vector(" ".join([str(row.get("title", "")), str(row.get("features", "")),
                        str((row.get("details") or {}).get("Material", ""))])) for row in metadata])
    preference = Preferences.build(np.load("artifacts/item_clip.npy"), department, material)
    daily = DailyActivity.build(train.item_id.to_numpy(), train.timestamp.to_numpy(), N_ITEMS)
    stats = R.item_stats(train)
    for user in range(N_USERS):
        sl = slice(user * K, (user + 1) * K)
        candidate, observed, ratings = top[user], history.items[user], history.ratings[user]
        output[sl, 4:8] = summarize(text[candidate] @ text[observed].T, ratings)
        output[sl, 8:16] = preference.features(candidate, observed, ratings)
        output[sl, 16:24] = daily.features(candidate, history.times[user])
        for column, name in enumerate(STAT_NAMES[:5], start=24):
            output[sl, column] = np.nan if name.startswith("meta_") else stats[name][candidate]
        output[sl, 29], output[sl, 30] = len(observed), ratings.mean() if len(ratings) else 0
        for column, name in enumerate(("store", "leaf", "cat3"), start=31):
            output[sl, column] = R.share_of(stats[name], observed, candidate) if len(observed) else 0
        log_price = stats["logprice"][observed]
        log_price = log_price[np.isfinite(log_price)]
        output[sl, 34] = stats["logprice"][candidate] - np.median(log_price) if len(log_price) else np.nan
        output[sl, 35] = old_candidate[sl]
        if user % 6000 == 0:
            print(json.dumps({"rescue_features": world, "users": user, "seconds": round(time.monotonic() - started)}), flush=True)
    output.flush()
    if np.isinf(output).any() or not np.isfinite(output[:, :24]).all():
        raise ValueError("invalid rescue features")
    del output
    partial.replace(directory / "X.npy")
    np.save(directory / "user.npy", users)
    np.save(directory / "item.npy", items)
    if heldout is not None:
        truth = np.sort(keys(heldout.user_id.to_numpy(), heldout.item_id.to_numpy()))
        np.save(directory / "label.npy", membership(truth, candidate_keys).astype(np.float32))
    outputs = ["X.npy", "user.npy", "item.npy"] + (["label.npy"] if heldout is not None else [])
    if any(digest(Path(path)) != sha for path, sha in identity["inputs"].items()):
        raise ValueError("input changed during rescue feature construction")
    report.write_text(json.dumps({"identity": identity, "outputs": {part: digest(directory / part) for part in outputs},
                                  "observed_rows": len(train), "novel_rows": int((~old_candidate).sum()),
                                  "seconds": time.monotonic() - started}, indent=2))
    print(json.dumps({"rescue_complete": world, "novel_rows": int((~old_candidate).sum())}), flush=True)
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0"])
    args = parser.parse_args()
    for world in args.worlds:
        build(world)
