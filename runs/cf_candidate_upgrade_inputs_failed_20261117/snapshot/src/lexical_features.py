from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src import sim_deploy as S
from src.candidate_expansion import data_world
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir, load_item_meta
from src.features import item_text

OUT = Path("runs/leaderboard_push_20261114/lexical")
NAMES = ["lexical_max", "lexical_mean", "lexical_top3", "lexical_positive_mean"]
CONFIG = {"stop_words": "english", "sublinear_tf": True, "min_df": 2, "max_df": 0.5,
          "ngram_range": [1, 2], "max_features": 100000}


def gram() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    target, manifest = OUT / "gram.npy", OUT / "gram.json"
    paths = [Path(__file__), Path("src/features.py"), Path("src/data.py"), Path("src/context_cache.py"),
             data_dir() / "item_meta.jsonl"]
    identity = {"config": CONFIG, "inputs": {str(path): digest(path) for path in paths}}
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["identity"] != identity or previous["sha256"] != digest(target):
            raise ValueError("changed lexical catalog cache")
        return target
    metadata = load_item_meta()
    if [row["item_id"] for row in metadata] != list(range(N_ITEMS)):
        raise ValueError("catalog item order mismatch")
    settings = {**CONFIG, "ngram_range": tuple(CONFIG["ngram_range"]), "dtype": np.float32}
    vectorizer = TfidfVectorizer(**settings)
    vectors = vectorizer.fit_transform([item_text(row) for row in metadata])
    partial = target.with_suffix(".partial.npy")
    matrix = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(N_ITEMS, N_ITEMS))
    right = vectors.T.tocsc()
    for start in range(0, N_ITEMS, 256):
        stop = min(start + 256, N_ITEMS)
        matrix[start:stop] = np.clip((vectors[start:stop] @ right).toarray(), 0, 1)
    matrix.flush()
    if not np.isfinite(matrix).all():
        raise ValueError("nonfinite lexical similarity")
    del matrix
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "sha256": digest(target),
                                   "vocabulary_size": len(vectorizer.vocabulary_),
                                   "scope": "only provided catalog text; no interaction or rating aggregates"}, indent=2))
    print(json.dumps({"lexical_gram": str(target), "vocabulary": len(vectorizer.vocabulary_)}), flush=True)
    return target


def build(world: str, gram_path: Path) -> Path:
    directory = OUT / "features" / world
    directory.mkdir(parents=True, exist_ok=True)
    frame = S.fpath(world)
    paths = [Path(__file__), Path("src/data.py"), Path("src/context_cache.py"), Path("src/candidate_expansion.py"),
             Path("src/sim_deploy.py"), Path("src/boost_cv.py"), data_dir() / "train.csv",
             gram_path, OUT / "gram.json", frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "names": NAMES, "inputs": {str(path): digest(path) for path in paths}}
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["identity"] != identity or previous["sha256"] != digest(target):
            raise ValueError("changed lexical history features")
        return target
    started = time.monotonic()
    train, _ = data_world(world)
    history = Histories.from_df(train)
    matrix = np.load(gram_path, mmap_mode="r")
    users, items = (np.load(frame / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if len(users) != len(items) or (np.diff(users) < 0).any():
        raise ValueError("unaligned or unsorted candidates")
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
    for user in range(N_USERS):
        sl = slice(bounds[user], bounds[user + 1])
        if not len(history.items[user]):
            output[sl] = 0
            continue
        similarity = matrix[np.ix_(items[sl], history.items[user])]
        output[sl, 0], output[sl, 1] = similarity.max(1), similarity.mean(1)
        count = min(3, similarity.shape[1])
        output[sl, 2] = np.partition(similarity, -count, axis=1)[:, -count:].mean(1)
        positive = history.ratings[user] >= 4
        output[sl, 3] = similarity[:, positive].mean(1) if positive.any() else output[sl, 1]
    output.flush()
    if not np.isfinite(output).all() or (output < 0).any() or (output > 1.00001).any():
        raise ValueError("invalid lexical feature values")
    del output
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "names": NAMES, "sha256": digest(target),
                                   "observed_rows": len(train), "seconds": time.monotonic() - started}, indent=2))
    print(json.dumps({"lexical_features": world, "seconds": round(time.monotonic() - started)}), flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0", "g1", "g2", "g3"])
    args = parser.parse_args()
    gram_path = gram()
    for world in args.worlds:
        build(world, gram_path)
