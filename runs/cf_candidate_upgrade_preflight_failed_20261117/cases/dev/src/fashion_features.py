from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src import sim_deploy as S
from src.candidate_expansion import data_world
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir
from src.ensemble import zscore_unseen
from src.models.textknn import TextKNN
from src.rescue_features import summarize

ROOT = Path("runs/leaderboard_push_20261114/fashion")
EMBEDDING = ROOT / "item_fashion_siglip.npy"
NAMES = ["fashion_z", "fashion_rank", "fashion_max", "fashion_mean", "fashion_top3", "fashion_positive_mean", "fashion_available"]


def embeddings() -> tuple[np.ndarray, np.ndarray]:
    receipt = json.loads(EMBEDDING.with_suffix(".json").read_text())
    if receipt["sha256"] != digest(EMBEDDING):
        raise ValueError("fashion embeddings changed")
    if receipt["identity"]["items"] != N_ITEMS:
        raise ValueError("complete catalog encoding required")
    values = np.load(EMBEDDING)
    available = np.ones(N_ITEMS, dtype=bool)
    available[receipt["missing_items"]] = False
    if values.shape != (N_ITEMS, 768) or not np.isfinite(values).all():
        raise ValueError("invalid visual embeddings")
    if not np.allclose(np.linalg.norm(values[available], axis=1), 1, atol=1e-5) or np.any(values[~available]):
        raise ValueError("invalid image normalization or missing mask")
    return values, available


def graph() -> Path:
    target, report = ROOT / "item_knn.npz", ROOT / "item_knn.json"
    paths = [Path(__file__), Path("src/models/textknn.py"), EMBEDDING, EMBEDDING.with_suffix(".json")]
    identity = {"k": 100, "power": 6.0, "inputs": {str(path): digest(path) for path in paths}}
    if report.exists():
        saved = json.loads(report.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed fashion graph")
        return target
    values, _ = embeddings()
    model = TextKNN(values, k=100, p=6.0, block=512)
    if not np.isfinite(model.S.data).all() or np.any(model.S.data < 0) or model.S.diagonal().any():
        raise ValueError("invalid frozen image graph")
    partial = target.with_suffix(".partial.npz")
    sp.save_npz(partial, model.S)
    partial.replace(target)
    report.write_text(json.dumps({"identity": identity, "sha256": digest(target)}, indent=2))
    return target


def build(world: str) -> Path:
    graph_path = graph()
    directory = ROOT / "features" / world
    directory.mkdir(parents=True, exist_ok=True)
    frame = S.fpath(world)
    paths = [Path(__file__), Path("src/rescue_features.py"), Path("src/candidate_expansion.py"),
             Path("src/context_cache.py"), Path("src/data.py"), Path("src/sim_deploy.py"),
             Path("src/boost_cv.py"), Path("src/ensemble.py"), data_dir() / "train.csv",
             EMBEDDING, EMBEDDING.with_suffix(".json"), graph_path, ROOT / "item_knn.json",
             frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "names": NAMES, "inputs": {str(path): digest(path) for path in paths}}
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed fashion features")
        return target
    train, _ = data_world(world)
    history = Histories.from_df(train)
    matrix = history.csr()
    image_graph = sp.load_npz(graph_path)
    embedding, available = embeddings()
    users, items = (np.load(frame / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if (np.diff(users) < 0).any() or len(users) != len(items):
        raise ValueError("invalid candidate alignment")
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
    for start in range(0, N_USERS, 256):
        stop = min(start + 256, N_USERS)
        sl = slice(bounds[start], bounds[stop])
        seen = matrix[start:stop]
        scores = zscore_unseen((seen @ image_graph).toarray(), seen)
        rows, columns = users[sl] - start, items[sl]
        output[sl, 0] = scores[rows, columns]
        scores[np.repeat(np.arange(stop - start), np.diff(seen.indptr)), seen.indices] = -np.inf
        order = np.argsort(-scores, axis=1, kind="stable")
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.broadcast_to(np.arange(N_ITEMS), order.shape), axis=1)
        output[sl, 1] = ranks[rows, columns]
        for user in range(start, stop):
            sub = slice(bounds[user], bounds[user + 1])
            observed = history.items[user]
            known = available[observed]
            similarity = embedding[items[sub]] @ embedding[observed[known]].T
            output[sub, 2:6] = summarize(similarity, history.ratings[user][known])
            output[sub, 6] = available[items[sub]]
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite image features")
    del output
    if any(digest(Path(path)) != sha for path, sha in identity["inputs"].items()):
        raise ValueError("feature inputs changed")
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "names": NAMES, "sha256": digest(target),
                                   "observed_rows": len(train)}, indent=2))
    print(json.dumps({"fashion_features_complete": world}), flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0", "g1", "g2", "g3"])
    args = parser.parse_args()
    for world in args.worlds:
        build(world)
