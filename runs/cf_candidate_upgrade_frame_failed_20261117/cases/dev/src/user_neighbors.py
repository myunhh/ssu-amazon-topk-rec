from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src import sim_deploy as S
from src.candidate_expansion import data_world, keys, membership
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir
from src.ensemble import zscore_unseen

OUT = Path("runs/leaderboard_push_20261114/user_neighbors")
NAMES = ["userknn_z", "userknn_rank", "userknn_probability", "userknn_support_fraction", "userknn_concentration"]


def neighbor_graph(matrix: sp.csr_matrix, k: int = 100) -> sp.csr_matrix:
    count = np.asarray(matrix.sum(axis=0)).ravel()
    idf = np.log((matrix.shape[0] + 1) / (count + 1)).astype(np.float32)
    weighted = matrix.multiply(idf).tocsr()
    norm = np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel())
    weighted = sp.diags(1 / np.maximum(norm, 1e-8)) @ weighted
    similarity = (weighted @ weighted.T).tocsr()
    similarity.setdiag(0)
    similarity.eliminate_zeros()
    for user in range(similarity.shape[0]):
        start, stop = similarity.indptr[user:user + 2]
        values = similarity.data[start:stop]
        if len(values) > k:
            keep = np.argpartition(-values, k - 1)[:k]
            mask = np.ones(len(values), bool)
            mask[keep] = False
            values[mask] = 0
    similarity.eliminate_zeros()
    similarity.data **= 2
    neighbor_length = np.asarray(matrix.sum(axis=1)).ravel()
    similarity = similarity @ sp.diags(1 / np.sqrt(np.maximum(neighbor_length, 1)))
    mass = np.asarray(similarity.sum(axis=1)).ravel()
    return (sp.diags(1 / np.maximum(mass, 1e-12)) @ similarity).tocsr()


def build(world: str) -> Path:
    directory, frame = OUT / world, S.fpath(world)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), Path("src/data.py"), Path("src/candidate_expansion.py"),
             Path("src/context_cache.py"), Path("src/sim_deploy.py"), Path("src/boost_cv.py"),
             Path("src/ensemble.py"), data_dir() / "train.csv", frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "neighbors": 100, "cosine_power": 2, "names": NAMES,
                "inputs": {str(path): digest(path) for path in paths},
                "method": "IDF-weighted user cosine; exclude self; top100; squared similarity / sqrt(neighbor length); row normalize"}
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target) or saved["top100_sha256"] != digest(directory / "top100.npy"):
            raise ValueError("changed user-neighbor features")
        return target
    train, heldout = data_world(world)
    history = Histories.from_df(train)
    matrix = history.csr().astype(np.float32)
    graph = neighbor_graph(matrix)
    if graph.diagonal().any() or not np.isfinite(graph.data).all() or np.any(graph.data < 0):
        raise ValueError("invalid neighbor graph")
    users, items = (np.load(frame / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if len(users) != len(items) or (np.diff(users) < 0).any():
        raise ValueError("unaligned candidates")
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
    top = np.empty((N_USERS, 100), np.int32)
    for start in range(0, N_USERS, 256):
        stop = min(start + 256, N_USERS)
        sl = slice(bounds[start], bounds[stop])
        rows, columns = users[sl] - start, items[sl]
        block, seen = graph[start:stop], matrix[start:stop]
        score = (block @ matrix).toarray()
        output[sl, 2] = score[rows, columns]
        z = zscore_unseen(score, seen)
        output[sl, 0] = z[rows, columns]
        score[np.repeat(np.arange(stop - start), np.diff(seen.indptr)), seen.indices] = -np.inf
        order = np.argsort(-score, axis=1, kind="stable")
        top[start:stop] = order[:, :100]
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.broadcast_to(np.arange(N_ITEMS), order.shape), axis=1)
        output[sl, 1] = rank[rows, columns]
        support = block.copy()
        support.data[:] = 1
        count = (support @ matrix).toarray()
        output[sl, 3] = count[rows, columns] / np.maximum(np.diff(block.indptr)[rows], 1)
        second = (block.multiply(block) @ matrix).toarray()
        probability = output[sl, 2]
        output[sl, 4] = second[rows, columns] / np.maximum(probability ** 2, 1e-20)
        if start % 8192 == 0:
            print(json.dumps({"userknn": world, "users": stop}), flush=True)
    output.flush()
    if not np.isfinite(output).all() or np.any(output[:, 2:] < 0) or np.any(output[:, 2:] > 1.0001):
        raise ValueError("invalid user-neighbor summaries")
    del output
    if any(digest(Path(path)) != checksum for path, checksum in identity["inputs"].items()):
        raise ValueError("neighbor inputs changed")
    partial.replace(target)
    np.save(directory / "top100.npy", top)
    evaluation = None
    if heldout is not None:
        truth = np.sort(keys(heldout.user_id.to_numpy(), heldout.item_id.to_numpy()))
        positive = membership(truth, keys(np.arange(N_USERS)[:, None], top))
        denominator = int(np.minimum(np.bincount(heldout.user_id, minlength=N_USERS), 20).sum())
        evaluation = {"hits": int(positive[:, :20].sum()), "top100_positive": int(positive.sum()),
                      "denominator": denominator, "recall": float(positive[:, :20].sum() / denominator)}
    manifest.write_text(json.dumps({"identity": identity, "names": NAMES, "sha256": digest(target),
                                   "top100_sha256": digest(directory / "top100.npy"), "evaluation": evaluation,
                                   "observed_rows": len(train)}, indent=2))
    print(json.dumps({"userknn_complete": world, "evaluation": evaluation}), flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0"])
    args = parser.parse_args()
    for world in args.worlds:
        build(world)
