from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src import sim_deploy as S
from src.candidate_expansion import data_world, keys, membership
from src.context_cache import digest
from src.data import N_USERS, Histories, data_dir
from src.ensemble import zscore_unseen
from src.rerank import ranks_of

OUT = Path("runs/leaderboard_push_20261114/neighbors")
COUNTS = (30, 100, 300)
NAMES = [name for count in COUNTS for name in (f"z_usercf{count}", f"rank_usercf{count}")]
NAMES += ["usercf100_support", "usercf100_weight"]


def neighborhood(matrix: sp.csr_matrix, maximum: int = 300, shrink: float = 5.0) -> sp.csr_matrix:
    n_users = matrix.shape[0]
    popularity = np.asarray(matrix.sum(0)).ravel()
    weighted = matrix @ sp.diags(np.sqrt(np.log((n_users + 1) / (popularity + 1))))
    norm = np.sqrt(np.asarray(weighted.power(2).sum(1)).ravel())
    weighted = (sp.diags(1 / np.maximum(norm, 1e-8)) @ weighted).tocsr()
    row_parts, column_parts, value_parts = [], [], []
    for start in range(0, n_users, 256):
        stop = min(start + 256, n_users)
        common = (matrix[start:stop] @ matrix.T).tocsr()
        common.data /= common.data + shrink
        similarity = (weighted[start:stop] @ weighted.T).multiply(common).tocsr()
        for offset in range(stop - start):
            user = start + offset
            lo, hi = similarity.indptr[offset:offset + 2]
            columns, values = similarity.indices[lo:hi], similarity.data[lo:hi]
            keep = (columns != user) & (values > 0)
            columns, values = columns[keep], values[keep]
            if len(values) > maximum:
                selected = np.argpartition(-values, maximum - 1)[:maximum]
                columns, values = columns[selected], values[selected]
            order = np.lexsort((columns, -values))
            row_parts.append(np.full(len(order), user, dtype=np.int32))
            column_parts.append(columns[order])
            value_parts.append(values[order].astype(np.float32))
    graph = sp.csr_matrix((np.concatenate(value_parts), (np.concatenate(row_parts), np.concatenate(column_parts))),
                          shape=(n_users, n_users))
    return graph


def truncate(graph: sp.csr_matrix, count: int, power: float = 2.0) -> sp.csr_matrix:
    indptr = np.zeros(graph.shape[0] + 1, dtype=np.int64)
    columns, values = [], []
    for user in range(graph.shape[0]):
        lo, hi = graph.indptr[user:user + 2]
        order = np.lexsort((graph.indices[lo:hi], -graph.data[lo:hi]))[:count]
        columns.append(graph.indices[lo:hi][order])
        values.append(graph.data[lo:hi][order] ** power)
        indptr[user + 1] = indptr[user] + len(order)
    return sp.csr_matrix((np.concatenate(values), np.concatenate(columns), indptr), shape=graph.shape)


def coverage(top: np.ndarray, heldout, frame: Path) -> dict:
    old_user, old_item, old_label = (np.load(frame / f"{name}.npy", mmap_mode="r") for name in ("user", "item", "label"))
    old_keys = np.sort(keys(old_user, old_item))
    truth = np.sort(keys(heldout.user_id.to_numpy(), heldout.item_id.to_numpy()))
    query = keys(np.arange(N_USERS)[:, None], top)
    correct, old = membership(truth, query), membership(old_keys, query)
    denominator = int(np.minimum(np.bincount(heldout.user_id, minlength=N_USERS), 20).sum())
    previous = np.bincount(old_user, weights=old_label, minlength=N_USERS)
    extra = (correct & ~old).sum(1)
    return {"hits20": int(correct[:, :20].sum()), "recall20": float(correct[:, :20].sum() / denominator),
            "retrieved_true100": int(correct.sum()), "new_true100": int(extra.sum()),
            "union_oracle20": float(np.minimum(previous + extra, 20).sum() / denominator),
            "denominator": denominator, "scope": "retrieval coverage, not reranker improvement"}


def build(world: str) -> Path:
    directory = OUT / "features" / world
    directory.mkdir(parents=True, exist_ok=True)
    frame = S.fpath(world)
    dependencies = [Path(__file__), Path("src/data.py"), Path("src/sim_deploy.py"), Path("src/boost_cv.py"),
                    Path("src/context_cache.py"), Path("src/candidate_expansion.py"), Path("src/ensemble.py"),
                    Path("src/rerank.py"), data_dir() / "train.csv", frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "neighbors": COUNTS, "shrink": 5.0, "power": 2.0,
                "inputs": {str(path): digest(path) for path in dependencies}}
    identity = json.loads(json.dumps(identity))
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed neighborhood feature cache")
        return target
    train, heldout = data_world(world)
    matrix = Histories.from_df(train).csr()
    started = time.monotonic()
    graph = neighborhood(matrix)
    print(json.dumps({"neighbor_graph": world, "edges": graph.nnz, "seconds": round(time.monotonic() - started)}), flush=True)
    users, items = (np.load(frame / f"{name}.npy", mmap_mode="r") for name in ("user", "item"))
    if len(users) != len(items) or (np.diff(users) < 0).any():
        raise ValueError("unaligned or unsorted candidates")
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
    top = np.empty((N_USERS, 100), dtype=np.int32)
    for index, count in enumerate(COUNTS):
        neighbors = truncate(graph, count)
        support = neighbors.copy() if count == 100 else None
        if support is not None:
            support.data[:] = 1
        for start in range(0, N_USERS, 256):
            stop = min(start + 256, N_USERS)
            sl = slice(bounds[start], bounds[stop])
            row, col = users[sl] - start, items[sl]
            raw = (neighbors[start:stop] @ matrix).toarray()
            seen = matrix[start:stop]
            scores = zscore_unseen(raw, seen)
            scores[np.repeat(np.arange(stop - start), np.diff(seen.indptr)), seen.indices] = -np.inf
            output[sl, 2 * index] = scores[row, col]
            output[sl, 2 * index + 1] = ranks_of(scores)[row, col]
            if count == 100:
                output[sl, -1] = raw[row, col]
                output[sl, -2] = (support[start:stop] @ matrix).toarray()[row, col]
                chosen = np.argpartition(-scores, 99, axis=1)[:, :100]
                order = np.argsort(-np.take_along_axis(scores, chosen, axis=1), axis=1, kind="stable")
                top[start:stop] = np.take_along_axis(chosen, order, axis=1)
        del neighbors, support
        print(json.dumps({"neighbor_features": world, "count": count, "seconds": round(time.monotonic() - started)}), flush=True)
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite neighborhood features")
    del output, graph
    gc.collect()
    partial.replace(target)
    np.save(directory / "top100.npy", top)
    report = coverage(top, heldout, frame) if heldout is not None else None
    record = {"identity": identity, "names": NAMES, "sha256": digest(target),
              "observed_rows": len(train), "retrieval": report, "seconds": time.monotonic() - started,
              "top100_sha256": digest(directory / "top100.npy")}
    manifest.write_text(json.dumps(record, indent=2))
    print(json.dumps({"neighbors_complete": world, **record}), flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0"])
    args = parser.parse_args()
    for world in args.worlds:
        build(world)
