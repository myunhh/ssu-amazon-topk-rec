from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from src import sim_deploy as S
from src.data import N_ITEMS, N_USERS, Histories
from src.ensemble import zscore_unseen
from src.gpu import worlds
from src.gpu.factors import (
    ROOT,
    Factors,
    atomic_write,
    hits_at_20,
    load_seed,
    partial,
    scores,
)
from src.gpu.train_frozen import release
from src.train import pick_device

PARTS = ("z", "rank", "logit", "probability")


def blocks(factors: list[Factors], matrix: sp.csr_matrix, users: np.ndarray, items: np.ndarray, lo: int, hi: int,
           batch: int = 256) -> Iterator[tuple[int, slice, np.ndarray, np.ndarray]]:
    """Per user batch of [lo, hi): (first user, candidate-row slice, float32 [rows, 4] z/rank/logit/probability, int32 [users, 100] top).

    Mirrors src/fashion_attention.py:features on the ensemble score; `users` is the sorted candidate user column.
    """
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    for start in range(lo, hi, batch):
        stop = min(start + batch, hi)
        score = scores(factors, slice(start, stop)).cpu().numpy()
        seen = matrix[start:stop]
        row_seen = np.repeat(np.arange(stop - start), np.diff(seen.indptr))
        score[row_seen, seen.indices] = 0
        standardized = zscore_unseen(score, seen)
        score[row_seen, seen.indices] = -np.inf
        order = np.argsort(-score, axis=1, kind="stable")
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.broadcast_to(np.arange(N_ITEMS), order.shape), axis=1)
        probability = np.exp(score - score.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        sl = slice(bounds[start], bounds[stop])
        row, col = users[sl] - start, items[sl]
        values = np.stack([standardized[row, col], ranks[row, col], score[row, col], probability[row, col]], axis=1)
        yield start, sl, values.astype(np.float32), order[:, :100].astype(np.int32)


def gpu_hits(receipt: dict, used: list[int]) -> int | None:
    """Heldout hits the receipt recorded for exactly this seed set (None when it recorded none)."""
    if used == receipt["seeds"]:
        return receipt["hits"]
    return receipt["per_seed_hits"][str(used[0])] if len(used) == 1 and receipt["per_seed_hits"] else None


def emit(expert: str, world: str, seeds: list[int] | None, device: torch.device) -> Path:
    root = ROOT / expert
    directory, method, output_dir = root / world, root / "method.json", root / "features" / world
    receipt = json.loads((directory / "receipt.json").read_text())
    if receipt["world_identity"] != worlds.verify(world):
        raise ValueError("receipt was trained on a different world")
    if receipt["method_sha256"] != worlds.digest(method):
        raise ValueError("receipt does not match the locked method")
    used = sorted(seeds) if seeds else receipt["seeds"]
    if not used or not set(used) <= set(receipt["seeds"]):
        raise ValueError(f"seeds {used} are not all in the receipt {receipt['seeds']}")
    npz = [directory / f"seed{seed}.npz" for seed in used]
    if any(worlds.digest(path) != receipt["files"][path.name] for path in npz):
        raise ValueError("factor file differs from its receipt")
    frame = S.fpath(world)
    paths = [frame / "user.npy", frame / "item.npy", method, directory / "receipt.json", *npz,
             Path("src/ensemble.py"), Path("src/gpu/emit.py"), Path("src/gpu/factors.py")]
    identity = {"expert": expert, "world": world, "seeds": used, "inputs": {str(path): worlds.digest(path) for path in paths}}
    target, manifest, top_path = output_dir / "X.npy", output_dir / "manifest.json", output_dir / "top100.npy"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != worlds.digest(target):
            raise ValueError("changed gpu feature cache; remove the directory to regenerate")
        return target
    output_dir.mkdir(parents=True, exist_ok=True)
    observed, truth = worlds.data_world(world)
    matrix = Histories.from_df(observed).csr()
    factors = [load_seed(path, device) for path in npz]
    users, items = (np.load(frame / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if len(users) != len(items) or (np.diff(users) < 0).any():
        raise ValueError("unaligned candidate rows")
    names = [f"{expert}_{part}" for part in PARTS]
    output = np.lib.format.open_memmap(partial(target), mode="w+", dtype=np.float32, shape=(len(users), len(names)))
    top = np.empty((N_USERS, 100), dtype=np.int32)
    for start, sl, values, block_top in blocks(factors, matrix, users, items, 0, N_USERS):
        output[sl] = values
        top[start:start + len(block_top)] = block_top
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite gpu features or seen candidate")
    del output, factors
    if {str(path): worlds.digest(path) for path in paths} != identity["inputs"]:
        raise ValueError("gpu feature inputs changed while scoring")
    partial(target).replace(target)
    temporary = partial(top_path)
    with temporary.open("wb") as handle:
        np.save(handle, top)
    temporary.replace(top_path)
    hits, denominator = (None, None) if truth is None else hits_at_20(top, truth)
    record = {"identity": identity, "names": names, "sha256": worlds.digest(target), "observed_rows": len(observed),
              "top100_sha256": worlds.digest(top_path), "hits": hits, "denominator": denominator,
              "recall": None if hits is None else hits / denominator, "hits_gpu": gpu_hits(receipt, used)}
    atomic_write(manifest, json.dumps(record, indent=2))
    if hits is not None and record["hits_gpu"] is not None and abs(hits - record["hits_gpu"]) > 3:
        print(json.dumps({"warning": "emitted hits differ from the GPU receipt", "world": world, "hits": hits,
                          "hits_gpu": record["hits_gpu"]}), flush=True)
    print(json.dumps({"gpu_features": world, "expert": expert, "seeds": used, "hits": hits, "hits_gpu": record["hits_gpu"]}),
          flush=True)
    release(device)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert", required=True)
    parser.add_argument("--worlds", nargs="+", required=True, choices=worlds.WORLDS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    args = parser.parse_args()
    device = torch.device(args.device) if args.device else pick_device()
    for world in args.worlds:
        emit(args.expert, world, args.seeds, device)
