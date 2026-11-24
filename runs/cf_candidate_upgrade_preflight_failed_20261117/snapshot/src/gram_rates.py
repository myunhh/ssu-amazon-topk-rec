from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import sim_deploy as S
from src.candidate_expansion import data_world
from src.context_cache import digest
from src.data import N_USERS, data_dir
from src.rich_gram import build as build_gram

OUT = Path("runs/leaderboard_push_20261114/rich_gram_rates/features")


def build(world: str) -> Path:
    source = build_gram(world)
    source_manifest = source.parent / "manifest.json"
    saved = json.loads(source_manifest.read_text())
    names = list(saved["names"])
    column = names.index("richgram_npos")
    names[column] = "richgram_positive_fraction"
    frame = S.fpath(world)
    dependencies = [Path(__file__), Path("src/data.py"), Path("src/candidate_expansion.py"),
                    Path("src/sim_deploy.py"), Path("src/boost_cv.py"), Path("src/context_cache.py"),
                    data_dir() / "train.csv", source, source_manifest, frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "transform": "positive contribution count / observed user history length",
                "inputs": {str(path): digest(path) for path in dependencies}}
    directory = OUT / world
    directory.mkdir(parents=True, exist_ok=True)
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["identity"] != identity or previous["sha256"] != digest(target):
            raise ValueError("changed normalized Gram features")
        return target
    train, _ = data_world(world)
    length = np.bincount(train.user_id, minlength=N_USERS)
    users = np.load(frame / "user.npy", mmap_mode="r")
    values = np.load(source, mmap_mode="r")
    if len(users) != len(values) or (length[users] <= 0).any():
        raise ValueError("invalid observed history lengths")
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=values.shape)
    for start in range(0, len(users), 250000):
        sl = slice(start, min(start + 250000, len(users)))
        output[sl] = values[sl]
        output[sl, column] /= length[users[sl]]
    output.flush()
    if not np.isfinite(output).all() or (output[:, column] < 0).any() or (output[:, column] > 1).any():
        raise ValueError("invalid positive support fraction")
    del output
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "names": names, "sha256": digest(target),
                                   "observed_rows": len(train)}, indent=2))
    print(json.dumps({"gram_rates": str(target)}), flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0", "g1", "g2", "g3"])
    args = parser.parse_args()
    for world in args.worlds:
        build(world)
