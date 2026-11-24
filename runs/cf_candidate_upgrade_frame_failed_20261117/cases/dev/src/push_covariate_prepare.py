from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import push_covariate as P
from src import world_rerank as W
from src.context_cache import digest
from src.data import load_train


def prepare(base: str, deployment: bool) -> None:
    worlds, target = (("s0", "s1", "s2"), "test") if deployment else (("g1", "g2", "g3"), "s0")
    names = P.register(base, (*worlds, target))
    directory = W.OUT / f"root_fixed_{base}_covariate" / ("deployment" if deployment else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    metadata = W.root_metadata(load_train() if deployment else B.split0()[0])
    path = directory / "root_metadata.npy"
    if path.exists() and not np.array_equal(np.load(path), metadata, equal_nan=True):
        raise ValueError("changed root metadata")
    np.save(path, metadata)
    frames = [W.Frame(world, False, base) for world in worlds]
    P.fit_domain(directory, frames, W.Frame(target, False, base), metadata, names)
    receipt = {"source_sha256": digest(Path(__file__)),
               "domain_receipt_sha256": digest(directory / "domain_training.json"),
               "scope": "domain classifier only; no recommendation model trained or evaluated"}
    (directory / "prepare_only.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-group", default="rich_temporal_preference_fashiongram")
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    prepare(args.base_group, args.deployment)
