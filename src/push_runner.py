from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import world_rerank as W
from src.context_cache import digest
from src.context_features import TIME_NAMES
from src.data import load_train

JOINT = Path("runs/leaderboard_push_20261114/joint_features")
BASE_GROUPS = tuple(W.EXTRAS)


def prepare_base(group: str, world: str) -> Path | None:
    if group == "none":
        return None
    if group == "rich":
        from src.rich_text_trial import build
    elif group == "temporal":
        from src.temporal_support import build
    elif group == "preference":
        from src.context_cache import build
    elif group == "slim":
        from src.slim_rerank import features as build
    else:
        raise ValueError(f"unknown feature group: {group}")
    return build(world)


def prepare(group: str, worlds: tuple[str, ...]) -> None:
    if group in BASE_GROUPS:
        for world in worlds:
            prepare_base(group, world)
        return
    members = group.split("_")
    if len(set(members)) != len(members) or any(m not in BASE_GROUPS or m == "none" for m in members):
        raise ValueError("invalid combined feature group")
    names = [name for member in members for name in W.EXTRAS[member][1]]
    W.EXTRAS[group] = (JOINT / group, names)
    for world in worlds:
        paths = [prepare_base(member, world) for member in members]
        identity = {"members": members, "world": world, "names": names,
                    "source_sha256": digest(Path(__file__)), "inputs": {str(p): digest(p) for p in paths}}
        directory = JOINT / group / world
        directory.mkdir(parents=True, exist_ok=True)
        target, manifest = directory / "X.npy", directory / "manifest.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if saved["identity"] != identity or saved["sha256"] != digest(target):
                raise ValueError("changed combined feature cache")
            continue
        arrays = [np.load(path, mmap_mode="r") for path in paths]
        if len({len(array) for array in arrays}) != 1:
            raise ValueError("unaligned combined features")
        partial = target.with_suffix(".partial.npy")
        output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(arrays[0]), len(names)))
        for start in range(0, len(output), 250000):
            sl = slice(start, min(start + 250000, len(output)))
            values = [array[sl, len(TIME_NAMES):] if member == "preference" else array[sl]
                      for member, array in zip(members, arrays)]
            output[sl] = np.concatenate(values, axis=1)
        output.flush()
        if not np.isfinite(output).all():
            raise ValueError("nonfinite combined features")
        del output
        partial.replace(target)
        manifest.write_text(json.dumps({"identity": identity, "sha256": digest(target)}, indent=2))


def safe_run(group: str, expanded: bool, mode: str, seeds: list[int], deployment: bool) -> None:
    suffix = "expanded" if expanded else "fixed"
    directory = W.OUT / f"{mode}_{suffix}_{group}" / ("deployment" if deployment else "validation")
    metadata_path = directory / "root_metadata.npy"
    if mode == "root" and metadata_path.exists():
        expected = W.root_metadata(load_train() if deployment else B.split0()[0])
        if not np.array_equal(np.load(metadata_path), expected, equal_nan=True):
            raise ValueError("root metadata changed; refusing to overwrite an existing run")
    worlds = ("s0", "s1", "s2", "test") if deployment else ("g1", "g2", "g3", "s0")
    prepare(group, worlds)
    W.run(group, expanded, mode, seeds, deployment)
    (directory / "runner.json").write_text(json.dumps({"source_sha256": digest(Path(__file__)), "group": group,
                                                       "expanded": expanded, "metadata": mode, "seeds": seeds,
                                                       "deployment": deployment}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", default=["none"])
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--metadata", choices=["root", "original"], default="root")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    for group in args.groups:
        safe_run(group, args.expanded, args.metadata, args.seeds, args.deployment)
