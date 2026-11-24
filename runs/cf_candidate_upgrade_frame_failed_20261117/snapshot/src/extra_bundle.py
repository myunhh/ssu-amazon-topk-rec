from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import sim_deploy as S
from src.context_cache import digest

OUT = Path("runs/leaderboard_push_20261114/bundles")


def build(name: str, roots: list[Path], world: str) -> Path:
    if not name.isidentifier() or len(roots) < 2 or len(set(roots)) != len(roots):
        raise ValueError("a named bundle requires at least two distinct feature roots")
    paths, names, dependencies = [], [], [Path(__file__)]
    frame = S.fpath(world)
    row_inputs = {str(frame / f"{part}.npy"): digest(frame / f"{part}.npy") for part in ("user", "item")}
    for root in roots:
        path, manifest = root / world / "X.npy", root / world / "manifest.json"
        saved = json.loads(manifest.read_text())
        if saved["sha256"] != digest(path):
            raise ValueError("changed source features")
        if any(saved["identity"]["inputs"].get(key) != value for key, value in row_inputs.items()):
            raise ValueError("source feature rows do not match current candidates")
        names.extend(saved["names"])
        paths.append(path)
        dependencies.extend([path, manifest])
    if len(set(names)) != len(names):
        raise ValueError("duplicate feature names across bundle members")
    identity = {"name": name, "world": world, "names": names, "roots": [str(root) for root in roots],
                "inputs": {**row_inputs, **{str(path): digest(path) for path in dependencies}}}
    directory = OUT / name / world
    directory.mkdir(parents=True, exist_ok=True)
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["identity"] != identity or previous["sha256"] != digest(target):
            raise ValueError("changed bundle identity")
        return target
    arrays = [np.load(path, mmap_mode="r") for path in paths]
    rows = len(np.load(frame / "user.npy", mmap_mode="r"))
    if any(len(array) != rows or array.ndim != 2 for array in arrays):
        raise ValueError("unaligned feature arrays")
    if sum(array.shape[1] for array in arrays) != len(names):
        raise ValueError("feature width does not match names")
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(rows, len(names)))
    for start in range(0, rows, 250000):
        sl = slice(start, min(start + 250000, rows))
        output[sl] = np.concatenate([array[sl] for array in arrays], axis=1)
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite bundled features")
    del output
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "names": names, "sha256": digest(target)}, indent=2))
    print(json.dumps({"bundle": str(target), "features": len(names)}), flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--roots", type=Path, nargs="+", required=True)
    parser.add_argument("--worlds", nargs="+", default=["s0", "g1", "g2", "g3"])
    args = parser.parse_args()
    for world in args.worlds:
        build(args.name, args.roots, world)
