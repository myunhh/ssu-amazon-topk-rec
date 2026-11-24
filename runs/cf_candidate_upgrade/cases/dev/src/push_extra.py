from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import sim_deploy as S
from src import world_rerank as W
from src.context_cache import digest
from src.context_features import TIME_NAMES
from src.data import load_train
from src.push_runner import prepare

OUT = Path("runs/leaderboard_push_20261114/extra_features")


def run(base_group: str, extra_root: Path, label: str, seeds: list[int], deployment: bool) -> None:
    if not label.isidentifier():
        raise ValueError("invalid feature label")
    group = base_group + "_" + label
    worlds = ("s0", "s1", "s2", "test") if deployment else ("g1", "g2", "g3", "s0")
    prepare(base_group, worlds)
    names = None
    for world in worlds:
        extra_dir = extra_root / world
        extra_manifest = extra_dir / "manifest.json"
        saved = json.loads(extra_manifest.read_text())
        extra_path = extra_dir / "X.npy"
        if saved["sha256"] != digest(extra_path):
            raise ValueError("changed extra features")
        inputs = saved["identity"]["inputs"]
        for part in ("user", "item"):
            path = S.fpath(world) / f"{part}.npy"
            if inputs.get(str(path)) != digest(path):
                raise ValueError("extra features do not bind the current candidate order")
        current_names = W.EXTRAS[base_group][1] + saved["names"]
        if len(set(S.FEATS + current_names)) != len(S.FEATS + current_names):
            raise ValueError("duplicate feature names")
        if names is not None and names != current_names:
            raise ValueError("worlds have different feature names")
        names = current_names
        base_path = W.extra_path(base_group, world)
        dependencies = [extra_path, extra_manifest, Path(__file__), Path("src/push_runner.py")]
        if base_path is not None:
            dependencies.append(base_path)
        identity = {"base_group": base_group, "label": label, "names": names, "world": world,
                    "inputs": {str(path): digest(path) for path in dependencies}}
        directory = OUT / group / world
        directory.mkdir(parents=True, exist_ok=True)
        target, manifest = directory / "X.npy", directory / "manifest.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if previous["identity"] != identity or previous["sha256"] != digest(target):
                raise ValueError("changed combined extra features")
            continue
        extra = np.load(extra_path, mmap_mode="r")
        base = np.load(base_path, mmap_mode="r") if base_path is not None else None
        if base_group == "preference":
            base = base[:, len(TIME_NAMES):]
        rows = len(np.load(S.fpath(world) / "user.npy", mmap_mode="r"))
        if len(extra) != rows or extra.shape[1] != len(saved["names"]) or (base is not None and len(base) != rows):
            raise ValueError("extra feature shape mismatch")
        partial = target.with_suffix(".partial.npy")
        output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(rows, len(names)))
        for start in range(0, rows, 250000):
            sl = slice(start, min(start + 250000, rows))
            output[sl] = np.concatenate([base[sl], extra[sl]], axis=1) if base is not None else extra[sl]
        output.flush()
        if not np.isfinite(output).all():
            raise ValueError("nonfinite extra feature")
        del output
        partial.replace(target)
        manifest.write_text(json.dumps({"identity": identity, "sha256": digest(target)}, indent=2))
    W.EXTRAS[group] = (OUT / group, names)
    model_dir = W.OUT / f"root_fixed_{group}" / ("deployment" if deployment else "validation")
    root_path = model_dir / "root_metadata.npy"
    expected = W.root_metadata(load_train() if deployment else B.split0()[0])
    if root_path.exists() and not np.array_equal(np.load(root_path), expected, equal_nan=True):
        raise ValueError("root metadata changed")
    W.run(group, False, "root", seeds, deployment)
    method = {"base_group": base_group, "extra_root": str(extra_root), "label": label,
              "source_sha256": digest(Path(__file__)),
              "feature_manifests": {world: digest(OUT / group / world / "manifest.json") for world in worlds}}
    (model_dir / "extra_method.json").write_text(json.dumps(method, indent=2))
    if not deployment:
        denominator = S.outer_eval()["den"]
        comparisons = {}
        for name in [f"seed{seed}" for seed in seeds] + (["bag"] if len(seeds) > 1 else []):
            control = W.OUT / f"root_fixed_{base_group}" / "validation" / f"{name}_hits.npy"
            if control.exists():
                comparisons[name] = {"control": str(control),
                                     "comparison": B.compare(np.load(model_dir / f"{name}_hits.npy"), np.load(control), denominator)}
        (model_dir / "extra_comparison.json").write_text(json.dumps(comparisons, indent=2))
        print(json.dumps({"extra_comparisons": comparisons}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-group", default="rich_temporal")
    parser.add_argument("--extra-root", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    run(args.base_group, args.extra_root, args.label, args.seeds, args.deployment)
