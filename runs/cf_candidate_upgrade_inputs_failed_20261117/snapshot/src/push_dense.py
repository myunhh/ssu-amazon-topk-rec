from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import sim_deploy as S
from src import world_rerank as W
from src.context_cache import digest
from src.data import load_train
from src.push_full import all_rows
from src.push_runner import prepare

MISSING = -1_000_000.0


def impute(values: np.ndarray) -> np.ndarray:
    if np.isinf(values).any():
        raise ValueError("infinite features are not valid missing values")
    result = values.copy()
    result[np.isnan(result)] = MISSING
    return result


def run(base_group: str, seeds: list[int], deployment: bool, full: bool) -> None:
    if base_group == "preference":
        raise ValueError("use combined preference features")
    worlds = ("s0", "s1", "s2", "test") if deployment else ("g1", "g2", "g3", "s0")
    prepare(base_group, worlds)
    group = base_group + ("_densefull" if full else "_dense20")
    W.EXTRAS[group] = W.EXTRAS[base_group]
    directory = W.OUT / f"root_fixed_{group}" / ("deployment" if deployment else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    specification = {"base_group": base_group, "missing_value": MISSING,
                     "sampling": "all rows with unit weights" if full else "all positives plus20% negatives with weight5",
                     "semantic_change": "sentinel-imputed numerical splits differ from native learned missing branches",
                     "sources": {str(path): digest(path) for path in (Path(__file__), Path("src/push_full.py"),
                                                Path("src/push_runner.py"), Path("src/world_rerank.py"))}}
    method = directory / "dense_method.json"
    if method.exists() and json.loads(method.read_text()) != specification:
        raise ValueError("changed dense experiment identity")
    method.write_text(json.dumps(specification, indent=2))
    root_path = directory / "root_metadata.npy"
    expected = W.root_metadata(load_train() if deployment else B.split0()[0])
    if root_path.exists() and not np.array_equal(np.load(root_path), expected, equal_nan=True):
        raise ValueError("root metadata changed")
    original_values, original_sampler = W.Frame.values, W.sample_rows

    def values(frame, rows, metadata, count_fix):
        return impute(original_values(frame, rows, metadata, count_fix))

    try:
        W.Frame.values = values
        if full:
            W.sample_rows = all_rows
        W.run(group, False, "root", seeds, deployment)
    finally:
        W.Frame.values, W.sample_rows = original_values, original_sampler
    if not deployment:
        denominator = S.outer_eval()["den"]
        comparisons = {}
        for name in [f"seed{seed}" for seed in seeds] + (["bag"] if len(seeds) > 1 else []):
            control = W.OUT / f"root_fixed_{base_group}" / "validation" / f"{name}_hits.npy"
            if control.exists():
                comparisons[name] = {"control": str(control), "comparison": B.compare(
                    np.load(directory / f"{name}_hits.npy"), np.load(control), denominator)}
        (directory / "dense_comparison.json").write_text(json.dumps(comparisons, indent=2))
        print(json.dumps({"dense_comparisons": comparisons}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="rich_temporal_preference")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--deployment", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    run(args.group, args.seeds, args.deployment, args.full)
