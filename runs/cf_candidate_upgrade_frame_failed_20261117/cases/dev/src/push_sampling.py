from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from src import boost_cv as B
from src import sim_deploy as S
from src import world_rerank as W
from src.context_cache import digest
from src.data import load_train
from src.push_runner import prepare


def hard_sample(labels: np.ndarray, rank: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if labels.shape != rank.shape or not np.isfinite(rank).all():
        raise ValueError("invalid training labels or ranks")
    forced = (labels > 0) | (rank <= 60)
    selected = forced | (np.random.default_rng(seed).random(len(labels)) < 0.1)
    rows = np.flatnonzero(selected)
    weights = np.where(forced[rows], 1.0, 10.0).astype(np.float32)
    return rows, weights


class HardIterator(xgb.DataIter):
    def __init__(self, frames: list[W.Frame], metadata: np.ndarray | None, seed: int, names: list[str]):
        super().__init__(release_data=True)
        self.frames, self.metadata, self.names = frames, metadata, names
        self.rows, self.weights, self.stats, self.batches = [], [], [], []
        worlds = list(dict.fromkeys(frame.world for frame in frames))
        for index, frame in enumerate(frames):
            if frame.label is None or frame.novel:
                raise ValueError("fixed labeled frames required")
            sampling_seed = 41000 + 100 * seed + worlds.index(frame.world)
            rank = frame.X[:, S.FEATS.index("blend_rank")]
            rows, weights = hard_sample(frame.label, rank, sampling_seed)
            self.rows.append(rows)
            self.weights.append(weights)
            self.stats.append({"world": frame.world, "novel": False, "rows": len(rows),
                               "positives": int(frame.label[rows].sum()), "weighted_rows": float(weights.sum()),
                               "hard_rows": int((rank[rows] <= 60).sum()), "sampling_seed": sampling_seed})
            self.batches.extend((index, start, min(start + 500000, len(rows))) for start in range(0, len(rows), 500000))
        self.position = 0

    def reset(self) -> None:
        self.position = 0

    def next(self, input_data) -> bool:
        if self.position == len(self.batches):
            return False
        index, start, stop = self.batches[self.position]
        frame, rows = self.frames[index], self.rows[index][start:stop]
        input_data(data=frame.values(rows, self.metadata, False), label=frame.label[rows],
                   weight=self.weights[index][start:stop], feature_names=self.names)
        self.position += 1
        return True


def run(base_group: str, seeds: list[int], deployment: bool) -> None:
    if base_group == "preference":
        raise ValueError("standalone preference cache is not supported by this sampler")
    group = base_group + "_hard60"
    worlds = ("s0", "s1", "s2", "test") if deployment else ("g1", "g2", "g3", "s0")
    prepare(base_group, worlds)
    W.EXTRAS[group] = W.EXTRAS[base_group]
    directory = W.OUT / f"root_fixed_{group}" / ("deployment" if deployment else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    identity = {"base_group": base_group, "hard_rank_inclusive": 60, "easy_probability": 0.1,
                "weight": "inverse inclusion probability", "expanded": False,
                "sources": {str(path): digest(path) for path in (Path(__file__), Path("src/push_runner.py"), Path("src/world_rerank.py"))}}
    method_path = directory / "method.json"
    if method_path.exists() and json.loads(method_path.read_text()) != identity:
        raise ValueError("changed hard-negative training method")
    method_path.write_text(json.dumps(identity, indent=2))
    metadata_path = directory / "root_metadata.npy"
    expected = W.root_metadata(load_train() if deployment else B.split0()[0])
    if metadata_path.exists() and not np.array_equal(np.load(metadata_path), expected, equal_nan=True):
        raise ValueError("root metadata changed")
    original = W.Iterator
    try:
        W.Iterator = HardIterator
        W.run(group, False, "root", seeds, deployment)
    finally:
        W.Iterator = original
    if not deployment:
        ev = S.outer_eval()
        controls = W.OUT / f"root_fixed_{base_group}" / "validation"
        names = [f"seed{seed}" for seed in seeds] + (["bag"] if len(seeds) > 1 else [])
        comparisons = {}
        for name in names:
            path = controls / f"{name}_hits.npy"
            if path.exists():
                comparisons[name] = {"control": str(path), "comparison": B.compare(np.load(directory / f"{name}_hits.npy"), np.load(path), ev["den"])}
        (directory / "sampling_comparison.json").write_text(json.dumps(comparisons, indent=2))
        print(json.dumps({"hard_sampling_comparisons": comparisons}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="rich_temporal")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    run(args.group, args.seeds, args.deployment)
