from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import push_covariate as P
from src import push_virtual as V
from src import world_rerank as W
from src.context_cache import digest
from src.data import load_train

BASE = "rich_temporal_preference_fashiongram"
COUNT_NAMES = ("user_len", "ease_npos", "cg_npos")
ROOT = Path("runs/leaderboard_push_20261114/domain_rounded")


def rounded(values: np.ndarray, names: list[str]) -> np.ndarray:
    result = values.copy()
    columns = [names.index(name) for name in COUNT_NAMES]
    result[:, columns] = np.rint(result[:, columns])
    return result


def prepare(deployment: bool):
    worlds, target = (("s0", "s1", "s2"), "test") if deployment else (("g1", "g2", "g3"), "s0")
    names = P.register(BASE, (*worlds, target))
    directory = ROOT / ("deployment" if deployment else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    metadata = W.root_metadata(load_train() if deployment else B.split0()[0])
    path = directory / "root_metadata.npy"
    if path.exists() and not np.array_equal(np.load(path), metadata, equal_nan=True):
        raise ValueError("changed domain root metadata")
    np.save(path, metadata)
    sources = [Path(__file__), Path(P.__file__), Path(V.__file__), Path(W.__file__)]
    method = {"domain_base": BASE, "features": names, "worlds": list(worlds), "target": target,
              "rounded_domain_columns": list(COUNT_NAMES),
              "rounding": "nearest integer after existing domain count transform; recommendation features unchanged",
              "weighting": "opposite-user-parity domain odds clipped to [.5,2], then preserve sampled world mass",
              "sources": {str(source): digest(source) for source in sources}}
    lock = directory / "rounding_identity.json"
    if lock.exists() and json.loads(lock.read_text()) != method:
        raise ValueError("changed rounded domain method")
    lock.write_text(json.dumps(method, indent=2))

    class DomainFrame(W.Frame):
        def values(self, rows, root_metadata, count_fix):
            return rounded(super().values(rows, root_metadata, count_fix), names)

    frames = [DomainFrame(world, False, BASE) for world in worlds]
    target_frame = DomainFrame(target, False, BASE)
    models = P.fit_domain(directory, frames, target_frame, metadata, names)
    del frames, target_frame
    gc.collect()
    paths = [lock, directory / "domain_training.json", path, *sources,
             *(directory / f"domain_fold{fold}.ubj" for fold in range(2))]
    return models, names, paths


def run(roots: list[Path], label: str, seeds: list[int], deployment: bool, prepare_only: bool) -> None:
    models, domain_names, paths = prepare(deployment)
    if prepare_only:
        return
    original_frame, original_iterator = V.Frame, W.Iterator

    class BoundFrame(original_frame):
        def __init__(self, world, base_group, feature_roots):
            super().__init__(world, base_group, feature_roots)
            self.paths.extend(paths)

    class WeightedIterator(original_iterator):
        def __init__(self, frames, metadata, seed, names):
            super().__init__(frames, metadata, seed, names)
            for index, frame in enumerate(frames):
                selected = self.rows[index]
                columns = [frame.names.index(name) for name in domain_names]
                probability = np.empty(len(selected), np.float32)
                for start in range(0, len(selected), 250000):
                    stop = min(start + 250000, len(selected))
                    rows = selected[start:stop]
                    values = rounded(frame.values(rows, metadata, False)[:, columns], domain_names)
                    parity = frame.user[rows] % 2
                    for fold, model in enumerate(models):
                        mask = parity == fold
                        probability[start:stop][mask] = model.inplace_predict(values[mask])
                self.weights[index] = P.bounded_weights(probability, self.weights[index])
                self.stats[index]["domain_probability_mean"] = float(probability.mean())
                self.stats[index]["domain_weighted_rows"] = float(self.weights[index].sum(dtype=np.float64))
    try:
        V.Frame, W.Iterator = BoundFrame, WeightedIterator
        V.run("rich_temporal_preference", roots, label, seeds, deployment)
    finally:
        V.Frame, W.Iterator = original_frame, original_iterator


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="+", type=Path, default=[Path("runs/leaderboard_push_20261114/fashion/gram_features")])
    parser.add_argument("--label", default="gram_adapt")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--deployment", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    run(args.roots, args.label, args.seeds, args.deployment, args.prepare_only)
