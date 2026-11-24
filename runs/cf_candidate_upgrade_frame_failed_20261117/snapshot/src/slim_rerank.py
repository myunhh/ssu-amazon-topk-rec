from __future__ import annotations

import argparse
import gc
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import xgboost as xgb

from src import sim_deploy as S
from src.context_cache import digest
from src.context_evaluation import evaluate
from src.context_sampling import sample_rows
from src.context_training import Progress
from src.data import N_USERS
from src.ensemble import zscore_unseen
from src.rerank import ranks_of
from src.slim_experiment import OUT, fit

FEATURES = ["z_slim", "rank_slim", "slim_max", "slim_top3"]
CONFIG = "l1_r100"


def features(world: str) -> Path:
    directory = OUT / "features" / world
    directory.mkdir(parents=True, exist_ok=True)
    base = S.fpath(world)
    X, W = fit(world, CONFIG)
    identity = {"world": world, "config": CONFIG, "source_sha256": digest(Path(__file__)),
                "weights_sha256": digest(OUT / world / CONFIG / "weights.npz"),
                "user_sha256": digest(base / "user.npy"), "item_sha256": digest(base / "item.npy")}
    path, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(path):
            raise ValueError("changed SLIM feature cache")
        return path
    users, items = (np.load(base / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if (np.diff(users) < 0).any():
        raise ValueError("candidate rows are not user sorted")
    output = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(users), len(FEATURES)))
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    for start in range(0, N_USERS, 256):
        stop = min(start + 256, N_USERS)
        user_batch = np.arange(start, stop)
        sl = slice(bounds[start], bounds[stop])
        z = zscore_unseen((X[user_batch] @ W).toarray(), X[user_batch])
        seen = X[user_batch]
        z[np.repeat(np.arange(len(user_batch)), np.diff(seen.indptr)), seen.indices] = -np.inf
        rank = ranks_of(z)
        output[sl, 0] = z[users[sl] - start, items[sl]]
        output[sl, 1] = rank[users[sl] - start, items[sl]]
        for user in user_batch:
            row = slice(bounds[user], bounds[user + 1])
            history = X.indices[X.indptr[user]:X.indptr[user + 1]]
            coefficients = W[history][:, items[row]].toarray()
            output[row, 2] = coefficients.max(0)
            output[row, 3] = -np.sort(-coefficients, axis=0)[:3].sum(0)
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite SLIM features")
    del output
    manifest.write_text(json.dumps({"identity": identity, "names": FEATURES, "sha256": digest(path)}, indent=2))
    print(json.dumps({"features_complete": world, "rows": len(users)}), flush=True)
    return path


class Iterator(xgb.DataIter):
    def __init__(self, worlds: tuple[str, ...], seed: int):
        super().__init__(release_data=True)
        self.rows, self.weights, self.extra = {}, {}, {}
        self.batches = []
        for index, world in enumerate(worlds):
            self.extra[world] = np.load(features(world), mmap_mode="r")
            labels = np.load(S.fpath(world) / "label.npy", mmap_mode="r")
            rows, weights = sample_rows(labels, 41000 + 100 * seed + index)
            self.rows[world], self.weights[world] = rows, weights
            self.batches.extend((world, start, min(start + 500000, len(rows))) for start in range(0, len(rows), 500000))
        self.position = 0

    def reset(self) -> None:
        self.position = 0

    def next(self, input_data: Callable[..., None]) -> bool:
        if self.position == len(self.batches):
            return False
        world, start, end = self.batches[self.position]
        rows = self.rows[world][start:end]
        values = np.concatenate([S.Xof(world)[rows], self.extra[world][rows]], axis=1)
        labels = np.load(S.fpath(world) / "label.npy", mmap_mode="r")[rows]
        input_data(data=values, label=labels, weight=self.weights[world][start:end], feature_names=S.FEATS + FEATURES)
        self.position += 1
        return True


def run(seed: int) -> None:
    worlds, target = ("g1", "g2", "g3"), "s0"
    directory = OUT / "reranker"
    directory.mkdir(parents=True, exist_ok=True)
    iterator = Iterator(worlds, seed)
    target_extra = np.load(features(target), mmap_mode="r")
    identity = {"seed": seed, "worlds": worlds, "target": target, "rounds": 1500, "eta": 0.02,
                "source_sha256": digest(Path(__file__)), "features": S.FEATS + FEATURES,
                "sampling": "all positives, 20% negatives with inverse weights5; shared deterministic rows with sampled_baseline",
                "inputs": {str(path): digest(path) for world in (*worlds, target)
                           for path in (S.fpath(world) / "X.npy", S.fpath(world) / "label.npy",
                                        OUT / "features" / world / "X.npy")}}
    model_path, pred_path = directory / f"seed{seed}.ubj", directory / f"seed{seed}.npy"
    meta_path = directory / f"seed{seed}.json"
    if meta_path.exists():
        saved = json.loads(meta_path.read_text())
        if saved["identity"] != json.loads(json.dumps(identity)) or saved["model_sha256"] != digest(model_path):
            raise ValueError("changed SLIM reranker")
        if saved["prediction_sha256"] != digest(pred_path):
            raise ValueError("changed SLIM predictions")
        return
    dtrain = xgb.QuantileDMatrix(iterator, max_bin=255, nthread=8)
    model = xgb.train({**S.XGB_PARAMS, "eta": 0.02, "seed": seed}, dtrain, 1500,
                      callbacks=[Progress("slim_reranker", seed)])
    model.save_model(model_path)
    del dtrain, iterator
    gc.collect()
    base = S.Xof(target)
    raw = np.empty(len(base), dtype=np.float32)
    for start in range(0, len(base), 250000):
        sl = slice(start, min(start + 250000, len(base)))
        values = np.concatenate([S.count_rescale(0.8)(base[sl]), target_extra[sl]], axis=1)
        raw[sl] = model.inplace_predict(values)
    np.save(pred_path, raw)
    meta_path.write_text(json.dumps({"identity": identity, "model_sha256": digest(model_path),
                                     "prediction_sha256": digest(pred_path), "gain": model.get_score(importance_type="gain")}, indent=2))
    comparison = Path("runs/context_v1/sampled_baseline_hits.npy") if seed == 0 else None
    result = evaluate(f"slim_seed{seed}", pred_path, comparison)
    (directory / f"seed{seed}_evaluation.json").write_text(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    for seed in args.seeds:
        run(seed)


if __name__ == "__main__":
    main()
