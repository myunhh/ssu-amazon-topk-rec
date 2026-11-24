from __future__ import annotations

import argparse
import gc
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import xgboost as xgb

from src import boost_cv as B
from src import sim_deploy as S
from src.context_cache import digest, observed
from src.context_sampling import sample_rows
from src.context_training import Progress
from src.data import N_ITEMS, N_USERS, Histories, data_dir
from src.ensemble import zscore_unseen
from src.models.textknn import TextKNN
from src.rerank import ranks_of

OUT = Path("runs/rich_text_v1")
EMBEDDING = Path("artifacts/item_bge_large_rich.npy")
NAMES = ["z_large_text", "rank_large_text", "large_text_max", "large_text_mean",
         "large_text_top3", "large_text_positive_mean"]


def build(world: str) -> Path:
    directory = OUT / "features" / world
    directory.mkdir(parents=True, exist_ok=True)
    base = S.fpath(world)
    inputs = [Path(__file__), Path("src/context_cache.py"), Path("src/data.py"),
              Path("src/sim_deploy.py"), Path("src/models/textknn.py"), Path("src/ensemble.py"),
              Path("src/rerank.py"), Path("src/encode_large.py"), EMBEDDING, data_dir() / "train.csv",
              data_dir() / "item_meta.jsonl", base / "user.npy", base / "item.npy"]
    identity = {"world": world, "k": 100, "power": 6.0,
                "inputs": {str(path): digest(path) for path in inputs}}
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        record = json.loads(manifest.read_text())
        if record["identity"] != identity or record["sha256"] != digest(target):
            raise ValueError("changed large-text feature cache")
        return target
    train = observed(world)
    history = Histories.from_df(train)
    matrix = history.csr()
    embedding = np.load(EMBEDDING).astype(np.float32)
    if len(embedding) != N_ITEMS or not np.isfinite(embedding).all():
        raise ValueError("invalid item embeddings")
    embedding /= np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-8)
    model = TextKNN(embedding, 100, 6.0).fit(matrix)
    users, items = (np.load(base / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if (np.diff(users) < 0).any() or len(users) != len(items):
        raise ValueError("candidate rows must be aligned and sorted by user")
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    for start in range(0, N_USERS, 256):
        stop = min(start + 256, N_USERS)
        batch = np.arange(start, stop)
        sl = slice(bounds[start], bounds[stop])
        seen = matrix[batch]
        score = zscore_unseen(model.score(batch), seen)
        score[np.repeat(np.arange(len(batch)), np.diff(seen.indptr)), seen.indices] = -np.inf
        rank = ranks_of(score)
        output[sl, 0] = score[users[sl] - start, items[sl]]
        output[sl, 1] = rank[users[sl] - start, items[sl]]
        for user in batch:
            row = slice(bounds[user], bounds[user + 1])
            similarity = embedding[items[row]] @ embedding[history.items[user]].T
            output[row, 2], output[row, 3] = similarity.max(1), similarity.mean(1)
            k = min(3, similarity.shape[1])
            output[row, 4] = np.partition(similarity, -k, axis=1)[:, -k:].mean(1)
            positive = history.ratings[user] >= 4
            output[row, 5] = similarity[:, positive].mean(1) if positive.any() else output[row, 3]
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite text features")
    del output, model
    gc.collect()
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "names": NAMES, "sha256": digest(target),
                                   "observed_rows": len(train)}, indent=2))
    print(json.dumps({"features_complete": world, "rows": len(users)}), flush=True)
    return target


class Iterator(xgb.DataIter):
    def __init__(self, worlds: tuple[str, ...], extra: dict[str, np.ndarray], seed: int):
        super().__init__(release_data=True)
        self.rows, self.weights = {}, {}
        self.extra = extra
        self.batches = []
        self.stats = {}
        for index, world in enumerate(worlds):
            labels = np.load(S.fpath(world) / "label.npy", mmap_mode="r")
            rows, weights = sample_rows(labels, 41000 + 100 * seed + index)
            self.rows[world], self.weights[world] = rows, weights
            self.stats[world] = {"rows": len(rows), "positives": int(labels[rows].sum()),
                                 "weighted_rows": float(weights.sum())}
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
        input_data(data=values, label=labels, weight=self.weights[world][start:end], feature_names=S.FEATS + NAMES)
        self.position += 1
        return True


def evaluate(raw: np.ndarray, name: str, baseline: Path) -> dict:
    ev = S.outer_eval()
    users, items, labels = (S.arr("s0", key) for key in ("user", "item", "label"))
    if not np.array_equal(np.isin(S.keys_of(users, items), ev["va_keys"]), labels):
        raise ValueError("labels differ from actual holdout")
    if raw.shape != users.shape or not np.isfinite(raw).all():
        raise ValueError("invalid predictions")
    hits = S.hits_world(users, items, labels, raw, ev["expected"])
    np.save(OUT / f"{name}_hits.npy", hits)
    result = {"name": name, "hits": int(hits.sum()), "denominator": int(ev["den"].sum()),
              "recall": float(hits.sum() / ev["den"].sum()),
              "matched": B.compare(hits, np.load(baseline), ev["den"]),
              "old_bag3": B.compare(hits, np.load("runs/rr_v2/x_d5L_b3_it1500_cf_hits.npy"), ev["den"]),
              "scope": "one reused s0; inherited metadata leakage; component-only, not full submission blend"}
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


def run(seeds: list[int], deployment: bool) -> None:
    worlds, target = (("s0", "s1", "s2"), "test") if deployment else (("g1", "g2", "g3"), "s0")
    directory = OUT / ("deployment" if deployment else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    extra = {world: np.load(build(world), mmap_mode="r") for world in (*worlds, target)}
    parameters = {**S.XGB_PARAMS, "eta": 0.02}
    identity = {"worlds": worlds, "target": target, "rounds": 1500, "parameters": parameters,
                "features": S.FEATS + NAMES, "xgboost": xgb.__version__, "count_factor": 0.8,
                "sources": {str(path): digest(path) for path in [Path(__file__), Path("src/context_sampling.py"),
                            Path("src/context_training.py"), Path("src/boost_cv.py")]},
                "inputs": {str(path): digest(path) for world in (*worlds, target)
                           for path in [*(S.fpath(world) / f"{part}.npy" for part in ("X", "user", "item", "label")
                                          if (S.fpath(world) / f"{part}.npy").exists()),
                                        OUT / "features" / world / "manifest.json"]}}
    identity = json.loads(json.dumps(identity))
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("changed large-text experiment")
    manifest.write_text(json.dumps(identity, indent=2))
    for seed in seeds:
        path, model_path, metadata = (directory / f"seed{seed}.{suffix}" for suffix in ("npy", "ubj", "json"))
        if metadata.exists():
            record = json.loads(metadata.read_text())
            if record["prediction_sha256"] != digest(path) or record["model_sha256"] != digest(model_path):
                raise ValueError("changed trained artifact")
            continue
        iterator = Iterator(worlds, extra, seed)
        dtrain = xgb.QuantileDMatrix(iterator, max_bin=255, nthread=8)
        model = xgb.train({**parameters, "seed": seed}, dtrain, 1500,
                          callbacks=[Progress("large_text", seed)])
        model.save_model(model_path)
        stats = iterator.stats
        del dtrain, iterator
        gc.collect()
        base = S.Xof(target)
        raw = np.empty(len(base), dtype=np.float32)
        for start in range(0, len(base), 250000):
            sl = slice(start, min(start + 250000, len(base)))
            values = np.concatenate([S.count_rescale(0.8)(base[sl]), extra[target][sl]], axis=1)
            raw[sl] = model.inplace_predict(values)
        np.save(path, raw)
        metadata.write_text(json.dumps({"seed": seed, "sampling": stats, "prediction_sha256": digest(path),
                                         "model_sha256": digest(model_path), "gain": model.get_score(importance_type="gain")}, indent=2))
        if not deployment and seed == 0:
            evaluate(raw, "seed0", Path("runs/context_v1/sampled_baseline_hits.npy"))
        del model, raw
        gc.collect()
    raw = sum(np.load(directory / f"seed{seed}.npy").astype(np.float64) for seed in seeds) / len(seeds)
    np.save(directory / "raw.npy", raw)
    if not deployment and len(seeds) == 3:
        evaluate(raw, "bag3", Path("runs/context_v1/sampled_baseline_bag3_hits.npy"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    run(args.seeds, args.deployment)


if __name__ == "__main__":
    main()
