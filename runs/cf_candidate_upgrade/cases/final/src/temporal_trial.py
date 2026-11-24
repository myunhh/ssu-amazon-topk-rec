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
from src.context_cache import digest
from src.context_sampling import sample_rows
from src.context_training import Progress
from src.temporal_support import NAMES, OUT, build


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
            self.stats[world] = {"rows": len(rows), "positives": int(labels[rows].sum()), "weighted_rows": float(weights.sum())}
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
    identity = {"worlds": worlds, "target": target, "rounds": 1500, "eta": 0.02, "features": S.FEATS + NAMES,
                "source_sha256": digest(Path(__file__)),
                "inputs": {str(path): digest(path) for world in (*worlds, target)
                           for path in (S.fpath(world) / "X.npy", OUT / "features" / world / "manifest.json")}}
    identity = json.loads(json.dumps(identity))
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("changed temporal trial")
    manifest.write_text(json.dumps(identity, indent=2))
    for seed in seeds:
        path = directory / f"seed{seed}.npy"
        model_path = directory / f"seed{seed}.ubj"
        metadata = directory / f"seed{seed}.json"
        if metadata.exists():
            record = json.loads(metadata.read_text())
            if record["prediction_sha256"] != digest(path) or record["model_sha256"] != digest(model_path):
                raise ValueError("changed trained artifact")
            continue
        iterator = Iterator(worlds, extra, seed)
        dtrain = xgb.QuantileDMatrix(iterator, max_bin=255, nthread=8)
        model = xgb.train({**S.XGB_PARAMS, "eta": 0.02, "seed": seed}, dtrain, 1500,
                          callbacks=[Progress("temporal_support", seed)])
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
