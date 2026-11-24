from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import catboost
import numpy as np

from src import boost_cv as B
from src import sim_deploy as S
from src import world_rerank as W
from src.context_cache import digest
from src.context_sampling import sample_rows
from src.data import data_dir, load_train
from src.push_runner import prepare

ROOT = Path("runs/leaderboard_push_20261114/catboost")
BASE = "rich_temporal_preference"
FASHION = Path("runs/leaderboard_push_20261114/fashion/features")


class Frame:
    def __init__(self, world: str):
        self.base = W.Frame(world, False, BASE)
        self.user, self.item, self.label = self.base.user, self.base.item, self.base.label
        self.world = world
        self.directory = self.base.directory
        manifest = FASHION / world / "manifest.json"
        saved = json.loads(manifest.read_text())
        path = FASHION / world / "X.npy"
        if saved["sha256"] != digest(path):
            raise ValueError("changed fashion cache")
        for part in ("user", "item"):
            source = self.directory / f"{part}.npy"
            if saved["identity"]["inputs"].get(str(source)) != digest(source):
                raise ValueError("unaligned fashion cache")
        self.extra = np.load(path, mmap_mode="r")
        self.names = S.FEATS + W.EXTRAS[BASE][1] + saved["names"]
        if self.extra.shape != (len(self.user), len(saved["names"])):
            raise ValueError("invalid fashion shape")
        self.paths = [path, manifest, W.extra_path(BASE, world),
                      *(self.directory / f"{part}.npy" for part in ("X", "user", "item"))]
        if self.label is not None:
            self.paths.append(self.directory / "label.npy")

    def values(self, rows, metadata, count_fix: bool) -> np.ndarray:
        return np.concatenate([self.base.values(rows, metadata, count_fix), self.extra[rows]], axis=1)


def run(iterations: int, seed: int, deployment: bool) -> None:
    worlds, target = (("s0", "s1", "s2"), "test") if deployment else (("g1", "g2", "g3"), "s0")
    prepare(BASE, (*worlds, target))
    frames, test = [Frame(world) for world in worlds], Frame(target)
    if any(frame.names != test.names for frame in frames):
        raise ValueError("inconsistent feature names")
    directory = ROOT / f"fashion_d6_it{iterations}_seed{seed}" / ("deployment" if deployment else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    metadata = W.root_metadata(load_train() if deployment else B.split0()[0])
    metadata_path = directory / "root_metadata.npy"
    if metadata_path.exists() and not np.array_equal(metadata, np.load(metadata_path), equal_nan=True):
        raise ValueError("changed root metadata")
    np.save(metadata_path, metadata)
    params = {"iterations": iterations, "learning_rate": 0.04, "depth": 6, "loss_function": "Logloss",
              "l2_leaf_reg": 10, "bootstrap_type": "Bernoulli", "subsample": 0.8, "rsm": 0.8,
              "border_count": 128, "random_seed": seed, "thread_count": 6, "allow_writing_files": False,
              "random_strength": 1.0, "task_type": "CPU"}
    sources = [Path(__file__), Path("src/world_rerank.py"), Path("src/push_runner.py"),
               Path("src/context_sampling.py"), Path("src/data.py"), Path("src/sim_deploy.py"),
               Path("src/boost_cv.py"), Path("src/rerank.py"), Path(catboost.__file__),
               Path(catboost.__file__).parent / "core.py", Path(catboost.__file__).parent / "_catboost.so"]
    paths = sorted({path for frame in [*frames, test] for path in frame.paths})
    paths.extend([data_dir() / "train.csv", metadata_path])
    identity = {"params": params, "version": catboost.__version__, "names": test.names, "worlds": list(worlds),
                "target": target, "count_fix": 0.8, "sampling": "all positive;20% negative,weight5;matched seed schedule",
                "inputs": {str(path): digest(path) for path in paths},
                "sources": {str(path): digest(path) for path in sources},
                "reference": "https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier"}
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("changed CatBoost experiment")
    manifest.write_text(json.dumps(identity, indent=2))
    model_path, fit_report = directory / "model.cbm", directory / "fit.json"
    if fit_report.exists():
        done = json.loads(fit_report.read_text())
        if done["model_sha256"] != digest(model_path):
            raise ValueError("changed fitted model")
        model = catboost.CatBoostClassifier()
        model.load_model(model_path)
    else:
        selections = [sample_rows(frame.label, 41000 + 100 * seed + index) for index, frame in enumerate(frames)]
        count = sum(len(rows) for rows, _ in selections)
        values = np.empty((count, len(test.names)), dtype=np.float32)
        labels, weights = np.empty(count, np.float32), np.empty(count, np.float32)
        offset, stats = 0, []
        for frame, (rows, sample_weight) in zip(frames, selections):
            for start in range(0, len(rows), 250000):
                stop = min(start + 250000, len(rows))
                values[offset + start:offset + stop] = frame.values(rows[start:stop], metadata, False)
            labels[offset:offset + len(rows)] = frame.label[rows]
            weights[offset:offset + len(rows)] = sample_weight
            stats.append({"world": frame.world, "rows": len(rows), "positives": int(frame.label[rows].sum()),
                          "weighted_rows": float(sample_weight.sum())})
            offset += len(rows)
        if np.isinf(values).any():
            raise ValueError("infinite numeric features")
        print(json.dumps({"catboost_training_rows": count, "features": len(test.names), "sampling": stats}), flush=True)
        pool = catboost.Pool(values, labels, weight=weights, feature_names=test.names, thread_count=6)
        pool.quantize(border_count=128)
        del values, labels, weights, selections
        gc.collect()
        model = catboost.CatBoostClassifier(**params)
        model.fit(pool, verbose=100)
        del pool
        gc.collect()
        model.save_model(model_path)
        fit_report.write_text(json.dumps({"model_sha256": digest(model_path), "sampling": stats}, indent=2))
    checkpoints = [iterations] if deployment else sorted({min(500, iterations), min(1000, iterations), iterations})
    results = []
    for end in checkpoints:
        path = directory / f"raw_it{end}.npy"
        raw = np.empty(len(test.user), np.float64)
        for start in range(0, len(raw), 250000):
            sl = slice(start, min(start + 250000, len(raw)))
            raw[sl] = model.predict_proba(test.values(sl, metadata, True), ntree_end=end, thread_count=6)[:, 1]
        if not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
            raise ValueError("invalid CatBoost probabilities")
        np.save(path, raw)
        record = {"iterations": end, "prediction_sha256": digest(path)}
        if not deployment:
            control = W.OUT / "root_fixed_rich_temporal_preference_fashion" / "validation" / "seed0_hits.npy"
            record["evaluation"] = W.evaluate(directory, [test], [raw], f"it{end}", control)
            baseline = np.load(W.OUT / "root_fixed_rich_temporal_preference" / "validation" / "raw_0.npy")
            for fraction in (0.25, 0.5):
                blend = (1 - fraction) * baseline + fraction * raw
                W.evaluate(directory, [test], [blend], f"it{end}_blend{int(fraction * 100)}",
                           W.OUT / "root_fixed_rich_temporal_preference" / "validation" / "bag_hits.npy")
        results.append(record)
    if any(digest(Path(path)) != checksum for path, checksum in {**identity["inputs"], **identity["sources"]}.items()):
        raise ValueError("CatBoost inputs changed while training")
    (directory / "completion.json").write_text(json.dumps({"model_sha256": digest(model_path), "results": results}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    if args.iterations < 1:
        raise ValueError("positive training budget required")
    run(args.iterations, args.seed, args.deployment)
