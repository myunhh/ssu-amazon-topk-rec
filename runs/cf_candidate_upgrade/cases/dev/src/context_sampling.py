from __future__ import annotations

import gc
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import xgboost as xgb

from src import sim_deploy as S
from src.context_cache import NAMES, OUT, build, digest
from src.context_features import FloatArray
from src.context_training import CHUNK, GROUPS, Experiment, Progress, predict

NEGATIVE_RATE: Final = 0.2


def sample_rows(labels: FloatArray, seed: int) -> tuple[np.ndarray, FloatArray]:
    rng = np.random.default_rng(seed)
    keep = (labels > 0) | (rng.random(len(labels), dtype=np.float32) < NEGATIVE_RATE)
    rows = np.flatnonzero(keep)
    weights = np.where(labels[rows] > 0, 1.0, 1.0 / NEGATIVE_RATE).astype(np.float32)
    return rows, weights


class SampledIterator(xgb.DataIter):
    def __init__(self, frames: tuple[str, ...], names: tuple[str, ...], seed: int) -> None:
        super().__init__(release_data=True)
        self.names = names
        self.columns = [NAMES.index(name) for name in names]
        self.rows = {}
        self.weights = {}
        self.stats = {}
        for index, key in enumerate(frames):
            labels = np.load(S.fpath(key) / "label.npy", mmap_mode="r")
            rows, weights = sample_rows(labels, 41000 + seed * 100 + index)
            self.rows[key], self.weights[key] = rows, weights
            positives = int(labels[rows].sum())
            if positives != int(labels.sum()):
                raise ValueError("sampling dropped positive labels")
            self.stats[key] = {"all_rows": len(labels), "sampled_rows": len(rows),
                               "positive_rows": positives, "weighted_rows": float(weights.sum())}
        self.batches = [(key, start, min(start + CHUNK, len(self.rows[key])))
                        for key in frames for start in range(0, len(self.rows[key]), CHUNK)]
        self.position = 0

    def reset(self) -> None:
        self.position = 0

    def next(self, input_data: Callable[..., None]) -> bool:
        if self.position == len(self.batches):
            return False
        key, start, end = self.batches[self.position]
        rows = self.rows[key][start:end]
        base = S.Xof(key)[rows]
        values = np.empty((len(rows), len(S.FEATS) + len(self.names)), dtype=np.float32)
        values[:, :len(S.FEATS)] = base
        if self.names:
            extra = np.load(OUT / "features" / f"{key}.npy", mmap_mode="r")
            values[:, len(S.FEATS):] = extra[rows[:, None], self.columns]
        labels = np.load(S.fpath(key) / "label.npy", mmap_mode="r")[rows]
        input_data(data=values, label=labels, weight=self.weights[key][start:end],
                   feature_names=[*S.FEATS, *self.names])
        self.position += 1
        return True


def fit_seed(cfg: Experiment, seed: int, directory: Path) -> None:
    names = GROUPS[cfg.group]
    iterator = SampledIterator(cfg.frames, names, seed)
    print(json.dumps({"sampling": cfg.name, "seed": seed, "frames": iterator.stats}), flush=True)
    dtrain = xgb.QuantileDMatrix(iterator, max_bin=255, nthread=8)
    start = time.monotonic()
    model = xgb.train({**S.XGB_PARAMS, "eta": cfg.eta, "seed": seed}, dtrain,
                      num_boost_round=cfg.rounds, callbacks=[Progress(cfg.name, seed)])
    model_path = directory / f"seed{seed}.ubj"
    model.save_model(model_path)
    del dtrain
    gc.collect()
    values = predict(model, cfg.predict, names)
    prediction_path = directory / f"seed{seed}.npy"
    np.save(prediction_path, values)
    report = {"seconds": time.monotonic() - start, "sampling": iterator.stats,
              "model_sha256": digest(model_path), "prediction_sha256": digest(prediction_path),
              "gain": model.get_score(importance_type="gain")}
    (directory / f"seed{seed}.json").write_text(json.dumps(report, indent=2))
    del model, values, iterator
    gc.collect()
    print(json.dumps({"trained": cfg.name, "seed": seed, "seconds": round(report["seconds"])}), flush=True)


def run_sampled(cfg: Experiment) -> Path:
    from dataclasses import asdict

    names = GROUPS[cfg.group]
    directory = OUT / "models" / cfg.name
    directory.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for key in (*cfg.frames, cfg.predict):
        if names:
            build(key)
            inputs[f"context_{key}"] = digest(OUT / "features" / f"{key}.json")
        for part in ("X", "user", "item", "label"):
            path = S.fpath(key) / f"{part}.npy"
            if path.exists():
                inputs[str(path)] = digest(path)
    spec = {"configuration": asdict(cfg), "features": [*S.FEATS, *names], "inputs": inputs,
            "negative_rate": NEGATIVE_RATE, "positive_weight": 1, "negative_weight": 5,
            "sources": {str(path): digest(path) for path in
                        (Path(__file__), Path("src/context_training.py"), Path("src/sim_deploy.py"),
                         Path("src/boost_cv.py"))}, "xgboost": xgb.__version__, "count_factor": 0.8}
    spec = json.loads(json.dumps(spec))
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError(f"experiment identity changed: {cfg.name}")
    manifest.write_text(json.dumps(spec, indent=2))
    for seed in cfg.seeds:
        metadata = directory / f"seed{seed}.json"
        if metadata.exists():
            saved = json.loads(metadata.read_text())
            for kind, suffix in (("model", "ubj"), ("prediction", "npy")):
                if saved[f"{kind}_sha256"] != digest(directory / f"seed{seed}.{suffix}"):
                    raise ValueError("modified saved model or predictions")
        else:
            fit_seed(cfg, seed, directory)
    raw = np.zeros(len(S.Xof(cfg.predict)), dtype=np.float64)
    for seed in cfg.seeds:
        raw += np.load(directory / f"seed{seed}.npy") / len(cfg.seeds)
    target = directory / "raw.npy"
    np.save(target, raw)
    return target
