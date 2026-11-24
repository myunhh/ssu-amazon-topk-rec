from __future__ import annotations

import gc
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import xgboost as xgb

from src import sim_deploy as S
from src.context_cache import NAMES, OUT, build, digest
from src.context_features import PREF_NAMES, TIME_NAMES, FloatArray

Group = Literal["baseline", "time", "preference", "both"]
CHUNK: Final = 500_000
GROUPS: Final = {"baseline": (), "time": TIME_NAMES, "preference": PREF_NAMES, "both": NAMES}


@dataclass(frozen=True, slots=True)
class Experiment:
    name: str
    group: Group
    frames: tuple[str, ...]
    predict: str
    rounds: int
    eta: float
    seeds: tuple[int, ...] = (0,)


def matrix_slice(key: str, names: tuple[str, ...], start: int, end: int, fix: bool) -> FloatArray:
    original = S.Xof(key)[start:end]
    base = S.count_rescale(0.8)(original) if fix else original
    if not names:
        return np.ascontiguousarray(base)
    extra = np.load(OUT / "features" / f"{key}.npy", mmap_mode="r")
    columns = [NAMES.index(name) for name in names]
    result = np.empty((len(base), len(S.FEATS) + len(names)), dtype=np.float32)
    result[:, :len(S.FEATS)] = base
    result[:, len(S.FEATS):] = extra[start:end, columns]
    return result


class FrameIterator(xgb.DataIter):
    def __init__(self, frames: tuple[str, ...], names: tuple[str, ...]) -> None:
        super().__init__(release_data=True)
        self.frames = frames
        self.names = names
        self.batches = [(key, start, min(start + CHUNK, len(S.Xof(key))))
                        for key in frames for start in range(0, len(S.Xof(key)), CHUNK)]
        self.position = 0

    def reset(self) -> None:
        self.position = 0

    def next(self, input_data: Callable[..., None]) -> bool:
        if self.position == len(self.batches):
            return False
        key, start, end = self.batches[self.position]
        values = matrix_slice(key, self.names, start, end, False)
        labels = np.load(S.fpath(key) / "label.npy", mmap_mode="r")[start:end]
        input_data(data=values, label=labels, feature_names=[*S.FEATS, *self.names])
        self.position += 1
        return True


class Progress(xgb.callback.TrainingCallback):
    def __init__(self, name: str, seed: int) -> None:
        self.name = name
        self.seed = seed
        self.start = time.monotonic()

    def after_iteration(self, model: xgb.Booster, epoch: int, evals_log: dict) -> bool:
        if (epoch + 1) % 100 == 0:
            print(json.dumps({"run": self.name, "seed": self.seed, "iteration": epoch + 1,
                              "seconds": round(time.monotonic() - self.start)}), flush=True)
        return False


def predict(model: xgb.Booster, key: str, names: tuple[str, ...]) -> FloatArray:
    rows = len(S.Xof(key))
    result = np.empty(rows, dtype=np.float32)
    for start in range(0, rows, CHUNK):
        end = min(start + CHUNK, rows)
        values = matrix_slice(key, names, start, end, True)
        result[start:end] = model.inplace_predict(values)
    if not np.isfinite(result).all() or (result < 0).any() or (result > 1).any():
        raise ValueError("invalid probability predictions")
    return result


def run(cfg: Experiment) -> Path:
    if cfg.group not in GROUPS or not cfg.seeds or cfg.rounds < 1:
        raise ValueError("invalid experiment configuration")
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
            "source": digest(Path(__file__)), "xgboost": xgb.__version__, "count_factor": 0.8}
    spec = json.loads(json.dumps(spec))
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError(f"experiment identity changed: {cfg.name}")
    manifest.write_text(json.dumps(spec, indent=2))
    pending = [seed for seed in cfg.seeds if not (directory / f"seed{seed}.npy").exists()]
    if pending:
        print(json.dumps({"quantizing": cfg.name, "frames": cfg.frames}), flush=True)
        dtrain = xgb.QuantileDMatrix(FrameIterator(cfg.frames, names), max_bin=255, nthread=8)
        print(json.dumps({"quantized": cfg.name, "rows": dtrain.num_row(), "cols": dtrain.num_col()}), flush=True)
        for seed in pending:
            params = {**S.XGB_PARAMS, "eta": cfg.eta, "seed": seed}
            start = time.monotonic()
            model = xgb.train(params, dtrain, num_boost_round=cfg.rounds,
                              callbacks=[Progress(cfg.name, seed)])
            model_path = directory / f"seed{seed}.ubj"
            model.save_model(model_path)
            values = predict(model, cfg.predict, names)
            np.save(directory / f"seed{seed}.npy", values)
            importance = model.get_score(importance_type="gain")
            (directory / f"seed{seed}.json").write_text(json.dumps({
                "seconds": time.monotonic() - start, "model_sha256": digest(model_path),
                "prediction_sha256": digest(directory / f"seed{seed}.npy"),
                "gain": importance}, indent=2))
            print(json.dumps({"trained": cfg.name, "seed": seed, "seconds": round(time.monotonic() - start)}), flush=True)
        del dtrain
        gc.collect()
    raw = np.zeros(len(S.Xof(cfg.predict)), dtype=np.float64)
    for seed in cfg.seeds:
        raw += np.load(directory / f"seed{seed}.npy") / len(cfg.seeds)
    target = directory / "raw.npy"
    np.save(target, raw)
    return target
