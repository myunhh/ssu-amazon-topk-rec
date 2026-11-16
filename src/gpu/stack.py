"""Server-side GBDT reranker: the recipe of submissions 40/41 re-run from the shipped arrays, expert feature roots swappable.

    python -m src.gpu.stack check
    python -m src.gpu.stack fit --label L [--deployment] [--swap NAME=ROOT ...] [--add ROOT ...] [--threads T]
    python -m src.gpu.stack compare --label L --control C
    python -m src.gpu.stack require-promotion --label L --control C [--swap NAME=ROOT ...] [--add ROOT ...]
    python -m src.gpu.stack export --label L

Outputs live in runs/gpu_ladder/stack/<label>/{validation,deployment}/, CSVs in submissions/.  Validation trains on
g1,g2,g3 and scores s0; deployment trains on s0,s1,s2 and scores the test frame.  The row features and root metadata
(src.world_rerank), the XGBoost iterator with its row sampling, the per-user hit vectors (src.sim_deploy) and the rank-blend
export (src.push_rank_release) are imported from the original modules.  The CatBoost parameters, sampling and training loop
follow src.push_catboost.run (copied, thread count configurable).  A server fit re-runs that recipe without the old hash
ceremony; it is not a verified bitwise reproduction of the Mac fits.

A feature root `<root>/<world>/{X.npy,manifest.json}` must record `sha256` of X.npy and its column `names` (or
`identity.names`); `identity.world`, `identity.world_identity` and `identity.inputs[<candidate user.npy / item.npy>]`
are checked whenever present.  A run is finished only when `completion.json` matches the digest of every result file;
`compare`, `require-promotion` and `export` accept nothing else.  `compare` refuses runs that differ in worlds, root
metadata or the bytes of any shared input.  `require-promotion` is the preflight of a deployment fit: it recomputes the
paired comparison from the finished validation runs, compares the deployment feature roots with the validated ones and
requires the s0 inputs (the world shared by validation and deployment) to be byte-identical to the validated ones.  The
unchanged control recipe is deployed without it.
"""
from __future__ import annotations

import argparse
import functools
import gc
import hashlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import xgboost as xgb

from src import boost_cv as B
from src import sim_deploy as S
from src import world_rerank as W
from src.context_export import verify
from src.context_sampling import sample_rows
from src.data import N_ITEMS, N_USERS, load_test_users, load_train
from src.gpu import worlds
from src.gpu.factors import atomic_write, partial
from src.push_rank_release import edge_boost, recommendations

ROOT: Final = Path("runs/gpu_ladder/stack")
P: Final = Path("runs/leaderboard_push_20261114")
JOINT: Final = P / "joint_features" / "rich_temporal_preference"
DEFAULTS: Final = {"gram": P / "fashion/gram_features", "cross": P / "fashion/cross_features",
                   "launch": P / "launch/features", "mi4": P / "fashion/attention_mi4_id/features_seed0",
                   "noid": P / "fashion/attention_noid/features_seed0"}
SEEDS: Final = (0, 1, 2)
ROUNDS: Final = 1500
ITERATIONS: Final = 1000
CAT_SEED: Final = 0
CAT_FRACTION: Final = 0.5
COUNT_FACTOR: Final = 0.8
CHUNK: Final = 250_000
XGB: Final = {**{key: value for key, value in S.XGB_PARAMS.items() if key != "nthread"}, "eta": 0.02}
# src/push_catboost.py:run without iterations / random_seed / thread_count
CAT_PARAMS: Final = {"learning_rate": 0.04, "depth": 6, "loss_function": "Logloss", "l2_leaf_reg": 10,
                     "bootstrap_type": "Bernoulli", "subsample": 0.8, "rsm": 0.8, "border_count": 128,
                     "allow_writing_files": False, "random_strength": 1.0, "task_type": "CPU"}
GATES: Final = {"bag_hits": 40, "seed_hits": -10, "parity": 0.0, "mixture_hits": 30}
UNITS: Final = (1, 4)
LEGACY: Final = ("aug123", "aug12_rt")

MODELS: Final = P / "models/root_fixed_rich_temporal_preference_joint97_noid_virtual"
CATBOOST: Final = P / "catboost_virtual/joint101/fashion_d6_it1000_seed0"
BLEND: Final = P / "model_blends/cat101_50/rich_temporal_preference_joint97_noid_virtual_cat"
SUBMISSIONS: Final = {
    1: Path("submissions/40_blend3_rich_temporal_preference_joint97_noid_virtual_it1000_cat50_countfix0.8_calib0.15_edgecons1.5.csv"),
    4: Path("submissions/41_rankmain4_rich_temporal_preference_joint97_noid_virtual_cat50_cf08_cal015_edge15.csv")}


def default_roots() -> list[Path]:
    return list(DEFAULTS.values())


def resolve_roots(swaps: Sequence[str] = (), adds: Sequence[str] = ()) -> list[Path]:
    """Default roots with `NAME=ROOT` swaps applied in place, then the added roots."""
    chosen = dict(DEFAULTS)
    swapped = set()
    for item in swaps:
        name, separator, root = item.partition("=")
        if not separator or name not in DEFAULTS or not root or name in swapped:
            raise ValueError(f"--swap expects NAME=ROOT once per NAME with NAME in {sorted(DEFAULTS)}: {item!r}")
        chosen[name] = Path(root)
        swapped.add(name)
    roots = [*chosen.values(), *(Path(root) for root in adds)]
    if any(root.is_absolute() for root in roots):
        raise ValueError("feature roots must be relative paths")
    if len(set(roots)) != len(roots):
        raise ValueError("duplicate feature roots")
    return roots


def manifest_names(manifest: dict) -> list[str]:
    """Column names of a feature root: `names` (emit.py, gram_swap.py, the default roots) or `identity.names` (joint cache)."""
    return list(manifest["names"] if "names" in manifest else manifest["identity"]["names"])


def assemble(parts: Sequence[Sequence[str]]) -> list[str]:
    names = [*S.FEATS, *(name for part in parts for name in part)]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate feature names: {duplicates}")
    return names


def frame_dir(world: str) -> Path:
    return S.fpath(world)


@functools.cache
def world_identity(world: str) -> dict:
    return worlds.verify(world)


def sources(world: str, roots: Sequence[Path]) -> list[Path]:
    """Directories of the joint columns and of every extra root for one world, in column order."""
    return [JOINT / world, *(root / world for root in roots)]


def load_array(directory: Path, world: str, rows: int) -> tuple[np.ndarray, dict]:
    """Structure of one feature root: float32 `(rows, names)` X.npy and a manifest that belongs to `world`."""
    manifest, path = directory / "manifest.json", directory / "X.npy"
    if not manifest.is_file() or not path.is_file():
        raise ValueError(f"{directory} needs X.npy and manifest.json")
    saved = json.loads(manifest.read_text())
    names = manifest_names(saved)
    recorded = saved.get("identity", {}).get("world", world)
    if recorded != world:
        raise ValueError(f"{manifest} belongs to world {recorded}, not {world}")
    values = np.load(path, mmap_mode="r")
    if values.dtype != np.float32:
        raise ValueError(f"{path} must be float32, found {values.dtype}")
    if values.shape != (rows, len(names)):
        raise ValueError(f"{path} has shape {values.shape}, expected {(rows, len(names))}")
    return values, saved


def check_recorded(source: Path, world: str, candidates: Path, digests: dict[str, str]) -> None:
    """The manifest's recorded X.npy hash, candidate alignment and world identity, where it records them."""
    saved = json.loads((source / "manifest.json").read_text())
    path = source / "X.npy"
    if saved.get("sha256") != digests[str(path)]:
        raise ValueError(f"{path} differs from the sha256 recorded in its manifest")
    identity = saved.get("identity", {})
    for part in ("user", "item"):
        key = str(candidates / f"{part}.npy")
        if identity.get("inputs", {}).get(key, digests[key]) != digests[key]:
            raise ValueError(f"{path} was built for a different candidate file {key}")
    if "world_identity" in identity and identity["world_identity"] != world_identity(world):
        raise ValueError(f"{path} was built for a different {world} world")


def parts_of(world: str, roots: Sequence[Path]) -> list[list[str]]:
    """Column names per source for one world from the manifests and array headers alone (no hashing)."""
    rows = len(np.load(frame_dir(world) / "item.npy", mmap_mode="r"))
    return [manifest_names(load_array(source, world, rows)[1]) for source in sources(world, roots)]


class Frame:
    """One candidate world: base features with root metadata / count fix, then the joint columns and every extra root.

    Every input file is hashed once at construction (`digests`): the manifests' recorded hashes and candidate alignment are
    verified against them, and the run spec records them.  Duck-typed for `src.world_rerank.Iterator`
    (`world`, `novel`, `label`, `values`)."""

    def __init__(self, world: str, roots: Sequence[Path] | None = None):
        self.world, self.novel = world, False
        self.directory = frame_dir(world)
        self.X, self.user, self.item = (np.load(self.directory / f"{part}.npy", mmap_mode="r") for part in ("X", "user", "item"))
        label = self.directory / "label.npy"
        self.label = np.load(label, mmap_mode="r") if label.exists() else None
        if len(self.X) != len(self.item) or len(self.user) != len(self.item) or self.X.shape[1] != len(S.FEATS):
            raise ValueError(f"unaligned frame {self.directory}")
        if self.label is not None and len(self.label) != len(self.item):
            raise ValueError(f"unaligned labels {self.directory}")
        self.sources = sources(world, default_roots() if roots is None else roots)
        self.arrays, self.parts = [], []
        for source in self.sources:
            values, saved = load_array(source, world, len(self.item))
            self.arrays.append(values)
            self.parts.append(manifest_names(saved))
        self.names = assemble(self.parts)
        paths = [*(self.directory / f"{part}.npy" for part in ("X", "user", "item")), *([label] if self.label is not None else []),
                 *(source / name for source in self.sources for name in ("X.npy", "manifest.json"))]
        self.digests = {str(path): worlds.digest(path) for path in paths}
        for source in self.sources:
            check_recorded(source, world, self.directory, self.digests)

    def __len__(self) -> int:
        return len(self.item)

    def validate(self) -> None:
        for source, values in zip(self.sources, self.arrays):
            for start in range(0, len(values), CHUNK):
                if not np.isfinite(values[start:start + CHUNK]).all():
                    raise ValueError(f"nonfinite feature values in {source}")

    def values(self, rows, metadata: np.ndarray, count_fix: bool) -> np.ndarray:
        base = W.apply_metadata(self.X[rows], self.item[rows], metadata)
        if count_fix:
            base = S.count_rescale(COUNT_FACTOR)(base)
        return np.concatenate([base, *(array[rows] for array in self.arrays)], axis=1)


def check_unchanged(frames: Sequence[Frame]) -> None:
    changed = [path for frame in frames for path, checksum in frame.digests.items() if worlds.digest(Path(path)) != checksum]
    if changed:
        raise ValueError(f"inputs changed while fitting: {changed}")


def run_worlds(deployment: bool) -> tuple[tuple[str, ...], str]:
    return (("s0", "s1", "s2"), "test") if deployment else (("g1", "g2", "g3"), "s0")


def load_frames(roots: Sequence[Path], deployment: bool) -> tuple[list[Frame], Frame]:
    """Training frames and the scored frame of a run; every world must carry the same finite feature columns."""
    train_worlds, target = run_worlds(deployment)
    frames, test = [Frame(world, roots) for world in train_worlds], Frame(target, roots)
    if any(frame.parts != test.parts for frame in frames):
        raise ValueError("inconsistent world feature names")
    for frame in (*frames, test):
        frame.validate()
    return frames, test


def root_metadata(deployment: bool) -> np.ndarray:
    return W.root_metadata(load_train() if deployment else B.split0()[0])


@functools.cache
def outer_eval() -> dict:
    return S.outer_eval()


def cat_params(iterations: int, seed: int, threads: int) -> dict:
    return {"iterations": iterations, **CAT_PARAMS, "random_seed": seed, "thread_count": threads}


def mix(bag: np.ndarray, cat: np.ndarray) -> np.ndarray:
    return (1 - CAT_FRACTION) * bag + CAT_FRACTION * cat


def mixture_name() -> str:
    return f"it{ITERATIONS}_cat{round(100 * CAT_FRACTION)}"


def import_catboost():
    try:
        import catboost
    except ImportError as error:
        raise ValueError("catboost is not importable (for `stack check` on the Mac: PYTHONPATH=runs/leaderboard_push_20261114/catboost/vendor:$PWD)") from error
    return catboost


def predict(model, frame: Frame, metadata: np.ndarray, rows: int | None = None, threads: int = 1) -> np.ndarray:
    """Count-fixed probabilities of the first `rows` rows in 250k-row chunks: float32 for XGBoost, float64 for CatBoost."""
    total = len(frame) if rows is None else min(rows, len(frame))
    booster = isinstance(model, xgb.Booster)
    raw = np.empty(total, np.float32 if booster else np.float64)
    if booster:
        model.set_param({"nthread": threads})
    for start in range(0, total, CHUNK):
        sl = slice(start, min(start + CHUNK, total))
        values = frame.values(sl, metadata, True)
        raw[sl] = model.inplace_predict(values) if booster else \
            model.predict_proba(values, ntree_end=ITERATIONS, thread_count=threads)[:, 1]
    return raw


def check_probabilities(raw: np.ndarray, what: str) -> None:
    if not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError(f"invalid {what} probabilities")


def evaluate(raw: np.ndarray, frame: Frame) -> np.ndarray:
    """Per-user hits@20 of `raw` on the validation frame (calibrated with the s0 expected mass, as the original chain)."""
    if frame.label is None:
        raise ValueError("evaluation needs a labelled frame")
    if raw.shape != frame.label.shape or not np.isfinite(raw).all():
        raise ValueError("invalid model predictions")
    return S.hits_world(np.asarray(frame.user), np.asarray(frame.item), np.asarray(frame.label), raw, outer_eval()["expected"])


def verify_target(frame: Frame) -> None:
    ev = outer_eval()
    keys = S.keys_of(np.asarray(frame.user), np.asarray(frame.item))
    if len(np.unique(keys)) != len(keys) or np.isin(keys, ev["tr_keys"]).any():
        raise ValueError("duplicate or seen candidates")
    if not np.array_equal(np.isin(keys, ev["va_keys"]), np.asarray(frame.label) > 0):
        raise ValueError("incorrect heldout labels")


def csv_bytes(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False).encode()


def export_tables(main: np.ndarray, units: Sequence[int] = UNITS) -> dict[int, pd.DataFrame]:
    """Core of src.push_rank_release.run: percentile ranks of (main, aug123, aug12_rt), edge boost, `units`:1:1 rank blend."""
    full = load_train()
    frame = frame_dir("test")
    user = np.load(frame / "user.npy")
    item = np.load(frame / "item.npy").astype(np.int64)
    if len(main) != len(user):
        raise ValueError("main mixture is not aligned with the test frame")
    legacy = [np.load(S.SIM / f"test_raw_count{COUNT_FACTOR}_{name}.npy") for name in LEGACY]
    ranks = [pd.Series(value).groupby(user).rank(pct=True).to_numpy() for value in (main, *legacy)]
    expected = 0.25 * np.bincount(full.item_id, minlength=N_ITEMS)
    boost = edge_boost(full)
    cohort = load_test_users()
    return {unit: recommendations(main, ranks, user, item, cohort, expected, boost, unit) for unit in units}


def save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = partial(path)
    with temporary.open("wb") as handle:
        np.save(handle, array)
    temporary.replace(path)


def save_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = partial(path)
    temporary.write_bytes(data)
    temporary.replace(path)


def write_csv(table: pd.DataFrame, path: Path) -> str:
    data = csv_bytes(table)
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"{path} exists with different content; refusing to overwrite")
    save_bytes(path, data)
    return worlds.digest(path)


def matches(path: Path, checksum: str) -> bool:
    return path.is_file() and worlds.digest(path) == checksum


def run_dir(label: str, deployment: bool) -> Path:
    return ROOT / label / ("deployment" if deployment else "validation")


def check_spec(directory: Path, spec: dict) -> None:
    path = directory / "spec.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError(f"{path} records a different run; use a new label")
    atomic_write(path, json.dumps(spec, indent=2))


def recipe() -> dict:
    return json.loads(json.dumps({"xgboost": XGB, "rounds": ROUNDS, "seeds": list(SEEDS), "count_factor": COUNT_FACTOR,
                                  "catboost": {**CAT_PARAMS, "iterations": ITERATIONS, "random_seed": CAT_SEED},
                                  "cat_fraction": CAT_FRACTION}))


def build_spec(label: str, deployment: bool, roots: Sequence[Path], frames: Sequence[Frame], metadata: np.ndarray,
               catboost) -> dict:
    """Everything a resume must find unchanged: roots, column parts, world identities, input file digests, recipe, versions."""
    spec = {"label": label, "mode": "deployment" if deployment else "validation", "roots": [str(root) for root in roots],
            "features": frames[0].names, "parts": frames[0].parts,
            "worlds": {frame.world: world_identity(frame.world) for frame in frames},
            "inputs": {path: checksum for frame in frames for path, checksum in frame.digests.items()},
            "metadata_sha256": hashlib.sha256(np.ascontiguousarray(metadata).tobytes()).hexdigest(),
            "params": recipe(),
            "versions": {"xgboost": xgb.__version__, "catboost": catboost.__version__, "numpy": np.__version__}}
    return json.loads(json.dumps(spec))


def record(directory: Path, name: str, hits: np.ndarray) -> dict:
    den = outer_eval()["den"]
    save_npy(directory / f"{name}_hits.npy", hits)
    result = {"name": name, "hits": int(hits.sum()), "denominator": int(den.sum()), "recall": float(hits.sum() / den.sum())}
    atomic_write(directory / f"{name}_evaluation.json", json.dumps(result, indent=2))
    print(json.dumps({"evaluation": str(directory), **result}), flush=True)
    return result


def hit_names() -> dict[str, str]:
    return {**{f"seed{seed}": f"seed{seed}" for seed in SEEDS}, "bag": "bag", "mixture": mixture_name()}


def result_files(deployment: bool) -> list[str]:
    """Every file a finished run consists of (validation runs add the per-user hit vectors)."""
    names = [f"seed{seed}{suffix}" for seed in SEEDS for suffix in (".ubj", ".json", "_0.npy")]
    names += ["raw_0.npy", f"raw_it{ITERATIONS}.npy", f"{mixture_name()}.npy", "model.cbm", "fit.json"]
    if not deployment:
        names += [f"{name}_hits.npy" for name in (*hit_names().values(), f"it{ITERATIONS}")]
    return names


def seal(directory: Path, deployment: bool, hits: dict[str, int]) -> None:
    """Mark a run finished: bind the spec and the digest of every result file."""
    atomic_write(directory / "completion.json", json.dumps(
        {"seeds": list(SEEDS), "hits": hits, "spec_sha256": worlds.digest(directory / "spec.json"),
         "files": {name: worlds.digest(directory / name) for name in result_files(deployment)}}, indent=2))


def finished(label: str, deployment: bool) -> tuple[dict, dict]:
    """(spec, completion) of a finished run whose spec and result files still match their sealed digests."""
    directory, mode = run_dir(label, deployment), "deployment" if deployment else "validation"
    if not (directory / "completion.json").is_file() or not (directory / "spec.json").is_file():
        raise ValueError(f"{mode} run {label} is not finished")
    spec, completion = (json.loads((directory / name).read_text()) for name in ("spec.json", "completion.json"))
    if spec["label"] != label or spec["mode"] != mode:
        raise ValueError(f"{directory} records another run")
    if set(result_files(deployment)) - set(completion["files"]):
        raise ValueError(f"{directory} records an incomplete result")
    changed = [name for name, checksum in completion["files"].items() if not matches(directory / name, checksum)]
    if not matches(directory / "spec.json", completion["spec_sha256"]):
        changed.append("spec.json")
    if changed:
        raise ValueError(f"{directory} changed after completion: {sorted(changed)}")
    return spec, completion


class Progress(xgb.callback.TrainingCallback):
    def __init__(self, seed: int):
        self.seed, self.start = seed, time.time()

    def after_iteration(self, model, epoch: int, evals_log) -> bool:
        if (epoch + 1) % 100 == 0:
            print(json.dumps({"xgboost_seed": self.seed, "round": epoch + 1, "seconds": round(time.time() - self.start)}), flush=True)
        return False


def completed_xgboost(directory: Path, seed: int) -> Path | None:
    """Prediction of a finished seed after its model and prediction match the receipt; None when the seed is not fitted yet."""
    receipt = directory / f"seed{seed}.json"
    if not receipt.exists():
        return None
    saved = json.loads(receipt.read_text())
    model_path, prediction = directory / f"seed{seed}.ubj", directory / f"seed{seed}_0.npy"
    if not matches(model_path, saved["model_sha256"]) or not matches(prediction, saved["prediction_sha256"]):
        raise ValueError(f"changed completed XGBoost seed {seed}")
    return prediction


def fit_xgboost(directory: Path, seed: int, frames: Sequence[Frame], test: Frame, metadata: np.ndarray, threads: int) -> Path:
    done = completed_xgboost(directory, seed)
    if done is not None:
        return done
    model_path, prediction = directory / f"seed{seed}.ubj", directory / f"seed{seed}_0.npy"
    iterator = W.Iterator(list(frames), metadata, seed, test.names)
    dtrain = xgb.QuantileDMatrix(iterator, max_bin=XGB["max_bin"], nthread=threads)
    model = xgb.train({**XGB, "seed": seed, "nthread": threads}, dtrain, ROUNDS, callbacks=[Progress(seed)])
    sampling = iterator.stats
    del dtrain, iterator
    gc.collect()
    raw = predict(model, test, metadata, None, threads)
    check_probabilities(raw, "XGBoost")
    save_bytes(model_path, bytes(model.save_raw(raw_format="ubj")))
    save_npy(prediction, raw)
    atomic_write(directory / f"seed{seed}.json", json.dumps(
        {"sampling": sampling, "model_sha256": worlds.digest(model_path), "prediction_sha256": worlds.digest(prediction)}, indent=2))
    del model, raw
    gc.collect()
    return prediction


def saved_catboost(directory: Path) -> dict | None:
    """The CatBoost receipt after its model (and prediction, once recorded) match their digests; None before the fit."""
    receipt = directory / "fit.json"
    if not receipt.exists():
        return None
    saved = json.loads(receipt.read_text())
    if not matches(directory / "model.cbm", saved["model_sha256"]):
        raise ValueError("changed fitted CatBoost model")
    if "prediction_sha256" in saved and not matches(directory / f"raw_it{ITERATIONS}.npy", saved["prediction_sha256"]):
        raise ValueError("changed CatBoost prediction")
    return saved


def fit_catboost(directory: Path, frames: Sequence[Frame], test: Frame, metadata: np.ndarray, threads: int, catboost) -> Path:
    model_path, receipt_path = directory / "model.cbm", directory / "fit.json"
    prediction = directory / f"raw_it{ITERATIONS}.npy"
    receipt = saved_catboost(directory)
    if receipt is not None and "prediction_sha256" in receipt:
        return prediction
    if receipt is not None:
        model = catboost.CatBoostClassifier()
        model.load_model(str(model_path))
    else:
        selections = [sample_rows(frame.label, 41000 + 100 * CAT_SEED + index) for index, frame in enumerate(frames)]
        count = sum(len(rows) for rows, _ in selections)
        values = np.empty((count, len(test.names)), dtype=np.float32)
        labels, weights = np.empty(count, np.float32), np.empty(count, np.float32)
        offset, stats = 0, []
        for frame, (rows, sample_weight) in zip(frames, selections):
            for start in range(0, len(rows), CHUNK):
                stop = min(start + CHUNK, len(rows))
                values[offset + start:offset + stop] = frame.values(rows[start:stop], metadata, False)
            labels[offset:offset + len(rows)] = frame.label[rows]
            weights[offset:offset + len(rows)] = sample_weight
            stats.append({"world": frame.world, "rows": len(rows), "positives": int(frame.label[rows].sum()),
                          "weighted_rows": float(sample_weight.sum())})
            offset += len(rows)
        if np.isinf(values).any():
            raise ValueError("infinite numeric features")
        print(json.dumps({"catboost_training_rows": count, "features": len(test.names), "sampling": stats}), flush=True)
        pool = catboost.Pool(values, labels, weight=weights, feature_names=test.names, thread_count=threads)
        pool.quantize(border_count=CAT_PARAMS["border_count"])
        del values, labels, weights, selections
        gc.collect()
        model = catboost.CatBoostClassifier(**cat_params(ITERATIONS, CAT_SEED, threads))
        model.fit(pool, verbose=100)
        del pool
        gc.collect()
        directory.mkdir(parents=True, exist_ok=True)
        temporary = partial(model_path)
        model.save_model(str(temporary), format="cbm")
        temporary.replace(model_path)
        receipt = {"model_sha256": worlds.digest(model_path), "sampling": stats}
        atomic_write(receipt_path, json.dumps(receipt, indent=2))
    raw = predict(model, test, metadata, None, threads)
    check_probabilities(raw, "CatBoost")
    save_npy(prediction, raw)
    atomic_write(receipt_path, json.dumps({**receipt, "prediction_sha256": worlds.digest(prediction)}, indent=2))
    return prediction


def fit(label: str, deployment: bool, swaps: Sequence[str], adds: Sequence[str], threads: int) -> Path:
    if not label.isidentifier() or threads < 1:
        raise ValueError("an identifier label and a positive thread count are required")
    roots = resolve_roots(swaps, adds)
    catboost = import_catboost()
    frames, test = load_frames(roots, deployment)
    metadata = root_metadata(deployment)
    directory = run_dir(label, deployment)
    check_spec(directory, build_spec(label, deployment, roots, [*frames, test], metadata, catboost))
    if not deployment:
        verify_target(test)
    print(json.dumps({"stack": str(directory), "features": len(test.names), "roots": [str(root) for root in roots]}), flush=True)
    hits = {}
    for seed in SEEDS:
        prediction = fit_xgboost(directory, seed, frames, test, metadata, threads)
        if not deployment:
            hits[f"seed{seed}"] = record(directory, f"seed{seed}", evaluate(np.load(prediction), test))["hits"]
    bag = sum(np.load(directory / f"seed{seed}_0.npy").astype(np.float64) for seed in SEEDS) / len(SEEDS)
    save_npy(directory / "raw_0.npy", bag)
    cat = np.load(fit_catboost(directory, frames, test, metadata, threads, catboost))
    mixture = mix(bag, cat)
    check_probabilities(mixture, "mixture")
    save_npy(directory / f"{mixture_name()}.npy", mixture)
    if not deployment:
        for name, raw in (("bag", bag), (f"it{ITERATIONS}", cat), (mixture_name(), mixture)):
            hits[name] = record(directory, name, evaluate(raw, test))["hits"]
    check_unchanged([*frames, test])
    seal(directory, deployment, hits)
    return directory


def gates(rows: dict[str, dict]) -> dict[str, bool]:
    bag = rows["bag"]
    return {"bag": bag["extra_hits"] >= GATES["bag_hits"],
            "seeds": all(rows[f"seed{seed}"]["extra_hits"] >= GATES["seed_hits"] for seed in SEEDS),
            "parity": min(bag["fold0_delta"], bag["fold1_delta"]) >= GATES["parity"],
            "mixture": rows["mixture"]["extra_hits"] >= GATES["mixture_hits"]}


def shipped_hits() -> dict[str, Path]:
    return {**{f"seed{seed}": MODELS / f"validation/seed{seed}_hits.npy" for seed in SEEDS},
            "bag": MODELS / "validation/bag_hits.npy", "mixture": BLEND / f"validation/{mixture_name()}_hits.npy"}


def load_hits(label: str) -> dict[str, np.ndarray]:
    """Per-user hit vectors of a finished validation run (integrity-checked against its completion)."""
    finished(label, False)
    hits = {key: np.load(run_dir(label, False) / f"{name}_hits.npy") for key, name in hit_names().items()}
    if any(value.shape != (N_USERS,) for value in hits.values()):
        raise ValueError(f"validation run {label} has hit vectors of the wrong shape")
    return hits


def comparison(label: str, control: str) -> dict:
    """Compare completed runs with the same fit recipe, including a previously promoted non-default control."""
    if label == control:
        raise ValueError("a run cannot be its own control")
    den = outer_eval()["den"]
    (spec, mine), (base_spec, theirs) = finished(label, False), finished(control, False)
    if spec["worlds"] != base_spec["worlds"] or spec["metadata_sha256"] != base_spec["metadata_sha256"]:
        raise ValueError(f"{label} and {control} were fitted on different worlds or root metadata")
    drifted = sorted(path for path in spec["inputs"].keys() & base_spec["inputs"].keys()
                     if spec["inputs"][path] != base_spec["inputs"][path])
    if drifted:
        raise ValueError(f"{label} and {control} saw different bytes in shared inputs: {drifted}")
    hits, base = load_hits(label), load_hits(control)
    rows = {key: B.compare(hits[key], base[key], den) for key in hit_names()}
    passed = gates(rows)
    control_recipe = base_spec["params"] == spec["params"]
    bound = {role: {"spec_sha256": completion["spec_sha256"],
                    "completion_sha256": worlds.digest(run_dir(name, False) / "completion.json")}
             for role, name, completion in (("label", label, mine), ("control", control, theirs))}
    return json.loads(json.dumps({"label": label, "control": control, "gates": GATES, "comparison": rows, "passed": passed,
                                  "control_recipe": control_recipe, "promote": all(passed.values()) and control_recipe,
                                  "bound": bound}))


def compare(label: str, control: str) -> dict:
    result = comparison(label, control)
    mine, base = load_hits(label), load_hits(control)
    shipped = {key: np.load(path) for key, path in shipped_hits().items() if path.exists()}
    result["extra_hits_vs_shipped"] = {name: {key: int((hits[key] - shipped[key]).sum()) for key in shipped}
                                       for name, hits in ((label, mine), (control, base))}
    atomic_write(run_dir(label, False) / f"compare_{control}.json", json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return result


def deployment_parts(roots: Sequence[Path]) -> list[list[str]]:
    """Column names per source of the deployment worlds' feature roots; they must agree across worlds."""
    train_worlds, target = run_worlds(True)
    found = {world: parts_of(world, roots) for world in (*train_worlds, target)}
    parts = found[target]
    if any(other != parts for other in found.values()):
        raise ValueError("deployment worlds carry different feature columns")
    return parts


def require_promotion(label: str, control: str, swaps: Sequence[str] = (), adds: Sequence[str] = ()) -> dict:
    """Preflight of a deployment fit: raises unless `label` passed every gate against `control` on finished validation runs,
    the deployment feature roots are exactly the validated ones and the s0 inputs still equal the validated bytes.  Never
    trusts a stored boolean: the comparison is recomputed from the integrity-checked hit vectors and must equal the stored
    report."""
    roots = resolve_roots(swaps, adds)
    current = comparison(label, control)
    path = run_dir(label, False) / f"compare_{control}.json"
    if not path.is_file():
        raise ValueError(f"no comparison of {label} against {control}; run compare first")
    saved = json.loads(path.read_text())
    if any(saved.get(key) != value for key, value in current.items()):
        raise ValueError(f"stale comparison {path}: validation results changed after it was written; run compare again")
    if not current["promote"]:
        failed = sorted(key for key, ok in current["passed"].items() if not ok)
        raise ValueError(f"{label} is not promoted against {control}: failed gates {failed}, "
                         f"control uses the same fit recipe: {current['control_recipe']}")
    spec, _ = finished(label, False)
    if spec["roots"] != [str(root) for root in roots]:
        raise ValueError(f"deployment roots {[str(root) for root in roots]} differ from the validated {spec['roots']}")
    if spec["params"] != recipe():
        raise ValueError("the validated run used a different recipe")
    if deployment_parts(roots) != spec["parts"]:
        raise ValueError("deployment feature columns differ from the validated ones")
    s0 = Frame("s0", roots)
    if world_identity("s0") != spec["worlds"]["s0"]:
        raise ValueError("the s0 world identity changed since validation")
    drifted = sorted(path for path, checksum in s0.digests.items() if spec["inputs"].get(path) != checksum)
    if drifted:
        raise ValueError(f"s0 inputs changed since validation: {drifted}")
    report = {"promotion": "ok", "label": label, "control": control, "roots": spec["roots"], "features": len(spec["features"])}
    print(json.dumps(report), flush=True)
    return report


def export(label: str) -> list[dict]:
    directory = run_dir(label, True)
    finished(label, True)
    main = np.load(directory / f"{mixture_name()}.npy")
    if not np.array_equal(main, mix(np.load(directory / "raw_0.npy"), np.load(directory / f"raw_it{ITERATIONS}.npy"))):
        raise ValueError("main mixture differs from the bag and CatBoost predictions")
    tables = export_tables(main)
    reports = []
    for unit, table in tables.items():
        path = Path("submissions") / f"{label}_rank{unit}11.csv"
        write_csv(table, path)
        reports.append(verify(path, SUBMISSIONS[4]))
        print(json.dumps(reports[-1]), flush=True)
    return reports


def check_names() -> dict:
    expected = json.loads((MODELS / "deployment/manifest.json").read_text())["features"]
    found = {world: assemble(parts_of(world, default_roots())) for world in worlds.WORLDS}
    wrong = [world for world, names in found.items() if names != expected]
    return {"ok": not wrong, "features": len(expected), "mismatched_worlds": wrong}


def check_inference(rows: int | None, threads: int) -> dict:
    frame, metadata = Frame("s0"), root_metadata(False)
    booster = xgb.Booster()
    booster.load_model(str(MODELS / "validation/seed0.ubj"))
    raw = predict(booster, frame, metadata, rows, threads)
    xgboost_diff = float(np.abs(raw.astype(np.float64) - np.load(MODELS / "validation/seed0_0.npy", mmap_mode="r")[:len(raw)]).max())
    result = {"rows": len(raw), "xgboost_max_abs_diff": xgboost_diff, "ok": xgboost_diff <= 1e-6}
    try:
        catboost = import_catboost()
    except ValueError as error:
        return {**result, "catboost": f"skipped: {error}"}
    model = catboost.CatBoostClassifier()
    model.load_model(str(CATBOOST / "validation/model.cbm"))
    raw = predict(model, frame, metadata, rows, threads)
    catboost_diff = float(np.abs(raw - np.load(CATBOOST / f"validation/raw_it{ITERATIONS}.npy", mmap_mode="r")[:len(raw)]).max())
    return {**result, "catboost_max_abs_diff": catboost_diff, "ok": result["ok"] and catboost_diff <= 1e-9}


def check_metrics() -> dict:
    frame = Frame("s0")
    bag = np.load(MODELS / "validation/raw_0.npy")
    cat = np.load(CATBOOST / f"validation/raw_it{ITERATIONS}.npy")
    cases = {"seed0": (np.load(MODELS / "validation/seed0_0.npy"), shipped_hits()["seed0"]),
             "bag": (bag, shipped_hits()["bag"]), "mixture": (mix(bag, cat), shipped_hits()["mixture"])}
    result = {}
    for name, (raw, path) in cases.items():
        hits, shipped = evaluate(raw, frame), np.load(path)
        result[name] = {"hits": int(hits.sum()), "shipped": int(shipped.sum()), "equal": bool(np.array_equal(hits, shipped))}
    return {"ok": all(case["equal"] for case in result.values()), **result}


def check_export() -> dict:
    main = np.load(BLEND / f"deployment/{mixture_name()}.npy")
    tables = export_tables(main)
    result = {}
    with tempfile.TemporaryDirectory() as temporary:
        for unit, table in tables.items():
            found = write_csv(table, Path(temporary) / f"units{unit}.csv")
            result[f"units{unit}"] = {"sha256": found, "equal": found == worlds.digest(SUBMISSIONS[unit])}
    return {"ok": all(case["equal"] for case in result.values()), **result}


def check(rows: int | None) -> bool:
    threads = os.cpu_count() or 1
    steps = {"names": check_names, "inference": lambda: check_inference(rows, threads),
             "metrics": check_metrics, "export": check_export}
    passed = True
    for name, step in steps.items():
        try:
            result = step()
        except (ValueError, OSError, KeyError, ImportError, RuntimeError) as error:
            result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        passed &= result["ok"]
        print(json.dumps({"check": name, **result}), flush=True)
    return passed


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    tester = commands.add_parser("check")
    tester.add_argument("--rows", type=int)
    trainer = commands.add_parser("fit")
    trainer.add_argument("--label", required=True)
    trainer.add_argument("--deployment", action="store_true")
    trainer.add_argument("--swap", nargs="+", action="extend", default=[], metavar="NAME=ROOT")
    trainer.add_argument("--add", nargs="+", action="extend", default=[], metavar="ROOT")
    trainer.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    comparer = commands.add_parser("compare")
    comparer.add_argument("--label", required=True)
    comparer.add_argument("--control", required=True)
    promoter = commands.add_parser("require-promotion")
    promoter.add_argument("--label", required=True)
    promoter.add_argument("--control", required=True)
    promoter.add_argument("--swap", nargs="+", action="extend", default=[], metavar="NAME=ROOT")
    promoter.add_argument("--add", nargs="+", action="extend", default=[], metavar="ROOT")
    exporter = commands.add_parser("export")
    exporter.add_argument("--label", required=True)
    args = parser.parse_args()
    if args.command == "check":
        sys.exit(0 if check(args.rows) else 1)
    if args.command == "fit":
        fit(args.label, args.deployment, args.swap, args.add, args.threads)
    elif args.command == "compare":
        compare(args.label, args.control)
    elif args.command == "require-promotion":
        try:
            require_promotion(args.label, args.control, args.swap, args.add)
        except ValueError as error:
            print(json.dumps({"promotion": "refused", "reason": str(error)}), flush=True)
            sys.exit(1)
    else:
        export(args.label)


if __name__ == "__main__":
    main()
