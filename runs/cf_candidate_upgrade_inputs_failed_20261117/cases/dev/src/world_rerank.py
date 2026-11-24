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
from src.candidate_rank import novel_frame
from src.context_cache import digest
from src.context_features import PREF_NAMES, TIME_NAMES
from src.context_sampling import sample_rows
from src.context_training import Progress
from src.data import N_ITEMS, data_dir, load_train

OUT = Path("runs/leaderboard_push_20261114/models")
EXTRAS = {
    "none": (None, []),
    "rich": (Path("runs/rich_text_v1/features"), ["z_large_text", "rank_large_text", "large_text_max",
              "large_text_mean", "large_text_top3", "large_text_positive_mean"]),
    "temporal": (Path("runs/temporal_support_v1/features"), [f"cg_time{w}_{s}" for w in (7, 30, 90) for s in ("mean", "max")]),
    "slim": (Path("runs/slim_v1/features"), ["z_slim", "rank_slim", "slim_max", "slim_top3"]),
    "preference": (Path("runs/context_v1/features"), list(PREF_NAMES)),
}


def root_metadata(train) -> np.ndarray:
    count = np.bincount(train.item_id, minlength=N_ITEMS)
    total = np.bincount(train.item_id, weights=train.rating, minlength=N_ITEMS)
    mean = np.divide(total, count, out=np.full(N_ITEMS, np.nan), where=count > 0)
    return np.stack([mean.astype(np.float32), np.log1p(count.astype(np.float32))], axis=1)


def apply_metadata(values: np.ndarray, items: np.ndarray, metadata: np.ndarray | None) -> np.ndarray:
    result = values.copy()
    if metadata is not None:
        result[:, S.FEATS.index("meta_avg_rating")] = metadata[items, 0]
        result[:, S.FEATS.index("meta_log_nrating")] = metadata[items, 1]
    return result


def extra_path(group: str, world: str) -> Path | None:
    root, _ = EXTRAS[group]
    if root is None:
        return None
    return root / f"{world}.npy" if group == "preference" else root / world / "X.npy"


class Frame:
    def __init__(self, world: str, novel: bool, group: str):
        self.world, self.novel, self.group = world, novel, group
        self.directory = novel_frame(world) if novel else S.fpath(world)
        self.X = np.load(self.directory / "X.npy", mmap_mode="r")
        self.user = np.load(self.directory / "user.npy", mmap_mode="r")
        self.item = np.load(self.directory / "item.npy", mmap_mode="r")
        path = self.directory / "label.npy"
        self.label = np.load(path, mmap_mode="r") if path.exists() else None
        if len(self.X) != len(self.item) or len(self.user) != len(self.item):
            raise ValueError("unaligned frame")
        if novel and group != "none":
            raise ValueError("extra features are not available for novel candidates")
        extra = extra_path(group, world)
        self.extra = np.load(extra, mmap_mode="r") if extra is not None else None
        if self.extra is not None and len(self.extra) != len(self.X):
            raise ValueError("unaligned extra features")

    def values(self, rows, metadata: np.ndarray | None, count_fix: bool) -> np.ndarray:
        values = apply_metadata(self.X[rows], self.item[rows], metadata)
        if count_fix:
            values = S.count_rescale(0.8)(values)
        if self.extra is not None:
            extra = self.extra[rows]
            if self.group == "preference":
                extra = extra[:, len(TIME_NAMES):]
            values = np.concatenate([values, extra], axis=1)
        return values


class Iterator(xgb.DataIter):
    def __init__(self, frames: list[Frame], metadata: np.ndarray | None, seed: int, names: list[str]):
        super().__init__(release_data=True)
        self.frames, self.metadata, self.names = frames, metadata, names
        self.rows, self.weights, self.stats, self.batches = [], [], [], []
        worlds = list(dict.fromkeys(frame.world for frame in frames))
        for index, frame in enumerate(frames):
            if frame.label is None:
                raise ValueError("training frame has no labels")
            sampling_seed = 41000 + 100 * seed + worlds.index(frame.world) + 20000 * frame.novel
            rows, weights = sample_rows(frame.label, sampling_seed)
            self.rows.append(rows)
            self.weights.append(weights)
            self.stats.append({"world": frame.world, "novel": frame.novel, "rows": len(rows),
                               "positives": int(frame.label[rows].sum()), "weighted_rows": float(weights.sum())})
            self.batches.extend((index, start, min(start + 500000, len(rows))) for start in range(0, len(rows), 500000))
        self.position = 0

    def reset(self) -> None:
        self.position = 0

    def next(self, input_data: Callable[..., None]) -> bool:
        if self.position == len(self.batches):
            return False
        index, start, stop = self.batches[self.position]
        frame, rows = self.frames[index], self.rows[index][start:stop]
        input_data(data=frame.values(rows, self.metadata, False), label=frame.label[rows],
                   weight=self.weights[index][start:stop], feature_names=self.names)
        self.position += 1
        return True


def evaluate(directory: Path, frames: list[Frame], predictions: list[np.ndarray], name: str,
             control: Path | None) -> dict:
    ev = S.outer_eval()
    user, item, labels = (np.concatenate([getattr(frame, key) for frame in frames]) for key in ("user", "item", "label"))
    keys = S.keys_of(user, item)
    if len(np.unique(keys)) != len(keys) or np.isin(keys, ev["tr_keys"]).any():
        raise ValueError("duplicate or seen candidates")
    if not np.array_equal(np.isin(keys, ev["va_keys"]), labels):
        raise ValueError("incorrect heldout labels")
    raw = np.concatenate(predictions)
    if raw.shape != labels.shape or not np.isfinite(raw).all():
        raise ValueError("invalid model predictions")
    hits = S.hits_world(user, item, labels, raw, ev["expected"])
    np.save(directory / f"{name}_hits.npy", hits)
    result = {"name": name, "hits": int(hits.sum()), "denominator": int(ev["den"].sum()),
              "recall": float(hits.sum() / ev["den"].sum()), "rows": len(raw),
              "positive_candidates": int(labels.sum())}
    if control is not None and control.exists():
        result["control"] = str(control)
        result["comparison"] = B.compare(hits, np.load(control), ev["den"])
    (directory / f"{name}_evaluation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"evaluation": str(directory), **result}), flush=True)
    return result


def run(group: str, expanded: bool, mode: str, seeds: list[int], deployment: bool) -> None:
    worlds, target = (("s0", "s1", "s2"), "test") if deployment else (("g1", "g2", "g3"), "s0")
    suffix = "expanded" if expanded else "fixed"
    directory = OUT / f"{mode}_{suffix}_{group}" / ("deployment" if deployment else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    root = load_train() if deployment else B.split0()[0]
    metadata = root_metadata(root) if mode == "root" else None
    if metadata is not None:
        np.save(directory / "root_metadata.npy", metadata)
    frames = [Frame(world, novel, group) for world in worlds for novel in ((False, True) if expanded else (False,))]
    targets = [Frame(target, novel, group) for novel in ((False, True) if expanded else (False,))]
    paths = {path for frame in frames + targets for path in frame.directory.glob("*.npy") if path.stem in ("X", "user", "item", "label")}
    paths.update(path for world in (*worlds, target) if (path := extra_path(group, world)) is not None)
    paths.add(data_dir() / "train.csv")
    sources = [Path(__file__), Path("src/data.py"), Path("src/context_sampling.py"), Path("src/sim_deploy.py"),
               Path("src/boost_cv.py"), Path("src/rerank.py"), Path("src/candidate_rank.py")]
    names = S.FEATS + EXTRAS[group][1]
    parameters = {**S.XGB_PARAMS, "eta": 0.02}
    spec = {"group": group, "expanded": expanded, "metadata_mode": mode, "worlds": worlds, "target": target,
            "features": names, "rounds": 1500, "parameters": parameters, "xgboost": xgb.__version__,
            "root_observed_rows": len(root), "count_factor": 0.8,
            "root_metadata_sha256": digest(directory / "root_metadata.npy") if metadata is not None else None,
            "inputs": {str(path): digest(path) for path in sorted(paths)},
            "sources": {str(path): digest(path) for path in sources}}
    spec = json.loads(json.dumps(spec))
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("changed experiment identity")
    manifest.write_text(json.dumps(spec, indent=2))
    for seed in seeds:
        model_path = directory / f"seed{seed}.ubj"
        meta_path = directory / f"seed{seed}.json"
        pred_paths = [directory / f"seed{seed}_{i}.npy" for i in range(len(targets))]
        if meta_path.exists():
            saved = json.loads(meta_path.read_text())
            if saved["model_sha256"] != digest(model_path) or saved["prediction_sha256"] != [digest(p) for p in pred_paths]:
                raise ValueError("changed completed model")
        else:
            iterator = Iterator(frames, metadata, seed, names)
            dtrain = xgb.QuantileDMatrix(iterator, max_bin=255, nthread=8)
            model = xgb.train({**parameters, "seed": seed}, dtrain, 1500,
                              callbacks=[Progress(f"{mode}_{suffix}_{group}", seed)])
            model.save_model(model_path)
            stats = iterator.stats
            del dtrain, iterator
            gc.collect()
            for frame, path in zip(targets, pred_paths):
                raw = np.empty(len(frame.X), dtype=np.float32)
                for start in range(0, len(raw), 250000):
                    sl = slice(start, min(start + 250000, len(raw)))
                    raw[sl] = model.inplace_predict(frame.values(sl, metadata, True))
                np.save(path, raw)
            meta_path.write_text(json.dumps({"sampling": stats, "model_sha256": digest(model_path),
                                             "prediction_sha256": [digest(p) for p in pred_paths]}, indent=2))
            del model, raw
            gc.collect()
        if not deployment:
            control = OUT / f"{mode}_fixed_none" / "validation" / f"seed{seed}_hits.npy"
            if mode == "original" and seed == 0:
                control = Path("runs/context_v1/sampled_baseline_hits.npy")
            if directory == control.parent:
                control = None
            evaluate(directory, targets, [np.load(p) for p in pred_paths], f"seed{seed}", control)
    predictions = [sum(np.load(directory / f"seed{seed}_{i}.npy").astype(np.float64) for seed in seeds) / len(seeds)
                   for i in range(len(targets))]
    for i, raw in enumerate(predictions):
        np.save(directory / f"raw_{i}.npy", raw)
    if not deployment and len(seeds) > 1:
        control = OUT / f"{mode}_fixed_none" / "validation" / "bag_hits.npy"
        evaluate(directory, targets, predictions, "bag", control if directory != control.parent else None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", choices=list(EXTRAS), default=["none"])
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--metadata", choices=["root", "original"], default="root")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    for group in args.groups:
        run(group, args.expanded, args.metadata, args.seeds, args.deployment)


if __name__ == "__main__":
    main()
