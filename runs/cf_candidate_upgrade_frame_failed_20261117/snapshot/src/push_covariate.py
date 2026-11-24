from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from src import boost_cv as B
from src import sim_deploy as S
from src import world_rerank as W
from src.context_cache import digest
from src.data import data_dir, load_train
from src.push_extra import OUT as EXTRA


def bounded_weights(probability: np.ndarray, original: np.ndarray) -> np.ndarray:
    if not np.isfinite(probability).all() or not np.isfinite(original).all() or np.any(original <= 0):
        raise ValueError("invalid domain probability or sampling weights")
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    ratio = np.clip(probability / (1 - probability), 0.5, 2.0)
    weighted = original.astype(np.float64) * ratio
    weighted *= original.sum(dtype=np.float64) / weighted.sum()
    return weighted.astype(np.float32)


def register(base: str, worlds: tuple[str, ...]) -> list[str]:
    names = None
    for world in worlds:
        path = EXTRA / base / world
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["sha256"] != digest(path / "X.npy"):
            raise ValueError("changed prepared extra features")
        for source, checksum in manifest["identity"]["inputs"].items():
            if digest(Path(source)) != checksum:
                raise ValueError("changed combined feature source")
        current = manifest["identity"]["names"]
        if names is not None and names != current:
            raise ValueError("mismatched feature columns")
        names = current
    W.EXTRAS[base] = (EXTRA / base, names)
    return S.FEATS + names


def fit_domain(directory: Path, frames: list[W.Frame], target: W.Frame, metadata: np.ndarray,
               names: list[str]) -> list[xgb.Booster]:
    paths = [data_dir() / "train.csv", Path(__file__), Path("src/world_rerank.py"),
             Path("src/context_sampling.py"), Path("src/push_extra.py"), Path("src/sim_deploy.py"),
             Path("src/boost_cv.py"), Path("src/data.py"), directory / "root_metadata.npy"]
    for frame in [*frames, target]:
        paths.extend(frame.directory / f"{part}.npy" for part in ("X", "user", "item"))
        paths.extend([W.extra_path(frame.group, frame.world), EXTRA / frame.group / frame.world / "manifest.json"])
    params = {"objective": "binary:logistic", "tree_method": "hist", "max_depth": 3, "eta": 0.1,
              "lambda": 20, "subsample": 0.8, "colsample_bytree": 0.8, "nthread": 4, "max_bin": 128}
    identity = {"source_worlds": [frame.world for frame in frames], "target_world": target.world,
                "source_count_fix": False, "target_count_fix": True, "sample_seed": 1701,
                "source_rows_each": 200000, "target_rows": 600000, "rounds": 100, "params": params,
                "folding": "user parity; each source row weighted by model trained on the other parity",
                "domain_labels": "source=0,target=1; heldout recommendation labels never used",
                "domain_class_weights": "equal total mass for source and target within each training parity",
                "weight_ratio_clip": [0.5, 2.0], "normalization": "preserve total weighted mass per source world",
                "inputs": {str(path): digest(path) for path in paths}}
    receipt = directory / "domain_training.json"
    models = [directory / f"domain_fold{fold}.ubj" for fold in range(2)]
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["identity"] != identity or saved["model_sha256"] != [digest(path) for path in models]:
            raise ValueError("changed domain model")
        output = []
        for path in models:
            model = xgb.Booster()
            model.load_model(path)
            output.append(model)
        return output
    rng = np.random.default_rng(1701)
    values, labels, users = [], [], []
    for frame in frames:
        rows = rng.choice(len(frame.user), 200000, replace=False)
        values.append(frame.values(rows, metadata, False))
        labels.append(np.zeros(len(rows), np.float32))
        users.append(frame.user[rows])
    rows = rng.choice(len(target.user), 600000, replace=False)
    values.append(target.values(rows, metadata, True))
    labels.append(np.ones(len(rows), np.float32))
    users.append(target.user[rows])
    X, y, user = np.concatenate(values), np.concatenate(labels), np.concatenate(users)
    del values, labels, users
    gc.collect()
    output, auc = [], []
    for fold in range(2):
        fit = user % 2 != fold
        train_labels = y[fit]
        positive = train_labels.sum()
        weights = np.where(train_labels > 0, len(train_labels) / (2 * positive),
                           len(train_labels) / (2 * (len(train_labels) - positive))).astype(np.float32)
        train = xgb.QuantileDMatrix(X[fit], label=train_labels, weight=weights,
                                   feature_names=names, max_bin=128, nthread=4)
        model = xgb.train({**params, "seed": fold}, train, 100)
        model.save_model(models[fold])
        predicted = model.inplace_predict(X[~fit])
        auc.append(float(roc_auc_score(y[~fit], predicted)))
        output.append(model)
        del train
        gc.collect()
    if any(digest(Path(path)) != checksum for path, checksum in identity["inputs"].items()):
        raise ValueError("domain inputs changed")
    receipt.write_text(json.dumps({"identity": identity, "model_sha256": [digest(path) for path in models],
                                   "heldout_user_domain_auc": auc}, indent=2))
    print(json.dumps({"domain_auc_by_user_parity": auc}), flush=True)
    return output


def run(base: str, seeds: list[int], deployment: bool) -> None:
    worlds, target_world = (("s0", "s1", "s2"), "test") if deployment else (("g1", "g2", "g3"), "s0")
    names = register(base, (*worlds, target_world))
    group = base + "_covariate"
    W.EXTRAS[group] = W.EXTRAS[base]
    directory = W.OUT / f"root_fixed_{group}" / ("deployment" if deployment else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    metadata = W.root_metadata(load_train() if deployment else B.split0()[0])
    metadata_path = directory / "root_metadata.npy"
    if metadata_path.exists() and not np.array_equal(np.load(metadata_path), metadata, equal_nan=True):
        raise ValueError("changed root metadata")
    np.save(metadata_path, metadata)
    source_frames = [W.Frame(world, False, base) for world in worlds]
    target_frame = W.Frame(target_world, False, base)
    models = fit_domain(directory, source_frames, target_frame, metadata, names)
    original = W.Iterator

    class WeightedIterator(original):
        def __init__(self, frames, metadata, seed, names):
            super().__init__(frames, metadata, seed, names)
            for index, frame in enumerate(frames):
                rows = self.rows[index]
                probability = np.empty(len(rows), np.float32)
                for start in range(0, len(rows), 250000):
                    end = min(start + 250000, len(rows))
                    selected = rows[start:end]
                    values = frame.values(selected, metadata, False)
                    parity = frame.user[selected] % 2
                    for fold, model in enumerate(models):
                        mask = parity == fold
                        probability[start:end][mask] = model.inplace_predict(values[mask])
                self.weights[index] = bounded_weights(probability, self.weights[index])
                self.stats[index]["domain_probability_mean"] = float(probability.mean())
                self.stats[index]["domain_weighted_rows"] = float(self.weights[index].sum(dtype=np.float64))

    try:
        W.Iterator = WeightedIterator
        W.run(group, False, "root", seeds, deployment)
    finally:
        W.Iterator = original
    (directory / "covariate_method.json").write_text(json.dumps({"base_group": base,
        "source_sha256": digest(Path(__file__)), "domain_receipt_sha256": digest(directory / "domain_training.json")}, indent=2))
    if not deployment:
        denominator = S.outer_eval()["den"]
        comparisons = {}
        for name in [f"seed{seed}" for seed in seeds] + (["bag"] if len(seeds) > 1 else []):
            control = W.OUT / f"root_fixed_{base}" / "validation" / f"{name}_hits.npy"
            comparisons[name] = B.compare(np.load(directory / f"{name}_hits.npy"), np.load(control), denominator)
        (directory / "covariate_comparison.json").write_text(json.dumps(comparisons, indent=2))
        print(json.dumps({"covariate_comparisons": comparisons}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-group", default="rich_temporal_preference_fashiongram")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    run(args.base_group, args.seeds, args.deployment)
