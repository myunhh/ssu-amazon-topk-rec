from __future__ import annotations

import gc
import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import lightgbm as lgb
import numpy as np
import pandas as pd  # noqa: PANDAS_OK  # Existing reranker APIs consume pandas frames.
import torch

from src import rerank as R
from src.data import N_ITEMS, N_USERS, Histories, data_dir, load_train, split
from src.latent_experiment import DEPTHS, ROOT, checkpoint_paths
from src.train import pick_device

BASE_FEATURES: Final = R.FEATS_V3 + R.CG_FEATS["ev"]
CONFIGS: Final = {"baseline": [], "latent2": ["z_latent2"], "latent4": ["z_latent4"]}


@dataclass(frozen=True, slots=True)
class ExperimentMismatch(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return self.reason


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def choose_depth(scores: Mapping[str, float]) -> int | None:
    if set(scores) != set(CONFIGS) or not all(np.isfinite(value) for value in scores.values()):
        raise ExperimentMismatch("complete finite baseline/latent2/latent4 scores are required")
    winner = max(DEPTHS, key=lambda depth: scores[f"latent{depth}"])
    return winner if scores[f"latent{winner}"] > scores["baseline"] else None


def ensure_manifest() -> None:
    expected = {"n_cand": 200, "extra_k": 30, "val_attn": R.VAL_ATTN, "blend": R.BLEND}
    if json.loads(Path("runs/rerank_v3_frame.json").read_text()) != expected:
        raise ExperimentMismatch("candidate cache does not match submission 24's recipe")
    paths = [Path("runs/rerank_v3_frame.pkl"), Path("runs/a20_base_random/summary.json"),
             Path("runs/test_scores_v3_cgev_bag5.npz"),
             *(data_dir() / name for name in ("train.csv", "test.csv", "item_meta.jsonl")),
             *(Path("artifacts") / name for name in ("item_review_val20.npy", "item_review_full.npy",
                                                    "item_text.npy", "item_bge.npy", "item_cat_tokens.npy")),
             *map(Path, R.VAL_ATTN + R.FULL_ATTN),
             *(Path(path) for depth in DEPTHS for path in checkpoint_paths(depth)),
             *map(Path, ["src/models/attention_rec.py", "src/models/latent_cross.py",
                         "src/train.py", "src/rerank.py", "src/latent_cv.py",
                         "src/latent_experiment.py", "src/latent_submission.py",
                         "src/data.py", "src/predict.py", "src/ensemble.py",
                         "src/models/cgease.py", "src/models/episode.py"])]
    manifest = {"inputs": {str(path): sha256(path) for path in paths}, "candidate_recipe": expected,
                "configs": CONFIGS, "base_features": BASE_FEATURES, "folds": "user_id % 2",
                "bag_seeds": list(range(5)), "rounds": 600, "calib_gamma": 0.15,
                "split": "random", "holdout_fraction": 0.2, "split_seed": 0,
                "versions": {"torch": torch.__version__, "lightgbm": lgb.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__}}
    path = ROOT / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ExperimentMismatch("experiment inputs changed; use a fresh experiment directory")
    path.write_text(json.dumps(manifest, indent=2))


def prepare_frame() -> pd.DataFrame:
    cache = ROOT / "features.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    tr, _ = split(load_train(), "random", 0.2, 0)
    hist = Histories.from_df(tr)
    frame = pd.read_pickle("runs/rerank_v3_frame.pkl")
    identity = frame[["user", "item", "label"]].to_numpy(copy=True)
    print(json.dumps({"stage": "prepare_features", "rows": len(frame)}), flush=True)
    R.add_time_feats(frame, tr)
    R.add_episode_feats(frame, hist)
    R.add_cg_feats(frame, hist, "item_review_val20.npy", "ev")
    for depth in DEPTHS:
        name = f"latent{depth}"
        R.add_attn_feats(frame, hist, {name: checkpoint_paths(depth)}, pick_device())
        if not np.isfinite(frame[f"z_{name}"]).all():
            raise ExperimentMismatch(f"non-finite feature: {name}")
        print(json.dumps({"stage": "feature_ready", "name": name}), flush=True)
    if not np.array_equal(identity, frame[["user", "item", "label"]].to_numpy()):
        raise ExperimentMismatch("adding features changed the fixed candidates or labels")
    temporary = cache.with_suffix(".tmp.pkl")
    frame.to_pickle(temporary)
    temporary.replace(cache)
    return frame


def fit_oof(frame: pd.DataFrame, name: str) -> np.ndarray:
    feats = BASE_FEATURES + CONFIGS[name]
    folds = frame["user"].to_numpy() % 2
    oof = np.empty(len(frame), dtype=np.float64)
    for fold in (0, 1):
        train = frame.loc[folds != fold, feats + ["label"]]
        test = frame.loc[folds == fold, feats]
        predictions = np.zeros(len(test), dtype=np.float64)
        for seed in range(5):
            prefix = ROOT / f"{name}_fold{fold}_seed{seed}"
            model_path, pred_path = prefix.with_suffix(".txt"), prefix.with_suffix(".npy")
            if pred_path.exists():
                predicted = np.load(pred_path)
            else:
                started = time.monotonic()
                print(json.dumps({"stage": "cv_fit", "config": name, "fold": fold, "seed": seed}), flush=True)
                if model_path.exists():
                    model = lgb.Booster(model_file=str(model_path))
                else:
                    model = R.fit_ranker(train, 600, feats, seed)
                    temporary = model_path.with_suffix(".tmp.txt")
                    model.save_model(str(temporary))
                    temporary.replace(model_path)
                predicted = model.predict(test)
                temporary = pred_path.with_suffix(".tmp.npy")
                np.save(temporary, predicted)
                temporary.replace(pred_path)
                print(json.dumps({"stage": "cv_fit_complete", "config": name, "fold": fold,
                                  "seed": seed, "seconds": round(time.monotonic() - started, 1)}), flush=True)
            if predicted.shape != predictions.shape or not np.isfinite(predicted).all():
                raise ExperimentMismatch(f"invalid predictions: {pred_path}")
            predictions += predicted
        oof[folds == fold] = predictions / 5
    return oof


def compare() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    ensure_manifest()
    frame = prepare_frame()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    tr, va = split(load_train(), "random", 0.2, 0)
    gt = Histories.from_df(va).items
    expected = 0.25 * np.bincount(tr.item_id, minlength=N_ITEMS)
    denominators = np.array([min(len(items), 20) for items in gt])
    results: dict[str, float] = {}
    counts: dict[str, np.ndarray] = {}
    for name in CONFIGS:
        raw = fit_oof(frame, name)
        frame["rr"] = R.calibrate(raw, frame["item"].to_numpy(), expected, 0.15)
        top = frame.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
        hits = top.groupby("user")["label"].sum().reindex(range(N_USERS), fill_value=0).to_numpy()
        counts[name] = hits
        results[name] = float(hits.sum() / denominators.sum())
        np.save(ROOT / f"{name}_hits.npy", hits)
        print(json.dumps({"stage": "cv_result", "config": name, "recall20": results[name],
                          "hits": int(hits.sum()), "denominator": int(denominators.sum())}), flush=True)
        (ROOT / "cv_progress.json").write_text(json.dumps(results, indent=2))
    differences = {}
    for name in ("latent2", "latent4"):
        delta = results[name] - results["baseline"]
        residual = counts[name] - counts["baseline"] - delta * denominators
        se = float(residual.std(ddof=1) / np.sqrt(N_USERS) / denominators.mean())
        differences[name] = {"delta": delta, "extra_hits": int((counts[name] - counts["baseline"]).sum()),
                             "paired_user_95ci": [delta - 1.96 * se, delta + 1.96 * se]}
    result = {"scores": results, "selected_depth": choose_depth(results), "differences": differences,
              "uncertainty_note": "paired-user normal interval conditional on the fitted models; selection is not accounted for"}
    (ROOT / "cv_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"stage": "cv_complete", **result}), flush=True)
