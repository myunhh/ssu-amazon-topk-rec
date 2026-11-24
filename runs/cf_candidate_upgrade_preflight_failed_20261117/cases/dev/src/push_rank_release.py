from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from src import boost_cv as B
from src import push_model_blend as M
from src import rerank as R
from src import sim_deploy as S
from src import world_rerank as W
from src.context_cache import digest
from src.context_export import verify
from src.data import N_ITEMS, load_test_users, load_train


def edge_boost(full: pd.DataFrame) -> np.ndarray:
    train, valid = B.split0()
    counts = np.bincount(full.item_id, minlength=N_ITEMS)
    frequencies = np.bincount(counts)
    observed = np.flatnonzero(frequencies)
    support = np.arange(15, 6000)
    likelihood = binom.pmf(observed[:, None], support[None, :], 0.8)
    prior = np.full(len(support), 1 / len(support))
    for _ in range(300):
        posterior = likelihood * prior
        posterior /= posterior.sum(1, keepdims=True) + 1e-300
        prior = (frequencies[observed][:, None] * posterior).sum(0)
        prior /= prior.sum()
    posterior = likelihood * prior
    posterior /= posterior.sum(1, keepdims=True)
    expected_test = dict(zip(observed, (posterior * (support[None, :] - observed[:, None])).sum(1)))
    expected_local = pd.Series(np.bincount(valid.item_id, minlength=N_ITEMS)).groupby(
        np.bincount(train.item_id, minlength=N_ITEMS)).mean()
    ratio = np.ones(counts.max() + 1)
    for count in range(counts.min(), 15):
        x = 0.8 * count
        lo, hi = int(np.floor(x)), int(np.ceil(x))
        ratio[count] = np.clip(expected_test[count] /
                               (expected_local[lo] + (expected_local[hi] - expected_local[lo]) * (x - lo)) /
                               1.25, 1.0, 3.0)
    return (ratio ** 1.5)[counts]


def recommendations(main: np.ndarray, ranks: list[np.ndarray], user: np.ndarray, item: np.ndarray,
                    cohort: np.ndarray, expected: np.ndarray, boost: np.ndarray, units: int) -> pd.DataFrame:
    average = sum(weight * rank for weight, rank in zip((units, 1, 1), ranks)) / (units + 2)
    blend = np.sort(main)[np.argsort(np.argsort(average, kind="stable"), kind="stable")]
    calibrated = R.calibrate(blend.astype(np.float64), item, expected, 0.15) * boost[item]
    table = pd.DataFrame({"user": user, "item": item, "rr": calibrated})
    top = table.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
    result = top.groupby("user")["item"].apply(lambda values: " ".join(map(str, values)))
    if result.reindex(cohort).isna().any():
        raise ValueError("missing test user")
    return pd.DataFrame({"user_id": cohort, "item_id": result.reindex(cohort).to_numpy()})


def run(directory: Path, units: int, verify_only: bool) -> None:
    if not 1 <= units <= 8:
        raise ValueError("main rank units must be between1 and8")
    release = json.loads((directory / "release_completion.json").read_text())
    selection = json.loads((directory / "release_identity.json").read_text())
    blend_done = json.loads((directory / "completion.json").read_text())
    if len(release["files"]) != 1 or len(blend_done["results"]) != 1:
        raise ValueError("a single completed standard release is required")
    reference = Path(release["files"][0]["path"])
    if digest(reference) != release["files"][0]["sha256"]:
        raise ValueError("changed standard submission")
    group = selection["group"]
    xgb_dir = W.OUT / f"root_fixed_{group}" / "deployment"
    mean, _ = M.xgb_mean(xgb_dir, "test")
    cat_dir = Path(selection["cat_directory"])
    M.checked_spec(cat_dir, "test")
    cat_done = json.loads((cat_dir / "completion.json").read_text())
    if cat_done["model_sha256"] != digest(cat_dir / "model.cbm"):
        raise ValueError("changed CatBoost checkpoint")
    cat_raw = cat_dir / f"raw_it{selection['iterations']}.npy"
    cat_record = next(row for row in cat_done["results"] if row["iterations"] == selection["iterations"])
    if cat_record["prediction_sha256"] != digest(cat_raw):
        raise ValueError("changed CatBoost probabilities")
    raw_path = directory / f"{blend_done['results'][0]['name']}.npy"
    main = np.load(raw_path)
    fraction = selection["cat_fraction"]
    if not np.array_equal(main, (1 - fraction) * mean + fraction * np.load(cat_raw)):
        raise ValueError("main mixture differs from actual completed models")
    del mean
    if digest(raw_path) != blend_done["results"][0]["prediction_sha256"]:
        raise ValueError("changed main mixture")
    inputs = dict(selection["inputs"])
    paths = [directory / name for name in ("release_identity.json", "release_completion.json", "manifest.json", "completion.json")]
    paths += [raw_path, reference, xgb_dir / "manifest.json", xgb_dir / "completion.json",
              cat_dir / "manifest.json", cat_dir / "completion.json", Path(__file__), Path(M.__file__)]
    inputs.update({str(path): digest(path) for path in paths})
    if any(digest(Path(path)) != checksum for path, checksum in inputs.items()):
        raise ValueError("changed released dependency")
    identity = {"inputs": inputs, "main_rank_units": units, "legacy_rank_units": [1, 1],
                "recipe": "weighted within-user percentile ranks; main probability-distribution remap; gamma.15; exact legacy edge1.5",
                "scope": "exact-standard-control guard; weighted final blend has no clean local or Public performance measurement"}
    output = Path("runs/leaderboard_push_20261114/rank_weighted") / f"{digest(raw_path)[:12]}_w{units}"
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "identity.json"
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise ValueError("changed weighted release identity")
    lock.write_text(json.dumps(identity, indent=2))
    full = load_train()
    user = np.load(S.fpath("test") / "user.npy")
    item = np.load(S.fpath("test") / "item.npy").astype(np.int64)
    cohort = load_test_users()
    legacy = [S.SIM / f"test_raw_count0.8_{name}.npy" for name in ("aug123", "aug12_rt")]
    ranks = [pd.Series(value).groupby(user).rank(pct=True).to_numpy() for value in
             (main, *(np.load(path) for path in legacy))]
    expected = 0.25 * np.bincount(full.item_id, minlength=N_ITEMS)
    boost = edge_boost(full)
    control = recommendations(main, ranks, user, item, cohort, expected, boost, 1)
    control_sha = hashlib.sha256(control.to_csv(index=False).encode()).hexdigest()
    if control_sha != digest(reference):
        raise ValueError("weighted implementation does not exactly reproduce the audited standard CSV")
    receipt = {"identity_sha256": digest(lock), "standard_control_sha256": control_sha,
               "standard_control_exact": True, "submitted": False, "files": []}
    if not verify_only:
        prior_receipt = output / "release.json"
        if prior_receipt.exists():
            saved = json.loads(prior_receipt.read_text())
            for entry in saved["files"]:
                if digest(Path(entry["path"])) != entry["sha256"]:
                    raise ValueError("changed weighted submission")
            print(json.dumps(saved), flush=True)
            return
        used = [int(path.name.split("_")[0]) for path in Path("submissions").glob("[0-9]*_*.csv")]
        target = Path("submissions") / f"{max(used) + 1}_rankmain{units}_{group}_cat{round(fraction * 100)}_cf08_cal015_edge15.csv"
        result = recommendations(main, ranks, user, item, cohort, expected, boost, units)
        result.to_csv(target, index=False)
        receipt["files"] = [verify(target, reference)]
    if any(digest(Path(path)) != checksum for path, checksum in inputs.items()):
        raise ValueError("weighted release dependencies changed during execution")
    (output / ("control.json" if verify_only else "release.json")).write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--main-units", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.release_dir, args.main_units, args.verify_only)
