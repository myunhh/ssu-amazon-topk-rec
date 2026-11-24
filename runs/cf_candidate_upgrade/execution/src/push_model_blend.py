from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import world_rerank as W
from src.context_cache import digest
from src.context_export import verify
from src.data import load_train

ROOT = Path("runs/leaderboard_push_20261114/model_blends")


def checked_spec(directory: Path, target: str) -> dict:
    spec = json.loads((directory / "manifest.json").read_text())
    worlds = ["s0", "s1", "s2"] if target == "test" else ["g1", "g2", "g3"]
    if spec["target"] != target or spec["worlds"] != worlds:
        raise ValueError("wrong training worlds")
    for collection in ("inputs", "sources"):
        for path, checksum in spec[collection].items():
            if digest(Path(path)) != checksum:
                raise ValueError(f"changed source/input: {path}")
    metadata = W.root_metadata(load_train() if target == "test" else B.split0()[0])
    if not np.array_equal(metadata, np.load(directory / "root_metadata.npy"), equal_nan=True):
        raise ValueError("wrong root metadata")
    return spec


def xgb_mean(directory: Path, target: str) -> tuple[np.ndarray, dict]:
    spec = checked_spec(directory, target)
    if spec["expanded"] or spec["metadata_mode"] != "root":
        raise ValueError("fixed-candidate root-metadata XGB required")
    total = None
    for seed in range(3):
        saved = json.loads((directory / f"seed{seed}.json").read_text())
        prediction = directory / f"seed{seed}_0.npy"
        if saved["model_sha256"] != digest(directory / f"seed{seed}.ubj"):
            raise ValueError("changed XGB model")
        if saved["prediction_sha256"] != [digest(prediction)]:
            raise ValueError("changed XGB prediction")
        value = np.load(prediction).astype(np.float64)
        total = value if total is None else total + value
    mean = total / 3
    if not np.array_equal(mean, np.load(directory / "raw_0.npy")):
        raise ValueError("inexact three-seed mean")
    return mean, spec


def run(group: str, cat_dir: Path, iterations: list[int], fractions: list[float], deployment: bool,
        export_csv: bool) -> None:
    if any(not 0 < fraction < 1 for fraction in fractions):
        raise ValueError("fractions must be in (0,1)")
    if export_csv and (not deployment or len(iterations) != 1 or len(fractions) != 1):
        raise ValueError("export one completed deployment recipe")
    mode, target = ("deployment", "test") if deployment else ("validation", "s0")
    xgb_dir = W.OUT / f"root_fixed_{group}" / mode
    base, xgb_spec = xgb_mean(xgb_dir, target)
    cat_spec = checked_spec(cat_dir, target)
    done = json.loads((cat_dir / "completion.json").read_text())
    if done["model_sha256"] != digest(cat_dir / "model.cbm"):
        raise ValueError("changed CatBoost model")
    records = {row["iterations"]: row for row in done["results"]}
    frame = W.Frame(target, False, "none")
    for part in ("user", "item"):
        path = frame.directory / f"{part}.npy"
        checksum = digest(path)
        if any(spec["inputs"].get(str(path)) != checksum for spec in (xgb_spec, cat_spec)):
            raise ValueError("unaligned model candidates")
    inputs = [xgb_dir / "manifest.json", xgb_dir / "raw_0.npy", cat_dir / "manifest.json",
              cat_dir / "completion.json", cat_dir / "model.cbm"]
    inputs.extend(cat_dir / f"raw_it{end}.npy" for end in iterations)
    control = xgb_dir / "bag_hits.npy"
    if not deployment:
        inputs.append(control)
    directory = ROOT / (group + "_cat") / mode
    directory.mkdir(parents=True, exist_ok=True)
    identity = {"xgb_group": group, "cat_directory": str(cat_dir), "iterations": iterations,
                "cat_fractions": fractions, "target": target,
                "inputs": {str(path): digest(path) for path in inputs},
                "sources": {str(path): digest(path) for path in
                            (Path(__file__), Path("src/world_rerank.py"), Path("src/sim_deploy.py"))},
                "selection": "fixed checkpoint/fraction grid on reused s0; no independent holdout claim"}
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("changed blending experiment")
    manifest.write_text(json.dumps(identity, indent=2))
    results = []
    for end in iterations:
        path = cat_dir / f"raw_it{end}.npy"
        if records[end]["prediction_sha256"] != digest(path):
            raise ValueError("changed CatBoost predictions")
        cat = np.load(path)
        if cat.shape != base.shape or len(base) != len(frame.user):
            raise ValueError("incompatible predictions")
        for fraction in fractions:
            name = f"it{end}_cat{round(100 * fraction)}"
            raw = (1 - fraction) * base + fraction * cat
            if not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
                raise ValueError("invalid blended probabilities")
            prediction = directory / f"{name}.npy"
            np.save(prediction, raw)
            result = {"name": name, "prediction_sha256": digest(prediction)}
            if not deployment:
                result["evaluation"] = W.evaluate(directory, [frame], [raw], name, control)
            if export_csv:
                from runs.auto_submit.auto31 import build

                used = [int(path.name.split("_")[0]) for path in Path("submissions").glob("[0-9]*_*.csv")]
                filename = f"{max(used) + 1}_blend3_{group}_{name}_countfix0.8_calib0.15_edgecons1.5.csv"
                files = build(end, prediction.resolve(), names=("", filename))
                reference = Path("submissions/32_rerank_blend3d5L_it1500_countfix0.8_calib0.15_edgecons1.5.csv")
                result["files"] = [verify(path, reference) for path in files]
                result["builder_sha256"] = digest(Path("runs/auto_submit/auto31.py"))
            results.append(result)
    if any(digest(Path(path)) != checksum for path, checksum in {**identity["inputs"], **identity["sources"]}.items()):
        raise ValueError("blending dependencies changed")
    (directory / "completion.json").write_text(json.dumps({"results": results}, indent=2))
    print(json.dumps({"blend_directory": str(directory), "results": results}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="rich_temporal_preference_fashiongram")
    parser.add_argument("--cat-dir", type=Path,
                        default=Path("runs/leaderboard_push_20261114/catboost/fashion_d6_it1500_seed0/validation"))
    parser.add_argument("--iterations", nargs="+", type=int, default=[500, 1000, 1500])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.5])
    parser.add_argument("--deployment", action="store_true")
    parser.add_argument("--export", action="store_true", dest="export_csv")
    args = parser.parse_args()
    run(args.group, args.cat_dir, args.iterations, args.fractions, args.deployment, args.export_csv)
