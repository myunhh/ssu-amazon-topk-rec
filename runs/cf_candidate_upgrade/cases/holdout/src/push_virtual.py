from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import xgboost as xgb

from src import boost_cv as B
from src import sim_deploy as S
from src import world_rerank as W
from src.context_cache import digest
from src.context_training import Progress
from src.data import data_dir, load_train
from src.push_runner import prepare


class Frame:
    def __init__(self, world: str, base_group: str, roots: list[Path]):
        self.base = W.Frame(world, False, base_group)
        self.world, self.novel = world, False
        self.directory, self.X = self.base.directory, self.base.X
        self.user, self.item, self.label = self.base.user, self.base.item, self.base.label
        self.names = S.FEATS + W.EXTRAS[base_group][1]
        self.paths = [self.directory / f"{part}.npy" for part in ("X", "user", "item")]
        if self.label is not None:
            self.paths.append(self.directory / "label.npy")
        base_extra = W.extra_path(base_group, world)
        if base_extra is not None:
            self.paths.append(base_extra)
        self.arrays = []
        for root in roots:
            directory = root / world
            path, manifest = directory / "X.npy", directory / "manifest.json"
            saved = json.loads(manifest.read_text())
            if saved["sha256"] != digest(path):
                raise ValueError("changed feature array")
            inputs = saved["identity"]["inputs"]
            for part in ("user", "item"):
                source = self.directory / f"{part}.npy"
                if inputs.get(str(source)) != digest(source):
                    raise ValueError("feature candidate alignment not bound")
            for source, checksum in inputs.items():
                if digest(Path(source)) != checksum:
                    raise ValueError(f"changed upstream feature dependency: {source}")
            values = np.load(path, mmap_mode="r")
            if values.shape != (len(self.user), len(saved["names"])):
                raise ValueError("incorrect feature dimensions")
            self.arrays.append(values)
            self.names = self.names + saved["names"]
            self.paths.extend([path, manifest, *(Path(source) for source in inputs)])
            for receipt_name in ("semantic_method.json", "domain_method.json", "variant_method.json"):
                receipt = directory / receipt_name
                if receipt.exists():
                    method = next((candidate for candidate in
                                   (root / "method.json", root.parent / "method.json") if candidate.exists()), None)
                    if method is None:
                        raise ValueError("missing external method identity")
                    record = json.loads(receipt.read_text())
                    if record["method_sha256"] != digest(method) or record["feature_manifest_sha256"] != digest(manifest):
                        raise ValueError("changed external feature method receipt")
                    self.paths.extend([receipt, method])
        if len(self.names) != len(set(self.names)):
            raise ValueError("duplicate feature names")

    def values(self, rows, metadata, count_fix: bool) -> np.ndarray:
        return np.concatenate([self.base.values(rows, metadata, count_fix),
                               *(array[rows] for array in self.arrays)], axis=1)


def run(base_group: str, roots: list[Path], label: str, seeds: list[int], deployment: bool) -> None:
    if not label.isidentifier() or not roots or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("unique seeds, nonempty roots and an identifier label required")
    worlds, target = (("s0", "s1", "s2"), "test") if deployment else (("g1", "g2", "g3"), "s0")
    prepare(base_group, (*worlds, target))
    frames = [Frame(world, base_group, roots) for world in worlds]
    test = Frame(target, base_group, roots)
    if any(frame.names != test.names for frame in frames):
        raise ValueError("inconsistent world feature names")
    group = base_group + "_" + label + "_virtual"
    directory = W.OUT / ("root_fixed_" + group) / ("deployment" if deployment else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    root = load_train() if deployment else B.split0()[0]
    metadata = W.root_metadata(root)
    metadata_path = directory / "root_metadata.npy"
    if metadata_path.exists() and not np.array_equal(metadata, np.load(metadata_path), equal_nan=True):
        raise ValueError("changed root metadata")
    np.save(metadata_path, metadata)
    paths = sorted({path for frame in [*frames, test] for path in frame.paths})
    paths.extend([metadata_path, data_dir() / "train.csv"])
    sources = [Path(__file__), Path("src/world_rerank.py"), Path("src/push_runner.py"),
               Path("src/context_sampling.py"), Path("src/context_training.py"), Path("src/sim_deploy.py"),
               Path("src/boost_cv.py"), Path("src/rerank.py"), Path("src/data.py")]
    parameters = {**S.XGB_PARAMS, "eta": 0.02}
    identity = {"group": group, "base_group": base_group, "extra_roots": [str(path) for path in roots],
                "storage": "virtual concatenation per sampled/predicted batch", "expanded": False,
                "metadata_mode": "root", "worlds": list(worlds), "target": target, "features": test.names,
                "rounds": 1500, "parameters": parameters, "xgboost": xgb.__version__,
                "root_observed_rows": len(root), "count_factor": 0.8,
                "root_metadata_sha256": digest(metadata_path),
                "inputs": {str(path): digest(path) for path in paths},
                "sources": {str(path): digest(path) for path in sources}}
    manifest = directory / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("changed virtual feature experiment")
    manifest.write_text(json.dumps(identity, indent=2))
    control_dir = W.OUT / "root_fixed_rich_temporal_preference_fashiongram" / "validation"
    for seed in seeds:
        model_path, prediction = directory / f"seed{seed}.ubj", directory / f"seed{seed}_0.npy"
        receipt = directory / f"seed{seed}.json"
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["model_sha256"] != digest(model_path) or saved["prediction_sha256"] != [digest(prediction)]:
                raise ValueError("changed completed virtual model")
        else:
            iterator = W.Iterator(frames, metadata, seed, test.names)
            dtrain = xgb.QuantileDMatrix(iterator, max_bin=255, nthread=8)
            model = xgb.train({**parameters, "seed": seed}, dtrain, 1500,
                              callbacks=[Progress(group, seed)])
            model.save_model(model_path)
            sampling = iterator.stats
            del dtrain, iterator
            gc.collect()
            raw = np.empty(len(test.user), np.float32)
            for start in range(0, len(raw), 250000):
                sl = slice(start, min(start + 250000, len(raw)))
                raw[sl] = model.inplace_predict(test.values(sl, metadata, True))
            if not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
                raise ValueError("invalid virtual model probabilities")
            np.save(prediction, raw)
            receipt.write_text(json.dumps({"sampling": sampling, "model_sha256": digest(model_path),
                                            "prediction_sha256": [digest(prediction)]}, indent=2))
            del model, raw
            gc.collect()
        if not deployment:
            W.evaluate(directory, [test], [np.load(prediction)], f"seed{seed}", control_dir / f"seed{seed}_hits.npy")
    mean = sum(np.load(directory / f"seed{seed}_0.npy").astype(np.float64) for seed in seeds) / len(seeds)
    np.save(directory / "raw_0.npy", mean)
    if not deployment and len(seeds) > 1:
        W.evaluate(directory, [test], [mean], "bag", control_dir / "bag_hits.npy")
    if any(digest(Path(path)) != checksum for path, checksum in {**identity["inputs"], **identity["sources"]}.items()):
        raise ValueError("virtual training inputs changed")
    (directory / "completion.json").write_text(json.dumps({"seeds": seeds,
                                                           "prediction_sha256": digest(directory / "raw_0.npy")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-group", default="rich_temporal_preference")
    parser.add_argument("--roots", nargs="+", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    run(args.base_group, args.roots, args.label, args.seeds, args.deployment)
