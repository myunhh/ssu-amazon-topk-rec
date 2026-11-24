from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from runs.auto_submit.auto31 import build
from src import rerank as R
from src.context_cache import digest
from src.context_export import verify
from src.data import load_train
from src.world_rerank import OUT


def export(group: str, mix: float) -> list[Path]:
    if not 0 < mix <= 1:
        raise ValueError("mixture must be in (0,1]")
    directory = OUT / f"root_fixed_{group}" / "deployment"
    specification = json.loads((directory / "manifest.json").read_text())
    if specification["target"] != "test" or specification["worlds"] != ["s0", "s1", "s2"]:
        raise ValueError("deployment model required")
    if specification["expanded"] or specification["metadata_mode"] != "root":
        raise ValueError("fixed-candidate root-metadata model required")
    for collection in ("inputs", "sources"):
        for path, checksum in specification[collection].items():
            if digest(Path(path)) != checksum:
                raise ValueError(f"changed deployment input: {path}")
    metadata = np.load(directory / "root_metadata.npy")
    stats = R.item_stats(load_train())
    for index, name in enumerate(("meta_avg_rating", "meta_log_nrating")):
        if not np.array_equal(metadata[:, index], stats[name], equal_nan=True):
            raise ValueError("deployment metadata differs from supplied metadata")
    accumulated = None
    for seed in range(3):
        saved = json.loads((directory / f"seed{seed}.json").read_text())
        if saved["model_sha256"] != digest(directory / f"seed{seed}.ubj"):
            raise ValueError("changed model")
        path = directory / f"seed{seed}_0.npy"
        if saved["prediction_sha256"] != [digest(path)]:
            raise ValueError("changed predictions")
        raw = np.load(path).astype(np.float64)
        accumulated = raw if accumulated is None else accumulated + raw
    averaged = accumulated / 3
    raw_path = directory / "raw_0.npy"
    if not np.array_equal(averaged, np.load(raw_path)) or not np.isfinite(averaged).all():
        raise ValueError("invalid three-seed mean")
    source = raw_path
    old_path = Path("runs/rr_v2/test_raw_count0.8_d5L.npy")
    if mix < 1:
        old = np.load(old_path)
        if old.shape != averaged.shape or not np.isfinite(old).all():
            raise ValueError("invalid old component")
        source = directory / f"mix{round(mix * 100)}.npy"
        np.save(source, mix * averaged + (1 - mix) * old)
    used = [int(path.name.split("_")[0]) for path in Path("submissions").glob("[0-9]*_*.csv")]
    number = max(used) + 1
    suffix = f"push_{group}_mix{round(mix * 100)}_bag3_countfix0.8_calib0.15_edgecons1.5.csv"
    paths = build(1500, source.resolve(), names=(f"{number}_{suffix}", f"{number + 1}_blend3_{suffix}"))
    reference = Path("submissions/32_rerank_blend3d5L_it1500_countfix0.8_calib0.15_edgecons1.5.csv")
    report = {"training_manifest": str(directory / "manifest.json"), "mix": mix,
              "prediction_sha256": digest(raw_path), "used_scores_sha256": digest(source),
              "old_component_sha256": digest(old_path) if mix < 1 else None,
              "builder_sha256": digest(Path("runs/auto_submit/auto31.py")),
              "export_source_sha256": digest(Path(__file__)), "files": [verify(path, reference) for path in paths]}
    (directory / f"submission_mix{round(mix * 100)}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group")
    parser.add_argument("--mix", type=float, default=1.0)
    args = parser.parse_args()
    export(args.group, args.mix)
