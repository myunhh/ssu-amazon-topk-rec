from __future__ import annotations

import argparse
import json
from pathlib import Path

from src import push_model_blend as M
from src import sim_deploy as S
from src.context_cache import digest
from src.context_export import verify
from src.data import data_dir


def release(group: str, cat_dir: Path, iterations: int, fraction: float) -> None:
    directory = M.ROOT / (group + "_cat") / "deployment"
    directory.mkdir(parents=True, exist_ok=True)
    label = f"it{iterations}_cat{round(fraction * 100)}"
    selected = M.ROOT / (group + "_cat") / "validation" / f"{label}_evaluation.json"
    if not selected.exists():
        raise ValueError("selected validation recipe must exist before release")
    paths = [Path(__file__), Path(M.__file__), Path("runs/auto_submit/auto31.py"),
             Path("src/context_export.py"), Path("src/validate_submission.py"),
             Path("src/rerank.py"), Path("src/boost_cv.py"), Path("src/data.py"), Path("src/sim_deploy.py"),
             S.SIM / "test_raw_count0.8_aug123.npy", S.SIM / "test_raw_count0.8_aug12_rt.npy",
             S.fpath("test") / "user.npy", S.fpath("test") / "item.npy",
             data_dir() / "train.csv", data_dir() / "test.csv", selected]
    identity = {"group": group, "cat_directory": str(cat_dir), "iterations": iterations, "cat_fraction": fraction,
                "final_recipe": "equal within-user rank blend with legacy aug123 and aug12_rt; map to mixed main probability distribution; gamma.15; edge1.5",
                "inputs": {str(path): digest(path) for path in paths},
                "scope": "local selection measures the new main component, not the complete legacy blend"}
    lock, receipt = directory / "release_identity.json", directory / "release_completion.json"
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise ValueError("release dependencies changed")
    lock.write_text(json.dumps(identity, indent=2))
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        for file in saved["files"]:
            if digest(Path(file["path"])) != file["sha256"]:
                raise ValueError("released submission bytes changed")
        print(json.dumps(saved), flush=True)
        return
    M.run(group, cat_dir, [iterations], [fraction], True, True)
    completed = json.loads((directory / "completion.json").read_text())
    if len(completed["results"]) != 1 or completed["results"][0]["name"] != label:
        raise ValueError("wrong released mixture")
    files = completed["results"][0]["files"]
    if len(files) != 1:
        raise ValueError("one submission artifact required")
    if any(digest(Path(path)) != checksum for path, checksum in identity["inputs"].items()):
        raise ValueError("release inputs changed during export")
    reference = Path("submissions/37_blend3_push_rich_temporal_mix100_bag3_countfix0.8_calib0.15_edgecons1.5.csv")
    report = {"identity_sha256": digest(lock), "model_blend_completion_sha256": digest(directory / "completion.json"),
              "selected_component_validation": json.loads(selected.read_text()),
              "files": [verify(Path(file["path"]), reference) for file in files],
              "submitted": False}
    receipt.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="rich_temporal_preference_fashiongram")
    parser.add_argument("--cat-dir", type=Path,
                        default=Path("runs/leaderboard_push_20261114/catboost/fashion_d6_it1000_seed0/deployment"))
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--fraction", type=float, default=0.25)
    args = parser.parse_args()
    release(args.group, args.cat_dir, args.iterations, args.fraction)
