from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import rerank as R
from src import sim_deploy as S
from src.context_cache import digest
from src.core_prior import CandidateFrame
from src.data import data_dir


def run(prediction: Path, control: Path, output: Path) -> None:
    frame_path = S.fpath("s0")
    paths = [prediction, control, data_dir() / "train.csv", Path(__file__),
             Path("src/rerank.py"), Path("src/boost_cv.py"), Path("src/sim_deploy.py"),
             Path("src/core_prior.py"), Path("src/data.py"),
             *(frame_path / f"{name}.npy" for name in ("user", "item", "label"))]
    identity = {str(path): digest(path) for path in paths}
    user, item, label = (np.load(frame_path / f"{name}.npy", mmap_mode="r") for name in ("user", "item", "label"))
    raw, base = np.load(prediction), np.load(control)
    if raw.shape != label.shape or not np.isfinite(raw).all():
        raise ValueError("invalid main probabilities")
    ev = S.outer_eval()
    if not np.array_equal(np.isin(S.keys_of(user, item), ev["va_keys"]), label):
        raise ValueError("incorrect validation labels")
    frame = CandidateFrame(user, item)
    measured = label[frame.top20(R.calibrate(raw, item, ev["expected"], 0.15))].sum(1)
    if not np.array_equal(measured, base):
        raise ValueError("gamma.15 does not reproduce control")
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for gamma in (0.0, 0.1, 0.15, 0.2, 0.3, 0.5):
        hits = label[frame.top20(R.calibrate(raw, item, ev["expected"], gamma))].sum(1)
        path = output / f"gamma{round(gamma * 100):03d}_hits.npy"
        np.save(path, hits)
        results.append({"gamma": gamma, "hits_sha256": digest(path),
                        "comparison": B.compare(hits, base, ev["den"])})
    if any(digest(Path(path)) != checksum for path, checksum in identity.items()):
        raise ValueError("probe inputs changed")
    report = {"inputs": identity, "control_hits": int(base.sum()), "denominator": int(ev["den"].sum()),
              "scope": "six fixed calibration exponents on reused s0 main component; no full legacy blend, independent holdout or Public measurement",
              "results": results}
    (output / "result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "inputs"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", type=Path, default=Path("runs/leaderboard_push_20261114/model_blends/rich_temporal_preference_gram_cross_launch_mi4_virtual_cat/validation/it1000_cat25.npy"))
    parser.add_argument("--control", type=Path, default=Path("runs/leaderboard_push_20261114/model_blends/rich_temporal_preference_gram_cross_launch_mi4_virtual_cat/validation/it1000_cat25_hits.npy"))
    parser.add_argument("--output", type=Path, default=Path("runs/leaderboard_push_20261114/gamma_joint97_cat"))
    args = parser.parse_args()
    run(args.prediction, args.control, args.output)
