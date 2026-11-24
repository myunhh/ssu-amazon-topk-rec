from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import rerank as R
from src import sim_deploy as S
from src.candidate_expansion import keys, membership
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, data_dir


def run(neural: Path, prediction: Path, control: Path, output: Path) -> None:
    frame = S.fpath("s0")
    paths = [neural / "top100.npy", neural / "manifest.json", neural / "semantic_method.json",
             prediction, control, data_dir() / "train.csv", Path(__file__),
             Path("src/rerank.py"), Path("src/boost_cv.py"), Path("src/sim_deploy.py"),
             Path("src/candidate_expansion.py"), Path("src/data.py"),
             *(frame / f"{part}.npy" for part in ("user", "item", "label"))]
    identity = {str(path): digest(path) for path in paths}
    saved = json.loads((neural / "manifest.json").read_text())
    if saved["top100_sha256"] != digest(neural / "top100.npy"):
        raise ValueError("changed neural ranking")
    user, item, label = (np.load(frame / f"{part}.npy", mmap_mode="r") for part in ("user", "item", "label"))
    raw = np.load(prediction)
    ev = S.outer_eval()
    calibrated = R.calibrate(raw, item, ev["expected"], 0.15)
    bounds = np.searchsorted(user, np.arange(N_USERS + 1))
    top_rows = np.empty((N_USERS, 20), np.int64)
    for uid in range(N_USERS):
        start, stop = bounds[uid:uid + 2]
        top_rows[uid] = start + np.argsort(-calibrated[start:stop], kind="stable")[:20]
    base = label[top_rows].sum(axis=1)
    if not np.array_equal(base, np.load(control)):
        raise ValueError("main model top20 differs from its measured control")
    neural_top = np.load(neural / "top100.npy")
    if neural_top.shape != (N_USERS, 100) or np.any((neural_top < 0) | (neural_top >= N_ITEMS)):
        raise ValueError("invalid neural top100")
    top_keys = keys(np.arange(N_USERS)[:, None], neural_top)
    if membership(np.sort(ev["tr_keys"]), top_keys).any():
        raise ValueError("neural ranking includes observed items")
    if np.any(np.diff(np.sort(neural_top, axis=1), axis=1) == 0):
        raise ValueError("duplicate neural recommendation")
    existing = np.sort(keys(user, item))
    outside = ~membership(existing, top_keys)
    ranks = np.where(outside, np.arange(100)[None, :], 100).min(axis=1)
    selected = neural_top[np.arange(N_USERS), np.minimum(ranks, 99)]
    selected_hit = membership(np.sort(ev["va_keys"]), keys(np.arange(N_USERS), selected))
    removed_hit = label[top_rows[:, -1]]
    results = []
    for cutoff in (1, 3, 5, 10, 20, 50, 100):
        eligible = ranks < cutoff
        hits = base.astype(np.int64) + eligible * (selected_hit.astype(np.int64) - removed_hit.astype(np.int64))
        results.append({"cutoff": cutoff, "changed_users": int(eligible.sum()),
                        "added_hits": int(selected_hit[eligible].sum()),
                        "removed_hits": int(removed_hit[eligible].sum()),
                        "comparison": B.compare(hits, base, ev["den"])})
    if any(digest(Path(path)) != checksum for path, checksum in identity.items()):
        raise ValueError("probe inputs changed")
    report = {"inputs": identity, "control_hits": int(base.sum()), "denominator": int(ev["den"].sum()),
              "method": "replace exactly the last main recommendation by the highest neural item outside the whole fixed candidate pool, only if its neural rank is within the cutoff",
              "scope": "reused-s0 screening; no fitted reranker, independent holdout, deployment or Public result",
              "results": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "inputs"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--neural", type=Path, default=Path("runs/leaderboard_push_20261114/fashion/attention_noid/features_seed0/s0"))
    parser.add_argument("--prediction", type=Path, default=Path("runs/leaderboard_push_20261114/model_blends/rich_temporal_preference_gram_cross_launch_mi4_virtual_cat/validation/it1000_cat25.npy"))
    parser.add_argument("--control", type=Path, default=Path("runs/leaderboard_push_20261114/model_blends/rich_temporal_preference_gram_cross_launch_mi4_virtual_cat/validation/it1000_cat25_hits.npy"))
    parser.add_argument("--output", type=Path, default=Path("runs/leaderboard_push_20261114/novel_probe_noid.json"))
    args = parser.parse_args()
    run(args.neural, args.prediction, args.control, args.output)
