from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import sim_deploy as S
from src.context_cache import digest
from src.core_prior import CandidateFrame, CountPrior, empirical_hidden, legacy_edge
from src.data import N_ITEMS, data_dir, split
from src.world_rerank import OUT as MODELS

OUT = Path("runs/leaderboard_push_20261114/calibration")


def evaluate(groups: list[str]) -> None:
    train, _ = B.split0()
    counts = np.bincount(train.item_id, minlength=N_ITEMS)
    inner_train, inner_holdout = split(train, "random", 0.2, 0)
    source = empirical_hidden(np.bincount(inner_train.item_id, minlength=N_ITEMS),
                              np.bincount(inner_holdout.item_id, minlength=N_ITEMS))
    prior = CountPrior.fit(counts, 0.64, core=15)
    target = prior.hidden_mass(counts.astype(float), 2)
    edge = legacy_edge(counts, target, (*source, 0.8))
    users, items, labels = (S.arr("s0", part) for part in ("user", "item", "label"))
    ev = S.outer_eval()
    if not np.array_equal(np.isin(S.keys_of(users, items), ev["va_keys"]), labels):
        raise ValueError("labels differ from actual holdout")
    frame = CandidateFrame(users, items)
    OUT.mkdir(parents=True, exist_ok=True)
    results, hashes, reference = {}, {}, {}
    for group in groups:
        path = MODELS / f"root_fixed_{group}" / "validation" / "raw_0.npy"
        raw = np.load(path)
        if raw.shape != labels.shape or not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError("invalid model probabilities")
        hashes[str(path)] = digest(path)
        calibrated = frame.calibrate(raw, (0.25 * counts, 0.15))
        recipes = {"uncalibrated": raw, "cal015": calibrated, "cal015_edge15": calibrated * edge[items]}
        result = {}
        for name, scores in recipes.items():
            hits = labels[frame.top20(scores)].sum(1)
            np.save(OUT / f"{group}_{name}_hits.npy", hits)
            if group == groups[0]:
                reference[name] = hits
            result[name] = B.compare(hits, reference[name], ev["den"])
        baseline = labels[frame.top20(calibrated)].sum(1)
        result["within_model"] = {name: B.compare(np.load(OUT / f"{group}_{name}_hits.npy"), baseline, ev["den"])
                                  for name in recipes}
        results[group] = result
        print(json.dumps({"calibration_check": group, "results": result}), flush=True)
    inputs = [Path(__file__), Path("src/core_prior.py"), Path("src/data.py"), Path("src/sim_deploy.py"),
              Path("src/boost_cv.py"), Path("src/context_cache.py"), data_dir() / "train.csv",
              *(S.fpath("s0") / f"{part}.npy" for part in ("user", "item", "label"))]
    record = {"groups": groups, "reference": groups[0], "results": results,
              "inputs": {**hashes, **{str(path): digest(path) for path in inputs}},
              "denominator": int(ev["den"].sum()), "prior_retention": 0.64, "core_assumption": 15,
              "source_empirical_split": "split outer observed T with seed0; no outer labels in prior or edge",
              "scope": "three fixed transforms on reused s0, adapted legacy edge at thinning depth2; raw XGB components only"}
    (OUT / "result.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", default=["rich_temporal", "rich_temporal_preference"])
    args = parser.parse_args()
    evaluate(args.groups)
