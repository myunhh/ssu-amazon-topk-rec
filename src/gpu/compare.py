"""Mac: paired s0 comparison of a reranker run against a control run (default: the 101-feature main model of submission 40/41).

    python -m src.gpu.compare --label e1 --variant e1_50
    python -m src.gpu.compare --label e2 --variant e2_50 --control e1 --control-variant e1_50

Reads the per-user hit vectors written by src.push_virtual (seed0..2, bag) and, with --variant, the 50:50 CatBoost
mixture written by src.push_blend_variant.  Gates (fixed before any GPU result existed): bag >= +40 hits, every
matched seed >= -10, both user parities >= 0, mixture >= +30 (9,031 hits against the default control).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import push_model_blend as M
from src import sim_deploy as S
from src import world_rerank as W

BASE_GROUP = "rich_temporal_preference"
CONTROL = "joint97_noid"
CONTROL_VARIANT = "cat101_50"
MIXTURE = "it1000_cat50_hits.npy"
GATES = {"bag_hits": 40, "seed_hits": -10, "parity": 0.0, "mixture_hits": 30}


def xgb_dir(label: str) -> Path:
    return W.OUT / f"root_fixed_{BASE_GROUP}_{label}_virtual" / "validation"


def mixture_dir(variant: str, label: str) -> Path:
    return M.ROOT / variant / f"{BASE_GROUP}_{label}_virtual_cat" / "validation"


def run(label: str, variant: str | None, control: str, control_variant: str) -> dict:
    den = S.outer_eval()["den"]
    rows = {name: B.compare(np.load(xgb_dir(label) / f"{name}_hits.npy"), np.load(xgb_dir(control) / f"{name}_hits.npy"), den)
            for name in ("seed0", "seed1", "seed2", "bag")}
    bag = rows["bag"]
    passed = {"bag": bag["extra_hits"] >= GATES["bag_hits"],
              "seeds": all(rows[f"seed{k}"]["extra_hits"] >= GATES["seed_hits"] for k in range(3)),
              "parity": min(bag["fold0_delta"], bag["fold1_delta"]) >= GATES["parity"]}
    if variant is not None:
        rows["mixture"] = B.compare(np.load(mixture_dir(variant, label) / MIXTURE),
                                    np.load(mixture_dir(control_variant, control) / MIXTURE), den)
        passed["mixture"] = rows["mixture"]["extra_hits"] >= GATES["mixture_hits"]
    result = {"label": label, "control": control, "gates": GATES, "comparison": rows, "passed": passed,
              "promote": all(passed.values()) and variant is not None}
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--variant")
    parser.add_argument("--control", default=CONTROL)
    parser.add_argument("--control-variant", default=CONTROL_VARIANT)
    args = parser.parse_args()
    run(args.label, args.variant, args.control, args.control_variant)
