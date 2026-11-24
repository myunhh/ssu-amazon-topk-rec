"""Item-calibration variants on the current best blend (plan/post-calibration.md).

The blend stays at the best recipe, (.20, .20, .30, .30) on (T6 XGBoost bag3, T6 CatBoost, ten pointwise MLPs, ten
listwise MLPs); only the item-calibration step before the per-user Top20 changes. Nothing is uploaded.

  dev      the base and V1-V9 on the dev case; the five variants with the most dev hits are chosen for export
  export   the chosen variants on the final case into runs/dse_rerank as pc_<name>_main.csv, validated, never overwriting
The `in-*` commands are the same steps inside the case (cwd and import root = the case).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import cf_cases as C
import dse_rerank as D
import lb_probe as LB
import list_mlp as L
import numpy as np
import pandas as pd

OUT = C.REPO / "dse_results" / "postcal"
WEIGHTS = (.20, .20, .30, .30)
REFERENCE = "lb_g10_mlp60_main.csv"
BASE_GAMMA = .10
# name -> (form, gamma, target exponent); "row" and "ipf" first scale each user's row to 0.25 x observed reviews
VARIANTS = {
    "tgt12": ("base", .10, 1.2), "tgt15": ("base", .10, 1.5), "tgt20": ("base", .10, 2.),
    "row10": ("row", .10, 1.), "row20": ("row", .20, 1.), "row30": ("row", .30, 1.),
    "ipf10": ("ipf", .10, 1.), "ipf30": ("ipf", .30, 1.),
    "tgt30": ("base", .10, 3.),
}
IPF_ROUNDS = 5


def column_step(x: np.ndarray, item: np.ndarray, target: np.ndarray, present: np.ndarray, gamma: float) -> np.ndarray:
    """`rerank.calibrate`'s item factor (s * target / column sum) ** gamma, with s = total score / total target."""
    column = np.bincount(item, weights=x, minlength=len(target))
    scale = column.sum() / target[present].sum()
    return x * ((scale * target / np.maximum(column, 1e-9)) ** gamma)[item]


def transformed(scorer, raw: np.ndarray, observed: np.ndarray, variant: tuple[str, float, float]) -> np.ndarray:
    form, gamma, power = variant
    target = scorer.expected ** power
    present = np.unique(scorer.item)
    x = raw.astype(np.float64)
    if form == "base":
        return column_step(x, scorer.item, target, present, gamma)
    row_target = .25 * observed
    for _ in range(1 if form == "row" else IPF_ROUNDS):
        row = np.bincount(scorer.user, weights=x, minlength=len(observed))
        x = x * (row_target / np.maximum(row, 1e-12))[scorer.user]
        x = column_step(x, scorer.item, target, present, gamma)
    return x


def blend(scorer) -> tuple[np.ndarray, np.ndarray]:
    from src.data import N_USERS, load_train

    raw = np.asarray(WEIGHTS) @ L.parts_of(scorer)
    return raw, np.bincount(load_train().user_id, minlength=N_USERS).astype(np.float64)


def dev() -> None:
    scorer = D.Scorer("dev", D.frame("test", True))
    raw, observed = blend(scorer)
    base = int(scorer.hits(raw, BASE_GAMMA).sum())
    column_step_check = int(scorer.hits(transformed(scorer, raw, observed, ("base", BASE_GAMMA, 1.)), 0).sum())
    print(json.dumps({"base_hits": base, "column_step_check": column_step_check}), flush=True)
    results = {}
    for name, variant in VARIANTS.items():
        hits = int(scorer.hits(transformed(scorer, raw, observed, variant), 0).sum())
        results[name] = {"form": variant[0], "gamma": variant[1], "target_power": variant[2], "hits": hits,
                         "minus_base": hits - base}
        print(json.dumps({name: results[name]}), flush=True)
    chosen = sorted(results, key=lambda name: -results[name]["hits"])[:5]
    OUT.mkdir(parents=True, exist_ok=True)
    C.record(OUT / "dev.json", {"case": "dev", "weights": WEIGHTS, "base_gamma": BASE_GAMMA, "base_hits": base,
                                "column_step_check": column_step_check, "round2_reference_dev_hits": 10339,
                                "variants": results, "chosen": chosen,
                                "ipf_rounds": IPF_ROUNDS, "denominator": int(scorer.denominators.sum())})
    print((OUT / "dev.json").read_text(), flush=True)
    if base != 10339 or column_step_check != base:
        raise ValueError(f"AT-01 failed: base_hits {base}, column_step_check {column_step_check}, expected 10339")


def export() -> None:
    from src.data import load_test_users
    from src.gpu import worlds
    from src.validate_submission import validate

    decision = json.loads((OUT / "dev.json").read_text())
    scorer = D.Scorer("final", D.frame("test", True))
    if scorer.truth is not None:
        raise ValueError("export is for the final case only")
    targets = {name: D.EXPORT / f"pc_{name}_main.csv" for name in decision["chosen"]}
    existing = [str(target) for target in targets.values() if target.exists()]
    if existing:
        raise ValueError(f"refusing to replace {existing}")
    raw, observed = blend(scorer)
    cohort = load_test_users()
    base_sha = hashlib.sha256(LB.csv_bytes(scorer, raw, BASE_GAMMA, cohort)).hexdigest()
    reference_sha = hashlib.sha256((D.EXPORT / REFERENCE).read_bytes()).hexdigest()
    C.record(OUT / "base_check.json", {"recomputed_base_sha256": base_sha, "reference": REFERENCE,
                                       "reference_sha256": reference_sha, "identical": base_sha == reference_sha})
    reference = pd.read_csv(D.EXPORT / REFERENCE, dtype={"item_id": str}).set_index("user_id").item_id
    for name, target in targets.items():
        variant = VARIANTS[name]
        target.write_bytes(LB.csv_bytes(scorer, transformed(scorer, raw, observed, variant), 0., cohort))
        errors = validate(str(target))
        if errors:
            target.unlink()
            raise ValueError(f"{name} export refused: {errors}")
        mine = pd.read_csv(target, dtype={"item_id": str}).set_index("user_id").item_id
        overlap = float(np.mean([len(set(a.split()) & set(b.split()))
                                 for a, b in zip(mine, reference.reindex(mine.index))]))
        dev_result = decision["variants"][name]
        C.record(D.EXPORT / f"pc_{name}_export.json", {
            "case": "final", "file": str(target.relative_to(C.REPO)), "csv_sha256": worlds.digest(target),
            "weights": WEIGHTS, "variant": {"form": variant[0], "gamma": variant[1], "target_power": variant[2]},
            "dev_hits": dev_result["hits"], "dev_base_hits": decision["base_hits"],
            "dev_minus_base": dev_result["minus_base"], "gate": "none (near-miss rule)",
            "reference": f"runs/dse_rerank/{REFERENCE} (Public 0.08956)", "validator_errors": errors,
            "mean_overlap_with_reference": overlap, "uploaded": False, "public_score": None})
        print(json.dumps({"exported": str(target), "dev_minus_base": dev_result["minus_base"], "overlap": overlap}),
              flush=True)


def drive(command: str) -> None:
    journal = C.Journal(OUT)
    case_name = {"dev": "dev", "export": "final"}[command]
    case = C.ROOT / "cases" / case_name
    with (C.ROOT / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            C.in_case(journal, case, Path(__file__).resolve(), f"in-{command}")
            journal.status("done", command=command, case=case_name)
        except Exception as error:
            journal.status("failed", command=command, error=repr(error))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["dev", "export", "in-dev", "in-export"])
    args = parser.parse_args()
    {"in-dev": dev, "in-export": export}.get(args.command, lambda: drive(args.command))()


if __name__ == "__main__":
    main()
