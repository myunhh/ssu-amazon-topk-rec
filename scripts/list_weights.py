"""Why the listwise MLPs gain alone but not in the blend, and re-fitted blend weights (plan/listwise-weights.md).

Reference is the fixed blend behind runs/dse_rerank/t6_near6_mlp10_main.csv: (.25, .25, .5) on (T6 XGBoost bag3,
T6 CatBoost, mean of ten pointwise MLPs), item calibration 0.15. Gates fixed before the run: the best (xgb, cat,
mlp_list) grid point must beat it by >= 62 dev hits, then hold a block-bootstrap lower bound > 0 on the holdout
case. Only then does `export` write a submission-format CSV; nothing is uploaded.

  dev      alone hits, top-20 overlaps, hits added over the (xgb, cat) top 20, two weight grids; gate 1
  apply    on the holdout case: the chosen weights against the fixed blend; gate 2 (not_run when gate 1 failed)
  export   on the final case: Top20 CSV of the chosen weights into runs/dse_rerank, validated
The `in-*` commands are the same steps inside the case (cwd and import root = the case).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import time
from pathlib import Path

import cf_cases as C
import dse_rerank as D
import list_mlp as L
import numpy as np
import pandas as pd

OUT = C.REPO / "dse_results" / "list_weights"
GRID = np.array([(a, b, 20 - a - b) for a in range(21) for b in range(21 - a)], dtype=np.float64) / 20
FIXED = np.array([.25, .25, .5])
NAMES = ("xgb", "cat", "mlp_old", "mlp_list")


def found(scorer, top: np.ndarray) -> np.ndarray:
    """Per user and slot, whether the listed item is a true item."""
    keys = np.arange(scorer.users)[:, None] * 10**6 + top
    truth = scorer.truth
    return truth[np.minimum(np.searchsorted(truth, keys), len(truth) - 1)] == keys


def listed_in(top: np.ndarray, other: np.ndarray) -> np.ndarray:
    return (top[:, :, None] == other[:, None, :]).any(axis=2)


def grid_hits(scorer, parts: np.ndarray, member: int) -> np.ndarray:
    return np.array([int(scorer.hits(w[0] * parts[0] + w[1] * parts[1] + w[2] * parts[member]).sum()) for w in GRID])


def dev() -> None:
    started = time.time()
    scorer = D.Scorer("dev", D.frame("test", True))
    parts = L.parts_of(scorer)
    tops = {name: scorer.top(parts[i]) for i, name in enumerate(NAMES)}
    base = scorer.top(.5 * parts[0] + .5 * parts[1])
    measured = {
        "alone_hits": {name: int(found(scorer, top).sum()) for name, top in tops.items()},
        "overlap": {f"{m}~{b}": float(listed_in(tops[m], tops[b]).sum(axis=1).mean())
                    for m in ("mlp_old", "mlp_list") for b in ("xgb", "cat")},
        "xgb_cat_hits": int(found(scorer, base).sum()),
        "added_over_xgb_cat": {m: int((found(scorer, tops[m]) & ~listed_in(tops[m], base)).sum())
                               for m in ("mlp_old", "mlp_list")},
    }
    print(json.dumps(measured | {"seconds": round(time.time() - started)}), flush=True)
    old, new = grid_hits(scorer, parts, 2), grid_hits(scorer, parts, 3)
    fixed = scorer.hits(FIXED @ parts[:3])
    c_new = int(scorer.hits(FIXED @ parts[[0, 1, 3]]).sum())
    ratio = L.spread(parts[2], scorer.user)["within_user_std"] / L.spread(parts[3], scorer.user)["within_user_std"]
    scale_point = np.array([.25, .25, .5 * ratio])
    chosen = GRID[int(np.argmax(new))]
    candidate = scorer.hits(chosen @ parts[[0, 1, 3]])
    delta = candidate - fixed
    rw_list, rw_old = int(new.max()) - c_new, int(old.max()) - int(fixed.sum())
    info = measured["added_over_xgb_cat"]["mlp_list"] - measured["added_over_xgb_cat"]["mlp_old"]
    cause = "weighting" if rw_list - rw_old >= D.MARGIN_HITS else "overlap" if info < D.MARGIN_HITS else "unresolved"
    OUT.mkdir(parents=True, exist_ok=True)
    C.record(OUT / "dev.json", {
        "case": "dev", **measured, "fixed_hits": int(fixed.sum()), "stored_dse_dev_hits": 10342, "c_new_hits": c_new,
        "scale_point": {"ratio": ratio, "weights": scale_point.tolist(),
                        "hits": int(scorer.hits(scale_point @ parts[[0, 1, 3]]).sum())},
        "grid_old": {"best_weights": GRID[int(np.argmax(old))].tolist(), "best_hits": int(old.max()), "hits": old.tolist()},
        "grid_list": {"best_weights": chosen.tolist(), "best_hits": int(new.max()), "hits": new.tolist()},
        "grid_points": GRID.tolist(), "chosen": chosen.tolist(), "candidate_hits": int(candidate.sum()),
        "chosen_minus_grid_old_best": int(new.max()) - int(old.max()),
        "delta_hits": int(delta.sum()), "interval": scorer.interval(delta), "denominator": int(scorer.denominators.sum()),
        "gate1": int(delta.sum()) >= D.MARGIN_HITS, "margin_hits": D.MARGIN_HITS,
        "cause": cause, "cause_inputs": {"rw_list": rw_list, "rw_old": rw_old, "info": info},
        "seconds": round(time.time() - started)})
    summary = {k: v for k, v in json.loads((OUT / "dev.json").read_text()).items() if k != "grid_points"}
    summary["grid_old"].pop("hits"), summary["grid_list"].pop("hits")
    print(json.dumps(summary, indent=1), flush=True)


def apply(case_name: str) -> None:
    decision = json.loads((OUT / "dev.json").read_text())
    target = OUT / f"{case_name}.json"
    if not decision["gate1"]:
        C.record(target, {"case": case_name, "status": "not_run", "reason": "gate1 failed on dev"})
    else:
        scorer = D.Scorer(case_name, D.frame("test", True))
        parts = L.parts_of(scorer)
        fixed = scorer.hits(FIXED @ parts[:3])
        candidate = scorer.hits(np.asarray(decision["chosen"]) @ parts[[0, 1, 3]])
        delta = candidate - fixed
        interval = scorer.interval(delta)
        C.record(target, {"case": case_name, "status": "run", "chosen": decision["chosen"],
                          "fixed_hits": int(fixed.sum()), "candidate_hits": int(candidate.sum()),
                          "delta_hits": int(delta.sum()), "interval": interval, "gate2": interval[0] > 0,
                          "bootstrap_seed": D.BOOTSTRAP_SEED, "stored_holdout_fixed_hits": 10291,
                          "denominator": int(scorer.denominators.sum())})
    print(target.read_text(), flush=True)


def export() -> None:
    from src.gpu import worlds
    from src.validate_submission import validate

    decision = json.loads((OUT / "dev.json").read_text())
    if not (decision["gate1"] and json.loads((OUT / "holdout.json").read_text()).get("gate2")):
        raise ValueError("export requires both gates")
    scorer = D.Scorer("final", D.frame("test", True))
    if scorer.truth is not None:
        raise ValueError("export is for the final case only")
    target = D.EXPORT / "listw_main.csv"
    if target.exists():
        raise ValueError(f"refusing to replace {target}")
    target.write_bytes(scorer.csv(np.asarray(decision["chosen"]) @ L.parts_of(scorer)[[0, 1, 3]]))
    errors = validate(str(target))
    if errors:
        target.unlink()
        raise ValueError(f"export refused: {errors}")
    best = pd.read_csv(D.EXPORT / "t6_near6_mlp10_main.csv", dtype={"item_id": str}).set_index("user_id").item_id
    mine = pd.read_csv(target, dtype={"item_id": str}).set_index("user_id").item_id
    overlap = float(np.mean([len(set(a.split()) & set(b.split())) for a, b in zip(mine, best.reindex(mine.index))]))
    C.record(D.EXPORT / "listw_export.json", {
        "case": "final", "file": str(target.relative_to(C.REPO)), "csv_sha256": worlds.digest(target),
        "weights_xgb_cat_mlp_list": decision["chosen"], "gamma": D.GAMMA, "validator_errors": errors,
        "mean_overlap_with_t6_near6_mlp10": overlap, "uploaded": False, "public_score": None})
    print(json.dumps({"exported": str(target), "mean_overlap_with_t6_near6_mlp10": overlap}), flush=True)


def drive(command: str, case_name: str) -> None:
    journal = C.Journal(OUT)
    case = C.ROOT / "cases" / case_name
    with (C.ROOT / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            C.in_case(journal, case, Path(__file__).resolve(), f"in-{command}", "--case", case_name)
            journal.status("done", command=command, case=case_name)
        except Exception as error:
            journal.status("failed", command=command, error=repr(error))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["dev", "apply", "export", "in-dev", "in-apply", "in-export"])
    parser.add_argument("--case", choices=["dev", "holdout", "final"], default="dev")
    args = parser.parse_args()
    steps = {"in-dev": dev, "in-export": export, "in-apply": lambda: apply(args.case)}
    if args.command in steps:
        steps[args.command]()
    else:
        drive(args.command, {"dev": "dev", "export": "final"}.get(args.command, args.case))


if __name__ == "__main__":
    main()
