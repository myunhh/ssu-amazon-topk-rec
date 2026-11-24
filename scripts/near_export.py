"""Near-miss submission files and a dev miss analysis (plan/near-exports-miss.md).

The near-miss blends missed the +62 dev gate but sit close to the current best; the user asked for files anyway to use
the five daily submissions. Their dev numbers are read from dse_results/list_weights/dev.json. Nothing is uploaded.

  export   on the final case: N1-N3 Top20 CSVs into runs/dse_rerank as near_<name>_main.csv, validated, never overwriting
  miss     on the dev case: where true items sit under the current fixed blend, overall and by segment
The `in-*` commands are the same steps inside the case (cwd and import root = the case).
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

import cf_cases as C
import dse_rerank as D
import list_mlp as L
import numpy as np
import pandas as pd
import stack_blend as S
from t6_features import NEAR as NEAR_NAMES

OUT = C.REPO / "dse_results" / "miss"
RESULTS = C.REPO / "dse_results"
# name -> (weights on xgb, cat, mlp_old, mlp_list, or "v1" for the stacker; source of its dev numbers)
NEAR = {
    "listw_best": ((.05, .30, 0., .65), "list_weights"),
    "listw_balanced": ((.25, .35, 0., .40), "list_weights"),
    "list_cnew": ((.25, .25, 0., .50), "list_weights"),
    "list_cmix": ((.25, .25, .25, .25), "list"),
    "stack_v1": ("v1", "stack"),
}
BANDS = ("1-20", "21-50", "51-100", "101+", "absent")
SOURCES = ("candidate_from_order", "candidate_from_noid", "candidate_from_mi4", "candidate_new")


def dev_numbers(name: str) -> dict:
    """Dev hits of one near-miss blend, read from the run that measured it."""
    blend, source = NEAR[name]
    path = RESULTS / source / "dev.json"
    record = json.loads(path.read_text())
    if source == "list_weights":
        points = np.asarray(record["grid_points"])
        index = int(np.flatnonzero(np.abs(points - np.asarray(blend)[[0, 1, 3]]).sum(axis=1) < 1e-9)[0])
        hits = int(record["grid_list"]["hits"][index])
    else:
        hits = int(record["c_mix_hits" if source == "list" else "v1_hits"])
    fixed = int(record["fixed_hits"])
    return {"dev_hits": hits, "dev_fixed_hits": fixed, "dev_delta_hits": hits - fixed,
            "dev_source": str(path.relative_to(C.REPO))}


def export() -> None:
    from src.gpu import worlds
    from src.validate_submission import validate

    scorer = D.Scorer("final", D.frame("test", True))
    if scorer.truth is not None:
        raise ValueError("export is for the final case only")
    targets = {name: D.EXPORT / f"near_{name}_main.csv" for name in NEAR}
    existing = [str(target) for target in targets.values() if target.exists()]
    if existing:
        raise ValueError(f"refusing to replace {existing}")
    parts = L.parts_of(scorer)
    best = pd.read_csv(D.EXPORT / "t6_near6_mlp10_main.csv", dtype={"item_id": str}).set_index("user_id").item_id
    for name, (blend, _) in NEAR.items():
        raw = S.stack_score(S.Case("final"), "v1")[0] if blend == "v1" else np.asarray(blend) @ parts
        target = targets[name]
        target.write_bytes(scorer.csv(raw))
        errors = validate(str(target))
        if errors:
            target.unlink()
            raise ValueError(f"{name} export refused: {errors}")
        mine = pd.read_csv(target, dtype={"item_id": str}).set_index("user_id").item_id
        overlap = float(np.mean([len(set(a.split()) & set(b.split())) for a, b in zip(mine, best.reindex(mine.index))]))
        numbers = dev_numbers(name)
        C.record(D.EXPORT / f"near_{name}_export.json", {
            "case": "final", "file": str(target.relative_to(C.REPO)), "csv_sha256": worlds.digest(target),
            "blend": blend if blend == "v1" else {"xgb": blend[0], "cat": blend[1], "mlp_old": blend[2], "mlp_list": blend[3]},
            "gamma": D.GAMMA, **numbers, "gate": "failed (+62 not met)", "validator_errors": errors,
            "mean_overlap_with_t6_near6_mlp10": overlap, "uploaded": False, "public_score": None})
        print(json.dumps({"exported": str(target), "overlap": overlap, **numbers}), flush=True)


def table(band: np.ndarray, bucket: np.ndarray, labels: list[str]) -> dict:
    return {label: {name: int(((bucket == b) & (band == k)).sum()) for k, name in enumerate(BANDS)}
            for b, label in enumerate(labels)}


def miss() -> None:
    from src import rerank as R
    from src.data import N_ITEMS, N_USERS, load_train

    test = D.frame("test", True)
    scorer = D.Scorer("dev", test)
    fixed = (.25 * np.mean([np.load(D.SCORES / f"t6_seed{seed}.npy") for seed in D.SEEDS], axis=0)
             + .25 * np.load(D.SCORES / "t6_cat.npy")
             + .5 * np.mean([np.load(D.SCORES / f"{name}.npy") for name in S.MLPS], axis=0)).astype(np.float64)
    score = R.calibrate(fixed, scorer.item, scorer.expected, D.GAMMA)
    ordered = np.lexsort((scorer.item, -score, scorer.user))
    rank = np.empty(len(score), np.int64)
    rank[ordered] = np.arange(len(score)) - scorer.start[scorer.user[ordered]]
    frame_keys = scorer.user * 10**6 + scorer.item
    if np.any(np.diff(frame_keys) <= 0):
        raise ValueError("frame rows must be sorted by user and item")
    truth = pd.read_csv(C.ROOT / "evaluation" / "dev.csv")
    user, item = truth.user_id.to_numpy(np.int64), truth.item_id.to_numpy(np.int64)
    position = np.minimum(np.searchsorted(frame_keys, user * 10**6 + item), len(frame_keys) - 1)
    present = frame_keys[position] == user * 10**6 + item
    truth_rank = np.where(present, rank[position], -1)
    band = np.where(~present, 4, np.digitize(truth_rank, [20, 50, 100]))

    observed = load_train()
    user_pct = pd.Series(np.bincount(observed.user_id, minlength=N_USERS)).rank(pct=True).to_numpy()
    item_count = np.bincount(observed.item_id, minlength=N_ITEMS)
    rows = position[present]
    values = test.values(rows, None, False)
    near = np.maximum(values[:, test.names.index(NEAR_NAMES[0])], values[:, test.names.index(NEAR_NAMES[1])])
    candidate_band = band[present]
    sources = {name: table(candidate_band, (values[:, test.names.index(name)] > 0).astype(int), ["no", "yes"])
               for name in SOURCES}
    result = {
        "case": "dev", "truth_rows": len(truth), "fixed_blend_hits": int(scorer.hits(fixed).sum()),
        "total": {name: int((band == k).sum()) for k, name in enumerate(BANDS)},
        "by_user_history_quartile": table(band, np.digitize(user_pct[user], [.25, .5, .75]), ["q1", "q2", "q3", "q4"]),
        "by_item_observed_count": table(band, np.digitize(item_count[item], [1, 5, 20, 100]),
                                        ["0", "1-4", "5-19", "20-99", "100+"]),
        "by_candidate_source": sources,
        "by_nearest_holder_inverse_distance": table(candidate_band, np.digitize(near, [1e-12, .1, .5]),
                                                    ["0", "(0,0.1]", "(0.1,0.5]", "(0.5,1]"]),
        "definitions": {"rank": "fixed blend .25/.25/.5 on xgb, cat, mlp_old, gamma 0.15, ties by item id",
                        "bands": BANDS, "nearest_holder": f"max({NEAR_NAMES[0]}, {NEAR_NAMES[1]})"},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    C.record(OUT / "dev.json", result)
    print(json.dumps({k: result[k] for k in ("truth_rows", "fixed_blend_hits", "total")}), flush=True)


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
    parser.add_argument("command", choices=["export", "miss", "in-export", "in-miss"])
    parser.add_argument("--case", choices=["dev", "final"], default="dev")
    args = parser.parse_args()
    if args.command == "in-export":
        export()
    elif args.command == "in-miss":
        miss()
    else:
        drive(args.command, {"export": "final", "miss": "dev"}[args.command])


if __name__ == "__main__":
    main()
