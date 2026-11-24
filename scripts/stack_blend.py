"""Context-aware blend weights over the T6 and MLP10 reranker scores (plan/context-stack.md).

Reference is the fixed blend behind runs/dse_rerank/t6_near6_mlp10_main.csv: .25 T6 XGBoost bag3 + .25 T6 CatBoost
+ .5 mean of ten MLPs, item calibration 0.15. Gates fixed before the run: the variant with more cross-fitted dev
hits must beat the fixed blend by >= 62 hits; refitted on all dev users it must beat it on the holdout case with a
block-bootstrap lower bound > 0. Only then does `export` write a submission-format CSV; nothing is uploaded.

  scores   fit the ten MLPs of dse_results/configs/candidate.json into the case's runs/dse_scores (missing ones only)
  dev      cross-fit V1 (per-bucket weights) and V2 (LightGBM lambdarank) on dev; gate 1; persist the fitted stackers
  apply    on the holdout case: the chosen stacker against the fixed blend; gate 2 (writes not_run when gate 1 failed)
  export   on the final case: Top20 CSV of the chosen stacker into runs/dse_rerank, validated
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
import numpy as np
import pandas as pd

OUT = C.REPO / "dse_results" / "stack"
MLPS = [name for name in json.loads((D.OUT / "configs/candidate.json").read_text())[0]["terms"] if name.startswith("mlp")]
FIXED = np.array([.25, .25, .5])
GRID = np.array([(a, b, 10 - a - b) for a in range(11) for b in range(11 - a)], dtype=np.float64) / 10
SIMPLEX = np.vstack([GRID, FIXED])  # ties go to the earliest point, so the fixed point wins only outright
V1_EDGES = [.25, .5, .75]
V2_PARAMS = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [20], "num_leaves": 15, "learning_rate": .05,
             "min_data_in_leaf": 200, "num_threads": 16, "seed": 0, "deterministic": True, "force_row_wise": True,
             "verbose": -1}
V2_ROUNDS = 300
V2_FEATURES = ["xgb", "cat", "mlp", "rank_xgb", "rank_cat", "rank_mlp", "mlp_std", "n_obs_pct", "expected_pct", "calib"]


class Case:
    """Group scores, context and the Scorer of one case's rebuilt test frame."""

    def __init__(self, case: str):
        from src.data import N_USERS, load_train

        self.scorer = D.Scorer(case, D.frame("test", True))
        self.user, self.item = self.scorer.user, self.scorer.item
        mlps = np.stack([np.load(D.SCORES / f"{name}.npy") for name in MLPS]).astype(np.float64)
        self.groups = np.stack([
            np.mean([np.load(D.SCORES / f"t6_seed{seed}.npy") for seed in D.SEEDS], axis=0),
            np.load(D.SCORES / "t6_cat.npy"),
            mlps.mean(axis=0),
        ]).astype(np.float64)
        self.mlp_std = mlps.std(axis=0)
        del mlps
        # Percentile ranks keep dev/holdout (80% observed) and final (100% observed) on one scale.
        self.n_obs_pct = pd.Series(np.bincount(load_train().user_id, minlength=N_USERS)).rank(pct=True).to_numpy()
        self.expected_pct = pd.Series(self.scorer.expected).rank(pct=True).to_numpy()
        self.buckets = np.digitize(self.n_obs_pct, V1_EDGES)
        self.fixed = FIXED @ self.groups

    @property
    def users(self) -> int:
        return len(self.n_obs_pct)

    def blend(self, weights: np.ndarray) -> np.ndarray:
        """Row scores where each user's (xgb, cat, mlp) weights come from `weights[user]`."""
        return np.einsum("gr,rg->r", self.groups, weights[self.user])

    def ranks(self, score: np.ndarray) -> np.ndarray:
        ordered = np.lexsort((self.item, -score, self.user))
        rank = np.empty(len(score), np.float32)
        rank[ordered] = np.arange(len(score)) - self.scorer.start[self.user[ordered]]
        return rank

    def features(self) -> np.ndarray:
        expected = self.scorer.expected
        column = np.bincount(self.item, weights=self.fixed, minlength=len(expected))
        present = np.unique(self.item)
        scale = column.sum() / expected[present].sum()
        calib = np.log(scale * expected / np.maximum(column, 1e-9))[self.item]
        return np.column_stack([
            *self.groups, *(self.ranks(g) for g in self.groups), self.mlp_std,
            self.n_obs_pct[self.user], self.expected_pct[self.item], calib,
        ]).astype(np.float32)

    def labels(self) -> np.ndarray:
        keys = self.user * 10**6 + self.item
        truth = self.scorer.truth
        return (truth[np.minimum(np.searchsorted(truth, keys), len(truth) - 1)] == keys).astype(np.float32)


def fit_v1(per_point_hits: np.ndarray, buckets: np.ndarray, users: np.ndarray) -> np.ndarray:
    """Per bucket, the simplex point with the most hits over the `users` mask."""
    return np.stack([SIMPLEX[int(np.argmax(per_point_hits[:, users & (buckets == b)].sum(axis=1)))]
                     for b in range(len(V1_EDGES) + 1)])


def fit_v2(features: np.ndarray, labels: np.ndarray, user: np.ndarray, rows: np.ndarray):
    import lightgbm

    sizes = np.bincount(user[rows])
    data = lightgbm.Dataset(features[rows], labels[rows], group=sizes[sizes > 0], feature_name=V2_FEATURES)
    return lightgbm.train(V2_PARAMS, data, V2_ROUNDS)


def folds(case: Case) -> np.ndarray:
    """Fold 0/1 per user: alternating blocks of 128 users in first-appearance order."""
    fold = np.zeros(case.users, np.int8)
    fold[case.scorer.order] = (np.arange(len(case.scorer.order)) // 128) % 2
    return fold


def gate_row(case: Case, stack_hits: np.ndarray, fixed_hits: np.ndarray) -> dict:
    delta = stack_hits - fixed_hits
    return {"stack_hits": int(stack_hits.sum()), "fixed_hits": int(fixed_hits.sum()), "delta_hits": int(delta.sum()),
            "interval": case.scorer.interval(delta), "denominator": int(case.scorer.denominators.sum())}


def dev() -> None:
    started = time.time()
    case = Case("dev")
    fold = folds(case)
    fixed_hits = case.scorer.hits(case.fixed)
    per_point = np.stack([case.scorer.hits(point @ case.groups) for point in SIMPLEX])
    weights = np.empty((case.users, 3))
    for k in (0, 1):
        weights[fold != k] = fit_v1(per_point, case.buckets, fold == k)[case.buckets[fold != k]]
    v1_hits = case.scorer.hits(case.blend(weights))
    print(json.dumps({"fixed_hits": int(fixed_hits.sum()), "v1_cross_fitted_hits": int(v1_hits.sum()),
                      "seconds": round(time.time() - started)}), flush=True)

    features, labels = case.features(), case.labels()
    row_fold = fold[case.user]
    has_truth = (np.bincount(case.user, weights=labels, minlength=case.users) > 0)[case.user]
    v2_score = np.empty(len(labels))
    for k in (0, 1):
        held = np.flatnonzero(row_fold != k)
        model = fit_v2(features, labels, case.user, np.flatnonzero((row_fold == k) & has_truth))
        v2_score[held] = model.predict(features[held], num_threads=16)
    v2_hits = case.scorer.hits(v2_score, 0)
    print(json.dumps({"v2_cross_fitted_hits": int(v2_hits.sum()), "seconds": round(time.time() - started)}), flush=True)

    chosen = "v2" if v2_hits.sum() > v1_hits.sum() else "v1"
    row = gate_row(case, v2_hits if chosen == "v2" else v1_hits, fixed_hits)
    OUT.mkdir(parents=True, exist_ok=True)
    full_v1 = fit_v1(per_point, case.buckets, np.ones(case.users, bool))
    C.record(OUT / "v1.json", {"edges": V1_EDGES, "weights": full_v1.tolist()})
    fit_v2(features, labels, case.user, np.flatnonzero(has_truth)).save_model(str(OUT / "v2.txt"))
    C.record(OUT / "dev.json", {
        "case": "dev", "fixed_hits": row["fixed_hits"], "v1_hits": int(v1_hits.sum()), "v2_hits": int(v2_hits.sum()),
        "chosen": chosen, "delta_hits": row["delta_hits"], "interval": row["interval"], "denominator": row["denominator"],
        "gate1": row["delta_hits"] >= D.MARGIN_HITS, "margin_hits": D.MARGIN_HITS, "stored_dse_dev_hits": 10342,
        "v1_weights_all_dev": full_v1.tolist(), "bucket_edges": V1_EDGES,
        "v2_params": V2_PARAMS, "v2_rounds": V2_ROUNDS, "seconds": round(time.time() - started)})
    print((OUT / "dev.json").read_text(), flush=True)


def stack_score(case: Case, chosen: str) -> tuple[np.ndarray, float]:
    """The dev-fitted stacker's row scores on `case` and the calibration strength they are ranked with."""
    if chosen == "v1":
        weights = np.asarray(json.loads((OUT / "v1.json").read_text())["weights"])
        return case.blend(weights[case.buckets]), D.GAMMA
    import lightgbm

    return lightgbm.Booster(model_file=str(OUT / "v2.txt")).predict(case.features(), num_threads=16), 0.0


def apply(case_name: str) -> None:
    decision = json.loads((OUT / "dev.json").read_text())
    target = OUT / f"{case_name}.json"
    if not decision["gate1"]:
        C.record(target, {"case": case_name, "status": "not_run", "reason": "gate1 failed on dev"})
        print(target.read_text(), flush=True)
        return
    case = Case(case_name)
    score, gamma = stack_score(case, decision["chosen"])
    row = gate_row(case, case.scorer.hits(score, gamma), case.scorer.hits(case.fixed))
    C.record(target, {"case": case_name, "status": "run", "chosen": decision["chosen"], **row,
                      "gate2": row["interval"][0] > 0, "bootstrap_seed": D.BOOTSTRAP_SEED})
    print(target.read_text(), flush=True)


def export() -> None:
    from src.data import load_test_users
    from src.gpu import worlds
    from src.validate_submission import validate

    decision = json.loads((OUT / "dev.json").read_text())
    if not (decision["gate1"] and json.loads((OUT / "holdout.json").read_text()).get("gate2")):
        raise ValueError("export requires both gates")
    case = Case("final")
    if case.scorer.truth is not None:
        raise ValueError("export is for the final case only")
    score, gamma = stack_score(case, decision["chosen"])
    cohort = load_test_users()
    target = D.EXPORT / "stack_main.csv"
    if target.exists():
        raise ValueError(f"refusing to replace {target}")
    rows = [" ".join(map(str, row)) for row in case.scorer.top(score, gamma)[cohort]]
    pd.DataFrame({"user_id": cohort, "item_id": rows}).to_csv(target, index=False)
    errors = validate(str(target))
    if errors:
        target.unlink()
        raise ValueError(f"export refused: {errors}")
    best = pd.read_csv(D.EXPORT / "t6_near6_mlp10_main.csv", dtype={"item_id": str}).set_index("user_id").item_id
    mine = pd.read_csv(target, dtype={"item_id": str}).set_index("user_id").item_id
    overlap = float(np.mean([len(set(a.split()) & set(b.split())) for a, b in zip(mine, best.reindex(mine.index))]))
    C.record(D.EXPORT / "stack_export.json", {
        "case": "final", "file": str(target.relative_to(C.REPO)), "csv_sha256": worlds.digest(target),
        "chosen": decision["chosen"], "gamma": gamma, "validator_errors": errors,
        "mean_overlap_with_t6_near6_mlp10": overlap, "uploaded": False, "public_score": None})
    print(json.dumps({"exported": str(target), "mean_overlap_with_t6_near6_mlp10": overlap}), flush=True)


def scores() -> None:
    from src.gpu import stack

    test, frames = D.frame("test", True), {}
    for name in MLPS:
        path = D.SCORES / f"{name}.npy"
        if path.exists():
            print(json.dumps({"skipped": name}), flush=True)
            continue
        config = json.loads((D.OUT / "configs" / f"{name}.json").read_text())
        chosen = config.get("worlds", D.TRAIN_WORLDS)
        for world in chosen:
            frames.setdefault(world, D.frame(world, True))
        raw, _ = D.fit_mlp(config, [frames[world] for world in chosen], test)
        stack.check_probabilities(raw, "mlp")
        stack.save_npy(path, raw)
        print(json.dumps({"fitted": name}), flush=True)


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
    parser.add_argument("command", choices=["scores", "dev", "apply", "export", "in-scores", "in-dev", "in-apply", "in-export"])
    parser.add_argument("--case", choices=["dev", "holdout", "final"], default="dev")
    args = parser.parse_args()
    steps = {"in-scores": scores, "in-dev": dev, "in-export": export, "in-apply": lambda: apply(args.case)}
    if args.command in steps:
        steps[args.command]()
    else:
        drive(args.command, {"dev": "dev", "export": "final"}.get(args.command, args.case))


if __name__ == "__main__":
    main()
