"""Fixed boundary one-swap rule on the dev case's frozen candidate mix (dse_results/configs/candidate.json); dev only.

Rule (fixed before the run, no fitting or tuning). Every component score is multiplied by one per-item factor: the
item calibration of D.Scorer (gamma 0.15) computed on the full weighted ensemble. Rows are ranked per user by the
calibrated ensemble descending, item ID ascending, exactly as dse_rerank.Scorer.top. A pair is an incumbent at
rank 16..20 and an outsider at rank 21..30 (1-based). It is eligible when
  - the XGBoost bag3 mean (t6_seed0..2) and CatBoost (t6_cat) each strictly prefer the outsider, and
  - at least 3 of the 10 MLPs strictly prefer the outsider and at least one strictly prefers the incumbent
    (ties are not votes).
Each user gets at most one swap: the eligible pair with the largest mean of the XGBoost and CatBoost calibrated
advantages, then the smaller outsider rank, then the larger incumbent rank. The outsider replaces the incumbent.

The baseline Top20 hits of the same scores must equal dse_results/outputs/dev_b_a5wd5_w50_hits.npy for every user
(total 10342, denominator 123263, 36043 users) or the run aborts before any result is written.

Score directory: --score-dir if given (absolute, or relative to the cwd of the invoking command), otherwise the dev
case's runs/dse_scores (dse_rerank.SCORES). The test frame always comes from the dev case. Command, with the dev
frames and the 14 scores in place and no prepare running (it takes runs/cf_candidate_upgrade/worker.lock):

  cd /home/yhmin/ssu-amazon-topk-rec/runs/cf_candidate_upgrade/execution
  PYTHONPATH=$PWD:/home/yhmin/ssu-amazon-topk-rec/scripts /home/yhmin/anaconda3/bin/python -u \
      /home/yhmin/ssu-amazon-topk-rec/scripts/dse_boundary_dev.py run [--score-dir DIR]

`run` checks the frozen sources and starts `in-run` inside the dev case with cf_cases.case_env. Outputs, never
replaced: runs/dse_rerank/dev_followup/boundary.json, boundary_hits.npy (candidate hits per user) and
boundary_swaps.npz (per swapped user: user, incumbent/outsider rank, whether each is a true item).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import time
from pathlib import Path

import cf_cases as C
import numpy as np

OUT = C.REPO / "runs/dse_rerank/dev_followup"
TARGET = OUT / "boundary.json"
CANDIDATE = C.REPO / "dse_results/configs/candidate.json"
BASELINE = C.REPO / "dse_results/outputs/dev_b_a5wd5_w50"
EXPECTED = {"users": 36043, "hits": 10342, "denominator": 123263}
INCUMBENT, OUTSIDER = range(15, 20), range(20, 30)
DEPTH, THRESHOLD_DELTA_HITS, BLOCK = 30, 90, 128


def spec() -> dict:
    candidate, = json.loads(CANDIDATE.read_text())
    baseline = json.loads(BASELINE.with_suffix(".json").read_text())
    if candidate["name"] != "candidate" or baseline["config"]["terms"] != candidate["terms"] or baseline["case"] != "dev" \
            or baseline["hits"] != EXPECTED["hits"] or candidate.get("gamma", .15) != .15:
        raise ValueError("candidate.json does not match the recorded dev baseline")
    return candidate["terms"]


def concentration(delta: np.ndarray, order: np.ndarray) -> dict:
    blocks = np.add.reduceat(delta[order].astype(np.int64), np.arange(0, len(order), BLOCK))
    positive = np.sort(blocks[blocks > 0])[::-1]
    net = int(blocks.sum())
    return {"block_users": BLOCK, "blocks": len(blocks), "positive_blocks": int((blocks > 0).sum()),
            "negative_blocks": int((blocks < 0).sum()), "zero_blocks": int((blocks == 0).sum()),
            "max_block_delta": int(blocks.max()), "min_block_delta": int(blocks.min()),
            "top1_positive_block_sum": int(positive[:1].sum()), "top5_positive_block_sum": int(positive[:5].sum()),
            "net_without_top1_positive_block": net - int(positive[:1].sum()),
            "net_without_top5_positive_blocks": net - int(positive[:5].sum())}


def evaluate(case: str, score_dir: Path) -> None:
    import dse_rerank as D
    from src.data import N_ITEMS, N_USERS
    from src.gpu import worlds
    from src import rerank as R

    if case != "dev":
        raise ValueError("dev only")
    if TARGET.exists():
        raise ValueError(f"refusing to replace {TARGET}")
    started = time.time()
    terms = spec()
    names = list(terms)
    xgb_names = [n for n in names if n.startswith("t6_seed")]
    mlp_names = [n for n in names if n.startswith("mlp_")]
    if len(xgb_names) != 3 or "t6_cat" not in terms or len(mlp_names) != 10 or len(names) != 14:
        raise ValueError(f"unexpected component names: {names}")

    test = D.frame("test", False)
    scorer = D.Scorer(case, test)
    if scorer.truth is None or N_USERS != EXPECTED["users"]:
        raise ValueError("dev truth or user count missing")
    user, item = scorer.user, scorer.item

    identities = {n: worlds.digest(score_dir / f"{n}.npy") for n in names}
    raw = np.zeros(len(user), np.float64)
    for name, weight in terms.items():
        score = np.load(score_dir / f"{name}.npy", mmap_mode="r")
        if score.shape != (len(user),):
            raise ValueError(f"{name} has {score.shape} rows, frame has {len(user)}")
        raw += weight * np.asarray(score)

    reference = np.load(BASELINE.with_name(BASELINE.name + "_hits.npy"))
    base_hits = scorer.hits(raw, D.GAMMA)
    denominator = int(scorer.denominators.sum())
    if not np.array_equal(base_hits, reference) or len(base_hits) != EXPECTED["users"] \
            or int(base_hits.sum()) != EXPECTED["hits"] or denominator != EXPECTED["denominator"]:
        raise ValueError(f"baseline mismatch: hits {int(base_hits.sum())}, differing users "
                         f"{int((base_hits != reference).sum()) if base_hits.shape == reference.shape else 'shape'}, "
                         f"denominator {denominator}")

    col = np.bincount(item, weights=raw, minlength=N_ITEMS)
    present = np.unique(item)
    factor = ((col.sum() / scorer.expected[present].sum() * scorer.expected / np.maximum(col, 1e-9)) ** D.GAMMA)[item]
    calibrated = raw * factor
    if not np.array_equal(calibrated, R.calibrate(raw, item, scorer.expected, D.GAMMA)):
        raise ValueError("per-item factor differs from the official calibration")

    ranked = np.lexsort((item, -calibrated, user))
    position = np.arange(len(ranked)) - scorer.start[user[ranked]]
    keep = position < DEPTH
    table = np.full((N_USERS, DEPTH), -1, np.int64)
    table[user[ranked[keep]], position[keep]] = ranked[keep]
    del ranked, position, keep, calibrated
    top20 = item[table[:, :20]]
    if (table[:, :20] < 0).any() or not np.array_equal(top20, scorer.top(raw, D.GAMMA)):
        raise ValueError("Top20 from the 30-deep table differs from Scorer.top")

    valid = table >= 0
    rows = np.where(valid, table, 0)
    scale = factor[rows]

    def component(selected: list[str]) -> np.ndarray:
        total = np.zeros(rows.shape, np.float64)
        for n in selected:
            total += np.load(score_dir / f"{n}.npy", mmap_mode="r")[rows.ravel()].reshape(rows.shape)
        return scale * (total / len(selected))

    def advantage(values: np.ndarray) -> np.ndarray:
        return values[:, OUTSIDER][:, None, :] - values[:, INCUMBENT][:, :, None]

    xgb_adv, cat_adv = advantage(component(xgb_names)), advantage(component(["t6_cat"]))
    promote = np.zeros(xgb_adv.shape, np.int8)
    defend = np.zeros(xgb_adv.shape, np.int8)
    for n in mlp_names:
        mlp_adv = advantage(component([n]))
        promote += mlp_adv > 0
        defend += mlp_adv < 0
    eligible = ((xgb_adv > 0) & (cat_adv > 0) & (promote >= 3) & (defend >= 1)
                & valid[:, OUTSIDER][:, None, :] & valid[:, INCUMBENT][:, :, None])
    tree_adv = np.where(eligible, (xgb_adv + cat_adv) / 2, -np.inf).reshape(N_USERS, -1)
    incumbent_rank = np.repeat(np.array(INCUMBENT), len(OUTSIDER))
    outsider_rank = np.tile(np.array(OUTSIDER), len(INCUMBENT))
    shape = tree_adv.shape
    choice = np.lexsort((np.broadcast_to(-incumbent_rank, shape), np.broadcast_to(outsider_rank, shape), -tree_adv),
                        axis=-1)[:, 0]
    swapped = np.flatnonzero(eligible.reshape(N_USERS, -1).any(axis=1))
    slot, source = incumbent_rank[choice[swapped]], outsider_rank[choice[swapped]]

    def truth(users: np.ndarray, items: np.ndarray) -> np.ndarray:
        keys = users.astype(np.int64) * 10**6 + items
        return scorer.truth[np.minimum(np.searchsorted(scorer.truth, keys), len(scorer.truth) - 1)] == keys

    displaced_item, promoted_item = top20[swapped, slot], item[table[swapped, source]]
    displaced_true, promoted_true = truth(swapped, displaced_item), truth(swapped, promoted_item)
    after = top20.copy()
    after[swapped, slot] = promoted_item
    if (np.diff(np.sort(after, axis=1), axis=1) == 0).any() or ((after != top20).sum(axis=1) > 1).any():
        raise ValueError("swap produced duplicates or more than one change per user")
    hits = truth(np.repeat(np.arange(N_USERS), 20), after.ravel()).reshape(N_USERS, 20).sum(axis=1).astype(np.int32)
    delta = hits - base_hits
    if int(delta.sum()) != int(promoted_true.sum()) - int(displaced_true.sum()):
        raise ValueError("swap accounting differs from recomputed hits")
    interval = scorer.interval(delta)

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "boundary_hits.npy", hits)
    np.savez_compressed(OUT / "boundary_swaps.npz", user=swapped.astype(np.int32), incumbent_rank=(slot + 1).astype(np.int8),
                        outsider_rank=(source + 1).astype(np.int8), incumbent_true=displaced_true, outsider_true=promoted_true)
    total = int(hits.sum())
    C.record(TARGET, {
        "case": case, "split": "dev", "rule": __doc__.split("\n\n")[1], "gamma": D.GAMMA,
        "users": N_USERS, "rows": len(user), "denominator": denominator,
        "swapped_users": len(swapped), "promoted_true": int(promoted_true.sum()), "displaced_true": int(displaced_true.sum()),
        "net_hits": int(delta.sum()),
        "users_gaining": int((promoted_true & ~displaced_true).sum()), "users_losing": int((displaced_true & ~promoted_true).sum()),
        "users_tied_both_true": int((promoted_true & displaced_true).sum()),
        "users_tied_neither_true": int((~promoted_true & ~displaced_true).sum()),
        "incumbent_rank_counts": {str(r + 1): int((slot == r).sum()) for r in INCUMBENT},
        "outsider_rank_counts": {str(r + 1): int((source == r).sum()) for r in OUTSIDER},
        "baseline_hits": int(base_hits.sum()), "candidate_hits": total, "delta_hits": int(delta.sum()),
        "baseline_recall": int(base_hits.sum()) / denominator, "candidate_recall": total / denominator,
        "delta_recall": int(delta.sum()) / denominator,
        "block128_ci95_delta_recall": interval, "bootstrap_seed": D.BOOTSTRAP_SEED,
        "order_block_concentration": concentration(delta, scorer.order),
        "threshold_delta_hits": THRESHOLD_DELTA_HITS, "meets_threshold": bool(delta.sum() >= THRESHOLD_DELTA_HITS),
        "inputs": {"score_dir": str(score_dir.resolve()), "score_sha256": identities, "terms": terms,
                   "candidate_config_sha256": worlds.digest(CANDIDATE),
                   "baseline_json_sha256": worlds.digest(BASELINE.with_suffix(".json")),
                   "baseline_hits_sha256": worlds.digest(BASELINE.with_name(BASELINE.name + "_hits.npy")),
                   "baseline_hits_identical_all_users": True,
                   "test_frame_receipt_sha256": worlds.digest(Path("frame_receipts/test.json")),
                   "script_sha256": worlds.digest(Path(__file__).resolve())},
        "outputs": {"hits": str((OUT / "boundary_hits.npy").relative_to(C.REPO)),
                    "swaps": str((OUT / "boundary_swaps.npz").relative_to(C.REPO))},
        "seconds": round(time.time() - started)})
    print(json.dumps({"swapped_users": len(swapped), "baseline_hits": int(base_hits.sum()), "candidate_hits": total,
                      "delta_hits": int(delta.sum()), "ci": interval}), flush=True)


def drive(score_dir: str | None) -> None:
    case = C.ROOT / "cases/dev"
    with (C.ROOT / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        C.check_sources(case)
        extra = ["--score-dir", str(Path(score_dir).resolve())] if score_dir else []
        subprocess.run([C.PYTHON, "-u", str(Path(__file__).resolve()), "in-run", *extra],
                       cwd=case, env=C.case_env(case), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "in-run"])
    parser.add_argument("--score-dir", help="directory with the 14 <name>.npy scores (default: the case's runs/dse_scores)")
    args = parser.parse_args()
    if args.command == "run":
        drive(args.score_dir)
    else:
        import dse_rerank as D

        evaluate("dev", Path(args.score_dir) if args.score_dir else D.SCORES)


if __name__ == "__main__":
    main()
