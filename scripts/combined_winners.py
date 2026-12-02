"""Export 5 validated submission CSVs combining the two tied Public 0.08960 winners (Method A + Method B).

Method A (2 CSVs): direct 2nd-stage Top-20 rank blends of stored cb_score_t80_main.csv and cb_rank_t50_main.csv,
with exact local 2-split (dev + holdout) CV evaluation against saved calib_blend Top-20 arrays.
Method B (3 CSVs): full-candidate-pool unifications on cases/final (`test` world only) from the 24 saved rerankers.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import calib_blend as B
import cf_cases as C
import dse_rerank as D
import numpy as np
import pandas as pd
import post_calib as P
import stack_blend as S
from mlp_checkpoint import predict_checkpoint

from src.gpu import stack, worlds

OUT = D.OUT / "combined_winners"
CHECKPOINTS = D.EXPORT / "checkpoints_20261124"
CASE = C.ROOT / "cases/final"

EXPECTED_PARENTS = {
    "pc_tgt12_main.csv": "d76ada7a8a5fae246f86916eb6084e59abede92ef9b9af981713d04cee199423",
    "cb_score_t80_main.csv": "0f9f2c4f23595465f30130fd987362fcd6219641cd4db412bb296f109b630312",
    "cb_rank_t50_main.csv": "14f2a0dfa918513c4a6823d851bfd719f8ac92bbefef7accb7a8839023346b42",
}

EXISTING_CSVS = [
    D.EXPORT / "pc_tgt12_main.csv",
    D.EXPORT / "cb_score_t80_main.csv",
    D.EXPORT / "cb_score_t65_main.csv",
    D.EXPORT / "cb_rank_t80_main.csv",
    D.EXPORT / "cb_rank_t65_main.csv",
    D.EXPORT / "cb_rank_t50_main.csv",
    CASE / "results/t6_near6/bag3_main.csv",
    C.REPO / "submission.csv",
]

METHOD_A_SPECS = [
    ("cw_a_s80_r50_t51", "score_t80", "rank_t50", 51,
     "Method A1: Top-20 rank blend 51:49 (cb_score_t80 anchor + cb_rank_t50 Top-19 promotions)"),
    ("cw_a_r50_s80_t51", "rank_t50", "score_t80", 51,
     "Method A2: Top-20 rank blend 51:49 (cb_rank_t50 anchor + cb_score_t80 Top-19 promotions)"),
]

METHOD_B_SPECS = [
    ("cw_b_hybrid_uncensored",
     "Method B1: Full-pool uncensored RRF (0.50/(20+r_s80) + 0.25/(20+r_tgt12) + 0.25/(20+r_row10)) + 1e-6*score_80"),
    ("cw_b_prow35_tgt12",
     "Method B2: Unified partial row-scaling (alpha=0.35) + E^1.2 item calibration (gamma=0.10)"),
    ("cw_b_row_tgt12",
     "Method B3: Unified full row-scaling (alpha=1.0) + E^1.2 item calibration (gamma=0.10)"),
]

ALL_NAMES = [row[0] for row in METHOD_A_SPECS] + [row[0] for row in METHOD_B_SPECS]


def read_top_full(path: Path, n_users: int) -> np.ndarray:
    table = pd.read_csv(path, dtype={"item_id": str})
    uids = table["user_id"].to_numpy(dtype=np.int64)
    if len(uids) != n_users or len(np.unique(uids)) != n_users:
        raise ValueError(f"unexpected user coverage in {path}: {len(uids)}")
    out = np.empty((n_users, 20), dtype=np.int32)
    out[uids] = np.array([[int(x) for x in row.split()] for row in table["item_id"]], dtype=np.int32)
    return out


def overlap_stats(cand_cohort: np.ndarray, ref_cohort: np.ndarray) -> dict:
    overlap = (cand_cohort[:, :, None] == ref_cohort[:, None, :]).any(axis=2).sum(axis=1)
    return {
        "mean_overlap": float(overlap.mean()),
        "changed_users": int((overlap != 20).sum()),
        "min_overlap": int(overlap.min()),
    }


def eval_method_a_cv(train_df: pd.DataFrame, n_users: int) -> dict:
    from src.data import split

    splits_out: dict[str, dict] = {}
    split_seeds = (("dev", 0), ("holdout", D.HOLDOUT_SEEDS["holdout"]))
    for case_name, seed in split_seeds:
        _, truth = split(train_df, "random", 0.2, seed)
        truth_keys = np.sort(truth.user_id.to_numpy(np.int64) * 10**6 + truth.item_id.to_numpy(np.int64))
        denom = int(np.minimum(np.bincount(truth.user_id.to_numpy(np.int64), minlength=n_users), 20).sum())
        if denom != 123263:
            raise ValueError(f"{case_name} denominator mismatch: {denom}")

        def count_hits(top: np.ndarray) -> np.ndarray:
            keys = np.arange(n_users, dtype=np.int64)[:, None] * 10**6 + top.astype(np.int64)
            found = truth_keys[np.minimum(np.searchsorted(truth_keys, keys), len(truth_keys) - 1)] == keys
            return found.sum(axis=1).astype(np.int32)

        arr_dir = B.OUT / "arrays" / case_name
        ref_hits = {}
        ref_tops = {}
        for ref in ("tgt12", "row10", "score_t80", "rank_t50"):
            top = np.load(arr_dir / f"{ref}_top.npy")
            saved_h = np.load(arr_dir / f"{ref}_hits.npy")
            recomp_h = count_hits(top)
            if not np.array_equal(recomp_h, saved_h):
                raise ValueError(f"{case_name}: reconstructed truth hits mismatch for {ref}")
            ref_tops[ref] = top
            ref_hits[ref] = int(recomp_h.sum())

        variants = {}
        for name, left_key, right_key, pct, _ in METHOD_A_SPECS:
            top = B.rank_blend(ref_tops[left_key], ref_tops[right_key], pct)
            h = int(count_hits(top).sum())
            variants[name] = {
                "hits": h,
                "recall": h / denom,
                "minus_tgt12": h - ref_hits["tgt12"],
                "minus_score_t80": h - ref_hits["score_t80"],
                "minus_rank_t50": h - ref_hits["rank_t50"],
                "recommendation_set_sha256": B.set_sha(top),
            }
        splits_out[case_name] = {"denominator": denom, "references": ref_hits, "variants": variants}

    total_denom = sum(splits_out[c]["denominator"] for c, _ in split_seeds)
    ref_totals = {
        ref: sum(splits_out[c]["references"][ref] for c, _ in split_seeds)
        for ref in ("tgt12", "row10", "score_t80", "rank_t50")
    }
    combined = {}
    for name, *_ in METHOD_A_SPECS:
        h = sum(splits_out[c]["variants"][name]["hits"] for c, _ in split_seeds)
        combined[name] = {
            "splits": {c: splits_out[c]["variants"][name] for c, _ in split_seeds},
            "hits": h,
            "recall": h / total_denom,
            "minus_tgt12": h - ref_totals["tgt12"],
            "minus_score_t80": h - ref_totals["score_t80"],
            "minus_rank_t50": h - ref_totals["rank_t50"],
        }
    return {
        "evaluation": "two_local_splits_exact_reconstructed_truth",
        "denominator": total_denom,
        "references": ref_totals,
        "variants": combined,
    }


def feature_near_test_only() -> None:
    import t6_features as TF
    from src.data import load_train
    from src.gpu import ordering

    world = "test"
    mode = "observed"
    reviews = ordering.verify_reviews()
    directory = TF.FRAMES / world
    worlds.verify(world)
    user, item = np.load(directory / "user.npy"), np.load(directory / "item.npy")
    observed, _ = worlds.data_world(world)
    target = directory / f"t6_near_{mode}.npy"
    index = ordering.make_index(
        reviews.user, reviews.item,
        observed.user_id.to_numpy(), observed.item_id.to_numpy(),
        mode, len(load_train()),
    )
    values = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(len(user), len(TF.NEAR)))
    for start in range(0, len(user), 2_000_000):
        rows = slice(start, start + 2_000_000)
        values[rows] = TF.near_features(index.rank, index.holders, index.ranked_users, user[rows], item[rows])
    values.flush()
    existing = np.load(directory / f"ordering_{mode}.npy", mmap_mode="r")[:1_000_000, -1]
    if not np.allclose(np.maximum(values[:1_000_000, 0], values[:1_000_000, 1]), existing, atol=1e-6):
        raise ValueError("near features disagree with the stored order_nearest feature")
    C.record(directory / f"t6_near_{mode}.json", {
        "names": TF.NEAR,
        "rows": len(user),
        "sha256": worlds.digest(target),
        "positive_share": [float((values[:, c] > 0).mean()) for c in range(len(TF.NEAR))],
    })
    print(json.dumps({"near_features": world, "mode": mode, "rows": len(user)}), flush=True)
    del values


def within_user_rank(score: np.ndarray, scorer: D.Scorer) -> np.ndarray:
    order = np.lexsort((scorer.item, -np.asarray(score, dtype=np.float64), scorer.user))
    local_rank = np.arange(len(order), dtype=np.int64) - scorer.start[scorer.user[order]] + 1
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = local_rank
    return ranks


def partial_row_calibrated(
    scorer: D.Scorer, raw: np.ndarray, observed: np.ndarray, alpha: float, gamma: float, power: float,
) -> np.ndarray:
    target = scorer.expected ** power
    present = np.unique(scorer.item)
    x = raw.astype(np.float64)
    row_target = 0.25 * observed
    row = np.bincount(scorer.user, weights=x, minlength=len(observed))
    x = x * ((row_target / np.maximum(row, 1e-12)) ** alpha)[scorer.user]
    return P.column_step(x, scorer.item, target, present, gamma)


def run_in_final() -> None:
    import catboost
    import xgboost as xgb
    from src.data import N_USERS, load_test_users, load_train

    # 1. Verify stored parent CSV SHA256s
    for filename, expected_sha in EXPECTED_PARENTS.items():
        actual_sha = worlds.digest(D.EXPORT / filename)
        if actual_sha != expected_sha:
            raise ValueError(f"stored parent CSV changed: {filename} ({actual_sha} != {expected_sha})")

    train_df = load_train()
    cohort = load_test_users().astype(np.int64)

    # 2. Method A: exact local CV + final Top-20 from byte-verified stored CSVs
    cv_method_a = eval_method_a_cv(train_df, N_USERS)
    print(json.dumps({"method_a_cv": cv_method_a}), flush=True)

    stored_tops = {
        "tgt12": read_top_full(D.EXPORT / "pc_tgt12_main.csv", N_USERS),
        "score_t80": read_top_full(D.EXPORT / "cb_score_t80_main.csv", N_USERS),
        "rank_t50": read_top_full(D.EXPORT / "cb_rank_t50_main.csv", N_USERS),
        "bag3": read_top_full(Path("results/t6_near6/bag3_main.csv"), N_USERS),
    }

    candidates: dict[str, tuple[np.ndarray, dict]] = {}
    for name, left_key, right_key, pct, desc in METHOD_A_SPECS:
        top = B.rank_blend(stored_tops[left_key], stored_tops[right_key], pct).astype(np.int32)
        candidates[name] = (top, {
            "group": "method_a",
            "description": desc,
            "recipe": {"method": "top20_rank_blend", "left": left_key, "right": right_key, "left_percent": pct},
            "cv": cv_method_a["variants"][name],
            "cv_denominator": cv_method_a["denominator"],
            "cv_references": cv_method_a["references"],
        })

    # 3. Method B: near6 features for test world only + 24 saved reranker predictions
    feature_near_test_only()
    test = D.frame("test", True)
    scorer = D.Scorer("final", test)
    if scorer.truth is not None:
        raise ValueError("in-final requires final case without truth")

    model_dir = Path("results/t6_near6")
    xgb_seeds = []
    for seed in D.SEEDS:
        booster = xgb.Booster()
        booster.load_model(model_dir / f"seed{seed}.ubj")
        pred = stack.predict(booster, test, None, None, D.THREADS)
        stack.check_probabilities(pred, f"xgb_seed{seed}")
        xgb_seeds.append(pred)
    xgb_bag3 = np.mean(xgb_seeds, axis=0)

    cb_model = catboost.CatBoostClassifier()
    cb_model.load_model(str(model_dir / "cat/model.cbm"))
    cat = stack.predict(cb_model, test, None, None, D.THREADS)
    stack.check_probabilities(cat, "catboost")

    pw_preds = []
    for name in S.MLPS:
        pred = predict_checkpoint(CHECKPOINTS / f"{name}.pt", test, "cuda")
        stack.check_probabilities(pred, name)
        pw_preds.append(pred)
    mlp_pw = np.mean(pw_preds, axis=0)
    del pw_preds

    lw_preds = []
    for name in S.MLPS:
        pred = predict_checkpoint(CHECKPOINTS / f"list_{name}.pt", test, "cuda")
        stack.check_probabilities(pred, f"list_{name}")
        lw_preds.append(pred)
    mlp_lw = np.mean(lw_preds, axis=0)
    del lw_preds, test

    # Verify reproduction of bag3, tgt12, score_t80, rank_t50 on RTX 4090
    raw = (
        0.20 * xgb_bag3.astype(np.float64)
        + 0.20 * cat.astype(np.float64)
        + 0.30 * mlp_pw.astype(np.float64)
        + 0.30 * mlp_lw.astype(np.float64)
    )
    observed = np.bincount(train_df.user_id.to_numpy(np.int64), minlength=N_USERS).astype(np.float64)

    s_tgt12 = P.transformed(scorer, raw, observed, ("base", 0.10, 1.2))
    s_row10 = P.transformed(scorer, raw, observed, ("row", 0.10, 1.0))
    norm_tgt12 = B.normalize(s_tgt12, scorer.user)
    norm_row10 = B.normalize(s_row10, scorer.user)
    score_80 = 0.80 * norm_tgt12 + 0.20 * norm_row10

    recomp_bag3 = scorer.top(0.5 * xgb_bag3 + 0.5 * cat, D.GAMMA).astype(np.int32)
    recomp_tgt12 = scorer.top(s_tgt12, 0.0).astype(np.int32)
    recomp_row10 = scorer.top(s_row10, 0.0).astype(np.int32)
    recomp_score_t80 = scorer.top(score_80, 0.0).astype(np.int32)
    recomp_rank_t50 = B.rank_blend(recomp_tgt12, recomp_row10, 50).astype(np.int32)

    reproduction = {}
    for key, recomp, ref_path in (
        ("bag3", recomp_bag3, Path("results/t6_near6/bag3_main.csv")),
        ("tgt12", recomp_tgt12, D.EXPORT / "pc_tgt12_main.csv"),
        ("score_t80", recomp_score_t80, D.EXPORT / "cb_score_t80_main.csv"),
        ("rank_t50", recomp_rank_t50, D.EXPORT / "cb_rank_t50_main.csv"),
    ):
        recomp_sha = hashlib.sha256(B.csv_bytes(recomp, cohort)).hexdigest()
        stored_sha = worlds.digest(ref_path)
        stats = overlap_stats(recomp[cohort], stored_tops[key][cohort])
        reproduction[key] = {
            "stored_sha256": stored_sha,
            "recomputed_sha256": recomp_sha,
            "byte_identical": recomp_sha == stored_sha,
            **stats,
        }
    print(json.dumps({"reproduction": reproduction}), flush=True)
    for key, stats in reproduction.items():
        if stats["mean_overlap"] < 19.85:
            raise ValueError(f"reproduction overlap too low for {key}: {stats}")

    # Verify partial_row_calibrated endpoint identities
    if not np.allclose(partial_row_calibrated(scorer, raw, observed, 0.0, 0.10, 1.2), s_tgt12, rtol=1e-12, atol=1e-12):
        raise ValueError("partial_row_calibrated alpha=0 endpoint mismatch vs tgt12")
    if not np.allclose(partial_row_calibrated(scorer, raw, observed, 1.0, 0.10, 1.0), s_row10, rtol=1e-12, atol=1e-12):
        raise ValueError("partial_row_calibrated alpha=1, power=1.0 endpoint mismatch vs row10")

    # Method B1: Uncensored full-pool RRF + continuous score hybrid
    r_s80 = within_user_rank(score_80, scorer)
    r_t12 = within_user_rank(s_tgt12, scorer)
    r_r10 = within_user_rank(s_row10, scorer)
    hybrid_score = 0.50 / (20.0 + r_s80) + 0.25 / (20.0 + r_t12) + 0.25 / (20.0 + r_r10) + 1e-6 * score_80
    top_b1 = scorer.top(hybrid_score, 0.0).astype(np.int32)

    # Method B2: Unified partial row-scaling (alpha=0.35) + E^1.2
    s_prow35 = partial_row_calibrated(scorer, raw, observed, alpha=0.35, gamma=0.10, power=1.2)
    top_b2 = scorer.top(s_prow35, 0.0).astype(np.int32)

    # Method B3: Unified full row-scaling (alpha=1.0) + E^1.2
    s_row_tgt12 = P.transformed(scorer, raw, observed, ("row", 0.10, 1.2))
    if not np.allclose(partial_row_calibrated(scorer, raw, observed, 1.0, 0.10, 1.2), s_row_tgt12, rtol=1e-12, atol=1e-12):
        raise ValueError("partial_row_calibrated alpha=1, power=1.2 mismatch vs P.transformed")
    top_b3 = scorer.top(s_row_tgt12, 0.0).astype(np.int32)

    b_tops = {
        "cw_b_hybrid_uncensored": (top_b1, {"method": "full_pool_rrf_score_hybrid", "k": 20, "weights": {"score_t80": 0.50, "tgt12": 0.25, "row10": 0.25}, "tie_break_eps": 1e-6}),
        "cw_b_prow35_tgt12": (top_b2, {"method": "partial_row_calib", "alpha": 0.35, "gamma": 0.10, "target_power": 1.2}),
        "cw_b_row_tgt12": (top_b3, {"method": "row_calib", "alpha": 1.0, "gamma": 0.10, "target_power": 1.2}),
    }
    for name, desc in METHOD_B_SPECS:
        top, recipe = b_tops[name]
        candidates[name] = (top, {
            "group": "method_b",
            "description": desc,
            "recipe": recipe,
            "cv": None,
            "final_reproduction": reproduction,
        })

    # 4. Uniqueness check against all existing CSVs and pairwise among the 5 new candidates
    seen_sets: dict[str, str] = {}
    for existing in EXISTING_CSVS:
        if not existing.exists():
            raise FileNotFoundError(f"missing expected existing CSV: {existing}")
        existing_top = read_top_full(existing, N_USERS)
        seen_sets[B.set_sha(existing_top[cohort])] = str(existing.relative_to(C.REPO))

    for name in ALL_NAMES:
        top, _ = candidates[name]
        key = B.set_sha(top[cohort])
        if key in seen_sets:
            raise ValueError(f"candidate {name} duplicates recommendation set of {seen_sets[key]}")
        seen_sets[key] = name

    # 5. Atomic export + validate_submission gate + receipts
    val_env = {**os.environ, "REC_DATA_DIR": str(CASE / "data"), "PYTHONPATH": str(C.REPO)}
    exports = []
    for name in ALL_NAMES:
        top, meta = candidates[name]
        target = D.EXPORT / f"{name}_main.csv"
        receipt_path = D.EXPORT / f"{name}_export.json"
        if target.exists() or receipt_path.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {target}")
        raw_csv = B.csv_bytes(top, cohort)
        with target.open("xb") as handle:
            handle.write(raw_csv)
        validation = subprocess.run(
            [C.PYTHON, "-m", "src.validate_submission", str(target)],
            cwd=C.REPO, env=val_env, check=False, capture_output=True, text=True,
        )
        print(f"validator {target.name}: {validation.stdout.strip()}", flush=True)
        if validation.returncode != 0 or validation.stdout.strip() != "OK":
            target.unlink(missing_ok=True)
            raise ValueError(f"validator failed for {name}: stdout={validation.stdout!r}, stderr={validation.stderr!r}")
        overlaps = {
            ref: overlap_stats(top[cohort], stored_tops[ref][cohort])
            for ref in ("tgt12", "score_t80", "rank_t50")
        }
        receipt = {
            "case": "final",
            "name": name,
            "file": str(target.relative_to(C.REPO)),
            "csv_sha256": worlds.digest(target),
            "recommendation_set_sha256": B.set_sha(top[cohort]),
            "users": len(cohort),
            "items_per_user": 20,
            "validator_stdout": validation.stdout.strip(),
            "overlaps_with_references": overlaps,
            "uploaded": False,
            "public_score": None,
            **meta,
        }
        C.record(receipt_path, receipt)
        exports.append(receipt)
        print(json.dumps({"exported": receipt["file"], "sha256": receipt["csv_sha256"], "overlaps": overlaps}), flush=True)

    pairwise = {}
    for i, a in enumerate(ALL_NAMES):
        for b in ALL_NAMES[i + 1:]:
            pairwise[f"{a}__vs__{b}"] = overlap_stats(candidates[a][0][cohort], candidates[b][0][cohort])

    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "method_a_cv": cv_method_a,
        "final_reproduction": reproduction,
        "pairwise_overlaps": pairwise,
        "exports": exports,
    }
    C.record(OUT / "summary.json", summary)
    print(json.dumps({"summary_written": str(OUT / "summary.json"), "count": len(exports)}), flush=True)


def drive() -> None:
    from src.gpu.candidate_upgrade import space_gate

    for name in ALL_NAMES:
        for suffix in ("_main.csv", "_export.json"):
            path = D.EXPORT / f"{name}{suffix}"
            if path.exists():
                raise FileExistsError(f"refusing to overwrite existing file: {path}")

    started = time.monotonic()
    journal = C.Journal(OUT)
    with (C.ROOT / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            space_gate(C.REPO, 1)
            space_gate(Path("/dev/shm"), 20)
            C.check_sources(CASE)
            frame_match = C.rebuild_frames(journal, CASE, ("test",))
            print(json.dumps({"frame_receipt_byte_equal": frame_match}), flush=True)
            C.in_case(journal, CASE, Path(__file__).resolve(), "in-final")
            C.check_sources(CASE)
            journal.status("complete", seconds=round(time.monotonic() - started, 2), frame_match=frame_match)
        except Exception as error:
            journal.status("failed", error=repr(error))
            raise
        finally:
            try:
                if (CASE / "runs").is_symlink() and (CASE / "runs").resolve().exists():
                    C.release_scratch(CASE)
            finally:
                if (CASE / "runs").is_symlink() and not (CASE / "runs").exists():
                    (CASE / "runs").unlink()
                alias = CASE / "artifacts/item_review_full.npy"
                if alias.is_symlink() and not alias.exists():
                    alias.unlink()
                orig_receipt = OUT / "receipts_before/final/test.json"
                if orig_receipt.is_file():
                    (CASE / "frame_receipts/test.json").write_bytes(orig_receipt.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "in-final"])
    args = parser.parse_args()
    if args.command == "in-final":
        run_in_final()
    else:
        drive()


if __name__ == "__main__":
    main()
