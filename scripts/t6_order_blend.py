"""T6 M1/M2: regenerate the saved order models' test-world scores and decompose the final blend.

Plan: refine-logs/EXPERIMENT_PLAN_T6.md (Block 2). No training. The dev and confirm cases of
runs/cf_candidate_upgrade are read after hash checks; evidence goes to runs/t6_order_blend.

  run    driver. cwd and PYTHONPATH = runs/cf_candidate_upgrade/execution.
  score  one case; started by the driver with the case as cwd and import root.

M1 gate: the regenerated main Top20 must match the stored bag3_main.csv (dev hits difference <= 5 and mean
per-user overlap >= 19.9). M2 rule: on dev, a variant must beat "main + calibration 0.15" by at least 62 hits
to be considered; it is adopted only if confirm shows a positive difference with a block-bootstrap lower
bound above zero. Otherwise the simplest variant stays.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd

import cf_cases as C

OUT = C.REPO / "runs/t6_order_blend"
ARM, MODE, SEEDS, THREADS = "order", "observed", (0, 1, 2), 8
LEGACY = ("aug123", "aug12_rt")
BASELINE, STORED_FULL = "main_cal15", "legacy_u4"
VARIANTS = ("legacy_u4", "legacy_u8", "legacy_u16", "legacy_u32", "main_post", BASELINE, "main_raw")
BUCKETS = (("1", 1, 1), ("2", 2, 2), ("3-8", 3, 8), ("9-32", 9, 32), ("33-128", 33, 128))
MARGIN_HITS, BOOTSTRAP_SEED = 62, 20261118


def nearest_holder_distance(order: np.ndarray, observed: pd.DataFrame, truth: pd.DataFrame, n_users: int) -> np.ndarray:
    """For each truth pair, the order distance to the nearest other user who holds that item; -1 when nobody does."""
    position = np.full(n_users, -1, np.int64)
    position[order] = np.arange(len(order))
    span = len(order) + 1
    held = np.sort(observed.item_id.to_numpy(np.int64) * span + position[observed.user_id.to_numpy()])
    item, here = truth.item_id.to_numpy(np.int64), position[truth.user_id.to_numpy()]
    index = np.searchsorted(held, item * span + here)
    distance = np.full(len(truth), -1, np.int64)
    for neighbour, sign in ((index, 1), (index - 1, -1)):
        valid = (neighbour >= 0) & (neighbour < len(held))
        key = held[np.clip(neighbour, 0, len(held) - 1)]
        valid &= key // span == item
        gap = sign * (key % span - here)
        better = valid & ((distance < 0) | (gap < distance))
        distance[better] = gap[better]
    return distance


def bucket_names(distance: np.ndarray) -> np.ndarray:
    names = np.full(len(distance), ">128", dtype=object)
    for label, low, high in BUCKETS:
        names[(distance >= low) & (distance <= high)] = label
    return names


def score(name: str, variants: list[str]) -> None:
    import catboost
    import xgboost as xgb

    from src import rerank as R
    from src.candidate_expansion import membership
    from src.data import N_ITEMS, N_USERS, load_test_users, load_train
    from src.gpu import stack, worlds
    from src.gpu.candidate_frames import Frame, save_array
    from src.push_rank_release import edge_boost, recommendations

    directory = Path("results") / f"{ARM}_{MODE}"
    scratch = Path("runs/t6_scores")
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    test = Frame("test", ARM, MODE)
    reproduced = {}

    xgb_raw = []
    for seed in SEEDS:
        model = xgb.Booster()
        model.load_model(directory / f"seed{seed}.ubj")
        raw = stack.predict(model, test, None, None, THREADS)
        stack.check_probabilities(raw, "XGBoost")
        stack.save_npy(scratch / f"seed{seed}_0.npy", raw)
        saved = json.loads((directory / f"seed{seed}.json").read_text())["prediction_sha256"]
        reproduced[f"xgb_seed{seed}"] = worlds.digest(scratch / f"seed{seed}_0.npy") == saved
        xgb_raw.append(raw)
    model = catboost.CatBoostClassifier()
    model.load_model(str(directory / "cat/model.cbm"))
    cat = stack.predict(model, test, None, None, THREADS)
    stack.check_probabilities(cat, "CatBoost")
    stack.save_npy(scratch / "raw_it1000.npy", cat)
    reproduced["catboost"] = worlds.digest(scratch / "raw_it1000.npy") == json.loads(
        (directory / "cat/fit.json").read_text()).get("prediction_sha256")
    legacy = []
    for label in LEGACY:
        frame = Frame("test", ARM, MODE, label)
        saved = json.loads((directory / label / "complete.json").read_text())
        parts = []
        for seed in SEEDS:
            model = xgb.Booster()
            model.load_model(directory / label / f"seed{seed}.ubj")
            raw = stack.predict(model, frame, None, None, THREADS)
            stack.check_probabilities(raw, "legacy")
            save_array(scratch / label / f"seed{seed}.npy", raw)
            reproduced[f"{label}_seed{seed}"] = worlds.digest(scratch / label / f"seed{seed}.npy") == saved[f"seed{seed}.npy"]
            parts.append(raw)
        legacy.append(np.mean(parts, axis=0))

    main = .5 * np.mean(xgb_raw, axis=0) + .5 * cat
    user, item = np.asarray(test.user), np.asarray(test.item)
    full = load_train()
    expected = .25 * np.bincount(full.item_id, minlength=N_ITEMS)
    boost = edge_boost(full)
    cohort = load_test_users()
    main_rank = pd.Series(main).groupby(user).rank(pct=True).to_numpy()
    legacy_ranks = [pd.Series(raw).groupby(user).rank(pct=True).to_numpy() for raw in legacy]

    def main_table(gamma: float | None) -> pd.DataFrame:
        values = main.astype(np.float64) if gamma is None else R.calibrate(main.astype(np.float64), item, expected, gamma)
        top = pd.DataFrame({"user": user, "item": item, "score": values})
        top = top.sort_values(["user", "score", "item"], ascending=[True, False, True]).groupby("user").head(20)
        strings = top.groupby("user").item.apply(lambda v: " ".join(map(str, v)))
        return pd.DataFrame({"user_id": cohort, "item_id": strings.reindex(cohort).to_numpy()})

    def table(variant: str) -> pd.DataFrame:
        if variant.startswith("legacy_u"):
            return recommendations(main, [main_rank, *legacy_ranks], user, item, cohort, expected, boost, int(variant[8:]))
        if variant == "main_post":
            return recommendations(main, [main_rank], user, item, cohort, expected, boost, 4)
        return main_table(.15 if variant == BASELINE else None)

    truth = pd.read_csv(C.ROOT / "evaluation" / f"{name}.csv")
    truth_keys = worlds.keys(truth.user_id.to_numpy(), truth.item_id.to_numpy())
    sorted_truth = np.sort(truth_keys)
    denominator = int(np.minimum(np.bincount(truth.user_id, minlength=N_USERS), 20).sum())
    order = C.user_order(Path("."))
    buckets = bucket_names(nearest_holder_distance(order, full, truth, N_USERS))
    novel_keys = np.sort(worlds.keys(user, item)[np.load(test.directory / "flags.npy", mmap_mode="r")[test.rows, 4] > 0])

    def top_array(frame: pd.DataFrame) -> np.ndarray:
        frame = frame.sort_values("user_id")
        if not np.array_equal(frame.user_id.to_numpy(), np.arange(N_USERS)):
            raise ValueError("prediction must cover each user once")
        top = np.array([[int(i) for i in row.split()] for row in frame.item_id], dtype=np.int64)
        if top.shape != (N_USERS, 20) or np.any(np.diff(np.sort(top, axis=1), axis=1) == 0):
            raise ValueError("invalid Top20 prediction")
        return top

    results, tops = {}, {}
    for variant in variants:
        frame = table(variant)
        path = scratch / f"{variant}.csv"
        frame.to_csv(path, index=False)
        top = tops[variant] = top_array(frame)
        top_keys = worlds.keys(np.arange(N_USERS)[:, None], top)
        hit = membership(sorted_truth, top_keys)
        np.save(out / f"{variant}_hits.npy", hit.sum(axis=1).astype(np.int32))
        pair_hit = membership(np.sort(top_keys.ravel()), truth_keys)
        novel = membership(novel_keys, top_keys)
        results[variant] = {"hits": int(hit.sum()), "recall20": float(hit.sum() / denominator),
                            "bucket_hits": {label: int(pair_hit[buckets == label].sum()) for label in [*(b[0] for b in BUCKETS), ">128"]},
                            "new_top20": int(novel.sum()), "new_top20_hits": int((hit & novel).sum()),
                            "csv_sha256": worlds.digest(path)}

    stored = {}
    for variant, file in ((BASELINE, "bag3_main.csv"), (STORED_FULL, "bag3_full.csv")):
        if variant not in tops:
            continue
        saved = top_array(pd.read_csv(directory / file, dtype={"item_id": str}))
        saved_hits = int(membership(sorted_truth, worlds.keys(np.arange(N_USERS)[:, None], saved)).sum())
        overlap = float(np.mean([len(np.intersect1d(a, b)) for a, b in zip(saved, tops[variant])]))
        stored[file] = {"variant": variant, "stored_hits": saved_hits, "regenerated_hits": results[variant]["hits"],
                        "mean_overlap": overlap, "identical_bytes": results[variant]["csv_sha256"] == worlds.digest(directory / file)}
    C.record(OUT / f"{name}_scores.json", {
        "case": name, "rows": len(test), "denominator": denominator, "raw_scores_reproduced": reproduced,
        "stored_comparison": stored, "variants": results,
        "bucket_truth_pairs": {label: int((buckets == label).sum()) for label in [*(b[0] for b in BUCKETS), ">128"]}})


def run() -> None:
    from src.data import N_USERS

    journal = C.Journal(OUT)
    with (C.ROOT / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            selected = BASELINE
            for name in ("dev", "confirm"):
                case = C.ROOT / "cases" / name
                receipt = OUT / f"{name}_scores.json"
                if not receipt.exists():
                    C.check_sources(case)
                    match = C.rebuild_frames(journal, case, ("test",))
                    if not all(match.values()):
                        raise ValueError(f"rebuilt test frame differs from the finished run: {name}")
                    wanted = list(VARIANTS) if name == "dev" else sorted({STORED_FULL, BASELINE, selected})
                    C.in_case(journal, case, Path(__file__).resolve(), "score", "--case", name, "--variants", *wanted)
                    C.release_scratch(case)
                scores = json.loads(receipt.read_text())
                check = scores["stored_comparison"]["bag3_main.csv"]
                if abs(check["regenerated_hits"] - check["stored_hits"]) > 5 or check["mean_overlap"] < 19.9:
                    journal.status("stopped_m1_gate", case=name, stored_comparison=scores["stored_comparison"],
                                   raw_scores_reproduced=scores["raw_scores_reproduced"])
                    return
                hits = {variant: row["hits"] for variant, row in scores["variants"].items()}
                if name == "dev":
                    best = max(VARIANTS, key=lambda variant: (hits[variant], variant == BASELINE))
                    selected = best if hits[best] - hits[BASELINE] >= MARGIN_HITS else BASELINE
                    decision = {"dev_hits": hits, "dev_best": best, "dev_margin_hits": hits[best] - hits[BASELINE],
                                "candidate_for_confirm": selected}
                else:
                    decision["confirm_hits"] = hits
                    adopted = BASELINE
                    if selected != BASELINE:
                        truth = pd.read_csv(C.ROOT / "evaluation/confirm.csv")
                        den = np.minimum(np.bincount(truth.user_id, minlength=N_USERS), 20)
                        delta = np.load(OUT / name / f"{selected}_hits.npy").astype(np.int64) - np.load(OUT / name / f"{BASELINE}_hits.npy")
                        interval = C.block_interval(delta, den, C.user_order(case), BOOTSTRAP_SEED)
                        decision["confirm_delta_hits"] = int(delta.sum())
                        decision["confirm_block128_ci95"] = interval
                        if delta.sum() > 0 and interval[0] > 0:
                            adopted = selected
                    decision["adopted"] = adopted
            C.record(OUT / "decision.json", decision)
            journal.status("completed", decision=decision)
        except Exception as error:
            journal.status("failed", error=repr(error))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "score"])
    parser.add_argument("--case", choices=["dev", "confirm"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()
    if args.command == "score":
        score(args.case, args.variants)
    else:
        run()


if __name__ == "__main__":
    main()
