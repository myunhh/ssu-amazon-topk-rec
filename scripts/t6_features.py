"""T6 M3 plus the order-attention reranker combination, as one factorial experiment on shared frames.

Plan: refine-logs/EXPERIMENT_PLAN_T6.md (Block 3). Reference is the stored T3 `order` main mix
(XGBoost seeds 0/1/2 + CatBoost 50:50, item calibration 0.15) on byte-identical rebuilt frames.

Arms, all on the `order` candidates and its 110 features:
  near6  + six near-distance order features from the existing OrderIndex (T6 Block 3)
  attn   + scores of two order-attention models (no position, RoPE), each trained on that world's observed data
  both   + all ten
Control on dev only: near6 on the shuffled user order (compared with the stored order_shuffled run).

Rules fixed before the run:
  dev screen (seed 0): best arm must beat the reference seed 0 by >= 62 hits (delta recall 0.0005), else not_promoted.
  dev bag3: delta >= 62 hits, every paired seed delta >= -10; an arm with near6 must also raise distance-1
            recall and not lose hits in the >128 bucket.
  confirm bag3 (used once): delta > 0, every paired seed delta >= -10, block-bootstrap lower bound > 0.
  final: only after confirm passes; exports a validated CSV to runs/t6_features. Nothing is uploaded.

  run            driver. cwd and PYTHONPATH = runs/cf_candidate_upgrade/execution.
  feature-near   in a case (frozen source): near-distance features for every built world.
  feature-attn   repo source (needs src.new_baselines) with the case's data and world lock.
  fit            in a case: main-mix models of one arm.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import cf_cases as C
import t6_order_blend as B

OUT = C.REPO / "runs/t6_features"
WORLDS, TRAIN_WORLDS, SEEDS, THREADS = ("s0", "s1", "s2", "test"), ("s0", "s1", "s2"), (0, 1, 2), 8
NEAR = ["order_left_inverse", "order_right_inverse", "order_both_within8", "order_holders_r2", "order_holders_r8",
        "order_both_adjacent"]
ATTENTION_MODELS = ("none", "rope")
ATTENTION = [f"order_attn_{position}_{part}" for position in ATTENTION_MODELS for part in ("z", "rank")]
ARMS = {"near6": ("near",), "attn": ("attn",), "both": ("near", "attn"), "near6_shuffled": ("near",)}
SCREEN, CONTROL, REFERENCE = ("near6", "attn", "both"), "near6_shuffled", "order_observed"
MARGIN_HITS, SEED_FLOOR, BOOTSTRAP_SEED = 62, -10, 20261118
FRAMES = Path("runs/attn2_v1/frames")


def near_features(rank: np.ndarray, holders: np.ndarray, ranked_users: int, users: np.ndarray, items: np.ndarray) -> np.ndarray:
    """Six features per unseen candidate from the positions of the users who hold the item.

    `holders` is the sorted item * len(rank) + position array of an OrderIndex. Columns follow NEAR: inverse
    distance to the nearest holder on the left and on the right, both within 8, holder counts within 2 and
    within 8 positions, and holders at both adjacent positions.
    """
    result = np.zeros((len(users), len(NEAR)), np.float32)
    stride = len(rank)
    position = rank[users].astype(np.int64)
    base = items.astype(np.int64) * stride
    query = base + position
    insertion = np.searchsorted(holders, query)
    right = holders[np.minimum(insertion, len(holders) - 1)]
    left = holders[np.maximum(insertion - 1, 0)]
    left_distance = np.where((insertion > 0) & (left // stride == items), query - left, stride)
    right_distance = np.where((insertion < len(holders)) & (right // stride == items), right - query, stride)
    result[:, 0] = np.where(left_distance < stride, 1.0 / left_distance, 0.0)
    result[:, 1] = np.where(right_distance < stride, 1.0 / right_distance, 0.0)
    result[:, 2] = (left_distance <= 8) & (right_distance <= 8)
    for column, radius in ((3, 2), (4, 8)):
        low, high = np.maximum(position - radius, 0), np.minimum(position + radius, ranked_users - 1)
        result[:, column] = np.searchsorted(holders, base + high, side="right") - np.searchsorted(holders, base + low)
    result[:, 5] = (left_distance == 1) & (right_distance == 1)
    result[position < 0] = 0
    return result


def feature_near(modes: list[str]) -> None:
    from src.data import load_train
    from src.gpu import ordering, worlds

    reviews = ordering.verify_reviews()
    for world in WORLDS:
        directory = FRAMES / world
        worlds.verify(world)
        user, item = np.load(directory / "user.npy"), np.load(directory / "item.npy")
        observed, _ = worlds.data_world(world)
        for mode in modes:
            target = directory / f"t6_near_{mode}.npy"
            index = ordering.make_index(reviews.user, reviews.item, observed.user_id.to_numpy(), observed.item_id.to_numpy(),
                                        mode, len(load_train()))
            values = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(len(user), len(NEAR)))
            for start in range(0, len(user), 2_000_000):
                rows = slice(start, start + 2_000_000)
                values[rows] = near_features(index.rank, index.holders, index.ranked_users, user[rows], item[rows])
            values.flush()
            existing = np.load(directory / f"ordering_{mode}.npy", mmap_mode="r")[:1_000_000, -1]
            if not np.allclose(np.maximum(values[:1_000_000, 0], values[:1_000_000, 1]), existing, atol=1e-6):
                raise ValueError("near features disagree with the stored order_nearest feature")
            C.record(directory / f"t6_near_{mode}.json", {"names": NEAR, "rows": len(user), "sha256": worlds.digest(target),
                                                         "positive_share": [float((values[:, c] > 0).mean()) for c in range(len(NEAR))]})
            print(json.dumps({"near_features": world, "mode": mode, "rows": len(user)}), flush=True)
            del values


def score_columns(scores: np.ndarray, local: np.ndarray, items: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per candidate: z-score of its model score among the user's catalog scores, and its catalog rank share (0 = top)."""
    mean, deviation = scores.mean(axis=1), np.maximum(scores.std(axis=1), 1e-6)
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(scores.shape[1]), scores.shape), axis=1)
    return (scores[local, items] - mean[local]) / deviation[local], ranks[local, items] / scores.shape[1]


def feature_attention(case: Path) -> None:
    from src.data import N_ITEMS, N_USERS
    from src.gpu import worlds
    from src.new_baselines.order_rope import OrderConfig, OrderContext, fit_order_rec, load_review_keys

    reviews = load_review_keys(case / "data/train_reviews.jsonl", N_USERS, N_ITEMS)
    for world in WORLDS:
        directory = case / FRAMES / world
        target = directory / "t6_attn.npy"
        if (directory / "t6_attn.json").exists():
            continue
        worlds.verify(world)
        user, item = np.load(directory / "user.npy"), np.load(directory / "item.npy")
        observed, _ = worlds.data_world(world)
        bounds = np.searchsorted(user, np.arange(N_USERS + 1))
        values = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(len(user), len(ATTENTION)))
        training = {}
        for column, position in enumerate(ATTENTION_MODELS):
            config = OrderConfig(position=position, order_mode="observed")
            model, log = fit_order_rec(observed, reviews, N_USERS, N_ITEMS, config, "cuda")
            context = OrderContext.from_frame(observed, reviews, config)
            for start in range(0, N_USERS, 512):
                stop = min(start + 512, N_USERS)
                scores = model.score(context, np.arange(start, stop))
                rows = slice(bounds[start], bounds[stop])
                local = user[rows] - start
                values[rows, 2 * column], values[rows, 2 * column + 1] = score_columns(scores, local, item[rows])
            training[position] = {"config": log["config"], "final_loss": log["epochs"][-1]["training_loss"],
                                  "training_context": log["training_context"], "supervision_rows": log["supervision_rows"],
                                  "inference_context": context.provenance}
            del model, context
        values.flush()
        if not np.isfinite(values).all():
            raise ValueError("non-finite attention features")
        C.record(directory / "t6_attn.json", {"names": ATTENTION, "rows": len(user), "sha256": worlds.digest(target),
                                             "training": training})
        print(json.dumps({"attention_features": world, "rows": len(user)}), flush=True)
        del values


def fit(arm: str, seeds: list[int]) -> None:
    import catboost

    from src import rerank as R
    from src import sim_deploy as S
    from src.data import N_ITEMS, load_test_users, load_train
    from src.gpu import stack, worlds
    from src.gpu.candidate_frames import Frame

    mode = "shuffled" if arm == CONTROL else "observed"
    files = {"near": f"t6_near_{mode}", "attn": "t6_attn"}
    names = {"near": NEAR, "attn": ATTENTION}

    class Extended(Frame):
        def __init__(self, world: str):
            super().__init__(world, "order", mode)
            for extra in ARMS[arm]:
                receipt = json.loads((self.directory / f"{files[extra]}.json").read_text())
                if receipt["names"] != names[extra] or worlds.digest(self.directory / f"{files[extra]}.npy") != receipt["sha256"]:
                    raise ValueError("added feature identity changed")
                self.arrays.append(np.load(self.directory / f"{files[extra]}.npy", mmap_mode="r"))
                self.names.extend(names[extra])

    directory = Path("results") / f"t6_{arm}"
    directory.mkdir(parents=True, exist_ok=True)
    test = Extended("test")
    frames = [Extended(world) for world in TRAIN_WORLDS]
    stack.check_spec(directory, {
        "arm": arm, "mode": mode, "names": test.names,
        "frames": {world: worlds.digest(S.fpath(world) / "complete.json") for world in WORLDS},
        "added": {world: {extra: json.loads((S.fpath(world) / f"{files[extra]}.json").read_text())["sha256"]
                          for extra in ARMS[arm]} for world in WORLDS}})
    for seed in seeds:
        stack.fit_xgboost(directory, seed, frames, test, None, THREADS)
    (directory / "cat").mkdir(exist_ok=True)
    cat = np.load(stack.fit_catboost(directory / "cat", frames, test, None, THREADS, catboost))
    predictions = [np.load(directory / f"seed{seed}_0.npy") for seed in seeds]
    full = load_train()
    expected = .25 * np.bincount(full.item_id, minlength=N_ITEMS)
    cohort = load_test_users()
    user, item = np.asarray(test.user), np.asarray(test.item)
    for label, raw in [(f"bag{len(seeds)}", .5 * np.mean(predictions, axis=0) + .5 * cat),
                       *((f"seed{seed}", .5 * prediction + .5 * cat) for seed, prediction in zip(seeds, predictions))]:
        top = pd.DataFrame({"user": user, "item": item, "score": R.calibrate(raw.astype(np.float64), item, expected, .15)})
        top = top.sort_values(["user", "score", "item"], ascending=[True, False, True]).groupby("user").head(20)
        strings = top.groupby("user").item.apply(lambda v: " ".join(map(str, v)))
        pd.DataFrame({"user_id": cohort, "item_id": strings.reindex(cohort).to_numpy()}).to_csv(directory / f"{label}_main.csv", index=False)


class Case:
    """Driver-side view of one case: builds inputs, fits arms and scores their main Top20 against the stored reference."""

    def __init__(self, journal: C.Journal, name: str):
        from src.data import N_USERS

        self.journal, self.name, self.path = journal, name, C.ROOT / "cases" / name
        self.users = N_USERS
        if name != "final":
            truth = pd.read_csv(C.ROOT / "evaluation" / f"{name}.csv")
            observed = pd.read_csv(self.path / "data/train.csv")
            self.order = C.user_order(self.path)
            self.truth_keys = truth.user_id.to_numpy(np.int64) * 10**6 + truth.item_id.to_numpy(np.int64)
            self.denominators = np.minimum(np.bincount(truth.user_id, minlength=N_USERS), 20)
            self.buckets = B.bucket_names(B.nearest_holder_distance(self.order, observed, truth, N_USERS))
            self.truth = truth

    def prepare(self, extras: tuple[str, ...]) -> None:
        C.check_sources(self.path)
        match = C.rebuild_frames(self.journal, self.path, WORLDS)
        if not all(match.values()):
            raise ValueError(f"rebuilt frames differ from the finished run: {self.name} {match}")
        script = Path(__file__).resolve()
        if "near" in extras:
            C.in_case(self.journal, self.path, script, "feature-near", "--modes", "observed", *(["shuffled"] if self.name == "dev" else []))
        if "attn" in extras:
            self.journal.status("running", case=self.name, stage="feature-attn")
            env = {**os.environ, "REC_DATA_DIR": str(self.path / "data"), "REC_WORLD_LOCK": str(self.path / "worlds.lock.json"),
                   "PYTHONPATH": str(C.REPO), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "8"}
            subprocess.run([C.PYTHON, "-u", str(script), "feature-attn", "--case", self.name], cwd=C.REPO, env=env, check=True)

    def fit(self, arm: str, seeds: tuple[int, ...]) -> Path:
        C.in_case(self.journal, self.path, Path(__file__).resolve(), "fit", "--arm", arm, "--seeds", *map(str, seeds))
        return self.path / "results" / f"t6_{arm}"

    def score(self, csv: Path) -> dict:
        from src.gpu.candidate_upgrade import table_hits

        hits, top = table_hits(csv, self.truth)
        chosen = np.sort((np.arange(self.users)[:, None] * 10**6 + top).ravel())
        found = chosen[np.minimum(np.searchsorted(chosen, self.truth_keys), len(chosen) - 1)] == self.truth_keys
        labels = [*(bucket[0] for bucket in B.BUCKETS), ">128"]
        return {"hits": int(hits.sum()), "per_user": hits.astype(np.int64),
                "bucket_hits": {label: int(found[self.buckets == label].sum()) for label in labels},
                "bucket_truth": {label: int((self.buckets == label).sum()) for label in labels}}

    def compare(self, arm: str, labels: list[str], reference: str = REFERENCE) -> dict:
        """Hits of the arm and the stored reference per label, plus bucket hits and a block interval for the first label."""
        rows = {}
        for label in labels:
            mine = self.score(self.path / "results" / f"t6_{arm}" / f"{label}_main.csv")
            stored_label = "seed0" if label == "bag1" else label
            theirs = self.score(self.path / "results" / reference / f"{stored_label}_main.csv")
            delta = mine["per_user"] - theirs["per_user"]
            rows[label] = {"hits": mine["hits"], "reference_hits": theirs["hits"], "delta_hits": int(delta.sum()),
                           "bucket_hits": mine["bucket_hits"], "reference_bucket_hits": theirs["bucket_hits"],
                           "bucket_truth": mine["bucket_truth"],
                           "block128_ci95_delta_recall": C.block_interval(delta, self.denominators, self.order, BOOTSTRAP_SEED)}
            np.save(OUT / self.name / f"{arm}_{label}_hits.npy", mine["per_user"].astype(np.int32))
        return rows

    def finish(self, result: dict) -> None:
        for directory in (self.path / "results").glob("t6_*"):
            for path in directory.rglob("*.npy"):
                path.unlink()
        C.release_scratch(self.path)
        C.record(OUT / f"{self.name}.json", result)


def near_gate(row: dict) -> bool:
    """T6 Block 3 addition: distance-1 recall must rise and the >128 bucket must not lose hits."""
    return (row["bucket_hits"]["1"] > row["reference_bucket_hits"]["1"]
            and row["bucket_hits"][">128"] >= row["reference_bucket_hits"][">128"])


def run(continue_after_bucket_gate: bool, export_after_confirm_interval: bool) -> None:
    from src.gpu import worlds
    from src.validate_submission import validate

    journal = C.Journal(OUT)
    for name in ("dev", "confirm"):
        (OUT / name).mkdir(exist_ok=True)
    with (C.ROOT / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            receipt = OUT / "dev.json"
            if receipt.exists():
                dev = json.loads(receipt.read_text())
            else:
                case = Case(journal, "dev")
                case.prepare(("near", "attn"))
                screen = {}
                for arm in SCREEN:
                    case.fit(arm, (0,))
                    screen[arm] = case.compare(arm, ["bag1"])["bag1"]
                    journal.status("screened", arm=arm, hits=screen[arm]["hits"], delta_hits=screen[arm]["delta_hits"])
                best = max(SCREEN, key=lambda arm: (screen[arm]["delta_hits"], -SCREEN.index(arm)))
                dev = {"case": "dev", "screen_seed0": screen, "selected": best,
                       "screen_pass": screen[best]["delta_hits"] >= MARGIN_HITS}
                if dev["screen_pass"]:
                    case.fit(best, SEEDS)
                    rows = case.compare(best, ["bag3", *(f"seed{seed}" for seed in SEEDS)])
                    dev["bag3"] = rows
                    dev["gates"] = {"delta": rows["bag3"]["delta_hits"] >= MARGIN_HITS,
                                    "seed_floor": min(rows[f"seed{seed}"]["delta_hits"] for seed in SEEDS) >= SEED_FLOOR,
                                    "near_buckets": near_gate(rows["bag3"]) if "near" in ARMS[best] else True}
                    if "near" in ARMS[best]:
                        case.fit(CONTROL, (0,))
                        dev["shuffled_control_seed0"] = case.compare(CONTROL, ["bag1"], "order_shuffled")["bag1"]
                dev["pass"] = dev["screen_pass"] and all(dev["gates"].values())
                case.finish(dev)
            deviation = None
            if not dev["pass"]:
                bucket_only = dev["screen_pass"] and all(passed for gate, passed in dev["gates"].items() if gate != "near_buckets")
                if not (continue_after_bucket_gate and bucket_only):
                    journal.status("not_promoted", stage="dev", selected=dev["selected"],
                                   screen={arm: row["delta_hits"] for arm, row in dev["screen_seed0"].items()},
                                   gates=dev.get("gates"))
                    return
                deviation = "dev near_buckets gate failed (>128 bucket lost hits); confirm run by explicit user decision"
                journal.status("continuing_after_dev_bucket_gate", selected=dev["selected"], gates=dev["gates"])
            best = dev["selected"]
            receipt = OUT / "confirm.json"
            if receipt.exists():
                confirm = json.loads(receipt.read_text())
            else:
                case = Case(journal, "confirm")
                case.prepare(ARMS[best])
                case.fit(best, SEEDS)
                rows = case.compare(best, ["bag3", *(f"seed{seed}" for seed in SEEDS)])
                confirm = {"case": "confirm", "selected": best, "deviation": deviation, "bag3": rows,
                           "gates": {"delta": rows["bag3"]["delta_hits"] > 0,
                                     "seed_floor": min(rows[f"seed{seed}"]["delta_hits"] for seed in SEEDS) >= SEED_FLOOR,
                                     "block_ci": rows["bag3"]["block128_ci95_delta_recall"][0] > 0}}
                confirm["pass"] = all(confirm["gates"].values())
                case.finish(confirm)
            if not confirm["pass"]:
                interval_only = all(passed for gate, passed in confirm["gates"].items() if gate != "block_ci")
                if not (export_after_confirm_interval and interval_only):
                    journal.status("not_promoted", stage="confirm", selected=best, gates=confirm["gates"],
                                   delta_hits=confirm["bag3"]["bag3"]["delta_hits"])
                    return
                deviation = "; ".join(filter(None, [confirm.get("deviation"), (
                    "confirm block-bootstrap gate failed (interval includes zero); verdict stays not_promoted, "
                    "CSV exported by explicit user decision")]))
                journal.status("exporting_after_confirm_interval_gate", selected=best, gates=confirm["gates"])
            case = Case(journal, "final")
            case.prepare(ARMS[best])
            source = case.fit(best, SEEDS) / "bag3_main.csv"
            errors = validate(str(source))
            if errors:
                raise ValueError(f"export refused: {errors}")
            target = OUT / f"t6_{best}_bag3_main.csv"
            shutil.copy2(source, target)
            export = {"case": "final", "selected": best, "deviation": deviation, "file": str(target.relative_to(C.REPO)),
                      "csv_sha256": worlds.digest(target), "validator_errors": errors, "uploaded": False, "public_score": None}
            case.finish(export)
            journal.status("promoted" if deviation is None else "exported_with_deviation", export=export)
        except Exception as error:
            journal.status("failed", error=repr(error))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "feature-near", "feature-attn", "fit"])
    parser.add_argument("--case", choices=["dev", "confirm", "final"])
    parser.add_argument("--modes", nargs="+", choices=["observed", "shuffled"], default=["observed"])
    parser.add_argument("--arm", choices=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--continue-after-dev-bucket-gate", action="store_true",
                        help="run confirm although only the dev near_buckets gate failed; recorded as a deviation")
    parser.add_argument("--export-after-confirm-interval-gate", action="store_true",
                        help="train on all data and export although only the confirm interval gate failed; recorded as a deviation")
    args = parser.parse_args()
    if args.command == "feature-near":
        feature_near(args.modes)
    elif args.command == "feature-attn":
        feature_attention(C.ROOT / "cases" / args.case)
    elif args.command == "fit":
        fit(args.arm, args.seeds)
    else:
        run(args.continue_after_dev_bucket_gate, args.export_after_confirm_interval_gate)


if __name__ == "__main__":
    main()
