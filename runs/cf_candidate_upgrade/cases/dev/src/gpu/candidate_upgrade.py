from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from src import rerank as R
from src import sim_deploy as S
from src.candidate_expansion import membership
from src.data import N_ITEMS, N_USERS, data_dir, load_test_users, load_train, split
from src.gpu import factors, ordering, stack, worlds
from src.gpu.candidate_frames import (
    ALL_WORLDS,
    MAIN_WORLDS,
    Frame,
    build_world,
    save_array,
)
from src.push_rank_release import edge_boost, recommendations

ROOT = Path("runs/cf_candidate_upgrade")
CONFIRM_SEED = 2026111701
ARMS = ("base", "neural", "order", "union")
ORIGINAL_SHA = "440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5"
STATIC = ["artifacts/item_bge.npy", "artifacts/item_text.npy", "artifacts/item_cat_tokens.npy",
          "artifacts/item_bge_large_rich.npy", "artifacts/review_minilm.npz", "artifacts/item_clip.npy",
          "runs/leaderboard_push_20261114/fashion/item_fashion_siglip.npy",
          "runs/leaderboard_push_20261114/fashion/item_fashion_siglip.json",
          "runs/leaderboard_push_20261114/fashion/text/item_fashion_text.npy",
          "runs/leaderboard_push_20261114/fashion/text/item_fashion_text.json"]


def record(path: Path, value: dict) -> None:
    factors.atomic_write(path, json.dumps(value, indent=2, allow_nan=False))


def space_gate(path: Path, minimum_gib: float) -> None:
    free = shutil.disk_usage(path).free / 2**30
    if free < minimum_gib:
        raise RuntimeError(f"insufficient storage at {path}: {free:.2f} GiB, need {minimum_gib:.2f}")


def initialize(root: Path) -> dict:
    sources = {str(path): worlds.digest(path) for path in sorted(Path("src").rglob("*.py"))}
    sources["scripts/cf_candidate_run.sh"] = worlds.digest(Path("scripts/cf_candidate_run.sh"))
    path = root / "protocol.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["source_sha256"] != sources:
            raise ValueError("source changed; refusing a mixed-source resume")
        for name, checksum in saved["static_sha256"].items():
            if worlds.digest(Path(name)) != checksum:
                raise ValueError(f"static input changed: {name}")
        for name, checksum in saved["data_sha256"].items():
            if worlds.digest(data_dir() / name) != checksum:
                raise ValueError(f"raw data changed: {name}")
        return saved
    space_gate(root, 4)
    if worlds.digest(Path("submission.csv")) != ORIGINAL_SHA:
        raise ValueError("original submission no longer matches the recorded baseline")
    base = [json.loads(Path(model).with_name("summary.json").read_text()) for model in R.VAL_ATTN]
    rt = [json.loads(Path(f"runs/attn2_v1/v_rt_s{s}/summary.json").read_text()) for s in range(3)]
    saved = {"version": 1, "source_sha256": sources, "static_sha256": {p: worlds.digest(Path(p)) for p in STATIC},
             "data_dir": str(data_dir().resolve()), "data_sha256": {p: worlds.digest(data_dir() / p)
             for p in ("train.csv", "train_reviews.jsonl", "test.csv", "item_meta.jsonl")},
             "original_submission_sha256": ORIGINAL_SHA, "public_baseline_user_reported": 0.07931,
             "base_recipes": [{k: entry[k] for k in ("cfg", "best_epoch")} for entry in base],
             "rt_recipes": [{k: entry[k] for k in ("cfg", "best_epoch")} for entry in rt],
             "outer_seeds": {"dev": 0, "confirm": CONFIRM_SEED, "final": None},
             "proposal_topk": 50, "order_radius": 128, "arms": ARMS,
             "selection": "highest dev seed0 full rank411; tie smaller candidate pool then neural/order/union",
             "gate": {"dev_delta_recall": 0.0005, "confirm_delta_positive": True, "worst_seed_hits": -10,
                      "confirm_order_block128_bootstrap_low_positive": True},
             "large_pretrained_models": False, "created": time.time()}
    snapshot = root / "snapshot"
    snapshot.mkdir(exist_ok=True)
    shutil.copytree("src", snapshot / "src", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
    record(path, saved)
    record(root / "preliminary_coverage.json", {"source": "existing s0 candidate arrays and NoID/MI4 top100",
           "candidate_rows": 9162830, "denominator": 123263, "base_candidate_truth_hits": 27901,
           "top50_new_rows": 843253, "top50_new_truth_hits": 1643, "top50_rescued_users": 807,
           "base_oracle20": 0.22631284327008105, "top50_oracle20": 0.23960961521299984,
           "is_trained_recommendation_result": False})
    return saved


def filter_reviews(source: Path, target: Path, observed: pd.DataFrame) -> dict:
    keys = set(worlds.keys(observed.user_id.to_numpy(), observed.item_id.to_numpy()).tolist())
    users, count = set(), 0
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".partial")
    with source.open("rb") as incoming, temporary.open("wb") as outgoing:
        for line in incoming:
            row = json.loads(line)
            key = row["user_id"] * N_ITEMS + row["item_id"]
            if key in keys:
                outgoing.write(line)
                keys.remove(key)
                users.add(row["user_id"])
                count += 1
    if keys:
        raise ValueError("observed reviews missing or duplicated")
    temporary.replace(target)
    return {"file": target.name, "rows": count, "users": len(users), "bytes": target.stat().st_size,
            "sha256": worlds.digest(target)}


def link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() != source.resolve():
            raise ValueError(f"unexpected symlink: {target}")
    elif target.exists():
        raise ValueError(f"refusing to replace existing path: {target}")
    else:
        target.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def prepare_case(root: Path, name: str, protocol: dict) -> Path:
    case = root / "cases" / name
    case.mkdir(parents=True, exist_ok=True)
    scratch = Path("/dev/shm") / ("cf-candidate-" + hashlib.sha256(str(root).encode()).hexdigest()[:12]) / name
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "runs").mkdir(exist_ok=True)
    link(scratch / "runs", case / "runs")
    if not (case / "src").exists():
        shutil.copytree(root / "snapshot/src", case / "src")
    for relative in STATIC:
        link(Path(relative), case / relative)
    target = case / "data"
    target.mkdir(exist_ok=True)
    if not (case / "data.json").exists():
        original = load_train()
        seed = protocol["outer_seeds"][name]
        observed, truth = (original, None) if seed is None else split(original, "random", 0.2, seed)
        observed.to_csv(target / "train.csv", index=False)
        review = filter_reviews(data_dir() / "train_reviews.jsonl", target / "train_reviews.jsonl", observed)
        record(case / "ordering.lock.json", review)
        for file in ("test.csv", "item_meta.jsonl"):
            link(data_dir() / file, target / file)
        if truth is not None:
            evaluation = root / "evaluation"
            evaluation.mkdir(exist_ok=True)
            truth.to_csv(evaluation / f"{name}.csv", index=False)
        record(case / "data.json", {"outer": name, "seed": seed, "observed_rows": len(observed),
                                  "train_sha256": worlds.digest(target / "train.csv"), "reviews": review})
    else:
        saved = json.loads((case / "data.json").read_text())
        if (saved["train_sha256"] != worlds.digest(target / "train.csv")
                or saved["reviews"]["sha256"] != worlds.digest(target / "train_reviews.jsonl")):
            raise ValueError("isolated observed inputs changed")
    return case


def child(case: Path, root: Path, command: str, *args: str) -> None:
    env = {**os.environ, "REC_DATA_DIR": str(case / "data"), "REC_WORLD_LOCK": str(case / "worlds.lock.json"),
           "REC_ORDERING_LOCK": str(case / "ordering.lock.json"), "PYTHONPATH": str(case),
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "8",
           "TOKENIZERS_PARALLELISM": "false"}
    record(root / "status.json", {"state": "running", "case": case.name, "stage": command,
                                 "args": args, "updated": time.time(), "pid": os.getpid()})
    subprocess.run([sys.executable, "-u", "-m", "src.gpu.candidate_upgrade", command, "--root", str(root), *args],
                   cwd=case, env=env, check=True)


def legacy_fit(directory: Path, frames: list[Frame], test: Frame, threads: int) -> np.ndarray:
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"seed{s}.npy" for s in stack.SEEDS]
    complete = directory / "complete.json"
    if complete.exists():
        saved = json.loads(complete.read_text())
        if any(worlds.digest(directory / name) != sha for name, sha in saved.items()):
            raise ValueError("legacy prediction changed")
        return np.mean([np.load(path) for path in paths], axis=0)
    count = sum(len(frame) for frame in frames)
    values = np.empty((count, len(test.names)), np.float32)
    labels = np.empty(count, np.float32)
    offset = 0
    for frame in frames:
        for start in range(0, len(frame), stack.CHUNK):
            stop = min(start + stack.CHUNK, len(frame))
            values[offset + start:offset + stop] = frame.values(slice(start, stop), None, False)
        labels[offset:offset + len(frame)] = frame.label
        offset += len(frame)
    matrix = xgb.QuantileDMatrix(values, label=labels, feature_names=test.names, max_bin=255, nthread=threads)
    del values, labels
    gc.collect()
    artifacts = []
    for seed, prediction in zip(stack.SEEDS, paths):
        model_path = directory / f"seed{seed}.ubj"
        if not model_path.exists():
            model = xgb.train({**S.XGB_PARAMS, "seed": seed, "nthread": threads}, matrix, 500,
                              callbacks=[stack.Progress(seed)])
            stack.save_bytes(model_path, bytes(model.save_raw(raw_format="ubj")))
        else:
            model = xgb.Booster()
            model.load_model(model_path)
        raw = stack.predict(model, test, None, None, threads)
        stack.check_probabilities(raw, "legacy")
        save_array(prediction, raw)
        artifacts.extend([model_path, prediction])
        del model, raw
    del matrix
    gc.collect()
    record(complete, {path.name: worlds.digest(path) for path in artifacts})
    return np.mean([np.load(path) for path in paths], axis=0)


def fit_arm(arm: str, mode: str, seeds: list[int], threads: int) -> None:
    import catboost

    directory = Path("results") / f"{arm}_{mode}"
    directory.mkdir(parents=True, exist_ok=True)
    for world in ALL_WORLDS:
        frame_path = S.fpath(world)
        receipt = json.loads((frame_path / "complete.json").read_text())
        if receipt["world_identity"] != worlds.verify(world):
            raise ValueError("reranker input has a different observed world")
        for name, checksum in receipt["files"].items():
            if worlds.digest(frame_path / name) != checksum:
                raise ValueError("reranker candidate or feature identity changed")
    test = Frame("test", arm, mode)
    frames = [Frame(world, arm, mode) for world in MAIN_WORLDS]
    spec = {"arm": arm, "mode": mode, "names": test.names,
            "frames": {world: worlds.digest(S.fpath(world) / "complete.json") for world in ALL_WORLDS}}
    stack.check_spec(directory, spec)
    for seed in seeds:
        stack.fit_xgboost(directory, seed, frames, test, None, threads)
    cat_dir = directory / "cat"
    cat_dir.mkdir(exist_ok=True)
    cat_path = stack.fit_catboost(cat_dir, frames, test, None, threads, catboost)
    del frames
    gc.collect()
    legacy = []
    for name, worlds_used in (("aug123", ("s0", "s1", "s2", "s3")), ("aug12_rt", MAIN_WORLDS)):
        train_frames = [Frame(world, arm, mode, name) for world in worlds_used]
        target = Frame("test", arm, mode, name)
        legacy.append(legacy_fit(directory / name, train_frames, target, threads))
        del train_frames, target
        gc.collect()
    count = len(seeds)
    cat = np.load(cat_path)
    xgb_predictions = [np.load(directory / f"seed{s}_0.npy") for s in seeds]
    main = .5 * np.mean(xgb_predictions, axis=0) + .5 * cat
    full = load_train()
    expected = .25 * np.bincount(full.item_id, minlength=N_ITEMS)
    boost = edge_boost(full)
    if not np.isfinite(boost).all():
        raise ValueError("invalid edge calibration")
    cohort = load_test_users()
    legacy_ranks = [pd.Series(raw).groupby(test.user).rank(pct=True).to_numpy() for raw in legacy]
    for label, raw in [(f"bag{count}", main), *((f"seed{s}", .5 * pred + .5 * cat) for s, pred in zip(seeds, xgb_predictions))]:
        ranks = [pd.Series(raw).groupby(test.user).rank(pct=True).to_numpy(), *legacy_ranks]
        table = recommendations(raw, ranks, test.user, test.item, cohort, expected, boost, 4)
        table.to_csv(directory / f"{label}_full.csv", index=False)
        calibrated = R.calibrate(raw.astype(np.float64), test.item, expected, .15)
        top = pd.DataFrame({"user": test.user, "item": test.item, "score": calibrated})
        top = top.sort_values(["user", "score", "item"], ascending=[True, False, True]).groupby("user").head(20)
        strings = top.groupby("user").item.apply(lambda v: " ".join(map(str, v)))
        pd.DataFrame({"user_id": cohort, "item_id": strings.reindex(cohort).to_numpy()}).to_csv(directory / f"{label}_main.csv", index=False)
    save_array(directory / "candidate_user.npy", test.user)
    save_array(directory / "candidate_item.npy", test.item)
    save_array(directory / "candidate_new.npy", np.load(test.directory / "flags.npy", mmap_mode="r")[test.rows, 4].astype(bool))
    outputs = [directory / f"bag{count}_{part}.csv" for part in ("main", "full")]
    record(directory / f"bag{count}.json", {"seeds": seeds, "rows": len(test), "names": test.names,
                                         "outputs": {p.name: worlds.digest(p) for p in outputs}})


def table_hits(path: Path, truth: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    table = pd.read_csv(path, dtype={"item_id": str}).sort_values("user_id")
    if not np.array_equal(table.user_id.to_numpy(), np.arange(N_USERS)):
        raise ValueError("prediction must cover each user once")
    top = np.array([[int(i) for i in row.split()] for row in table.item_id], dtype=np.int32)
    if top.shape != (N_USERS, 20) or np.any((top < 0) | (top >= N_ITEMS)) or np.any(np.diff(np.sort(top, axis=1), axis=1) == 0):
        raise ValueError("invalid Top20 prediction")
    truth_keys = np.sort(worlds.keys(truth.user_id.to_numpy(), truth.item_id.to_numpy()))
    hit = membership(truth_keys, worlds.keys(np.arange(N_USERS)[:, None], top))
    return hit.sum(axis=1).astype(np.int32), top


def evaluate(root: Path, case: Path, arm: str, mode: str, seeds: list[int]) -> dict:
    truth = pd.read_csv(root / "evaluation" / f"{case.name}.csv")
    denominator = int(np.minimum(np.bincount(truth.user_id, minlength=N_USERS), 20).sum())
    directory = case / "results" / f"{arm}_{mode}"
    user, item, novel = (np.load(directory / f"candidate_{name}.npy", mmap_mode="r") for name in ("user", "item", "new"))
    keys = worlds.keys(user, item)
    truth_keys = np.sort(worlds.keys(truth.user_id.to_numpy(), truth.item_id.to_numpy()))
    in_truth = membership(truth_keys, keys)
    counts = np.bincount(user[in_truth], minlength=N_USERS)
    result = {"arm": arm, "mode": mode, "rows": len(user), "denominator": denominator,
              "candidate_truth_hits": int(in_truth.sum()), "oracle20": float(np.minimum(counts, 20).sum() / denominator),
              "new_candidate_truth_hits": int((in_truth & novel).sum()), "scores": {}}
    for label in [f"bag{len(seeds)}", *(f"seed{s}" for s in seeds)]:
        for component in ("main", "full"):
            hits, top = table_hits(directory / f"{label}_{component}.csv", truth)
            save_array(directory / f"{label}_{component}_hits.npy", hits)
            top_keys = worlds.keys(np.arange(N_USERS)[:, None], top)
            added = membership(keys[novel], top_keys)
            added_hits = membership(truth_keys, top_keys) & added
            result["scores"][f"{label}_{component}"] = {"hits": int(hits.sum()), "recall20": float(hits.sum() / denominator),
                "new_top20": int(added.sum()), "new_top20_hits": int(added_hits.sum())}
    observed = pd.read_csv(case / "data/train.csv")
    history_lengths = np.bincount(observed.user_id, minlength=N_USERS)
    popularity = np.bincount(observed.item_id, minlength=N_ITEMS)
    hits, top = table_hits(directory / f"bag{len(seeds)}_full.csv", truth)
    top_hit = membership(truth_keys, worlds.keys(np.arange(N_USERS)[:, None], top))
    result["history_buckets"] = {f"{lo}-{hi}": int(hits[(history_lengths >= lo) & (history_lengths <= hi)].sum())
                                 for lo, hi in ((0, 5), (6, 10), (11, 20), (21, N_ITEMS))}
    result["item_frequency_buckets"] = {f"{lo}-{hi}": int((top_hit & (popularity[top] >= lo) & (popularity[top] <= hi)).sum())
                                       for lo, hi in ((0, 5), (6, 15), (16, 50), (51, N_USERS))}
    record(directory / f"evaluation_bag{len(seeds)}.json", result)
    return result


def comparison(root: Path, selected: str) -> dict:
    summaries = {}
    seed_deltas = []
    for case in ("dev", "confirm"):
        directory = root / "cases" / case / "results"
        baseline = json.loads((directory / "base_observed/evaluation_bag3.json").read_text())
        candidate = json.loads((directory / f"{selected}_observed/evaluation_bag3.json").read_text())
        delta = candidate["scores"]["bag3_full"]["hits"] - baseline["scores"]["bag3_full"]["hits"]
        paired = [candidate["scores"][f"seed{s}_full"]["hits"] - baseline["scores"][f"seed{s}_full"]["hits"] for s in stack.SEEDS]
        seed_deltas.extend(paired)
        summaries[case] = {"baseline": baseline, "candidate": candidate, "delta_hits": delta,
                           "delta_recall": delta / baseline["denominator"], "paired_seed_delta_hits": paired}
    case = root / "cases/confirm"
    reviews = [json.loads(line)["user_id"] for line in (case / "data/train_reviews.jsonl").open()]
    users, first = np.unique(reviews, return_index=True)
    ordered = users[np.argsort(first, kind="stable")]
    directory = case / "results"
    delta = (np.load(directory / f"{selected}_observed/bag3_full_hits.npy")
             - np.load(directory / "base_observed/bag3_full_hits.npy"))[ordered]
    truth = pd.read_csv(root / "evaluation/confirm.csv")
    denominators = np.minimum(np.bincount(truth.user_id, minlength=N_USERS), 20)[ordered]
    blocks = np.arange(0, len(ordered), 128)
    block_hits = np.add.reduceat(delta, blocks)
    block_den = np.add.reduceat(denominators, blocks)
    rng = np.random.default_rng(20261117)
    bootstrap = np.empty(10000)
    for index in range(len(bootstrap)):
        chosen = rng.integers(0, len(blocks), len(blocks))
        bootstrap[index] = block_hits[chosen].sum() / block_den[chosen].sum()
    interval = np.quantile(bootstrap, [.025, .975]).tolist()
    gates = {"dev": summaries["dev"]["delta_recall"] >= .0005,
             "confirm": summaries["confirm"]["delta_hits"] > 0,
             "seed_floor": min(seed_deltas) >= -10, "block_ci": interval[0] > 0}
    result = {"selected": selected, "cases": summaries, "confirm_block128_ci95": interval, "gates": gates,
              "promote": all(gates.values()), "status": "promoted" if all(gates.values()) else "not_promoted",
              "public_score": None, "limitations": ["same-data resplit", "dev model selection", "competition-only ordering"]}
    record(root / "comparison.json", result)
    return result


def cleanup_case(root: Path, case: Path, pruned: dict) -> None:
    scratch = (case / "runs").resolve().parent
    if scratch.parent.name != "cf-candidate-" + hashlib.sha256(str(root).encode()).hexdigest()[:12]:
        raise ValueError("refusing unowned scratch cleanup")
    for relative in pruned:
        path = case / relative
        if path.suffix != ".npy" or ".." in Path(relative).parts or Path(relative).is_absolute():
            raise ValueError("invalid regenerable artifact path")
        path.unlink(missing_ok=True)
    if scratch.exists():
        shutil.rmtree(scratch)


def run(root: Path, threads: int) -> None:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = initialize(root)
        selected = None
        for name in ("dev", "confirm", "final"):
            finished = root / "cases" / name / "finished.json"
            if finished.exists():
                saved = json.loads(finished.read_text())
                selected = saved["selected"]
                for relative, checksum in saved["outputs"].items():
                    if worlds.digest(root / "cases" / name / relative) != checksum:
                        raise ValueError("finished experiment output changed")
                cleanup_case(root, finished.parent, saved["pruned_regenerable_arrays"])
                continue
            case = prepare_case(root, name, protocol)
            child(case, root, "worker-init")
            for world in ALL_WORLDS:
                space_gate(root, .8)
                space_gate(case / "runs", 7)
                child(case, root, "worker-frame", "--world", world, *(["--shuffled"] if name == "dev" else []))
            if name == "dev":
                screen = []
                for arm in ARMS:
                    child(case, root, "worker-fit", "--arm", arm, "--seeds", "0", "--threads", str(threads))
                    screen.append(evaluate(root, case, arm, "observed", [0]))
                candidates = [row for row in screen if row["arm"] != "base"]
                selected = min(candidates, key=lambda row: (-row["scores"]["bag1_full"]["hits"], row["rows"], ARMS.index(row["arm"])))["arm"]
                record(root / "selection.json", {"selected": selected, "screen": screen, "confirm_seed": CONFIRM_SEED})
                for mode in ("none", "shuffled"):
                    child(case, root, "worker-fit", "--arm", selected, "--mode", mode, "--seeds", "0", "--threads", str(threads))
                    evaluate(root, case, selected, mode, [0])
            else:
                selected = json.loads((root / "selection.json").read_text())["selected"]
            for arm in (("base", selected) if name != "final" else (selected,)):
                child(case, root, "worker-fit", "--arm", arm, "--seeds", "0", "1", "2", "--threads", str(threads))
                if name != "final":
                    evaluate(root, case, arm, "observed", [0, 1, 2])
            if name == "confirm":
                comparison(root, selected)
            if name == "final":
                source = case / "results" / f"{selected}_observed/bag3_full.csv"
                from src.validate_submission import validate
                errors = validate(str(source))
                if errors or worlds.digest(Path("submission.csv")) != ORIGINAL_SHA:
                    raise ValueError(f"submission export refused: {errors}")
                shutil.copy2(source, root / "submission.csv")
                result = json.loads((root / "comparison.json").read_text())
                record(root / "export.json", {"selected": selected, "status": result["status"], "public_score": None,
                       "csv_sha256": worlds.digest(root / "submission.csv"), "users": N_USERS, "items_per_user": 20,
                       "validator_errors": errors, "original_submission_sha256": worlds.digest(Path("submission.csv")),
                       "uploaded": False})
            pruned = {str(p.relative_to(case)): worlds.digest(p) for p in (case / "results").rglob("*.npy")
                      if not p.name.endswith("_hits.npy")}
            outputs = {str(p.relative_to(case)): worlds.digest(p) for p in (case / "results").rglob("*")
                       if p.is_file() and str(p.relative_to(case)) not in pruned}
            record(case / "finished.json", {"case": name, "selected": selected, "time": time.time(),
                                          "outputs": outputs, "pruned_regenerable_arrays": pruned})
            cleanup_case(root, case, pruned)
        record(root / "status.json", {"state": "completed", "exit_code": 0, "selected": selected, "updated": time.time()})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run", "worker-init", "worker-frame", "worker-fit"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--world", choices=ALL_WORLDS)
    parser.add_argument("--arm", choices=ARMS, default="base")
    parser.add_argument("--mode", choices=["observed", "shuffled", "none"], default="observed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--shuffled", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        try:
            run(args.root, args.threads)
        except BlockingIOError:
            raise
        except Exception as error:
            record(args.root / "status.json", {"state": "failed", "error": repr(error), "updated": time.time(), "exit_code": 1})
            raise
    elif args.command == "worker-init":
        identity = {world: worlds.identity(world) for world in ALL_WORLDS}
        if worlds.LOCK.exists() and json.loads(worlds.LOCK.read_text()) != identity:
            raise ValueError("private world lock changed")
        record(worlds.LOCK, identity)
        ordering.verify_reviews()
    elif args.command == "worker-frame":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this experiment")
        torch.set_num_threads(4)
        build_world(args.world, json.loads((args.root / "protocol.json").read_text()), args.shuffled, torch.device("cuda"))
    elif args.command == "worker-fit":
        fit_arm(args.arm, args.mode, args.seeds, args.threads)


if __name__ == "__main__":
    main()
