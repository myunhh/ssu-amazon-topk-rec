from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src import boost_cv as B
from src import rerank as R
from src.context_export import verify
from src.data import N_USERS
from src.gpu import ordering, stack, worlds

ROOT = Path("runs/gpu_ladder/hillclimb_07931")
OUTPUT = Path("submission_improved.csv")
BASE_SHA = "440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5"
ORIGINALS = (Path("submission.csv"), Path("submissions/ordering_rank411.csv"))
ARMS = {"pair": "rank:pairwise", "ndcg": "rank:ndcg"}
CAT_FRACTIONS = (0.25, 0.5, 0.75)
ALPHAS = (0.1, 0.25, 0.5)
ROUNDS = 1000
THREADS = 16
PARAMS = {
    "tree_method": "hist", "device": "cpu", "max_depth": 5, "eta": 0.03,
    "max_bin": 255, "lambda": 10.0, "min_child_weight": 5.0,
    "colsample_bytree": 0.8, "subsample": 1.0,
    "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 25,
    "lambdarank_normalization": True, "lambdarank_score_normalization": True,
    "nthread": THREADS,
}
SOURCES = (
    "src/gpu/hillclimb.py", "src/gpu/stack.py", "src/gpu/worlds.py", "src/gpu/ordering.py",
    "src/world_rerank.py", "src/sim_deploy.py", "src/boost_cv.py", "src/rerank.py",
    "src/push_rank_release.py", "src/context_export.py", "src/validate_submission.py", "src/data.py",
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_once(path: Path, value: dict) -> None:
    if path.exists():
        if load_json(path) != value:
            raise ValueError(f"immutable artifact differs: {path}")
        return
    stack.save_bytes(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


def array_once(path: Path, values: np.ndarray) -> str:
    if path.exists():
        if not np.array_equal(np.load(path, mmap_mode="r"), values):
            raise ValueError(f"immutable predictions differ: {path}")
    else:
        stack.save_npy(path, values)
    return worlds.digest(path)


def log(phase: str, decision: str, why: str, evidence: Path, result: str) -> None:
    path = ROOT / "decision.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    cells = (datetime.now(UTC).isoformat(), phase, decision, why, str(evidence), result)
    with path.open("a") as handle:
        if handle.tell() == 0:
            handle.write("ts\tphase\tdecision\twhy\tevidence\tresult\n")
        handle.write("\t".join(cell.replace("\t", " ").replace("\n", " ") for cell in cells) + "\n")
    print(json.dumps({"phase": phase, "decision": decision, "result": result, "evidence": str(evidence)}), flush=True)


def capacity(training: bool = False) -> None:
    free = shutil.disk_usage(Path.cwd()).free
    if free < 4 * 1024**3:
        raise RuntimeError(f"need 4 GiB free disk; have {free / 1024**3:.2f}; no files deleted")
    if training:
        fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available = int(fields["MemAvailable"].split()[0]) * 1024
        if available < 24 * 1024**3:
            raise RuntimeError(f"need 24 GiB available RAM; have {available / 1024**3:.2f}")


def original_digests() -> dict:
    result = {str(path): worlds.digest(path) for path in ORIGINALS}
    if any(value != BASE_SHA for value in result.values()):
        raise ValueError("the reported 0.07931 submission changed; refusing to overwrite it")
    return result


def baseline_identity() -> dict:
    result = {}
    for deployment in (False, True):
        directory = stack.run_dir("ordering", deployment)
        stack.finished("ordering", deployment)
        for name in ("spec.json", "completion.json"):
            path = directory / name
            result[str(path)] = worlds.digest(path)
    for name in stack.LEGACY:
        path = stack.S.SIM / f"test_raw_count{stack.COUNT_FACTOR}_{name}.npy"
        result[str(path)] = worlds.digest(path)
    return result


def versions() -> dict:
    return {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "xgboost", "catboost")}


def partitions(rank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if rank.ndim != 1 or not np.array_equal(np.sort(rank), np.arange(len(rank))):
        raise ValueError("ordering must rank every user exactly once")
    blocks = rank // 128
    unique = np.unique(blocks)
    shuffled = np.random.default_rng(20261117).permutation(unique)
    tune = np.isin(blocks, shuffled[:int(0.6 * len(unique))])
    if not tune.any() or tune.all():
        raise ValueError("both tuning and confirmation users are required")
    return tune, blocks


def metric(hits: np.ndarray, den: np.ndarray, users: np.ndarray | None = None) -> dict:
    if hits.shape != den.shape or np.any(hits < 0) or np.any(hits > den):
        raise ValueError("invalid per-user hit counts")
    numerator = int(hits.sum() if users is None else hits[users].sum())
    denominator = int(den.sum() if users is None else den[users].sum())
    if denominator <= 0:
        raise ValueError("empty evaluation denominator")
    return {"hits": numerator, "denominator": denominator, "recall": numerator / denominator}


def evaluate(raw: np.ndarray, frame: stack.Frame, users: np.ndarray | None = None) -> np.ndarray:
    stack.check_probabilities(raw, "ranking blend")
    if raw.shape != frame.label.shape:
        raise ValueError("predictions do not match candidate rows")
    if users is None:
        return stack.evaluate(raw, frame)
    ev = stack.outer_eval()
    calibrated = R.calibrate(raw, frame.item, ev["expected"], 0.15)
    rows = users[frame.user]
    table = pd.DataFrame({"user": frame.user[rows], "item": frame.item[rows], "label": frame.label[rows]})
    return B.hits_of(table, calibrated[rows], ev["expected"], gamma=0)


def preflight() -> dict:
    prefix = os.environ.get("CONDA_PREFIX")
    if not prefix or not Path(sys.executable).resolve().is_relative_to(Path(prefix).resolve()):
        raise RuntimeError("run with the active Anaconda environment's Python")
    capacity()
    baseline = baseline_identity()
    originals = original_digests()
    spec = load_json(stack.run_dir("ordering", False) / "spec.json")
    frame = stack.Frame("s0", [Path(path) for path in spec["roots"]])
    stack.verify_target(frame)
    if frame.names != spec["features"] or any(spec["inputs"].get(p) != h for p, h in frame.digests.items()):
        raise ValueError("baseline s0 features changed")
    reviews = ordering.verify_reviews()
    index = ordering.world_index(reviews, "s0", "observed")
    tune, blocks = partitions(index.rank)
    world_ids = {world: worlds.verify(world) for world in worlds.WORLDS}
    ev = stack.outer_eval()
    raw = anchor(0.5, False)
    hits = evaluate(raw, frame)
    measured = metric(hits, ev["den"])
    if measured["hits"] != 9298 or measured["denominator"] != 123263:
        raise ValueError(f"baseline does not reproduce: {measured}")
    protocol = {
        "schema": 1, "baseline_label": "ordering", "public_score": 0.07931,
        "public_score_source": "user report, 2026-11-17", "originals": originals,
        "baseline_files": baseline, "worlds": world_ids, "versions": versions(),
        "conda_prefix": prefix, "python": sys.version.split()[0],
        "roots": spec["roots"], "features": spec["features"],
        "tune_users": tune.tolist(), "blocks": blocks.tolist(),
        "params": PARAMS, "rounds": ROUNDS, "arms": ARMS,
        "cat_fractions": list(CAT_FRACTIONS), "alphas": list(ALPHAS),
        "gates": {"total_hits": 50, "confirmation_hits": 15, "confirmation_parity": 0, "seed_hits": -10},
        "bootstrap_seed": 20261117, "bootstrap_trials": 2000,
    }
    write_once(ROOT / "protocol.json", protocol)
    checksum = array_once(ROOT / "baseline_hits.npy", hits)
    report = {
        "metric": measured, "public_score": 0.07931, "public_score_source": protocol["public_score_source"],
        "tuning": metric(hits, ev["den"], tune), "confirmation": metric(hits, ev["den"], ~tune),
        "tuning_users": int(tune.sum()), "confirmation_users": int((~tune).sum()),
        "baseline_hits_sha256": checksum, "protocol_sha256": worlds.digest(ROOT / "protocol.json"),
        "originals": originals, "errors": 0,
    }
    write_once(ROOT / "baseline.json", report)
    print(json.dumps(report), flush=True)
    log("preflight", "froze baseline and user blocks", "compare against the actual 0.07931 artifact", ROOT / "baseline.json", "PASS")
    return protocol


def protocol() -> dict:
    saved = load_json(ROOT / "protocol.json")
    baseline = load_json(ROOT / "baseline.json")
    if worlds.digest(ROOT / "protocol.json") != baseline["protocol_sha256"]:
        raise ValueError("protocol changed after preflight")
    if worlds.digest(ROOT / "baseline_hits.npy") != baseline["baseline_hits_sha256"]:
        raise ValueError("baseline hit vector changed")
    if saved["versions"] != versions() or saved["originals"] != original_digests():
        raise ValueError("runtime or baseline submission changed")
    if saved["baseline_files"] != baseline_identity():
        raise ValueError("baseline fit or legacy predictions changed")
    if saved["params"] != PARAMS or saved["rounds"] != ROUNDS or saved["arms"] != ARMS:
        raise ValueError("experiment recipe changed")
    return saved


def freeze_source() -> None:
    write_once(ROOT / "source.json", {path: worlds.digest(Path(path)) for path in SOURCES})


def anchor(fraction: float, deployment: bool) -> np.ndarray:
    directory = stack.run_dir("ordering", deployment)
    bag = np.load(directory / "raw_0.npy", mmap_mode="r")
    cat = np.load(directory / f"raw_it{stack.ITERATIONS}.npy", mmap_mode="r")
    raw = (1 - fraction) * bag + fraction * cat
    stack.check_probabilities(raw, "anchor")
    return raw


class RankAnchor:
    def __init__(self, values: np.ndarray, users: np.ndarray):
        if values.ndim != 1 or values.shape != users.shape or not np.isfinite(values).all():
            raise ValueError("invalid anchor shape or values")
        self.values, self.users = values, users
        self.percentile = self.ranks(values)
        self.sorted_values = values[np.lexsort((values, users))]

    def ranks(self, scores: np.ndarray) -> np.ndarray:
        if scores.shape != self.values.shape or not np.isfinite(scores).all():
            raise ValueError("invalid relevance scores")
        return pd.Series(scores).groupby(self.users, sort=False).rank(pct=True).to_numpy()

    def blend(self, percentile: np.ndarray, alpha: float) -> np.ndarray:
        if percentile.shape != self.values.shape or not np.isfinite(percentile).all() or not 0 <= alpha <= 1:
            raise ValueError("invalid ranking mixture")
        if alpha == 0:
            return self.values
        combined = (1 - alpha) * self.percentile + alpha * percentile
        order = np.lexsort((combined, self.users))
        result = np.empty_like(self.values)
        result[order] = self.sorted_values
        return result


class GroupedIterator(xgb.DataIter):
    def __init__(self, frames: Sequence[stack.Frame], metadata: np.ndarray, names: list[str], chunk: int = 500_000):
        super().__init__(release_data=True)
        self.frames, self.metadata, self.names = frames, metadata, names
        self.position = 0
        self.batches: list[tuple[int, int, int]] = []
        self.stats = []
        if chunk < 1:
            raise ValueError("chunk must be positive")
        for index, frame in enumerate(frames):
            user = frame.user
            if frame.label is None or len(user) == 0 or frame.label.shape != user.shape:
                raise ValueError("ranking needs aligned, nonempty labels")
            if not np.issubdtype(user.dtype, np.integer) or np.any(user[1:] < user[:-1]) or user[0] < 0 or user[-1] >= N_USERS:
                raise ValueError("ranking users must be sorted valid integer IDs")
            if not np.isin(frame.label, (0, 1)).all():
                raise ValueError("ranking labels must be binary")
            bounds = np.r_[0, np.flatnonzero(user[1:] != user[:-1]) + 1, len(user)]
            start = 0
            while start < len(user):
                stop = int(bounds[np.searchsorted(bounds, start + chunk, side="right") - 1])
                if stop == start:
                    stop = int(bounds[np.searchsorted(bounds, start, side="right")])
                self.batches.append((index, start, stop))
                start = stop
            self.stats.append({"world": frame.world, "rows": len(user), "groups": len(bounds) - 1,
                               "positives": int(frame.label.sum())})

    def reset(self) -> None:
        self.position = 0

    def next(self, input_data) -> bool:
        if self.position == len(self.batches):
            return False
        index, start, stop = self.batches[self.position]
        frame = self.frames[index]
        rows = slice(start, stop)
        qid = np.asarray(frame.user[rows], dtype=np.uint32) + index * N_USERS
        input_data(data=frame.values(rows, self.metadata, False), label=frame.label[rows],
                   qid=qid, feature_names=self.names)
        self.position += 1
        return True


class Progress(xgb.callback.TrainingCallback):
    def __init__(self, arm: str, seed: int, deployment: bool):
        self.arm, self.seed, self.deployment = arm, seed, deployment
        self.start = time.monotonic()

    def after_iteration(self, model, epoch, evals_log):
        if epoch == 0 or (epoch + 1) % 100 == 0:
            print(json.dumps({"arm": self.arm, "seed": self.seed, "deployment": self.deployment,
                              "round": epoch + 1, "seconds": round(time.monotonic() - self.start, 2)}), flush=True)
        return False


def verify_receipt(directory: Path, name: str = "completion.json") -> dict:
    receipt = load_json(directory / name)
    for path, checksum in receipt["files"].items():
        if not stack.matches(directory / path, checksum):
            raise ValueError(f"sealed artifact changed: {directory / path}")
    return receipt


def seal(directory: Path, files: Sequence[str], **fields) -> dict:
    receipt = {**fields, "files": {name: worlds.digest(directory / name) for name in files}}
    write_once(directory / "completion.json", receipt)
    return receipt


def fit_many(work: Sequence[tuple[str, int]], deployment: bool, saved: dict) -> tuple[stack.Frame, dict]:
    freeze_source()
    capacity()
    roots = [Path(path) for path in saved["roots"]]
    frames, target = stack.load_frames(roots, deployment)
    baseline_spec = load_json(stack.run_dir("ordering", deployment) / "spec.json")
    for frame in (*frames, target):
        if frame.names != saved["features"] or any(baseline_spec["inputs"].get(p) != h for p, h in frame.digests.items()):
            raise ValueError(f"candidate features changed: {frame.world}")
    if not deployment:
        stack.verify_target(target)
    metadata = stack.root_metadata(deployment)
    if hashlib.sha256(np.ascontiguousarray(metadata).tobytes()).hexdigest() != baseline_spec["metadata_sha256"]:
        raise ValueError("root metadata changed")
    inputs = {path: checksum for frame in (*frames, target) for path, checksum in frame.digests.items()}
    identity = {
        "protocol_sha256": worlds.digest(ROOT / "protocol.json"),
        "source_sha256": worlds.digest(ROOT / "source.json"),
        "inputs": inputs, "features": target.names, "metadata_sha256": baseline_spec["metadata_sha256"],
        "worlds": {frame.world: worlds.verify(frame.world) for frame in (*frames, target)},
    }
    mode = "deployment" if deployment else "validation"
    pending, paths = [], {}
    for arm, seed in work:
        if arm not in ARMS or seed not in stack.SEEDS:
            raise ValueError("unknown fixed ranking recipe")
        directory = ROOT / "models" / mode / f"{arm}_seed{seed}"
        spec = {**identity, "params": {**PARAMS, "objective": ARMS[arm], "seed": seed}, "rounds": ROUNDS}
        write_once(directory / "spec.json", spec)
        paths[(arm, seed)] = directory / "relevance.npy"
        if (directory / "completion.json").exists():
            verify_receipt(directory)
        else:
            pending.append((arm, seed, directory, spec))
    if pending:
        capacity(training=True)
        iterator = GroupedIterator(frames, metadata, target.names)
        print(json.dumps({"event": "matrix", "mode": mode, "sampling": iterator.stats, "features": len(target.names)}), flush=True)
        matrix = xgb.QuantileDMatrix(iterator, max_bin=PARAMS["max_bin"], nthread=THREADS)
        for arm, seed, directory, spec in pending:
            capacity(training=True)
            started = time.monotonic()
            model = xgb.train(spec["params"], matrix, num_boost_round=ROUNDS,
                              callbacks=[Progress(arm, seed, deployment)])
            raw = np.empty(len(target), np.float32)
            for start in range(0, len(target), stack.CHUNK):
                rows = slice(start, min(start + stack.CHUNK, len(target)))
                raw[rows] = model.inplace_predict(target.values(rows, metadata, True))
            if not np.isfinite(raw).all():
                raise ValueError("nonfinite ranking prediction")
            sample = np.linspace(0, len(target) - 1, min(2048, len(target)), dtype=np.int64)
            stack.save_bytes(directory / "model.ubj", bytes(model.save_raw(raw_format="ubj")))
            loaded = xgb.Booster(model_file=directory / "model.ubj")
            loaded.set_param({"nthread": THREADS})
            replay = loaded.inplace_predict(target.values(sample, metadata, True))
            if not np.array_equal(replay, raw[sample]):
                raise ValueError("saved ranking model does not reproduce inference")
            stack.save_npy(directory / "relevance.npy", raw)
            seal(directory, ("spec.json", "model.ubj", "relevance.npy"),
                 sampling=iterator.stats, prediction_rows=len(raw), replay_rows=len(sample), replay_max_error=0.0,
                 seconds=round(time.monotonic() - started, 3), rounds=model.num_boosted_rounds(), errors=0)
            log("fit", f"trained {mode} {arm} seed{seed}", "compare user-group ranking with pointwise classification",
                directory / "completion.json", "completed")
            del model, loaded, raw
            gc.collect()
        del matrix, iterator
        gc.collect()
    stack.check_unchanged((*frames, target))
    return target, paths


def choose_cat(rows: Sequence[dict]) -> float:
    return min(rows, key=lambda row: (-row["metric"]["hits"], abs(row["cat_fraction"] - 0.5), row["cat_fraction"]))["cat_fraction"]


def choose_ranking(rows: Sequence[dict], anchor_hits: int, fraction: float) -> dict:
    winner = min(rows, key=lambda row: (-row["metric"]["hits"], row["alpha"], list(ARMS).index(row["arm"])))
    if winner["metric"]["hits"] < anchor_hits + 10:
        return {"arm": "anchor", "alpha": 0.0, "cat_fraction": fraction}
    return {"arm": winner["arm"], "alpha": winner["alpha"], "cat_fraction": fraction}


def search() -> None:
    saved = protocol()
    freeze_source()
    if (ROOT / "search" / "completion.json").exists():
        verify_receipt(ROOT / "search")
        print(json.dumps(load_json(ROOT / "search" / "selection.json")), flush=True)
        return
    frame, paths = fit_many([(arm, 0) for arm in ARMS], False, saved)
    tune = np.asarray(saved["tune_users"], dtype=bool)
    den = stack.outer_eval()["den"]
    cat_rows = []
    for fraction in CAT_FRACTIONS:
        raw = anchor(fraction, False)
        cat_rows.append({"cat_fraction": fraction, "metric": metric(evaluate(raw, frame, tune), den, tune)})
    fraction = choose_cat(cat_rows)
    fixed = RankAnchor(anchor(fraction, False), frame.user)
    anchor_hits = next(row["metric"]["hits"] for row in cat_rows if row["cat_fraction"] == fraction)
    rank_rows = []
    for arm in ARMS:
        percentile = fixed.ranks(np.load(paths[(arm, 0)], mmap_mode="r"))
        for alpha in ALPHAS:
            raw = fixed.blend(percentile, alpha)
            row = {"arm": arm, "alpha": alpha, "metric": metric(evaluate(raw, frame, tune), den, tune)}
            rank_rows.append(row)
            print(json.dumps({"tuning": row}), flush=True)
    choice = choose_ranking(rank_rows, anchor_hits, fraction)
    directory = ROOT / "search"
    write_once(directory / "results.json", {"cat": cat_rows, "ranking": rank_rows, "errors": 0,
                                            "confirmation_scores_computed": False})
    write_once(directory / "selection.json", choice)
    seal(directory, ("results.json", "selection.json"), protocol_sha256=worlds.digest(ROOT / "protocol.json"),
         source_sha256=worlds.digest(ROOT / "source.json"))
    log("search", f"selected {choice}", "highest tuning hits with a fixed ten-hit ranking margin",
        directory / "results.json", "frozen for confirmation")


def promotion_gates(hits: np.ndarray, base: np.ndarray, confirm: np.ndarray, seed_hits: Sequence[np.ndarray]) -> dict:
    if hits.shape != base.shape or confirm.shape != base.shape:
        raise ValueError("unaligned paired evaluation")
    diff = hits.astype(np.int64) - base.astype(np.int64)
    users = np.arange(len(base))
    parity = [int(diff[confirm & (users % 2 == p)].sum()) for p in (0, 1)]
    seed_deltas = [int((values - base).sum()) for values in seed_hits]
    passed = {"total": int(diff.sum()) >= 50, "confirmation": int(diff[confirm].sum()) >= 15,
              "confirmation_parity": all(value >= 0 for value in parity),
              "seeds": all(value >= -10 for value in seed_deltas)}
    return {"extra_hits": int(diff.sum()), "confirmation_extra_hits": int(diff[confirm].sum()),
            "confirmation_parity_extra_hits": parity, "seed_extra_hits": seed_deltas,
            "passed": passed, "promote": all(passed.values())}


def bootstrap(diff: np.ndarray, den: np.ndarray, blocks: np.ndarray) -> list[float]:
    counts = np.bincount(blocks, weights=diff)
    denominators = np.bincount(blocks, weights=den)
    draws = np.random.default_rng(20261117).integers(0, len(counts), (2000, len(counts)))
    values = counts[draws].sum(axis=1) / denominators[draws].sum(axis=1)
    return np.quantile(values, (0.025, 0.975)).tolist()


def confirm() -> None:
    saved = protocol()
    freeze_source()
    verify_receipt(ROOT / "search")
    directory = ROOT / "confirmation"
    if (directory / "completion.json").exists():
        verify_receipt(directory)
        print(json.dumps(load_json(directory / "comparison.json")), flush=True)
        return
    choice = load_json(ROOT / "search" / "selection.json")
    work = [(choice["arm"], seed) for seed in stack.SEEDS] if choice["arm"] != "anchor" else []
    frame, paths = fit_many(work, False, saved)
    fixed = RankAnchor(anchor(choice["cat_fraction"], False), frame.user)
    files, seed_paths = [], []
    selected = np.zeros(len(frame), np.float64) if work else fixed.values
    for arm, seed in work:
        raw = fixed.blend(fixed.ranks(np.load(paths[(arm, seed)], mmap_mode="r")), choice["alpha"])
        path = directory / f"seed{seed}_main.npy"
        array_once(path, raw)
        seed_paths.append(path)
        files.append(path.name)
        selected += raw / len(work)
    array_once(directory / "main.npy", selected)
    files.append("main.npy")
    frozen = {"selection": choice, "search_completion_sha256": worlds.digest(ROOT / "search" / "completion.json"),
              "protocol_sha256": worlds.digest(ROOT / "protocol.json"), "source_sha256": worlds.digest(ROOT / "source.json"),
              "predictions": {name: worlds.digest(directory / name) for name in files}}
    write_once(ROOT / "selection_frozen.json", frozen)
    print(json.dumps({"event": "selection_frozen", "selection": choice,
                      "sha256": worlds.digest(ROOT / "selection_frozen.json")}), flush=True)
    hits = evaluate(selected, frame)
    seed_results = [evaluate(np.load(path, mmap_mode="r"), frame) for path in seed_paths]
    base = np.load(ROOT / "baseline_hits.npy")
    den = stack.outer_eval()["den"]
    tune = np.asarray(saved["tune_users"], dtype=bool)
    report = {**promotion_gates(hits, base, ~tune, seed_results), "selection": choice,
              "candidate": metric(hits, den), "baseline": metric(base, den),
              "tuning": {"candidate": metric(hits, den, tune), "baseline": metric(base, den, tune)},
              "confirmation": {"candidate": metric(hits, den, ~tune), "baseline": metric(base, den, ~tune)},
              "conditional_block_bootstrap95": bootstrap(hits - base, den, np.asarray(saved["blocks"])),
              "scope": "main component on reused s0; not full rank411 or Public",
              "selection_frozen_sha256": worlds.digest(ROOT / "selection_frozen.json"), "errors": 0}
    array_once(directory / "hits.npy", hits)
    write_once(directory / "comparison.json", report)
    seal(directory, (*files, "hits.npy", "comparison.json"), selection_frozen_sha256=report["selection_frozen_sha256"])
    print(json.dumps(report), flush=True)
    log("confirm", "promoted candidate" if report["promote"] else "rejected candidate",
        "applied the frozen total, confirmation and seed gates", directory / "comparison.json",
        "PASS" if report["promote"] else "not_promoted")


def require_promotion() -> dict:
    receipt = verify_receipt(ROOT / "confirmation")
    if receipt["selection_frozen_sha256"] != worlds.digest(ROOT / "selection_frozen.json"):
        raise ValueError("selection changed after confirmation")
    frozen = load_json(ROOT / "selection_frozen.json")
    if frozen["protocol_sha256"] != worlds.digest(ROOT / "protocol.json") or frozen["source_sha256"] != worlds.digest(ROOT / "source.json"):
        raise ValueError("confirmed protocol or source changed")
    report = load_json(ROOT / "confirmation" / "comparison.json")
    if not report["promote"] or not all(report["passed"].values()):
        raise ValueError("not_promoted: frozen confirmation gates failed")
    return frozen["selection"]


def export() -> None:
    saved = protocol()
    freeze_source()
    receipt = verify_receipt(ROOT / "confirmation")
    if receipt["selection_frozen_sha256"] != worlds.digest(ROOT / "selection_frozen.json"):
        raise ValueError("selection changed after confirmation")
    report = load_json(ROOT / "confirmation" / "comparison.json")
    if not report["promote"]:
        result = {"status": "not_promoted", "new_csv": None, "originals": original_digests(),
                  "comparison_sha256": worlds.digest(ROOT / "confirmation" / "comparison.json")}
        write_once(ROOT / "export.json", result)
        print(json.dumps(result), flush=True)
        return
    choice = require_promotion()
    work = [(choice["arm"], seed) for seed in stack.SEEDS] if choice["arm"] != "anchor" else []
    frame, paths = fit_many(work, True, saved)
    fixed = RankAnchor(anchor(choice["cat_fraction"], True), frame.user)
    main = np.zeros(len(frame), np.float64) if work else fixed.values
    for arm, seed in work:
        main += fixed.blend(fixed.ranks(np.load(paths[(arm, seed)], mmap_mode="r")), choice["alpha"]) / len(work)
    path = ROOT / "deployment_main.npy"
    array_once(path, main)
    stack.check_probabilities(main, "deployment mixture")
    table = stack.export_tables(main, units=(4,))[4]
    checksum = stack.write_csv(table, OUTPUT)
    checked = verify(OUTPUT, ORIGINALS[0])
    result = {"status": "promoted", "selection": choice, "public_score": "unmeasured",
              "submission": checked, "sha256": checksum, "originals": original_digests(),
              "main_sha256": worlds.digest(path), "confirmation_sha256": worlds.digest(ROOT / "confirmation" / "completion.json"),
              "protocol_sha256": worlds.digest(ROOT / "protocol.json"), "source_sha256": worlds.digest(ROOT / "source.json")}
    write_once(ROOT / "export.json", result)
    print(json.dumps(result), flush=True)
    log("export", "generated submission_improved.csv", "candidate passed the fixed local gates", ROOT / "export.json", "validated")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded reranker experiments starting from the 0.07931 submission")
    parser.add_argument("command", choices=("preflight", "search", "confirm", "export", "run"))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        commands = {"preflight": preflight, "search": search, "confirm": confirm, "export": export}
        try:
            for command in commands if args.command == "run" else (args.command,):
                commands[command]()
        except Exception as exc:
            log(args.command, "command failed", str(exc), ROOT, "errors=1")
            raise


if __name__ == "__main__":
    main()
