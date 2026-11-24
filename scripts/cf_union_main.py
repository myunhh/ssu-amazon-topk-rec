"""Confirm the `union` candidate arm against `order` on the main mix, then export a test CSV.

Works on the finished runs/cf_candidate_upgrade cases with the frozen stage commands and saved models.
It rebuilds the pruned candidate frames, adds only results/union_observed to the confirm and final cases,
and writes its own evidence to runs/union_main_20261118. The finished run's status, selection, comparison
and submission files are never written. Nothing is uploaded.

Run with cwd and PYTHONPATH set to runs/cf_candidate_upgrade/execution (the frozen source workspace).
"""
from __future__ import annotations

import argparse
import fcntl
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

from src.data import N_USERS
from src.gpu import factors, worlds
from src.gpu.candidate_frames import ALL_WORLDS
from src.gpu.candidate_upgrade import ORIGINAL_SHA, evaluate, prepare_case, space_gate
from src.validate_submission import validate

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runs/cf_candidate_upgrade"
OUT = REPO / "runs/union_main_20261118"
ARM, REFERENCE, MODE, SEEDS = "union", "order", "observed", [0, 1, 2]
BOOTSTRAP_SEED = 20261118


def record(path: Path, value: dict) -> None:
    factors.atomic_write(path, json.dumps(value, indent=2, allow_nan=False))


def status(state: str, **fields) -> None:
    row = {"state": state, **fields, "updated": time.time(), "pid": os.getpid()}
    record(OUT / "status.json", row)
    with (OUT / "timeline.jsonl").open("a") as log:
        log.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def check_sources(protocol: dict, case: Path) -> None:
    for relative, checksum in protocol["source_sha256"].items():
        places = [Path(relative)] + ([case / relative] if relative.startswith("src/") else [])
        for place in places:
            if worlds.digest(place) != checksum:
                raise ValueError(f"source differs from the frozen protocol: {place}")


def stage(case: Path, command: str, *args: str) -> None:
    env = {**os.environ, "REC_DATA_DIR": str(case / "data"), "REC_WORLD_LOCK": str(case / "worlds.lock.json"),
           "REC_ORDERING_LOCK": str(case / "ordering.lock.json"), "PYTHONPATH": str(case),
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "8",
           "TOKENIZERS_PARALLELISM": "false"}
    status("running", case=case.name, stage=command, args=args)
    subprocess.run([sys.executable, "-u", "-m", "src.gpu.candidate_upgrade", command, "--root", str(ROOT), *args],
                   cwd=case, env=env, check=True)


def rebuild_frames(case: Path) -> dict:
    """Rebuild the pruned frames; report per world whether the new receipt equals the one saved by the finished run."""
    before = OUT / "receipts_before" / case.name
    if not before.exists():
        partial = before.with_name(before.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(case / "frame_receipts", partial)
        partial.replace(before)
    stage(case, "worker-init")
    for world in ALL_WORLDS:
        space_gate(ROOT, .8)
        space_gate(case / "runs", 7)
        stage(case, "worker-frame", "--world", world)
    return {world: (case / "frame_receipts" / f"{world}.json").read_bytes() == (before / f"{world}.json").read_bytes()
            for world in ALL_WORLDS}


def fit(case: Path) -> Path:
    stage(case, "worker-fit", "--arm", ARM, "--seeds", *map(str, SEEDS), "--threads", "8")
    return case / "results" / f"{ARM}_{MODE}"


def release(case: Path, directory: Path) -> None:
    """Drop regenerable prediction arrays of this arm and the tmpfs frames, as the finished run did per case."""
    for path in directory.rglob("*.npy"):
        if not path.name.endswith("_hits.npy"):
            path.unlink()
    scratch = (case / "runs").resolve().parent
    if scratch.parent.name != "cf-candidate-" + hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]:
        raise ValueError("refusing unowned scratch cleanup")
    shutil.rmtree(scratch)


def compare(case: Path, directory: Path) -> dict:
    """Main-mix hits of union minus order on the confirm split: bag3, each seed, and a user-block bootstrap."""
    candidate = evaluate(ROOT, case, ARM, MODE, SEEDS)
    reference_directory = case / "results" / f"{REFERENCE}_{MODE}"
    reference = json.loads((reference_directory / "evaluation_bag3.json").read_text())
    labels = ["bag3", *(f"seed{seed}" for seed in SEEDS)]
    hits = {label: {ARM: candidate["scores"][f"{label}_main"]["hits"],
                    REFERENCE: reference["scores"][f"{label}_main"]["hits"]} for label in labels}
    reviews = [json.loads(line)["user_id"] for line in (case / "data/train_reviews.jsonl").open()]
    users, first = np.unique(reviews, return_index=True)
    ordered = users[np.argsort(first, kind="stable")]
    paired = (np.load(directory / "bag3_main_hits.npy").astype(np.int64)
              - np.load(reference_directory / "bag3_main_hits.npy"))[ordered]
    truth = pd.read_csv(ROOT / "evaluation" / f"{case.name}.csv")
    denominators = np.minimum(np.bincount(truth.user_id, minlength=N_USERS), 20)[ordered]
    blocks = np.arange(0, len(ordered), 128)
    block_hits, block_den = np.add.reduceat(paired, blocks), np.add.reduceat(denominators, blocks)
    chosen = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(blocks), (10000, len(blocks)))
    interval = np.quantile(block_hits[chosen].sum(axis=1) / block_den[chosen].sum(axis=1), [.025, .975]).tolist()
    delta = {label: row[ARM] - row[REFERENCE] for label, row in hits.items()}
    return {"case": case.name, "component": "main", "denominator": candidate["denominator"], "hits": hits,
            "delta_hits": delta, "delta_recall_bag3": delta["bag3"] / candidate["denominator"],
            "block128_ci95_delta_recall_bag3": interval, "bootstrap_seed": BOOTSTRAP_SEED,
            "users_better": int((paired > 0).sum()), "users_worse": int((paired < 0).sum()),
            "candidate_rows": candidate["rows"], "candidate_oracle20": candidate["oracle20"],
            "reference_rows": reference["rows"], "reference_oracle20": reference["oracle20"],
            "full_hits": {label: {ARM: candidate["scores"][f"{label}_full"]["hits"],
                                  REFERENCE: reference["scores"][f"{label}_full"]["hits"]} for label in labels}}


def run_case(name: str, protocol: dict) -> dict:
    receipt = OUT / f"{name}.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    case = ROOT / "cases" / name
    check_sources(protocol, case)
    if prepare_case(ROOT, name, protocol) != case:
        raise ValueError("unexpected case directory")
    frames_match = rebuild_frames(case)
    directory = fit(case)
    result = {"case": name, "frames_match_finished_run": frames_match}
    if name == "confirm":
        result["comparison"] = compare(case, directory)
        result["proceed"] = result["comparison"]["delta_hits"]["bag3"] > 0 and all(frames_match.values())
    else:
        source = directory / "bag3_main.csv"
        errors = validate(str(source))
        if errors or worlds.digest(REPO / "submission.csv") != ORIGINAL_SHA:
            raise ValueError(f"export refused: {errors}")
        target = OUT / "union_bag3_main.csv"
        shutil.copy2(source, target)
        result["export"] = {"file": str(target.relative_to(REPO)), "source": str(source.relative_to(REPO)),
                            "csv_sha256": worlds.digest(target), "users": N_USERS, "items_per_user": 20,
                            "validator_errors": errors, "uploaded": False, "public_score": None}
    if name == "final" or all(frames_match.values()):
        release(case, directory)
        result["scratch_released"] = True
    else:
        result["scratch_released"] = False
    record(receipt, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preflight", action="store_true", help="check sources, inputs and space; write nothing")
    args = parser.parse_args()
    protocol = json.loads((ROOT / "protocol.json").read_text())
    if args.preflight:
        for name in ("confirm", "final"):
            case = ROOT / "cases" / name
            check_sources(protocol, case)
            if not (case / "finished.json").exists() or not (case / "results" / f"{REFERENCE}_{MODE}" / "bag3_main.csv").exists():
                raise ValueError(f"finished reference missing: {name}")
            if (case / "results" / f"{ARM}_{MODE}").exists():
                raise ValueError(f"{ARM} results already exist: {name}")
        space_gate(ROOT, .8)
        space_gate(Path("/dev/shm"), 30)
        if worlds.digest(REPO / "submission.csv") != ORIGINAL_SHA or OUT.exists():
            raise ValueError("root submission changed or output directory exists")
        print(json.dumps({"preflight": "ok", "root": str(ROOT), "out": str(OUT), "cwd": os.getcwd()}))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            confirm = run_case("confirm", protocol)
            if not confirm["proceed"]:
                status("stopped_after_confirm", comparison=confirm["comparison"],
                       frames_match=confirm["frames_match_finished_run"])
                return
            final = run_case("final", protocol)
            status("completed", export=final["export"], confirm_delta_hits=confirm["comparison"]["delta_hits"])
        except Exception as error:
            status("failed", error=repr(error))
            raise


if __name__ == "__main__":
    main()
