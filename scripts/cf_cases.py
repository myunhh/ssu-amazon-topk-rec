"""Shared steps for experiments that reuse the finished runs/cf_candidate_upgrade cases.

The cases keep their trained models; their candidate frames lived on tmpfs and were removed. These helpers
rebuild frames with the frozen stage commands and never write the finished run's status, selection,
comparison or submission files. Import with cwd and PYTHONPATH at runs/cf_candidate_upgrade/execution.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from src.gpu import factors, worlds

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runs/cf_candidate_upgrade"
PYTHON = sys.executable


def record(path: Path, value: dict) -> None:
    factors.atomic_write(path, json.dumps(value, indent=2, allow_nan=False))


class Journal:
    """status.json plus an append-only timeline in one experiment's own output directory."""

    def __init__(self, out: Path):
        self.out = out
        out.mkdir(parents=True, exist_ok=True)

    def status(self, state: str, **fields) -> None:
        row = {"state": state, **fields, "updated": time.time(), "pid": os.getpid()}
        record(self.out / "status.json", row)
        with (self.out / "timeline.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def protocol() -> dict:
    return json.loads((ROOT / "protocol.json").read_text())


def check_sources(case: Path) -> None:
    for relative, checksum in protocol()["source_sha256"].items():
        places = [Path(relative)] + ([case / relative] if relative.startswith("src/") else [])
        for place in places:
            if worlds.digest(place) != checksum:
                raise ValueError(f"source differs from the frozen protocol: {place}")


def case_env(case: Path) -> dict:
    return {**os.environ, "REC_DATA_DIR": str(case / "data"), "REC_WORLD_LOCK": str(case / "worlds.lock.json"),
            "REC_ORDERING_LOCK": str(case / "ordering.lock.json"), "PYTHONPATH": str(case),
            "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "8",
            "TOKENIZERS_PARALLELISM": "false"}


def stage(journal: Journal, case: Path, command: str, *args: str) -> None:
    """One frozen candidate_upgrade stage command inside the case, exactly as the finished run invoked it."""
    journal.status("running", case=case.name, stage=command, args=args)
    subprocess.run([PYTHON, "-u", "-m", "src.gpu.candidate_upgrade", command, "--root", str(ROOT), *args],
                   cwd=case, env=case_env(case), check=True)


def in_case(journal: Journal, case: Path, script: Path, *args: str) -> None:
    """A script run with the case as cwd and import root, so it sees the case's frames, data and frozen source."""
    journal.status("running", case=case.name, stage=script.name, args=args)
    subprocess.run([PYTHON, "-u", str(script), *args], cwd=case, env=case_env(case), check=True)


def rebuild_frames(journal: Journal, case: Path, world_names: tuple[str, ...]) -> dict:
    """Rebuild pruned frames; per world, whether the new receipt equals the one the finished run saved."""
    from src.gpu.candidate_upgrade import prepare_case, space_gate

    before = journal.out / "receipts_before" / case.name
    if not before.exists():
        partial = before.with_name(before.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(case / "frame_receipts", partial)
        partial.replace(before)
    if prepare_case(ROOT, case.name, protocol()) != case:
        raise ValueError("unexpected case directory")
    stage(journal, case, "worker-init")
    shuffled = ["--shuffled"] if case.name == "dev" else []
    for world in world_names:
        space_gate(ROOT, .8)
        space_gate(case / "runs", 7)
        stage(journal, case, "worker-frame", "--world", world, *shuffled)
    return {world: (case / "frame_receipts" / f"{world}.json").read_bytes() == (before / f"{world}.json").read_bytes()
            for world in world_names}


def release_scratch(case: Path) -> None:
    scratch = (case / "runs").resolve().parent
    if scratch.parent.name != "cf-candidate-" + hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]:
        raise ValueError("refusing unowned scratch cleanup")
    shutil.rmtree(scratch)


def user_order(case: Path) -> np.ndarray:
    """Users by first appearance in the case's observed reviews, the order axis of every ordering feature."""
    reviews = [json.loads(line)["user_id"] for line in (case / "data/train_reviews.jsonl").open()]
    users, first = np.unique(reviews, return_index=True)
    return users[np.argsort(first, kind="stable")]


def block_interval(delta: np.ndarray, denominators: np.ndarray, ordered: np.ndarray, seed: int) -> list[float]:
    """95% percentile interval of delta recall, resampling blocks of 128 order-consecutive users (10,000 draws)."""
    blocks = np.arange(0, len(ordered), 128)
    hits = np.add.reduceat(delta[ordered].astype(np.int64), blocks)
    den = np.add.reduceat(denominators[ordered].astype(np.int64), blocks)
    chosen = np.random.default_rng(seed).integers(0, len(blocks), (10000, len(blocks)))
    return np.quantile(hits[chosen].sum(axis=1) / den[chosen].sum(axis=1), [.025, .975]).tolist()
