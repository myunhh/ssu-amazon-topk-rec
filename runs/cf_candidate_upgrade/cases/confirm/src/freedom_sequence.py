from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from src.context_cache import digest


def run(name: str, epochs: int, worlds: list[str]) -> None:
    if not name.isidentifier() or epochs < 1 or len(set(worlds)) != len(worlds):
        raise ValueError("invalid fixed-budget world sequence")
    if any(world not in {"g1", "g2", "g3", "s1", "s2", "test"} for world in worlds):
        raise ValueError("outer selection world must be trained separately")
    directory = Path("runs/leaderboard_push_20261114/freedom") / name
    directory.mkdir(parents=True, exist_ok=True)
    status_path = directory / "sequence_status.json"
    record = {"name": name, "epochs": epochs, "worlds": worlds, "auxiliary": 0,
              "started_utc": datetime.now(UTC).isoformat(),
              "sources": {str(path): digest(path) for path in (Path(__file__), Path("src/freedom_trial.py"),
                                                               Path("src/freedom_model.py"))}, "completed": []}
    started = time.monotonic()
    for world in worlds:
        record.update({"state": "running", "current_world": world, "seconds": time.monotonic() - started})
        temporary = status_path.with_suffix(".partial.json")
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(status_path)
        command = [sys.executable, "-u", "-m", "src.freedom_trial", "--name", name, "--world", world,
                   "--auxiliary", "0", "--epochs", str(epochs)]
        print(json.dumps({"start_world": world, "command": command}), flush=True)
        result = subprocess.run(command, check=False)
        if result.returncode:
            record.update({"state": "failed", "returncode": result.returncode, "seconds": time.monotonic() - started})
            status_path.write_text(json.dumps(record, indent=2))
            raise RuntimeError(f"world {world} failed with exit code {result.returncode}; queue stopped")
        completion = directory / world / "completion.json"
        saved = json.loads(completion.read_text())
        if saved["epochs"] != epochs:
            raise ValueError("world completed a different training budget")
        record["completed"].append({"world": world, "completion_sha256": digest(completion)})
        print(json.dumps({"finished_world": world, "epochs": epochs}), flush=True)
    record.update({"state": "completed", "current_world": None, "seconds": time.monotonic() - started})
    status_path.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="bge_clip_drop80_aux0")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--worlds", nargs="+", default=["g1", "g2", "g3", "s1", "s2", "test"])
    args = parser.parse_args()
    run(args.name, args.epochs, args.worlds)
