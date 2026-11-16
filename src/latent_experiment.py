from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import torch

from src.train import run

ROOT: Final = Path("runs/latent_cross_v1")
DEPTHS: Final = (2, 4)
SEEDS: Final = (0, 1, 2)


@dataclass(frozen=True, slots=True)
class TrainingArtifactsMismatch(RuntimeError):
    path: Path

    def __str__(self) -> str:
        return f"existing training artifacts disagree with configuration: {self.path}"


def model_dir(depth: int, seed: int, full: bool = False) -> Path:
    return Path(f"runs/latent{depth}_full_s{seed}" if full else f"runs/a20_latent{depth}_s{seed}")


def checkpoint_paths(depth: int, full: bool = False) -> list[str]:
    return [str(model_dir(depth, seed, full) / "model.pt") for seed in SEEDS]


def train_models(full_depth: int | None = None) -> None:
    base = json.loads(Path("runs/a20_base_random/summary.json").read_text())["cfg"]
    for depth in DEPTHS if full_depth is None else (full_depth,):
        for seed in SEEDS:
            cfg = base | {
                "arch": "latent-cross", "num_latents": 8, "layers": depth, "seed": seed,
                "epochs": 30, "patience": 4, "full": full_depth is not None,
                "out": str(model_dir(depth, seed, full_depth is not None)),
            }
            if full_depth is not None:
                local = json.loads((model_dir(depth, seed) / "summary.json").read_text())
                cfg["epochs"] = local["best_epoch"]
            completed = Path(cfg["out"]) / "summary.json"
            if completed.exists():
                record = json.loads(completed.read_text())
                if record["cfg"] != cfg or not (completed.parent / "model.pt").exists():
                    raise TrainingArtifactsMismatch(completed)
                print(json.dumps({"stage": "training_cached", "out": cfg["out"]}), flush=True)
                continue
            print(json.dumps({"stage": "training", "cfg": cfg}), flush=True)
            result = run(cfg)
            print(json.dumps({"stage": "training_complete", "out": cfg["out"],
                              "best_epoch": result["best_epoch"], "recall20": result["best_recall20"]}), flush=True)
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()


def main() -> None:
    from src.latent_cv import compare
    from src.latent_submission import finish

    ROOT.mkdir(parents=True, exist_ok=True)
    train_models()
    compare()
    finish()


if __name__ == "__main__":
    main()
