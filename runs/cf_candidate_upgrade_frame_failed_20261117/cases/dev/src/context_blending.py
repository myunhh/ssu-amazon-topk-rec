from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.context_cache import OUT, digest
from src.context_evaluation import evaluate


def compare_blends(new_path: Path, base_path: Path, name: str) -> list[dict]:
    new, base = (np.load(path).astype(np.float64) for path in (new_path, base_path))
    if new.shape != base.shape or not np.isfinite(new).all() or not np.isfinite(base).all():
        raise ValueError("invalid or unaligned blend predictions")
    directory = OUT / "blends"
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {"new": str(new_path), "new_sha256": digest(new_path),
                "base": str(base_path), "base_sha256": digest(base_path),
                "weights": [0.25, 0.5, 0.75],
                "selection_note": "additional selection on reused s0; conditional intervals are descriptive"}
    results = []
    for weight in metadata["weights"]:
        label = f"{name}_a{round(100 * weight)}"
        raw_path = directory / f"{label}.npy"
        np.save(raw_path, (1 - weight) * base + weight * new)
        result = evaluate(label, raw_path)
        results.append({"new_weight": weight, **result})
    (directory / f"{name}.json").write_text(json.dumps({**metadata, "results": results}, indent=2))
    return results
