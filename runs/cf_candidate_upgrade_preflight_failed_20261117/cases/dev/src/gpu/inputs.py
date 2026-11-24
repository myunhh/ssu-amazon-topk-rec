from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data import N_ITEMS
from src.gpu.worlds import digest

LOCK = Path("src/gpu/inputs.lock.json")
TEXT = Path("artifacts/item_bge_large_rich.npy")
CATEGORIES = Path("artifacts/item_cat_tokens.npy")
FASHION = Path("runs/leaderboard_push_20261114/fashion")
IMAGE = FASHION / "item_fashion_siglip.npy"
MODEL = FASHION / "model"
IMAGES_MANIFEST = FASHION / "images_manifest.json"


def _matrix(path: Path) -> np.ndarray:
    values = np.load(path).astype(np.float32, copy=False)
    if values.ndim != 2 or len(values) != N_ITEMS or not np.isfinite(values).all():
        raise ValueError(f"invalid item features: {path}")
    return values


def features(text: Path, images: list[Path]) -> np.ndarray:
    """Row-normalised text vectors followed by the image vectors; equals fashion_attention.normalized_features() for the defaults."""
    values = _matrix(text)
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
    return np.concatenate([values, *(_matrix(path) for path in images)], axis=1)


def group_files(group: str) -> list[Path]:
    if group == "core":
        return [TEXT, CATEGORIES, IMAGE, IMAGE.with_suffix(".json")]
    receipts = MODEL / ".cache/huggingface/download"
    model = [MODEL / "open_clip_model.safetensors", MODEL / "open_clip_config.json"]
    return [IMAGES_MANIFEST, *model, *(receipts / f"{path.name}.metadata" for path in model)]


def lock(group: str) -> int:
    saved = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    saved[group] = {str(path): {"sha256": digest(path), "bytes": path.stat().st_size} for path in group_files(group)}
    LOCK.write_text(json.dumps(saved, indent=2))
    return len(saved[group])


def verify(group: str) -> int:
    """Re-hash the locked files; group images then also checks every downloaded image against the (locked) manifest."""
    locked = json.loads(LOCK.read_text())[group]
    changed = [name for name, entry in locked.items()
               if not Path(name).is_file() or Path(name).stat().st_size != entry["bytes"] or digest(Path(name)) != entry["sha256"]]
    if changed:
        raise ValueError(f"{len(changed)} {group} inputs differ from {LOCK}, e.g. {changed[:3]}")
    if group != "images":
        return len(locked)
    records = [record for record in json.loads(IMAGES_MANIFEST.read_text())["items"] if record["status"] == "ok"]
    paths = [FASHION / "images" / f"{record['item']}.image" for record in records]
    changed = [str(path) for path, record in zip(paths, records) if not path.is_file() or digest(path) != record["sha256"]]
    if changed:
        raise ValueError(f"{len(changed)} images differ from {IMAGES_MANIFEST}, e.g. {changed[:3]}")
    return len(locked) + len(paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["lock", "verify"])
    parser.add_argument("--group", choices=["core", "images"], default="core")
    args = parser.parse_args()
    count = lock(args.group) if args.command == "lock" else verify(args.group)
    print(json.dumps({"inputs": args.group, "files": count}), flush=True)
