from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import rerank as R
from src import sim_deploy as S
from src.candidate_expansion import data_world, review_path
from src.context_cache import digest
from src.data import Histories, data_dir, load_item_meta
from src.fashion_features import EMBEDDING, ROOT, embeddings
from src.models.cgease import ContentGramEASE, cosine_gram, group_gram

IMAGE_WEIGHT = 8.4
IMAGE_POWER = 2.0
TEXT = Path("artifacts/item_bge.npy")
NAMES = ["fashiongram_z", "fashiongram_rank", "fashiongram_max", "fashiongram_top3", "fashiongram_neg",
         "fashiongram_positive_fraction", "fashiongram_share"]
OUT = ROOT / "gram_features"


def image_gram(values: np.ndarray, available: np.ndarray, power: float) -> np.ndarray:
    centered = np.zeros_like(values, dtype=np.float32)
    if available.any():
        centered[available] = values[available] - values[available].mean(axis=0)
    centered /= np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
    result = centered @ centered.T
    np.maximum(result, 0, out=result)
    np.power(result, power, out=result)
    return result


def fit(history: Histories, review: Path) -> ContentGramEASE:
    values, available = embeddings()
    gram = image_gram(values, available, IMAGE_POWER)
    gram *= IMAGE_WEIGHT
    for path, (weight, power) in ((TEXT, R.CG["text"]), (review, R.CG["review"])):
        contribution = cosine_gram(np.load(path), power)
        contribution *= weight
        gram += contribution
        del contribution
    metadata = load_item_meta()
    stores = pd.factorize(pd.Series([(row.get("store") or "").strip().lower() or None for row in metadata]))[0]
    categories = pd.factorize(pd.Series([" > ".join(row.get("categories") or []) or None for row in metadata]))[0]
    gram += (R.CG["store"] * group_gram(stores) + R.CG["cat"] * group_gram(categories)).toarray()
    return ContentGramEASE(R.CG["lam"], R.CG["rho"]).fit(history.csr(), gram)


def build(world: str) -> Path:
    directory = OUT / world
    directory.mkdir(parents=True, exist_ok=True)
    frame = S.fpath(world)
    review = Path(review_path(world))
    if not review.is_absolute():
        review = Path("artifacts") / review
    paths = [Path(__file__), Path("src/fashion_features.py"), Path("src/data.py"), Path("src/models/cgease.py"),
             Path("src/models/ease.py"), Path("src/rerank.py"), Path("src/sim_deploy.py"), Path("src/boost_cv.py"),
             Path("src/candidate_expansion.py"), Path("src/context_cache.py"), Path("src/ensemble.py"),
             EMBEDDING, EMBEDDING.with_suffix(".json"), TEXT, review, data_dir() / "train.csv",
             data_dir() / "item_meta.jsonl", frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "baseline_config": R.CG, "image_weight": IMAGE_WEIGHT, "image_power": IMAGE_POWER,
                "image_centering": "mean of available images; unavailable rows stay zero",
                "positive_support": "fraction of observed history, threshold1e-3",
                "inputs": {str(path): digest(path) for path in paths}}
    identity = json.loads(json.dumps(identity))
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed visual Gram experiment")
        return target
    train, _ = data_world(world)
    history = Histories.from_df(train)
    started = time.monotonic()
    model = fit(history, review)
    print(json.dumps({"fashiongram_fit": world, "seconds": round(time.monotonic() - started)}), flush=True)
    users, items = (np.load(frame / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    table = pd.DataFrame({"user": users, "item": items})
    R.add_cg_feats(table, history, str(review), "ev", m=model)
    output = table[R.CG_FEATS["ev"]].to_numpy(np.float32)
    lengths = np.array([len(items) for items in history.items], dtype=np.float32)
    output[:, 5] /= np.maximum(lengths[users], 1)
    if not np.isfinite(output).all() or np.any((output[:, 5] < 0) | (output[:, 5] > 1)):
        raise ValueError("invalid visual Gram features")
    partial = target.with_suffix(".partial.npy")
    np.save(partial, output)
    partial.replace(target)
    del model, table, output
    gc.collect()
    if any(digest(Path(path)) != sha for path, sha in identity["inputs"].items()):
        raise ValueError("visual Gram inputs changed")
    manifest.write_text(json.dumps({"identity": identity, "names": NAMES, "sha256": digest(target),
                                   "observed_rows": len(train), "seconds": time.monotonic() - started}, indent=2))
    print(json.dumps({"fashiongram_complete": world, "seconds": round(time.monotonic() - started)}), flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0", "g1", "g2", "g3"])
    args = parser.parse_args()
    for world in args.worlds:
        build(world)
