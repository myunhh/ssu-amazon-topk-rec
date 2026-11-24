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
from src.data import N_ITEMS, Histories, data_dir, load_item_meta
from src.models.cgease import ContentGramEASE, cosine_gram, group_gram

OUT = Path("runs/leaderboard_push_20261114/rich_gram")
TEXT = Path("artifacts/item_bge_large_rich.npy")
NAMES = [name.replace("cg", "richgram") for name in R.CG_FEATS["ev"]]


def fit(history: Histories, review: Path) -> ContentGramEASE:
    gram = np.zeros((N_ITEMS, N_ITEMS), dtype=np.float32)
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
    directory = OUT / "features" / world
    directory.mkdir(parents=True, exist_ok=True)
    frame = S.fpath(world)
    review = Path(review_path(world))
    if not review.is_absolute():
        review = Path("artifacts") / review
    paths = [Path(__file__), Path("src/data.py"), Path("src/models/cgease.py"), Path("src/models/ease.py"),
             Path("src/rerank.py"), Path("src/sim_deploy.py"), Path("src/boost_cv.py"), Path("src/candidate_expansion.py"),
             Path("src/context_cache.py"), Path("src/ensemble.py"), Path("src/encode_large.py"),
             TEXT, review, data_dir() / "train.csv", data_dir() / "item_meta.jsonl", frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "config": R.CG, "replacement_text": str(TEXT),
                "inputs": {str(path): digest(path) for path in paths}}
    identity = json.loads(json.dumps(identity))
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed rich-content Gram features")
        return target
    train, _ = data_world(world)
    history = Histories.from_df(train)
    started = time.monotonic()
    model = fit(history, review)
    print(json.dumps({"richgram_fit": world, "seconds": round(time.monotonic() - started)}), flush=True)
    users, items = (np.load(frame / f"{name}.npy", mmap_mode="r") for name in ("user", "item"))
    table = pd.DataFrame({"user": users, "item": items})
    R.add_cg_feats(table, history, str(review), "ev", m=model)
    values = table[R.CG_FEATS["ev"]].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite rich-content Gram features")
    partial = target.with_suffix(".partial.npy")
    np.save(partial, values)
    partial.replace(target)
    del table, values, model
    gc.collect()
    record = {"identity": identity, "names": NAMES, "sha256": digest(target),
              "observed_rows": len(train), "seconds": time.monotonic() - started}
    manifest.write_text(json.dumps(record, indent=2))
    print(json.dumps({"richgram_complete": world, "seconds": round(record["seconds"])}), flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0"])
    args = parser.parse_args()
    for world in args.worlds:
        build(world)
