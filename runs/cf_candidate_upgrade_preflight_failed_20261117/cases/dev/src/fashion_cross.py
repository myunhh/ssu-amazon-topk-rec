from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import sim_deploy as S
from src.candidate_expansion import data_world
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir
from src.fashion_features import EMBEDDING, ROOT, embeddings
from src.rescue_features import summarize

TEXT = ROOT / "text/item_fashion_text.npy"
OUT = ROOT / "cross_features"
NAMES = [f"fashion_{pair}_{stat}" for pair in ("tt", "it", "ti")
         for stat in ("max", "mean", "top3", "positive_mean")] + ["fashion_self_alignment"]


def build(world: str) -> Path:
    visual, available = embeddings()
    receipt = json.loads(TEXT.with_suffix(".json").read_text())
    if receipt["sha256"] != digest(TEXT) or receipt["identity"]["items"] != N_ITEMS:
        raise ValueError("changed or incomplete text embeddings")
    text = np.load(TEXT)
    if text.shape != visual.shape or not np.isfinite(text).all():
        raise ValueError("invalid text embedding shape/values")
    if not np.allclose(np.linalg.norm(text, axis=1), 1, atol=1e-5):
        raise ValueError("unnormalized text embeddings")
    directory, frame = OUT / world, S.fpath(world)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), Path("src/rescue_features.py"), Path("src/fashion_features.py"),
             Path("src/fashion_text.py"), Path("src/candidate_expansion.py"), Path("src/data.py"),
             Path("src/boost_cv.py"), Path("src/sim_deploy.py"), data_dir() / "train.csv",
             TEXT, TEXT.with_suffix(".json"), EMBEDDING, EMBEDDING.with_suffix(".json"),
             frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "names": NAMES, "inputs": {str(path): digest(path) for path in paths},
                "recipe": "normalized frozen text/text and both image/text directions; observed histories only",
                "missing_images": "exclude missing history images; candidate missing image gives zero similarities"}
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed cross-modal features")
        return target
    train, _ = data_world(world)
    history = Histories.from_df(train)
    users, items = (np.load(frame / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if len(users) != len(items) or (np.diff(users) < 0).any():
        raise ValueError("unaligned candidates")
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
    self_alignment = np.einsum("ij,ij->i", visual, text)
    for user in range(N_USERS):
        sl = slice(bounds[user], bounds[user + 1])
        candidate, observed = items[sl], history.items[user]
        rating = history.ratings[user]
        output[sl, :4] = summarize(text[candidate] @ text[observed].T, rating)
        output[sl, 4:8] = summarize(visual[candidate] @ text[observed].T, rating)
        known = available[observed]
        output[sl, 8:12] = summarize(text[candidate] @ visual[observed[known]].T, rating[known])
        output[sl, 12] = self_alignment[candidate]
        if user % 10000 == 0:
            print(json.dumps({"cross_features": world, "users": user}), flush=True)
    output.flush()
    if not np.isfinite(output).all() or np.any(np.abs(output) > 1.0001):
        raise ValueError("invalid cosine summaries")
    del output
    if any(digest(Path(path)) != checksum for path, checksum in identity["inputs"].items()):
        raise ValueError("cross-modal dependencies changed")
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "names": NAMES, "sha256": digest(target),
                                   "observed_rows": len(train)}, indent=2))
    print(json.dumps({"cross_features_complete": world}), flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0", "g1", "g2", "g3"])
    args = parser.parse_args()
    for world in args.worlds:
        build(world)
