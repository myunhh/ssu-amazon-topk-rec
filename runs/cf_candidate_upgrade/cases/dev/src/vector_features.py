from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import sim_deploy as S
from src.candidate_expansion import data_world
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir
from src.semantic_probe import unseen_moments

NAMES = ["z_neural_dot", "neural_dot", "neural_cosine", "rank_neural_dot"]


def unseen_ranks(scores: np.ndarray, seen) -> np.ndarray:
    values = scores.copy()
    rows = np.repeat(np.arange(len(scores)), np.diff(seen.indptr))
    values[rows, seen.indices] = -np.inf
    order = np.argsort(-values, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(values.shape[1]), values.shape), axis=1)
    return ranks


def build(root: Path, world: str, selected_s0: bool) -> Path:
    selected = selected_s0 and world == "s0"
    model = root / world
    manifest_path, completion_path = model / "manifest.json", model / "completion.json"
    specification = json.loads(manifest_path.read_text())
    completion = json.loads(completion_path.read_text())
    for source, checksum in specification["sources"].items():
        if digest(Path(source)) != checksum:
            raise ValueError("trained model source changed")
    training_hash = specification.get("train_sha256", specification.get("data_sha256"))
    if training_hash != digest(data_dir() / "train.csv"):
        raise ValueError("trained model data changed")
    vectors_path = model / ("best_vectors.npy" if selected else "final_vectors.npy")
    checkpoint = model / ("best.pt" if selected else "last.pt")
    if not selected and (completion["final_vectors_sha256"] != digest(vectors_path)
                         or completion["checkpoint_sha256"] != digest(checkpoint)):
        raise ValueError("incomplete or changed final model")
    vectors = np.load(vectors_path)
    if vectors.ndim != 2 or len(vectors) != N_USERS + N_ITEMS or not np.isfinite(vectors).all():
        raise ValueError("invalid learned vector table")
    frame = S.fpath(world)
    paths = [Path(__file__), Path("src/semantic_probe.py"), Path("src/data.py"), Path("src/context_cache.py"),
             Path("src/candidate_expansion.py"), Path("src/sim_deploy.py"), Path("src/boost_cv.py"),
             data_dir() / "train.csv", vectors_path, manifest_path, completion_path, checkpoint,
             frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "selected_s0": selected_s0, "selected_checkpoint": selected,
                "inputs": {str(path): digest(path) for path in paths}}
    directory = root / ("selected_dot_features" if selected_s0 else "final_dot_features") / world
    directory.mkdir(parents=True, exist_ok=True)
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed learned dot-product cache")
        return target
    train, _ = data_world(world)
    matrix = Histories.from_df(train).csr()
    left, right = vectors[:N_USERS], vectors[N_USERS:]
    mean, deviation = unseen_moments(left, right, matrix)
    left_norm, right_norm = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
    users, items = (np.load(frame / f"{name}.npy", mmap_mode="r") for name in ("user", "item"))
    if len(users) != len(items) or (np.diff(users) < 0).any():
        raise ValueError("candidate rows must be sorted and aligned")
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
    for start in range(0, N_USERS, 256):
        stop = min(start + 256, N_USERS)
        sl = slice(bounds[start], bounds[stop])
        scores = left[start:stop] @ right.T
        row, col = users[sl] - start, items[sl]
        score = scores[row, col]
        output[sl, 0] = (score - mean[users[sl]]) / deviation[users[sl]]
        output[sl, 1] = score
        output[sl, 2] = score / np.maximum(left_norm[users[sl]] * right_norm[col], 1e-8)
        output[sl, 3] = unseen_ranks(scores, matrix[start:stop])[row, col]
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite learned graph features")
    del output
    if any(digest(Path(path)) != checksum for path, checksum in identity["inputs"].items()):
        raise ValueError("model or inputs changed during feature construction")
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "names": NAMES, "sha256": digest(target),
                                   "observed_rows": len(train)}, indent=2))
    print(json.dumps({"learned_dot_features": str(target)}), flush=True)
    return target


def probe(path: Path, control: Path) -> None:
    features, baseline = np.load(path, mmap_mode="r"), np.load(control)
    if len(features) != len(baseline):
        raise ValueError("unaligned prediction rows")
    user, item, labels = (S.arr("s0", name) for name in ("user", "item", "label"))
    ev = S.outer_eval()
    if not np.array_equal(np.isin(S.keys_of(user, item), ev["va_keys"]), labels):
        raise ValueError("labels differ from actual holdout")
    control_hits = S.hits_world(user, item, labels, baseline, ev["expected"])
    results = []
    for weight in (0.05, 0.1, 0.2):
        raw = baseline * np.exp(weight * features[:, 0].astype(np.float64))
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite probe scores")
        hits = S.hits_world(user, item, labels, raw, ev["expected"])
        record = {"weight": weight, **B.compare(hits, control_hits, ev["den"])}
        results.append(record)
        print(json.dumps({"dot_probe": record}), flush=True)
    (path.parent / "probe.json").write_text(json.dumps({"control": str(control),
        "control_sha256": digest(control), "features_sha256": digest(path),
        "source_sha256": digest(Path(__file__)), "control_hits": int(control_hits.sum()), "results": results,
        "scope": "exploratory reused-s0 score blending; not a trained stacking or Public result"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--worlds", nargs="+", default=["s0"])
    parser.add_argument("--selected-s0", action="store_true")
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    for world in args.worlds:
        build(args.root, world, args.selected_s0)
    if args.control is not None:
        probe(build(args.root, "s0", args.selected_s0), args.control)
