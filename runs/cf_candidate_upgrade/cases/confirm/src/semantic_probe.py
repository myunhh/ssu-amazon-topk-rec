from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src import boost_cv as B
from src import sim_deploy as S
from src.candidate_expansion import data_world
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir

NAMES = ["z_learned_semantics", "cos_learned_semantics"]


def unseen_moments(users: np.ndarray, items: np.ndarray, observed: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    left, right = users.astype(np.float64), items.astype(np.float64)
    total = left @ right.sum(0)
    square = np.einsum("ij,jk,ik->i", left, right.T @ right, left)
    row = np.repeat(np.arange(observed.shape[0]), np.diff(observed.indptr))
    known = np.einsum("ij,ij->i", left[row], right[observed.indices])
    total -= np.bincount(row, weights=known, minlength=len(left))
    square -= np.bincount(row, weights=known ** 2, minlength=len(left))
    count = len(right) - np.diff(observed.indptr)
    if np.any(count <= 0):
        raise ValueError("no unseen candidates")
    mean = total / count
    deviation = np.sqrt(np.maximum(square / count - mean ** 2, 0)) + 1e-6
    return mean, deviation


def build(root: Path, world: str, selected: bool) -> Path:
    model_dir = root / world
    vectors_path = model_dir / ("best_vectors.npy" if selected else "final_vectors.npy")
    vectors = np.load(vectors_path)
    if vectors.ndim != 2 or len(vectors) != N_USERS + N_ITEMS or not np.isfinite(vectors).all():
        raise ValueError("invalid learned vectors")
    norm = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norm, 1, atol=1e-4):
        raise ValueError("expected normalized learned vectors")
    specification = json.loads((model_dir / "manifest.json").read_text())
    for source, checksum in specification["sources"].items():
        if digest(Path(source)) != checksum:
            raise ValueError("model source changed")
    directory = root / ("selected_features" if selected else "final_features") / world
    directory.mkdir(parents=True, exist_ok=True)
    frame = S.fpath(world)
    inputs = [Path(__file__), vectors_path, model_dir / "manifest.json", Path("src/data.py"),
              Path("src/context_cache.py"), Path("src/candidate_expansion.py"), Path("src/sim_deploy.py"),
              Path("src/boost_cv.py"), data_dir() / "train.csv", frame / "user.npy", frame / "item.npy"]
    checkpoint = model_dir / ("best.pt" if selected else "last.pt")
    if checkpoint.exists():
        inputs.append(checkpoint)
    identity = {"world": world, "selected_checkpoint": selected,
                "inputs": {str(path): digest(path) for path in inputs}}
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["identity"] != identity or previous["sha256"] != digest(target):
            raise ValueError("changed learned semantic cache")
        return target
    train, _ = data_world(world)
    matrix = Histories.from_df(train).csr()
    mean, deviation = unseen_moments(vectors[:N_USERS], vectors[N_USERS:], matrix)
    user, item = (np.load(frame / f"{name}.npy", mmap_mode="r") for name in ("user", "item"))
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(user), len(NAMES)))
    for start in range(0, len(user), 250000):
        sl = slice(start, min(start + 250000, len(user)))
        score = np.einsum("ij,ij->i", vectors[user[sl]], vectors[N_USERS + item[sl]])
        output[sl, 1] = score
        output[sl, 0] = (score - mean[user[sl]]) / deviation[user[sl]]
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite semantic features")
    del output
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "names": NAMES, "sha256": digest(target),
                                   "observed_rows": len(train)}, indent=2))
    print(json.dumps({"semantic_features": str(target)}), flush=True)
    return target


def probe(root: Path, selected: bool, control: Path) -> None:
    path = build(root, "s0", selected)
    extra = np.load(path, mmap_mode="r")
    baseline = np.load(control)
    if len(baseline) != len(extra):
        raise ValueError("unaligned control")
    user, item, labels = (S.arr("s0", name) for name in ("user", "item", "label"))
    ev = S.outer_eval()
    actual = np.isin(S.keys_of(user, item), ev["va_keys"])
    if not np.array_equal(actual, labels):
        raise ValueError("labels differ from actual holdout")
    base_hits = S.hits_world(user, item, labels, baseline, ev["expected"])
    results = []
    for weight in (0.05, 0.1, 0.2, 0.3, 0.5):
        raw = baseline * np.exp(weight * extra[:, 0].astype(np.float64))
        if not np.isfinite(raw).all():
            raise ValueError("invalid score blend")
        hits = S.hits_world(user, item, labels, raw, ev["expected"])
        result = {"weight": weight, **B.compare(hits, base_hits, ev["den"])}
        results.append(result)
        print(json.dumps({"semantic_probe": result}), flush=True)
    record = {"control": str(control), "control_sha256": digest(control), "features_sha256": digest(path),
              "source_sha256": digest(Path(__file__)), "control_hits": int(base_hits.sum()), "results": results,
              "scope": "exploratory blends and checkpoint selection on reused s0; no Public gain implied"}
    (path.parent / "probe.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--worlds", nargs="+", default=["s0"])
    parser.add_argument("--selected", action="store_true")
    parser.add_argument("--control", type=Path)
    args = parser.parse_args()
    for world in args.worlds:
        build(args.root, world, args.selected)
    if args.control is not None:
        probe(args.root, args.selected, args.control)
