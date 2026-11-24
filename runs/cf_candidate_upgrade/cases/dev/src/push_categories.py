from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import sim_deploy as S
from src import world_rerank as W
from src.candidate_expansion import data_world
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, data_dir, load_item_meta, load_train
from src.push_runner import prepare

NAMES = ["category_store", "category_department", "category_midpath", "category_leafpath", "user_modal_department"]
MIN_CATALOG_ITEMS = 5


def encode_catalog(meta: list[dict]) -> tuple[np.ndarray, list[dict]]:
    values = []
    for row in meta:
        cats = row.get("categories") or []
        values.append([(row.get("store") or "").strip().lower(), *[
            " > ".join(cats[:depth]).strip().lower() for depth in (2, 3, len(cats))]])
    output = np.zeros((len(meta), 4), dtype=np.float32)
    vocabularies = []
    for column in range(4):
        counts = Counter(row[column] for row in values)
        vocab = {value: index + 1 for index, value in enumerate(sorted(
            value for value, count in counts.items() if value and count >= MIN_CATALOG_ITEMS))}
        output[:, column] = [vocab.get(row[column], 0) for row in values]
        vocabularies.append(vocab)
    return output, vocabularies


def user_modes(train, catalog: np.ndarray) -> np.ndarray:
    departments = catalog[train.item_id.to_numpy(), 1].astype(np.int32)
    width = int(catalog[:, 1].max()) + 1
    flat = train.user_id.to_numpy() * width + departments
    counts = np.bincount(flat, minlength=N_USERS * width).reshape(N_USERS, width)
    counts[:, 0] = 0
    modes = counts.argmax(axis=1).astype(np.float32)
    modes[counts.sum(axis=1) == 0] = 0
    return modes


class TypedIterator(W.Iterator):
    def next(self, input_data) -> bool:
        if self.names[-len(NAMES):] != NAMES:
            raise ValueError("categorical columns must be the final declared features")

        def typed_input(**kwargs):
            input_data(**kwargs, feature_types=["q"] * (len(self.names) - len(NAMES)) + ["c"] * len(NAMES))

        return super().next(typed_input)


def run(base_group: str, seeds: list[int], deployment: bool) -> None:
    if base_group == "preference":
        raise ValueError("use a combined preference group")
    worlds = ("s0", "s1", "s2", "test") if deployment else ("g1", "g2", "g3", "s0")
    prepare(base_group, worlds)
    group = base_group + "_categories"
    root, names = W.EXTRAS[base_group]
    W.EXTRAS[group] = (root, names + NAMES)
    meta = load_item_meta()
    if [row["item_id"] for row in meta] != list(range(N_ITEMS)):
        raise ValueError("catalog item ordering mismatch")
    catalog, vocabularies = encode_catalog(meta)
    modes = {world: user_modes(data_world(world)[0], catalog) for world in worlds}
    directory = W.OUT / f"root_fixed_{group}" / ("deployment" if deployment else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), Path("src/push_runner.py"), Path("src/world_rerank.py"),
             Path("src/candidate_expansion.py"), Path("src/data.py"), Path("src/boost_cv.py"),
             data_dir() / "item_meta.jsonl", data_dir() / "train.csv"]
    specification = {"base_group": base_group, "features": NAMES, "minimum_catalog_items": MIN_CATALOG_ITEMS,
                     "vocabularies": vocabularies, "unknown_code": 0,
                     "user_mode": "observed-world department counts only; ignore unknown, lower code breaks ties",
                     "inputs": {str(path): digest(path) for path in paths}}
    method = directory / "categorical_method.json"
    if method.exists() and json.loads(method.read_text()) != specification:
        raise ValueError("changed categorical experiment identity")
    method.write_text(json.dumps(specification, indent=2))
    root_path = directory / "root_metadata.npy"
    expected = W.root_metadata(load_train() if deployment else B.split0()[0])
    if root_path.exists() and not np.array_equal(np.load(root_path), expected, equal_nan=True):
        raise ValueError("root metadata changed")
    original_values, original_iterator = W.Frame.values, W.Iterator

    def values(frame, rows, metadata, count_fix):
        base = original_values(frame, rows, metadata, count_fix)
        categories = catalog[frame.item[rows]]
        mode = modes[frame.world][frame.user[rows], None]
        return np.concatenate([base, categories, mode], axis=1)

    try:
        W.Frame.values, W.Iterator = values, TypedIterator
        W.run(group, False, "root", seeds, deployment)
    finally:
        W.Frame.values, W.Iterator = original_values, original_iterator
    if not deployment:
        comparisons = {}
        for name in [f"seed{seed}" for seed in seeds] + (["bag"] if len(seeds) > 1 else []):
            control = W.OUT / f"root_fixed_{base_group}" / "validation" / f"{name}_hits.npy"
            if control.exists():
                comparisons[name] = {"control": str(control), "comparison": B.compare(
                    np.load(directory / f"{name}_hits.npy"), np.load(control), S.outer_eval()["den"])}
        (directory / "categorical_comparison.json").write_text(json.dumps(comparisons, indent=2))
        print(json.dumps({"categorical_comparisons": comparisons}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="rich_temporal_preference")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--deployment", action="store_true")
    args = parser.parse_args()
    run(args.group, args.seeds, args.deployment)
