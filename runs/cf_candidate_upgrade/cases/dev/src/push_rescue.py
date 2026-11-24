from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import sim_deploy as S
from src import world_rerank as W
from src.candidate_expansion import keys, membership
from src.context_cache import digest
from src.core_prior import CandidateFrame
from src.data import N_ITEMS, load_train
from src.rescue_features import NAMES, OUT, build

GROUP = "freedom_rescue"


def transformed(values: np.ndarray, items: np.ndarray, metadata: np.ndarray, count_fix: bool) -> np.ndarray:
    result = values.copy()
    result[:, NAMES.index("meta_avg_rating")] = metadata[items, 0]
    result[:, NAMES.index("meta_log_nrating")] = metadata[items, 1]
    if count_fix:
        col = NAMES.index("item_logpop")
        result[:, col] = np.log1p(0.8 * np.expm1(result[:, col]))
        result[:, NAMES.index("user_len")] *= 0.8
    return result


class Frame:
    def __init__(self, world: str, novel: bool, group: str):
        if novel or group != GROUP:
            raise ValueError("rescue frame requires its own fixed candidate group")
        self.world, self.novel, self.group = world, False, group
        self.directory = build(world)
        self.X, self.user, self.item = (np.load(self.directory / f"{name}.npy", mmap_mode="r") for name in ("X", "user", "item"))
        label = self.directory / "label.npy"
        self.label = np.load(label, mmap_mode="r") if label.exists() else None
        if self.X.shape != (len(self.user), len(NAMES)) or len(self.item) != len(self.user):
            raise ValueError("unaligned rescue frame")

    def values(self, rows, metadata: np.ndarray | None, count_fix: bool) -> np.ndarray:
        if metadata is None:
            raise ValueError("rescue requires explicit root metadata")
        return transformed(self.X[rows], self.item[rows], metadata, count_fix)


def run(seeds: list[int], deployment: bool) -> None:
    worlds = ("s0", "s1", "s2", "test") if deployment else ("g1", "g2", "g3", "s0")
    for world in worlds:
        build(world)
    directory = W.OUT / f"root_fixed_{GROUP}" / ("deployment" if deployment else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), Path("src/rescue_features.py"), Path("src/world_rerank.py"),
             *(OUT / world / "manifest.json" for world in worlds)]
    specification = {"features": NAMES, "count_factor": 0.8, "graph_epoch": 100,
                     "inputs": {str(path): digest(path) for path in paths},
                     "root_metadata": "runtime-only root T locally, F at deployment; cache columns are NaN"}
    method = directory / "rescue_method.json"
    if method.exists() and json.loads(method.read_text()) != specification:
        raise ValueError("changed rescue method identity")
    method.write_text(json.dumps(specification, indent=2))
    root_path = directory / "root_metadata.npy"
    expected = W.root_metadata(load_train() if deployment else B.split0()[0])
    if root_path.exists() and not np.array_equal(np.load(root_path), expected, equal_nan=True):
        raise ValueError("root metadata changed")
    original_frame, original_features = W.Frame, S.FEATS
    W.EXTRAS[GROUP] = (None, [])
    try:
        W.Frame, S.FEATS = Frame, NAMES
        W.run(GROUP, False, "root", seeds, deployment)
    finally:
        W.Frame, S.FEATS = original_frame, original_features


def evaluate_rescue(control: Path) -> None:
    directory = W.OUT / f"root_fixed_{GROUP}" / "validation"
    path = directory / "raw_0.npy"
    novel_frame = build("s0")
    new_users, new_items, new_labels = (np.load(novel_frame / f"{part}.npy") for part in ("user", "item", "label"))
    new_raw = np.load(path)
    users, items, labels = (S.arr("s0", part) for part in ("user", "item", "label"))
    raw = np.load(control)
    if raw.shape != labels.shape or new_raw.shape != new_labels.shape:
        raise ValueError("prediction length mismatch")
    if not np.isfinite(raw).all() or not np.isfinite(new_raw).all() or min(raw.min(), new_raw.min()) < 0:
        raise ValueError("invalid probability predictions")
    old_keys = keys(users, items)
    keep = ~membership(np.sort(old_keys), keys(new_users, new_items))
    ev = S.outer_eval()
    denominator = ev["den"]
    if not np.array_equal(np.isin(keys(new_users, new_items), ev["va_keys"]), new_labels):
        raise ValueError("rescue ground truth mismatch")
    if not np.array_equal(np.isin(old_keys, ev["va_keys"]), labels):
        raise ValueError("control ground truth mismatch")
    counts = np.bincount(B.split0()[0].item_id, minlength=N_ITEMS)
    base = CandidateFrame(users, items)
    base_top = base.top20(base.calibrate(raw, (0.25 * counts, 0.15)))
    base_hits = labels[base_top].sum(1)
    union_users = np.concatenate([users, new_users[keep]])
    union_items = np.concatenate([items, new_items[keep]])
    union_labels = np.concatenate([labels, new_labels[keep]])
    order = np.argsort(union_users, kind="stable")
    frame = CandidateFrame(union_users[order], union_items[order])
    union_labels = union_labels[order]
    is_new = np.concatenate([np.zeros(len(users), dtype=bool), np.ones(int(keep.sum()), dtype=bool)])[order]
    results = []
    for scale in (0.5, 1.0):
        union_raw = np.concatenate([raw, scale * new_raw[keep]])[order]
        chosen = frame.top20(frame.calibrate(union_raw, (0.25 * counts, 0.15)))
        hits = union_labels[chosen].sum(1)
        recovered = (union_labels[chosen] * is_new[chosen]).sum(1)
        displaced = base_hits - (union_labels[chosen] * ~is_new[chosen]).sum(1)
        name = f"rescue_scale{scale:g}"
        np.save(directory / f"{name}_hits.npy", hits)
        record = {"scale": scale, "novel_selected": int(is_new[chosen].sum()),
                  "novel_hits": int(recovered.sum()), "net_old_hit_loss": int(displaced.sum()),
                  **B.compare(hits, base_hits, denominator)}
        results.append(record)
        print(json.dumps({"rescue_probe": record}), flush=True)
    report = {"control": str(control), "control_hits": int(base_hits.sum()), "new_rows": int(keep.sum()),
              "new_positive_rows": int(new_labels[keep].sum()), "results": results,
              "inputs": {str(p): digest(p) for p in [Path(__file__), control, path, novel_frame / "manifest.json"]},
              "scope": "reused-s0 component union with two predeclared scales; not final blend or Public"}
    (directory / "rescue_evaluation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--deployment", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--control", type=Path, default=W.OUT / "root_fixed_rich_temporal_preference/validation/raw_0.npy")
    args = parser.parse_args()
    if not args.evaluate_only:
        run(args.seeds, args.deployment)
    if not args.deployment:
        evaluate_rescue(args.control)
