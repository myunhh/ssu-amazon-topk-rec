from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from src import attn2
from src import boost_cv as B
from src import boost_split as BS
from src import rerank as R
from src import sim_deploy as S
from src import world_rerank as W
from src.candidate_expansion import membership
from src.data import N_USERS, Histories, load_train
from src.gpu import emit, factors, ordering, stack, worlds
from src.gpu.candidate_models import train_world

PROPOSALS = ("noid", "mi4", "order", "shuffled")
MAIN_WORLDS = ("s0", "s1", "s2")
ALL_WORLDS = (*MAIN_WORLDS, "s3", "test")


def neighbor_candidates(index: ordering.OrderIndex, matrix: sp.csr_matrix, k: int = 50,
                        radius: int = 128, batch: int = 256) -> np.ndarray:
    if matrix.shape != (len(index.rank), index.n_items) or k < 1 or radius < 1:
        raise ValueError("invalid ordering candidate dimensions")
    ordered = np.flatnonzero(index.rank >= 0)
    ordered = ordered[np.argsort(index.rank[ordered], kind="stable")]
    count = len(ordered)
    result = np.full((matrix.shape[0], k), -1, dtype=np.int32)
    if count < 2:
        return result
    offsets = np.r_[np.arange(-min(radius, count - 1), 0), np.arange(1, min(radius, count - 1) + 1)]
    graph = sp.diags([np.full(count - abs(d), 1.0 / (1 + abs(d)), np.float32) for d in offsets],
                     offsets, shape=(count, count), format="csr")
    history = matrix[ordered].astype(np.float32)
    history = sp.diags(1 / np.sqrt(np.maximum(np.diff(history.indptr), 1))) @ history
    for start in range(0, count, batch):
        stop = min(start + batch, count)
        scores = (graph[start:stop] @ history).toarray()
        seen = matrix[ordered[start:stop]]
        row = np.repeat(np.arange(stop - start), np.diff(seen.indptr))
        scores[row, seen.indices] = 0
        top = np.argsort(-scores, axis=1, kind="stable")[:, :min(k, matrix.shape[1])]
        valid = np.take_along_axis(scores, top, axis=1) > 0
        result[ordered[start:stop], :top.shape[1]] = np.where(valid, top, -1)
    return result


def save_array(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npy")
    np.save(temporary, values)
    temporary.replace(path)


def build_world(world: str, protocol: dict, shuffled: bool, device: torch.device) -> None:
    directory = S.fpath(world)
    completion = directory / "complete.json"
    if completion.exists():
        saved = json.loads(completion.read_text())
        if saved["world_identity"] != worlds.verify(world) or saved["shuffled"] != shuffled:
            raise ValueError("candidate world provenance changed")
        if any(not (directory / name).is_file() or worlds.digest(directory / name) != value
               for name, value in saved["files"].items()):
            raise ValueError("candidate frame bytes changed")
        return
    train_world(world, protocol, device)
    observed, heldout = worlds.data_world(world)
    history = Histories.from_df(observed)
    matrix = history.csr()
    reviews = ordering.verify_reviews()
    indexes = {mode: ordering.make_index(reviews.user, reviews.item, observed.user_id.to_numpy(),
                                        observed.item_id.to_numpy(), mode, len(load_train()))
               for mode in (("observed", "shuffled") if shuffled else ("observed",))}
    root = Path("models") / world
    proposals = {name: np.load(root / name / "top100.npy")[:, :50] for name in ("noid", "mi4")}
    proposals["order"] = neighbor_candidates(indexes["observed"], matrix)
    if shuffled:
        proposals["shuffled"] = neighbor_candidates(indexes["shuffled"], matrix)
    review = Path(BS.review_agg(4 if world == "test" else int(world[1:]), observed)).resolve()
    if world in ("s0", "test"):
        alias = Path("artifacts") / ("item_review_full.npy" if world == "test" else "item_review_val20.npy")
        if not alias.exists():
            alias.symlink_to(review)
    components = R.Components(history, [str(root / f"base{seed}/model.pt") for seed in range(10)],
                              str(review), device)
    frame = R.candidate_frame(components, R.item_stats(observed), np.arange(N_USERS), 200, 30,
                              batch=128, proposals=proposals)
    del components, proposals
    gc.collect()
    torch.cuda.empty_cache()
    R.add_time_feats(frame, observed)
    R.add_episode_feats(frame, history)
    R.add_cg_feats(frame, history, str(review), "ev")
    directory.mkdir(parents=True, exist_ok=True)
    user = frame.user.to_numpy(dtype=np.int32)
    item = frame.item.to_numpy(dtype=np.int32)
    key = worlds.keys(user, item)
    if np.any(np.diff(key) <= 0) or membership(np.sort(worlds.keys(observed.user_id.to_numpy(), observed.item_id.to_numpy())), key).any():
        raise ValueError("candidates must be unique, ordered and unseen")
    save_array(directory / "user.npy", user)
    save_array(directory / "item.npy", item)
    metadata = W.root_metadata(observed)
    save_array(directory / "metadata.npy", metadata)
    save_array(directory / "X.npy", W.apply_metadata(frame[B.BASE_FEATURES].to_numpy(np.float32), item, metadata))
    flags = np.column_stack([frame[f"candidate_from_{name}"].to_numpy() if f"candidate_from_{name}" in frame
                             else np.zeros(len(frame), np.float32) for name in PROPOSALS]
                            + [frame.candidate_new.to_numpy()]).astype(np.float32)
    save_array(directory / "flags.npy", flags)
    if heldout is not None:
        truth = np.sort(worlds.keys(heldout.user_id.to_numpy(), heldout.item_id.to_numpy()))
        save_array(directory / "label.npy", membership(truth, key).astype(np.float32))
    del frame, key, history
    gc.collect()
    if world != "s3":
        from src.gpu.pipeline import features
        features(world)
        sources = [stack.JOINT / world, *(stack.DEFAULTS[name] / world for name in ("gram", "cross", "launch"))]
        names = []
        for source in sources:
            receipt = json.loads((source / "manifest.json").read_text())
            names.extend(stack.manifest_names(receipt))
        expert_values = []
        for arch in ("noid", "mi4"):
            loaded = factors.load_seed(root / arch / "factors.npz", device)
            target = directory / f"{arch}.npy"
            values = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(len(user), 4))
            for _, sl, block, _ in emit.blocks([loaded], matrix, user, item, 0, N_USERS):
                values[sl] = block
            values.flush()
            del values, loaded
            expert_values.append(target)
            names.extend(f"{arch}_{part}" for part in emit.PARTS)
        arrays = [np.load(source / "X.npy", mmap_mode="r") for source in sources]
        arrays.extend(np.load(path, mmap_mode="r") for path in expert_values)
        target = directory / "extra.npy"
        extra = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(len(user), len(names)))
        for start in range(0, len(user), stack.CHUNK):
            sl = slice(start, start + stack.CHUNK)
            extra[sl] = np.concatenate([array[sl] for array in arrays], axis=1)
            if not np.isfinite(extra[sl]).all():
                raise ValueError("nonfinite expanded candidate features")
        extra.flush()
        del arrays, extra
        factors.atomic_write(directory / "names.json", json.dumps(names))
        rt = attn2.frame_feats(user, item, observed, [str(root / f"rt{s}/model.pt") for s in range(3)], "rt", device)
        save_array(directory / "rt.npy", np.column_stack([rt["z_rt"], rt["rank_rt"]]))
        del rt
    for mode, index in indexes.items():
        target = directory / f"ordering_{mode}.npy"
        output = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(len(user), len(ordering.NAMES)))
        for start in range(0, len(user), stack.CHUNK):
            sl = slice(start, start + stack.CHUNK)
            output[sl] = ordering.feature_values(index, user[sl], item[sl])
        output.flush()
        del output
    files = ["X.npy", "user.npy", "item.npy", "flags.npy", "metadata.npy", "ordering_observed.npy"]
    if shuffled:
        files.append("ordering_shuffled.npy")
    if heldout is not None:
        files.append("label.npy")
    if world != "s3":
        files.extend(["extra.npy", "names.json", "rt.npy"])
    factors.atomic_write(completion, json.dumps({"world_identity": worlds.verify(world), "shuffled": shuffled,
                         "files": {name: worlds.digest(directory / name) for name in files}}, indent=2))
    receipt_path = Path("frame_receipts") / f"{world}.json"
    factors.atomic_write(receipt_path, completion.read_text())
    if world != "s3":
        for source in sources:
            shutil.rmtree(source)
        for path in expert_values:
            path.unlink()
    print(json.dumps({"frame_complete": world, "rows": len(user)}), flush=True)


class Frame:
    def __init__(self, world: str, arm: str, mode: str = "observed", legacy: str | None = None):
        if arm not in ("base", "neural", "order", "union") or mode not in ("observed", "shuffled", "none"):
            raise ValueError("unknown candidate arm or ordering mode")
        self.world, self.novel = world, False
        self.directory = S.fpath(world)
        flags = np.load(self.directory / "flags.npy", mmap_mode="r")
        chosen = flags[:, 4] == 0
        if arm in ("neural", "union"):
            chosen |= (flags[:, 0] > 0) | (flags[:, 1] > 0)
        order_column = 3 if mode == "shuffled" else 2
        if mode != "none" and arm in ("order", "union"):
            chosen |= flags[:, order_column] > 0
        self.rows = np.flatnonzero(chosen)
        self.user, self.item = (np.load(self.directory / f"{name}.npy", mmap_mode="r")[self.rows] for name in ("user", "item"))
        path = self.directory / "label.npy"
        self.label = np.load(path, mmap_mode="r")[self.rows] if path.exists() else None
        self.X = np.load(self.directory / "X.npy", mmap_mode="r")
        self.metadata = np.load(self.directory / "metadata.npy")
        self.names = list(S.FEATS)
        self.arrays = []
        self.source_flags = None
        if legacy is not None:
            if legacy == "aug12_rt":
                self.arrays.append(np.load(self.directory / "rt.npy", mmap_mode="r"))
                self.names.extend(["z_rt", "rank_rt"])
        else:
            self.arrays.append(np.load(self.directory / "extra.npy", mmap_mode="r"))
            self.names.extend(json.loads((self.directory / "names.json").read_text()))
            if arm != "base":
                self.source_flags = np.asarray(flags[:, [0, 1, order_column, 4]]).copy()
                if mode == "none":
                    self.source_flags[:, 2] = 0
                self.names.extend(["candidate_from_noid", "candidate_from_mi4", "candidate_from_order", "candidate_new"])
            if mode != "none":
                self.arrays.append(np.load(self.directory / f"ordering_{mode}.npy", mmap_mode="r"))
                self.names.extend(ordering.NAMES)
        self.legacy = legacy

    def __len__(self) -> int:
        return len(self.rows)

    def values(self, rows, metadata, count_fix: bool) -> np.ndarray:
        selected = self.rows[rows]
        base = W.apply_metadata(self.X[selected], self.item[rows], self.metadata)
        if count_fix:
            base = S.count_rescale(stack.COUNT_FACTOR)(base)
        parts = [base, *(array[selected] for array in self.arrays)]
        if self.source_flags is not None:
            parts.insert(2, self.source_flags[selected])
        return np.concatenate(parts, axis=1) if len(parts) > 1 else base
