from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src import boost_cv as B
from src import rerank as R
from src import sim_deploy as S
from src.candidate_expansion import OUT, data_world, keys, membership, review_path
from src.context_cache import digest
from src.data import N_USERS, Histories
from src.train import pick_device


def novel_frame(world: str) -> Path:
    directory = OUT / "frames" / world
    report = directory / "manifest.json"
    if report.exists():
        saved = json.loads(report.read_text())
        for part, checksum in saved["outputs"].items():
            if digest(directory / part) != checksum:
                raise ValueError("changed novel candidate cache")
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    train, heldout = data_world(world)
    history = Histories.from_df(train)
    old = S.fpath(world)
    existing = np.sort(keys(np.load(old / "user.npy"), np.load(old / "item.npy")))
    started = time.monotonic()
    if world == "s0":
        source = Path("runs/rerank_v3cg_frame.pkl")
        frame = pd.read_pickle(source)
        source_hash = digest(source)
    else:
        if world == "test":
            checkpoints = R.FULL_ATTN
        elif world.startswith("g"):
            checkpoints = S.attn_paths(int(world[1:]))
        else:
            from src.boost_split import attn_paths
            checkpoints = attn_paths(int(world[1:]))
        components = R.Components(history, checkpoints, review_path(world), pick_device(), with_cg=True)
        frame = R.candidate_frame(components, R.item_stats(train), np.arange(N_USERS), 0, 0, cg_k=100)
        del components
        gc.collect()
        source_hash = None
    candidate_keys = keys(frame.user.to_numpy(), frame.item.to_numpy())
    frame = frame.loc[~membership(existing, candidate_keys) & (frame.rank_cg < 100)].copy()
    frame = frame.sort_values(["user", "item"], kind="stable").reset_index(drop=True)
    del candidate_keys, existing
    gc.collect()
    print(json.dumps({"stage": "novel_candidates", "world": world, "rows": len(frame),
                      "seconds": round(time.monotonic() - started)}), flush=True)
    R.add_time_feats(frame, train)
    R.add_episode_feats(frame, history)
    frame = frame.drop(columns=["z_cg", "rank_cg"])
    R.add_cg_feats(frame, history, review_path(world), "ev")
    if heldout is not None:
        truth = np.sort(keys(heldout.user_id.to_numpy(), heldout.item_id.to_numpy()))
        frame["label"] = membership(truth, keys(frame.user.to_numpy(), frame.item.to_numpy())).astype(np.float32)
    candidate_keys = keys(frame.user.to_numpy(), frame.item.to_numpy())
    if len(np.unique(candidate_keys)) != len(frame):
        raise ValueError("duplicate candidates")
    if membership(np.sort(keys(train.user_id.to_numpy(), train.item_id.to_numpy())), candidate_keys).any():
        raise ValueError("seen candidate")
    values = frame[S.FEATS].to_numpy(np.float32)
    if np.isinf(values).any():
        raise ValueError("infinite features")
    parts = {"X.npy": values, "user.npy": frame.user.to_numpy(np.int32), "item.npy": frame.item.to_numpy(np.int32)}
    if heldout is not None:
        parts["label.npy"] = frame.label.to_numpy(np.float32)
    for name, array in parts.items():
        np.save(directory / name, array)
    inputs = {str(old / f"{part}.npy"): digest(old / f"{part}.npy") for part in ("user", "item")}
    manifest = {"world": world, "rows": len(frame), "features": S.FEATS, "source_cache_sha256": source_hash,
                "old_inputs": inputs, "source_sha256": digest(Path(__file__)),
                "outputs": {name: digest(directory / name) for name in parts},
                "positive_rows": int(frame.label.sum()) if heldout is not None else None,
                "seconds": time.monotonic() - started}
    report.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"stage": "novel_features_ready", **manifest}), flush=True)
    return directory


def predict_novel(world: str) -> np.ndarray:
    directory = novel_frame(world)
    path = directory / "d5L_raw.npy"
    metadata = path.with_suffix(".json")
    models = [Path("runs/rr_v2/models") / (f"test_x_d5L_it1500_012_seed{s}.ubj" if world == "test"
                                          else f"x_d5L_seed{s}.ubj") for s in range(3)]
    if world not in ("s0", "test"):
        raise ValueError("saved ranker is valid only for outer s0 or deployment test")
    identity = {"models": {str(p): digest(p) for p in models}, "X_sha256": digest(directory / "X.npy"),
                "count_factor": 0.8, "rounds": 1500}
    if metadata.exists():
        saved = json.loads(metadata.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(path):
            raise ValueError("changed novel predictions")
        return np.load(path)
    features = np.load(directory / "X.npy", mmap_mode="r")
    prediction = np.zeros(len(features), dtype=np.float64)
    for model_path in models:
        model = xgb.Booster()
        model.load_model(model_path)
        model.set_param({"nthread": 8})
        for start in range(0, len(features), 250000):
            values = S.count_rescale(0.8)(features[start:start + 250000])
            prediction[start:start + len(values)] += model.inplace_predict(values, iteration_range=(0, 1500)) / 3
        print(json.dumps({"predicted": str(model_path), "world": world}), flush=True)
    np.save(path, prediction)
    metadata.write_text(json.dumps({"identity": identity, "sha256": digest(path)}, indent=2))
    return prediction


def evaluate() -> None:
    directory = novel_frame("s0")
    new_raw = predict_novel("s0")
    old = S.fpath("s0")
    base_raw = np.load("runs/rr_v2/x_d5L_b3_it1500_cf_raw.npy")
    base_hits = np.load("runs/rr_v2/x_d5L_b3_it1500_cf_hits.npy")
    expected, den = B.gt_denominators()
    original = pd.DataFrame({part: np.load(old / f"{part}.npy") for part in ("user", "item", "label")})
    control_hits = B.hits_of(original, base_raw, expected)
    if not np.array_equal(control_hits, base_hits):
        raise ValueError("baseline control does not reproduce")
    novel = pd.DataFrame({part: np.load(directory / f"{part}.npy") for part in ("user", "item", "label")})
    cg_rank = np.load(directory / "X.npy", mmap_mode="r")[:, S.FEATS.index("rank_cg")]
    results = []
    for k in (20, 50, 100):
        keep = cg_rank < k
        frame = pd.concat([original, novel.loc[keep]], ignore_index=True)
        for scale in (0.75, 1.0):
            raw = np.concatenate([base_raw, new_raw[keep] * scale])
            hits = B.hits_of(frame, raw, expected)
            name = f"cg{k}_scale{scale:g}"
            np.save(OUT / f"{name}_hits.npy", hits)
            result = {"name": name, "k": k, "novel_scale": scale, "new_rows": int(keep.sum()),
                      "new_positive_rows": int(novel.loc[keep, "label"].sum()), **B.compare(hits, base_hits, den)}
            results.append(result)
            print(json.dumps(result), flush=True)
    report = {"baseline_hits": int(base_hits.sum()), "denominator": int(den.sum()), "results": results,
              "note": "current d5L component; retained metadata contamination; s0 reused; no full rank-blend claim"}
    (OUT / "ranking_screen.json").write_text(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["frame", "eval"])
    parser.add_argument("--world", default="s0")
    args = parser.parse_args()
    if args.command == "frame":
        novel_frame(args.world)
    else:
        evaluate()


if __name__ == "__main__":
    main()
