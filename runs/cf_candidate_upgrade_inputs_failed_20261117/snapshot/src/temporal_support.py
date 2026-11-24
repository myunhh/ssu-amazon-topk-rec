from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from src import rerank as R
from src import sim_deploy as S
from src.candidate_expansion import review_path
from src.context_cache import digest, observed
from src.context_features import DAY_MS, DailyActivity
from src.data import N_ITEMS, N_USERS, Histories, data_dir

OUT = Path("runs/temporal_support_v1")
WINDOWS = (7, 30, 90)
NAMES = [f"cg_time{window}_{stat}" for window in WINDOWS for stat in ("mean", "max")]


def weighted_activity(activity: DailyActivity, candidates: np.ndarray, times: np.ndarray,
                      support: np.ndarray) -> np.ndarray:
    if support.shape != (len(candidates), len(times)):
        raise ValueError("support must align candidates and observed timestamps")
    positive = np.maximum(support, 0)
    weight = positive / np.maximum(positive.sum(1, keepdims=True), 1e-12)
    days = times // DAY_MS - activity.origin
    result = np.zeros((len(candidates), len(NAMES)), dtype=np.float32)
    end = activity.prefix.shape[1] - 1
    for index, width in enumerate(WINDOWS):
        left = np.clip(days - width, 0, end)
        right = np.clip(days + width + 1, 0, end)
        counts = (activity.prefix[candidates[:, None], right] - activity.prefix[candidates[:, None], left]).astype(np.float32)
        prior = ((activity.global_prefix[right] - activity.global_prefix[left]) / activity.global_prefix[-1]).astype(np.float32)
        density = (counts + 10 * prior) / (activity.totals[candidates, None] + 10)
        lift = np.log1p(density / np.maximum(prior, 1e-6))
        weighted = weight * lift
        result[:, 2 * index] = weighted.sum(1)
        result[:, 2 * index + 1] = weighted.max(1)
    return result


def build(world: str) -> Path:
    directory = OUT / "features" / world
    directory.mkdir(parents=True, exist_ok=True)
    review = Path(review_path(world))
    if not review.is_absolute():
        review = Path("artifacts") / review
    dependencies = [Path(__file__), Path("src/context_features.py"), Path("src/data.py"),
                    Path("src/rerank.py"), Path("src/models/cgease.py"), Path("src/models/ease.py"),
                    Path("src/candidate_expansion.py"), Path("src/sim_deploy.py"),
                    data_dir() / "train.csv", data_dir() / "item_meta.jsonl", Path("artifacts/item_bge.npy"), review,
                    S.fpath(world) / "user.npy", S.fpath(world) / "item.npy"]
    identity = {"world": world, "windows": WINDOWS, "prior_strength": 10, "CG": R.CG,
                "inputs": {str(path): digest(path) for path in dependencies}}
    identity = json.loads(json.dumps(identity))
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        record = json.loads(manifest.read_text())
        if record["identity"] != identity or record["sha256"] != digest(target):
            raise ValueError("changed temporal-support cache")
        return target
    train = observed(world)
    history = Histories.from_df(train)
    activity = DailyActivity.build(train.item_id.to_numpy(), train.timestamp.to_numpy(), N_ITEMS)
    started = time.monotonic()
    model = R.fit_cg(history, str(review.resolve()))
    matrix_sha = hashlib.sha256()
    for start in range(0, N_ITEMS, 256):
        matrix_sha.update(np.ascontiguousarray(model.B[start:start + 256]).tobytes())
    users, items = (np.load(S.fpath(world) / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if (np.diff(users) < 0).any():
        raise ValueError("unsorted candidate users")
    output = np.lib.format.open_memmap(target, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    for user in range(N_USERS):
        sl = slice(bounds[user], bounds[user + 1])
        candidates = items[sl]
        support = model.B[np.ix_(history.items[user], candidates)].T
        output[sl] = weighted_activity(activity, candidates, history.times[user], support)
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite weighted temporal features")
    del output, model, activity
    gc.collect()
    record = {"identity": identity, "names": NAMES, "sha256": digest(target),
              "cg_weights_sha256": matrix_sha.hexdigest(), "seconds": time.monotonic() - started,
              "observed_rows": len(train), "uses_target_timestamp": False}
    manifest.write_text(json.dumps(record, indent=2))
    print(json.dumps({"features_complete": world, "seconds": round(record["seconds"])}), flush=True)
    return target
