from __future__ import annotations

import argparse
import json
from datetime import date, datetime
from pathlib import Path

import numpy as np

from src import sim_deploy as S
from src.candidate_expansion import data_world
from src.context_cache import digest
from src.data import N_ITEMS, N_USERS, Histories, data_dir, load_item_meta

OUT = Path("runs/leaderboard_push_20261114/launch/features")
NAMES = ["listing_date_known", "listing_after_user_first", "listing_after_user_last",
         "listing_after_user_median", "listing_nearest_activity", "activity_after_listing_fraction",
         "listing_to_first_observed_sale", "observed_sales_before_listing_fraction"]
MILLISECONDS_PER_DAY = 86_400_000


def parse_day(value) -> tuple[float, bool]:
    if not isinstance(value, str):
        return 0.0, False
    try:
        parsed = datetime.strptime(value.replace("\u200e", "").strip(), "%B %d, %Y").date()
    except ValueError:
        return 0.0, False
    return float((parsed - date(1970, 1, 1)).days), True


def user_features(candidate_days: np.ndarray, known: np.ndarray, activity: np.ndarray,
                  first_sale: np.ndarray, before_fraction: np.ndarray) -> np.ndarray:
    if not len(activity) or np.any(np.diff(activity) < 0):
        raise ValueError("nonempty chronological observed activity required")
    position = np.searchsorted(activity, candidate_days, side="left")
    lo, hi = np.maximum(position - 1, 0), np.minimum(position, len(activity) - 1)
    nearest = np.minimum(np.abs(candidate_days - activity[lo]), np.abs(candidate_days - activity[hi]))
    output = np.stack([known, candidate_days - activity[0], candidate_days - activity[-1],
                       candidate_days - np.median(activity), nearest,
                       (len(activity) - position) / len(activity), first_sale - candidate_days,
                       before_fraction], axis=1).astype(np.float32)
    output[~known] = 0
    output[:, 6] = np.where(np.isfinite(first_sale) & known, output[:, 6], 0)
    return output


def build(world: str) -> Path:
    directory = OUT / world
    directory.mkdir(parents=True, exist_ok=True)
    frame = S.fpath(world)
    paths = [Path(__file__), Path("src/candidate_expansion.py"), Path("src/context_cache.py"),
             Path("src/data.py"), Path("src/sim_deploy.py"), Path("src/boost_cv.py"),
             data_dir() / "train.csv", data_dir() / "item_meta.jsonl",
             frame / "user.npy", frame / "item.npy"]
    identity = {"world": world, "names": NAMES, "date_parser": "English month/day/year; UTC epoch days; explicit missing flag",
                "inputs": {str(path): digest(path) for path in paths}}
    target, manifest = directory / "X.npy", directory / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed listing-date cache")
        return target
    meta = load_item_meta()
    if [row["item_id"] for row in meta] != list(range(N_ITEMS)):
        raise ValueError("catalog order mismatch")
    parsed = [parse_day((row.get("details") or {}).get("Date First Available")) for row in meta]
    launch = np.array([entry[0] for entry in parsed], dtype=np.float64)
    known = np.array([entry[1] for entry in parsed], dtype=bool)
    observed, _ = data_world(world)
    history = Histories.from_df(observed)
    item_ids = observed.item_id.to_numpy()
    observed_days = observed.timestamp.to_numpy() / MILLISECONDS_PER_DAY
    first = np.full(N_ITEMS, np.inf)
    np.minimum.at(first, item_ids, observed_days)
    count = np.bincount(item_ids, minlength=N_ITEMS)
    before = np.bincount(item_ids, weights=known[item_ids] & (observed_days < launch[item_ids]), minlength=N_ITEMS)
    before_fraction = before / np.maximum(count, 1)
    users, items = (np.load(frame / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if len(users) != len(items) or (np.diff(users) < 0).any():
        raise ValueError("unaligned candidates")
    bounds = np.searchsorted(users, np.arange(N_USERS + 1))
    partial = target.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(users), len(NAMES)))
    for user in range(N_USERS):
        sl = slice(bounds[user], bounds[user + 1])
        candidates = items[sl]
        output[sl] = user_features(launch[candidates], known[candidates], history.times[user] / MILLISECONDS_PER_DAY,
                                   first[candidates], before_fraction[candidates])
    output.flush()
    if not np.isfinite(output).all():
        raise ValueError("nonfinite listing-date features")
    del output
    if any(digest(Path(path)) != checksum for path, checksum in identity["inputs"].items()):
        raise ValueError("listing-date inputs changed")
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "names": NAMES, "sha256": digest(target),
                                   "observed_rows": len(observed), "known_listing_dates": int(known.sum())}, indent=2))
    print(json.dumps({"listing_features": world, "known_dates": int(known.sum())}), flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0", "g1", "g2", "g3"])
    args = parser.parse_args()
    for world in args.worlds:
        build(world)
