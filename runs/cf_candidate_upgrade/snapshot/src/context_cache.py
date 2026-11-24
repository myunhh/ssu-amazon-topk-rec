from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from src import sim_deploy as S
from src.context_features import (
    PREF_NAMES,
    TIME_NAMES,
    DailyActivity,
    Preferences,
    department_code,
    material_vector,
)
from src.data import (
    N_ITEMS,
    N_USERS,
    Histories,
    data_dir,
    load_item_meta,
    load_train,
    split,
)

OUT: Final = Path("runs/context_v1")
NAMES: Final = (*TIME_NAMES, *PREF_NAMES)


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def observed(key: str) -> pd.DataFrame:
    if key.startswith("g") and key[1:] in ("1", "2", "3"):
        return S.inner_split(int(key[1:]))[0]
    if key in ("s0", "s1", "s2"):
        return split(load_train(), "random", 0.2, int(key[1:]))[0]
    if key == "test":
        return load_train()
    raise ValueError(f"unknown world: {key}")


def provenance(key: str) -> dict[str, str | list[str]]:
    paths = [Path(__file__), Path("src/context_features.py"), Path("src/data.py"),
             data_dir() / "train.csv", data_dir() / "item_meta.jsonl", Path("artifacts/item_clip.npy"),
             *(S.fpath(key) / f"{part}.npy" for part in ("X", "user", "item"))]
    return {"world": key, "names": list(NAMES), **{str(p): digest(p) for p in paths}}


def build(key: str) -> Path:
    target = OUT / "features" / f"{key}.npy"
    manifest = target.with_suffix(".json")
    source = provenance(key)
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["inputs"] != source or saved["sha256"] != digest(target):
            raise ValueError(f"stale or modified cache: {target}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tr = observed(key)
    hist = Histories.from_df(tr)
    u, items = (np.load(S.fpath(key) / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    if (np.diff(u) < 0).any() or len(u) != len(items):
        raise ValueError("candidate rows must be user-sorted and aligned")
    rows = load_item_meta()
    if [row["item_id"] for row in rows] != list(range(N_ITEMS)):
        raise ValueError("metadata item index mismatch")
    department = np.array([department_code(str(row.get("details", {}).get("Department", "")))
                           for row in rows], dtype=np.int64)
    material = np.stack([material_vector(" ".join([str(row.get("title", "")),
                          str(row.get("features", "")), str(row.get("details", {}).get("Material", ""))]))
                         for row in rows])
    pref = Preferences.build(np.load("artifacts/item_clip.npy"), department, material)
    daily = DailyActivity.build(tr.item_id.to_numpy(np.int64), tr.timestamp.to_numpy(np.int64), N_ITEMS)
    temp = target.with_suffix(".partial.npy")
    result = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(u), len(NAMES)))
    bounds = np.searchsorted(u, np.arange(N_USERS + 1))
    start = time.monotonic()
    for user in range(N_USERS):
        sl = slice(bounds[user], bounds[user + 1])
        candidates = items[sl].astype(np.int64)
        if not len(candidates):
            continue
        result[sl, :len(TIME_NAMES)] = daily.features(candidates, hist.times[user])
        result[sl, len(TIME_NAMES):] = pref.features(candidates, hist.items[user], hist.ratings[user])
        if user % 4000 == 0:
            print(json.dumps({"world": key, "users": user, "sec": round(time.monotonic() - start)}), flush=True)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite context features")
    result.flush()
    del result
    temp.replace(target)
    manifest.write_text(json.dumps({"inputs": source, "rows": len(u), "observed_rows": len(tr),
                                   "sha256": digest(target), "seconds": time.monotonic() - start}, indent=2))
    print(json.dumps({"built": str(target), "rows": len(u)}), flush=True)
    return target


if __name__ == "__main__":
    import sys

    for frame in sys.argv[1:]:
        build(frame)
