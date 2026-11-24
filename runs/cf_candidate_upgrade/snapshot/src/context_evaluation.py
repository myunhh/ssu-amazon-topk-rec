from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src import boost_cv as B
from src import sim_deploy as S
from src.context_cache import OUT, digest


def evaluate(name: str, raw_path: Path, baseline: Path | None = None) -> dict:
    ev = S.outer_eval()
    users, items, labels = (S.arr("s0", key) for key in ("user", "item", "label"))
    actual = np.isin(S.keys_of(users, items), ev["va_keys"])
    if not np.array_equal(actual, labels):
        raise ValueError("cached labels disagree with dataset-derived ground truth")
    if np.isin(S.keys_of(users, items), ev["tr_keys"]).any():
        raise ValueError("seen items in candidate rows")
    raw = np.load(raw_path)
    if raw.shape != users.shape or not np.isfinite(raw).all():
        raise ValueError("invalid prediction alignment or values")
    hits = S.hits_world(users, items, labels, raw, ev["expected"])
    np.save(OUT / f"{name}_hits.npy", hits)
    result = {"name": name, "recall": float(hits.sum() / ev["den"].sum()),
              "hits": int(hits.sum()), "denominator": int(ev["den"].sum()),
              "users": len(ev["den"]), "raw_path": str(raw_path), "raw_sha256": digest(raw_path),
              "protocol": "deployment-A; retained aggregate metadata contamination; selection on s0"}
    if baseline is not None:
        result["comparison"] = B.compare(hits, np.load(baseline), ev["den"])
    historical = Path("runs/rr_v2/x_d5L_b3_it1500_cf_hits.npy")
    result["vs_previous_bag3"] = B.compare(hits, np.load(historical), ev["den"])
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result
