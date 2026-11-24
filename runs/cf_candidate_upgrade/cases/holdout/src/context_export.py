from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.context_cache import OUT, digest
from src.data import N_ITEMS, load_test_users, load_train
from src.validate_submission import validate


def verify(path: Path, reference: Path | None = None) -> dict:
    errors = validate(str(path))
    if errors:
        raise ValueError("submission validation failed: " + "; ".join(errors))
    current = pd.read_csv(path)
    expected = load_test_users()
    if current.user_id.duplicated().any() or set(current.user_id) != set(expected):
        raise ValueError("submission users differ from the test users")
    predictions = current.set_index("user_id").loc[expected, "item_id"]
    lists = [list(map(int, value.split())) for value in predictions]
    if any(len(items) != 20 or len(set(items)) != 20 for items in lists):
        raise ValueError("recommendations must have exactly 20 unique items")
    if any(min(items) < 0 or max(items) >= N_ITEMS for items in lists):
        raise ValueError("item outside the catalog")
    train = load_train()
    seen = set(zip(train.user_id, train.item_id))
    if any((user, item) in seen for user, items in zip(expected, lists) for item in items):
        raise ValueError("observed interaction included in submission")
    report = {"path": str(path), "sha256": digest(path), "rows": len(current),
              "unique_users": int(current.user_id.nunique()), "items_per_user": 20, "seen_interactions": 0}
    if reference is not None:
        previous = pd.read_csv(reference).set_index("user_id").loc[expected, "item_id"]
        overlaps = [len(set(items) & set(map(int, old.split()))) for items, old in zip(lists, previous)]
        report.update(reference=str(reference),
                      users_with_changed_set=int(sum(value < 20 for value in overlaps)),
                      mean_top20_overlap=float(np.mean(overlaps)))
    return report


def export(name: str, component_weight: float = 1.0) -> list[Path]:
    from runs.auto_submit.auto31 import build

    if not 0 < component_weight <= 1:
        raise ValueError("new-model component weight must be in (0, 1]")
    directory = OUT / "models" / name
    manifest = json.loads((directory / "manifest.json").read_text())
    cfg = manifest["configuration"]
    if cfg["predict"] != "test" or cfg["frames"] != ["s0", "s1", "s2"]:
        raise ValueError("only a completed full-data deployment model can be exported")
    for seed in cfg["seeds"]:
        if not (directory / f"seed{seed}.json").exists():
            raise ValueError("deployment training is incomplete")
    existing = [int(path.name.split("_")[0]) for path in Path("submissions").glob("[0-9]*_*.csv")]
    number = max(existing) + 1
    sampling_tag = "_ns20" if manifest.get("negative_rate") == 0.2 else ""
    suffix = f"context_{cfg['group']}{sampling_tag}_it{cfg['rounds']}_countfix0.8_calib0.15_edgecons1.5.csv"
    raw_path = directory / "raw.npy"
    blend_metadata = {"new_weight": component_weight, "new_raw": str(raw_path),
                      "new_sha256": digest(raw_path)}
    if component_weight == 1:
        paths = build(cfg["rounds"], raw_path.resolve(),
                      names=(f"{number}_{suffix}", f"{number + 1}_blend3_{suffix}"))
    else:
        previous_raw = Path("runs/rr_v2/test_raw_count0.8_d5L.npy")
        new, old = (np.load(path).astype(np.float64) for path in (raw_path, previous_raw))
        if new.shape != old.shape or not np.isfinite(new).all() or not np.isfinite(old).all():
            raise ValueError("invalid deployment component blend")
        mixed_path = OUT / "blends" / f"deploy_mix_a{round(100 * component_weight)}.npy"
        np.save(mixed_path, component_weight * new + (1 - component_weight) * old)
        blend_metadata.update({"old_raw": str(previous_raw), "old_sha256": digest(previous_raw),
                               "mixed_raw": str(mixed_path), "mixed_sha256": digest(mixed_path)})
        del new, old
        paths = build(cfg["rounds"], raw_path.resolve(), names=(f"{number}_{suffix}", ""))
        paths += build(cfg["rounds"], mixed_path.resolve(),
                       names=("", f"{number + 1}_blend3_mix{round(100 * component_weight)}_{suffix}"))
    reference = Path("submissions/32_rerank_blend3d5L_it1500_countfix0.8_calib0.15_edgecons1.5.csv")
    result = {"training_manifest": str(directory / "manifest.json"),
              "raw_sha256": digest(directory / "raw.npy"),
              "component_blend": blend_metadata,
              "postprocess_source_sha256": digest(Path("runs/auto_submit/auto31.py")),
              "files": [verify(path, reference) for path in paths]}
    (OUT / "submission_manifest.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return paths
