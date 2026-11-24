from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.context_blending import compare_blends
from src.context_cache import OUT, digest
from src.context_evaluation import evaluate
from src.context_export import export
from src.context_sampling import run_sampled
from src.context_training import Experiment


def finish() -> None:
    components = [OUT / "models" / "sampled_baseline" / "seed0.npy"]
    for seed in (1, 2):
        name = f"sampled_baseline_s{seed}"
        run_sampled(Experiment(name, "baseline", ("g1", "g2", "g3"), "s0", 1500, 0.02, (seed,)))
        components.append(OUT / "models" / name / f"seed{seed}.npy")
    raw = np.zeros(len(np.load(components[0], mmap_mode="r")), dtype=np.float64)
    for path in components:
        raw += np.load(path) / len(components)
    raw_path = OUT / "blends" / "sampled_baseline_bag3.npy"
    np.save(raw_path, raw)
    del raw
    (OUT / "baseline_bag3_components.json").write_text(json.dumps({
        "components": [{"path": str(path), "sha256": digest(path), "weight": 1 / 3} for path in components]
    }, indent=2))
    result = evaluate("sampled_baseline_bag3", raw_path)
    evaluate("sampled_preference_matched_bag3", OUT / "models" / "sampled_preference" / "raw.npy",
             OUT / "sampled_baseline_bag3_hits.npy")
    blends = compare_blends(raw_path, Path("runs/rr_v2/x_d5L_b3_it1500_cf_raw.npy"), "sampled_baseline_plus_old")
    best = max([{"new_weight": 1.0, **result}, *blends], key=lambda row: row["hits"])
    decision = {"selected_group": "baseline", "stage": "deployment_training", "confirmation": result,
                "component_new_weight": best["new_weight"], "selected_component_result": best,
                "selection_rule": "highest local hits among sampled-baseline component candidates with at least 25% new-model weight; old-only excluded",
                "beats_old_component": best["vs_previous_bag3"]["extra_hits"] > 0,
                "limitation": "single reused outer split; retained metadata contamination; blend-weight selection"}
    (OUT / "final_selection.json").write_text(json.dumps(decision, indent=2))
    name = "sampled_deploy_baseline"
    run_sampled(Experiment(name, "baseline", ("s0", "s1", "s2"), "test", 1500, 0.02, (0, 1, 2)))
    paths = export(name, component_weight=float(best["new_weight"]))
    decision.update({"stage": "artifacts_ready", "submissions": [str(path) for path in paths]})
    (OUT / "final_selection.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision), flush=True)


if __name__ == "__main__":
    finish()
