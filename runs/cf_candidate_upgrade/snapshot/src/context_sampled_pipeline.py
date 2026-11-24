from __future__ import annotations

import json
from pathlib import Path

from src.context_cache import OUT
from src.context_evaluation import evaluate
from src.context_export import export
from src.context_sampling import run_sampled
from src.context_training import Experiment


def finish() -> None:
    control = run_sampled(Experiment("sampled_baseline", "baseline", ("g1", "g2", "g3"),
                                     "s0", 1500, 0.02, (0,)))
    evaluate("sampled_baseline", control, Path("runs/rr_v2/x_d5L_b1_it1500_cf_hits.npy"))
    cfg = Experiment("sampled_preference", "preference", ("g1", "g2", "g3"), "s0", 1500, 0.02, (0, 1, 2))
    raw = run_sampled(cfg)
    evaluate("sampled_preference_seed0", OUT / "models" / cfg.name / "seed0.npy",
             OUT / "sampled_baseline_hits.npy")
    result = evaluate("sampled_preference", raw)
    decision = {"stage": "deployment_training", "configuration": cfg.name, "confirmation": result,
                "limitation": "retained metadata contamination; one reused outer split; sampled negatives"}
    (OUT / "sampled_selection.json").write_text(json.dumps(decision, indent=2))
    name = "sampled_deploy_preference"
    run_sampled(Experiment(name, "preference", ("s0", "s1", "s2"), "test", 1500, 0.02, (0, 1, 2)))
    paths = export(name)
    decision.update({"stage": "artifacts_ready", "submissions": [str(path) for path in paths]})
    (OUT / "sampled_selection.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision), flush=True)


if __name__ == "__main__":
    finish()
