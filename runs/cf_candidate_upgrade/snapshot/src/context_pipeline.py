from __future__ import annotations

import json
from typing import Literal

from src.context_cache import OUT
from src.context_evaluation import evaluate
from src.context_export import export
from src.context_training import Experiment, run


def finish() -> None:
    groups: tuple[Literal["time", "preference", "both"], ...] = ("time", "preference", "both")
    screens = {group: json.loads((OUT / f"screen_{group}.json").read_text()) for group in groups}
    selected = max(groups, key=lambda group: screens[group]["hits"])
    decision = {"selected_group": selected, "screen_scores": {g: r["recall"] for g, r in screens.items()},
                "rule": "highest fixed-screen hit count among new feature groups",
                "scope": "single seed and split screening; no general improvement claim",
                "stage": "confirmation_training"}
    (OUT / "selection.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision), flush=True)
    confirm = f"confirm_{selected}"
    raw = run(Experiment(confirm, selected, ("g1", "g2", "g3"), "s0", 1500, 0.02, (0, 1, 2)))
    result = evaluate(confirm, raw)
    decision.update({"confirmation": result, "stage": "deployment_training"})
    (OUT / "selection.json").write_text(json.dumps(decision, indent=2))
    deployment = f"deploy_{selected}"
    run(Experiment(deployment, selected, ("s0", "s1", "s2"), "test", 1500, 0.02, (0, 1, 2)))
    paths = export(deployment)
    decision.update({"stage": "artifacts_ready", "submissions": [str(path) for path in paths]})
    (OUT / "selection.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps({"stage": "artifacts_ready", "submissions": decision["submissions"]}), flush=True)


if __name__ == "__main__":
    finish()
