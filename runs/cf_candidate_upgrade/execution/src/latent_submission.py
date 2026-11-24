from __future__ import annotations

import csv
import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd  # noqa: PANDAS_OK  # Existing reranker APIs consume pandas frames.

from src import rerank as R
from src.data import N_ITEMS, Histories, load_test_users, load_train, split
from src.latent_cv import (
    BASE_FEATURES,
    ExperimentMismatch,
    choose_depth,
    ensure_manifest,
    prepare_frame,
    sha256,
)
from src.latent_experiment import ROOT, checkpoint_paths, train_models
from src.train import pick_device
from src.validate_submission import validate


@dataclass(frozen=True, slots=True)
class SubmissionDifference:
    previous: str
    same_sha256: bool
    changed_order_users: int
    changed_set_users: int
    mean_top20_overlap: float


def recommendations(path: Path) -> dict[int, tuple[int, ...]]:
    with path.open(newline="") as stream:
        return {int(row["user_id"]): tuple(map(int, row["item_id"].split())) for row in csv.DictReader(stream)}


def compare_submissions(candidate: Path, previous: Path) -> SubmissionDifference:
    current, old = recommendations(candidate), recommendations(previous)
    order_changed = sum(items != old.get(user) for user, items in current.items())
    set_changed = sum(set(items) != set(old.get(user, ())) for user, items in current.items())
    overlap = sum(len(set(items) & set(old.get(user, ()))) for user, items in current.items())
    return SubmissionDifference(str(previous), sha256(candidate) == sha256(previous),
                                order_changed, set_changed, overlap / (20 * len(current)))


def final_rankers(depth: int) -> list[lgb.Booster]:
    frame = prepare_frame()
    feats = BASE_FEATURES + [f"z_latent{depth}"]
    models = []
    for seed in range(5):
        path = ROOT / f"final_latent{depth}_seed{seed}.txt"
        if path.exists():
            model = lgb.Booster(model_file=str(path))
        else:
            print(json.dumps({"stage": "final_ranker", "seed": seed}), flush=True)
            model = R.fit_ranker(frame, 600, feats, seed)
            temporary = path.with_suffix(".tmp.txt")
            model.save_model(str(temporary))
            temporary.replace(path)
        models.append(model)
    return models


def full_scores(depth: int) -> Path:
    output = ROOT / f"test_scores_latent{depth}.npz"
    if output.exists():
        return output
    models = final_rankers(depth)
    gc.collect()
    full = load_train()
    hist = Histories.from_df(full)
    print(json.dumps({"stage": "full_candidates", "depth": depth}), flush=True)
    comp = R.Components(hist, R.FULL_ATTN, "item_review_full.npy", pick_device(),
                        {f"latent{depth}": (checkpoint_paths(depth, full=True), 0.0)})
    frame = R.candidate_frame(comp, R.item_stats(full), load_test_users(), 200, 30)
    with np.load("runs/test_scores_v3_cgev_bag5.npz") as baseline:
        if not (np.array_equal(frame["user"], baseline["user"]) and np.array_equal(frame["item"], baseline["item"])):
            raise ExperimentMismatch("full-data candidates differ from submission 24")
    R.add_time_feats(frame, full)
    R.add_episode_feats(frame, hist)
    R.add_cg_feats(frame, hist, "item_review_full.npy", "ev")
    feats = BASE_FEATURES + [f"z_latent{depth}"]
    scores = np.mean([model.predict(frame[feats]) for model in models], axis=0)
    if not np.isfinite(scores).all():
        raise ExperimentMismatch("non-finite full-data predictions")
    temporary = output.with_suffix(".tmp.npz")
    np.savez(temporary, user=frame["user"].to_numpy(), item=frame["item"].to_numpy(), score=scores)
    temporary.replace(output)
    return output


def finish() -> None:
    ensure_manifest()
    cv = json.loads((ROOT / "cv_result.json").read_text())
    depth = choose_depth(cv["scores"])
    result_path = ROOT / "result.json"
    if depth is None:
        result = {"status": "no_improvement", "cv": cv, "output": None,
                  "keep": "submissions/24_rerank_v3_cgev_bag5_calib0.15_edge1.5.csv"}
        result_path.write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        return
    output = Path(f"submissions/26_rerank_v3_cgev_latent{depth}_bag5_calib0.15_edge1.5.csv")
    if output.exists():
        if result_path.exists():
            prior = json.loads(result_path.read_text())
            if prior.get("sha256") == sha256(output) and prior.get("cv") == cv:
                print(json.dumps(prior), flush=True)
                return
        raise ExperimentMismatch(f"existing output has no matching completed result: {output}")
    train_models(full_depth=depth)
    score_path = full_scores(depth)
    full = load_train()
    tr, va = split(full, "random", 0.2, 0)
    with np.load(score_path) as archive:
        frame = pd.DataFrame({"user": archive["user"], "item": archive["item"], "score": archive["score"]})
    items = frame["item"].to_numpy()
    frame["rr"] = R.calibrate(frame["score"].to_numpy(), items, 0.25 * np.bincount(full.item_id, minlength=N_ITEMS), 0.15)
    frame["rr"] *= (R.edge_ratio(full, tr, va) ** 1.5)[items]
    top = frame.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
    rec = top.groupby("user")["item"].apply(lambda row: " ".join(map(str, row)))
    users = load_test_users()
    candidate = ROOT / "candidate.csv"
    pd.DataFrame({"user_id": users, "item_id": rec.reindex(users).to_numpy()}).to_csv(candidate, index=False)
    errors = validate(str(candidate))
    if list(recommendations(candidate)) != users.tolist():
        errors.append("submission user order differs from test.csv")
    if errors:
        raise ExperimentMismatch("; ".join(errors))
    comparisons = [compare_submissions(candidate, path) for path in sorted(Path("submissions").glob("*.csv"))]
    duplicates = [difference.previous for difference in comparisons
                  if difference.same_sha256 or difference.changed_set_users == 0]
    result = {"status": "duplicate" if duplicates else "submission_ready", "cv": cv,
              "output": None if duplicates else str(output), "sha256": sha256(candidate),
              "validation": "OK", "users": len(users), "duplicates": duplicates,
              "comparisons": [asdict(difference) for difference in comparisons]}
    if not duplicates:
        candidate.replace(output)
    result_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
