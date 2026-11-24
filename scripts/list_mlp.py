"""Listwise-loss MLP members for the T6 + MLP10 blend (plan/listwise-mlp.md).

Reference is the fixed blend behind runs/dse_rerank/t6_near6_mlp10_main.csv: .25 T6 XGBoost bag3 + .25 T6 CatBoost
+ .5 mean of the ten pointwise MLPs, item calibration 0.15. The ten listwise members reuse those configs and add a
per-user softmax term to the BCE loss. Gates fixed before the run: the better of C_new and C_mix must beat the fixed
blend by >= 62 dev hits; on the holdout case its block-bootstrap lower bound must exceed 0. Only then does `export`
write a submission-format CSV; nothing is uploaded.

  fit      fit the ten listwise MLPs into the case's runs/dse_scores as list_<name>.npy (missing ones only)
  dev      dev hits of the fixed blend, C_new and C_mix; gate 1
  apply    on the holdout case: the chosen candidate against the fixed blend; gate 2 (not_run when gate 1 failed)
  export   on the final case: Top20 CSV of the chosen candidate into runs/dse_rerank, validated
The `in-*` commands are the same steps inside the case (cwd and import root = the case).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import time
from pathlib import Path

import cf_cases as C
import dse_rerank as D
import numpy as np
import pandas as pd
import stack_blend as S

OUT = C.REPO / "dse_results" / "list"
BATCH_USERS, LAMBDA = 128, 1.0
CANDIDATES = {"c_new": (.25, .25, 0., .5), "c_mix": (.25, .25, .25, .25)}  # weights on xgb, cat, mlp_old, mlp_list
FIXED = (.25, .25, .5, 0.)


def sampled_groups(frames: list, seed: int, rate: float, names: list[str]):
    """`dse_rerank.sampled_table` plus one group id per row (world index * 10**6 + user), checked contiguous."""
    values, labels, weights, _, stats = D.sampled_table(frames, seed, rate, names)
    plan = D.Sampled(frames, seed, rate, names)
    groups = np.concatenate([index * 10**6 + np.asarray(part.user)[rows].astype(np.int64)
                             for index, (part, rows) in enumerate(zip(frames, plan.rows))])
    if len(groups) != len(labels) or np.any(np.diff(groups) < 0):
        raise ValueError("sampled rows must stay grouped by world and user")
    return values, labels, weights, groups, stats


def list_loss(logits, target, weight, mask):
    """Mean over users with a positive of -mean_p(z_p - logsumexp_j(z_j + log w_j)); padding is masked out."""
    import torch

    corrected = torch.where(mask, logits + torch.log(weight), -torch.inf)
    log_norm = torch.logsumexp(corrected, dim=1)
    positive = (target > 0) & mask
    count = positive.sum(dim=1)
    keep = count > 0
    if not keep.any():
        return logits.sum() * 0
    per_user = -((logits - log_norm[:, None]) * positive).sum(dim=1)
    return (per_user[keep] / count[keep]).mean()


def fit_list_mlp(config: dict, frames: list, test, *, checkpoint_path: Path | None = None) -> tuple[np.ndarray, dict]:
    """`dse_rerank.fit_mlp` with user batches and BCE + LAMBDA x listwise loss; output stays sigmoid(z)."""
    import torch
    import torch.nn.functional as F

    seed = config.get("seed", 0)
    params = {"hidden": [512, 256, 128], "epochs": 6, "learning_rate": 2e-3, "weight_decay": 1e-5, "dropout": .1,
              **config.get("mlp", {})}
    values, labels, weights, groups, sampling = sampled_groups(frames, seed, config.get("negative_rate", .2), test.names)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    sample = values[np.random.default_rng(seed).choice(len(values), 500000, replace=False)]
    edges = torch.tensor(np.nanquantile(sample, np.linspace(0, 1, 257)[1:-1], axis=0).T.copy(), dtype=torch.float32,
                         device=device)

    def normal_scores(block: np.ndarray) -> torch.Tensor:
        raw = torch.from_numpy(np.ascontiguousarray(block.T)).to(device)
        share = (torch.searchsorted(edges, raw).float() + .5) / 256
        return torch.where(torch.isnan(raw), 0.0, 2 ** .5 * torch.erfinv(2 * share - 1)).T.contiguous()

    inputs = torch.cat([normal_scores(values[start:start + 500000]) for start in range(0, len(values), 500000)])
    del values
    target, weight = torch.from_numpy(labels).to(device), torch.from_numpy(weights).to(device)
    starts_np = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
    starts = torch.from_numpy(starts_np).to(device)
    lengths = torch.from_numpy(np.diff(np.r_[starts_np, len(groups)])).to(device)
    layers, width = [], inputs.shape[1]
    for hidden in params["hidden"]:
        layers += [torch.nn.Linear(width, hidden), torch.nn.SiLU(), torch.nn.Dropout(params["dropout"])]
        width = hidden
    body = torch.nn.Sequential(*layers, torch.nn.Linear(width, 1)).to(device)
    optimizer = torch.optim.AdamW(body.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    per_epoch = math.ceil(len(starts_np) / BATCH_USERS)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, params["learning_rate"], total_steps=params["epochs"] * per_epoch)
    history = []
    for epoch in range(params["epochs"]):
        body.train()
        order, totals = torch.randperm(len(starts_np), device=device), np.zeros(2)
        for step in range(per_epoch):
            batch = order[step * BATCH_USERS:(step + 1) * BATCH_USERS]
            size = lengths[batch]
            offsets = torch.arange(int(size.max()), device=device)
            mask = offsets[None, :] < size[:, None]
            rows = (starts[batch][:, None] + offsets[None, :]).clamp_max(len(target) - 1)
            flat = rows[mask]
            out = body(inputs[flat]).squeeze(1)
            logits = torch.zeros(mask.shape, device=device).masked_scatter(mask, out)
            bce = F.binary_cross_entropy_with_logits(out, target[flat], weight[flat])
            ranking = list_loss(logits, target[rows], weight[rows], mask)
            loss = bce + LAMBDA * ranking
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            totals += (bce.item(), ranking.item())
        history.append((totals / per_epoch).tolist())
        print(json.dumps({"list_mlp_epoch": epoch + 1, "bce": history[-1][0], "listwise": history[-1][1]}), flush=True)
    del inputs
    body.eval()
    raw = np.empty(len(test), np.float32)
    with torch.no_grad():
        for start in range(0, len(test), 250000):
            rows = slice(start, min(start + 250000, len(test)))
            raw[rows] = torch.sigmoid(body(normal_scores(test.values(rows, None, True))).squeeze(1)).cpu().numpy()
    if checkpoint_path is not None:
        from mlp_checkpoint import save_checkpoint

        save_checkpoint(checkpoint_path, body, edges, test.names, params, config, "listwise")
    return raw, {"parameters": params, "lambda": LAMBDA, "batch_users": BATCH_USERS, "loss_history": history,
                 "sampling": sampling}


def fit() -> None:
    from src.gpu import stack

    test, frames = D.frame("test", True), {}
    for name in S.MLPS:
        path = D.SCORES / f"list_{name}.npy"
        if path.exists():
            print(json.dumps({"skipped": f"list_{name}"}), flush=True)
            continue
        config = json.loads((D.OUT / "configs" / f"{name}.json").read_text())
        chosen = config.get("worlds", D.TRAIN_WORLDS)
        for world in chosen:
            frames.setdefault(world, D.frame(world, True))
        started = time.time()
        raw, details = fit_list_mlp(config, [frames[world] for world in chosen], test)
        stack.check_probabilities(raw, "mlp")
        stack.save_npy(path, raw)
        print(json.dumps({"fitted": f"list_{name}", "seconds": round(time.time() - started),
                          "loss_history": details["loss_history"]}), flush=True)


def parts_of(scorer) -> np.ndarray:
    """Rows of xgb, cat, mlp_old, mlp_list scores on the case's test frame."""
    parts = np.stack([
        np.mean([np.load(D.SCORES / f"t6_seed{seed}.npy") for seed in D.SEEDS], axis=0),
        np.load(D.SCORES / "t6_cat.npy"),
        np.mean([np.load(D.SCORES / f"{name}.npy") for name in S.MLPS], axis=0),
        np.mean([np.load(D.SCORES / f"list_{name}.npy") for name in S.MLPS], axis=0),
    ]).astype(np.float64)
    if parts.shape[1] != len(scorer.user):
        raise ValueError("score arrays do not match the test frame")
    return parts


def blended(parts: np.ndarray) -> dict[str, np.ndarray]:
    return {"fixed": np.asarray(FIXED) @ parts, **{name: np.asarray(w) @ parts for name, w in CANDIDATES.items()}}


def spread(score: np.ndarray, user: np.ndarray) -> dict[str, float]:
    """Mean score and mean within-user standard deviation."""
    count = np.bincount(user)
    mean = np.bincount(user, weights=score) / np.maximum(count, 1)
    var = np.bincount(user, weights=score**2) / np.maximum(count, 1) - mean**2
    return {"mean": float(score.mean()), "within_user_std": float(np.sqrt(np.maximum(var[count > 0], 0)).mean())}


def dev() -> None:
    scorer = D.Scorer("dev", D.frame("test", True))
    parts = parts_of(scorer)
    hits = {name: scorer.hits(raw) for name, raw in blended(parts).items()}
    chosen = "c_new" if hits["c_new"].sum() > hits["c_mix"].sum() else "c_mix"
    delta = hits[chosen] - hits["fixed"]
    OUT.mkdir(parents=True, exist_ok=True)
    C.record(OUT / "dev.json", {
        "case": "dev", "fixed_hits": int(hits["fixed"].sum()), "c_new_hits": int(hits["c_new"].sum()),
        "c_mix_hits": int(hits["c_mix"].sum()), "chosen": chosen, "delta_hits": int(delta.sum()),
        "interval": scorer.interval(delta), "denominator": int(scorer.denominators.sum()),
        "gate1": int(delta.sum()) >= D.MARGIN_HITS, "margin_hits": D.MARGIN_HITS, "stored_dse_dev_hits": 10342,
        "candidates": CANDIDATES, "lambda": LAMBDA, "batch_users": BATCH_USERS,
        "scale": {"mlp_old": spread(parts[2], scorer.user), "mlp_list": spread(parts[3], scorer.user)},
        "alone_hits": {"mlp_old": int(scorer.hits(parts[2]).sum()), "mlp_list": int(scorer.hits(parts[3]).sum())}})
    print((OUT / "dev.json").read_text(), flush=True)


def apply(case_name: str) -> None:
    decision = json.loads((OUT / "dev.json").read_text())
    target = OUT / f"{case_name}.json"
    if not decision["gate1"]:
        C.record(target, {"case": case_name, "status": "not_run", "reason": "gate1 failed on dev"})
    else:
        scorer = D.Scorer(case_name, D.frame("test", True))
        scores = blended(parts_of(scorer))
        fixed, candidate = scorer.hits(scores["fixed"]), scorer.hits(scores[decision["chosen"]])
        delta = candidate - fixed
        interval = scorer.interval(delta)
        C.record(target, {"case": case_name, "status": "run", "chosen": decision["chosen"],
                          "fixed_hits": int(fixed.sum()), "candidate_hits": int(candidate.sum()),
                          "delta_hits": int(delta.sum()), "interval": interval, "gate2": interval[0] > 0,
                          "bootstrap_seed": D.BOOTSTRAP_SEED, "denominator": int(scorer.denominators.sum())})
    print(target.read_text(), flush=True)


def export() -> None:
    from src.gpu import worlds
    from src.validate_submission import validate

    decision = json.loads((OUT / "dev.json").read_text())
    if not (decision["gate1"] and json.loads((OUT / "holdout.json").read_text()).get("gate2")):
        raise ValueError("export requires both gates")
    scorer = D.Scorer("final", D.frame("test", True))
    if scorer.truth is not None:
        raise ValueError("export is for the final case only")
    target = D.EXPORT / "list_main.csv"
    if target.exists():
        raise ValueError(f"refusing to replace {target}")
    target.write_bytes(scorer.csv(blended(parts_of(scorer))[decision["chosen"]]))
    errors = validate(str(target))
    if errors:
        target.unlink()
        raise ValueError(f"export refused: {errors}")
    best = pd.read_csv(D.EXPORT / "t6_near6_mlp10_main.csv", dtype={"item_id": str}).set_index("user_id").item_id
    mine = pd.read_csv(target, dtype={"item_id": str}).set_index("user_id").item_id
    overlap = float(np.mean([len(set(a.split()) & set(b.split())) for a, b in zip(mine, best.reindex(mine.index))]))
    C.record(D.EXPORT / "list_export.json", {
        "case": "final", "file": str(target.relative_to(C.REPO)), "csv_sha256": worlds.digest(target),
        "chosen": decision["chosen"], "weights": CANDIDATES[decision["chosen"]], "gamma": D.GAMMA,
        "validator_errors": errors, "mean_overlap_with_t6_near6_mlp10": overlap, "uploaded": False, "public_score": None})
    print(json.dumps({"exported": str(target), "mean_overlap_with_t6_near6_mlp10": overlap}), flush=True)


def drive(command: str, case_name: str) -> None:
    journal = C.Journal(OUT)
    case = C.ROOT / "cases" / case_name
    with (C.ROOT / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            C.in_case(journal, case, Path(__file__).resolve(), f"in-{command}", "--case", case_name)
            journal.status("done", command=command, case=case_name)
        except Exception as error:
            journal.status("failed", command=command, error=repr(error))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fit", "dev", "apply", "export", "in-fit", "in-dev", "in-apply", "in-export"])
    parser.add_argument("--case", choices=["dev", "holdout", "final"], default="dev")
    args = parser.parse_args()
    steps = {"in-fit": fit, "in-dev": dev, "in-export": export, "in-apply": lambda: apply(args.case)}
    if args.command in steps:
        steps[args.command]()
    else:
        drive(args.command, {"dev": "dev", "export": "final"}.get(args.command, args.case))


if __name__ == "__main__":
    main()
