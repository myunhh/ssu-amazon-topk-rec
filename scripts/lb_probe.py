"""Public leaderboard probes around the current best blend (plan/lb-probes.md, plan/lb-probes-2.md).

Each round moves one or two settings of a reference file that already has a Public score. The leaderboard is computed
on the full test data, so the probes are judged on Public; dev numbers are measured afterwards for the record. Nothing
is uploaded.

  scores   fit ten new pointwise and ten new listwise MLPs (seeds 5-9 of both architectures) on a case
  export   one round's probe CSVs into runs/dse_rerank as lb_<name>_main.csv, validated, never overwriting
  dev      one round's probes, its base, cmix and the fixed blend scored on the dev case
The `in-*` commands are the same steps inside the case (cwd and import root = the case).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import cf_cases as C
import dse_rerank as D
import list_mlp as L
import numpy as np
import pandas as pd
import stack_blend as S

NEW = [f"mlp_s{seed}" for seed in range(5, 10)] + [f"mlp_wd_s{seed}" for seed in range(5, 10)]
CMIX = (.25, .25, .25, .25)
# Weights are on (xgb, cat, pointwise MLPs, listwise MLPs); a probe is (weights, member set, calibration, setting).
ROUNDS = {
    "1": {
        "out": "lb", "reference": "near_list_cmix_main.csv", "reference_score": 0.08951, "base": (CMIX, "10", .15),
        "probes": {
            "cmix20x2": (CMIX, "20", .15, "member count: 20 pointwise + 20 listwise MLPs"),
            "cmix_mlp60": ((.20, .20, .30, .30), "10", .15, "MLP share up to 0.6"),
            "cmix_mlp40": ((.30, .30, .20, .20), "10", .15, "MLP share down to 0.4"),
            "cmix_g20": (CMIX, "10", .20, "calibration up to 0.20"),
            "cmix_g10": (CMIX, "10", .10, "calibration down to 0.10"),
        },
    },
    "2": {
        "out": "lb2", "reference": "lb_cmix_g10_main.csv", "reference_score": 0.08955, "base": (CMIX, "10", .10),
        "probes": {
            "g10_mlp60": ((.20, .20, .30, .30), "10", .10, "MLP share 0.6 at calibration 0.10"),
            "g05": (CMIX, "10", .05, "calibration 0.05"),
            "g00": (CMIX, "10", 0., "no item calibration"),
            "g10_mlp70": ((.15, .15, .35, .35), "10", .10, "MLP share 0.7 at calibration 0.10"),
            "g05_mlp60": ((.20, .20, .30, .30), "10", .05, "MLP share 0.6 at calibration 0.05"),
        },
    },
}


def out_dir(round_id: str) -> Path:
    return C.REPO / "dse_results" / ROUNDS[round_id]["out"]


def scores() -> None:
    from src.gpu import stack

    test, frames = D.frame("test", True), {}
    for name in NEW:
        config = json.loads((D.OUT / "configs" / f"{name}.json").read_text())
        chosen = config.get("worlds", D.TRAIN_WORLDS)
        for prefix, fitter in (("", D.fit_mlp), ("list_", L.fit_list_mlp)):
            path = D.SCORES / f"{prefix}{name}.npy"
            if path.exists():
                print(json.dumps({"skipped": path.name}), flush=True)
                continue
            for world in chosen:
                frames.setdefault(world, D.frame(world, True))
            raw, _ = fitter(config, [frames[world] for world in chosen], test)
            stack.check_probabilities(raw, "mlp")
            stack.save_npy(path, raw)
            print(json.dumps({"fitted": path.name}), flush=True)


def groups(scorer, members: str) -> np.ndarray:
    """Rows xgb, cat, pointwise MLP mean, listwise MLP mean, with ten or twenty members per MLP group."""
    names = S.MLPS if members == "10" else S.MLPS + NEW
    parts = np.stack([
        np.mean([np.load(D.SCORES / f"t6_seed{seed}.npy") for seed in D.SEEDS], axis=0),
        np.load(D.SCORES / "t6_cat.npy"),
        np.mean([np.load(D.SCORES / f"{name}.npy") for name in names], axis=0),
        np.mean([np.load(D.SCORES / f"list_{name}.npy") for name in names], axis=0),
    ]).astype(np.float64)
    if parts.shape[1] != len(scorer.user):
        raise ValueError("score arrays do not match the test frame")
    return parts


def member_names(members: str) -> dict:
    names = S.MLPS if members == "10" else S.MLPS + NEW
    return {"pointwise": list(names), "listwise": [f"list_{name}" for name in names]}


def csv_bytes(scorer, raw: np.ndarray, gamma: float, cohort: np.ndarray) -> bytes:
    rows = [" ".join(map(str, row)) for row in scorer.top(raw, gamma)[cohort]]
    return pd.DataFrame({"user_id": cohort, "item_id": rows}).to_csv(index=False).encode()


def round_parts(scorer, spec: dict) -> dict[str, np.ndarray]:
    needed = {spec["base"][1], "10"} | {members for _, members, _, _ in spec["probes"].values()}
    return {members: groups(scorer, members) for members in needed}


def export(round_id: str) -> None:
    from src.data import load_test_users
    from src.gpu import worlds
    from src.validate_submission import validate

    spec, out = ROUNDS[round_id], out_dir(round_id)
    scorer = D.Scorer("final", D.frame("test", True))
    if scorer.truth is not None:
        raise ValueError("export is for the final case only")
    targets = {name: D.EXPORT / f"lb_{name}_main.csv" for name in spec["probes"]}
    existing = [str(target) for target in targets.values() if target.exists()]
    if existing:
        raise ValueError(f"refusing to replace {existing}")
    parts = round_parts(scorer, spec)
    cohort = load_test_users()
    weights, members, gamma = spec["base"]
    base_sha = hashlib.sha256(csv_bytes(scorer, np.asarray(weights) @ parts[members], gamma, cohort)).hexdigest()
    reference_sha = hashlib.sha256((D.EXPORT / spec["reference"]).read_bytes()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    C.record(out / "base_check.json", {"recomputed_base_sha256": base_sha, "reference": spec["reference"],
                                       "reference_sha256": reference_sha, "identical": base_sha == reference_sha})
    reference = pd.read_csv(D.EXPORT / spec["reference"], dtype={"item_id": str}).set_index("user_id").item_id
    for name, (weights, members, gamma, setting) in spec["probes"].items():
        target = targets[name]
        target.write_bytes(csv_bytes(scorer, np.asarray(weights) @ parts[members], gamma, cohort))
        errors = validate(str(target))
        if errors:
            target.unlink()
            raise ValueError(f"{name} export refused: {errors}")
        mine = pd.read_csv(target, dtype={"item_id": str}).set_index("user_id").item_id
        overlap = float(np.mean([len(set(a.split()) & set(b.split()))
                                 for a, b in zip(mine, reference.reindex(mine.index))]))
        C.record(D.EXPORT / f"lb_{name}_export.json", {
            "case": "final", "file": str(target.relative_to(C.REPO)), "csv_sha256": worlds.digest(target),
            "blend": {"xgb": weights[0], "cat": weights[1], "mlp_pointwise": weights[2], "mlp_listwise": weights[3]},
            "mlp_members": member_names(members), "gamma": gamma, "probed_setting": setting, "round": round_id,
            "reference": f"runs/dse_rerank/{spec['reference']} (Public {spec['reference_score']})",
            "dev": str((out / "dev.json").relative_to(C.REPO)), "validator_errors": errors,
            "mean_overlap_with_reference": overlap, "uploaded": False, "public_score": None})
        print(json.dumps({"exported": str(target), "setting": setting, "overlap": overlap}), flush=True)


def dev(round_id: str) -> None:
    spec, out = ROUNDS[round_id], out_dir(round_id)
    scorer = D.Scorer("dev", D.frame("test", True))
    parts = round_parts(scorer, spec)
    fixed = int(scorer.hits(np.asarray(L.FIXED) @ parts["10"], .15).sum())
    cmix = int(scorer.hits(np.asarray(CMIX) @ parts["10"], .15).sum())
    weights, members, gamma = spec["base"]
    base = int(scorer.hits(np.asarray(weights) @ parts[members], gamma).sum())
    probes = {}
    for name, (weights, members, gamma, setting) in spec["probes"].items():
        hits = int(scorer.hits(np.asarray(weights) @ parts[members], gamma).sum())
        probes[name] = {"setting": setting, "hits": hits, "minus_base": hits - base, "minus_cmix": hits - cmix,
                        "minus_fixed": hits - fixed}
    out.mkdir(parents=True, exist_ok=True)
    C.record(out / "dev.json", {"case": "dev", "round": round_id, "fixed_hits": fixed, "stored_dse_dev_hits": 10342,
                                "cmix_hits": cmix, "base_hits": base, "probes": probes,
                                "denominator": int(scorer.denominators.sum())})
    print((out / "dev.json").read_text(), flush=True)


def drive(command: str, case_name: str, round_id: str) -> None:
    journal = C.Journal(out_dir(round_id))
    case = C.ROOT / "cases" / case_name
    with (C.ROOT / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            C.in_case(journal, case, Path(__file__).resolve(), f"in-{command}", "--case", case_name, "--round", round_id)
            journal.status("done", command=command, case=case_name)
        except Exception as error:
            journal.status("failed", command=command, error=repr(error))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["scores", "export", "dev", "in-scores", "in-export", "in-dev"])
    parser.add_argument("--case", choices=["dev", "final"], default="final")
    parser.add_argument("--round", choices=sorted(ROUNDS), default="1")
    args = parser.parse_args()
    steps = {"in-scores": scores, "in-export": lambda: export(args.round), "in-dev": lambda: dev(args.round)}
    if args.command in steps:
        steps[args.command]()
    else:
        drive(args.command, {"export": "final", "dev": "dev"}.get(args.command, args.case), args.round)


if __name__ == "__main__":
    main()
