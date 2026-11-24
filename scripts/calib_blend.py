"""Compare tgt12/row10 score and Top20-rank blends on two local splits, then export five files."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import subprocess
from pathlib import Path

import cf_cases as C
import dse_rerank as D
import numpy as np
import pandas as pd
import post_calib as P

OUT = C.REPO / "dse_results/calib_blend"
CASES = ("dev", "holdout")
PERCENTS = (80, 65, 50, 35, 20)
VARIANTS = {f"{method}_t{percent}": (method, percent) for method in ("score", "rank") for percent in PERCENTS}
PARENTS = {
    "tgt12": "d76ada7a8a5fae246f86916eb6084e59abede92ef9b9af981713d04cee199423",
    "row10": "19b4e719865875cb0a6c38cfe129350f9897b70a892d8b55be00890542f994d9",
}


def normalize(score: np.ndarray, user: np.ndarray) -> np.ndarray:
    values = np.asarray(score, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("scores must be finite and nonnegative")
    total = np.bincount(user, weights=values)
    if not np.isfinite(total).all() or np.any(total <= 0):
        raise ValueError("each user's score sum must be finite and positive")
    return values / total[user]


def rank_blend(left: np.ndarray, right: np.ndarray, percent: int) -> np.ndarray:
    result = np.empty_like(left, dtype=np.int32)
    missing = left.shape[1] + 1
    for u, (a, b) in enumerate(zip(left, right, strict=True)):
        ar = {int(item): rank for rank, item in enumerate(a, 1)}
        br = {int(item): rank for rank, item in enumerate(b, 1)}
        ranked = sorted(ar.keys() | br.keys(),
                        key=lambda item: (percent * ar.get(item, missing)
                                          + (100 - percent) * br.get(item, missing), item))
        result[u] = ranked[:left.shape[1]]
    return result


def set_sha(top: np.ndarray) -> str:
    canonical = np.ascontiguousarray(np.sort(top, axis=1), dtype="<i4")
    return hashlib.sha256(canonical).hexdigest()


def csv_bytes(top: np.ndarray, cohort: np.ndarray) -> bytes:
    rows = [" ".join(map(str, row)) for row in top[cohort]]
    return pd.DataFrame({"user_id": cohort, "item_id": rows}).to_csv(index=False).encode()


def hits(scorer: D.Scorer, top: np.ndarray) -> np.ndarray:
    keys = np.arange(scorer.users)[:, None] * 10**6 + top
    found = scorer.truth[np.minimum(np.searchsorted(scorer.truth, keys), len(scorer.truth) - 1)] == keys
    return found.sum(axis=1).astype(np.int32)


def load_case(case: str):
    scorer = D.Scorer(case, D.frame("test", True))
    raw, observed = P.blend(scorer)
    scores = {name: P.transformed(scorer, raw, observed, P.VARIANTS[name]) for name in PARENTS}
    parents = {name: scorer.top(score, 0).astype(np.int32) for name, score in scores.items()}
    normalized = {name: normalize(score, scorer.user) for name, score in scores.items()}
    endpoints = {}
    for percent, name in ((100, "tgt12"), (0, "row10")):
        w = percent / 100
        endpoints[f"score_t{percent}"] = scorer.top(
            w * normalized["tgt12"] + (1 - w) * normalized["row10"], 0).astype(np.int32)
        endpoints[f"rank_t{percent}"] = rank_blend(parents["tgt12"], parents["row10"], percent)
        for method in ("score", "rank"):
            if not np.array_equal(endpoints[f"{method}_t{percent}"], parents[name]):
                raise ValueError(f"{case}: {method} {percent}% endpoint differs from {name}")
        if scorer.truth is not None and not np.array_equal(hits(scorer, parents[name]), scorer.hits(scores[name], 0)):
            raise ValueError(f"{case}: Top20 hit counting differs for {name}")
    return scorer, normalized, parents, endpoints


def candidates(scorer: D.Scorer, normalized: dict, parents: dict):
    for name, (method, percent) in VARIANTS.items():
        if method == "score":
            w = percent / 100
            top = scorer.top(w * normalized["tgt12"] + (1 - w) * normalized["row10"], 0).astype(np.int32)
        else:
            top = rank_blend(parents["tgt12"], parents["row10"], percent)
        yield name, top


def evaluate(case: str) -> None:
    scorer, normalized, parents, _ = load_case(case)
    if scorer.truth is None:
        raise ValueError("local evaluation requires a case with truth")
    denominator = int(scorer.denominators.sum())
    parent_hits = {name: int(hits(scorer, top).sum()) for name, top in parents.items()}
    if case == "dev" and (parent_hits != {"tgt12": 10340, "row10": 10345} or denominator != 123263):
        raise ValueError(f"dev parent reproduction failed: {parent_hits}, denominator={denominator}")
    directory = OUT / "arrays" / case
    directory.mkdir(parents=True, exist_ok=True)
    result = {"case": case, "denominator": denominator, "endpoint_checks": True, "hit_counter_check": True,
              "parents": {}, "variants": {}}
    for name, top in parents.items():
        np.save(directory / f"{name}_top.npy", top)
        np.save(directory / f"{name}_hits.npy", hits(scorer, top))
        result["parents"][name] = {"hits": parent_hits[name], "recall": parent_hits[name] / denominator,
                                   "recommendation_set_sha256": set_sha(top)}
    print(json.dumps({"case": case, "parents": result["parents"]}), flush=True)
    for name, top in candidates(scorer, normalized, parents):
        per_user = hits(scorer, top)
        count = int(per_user.sum())
        method, percent = VARIANTS[name]
        np.save(directory / f"{name}_top.npy", top)
        np.save(directory / f"{name}_hits.npy", per_user)
        result["variants"][name] = {
            "method": method, "tgt12_percent": percent, "hits": count, "recall": count / denominator,
            "minus_tgt12": count - parent_hits["tgt12"], "minus_row10": count - parent_hits["row10"],
            "recommendation_set_sha256": set_sha(top), "below_base_on_dev": count < parent_hits["tgt12"]}
        print(json.dumps({"case": case, "name": name, **result["variants"][name]}), flush=True)
    C.record(OUT / f"{case}.json", result)


def select() -> None:
    results = {case: json.loads((OUT / f"{case}.json").read_text()) for case in CASES}
    denominator = sum(r["denominator"] for r in results.values())
    parents = {name: sum(r["parents"][name]["hits"] for r in results.values()) for name in PARENTS}
    rows = {}
    for name in VARIANTS:
        split = {case: results[case]["variants"][name] for case in CASES}
        count = sum(row["hits"] for row in split.values())
        rows[name] = {"splits": split, "hits": count, "recall": count / denominator,
                      "minus_tgt12": count - parents["tgt12"], "minus_row10": count - parents["row10"],
                      "worst_split_delta": min(row["minus_tgt12"] for row in split.values())}
    ranked = sorted(rows, key=lambda name: (-rows[name]["hits"], -rows[name]["worst_split_delta"]))
    seen = {tuple(results[case]["parents"][name]["recommendation_set_sha256"] for case in CASES): f"parent:{name}"
            for name in PARENTS}
    eligible, excluded = [], {}
    for name in ranked:
        key = tuple(rows[name]["splits"][case]["recommendation_set_sha256"] for case in CASES)
        if key in seen:
            excluded[name] = f"identical local recommendation sets to {seen[key]}"
        else:
            seen[key] = name
            eligible.append(name)
    result = {"evaluation": "two_local_splits", "cases": CASES,
              "limitations": "Overlapping resplits of the same data; both used for selection, not independent confirmation.",
              "denominator": denominator, "parents_hits": parents, "variants": rows, "ranked": ranked,
              "eligible": eligible, "excluded": excluded, "chosen": eligible[:5], "public_score": None}
    C.record(OUT / "cv.json", result)
    print(json.dumps(result), flush=True)
    if len(eligible) < 5:
        raise ValueError(f"only {len(eligible)} distinct non-parent candidates; five required")


def export() -> None:
    from src.data import load_test_users
    from src.gpu import worlds

    existing = sorted(D.EXPORT.glob("cb_*_main.csv")) + sorted(D.EXPORT.glob("cb_*_export.json"))
    if existing:
        raise ValueError(f"refusing to replace {[str(p) for p in existing]}")
    decision = json.loads((OUT / "cv.json").read_text())
    if len(decision["chosen"]) != 5:
        raise ValueError("CV has not selected five candidates")
    scorer, normalized, parents, endpoints = load_case("final")
    if scorer.truth is not None:
        raise ValueError("export requires the final case without truth")
    cohort = load_test_users()
    endpoint_record = {}
    for name, expected in PARENTS.items():
        source = D.EXPORT / f"pc_{name}_main.csv"
        endpoint_record[name] = {"reference_sha256": worlds.digest(source),
                                 "recomputed_sha256": hashlib.sha256(csv_bytes(parents[name], cohort)).hexdigest(),
                                 "expected_sha256": expected}
    for name, top in endpoints.items():
        endpoint_record[name] = hashlib.sha256(csv_bytes(top, cohort)).hexdigest()
    identical = all(row["reference_sha256"] == row["recomputed_sha256"] == row["expected_sha256"]
                    for name, row in endpoint_record.items() if name in PARENTS)
    identical &= all(endpoint_record[f"{method}_t{percent}"] == PARENTS[parent]
                     for method in ("score", "rank") for percent, parent in ((100, "tgt12"), (0, "row10")))
    C.record(OUT / "endpoints.json", {"identical": identical, "checks": endpoint_record})
    if not identical:
        raise ValueError("final parent or endpoint SHA256 differs; no CSV exported")
    tops = dict(candidates(scorer, normalized, parents))
    seen = {set_sha(top[cohort]): f"parent:{name}" for name, top in parents.items()}
    chosen, skipped = [], {}
    for name in decision["eligible"]:
        key = set_sha(tops[name][cohort])
        if key in seen:
            skipped[name] = f"identical final recommendation sets to {seen[key]}"
            continue
        seen[key] = name
        chosen.append(name)
        if len(chosen) == 5:
            break
    manifest = {"cv_chosen": decision["chosen"], "chosen": chosen, "skipped_final_duplicates": skipped,
                "parents": PARENTS, "exports": [], "uploaded": False}
    C.record(OUT / "export.json", manifest)
    if len(chosen) < 5:
        raise ValueError(f"only {len(chosen)} distinct final candidates; no CSV exported")
    for name in chosen:
        top = tops[name]
        target = D.EXPORT / f"cb_{name}_main.csv"
        with target.open("xb") as handle:
            handle.write(csv_bytes(top, cohort))
        validation = subprocess.run([C.PYTHON, "-m", "src.validate_submission", str(target)],
                                    check=False, capture_output=True, text=True)
        print(f"validator {target.name}: {validation.stdout.strip()}", flush=True)
        if validation.returncode or validation.stdout.strip() != "OK":
            target.unlink()
            raise ValueError(f"validator failed for {name}: {validation.stdout}\n{validation.stderr}")
        overlaps = {}
        for parent, reference in parents.items():
            overlap = (top[cohort, :, None] == reference[cohort, None, :]).any(axis=2).sum(axis=1)
            overlaps[parent] = {"mean_overlap": float(overlap.mean()), "changed_users": int((overlap != 20).sum())}
        method, percent = VARIANTS[name]
        cv = decision["variants"][name]
        receipt = {"case": "final", "file": str(target.relative_to(C.REPO)), "csv_sha256": worlds.digest(target),
                   "recommendation_set_sha256": set_sha(top[cohort]), "users": len(cohort), "items_per_user": 20,
                   "method": method, "tgt12_percent": percent, "row10_percent": 100 - percent,
                   "parents": {key: {"file": f"runs/dse_rerank/pc_{key}_main.csv", "sha256": value}
                               for key, value in PARENTS.items()},
                   "cv": cv, "cv_denominator": decision["denominator"], "cv_parent_hits": decision["parents_hits"],
                   "below_base_on_dev": cv["splits"]["dev"]["minus_tgt12"] < 0,
                   "below_base_on_cv": cv["minus_tgt12"] < 0, "overlap_with_parents": overlaps,
                   "gate": "none (local-CV selection; near-miss rule)", "validator_stdout": validation.stdout.strip(),
                   "validator_errors": [], "uploaded": False, "public_score": None}
        C.record(D.EXPORT / f"cb_{name}_export.json", receipt)
        manifest["exports"].append(receipt)
        C.record(OUT / "export.json", manifest)
        print(json.dumps({"exported": str(target), "cv_minus_tgt12": cv["minus_tgt12"], "sha256": receipt["csv_sha256"]}),
              flush=True)


def drive(command: str, case: str) -> None:
    journal = C.Journal(OUT)
    with (C.ROOT / "worker.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            C.in_case(journal, C.ROOT / "cases" / case, Path(__file__).resolve(), f"in-{command}", "--case", case)
            journal.status("done", command=command, case=case)
        except Exception as error:
            journal.status("failed", command=command, case=case, error=repr(error))
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["evaluate", "select", "export", "in-evaluate", "in-export"])
    parser.add_argument("--case", choices=["dev", "holdout", "final"], default="dev")
    args = parser.parse_args()
    if args.command == "select":
        select()
    elif args.command == "in-evaluate":
        evaluate(args.case)
    elif args.command == "in-export":
        export()
    else:
        drive(args.command, "final" if args.command == "export" else args.case)


if __name__ == "__main__":
    main()
