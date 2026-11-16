"""Run the fixed 18-arm core-prior experiment; choose on even users, test on odd.

Run with two-thread BLAS/OpenMP environment variables and Python -B:
    .venv/bin/python -B -m runs.core_prior.evaluate
"""
from __future__ import annotations

import hashlib
import json
import resource
import time
from itertools import pairwise
from pathlib import Path
from typing import Final

import numpy as np
import torch
import typer
from threadpoolctl import threadpool_info, threadpool_limits

from src import boost_cv as B
from src import sim_deploy as SD
from src.core_prior import (
    CandidateFrame,
    CountPrior,
    empirical_hidden,
    legacy_edge,
    posterior_ratio,
)
from src.data import N_ITEMS, N_USERS, load_train, split

OUT: Final = Path("runs/core_prior")
FRAME: Final = Path("runs/attn2_v1/frames/s0")
BUCKETS: Final = (0, 5, 8, 10, 12, 15, 20, 30, 50, 100, 6000)


def run() -> None:
    """Write priors, item-held-out diagnostics, a frozen selection, and results."""
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        full = load_train()
        tr0, va0 = split(full, "random", 0.2, 0)
        full_counts = np.bincount(full.item_id, minlength=N_ITEMS)
        counts = np.bincount(tr0.item_id, minlength=N_ITEMS)
        held = np.bincount(va0.item_id, minlength=N_ITEMS)
        inner_counts, inner_held = [], []
        for j in (1, 2, 3):
            tr, va = split(tr0, "random", 0.2, 100 + j)
            inner_counts.append(np.bincount(tr.item_id, minlength=N_ITEMS))
            inner_held.append(np.bincount(va.item_id, minlength=N_ITEMS))
        del full, tr0, va0, tr, va
        fit_rows, bucket_rows = [], []
        for core in range(13, 18):
            prior = CountPrior.fit(full_counts, 0.8, core)
            np.savez(OUT / f"prior_full_core{core}.npz", support=prior.support, probability=prior.probability)
            outer_pred = np.empty(N_ITEMS)
            inner_pred = np.empty((3, N_ITEMS))
            held_ll = []
            for fold in (0, 1):
                select = np.arange(N_ITEMS) % 2 == fold
                fitted = CountPrior.fit(full_counts[~select], 0.8, core)
                outer_pred[select] = fitted.hidden_mass(counts[select].astype(float), 2)
                for j in range(3):
                    inner_pred[j, select] = fitted.hidden_mass(inner_counts[j][select].astype(float), 3)
                held_ll.append(fitted.log_likelihood(full_counts[select], 0.8))
            worlds = [("s0", counts, held, outer_pred),
                      ("inner123", np.concatenate(inner_counts), np.concatenate(inner_held), inner_pred.ravel())]
            for world, observed, truth, prediction in worlds:
                errors = []
                for lo, hi in pairwise(BUCKETS):
                    m = (observed >= lo) & (observed < hi)
                    if m.any():
                        delta = float(prediction[m].mean() - truth[m].mean())
                        errors.append(abs(delta) * m.sum())
                        bucket_rows.append({"core": core, "world": world, "lo": lo, "hi": hi,
                                            "items": int(m.sum()), "actual": float(truth[m].mean()),
                                            "predicted": float(prediction[m].mean())})
                fit_rows.append({"core": core, "world": world, "item_xfit_loglik": float(np.mean(held_ll)),
                                 "actual_total": int(truth.sum()), "predicted_total": float(prediction.sum()),
                                 "bucket_mae": float(sum(errors) / len(truth))})
            print(json.dumps({"stage": "prior_fit", "core": core, "seconds": round(time.monotonic() - started)}), flush=True)
        (OUT / "fit.json").write_text(json.dumps({"summary": fit_rows, "buckets": bucket_rows}, indent=2))
        # Scoring never fits on full counts: those include the outer validation labels.
        clean = CountPrior.fit(counts, 0.8**2)
        np.savez(OUT / "prior_clean_s0.npz", support=clean.support, probability=clean.probability)
        target = clean.hidden_mass(counts.astype(float), 2)
        source_x, source_y = empirical_hidden(np.concatenate(inner_counts), np.concatenate(inner_held))
        frame = CandidateFrame(np.load(FRAME / "user.npy", mmap_mode="r"),
                               np.load(FRAME / "item.npy", mmap_mode="r"))
        labels = np.load(FRAME / "label.npy", mmap_mode="r")
        den = SD.outer_eval()["den"]
        even = np.arange(N_USERS) % 2 == 0
        specs, hits = {}, {}
        sources = (("countfix", "C2_count0.8_J3", 0.8), ("raw", "R_A_J3", 1.0))
        for source, filename, factor in sources:
            raw = np.load(Path("runs/sim_v1") / f"{filename}_raw.npy").astype(float)
            legacy = frame.calibrate(raw, (0.25 * counts, 0.15))
            recipes = {f"{source}_cal015": legacy,
                       f"{source}_legacy": legacy * legacy_edge(counts, target, (source_x, source_y, factor))[frame.item]}
            for name, rr in recipes.items():
                hits[name] = labels[frame.top20(rr)].sum(1)
                specs[name] = {"source": source, "kind": "reference", "gamma": 0.15}
            del recipes, legacy
            for gamma in (0.05, 0.15, 0.3, 0.5):
                name = f"{source}_posterior_g{gamma}"
                rr = frame.calibrate(raw, (target, gamma))
                hits[name] = labels[frame.top20(rr)].sum(1)
                specs[name] = {"source": source, "kind": "posterior", "gamma": gamma}
            ratio = posterior_ratio(clean, counts, (2, factor))
            for gamma in (0.25, 0.75, 1.5):
                name = f"{source}_ratio_g{gamma}"
                rr = raw * ratio[frame.item] ** gamma
                hits[name] = labels[frame.top20(rr)].sum(1)
                specs[name] = {"source": source, "kind": "ratio", "gamma": gamma}
            print(json.dumps({"stage": "scores", "source": source, "seconds": round(time.monotonic() - started)}), flush=True)
        baseline = "countfix_legacy"
        selection = {name: float(h[even].sum() / den[even].sum()) for name, h in hits.items()}
        alternatives = [name for name in hits if specs[name]["kind"] != "reference"]
        winner = max(alternatives, key=selection.__getitem__)
        decision = {"winner": winner, "spec": specs[winner], "baseline": baseline,
                    "selection_users": "even", "evaluation_users": "odd", "variants": 18,
                    "selection_recall": selection, "core": 15,
                    "clean_prior_retention": 0.64, "selection_locked_before_odd_summary": True}
        (OUT / "selection.json").write_text(json.dumps(decision, indent=2))
        results = []
        for name, h in hits.items():
            np.save(OUT / f"{name}_hits.npy", h)
            row = {"name": name, "selection_recall": selection[name],
                   "selection_delta": selection[name] - selection[baseline]}
            if name == winner or specs[name]["kind"] == "reference":
                # B.compare is fixed at N_USERS: place the selected half's residuals in
                # a full-length vector, then correct its finite-sample variance factor.
                difference = h - hits[baseline]
                delta = float(difference[~even].sum() / den[~even].sum())
                residual = difference[~even] - delta * den[~even]
                centered = np.zeros(N_USERS)
                centered[:len(residual)] = residual
                proxy = B.compare(centered, np.zeros(N_USERS), np.full(N_USERS, den[~even].sum() / N_USERS))
                half_width = (proxy["ci95"][1] - proxy["ci95"][0]) / 2
                half_width *= np.sqrt(len(residual) * (N_USERS - 1) / (N_USERS * (len(residual) - 1)))
                row.update({"heldout_recall": float(h[~even].sum() / den[~even].sum()),
                            "heldout_delta": delta, "heldout_ci95": [delta - half_width, delta + half_width],
                            "heldout_extra_hits": int(difference[~even].sum()),
                            "all_users": B.compare(h, hits[baseline], den)})
            results.append(row)
        winner_row = next(row for row in results if row["name"] == winner)
        passed = bool(winner_row["heldout_ci95"][0] > 0)
        result = {"decision": decision, "results": results, "passed": passed,
                  "fit": fit_rows, "postprocessing_prior_uses_outer_labels": False,
                  "seconds": time.monotonic() - started,
                  "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  "threadpools": threadpool_info(),
                  "input_count_sha256": hashlib.sha256(counts.tobytes()).hexdigest()}
        (OUT / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({"stage": "complete", "winner": winner, "passed": passed,
                          "heldout": winner_row, "peak_rss_bytes": result["peak_rss_bytes"]}), flush=True)


if __name__ == "__main__":
    typer.run(run)
