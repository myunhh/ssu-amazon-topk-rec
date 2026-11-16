Verdict: **WARN**. Completed matched three-seed artifacts and metrics are internally consistent. No new scoring, sampling, or mixture defect was detected.

Identity: **gpt-6-astra/high**, fresh read-only reviewer; **same-family/provisional**. Requested ultra was not the actual effort tier.

| Check | Status | Evidence and finding |
|---|---|---|
| A. Ground truth | PASS | Unchanged dataset-label checks remain at `src/context_evaluation.py:14–20`. All nine seed/world sampling reconstructions retain every positive, use weights 1/5, and match both arms’ saved statistics. Seed derivation is shared: `src/context_sampling.py:21–25,37–45`. |
| B. Normalization | PASS | All evaluations retain **9,170,042 candidate rows**, **36,043 users**, and denominator **123,263** (`context_evaluation.py:24–29`). Sampling affects training only. |
| C. Results | PASS for completed validation artifacts | All six baseline/preference models have **1500 rounds**, correct 45/53 feature counts, matching model/prediction hashes, finite predictions, and exactly matching first 10,000 regenerated predictions. Both seed averages, five result files, hit vectors, comparisons, and three blend arrays reproduce exactly. |
| D. Active code | PASS | Aggregation/evaluation/blend selection are invoked at `src/context_control_pipeline.py:17–35`; outputs exist and reproduce. Export remains prospective at this snapshot. |
| E. Scope/claims | WARN | Retained metadata leakage, reused-s0 selection, and conditional intervals remain. The new matched control removes the previous one-seed-versus-three-seed mismatch, but establishes no improvement. |
| F. Classification | PASS | **real_gt**, retrospective holdout evaluation. Deployment predictions and CSVs do not themselves provide ground-truth performance. |

Verified results:

| Configuration | Hits | Recall | Versus old 8778-hit component |
|---|---:|---:|---:|
| Sampled baseline, three seeds | 8738 | 0.0708890745803688 | −40 |
| Sampled preference, three seeds | 8721 | 0.07075115809285835 | −57 |
| 25% sampled baseline + 75% old | 8775 | 0.07118924575906801 | −3 |
| 50% sampled baseline + 50% old | 8759 | 0.071059442006117 | −19 |
| 75% sampled baseline + 25% old | 8755 | 0.07102699106787926 | −23 |

The matched feature comparison is **−17 hits**, delta **−0.0001379164875104505**, CI **[−0.0006225850456483393, 0.00034675207062743834]**: `sampled_preference_matched_bag3.json:10–20`. This supports “no demonstrated benefit in this configuration,” not a general claim about image features.

Each baseline component hash and one-third weight matches `baseline_bag3_components.json:3–16`; the stored average matches `src/context_control_pipeline.py:22–26`. The selected 25% mixture is the maximum within the code’s candidate list, and `final_selection.json:51` correctly records **`beats_old_component: false`**.

Two reporting qualifications:

- The selection rule at `context_control_pipeline.py:38` / `final_selection.json:50` should explicitly say **“among sampled-baseline component candidates.”** Earlier full-row preference25 achieved 8782 hits, so an unrestricted “highest among candidates” statement is too broad.
- **25% is an internal component weight.** Export produces a pure-new standalone CSV and a three-component rank blend containing the 25/75 mixed component (`context_export.py:64–75`; `auto31.py:74–77`). **8775 is not a measured score for that final rank-blended, edge-corrected CSV.**

At the verification snapshot, `sampled_deploy_baseline/` contained only its manifest; `final_selection.json` said `deployment_training`, and `submission_manifest.json` was absent. No deployment completion, valid final CSV, or external score is claimed.

Verification ran read-only under the documented library/thread environment and exited **0**. Unchanged full-cache checks were not repeated. No files were edited; append this continuation to the audit evidence.

EVIDENCE_RECORDED: /Users/myunhh/orca/workspaces/DataScience/.omo/evidence/context_v1/integrity-audit.md
