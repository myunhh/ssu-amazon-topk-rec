# Experiment audit — final artifact review

Final artifact verdict: **WARN** for experimental scope; **PASS** for completed model, mixture, and CSV integrity.

Reviewer: **gpt-6-astra/high**, same-family/provisional. Requested ultra was not the actual review tier.

| Check | Status | Primary evidence |
|---|---|---|
| A. Ground truth | PASS | Previously verified dataset-derived labels remain unchanged. Evaluation checks them against actual held-out interactions at `src/context_evaluation.py:16`. Deployment uses s0/s1/s2 and predicts test, as recorded in `models/sampled_deploy_baseline/manifest.json:5`. |
| B. Normalization | PASS | Local scores retain the fixed **123,263** ground-truth denominator (`src/context_evaluation.py:26`). Deployment probability averaging and the **0.25 new + 0.75 old** mixture reproduce exactly. |
| C. Artifact existence/consistency | PASS | All three completed models, predictions, aggregate predictions, mixture, and both CSVs exist and match recorded hashes. `submission_manifest.json:3` and `final_selection.json:3` are supported by actual artifacts. |
| D. Active code | PASS | Independent in-memory reconstruction of calibration, edge correction, rank blending, and Top-20 extraction reproduces **every ordered recommendation in both CSVs**, with **zero mismatched users**. Relevant paths: `src/context_export.py:69`, `auto31.py:67`, `auto31.py:76`. |
| E. Scope/claims | WARN | Retained aggregate-metadata leakage, repeated s0 selection, and conditional uncertainty remain. Reports correctly deny demonstrated improvement and distinguish component validation from final submission performance. |
| F. Classification | PASS | Local evaluation is **real_gt** retrospective holdout evaluation. Exported CSVs are inference artifacts. Public performance was pending at the audit snapshot. |

Deployment verification:

- Seeds **0/1/2** each contain **1500 rounds**, **45 features**, and **9,120,590** finite probabilities within `[0,1]`.
- Every model and prediction SHA256 matches its seed report; current recorded source hashes match.
- First **10,000** predictions regenerated from each saved model match exactly.
- `raw.npy` exactly matches the implemented three-seed average.
- `deploy_mix_a25.npy` exactly equals `0.25 × new_raw + 0.75 × old_raw`.
- Postprocessing source hash matches `submission_manifest.json:13`.

CSV verification:

| File | Exact test cohort | Items/user | Duplicate, invalid, or seen items | Changed users versus 32 |
|---|---:|---:|---:|---:|
| 34 standalone | 36,043, correct order | 20 | 0 | 29,939 |
| 35 mixed rank blend | 36,043, correct order | 20 | 0 | 3,942 |

Verified SHA256 values:

- **34:** `db96b76c15c5d81ffd53953a84487f67dde4fe45fac2755adecb0ff7ade906e6`
- **35:** `6876f7ff446df7a64c2e6f2b6df1299a0fc6264295c62c265f4b454a2de7650e`

Mean Top-20 overlaps with submission 32 reproduce exactly: **0.9339275310046334** and **0.9944996254473824**. Manifest evidence: `submission_manifest.json:16` and `:27`.

Reporting issues identified earlier are resolved:

- Selection explicitly restricts candidates to sampled-baseline components and excludes old-only (`final_selection.json:50`).
- **8775 hits** is explicitly component-only validation; 25% is an internal component weight (`RESULTS.md:38`).
- Intervals are now correctly described as paired-user normal approximations, not bootstrap intervals (`RESULTS.md:71`).
- Candidate-capacity claims also reproduce: **27,895** positive candidate rows, **27,886** Top-20 ceiling hits, and **16,854** users with no positive candidate.

The prior verified results remain **8738 baseline versus 8721 preference**, and selected mixed component **8775 versus old 8778**. They establish no improvement. `browser/result.md` was absent when checked; this audit makes **no new submission-success or Public-score claim**.

Both read-only verification processes exited **0**. No files were edited; unchanged full-cache checks were carried forward.

EVIDENCE_RECORDED: /Users/myunhh/orca/workspaces/DataScience/.omo/evidence/context_v1/integrity-audit.md

Earlier raw reports: `audit_response.txt`, `audit_matched_response.md`. Final trace: `.aris/traces/experiment-audit/2026-11-13_run01/003-final-artifact-review`. The browser outcome is separately recorded by Terra in `browser/result.md` when available.
