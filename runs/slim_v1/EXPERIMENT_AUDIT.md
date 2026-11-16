# SLIM experiment audit

Date: 2026-11-13. Reviewer: gpt-6-astra/high, same-family/provisional.

Verdict: **WARN**, after verification of the repaired rank feature. Completed results are consistent; they show no reranker improvement.

Reviewer: **gpt-6-astra/high**, same-family/provisional. No files were edited.

| Check | Status | Evidence |
|---|---|---|
| A. Ground truth/provenance | PASS | Each model uses its observed world (`src/slim_experiment.py:28`). Independently reproduced observed-data hashes for g1/g2/g3/s0. Feature caches match candidate user/item identities and model weights. Held-out labels retain the previously verified dataset provenance. |
| B. Objective/normalization | PASS | `alpha=(L1+L2)/N_USERS`, `l1_ratio=L1/(L1+L2)` correctly converts sklearn’s averaged objective to the stated unnormalized objective (`slim_experiment.py:60`). Targets exclude themselves (`:52`); actual matrices are finite, nonnegative, zero-diagonal, and have at most 400 coefficients per target. Evaluation denominator remains **123263**. |
| C. Results | PASS, completed artifacts | All three s0 retrieval results reproduce. The corrected seed0 reranker completed with matching model/prediction hashes, feature-input hashes, regenerated predictions, full hit vector, and comparisons. |
| D. Active code | PASS | Stored retrieval metrics execute through `slim_experiment.py:90`. Corrected reranker predictions and evaluation execute through `slim_rerank.py:125` and `:135`. |
| E. Scope/convergence | WARN | One reused outer split, selected SLIM configuration, one completed reranker seed, inherited metadata leakage, and conditional intervals. Iteration-limit flags remain, but direct optimality checks found no material residual failure. |
| F. Classification | PASS | **real_gt** retrospective holdout evaluation. This is explicitly a neighbor-restricted SLIM approximation, not a full-paper reproduction or demonstrated submission improvement. |

The audit found a genuine rank-feature defect: normalization reset seen-item scores to zero, and those entries participated in ranking. The executor repaired it by masking seen entries to `−inf` before ranking (`slim_rerank.py:49`).

Verification of the repair:

- Initial caches remain under `features_seen_rank_initial`; `reranker_seen_rank_initial` contains **no completed model artifacts**.
- All four replacement caches are finite and match recorded hashes.
- Independent reconstruction of **8241 candidate rows** across eight users per world matches all four features.
- Non-rank columns are bitwise unchanged.
- The completed model’s metadata hashes match the **corrected** feature caches.
- Regression test `tests/test_slim_rerank.py` passed: **1 passed, exit 0**.

Convergence findings:

`g1/l1_r100/fit.json:17` reports **89** iteration-limit items; g2 reports **57**. I checked constrained KKT residuals for **all 19,547 targets in each affected world**, reconstructing the exact allowed neighbor sets without refitting:

| World | Maximum absolute projected-gradient residual | Targets exceeding 0.001 | Weights outside allowed neighbors |
|---|---:|---:|---:|
| g1 | 0.0002532359213 | 0 | 0 |
| g2 | 0.0002955868840 | 0 | 0 |

The check treats coefficients ≤`1e−7` as numerical zero. These small residuals argue against material unresolved optimization error. They do **not** prove sklearn’s stopping criterion succeeded; per-item dual gaps were not saved. Report the iteration-limit counts rather than calling every fit converged.

Completed standalone results reproduce exactly:

| Configuration | Hits@20 | Recall@20 | Novel true items in Top-100 |
|---|---:|---:|---:|
| L1=0.1, L2=100 | 5279 | 0.042827125739272935 | 1150 |
| L1=0.1, L2=500 | 5241 | 0.04251884182601429 | 1213 |
| L1=1, L2=100 | 5384 | 0.04367896286801392 | 1293 |

All Top-100 arrays contain unique unseen items; sampled score regeneration and all metric/hash checks match their respective `s0/*/evaluation.json` artifacts.

The corrected reranker has **1500 rounds, 49 features, 9,170,042 finite predictions**. Its first 10,000 regenerated predictions and complete saved hit vector match exactly:

**8727 / 123263 = 0.07079983450021499**, versus matched sampled baseline **8752**: **−25 hits**, delta **−0.000202818363985946**, conditional 95% interval **[−0.0006403233364249362, 0.0002346866084530442]**. Both parity-fold differences are negative.

Evidence: `runs/slim_v1/reranker/seed0_evaluation.json:3`. The three training worlds use the same deterministic sampled rows and positive/negative weights **1/5** as that control.

No later seed, deployment, or public-performance result is endorsed. Append this review and deterministic observations to the evidence record.


Coordinator record: the reviewer had not written the named evidence artifact. The coordinator saved this report and the raw response after review completion. No numerical claims depend on the prior existence of that file.

