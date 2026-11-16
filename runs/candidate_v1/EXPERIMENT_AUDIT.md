Verdict: **WARN**. Completed retrieval and reranking results reproduce; no current label, join, seen-masking, or saved-ranker compatibility defect was found.

Reviewer: **gpt-6-astra/high**, same-family/provisional. No files were edited.

| Check | Status | Primary evidence |
|---|---|---|
| A. Ground truth | PASS | Holdouts come from dataset splits (candidate_expansion.py:30); novel labels use held-out user-item membership (candidate_rank.py:65). All novel labels independently match actual s0 truth. Review aggregation reconstructed from492171 observed reviews, with zero held-out rows, agrees within5.01e-8 with item_review_val20.npy. |
| B. Normalization | PASS | Denominator is dataset-derived123263 (candidate_expansion.py:89,candidate_rank.py:128). Coverage/oracle diagnostics are explicitly distinguished from ranking improvement. |
| C. Results | PASS | Three retrieval arrays, novel frame, saved-model predictions, six ranking results, and per-user hit vectors exist and reproduce. Corrected execution is in ranking_fixed.log; suffix failure is preserved in ranking.log. |
| D. Active code | PASS | Retrieval and reranking metrics execute and match independent recomputation. |
| E. Scope | WARN | One reused outer split, six configurations, retained metadata leakage, conditional intervals. Every interval includes zero. No independent confirmation or submission result. |
| F. Classification | PASS | real_gt retrospective holdout. Oracle coverage is a diagnostic upper bound. |

All retrieval arrays:36043x100, unique in-range unseen items, matching hashes.
Novel frame:849454 rows/1348 positives, exactly CG Top100 minus old candidates, no duplicates/seen/old overlap.
CG20/50/100 novel counts:25145/201272/849454.
All45 features match saved order; only77089 price and77089 price_rel values are missing, no infinities.
10000 shared rows match all35 common historical-frame features exactly.
Saved models have45 features and3000 rounds; inference correctly uses1500.
Old predictions reproduce within1.39e-17; first10000 novel predictions exact.
Original control reproduces8778hits with denominator123263.

| Cutoff | Scale | Hits | Delta |
|---|---:|---:|---:|
|20|0.75|8781|+3|
|20|1|8779|+1|
|50|0.75|8789|+11|
|50|1|8789|+11|
|100|0.75|8784|+6|
|100|1|8788|+10|

Every metric and CI reproduced. CG50x0.75: delta0.00008924008, CI[-0.00002652632,0.00020500648].
Parity-fold deltas are not independent confirmation after six-configuration selection.
Expanding candidates recalculates item calibration over old+new rows, so gains may include changes among old candidates.
Results concern the d5L component, not the full rank-blended submission.

Provenance limitations: CG retrieval hashes only BGE although it also depends on review embeddings, metadata, observed interactions and configuration. Novel-cache reuse checks output hashes but does not revalidate inputs/source. First process loaded pre-fix code while manifest hashed subsequently corrected disk source; preserve the suffix discrepancy, since that hash does not identify originally executed bytecode.
Direct checks found current artifacts consistent.

Candidate tests exited0,2passed. Independent retrieval, review-provenance, frame, model, control and six-result checks succeeded.
EVIDENCE_RECORDED: /Users/myunhh/orca/workspaces/DataScience/.omo/evidence/candidate_v1/integrity-audit.md
