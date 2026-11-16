# Execution notes

The three prespecified SLIM fits/evaluations completed on s0. These are genuine
neighbor-restricted models, not full all-feature SLIM reproductions.

The first feature pipeline reset seen-item standardized scores to zero before
ranking, so negative-score unseen items could receive ranks behind known items.
The auditor identified this. PID88552 was interrupted during XGBoost training;
no completed ranker or score from it is accepted. The original feature caches are
preserved in `features_seen_rank_initial/`, ranker directory in
`reranker_seen_rank_initial/`, and log in `reranker.log`.

The fix sets known-item scores to negative infinity before ranking. All feature
worlds are regenerated under the corrected source identity. The new process uses
the same command/environment and logs to `reranker_fixed.log`. The SLIM coefficient
matrices were unaffected and are reused after identity/hash checks. A real feature
generation fixture verifies the unseen-only ranks and coefficient features.
