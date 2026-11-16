# Round 4: we are 3% behind 1st place. What structural signal are we missing?

## Leaderboard (2026-11-13, computed on ALL test data, so no private split)
- 1st: 0.07811 (only **2 entries**)
- us: 0.07580 (submission 32), 24 entries
- 3rd: 0.06886
Our last six submissions moved 0.07492 → 0.07580 (+0.00088 total). The gap is +0.00231, so incremental tuning will not close it.

## What we know (clean protocol = sim_deploy deployment A: XGB trained on inner frames g1..g3, scored on the s0 frame vs va0)
- Candidates: blend top-200 + expert top-30, about 254 per user. **They contain 22.6% of hidden items.** The reranker's recall@K is 7.06% at K=20, 11.7% at 50, 16.6% at 100 and 22.0% at 200. **The bottleneck is ranking, not coverage.**
- Reranker: XGB binary, 45 features (`src/sim_deploy.py` S.FEATS: z/rank of EASE, attention, BGE, review, MiniLM, episode, CG-EASE; popularity; ratings; price; time_overlap; month_gap; store/leaf/cat3 shares; ease/cg neighbourhood stats).
- Wins so far:
  - Count features ×0.8 at apply time: +0.0005.
  - Lower eta (0.02 × 1500 rounds vs 0.05 × 500): +0.00055 (C2 0.070662 → 0.071214, bag 3). This became submission 32 (LB +0.00014 over 30).
- Nulls/losses (this session):
  - Multi-interest attention features: +8 hits.
  - Deeper trees (d6–d8): ≤ 0.
  - Core-aware count prior: −.
  - rank:ndcg/pairwise objectives: −0.0006 to −0.0058. Their blend with binary: +4 hits.
- Data:
  - train.csv has user_id, item_id, rating and timestamp (ms). Rows are sorted by user; within a user the order is shuffled, so there is no ordering leak.
  - train_reviews.jsonl has title, text, helpful_vote and verified_purchase for train interactions only.
  - item_meta.jsonl has title, main_category, categories, store, features, description, details (incl. "Date First Available"), price, images, average_rating and rating_number.
  - The test GT is a random 20% of each user's original history. Items are 15-core.

## Questions
1. Name the 2–3 most likely structural sources of a ~3% relative gain that a team could get in 2 submissions. Candidates we have not exploited or only partially exploited:
   - (a) Item-level "missing interaction" signal beyond counts. `rating_number` / `average_rating` in meta are computed on the FULL Amazon data. Compared with observed train counts and ratings, they reveal how many interactions per item are hidden. Do we already fully use `meta_log_nrating` − log(train count)? Could average_rating vs train mean rating reveal hidden ratings?
   - (b) Timestamp gaps: hidden interactions sit inside each user's activity timeline, and items have active windows.
   - (c) A strong pretrained or LLM-based recommender.
   - (d) Something else in the meta, e.g. variants sharing images or titles.
2. For each, give a concrete feature or test that we can validate cleanly. Note that full-data meta fields such as rating_number may carry va0 info in our simulation in a way that differs from the test. Explain how to simulate it honestly.
3. Be adversarial: is our reranker setup itself capping us? Consider candidate-level vs user-level features, the binary objective, and only 3 inner worlds of training data.

Read `src/sim_deploy.py`, `src/rerank.py` and `src/rr_v2.py` as needed. Keep runs CPU-light (2 threads); another job may use the CPU. Write your answer to `artifacts/astra_r4.md`.
