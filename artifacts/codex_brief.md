# Brief: Kaggle "ssu-data-science-amazon-top-k-recommendation" - need NEW ideas

You are advising on a top-K recommender. Read this brief and, if useful, the code under `src/` in this
directory (read-only). Your job: propose ideas that are NOT in the "already tried" list below, ranked by
expected gain, each with a cheap local validation recipe. Do not edit files.

## Task and metric
- Predict top-20 items per test user. Metric: micro Recall@20 = sum_u |top20_u ∩ GT_u| / sum_u min(|GT_u|, 20).
- Test GT never contains items already in the user's train history (we mask train items).

## Data (local copies; path in src/data.py)
- train.csv: 615,942 rows (user_id, item_id, rating 1-5, timestamp ms). 36,043 users (all are test users),
  19,547 items. Every user has >=12 train rows (median 14, max 387). Every item >=7 rows (median 20).
- Popularity is flat: top-20 items = 2.2% of interactions. Ratings: 5 stars ~63%.
- Time span 2006-2023, mostly 2015-2022. User active spans are long (median 4.4 years).
- item_meta.jsonl: almost all AMAZON FASHION. Fields: title, main_category, categories, store, features,
  description (~42% non-empty), details (dict), price (~90%), images (URLs only), average_rating, rating_number.
  No parent_asin / variant id.
- train_reviews.jsonl: one review per train interaction (user_id, item_id, title, text, helpful_vote,
  verified_purchase).
- Test construction (established): each user's ORIGINAL history had 20% (rounded) held out at random
  (not by time). Evidence: train-length spikes every 4 (14, 18, 22, ...), minimum 12 = 15-3, and leaderboard
  ratios of several probes match a local per-user random 20% hold-out closely. So every user has >=3 GT items.

## Local validation
- Per-user random 20% hold-out from train (src/data.py split(..., "random", 0.2, seed=0)). It tracks the LB
  well: LB ≈ local × 1.07-1.11.

## Leaderboard history (public)
- 02 EASE λ500 alone: 0.05072
- 01 EASE + LightGCN + 1 attention: 0.05688
- 03/06 EASE with recency / old-first weighting: 0.04486 / 0.04947 (time-decay weighting hurts)
- 05 EASE 0.25 + 3-seed attention: 0.05964; 08 same with 10 seeds: 0.05984
- 11 LightGBM reranker (below): 0.06923  <- current best. Local 0.0648.

## Current best pipeline (src/rerank.py)
1. Components, each z-scored per user over unseen items:
   - EASE λ=500 (src/models/ease.py)
   - HistoryAttentionRec (src/models/attention_rec.py): [USER] token + item-ID + rating embeddings + MiniLM
     text projection + category/store/price tokens, 2-layer bidirectional Transformer, no positions, trained
     by masking 20% of the history set and softmax over all items (src/train.py). Averaged over seeds
     (3 in val, 10 full-train seeds for test), re-z-scored.
   - Text item-KNN: cosine of item embeddings, top-100 neighbors, sim^p, score = X·S
     (bge-base-en-v1.5 on title+categories+store+features, p=6; MiniLM version p=6).
   - Review item-KNN: item vector = mean of MiniLM embeddings of its train reviews, top-100, p=12.
2. Linear blend: 0.25·EASE + 2.0·attn + 0.25·bge-KNN + 0.1·review-KNN -> local 0.0619.
3. Top-200 candidates from the blend (contains 21% of GT; top-100 contains 15%).
4. LightGBM binary classifier (15 leaves, lr 0.03, 600 rounds) on features: z-scores of each component, blend
   z and rank, item log-pop, item mean rating, meta avg rating, log rating_number, price, user history length,
   user mean rating, max/mean bge cosine between candidate and the user's history items, share of the user's
   history from the same store, time_overlap (dot product of the user's and the item's monthly activity
   histograms, Gaussian-smoothed sigma=1 month, each normalized), |median month gap|.
   Trained on val-split users (2-fold user CV 0.0648), then applied to full-train components for test.

## Already tried (do NOT re-propose these as-is)
- EASE λ sweep (500 best on random split); EASE with recency or old-first weighting (hurts).
- RP3beta (ties EASE, adds nothing on top); user-KNN (no gain); item-KNN on text titles only (no gain);
  user-profile cosine (mean history embedding) (no gain).
- LightGCN (0.036 alone, no gain in blend); Mult-VAE (0.027-0.034 alone, no gain).
- Attention variants: recency positional embedding + chronological masking (worse on random split),
  views 4, dropout 0.4, wd 0.05, d=256, mask ratio 0.4 (single model +4% but no gain once seeds are averaged),
  content-only attention without item-ID embedding (best single model 0.0476, but +0.0002 in blend).
- Seed averaging: 3 -> 10 seeds saturates.
- Reranker: LambdaRank objective (worse than binary), 31/63 leaves, more rounds, 100 vs 200 candidates
  (tiny difference), extra time features (wider smoothing, time-weighted popularity, launch/end gaps).
- Single models alone: EASE 0.0441, attention 1 seed 0.0445, 3-seed 0.0502, bge-KNN 0.028, review-KNN 0.023.

## Constraints
- Apple M1 Pro, 16 GB unified memory, torch MPS, no CUDA. One GPU job at a time.
- EASE fit ~2 min; attention epoch ~22 s (7 epochs per model); LightGBM CV ~3 min on 7M rows.
- Local packages: numpy, scipy, pandas, sklearn, torch, sentence-transformers, lightgbm. Internet works for
  HuggingFace downloads.

## What I want from you
Give 8-12 concrete ideas that are genuinely different from the tried list, ranked by expected Recall@20 gain
for THIS data (random 20% hold-out, flat popularity, fashion items, short histories, rich text, reviews,
long time spans). For each:
1. Name and one-paragraph mechanism.
2. Why it should add signal the current pipeline lacks (be specific about which failure mode it fixes).
3. Implementation sketch referencing our files/classes (what to add where, key hyperparameters).
4. Cheapest local validation: what to measure, against which baseline number above, and the run cost.
5. Expected gain range and main risk.
Also flag any likely bugs or leakage/shift problems you notice in src/rerank.py or the validation setup,
especially anything that would explain why the reranker's local gain shrank on the LB (ratio 1.068 vs 1.107
for the linear blend), and how to fix it.
Answer in English, plain markdown.
