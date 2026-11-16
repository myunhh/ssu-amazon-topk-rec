**Verdict: INCONCLUSIVE**

I would prioritize **expert-specific candidate retrieval, history-level collaborative evidence, and product-family reconstruction**. These address gaps that remain after your existing blends and attention experiments.

The validation concerns below affect how much confidence to place in small improvements. I inspected the source but did not run experiments or verify saved checkpoint contents. No files were modified.

The main issues behind the local-to-LB gap are:

- **Confirmed cache bug:** [rerank.py:158](/Users/myunhh/orca/workspaces/DataScience/src/rerank.py:158) loads an existing frame without checking `--n-cand`, model checkpoints, blend weights, embeddings, or split configuration. Changing from 100 to 200 candidates can therefore leave validation unchanged while test generation uses 200. Key caches by these inputs and assert candidate counts and unique `(user, item)` rows. Whether this affected your reported experiments requires checking their actual caches.

- **Confirmed three-seed versus ten-seed mismatch:** [rerank.py:18](/Users/myunhh/orca/workspaces/DataScience/src/rerank.py:18) uses three attention models locally and ten for test. Re-standardization does not preserve candidate ordering, model disagreement, or the reliability of a particular score. A stronger attention ensemble can also leave less residual improvement for the reranker. First compare three-seed validation with three-seed deployment, or build ten-seed validation features.

- **Confirmed feature-distribution shift:** local features use approximately 80% of the provided interactions; deployment uses all of them. Raw item popularity and user length increase, while rating means, review vectors, and temporal histograms become better estimated. Tree thresholds learned on the thinned data need not transfer. Test normalized counts such as `log1p(count / retention_fraction)`, within-user component ranks, and smoothed rating estimates. These address scale and reliability differences; they cannot eliminate the difference in available information.

- **Validation is also used for model selection:** [train.py:167](/Users/myunhh/orca/workspaces/DataScience/src/train.py:167) evaluates attention on all validation users and selects checkpoints using those labels. The later reranker user folds do not undo that selection. Repeated experimentation on split seed 0 adds further selection bias. Confirm finalists on a fresh interaction split with frozen hyperparameters and epochs, rebuilding all interaction-dependent components. Using all users’ *observed* histories is appropriate for this task; held-out interactions need to remain excluded.

- **Review/checkpoint provenance is unverified:** the source loads `item_review_val20.npy`, but its construction is absent from `src/`. Its filename does not establish that held-out reviews were excluded. Likewise, `AttnScorer` retains `max_len` but does not enforce checkpoint split compatibility. Assert `full=False`, random split, fraction `0.2`, and split seed `0`; build review aggregates by joining reviews strictly to that split’s training interactions. I found no proof that these artifacts leak.

Two smaller correctness concerns: missing stores become a shared “store” category, potentially creating false `store_share` matches; and training samples random history subsets while inference takes the latest `max_len` items—see [train.py:58](/Users/myunhh/orca/workspaces/DataScience/src/train.py:58) and [predict.py:29](/Users/myunhh/orca/workspaces/DataScience/src/predict.py:29). The latter matters for histories longer than 64 and introduces an unintended recency preference.

Also, `cand_recall` sums every candidate hit over a denominator capped at 20 per user. Report both ordinary candidate coverage and the actual candidate-set oracle:

\[
\mathrm{Oracle@20}(C)=
\frac{\sum_u \min(|C_u\cap GT_u|,20)}
{\sum_u \min(|GT_u|,20)}.
\]

If the stated **1.107** ratio belongs to the exact four-component blend, its implied LB score is approximately **0.06852**. That would mean a local reranking gain of **0.00290**, versus approximately **0.00071** publicly. That is enough to investigate, but it does not identify leakage or a particular bug by itself.

For the experiments below, use **0.0648 as the provisional reranker baseline** and **0.0619 as the blend baseline**, replacing them if the audit changes the setup. Gain ranges are subjective estimates of **absolute local Recall@20 improvement**, not measured confidence intervals or additive gains. Every proposal can regress. Costs are rough M1 estimates, with your reported three-minute LightGBM CV as the anchor.

1. **Retrieve candidates separately from each expert**

   The dominant attention weight can suppress items strongly supported by EASE, reviews, or text. Increasing the same blend’s candidate count does not directly test this failure mode. Retrieve from individual experts and let the reranker decide which evidence matters.

   **Implementation:** Change `candidate_frame()` to preserve the blend’s top 100, then reserve up to 20 additional slots per expert from each expert’s top 50. Deduplicate and fill remaining slots from the blend, keeping the total at 200. Add individual ranks, source flags, number of supporting experts, and attention-seed disagreement to `FEATS`.

   **Cheapest validation:** Measure newly recovered GT by source and Oracle@20 against the current approximately 0.21 candidate diagnostic; then compare identical LightGBM CV against **0.0648**. Budget one scoring pass plus three-minute CV—roughly **5–15 minutes** with fitted components available.

   **Expected gain:** **+0.0005 to +0.0030.** Main risk: extra candidates are complementary but too weak to enter the final 20.

2. **Expose the evidence behind each EASE score**

   A summed EASE score hides whether a candidate has several independent supporting history items, one strong association, or positive and negative contributions that cancel. The existing `bge_max` and `bge_mean` describe semantic similarity, not collaborative support or its reliability.

   **Implementation:** In `candidate_frame()`, extract `comp.ease.B[h, candidate]`. Add maximum contribution, top-three positive sum, total negative contribution, strongest-contribution share, and supporting-history count. From training-only \(C=X^\top X\), add maximum co-occurrence support and counts of history links supported by at least two users. Start with about eight features.

   **Cheapest validation:** Keep candidates fixed and run the existing two-fold CV against **0.0648**. Inspect gains separately for rare items and short histories. Approximately **5–15 minutes**, including feature extraction.

   **Expected gain:** **+0.0004 to +0.0020.** Main risk: support statistics mostly reproduce popularity and add little after EASE.

3. **Reconstruct high-confidence product families**

   Missing `parent_asin` does not necessarily mean family identity is unrecoverable. Related variants may split collaborative evidence across item IDs. Generic embedding similarity cannot reliably distinguish “same underlying product” from “similar garment.”

   **Implementation:** Add metadata-only grouping in [features.py](/Users/myunhh/orca/workspaces/DataScience/src/features.py): matching brand/store and product type, normalized model identifiers, and high title similarity after carefully separating size/color terms. Identical image identifiers can supply additional evidence without downloading images. Begin with conservative thresholds, such as character-ngram cosine above 0.95 plus matching brand/type. Add family-history count, family size, and training-only family-to-item scores; offer a small number of family candidates.

   **Cheapest validation:** First measure the held-out-item ceiling: how often is a GT item’s family already represented in history, especially among baseline misses? Only proceed if meaningful. Metadata screening plus fixed-candidate CV should take approximately **5–15 minutes**.

   **Expected gain:** **0 to +0.0030.** Main risk: false family merges or variants functioning as substitutes rather than repeat purchases. Preserve individual item IDs and masks.

4. **Add explicit attribute compatibility and relative price**

   [features.py:12](/Users/myunhh/orca/workspaces/DataScience/src/features.py:12) omits `description` and `details`. Your reranker has absolute price and store share, but no direct evidence that a candidate matches the user’s garment types, materials, fits, or price range within a garment type.

   **Implementation:** Extract a small vocabulary of product attributes from titles, details, and descriptions. Add smoothed user–attribute affinities, confidence/support counts, and mismatch features. Use approximately five pseudo-observations for smoothing. For price, add candidate log-price distance from the user’s median within the same product type, with a fallback when fewer than three examples exist. Start with 15–25 features.

   **Cheapest validation:** Add features to the existing candidates and compare against **0.0648**; report results by attribute coverage. Approximately **5–15 minutes** plus parser development.

   **Expected gain:** **+0.0003 to +0.0020.** Main risk: noisy attributes and gift purchases. Use soft features, not exclusion rules.

5. **Learn a co-consumption similarity from frozen content embeddings**

   BGE cosine measures semantic resemblance. Fashion co-consumption can involve different but compatible products. Learn which content-feature relationships predict shared-user interactions. This supplies direct item-pair supervision, distinct from the existing content-only attention model. The mechanism is related to learned feature interactions in [FBSM](https://arxiv.org/abs/1904.11799).

   **Implementation:** Add a scorer with two 64-dimensional projections of frozen BGE vectors, scoring history–candidate pairs by their projected dot product. Train on pairs sampled uniformly across users from the training partition; use eight negatives per positive, split between random and semantically similar items, excluding known user positives. Construct a sparse top-100 neighbor matrix and score it through the existing `X @ S` pattern.

   **Cheapest validation:** Train one small model, add its score to fixed-candidate CV, then test candidate contributions only if useful. Compare against **0.0648**, not just BGE’s standalone 0.028. Approximately **10–25 minutes**, including training and CV.

   **Expected gain:** **0 to +0.0025.** Main risk: noisy co-consumption pairs and false negatives; much of the relationship may already be learned by attention.

6. **Use the user’s own review language**

   Current review-KNN replaces every item with an average of its reviews. It discards which words this particular user wrote: fit requirements, activities, gifting context, or recurring product concerns. User-side and item-side reviews can encode different information, as illustrated by [DeepCoNN](https://arxiv.org/abs/1701.04783).

   **Implementation:** Add a split-aware review loader joined to observed `(user_id, item_id)` interactions. Start with TF-IDF phrase matching or existing per-review MiniLM embeddings. For each candidate, compute maximum and top-three mean similarity between candidate metadata and the user’s individual reviews, plus a few explicit aspect matches. Avoid reducing everything to one mean user vector.

   **Cheapest validation:** Use only these new features on existing candidates, versus **0.0648**. A TF-IDF or cached-embedding screen should take approximately **5–15 minutes**. Re-encoding all reviews is a separate cost.

   **Expected gain:** **0 to +0.0020.** Main risk: generic review language provides little purchase signal. Never include the held-out interaction’s review, and do not equate a low rating with a negative purchase label.

7. **Add a candidate-conditioned history scorer**

   `HistoryAttentionRec` compresses the history into one vector before scoring all items. A candidate-dependent representation can select different evidence for boots, jewelry, and children’s clothing within the same history. This is the central mechanism behind [DIN](https://arxiv.org/abs/1706.06978).

   **Implementation:** Add a small scorer using frozen item representations, 64-dimensional projections, and a 32-unit attention MLP over candidate–history pairs. Include elementwise products, differences, and observed history ratings. Train from `masked_batch()` on training-only histories with one positive and approximately 16 mixed hard/random negatives. Score only reranking candidates initially and add the result as a feature.

   **Cheapest validation:** Train one model, then compare fixed-candidate CV against **0.0648**. Approximately **10–30 minutes**. Batch candidate–history computation rather than materializing all pairs.

   **Expected gain:** **0 to +0.0020.** Main risk: insufficient incremental information over the existing Transformer, or overfitting the sampled-negative distribution.

8. **Build a graph of items reviewed within the same shopping episode**

   Lifetime co-occurrence mixes purchases separated by years. An episode graph can isolate relationships between items reviewed near one another by the same user. Its distinction from the failed recency experiments is that it treats episodes throughout the history symmetrically.

   **Implementation:** Use `Histories.times` to count item pairs within **30 or 90 days**, regardless of their absolute age. Normalize contributions so prolific users do not dominate, shrink low-support edges, and retain roughly 100 neighbors per item. Add the resulting `X @ S` score and strongest episode-edge support to the reranker.

   **Cheapest validation:** Check graph coverage first, then fixed-candidate CV against **0.0648**. Measure whether gains concentrate among users with multiple nearby reviews. Approximately **5–15 minutes**.

   **Expected gain:** **0 to +0.0015.** Main risk: review dates poorly approximate shopping episodes, and short-window pairs may be too sparse.

9. **Weight denoising training toward the micro metric**

   [train.py:85](/Users/myunhh/orca/workspaces/DataScience/src/train.py:85) averages target loss within each user, then weights users equally. Your metric weights per-user recall by `min(GT_count, 20)`. A modest training-weight change may allocate more model capacity to users with more recoverable targets. This adds no new data; it changes the optimization emphasis.

   **Implementation:** Keep the existing attention architecture and masking. Weight each user’s normalized loss by `min(number_of_masked_targets, 20)`, normalized by the batch’s weight sum. Test this single change before introducing a different loss or sampling scheme.

   **Cheapest validation:** Train one seed at a fixed epoch count. Check performance by history-length bucket, then add the model to the existing ensemble and compare reranker CV against **0.0648**. Approximately **3 minutes of training**, plus evaluation and three-minute CV.

   **Expected gain:** **0 to +0.0010.** Main risk: gains on longer histories come at a larger cost across the many short-history users. This is a surrogate weighting heuristic, not direct Recall@20 optimization.

10. **Add a visual channel**

    Color combinations, silhouette, texture, and patterns may be poorly represented in titles. Images therefore offer an additional modality. A frozen image encoder such as [CLIP](https://arxiv.org/abs/2103.00020) makes a small feasibility test possible without training a vision model.

    **Implementation:** Encode one product image per item with a small frozen model. Add maximum/top-three visual similarity to history, image-availability indicators, and a sparse visual-neighbor score. Test a small reserved candidate quota only after the feature ablation succeeds.

    **Cheapest validation:** Start with a stratified sample of about 2,000 items to measure URL availability and inspect whether neighbors capture useful visual differences. Then evaluate on the same image-covered users/items for both baseline and treatment; establish overall gain only after broader coverage. Pilot cost approximately **10–20 minutes**; full acquisition and encoding may take **30–120 minutes**, largely network-dependent.

    **Expected gain:** **0 to +0.0020.** Main risk: inaccessible images, generic image similarity, and limited incremental value over text. Its uncertain coverage puts it last despite the distinct modality.

For a first experiment batch, I would run **1, 2, and 4** after fixing cache identity and checking artifact provenance. Keep the candidate budget fixed when testing retrieval changes, and keep candidates fixed when testing features. For finalists, report paired user-bootstrap intervals for the **micro** recall difference and confirm on a fresh interaction split with rebuilt interaction-dependent artifacts. Cache top-K lists and candidate features rather than dense scores for every user and every expert.