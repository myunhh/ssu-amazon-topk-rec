**Verdict: FAIL**

This verdict concerns the claim that the current deployment-A evaluation excludes va0 information. It does not invalidate the observed leaderboard score. I found a concrete aggregate-label leak, not evidence that a particular model has already gained 3%.

The highest-priority structural opportunity is to remove a training/deployment information mismatch. The brief's premise about `rating_number` and `average_rating` is false for the files in this workspace: they reproduce the supplied training data, not the complete Amazon population or the competition's train-plus-test population. After repairing that, my next two bets are candidate-conditioned temporal completion and richer user-conditioned content compatibility. Two leaderboard submissions tell us almost nothing about how many offline experiments the leading team ran.

## 1. Critical finding: metadata aggregates expose local holdouts, but reveal no hidden test interactions

I checked all 19,547 metadata records against all 615,942 rows of the supplied `train.csv`, then checked the cached columns in g1, g2, g3, s0, and test. These were read-only CPU checks, with OpenMP/BLAS capped at two threads; no models were trained.

| Check | Observed result |
| --- | --- |
| `rating_number == train.groupby(item_id).size()` | Exact for **19,547 / 19,547 items** |
| Sum of metadata `rating_number` | **615,942**, exactly the train row count |
| `average_rating - train item mean rating` | Maximum absolute error **4.96e-11**, consistent with decimal serialization |
| Cached metadata columns versus full-train aggregates | Exact agreement at float32 precision in **all five frames** |
| Test `meta_log_nrating` versus `item_logpop` | Identical |
| Test `meta_avg_rating` versus `item_mean_rating` | Identical |

The original [Amazon Reviews 2023 documentation](https://amazon-reviews-2023.github.io/index.html#data-fields) describes product-page rating aggregates. That description is not the provenance of these competition fields: the local equality checks above take precedence. I did not inspect the competition's preprocessing script, so the exact generation procedure remains unverified; the information contained in the supplied fields is established.

Let F be the supplied train data, T=tr0, V=va0, and G_j the inner training data. For item i, the supplied metadata gives N_i=count_F(i) and approximately S_i=sum_F(rating_i):

```text
At s0:  N_i - count_T(i) = count_V(i), exactly.
At gj:  N_i - count_Gj(i) = count_V(i) + count_inner_holdout_j(i).
At test: N_i - count_F(i) = 0, exactly.
```

Likewise, `N_i * average_rating_i - observed_rating_sum_i` reconstructs the held-out rating sum at s0, up to tiny serialization error. A ratio of this sum to the count deficit can reconstruct the local held-out mean rating, but has a zero denominator at actual deployment. **Do not add either proposed deficit feature.** The log-count difference is zero on the untransformed test frame, and the average-rating residual is effectively zero. There is no extra hidden-test count/rating information here.

The existing code already exposes both sides of these subtractions separately (`src/rerank.py:88`, `:157`). Trees need not form an exact subtraction to exploit their relationship. `src/sim_deploy.py:115` includes these fields in inner frames, and `:33` inherits them through `boost_cv.BASE_FEATURES`. Thus the statement that nothing fitted sees va0 is false even though collaborative models and review aggregates exclude va0 interactions directly. The realized score inflation is unmeasured; contamination does not establish its magnitude or direction for each comparison.

The count fix also leaves `meta_log_nrating` untouched (`src/sim_deploy.py:433`). At test it changes one copy of the same count to `log1p(0.8*c)`, creating an artificial count difference. This may partially align feature relationships learned from thinned worlds; its actual leaderboard improvement remains real, but its simulated improvement cannot establish that it repaired genuine test missing-mass estimation. The earlier core-prior experiment and all other comparisons retaining these columns also need this qualification.

### Concrete first test and honest simulation

1. **Retrain the current d5 / eta .02 / 1500 / bag3 recipe with both `meta_log_nrating` and `meta_avg_rating` removed everywhere.** Keep the legitimate, world-specific `item_logpop` and `item_mean_rating`. This is a 43-feature control. Preserve candidates, seed list, row order, and postprocessing. Cached matrices permit column removal without rebuilding candidate models; cached booster predictions cannot be reused.
2. As an implementation-equivalence control, recompute the two metadata aggregates from each world's observed interactions: gj from G_j, s0 from T, real training frames sj from their own fit partition, test from F. They become redundant copies of the legitimate item statistics. Dropping them is simpler; if retaining duplicates, apply count transforms consistently to both copies.
3. Compare count correction on/off again under the repaired protocol. A large drop in local validation after removing the columns is a diagnosis, not proof that the repaired submission is worse. For a deployable comparison, evaluate repaired training and prediction end to end, then use a frozen leaderboard probe only if warranted.
4. For subsequent feature experiments, use a repaired baseline in both arms. Freeze model settings and confirm the finalist on an unused outer split with every interaction-derived component rebuilt. Existing va0 checkpoint selection and repeated tuning still make va0 a development set after the aggregate leak is removed; a paired va0 interval is not independent confirmation.

Do not simulate full-population metadata by substituting the parent partition's counts into its child frame: that recreates the local leak. If a genuinely external aggregate is later obtained, first document its population, item/variant mapping, and timestamp. Even then, `external_count - observed_count` includes excluded users, filtering differences, and snapshot differences unless the populations match. For this supplied dataset the honest simulator is straightforward: recompute aggregates within the observed world, or omit their duplicates.

**Priority/confidence:** highest priority, diagnosis certain, deployment gain unknown. A team that avoids this mismatch could outperform us without a more complicated model. I cannot promise that this alone closes +0.00231.

## 2. Temporal completion: use sessions and candidate activity, not raw gap size

This is my strongest next source of new signal. The current `time_overlap` is the dot product of normalized, smoothed **monthly** activity histograms; `month_gap` is a median-month difference (`src/rerank.py:188`). EpisodeKNN builds a global graph of item pairs observed near one another, then applies `X @ S`; scoring does not condition a candidate's support on the query user's specific timestamps (`src/models/episode.py:65`). Consequently, a candidate supported by the right history item in the wrong period can resemble one supported in the right period.

Two descriptive checks support testing finer temporal structure:

- **37.03%** of va0 interactions share a UTC calendar day with at least one observed tr0 interaction of the same user.
- **13.51%** occur outside the observed user's first-to-last timestamp span. Restricting targets to internal gaps would miss these; a launch date after the last observed purchase is not a logically impossible target.

These percentages use held-out timestamps only to characterize the task, not to construct model inputs. They do not demonstrate an incremental ranking gain.

### Concrete features

Build a shrunk item activity density f_i(t) from the current world's observed item timestamps, using a sparse daily or weekly representation and a global/category background for low-count items. Split the user's observed history into sessions using a fixed, development-selected gap threshold. For candidate i, expose:

- Maximum and summed item activity mass near the user's observed sessions, at a small fixed set of bandwidths, such as 1, 7, and 30 days; include item support count and user session count.
- **Joint semantic/temporal support:** maximum/top-three `similarity(i,h) * local_activity_i(time_h)` over observed history items h. Use an existing EASE/content similarity, with signed evidence handled explicitly. This preserves which relevant history items occurred during an item's active period instead of collapsing time and similarity separately.
- Candidate support from both sides of plausible gaps, marginalized over candidate time drawn from f_i(t), plus a separate endpoint component. The candidate's actual held-out timestamp or insertion position must never be supplied.
- Release-date compatibility as a soft feature, with missingness/reliability indicators. The current parser reads a date for **19,091 / 19,547 items**, but `CONTENT_FEATS` is not in the current 45-column `S.FEATS` (`src/rerank.py:34`, `src/boost_cv.py:30`). Parsing success does not prove a reliable historical release date; inspect observed interactions predating it before trusting it.

A long observed gap alone is not evidence that something was deleted: it can be inactivity. With random holdout, no future-only next-item constraint is appropriate. A bidirectional masking model is conceptually closer than a next-item model, but even [BERT4Rec's masked-item formulation](https://arxiv.org/abs/1904.06690) must be adapted here because hidden insertion locations are unknown at inference. Start with the features above, not another Transformer sweep.

### Clean test

Use the repaired 43-feature baseline; append a small temporal block to the existing candidates. Compute every histogram/session from G_j for gj, T for s0, and the corresponding observed partition for real deployment. Do not consult full-train timestamps when producing g/s0 features. Freeze bandwidths on development data; confirm on a fresh outer split. Shuffle observed timestamps **within each user**, preserving that user's activity histogram while breaking item-time association, as a diagnostic control for the joint-support features. Compare the full pipeline in both arms, with no hidden timestamps entering scoring.

Report overall paired Recall@20 gain and gains by observed burstiness, item support, and history length. Do not promote a large conditional gain on same-day positives without the unconditional result. If fixed-candidate ranking improves, separately test a small temporal candidate quota and its additional oracle coverage.

**Priority/confidence:** second, plausible but unmeasured. Monthly overlap and existing episode scores already capture some of this information, so the novelty must be candidate-specific temporal association.

## 3. User-conditioned content compatibility and expert reliability

The reranker is not devoid of user features: it has history length, mean rating, store/category shares, relative price, and several history-neighborhood summaries. Its limitation is that it mostly sees scalar summaries of candidate/history relationships. It cannot recover discarded fine-grained user preferences merely by growing deeper trees.

A concrete inexpensive start is a small block of **candidate-relative attributes and reliability interactions**:

- Smoothed history affinity for department, garment/product type, material, fit, and style, derived from title/details; include support and missingness. Condition price deviation on product type when support allows, rather than only the whole-history median.
- User category/store entropy, number of active sessions, and concentration of positive similarity support, interacting with candidate expert scores. A user-wide scalar added equally to every score cannot change that user's ranking; it must gate or interact with candidate-specific evidence.
- A visual-history max/top-three similarity and a mismatch feature, ideally conditioned on product type. `artifacts/item_clip.npy` exists, but its provenance and row alignment were not audited here, and no visual column is in the 45-feature list. Verify these before use. Frozen [CLIP representations](https://arxiv.org/abs/2103.00020) supply a distinct modality; their existence is not evidence of recommendation gain.

If that block has signal, the structural follow-up is a small learned compatibility head on frozen text/visual representations, such as `e_i.T @ W @ mean(history_embeddings)` with low-rank W, or candidate-conditioned top-support aggregation. Fit on masked interactions from the observed partition only. This tests learned co-consumption compatibility beyond a fixed cosine; [FBSM](https://arxiv.org/abs/1904.11799) is precedent for the mechanism, not a performance guarantee on this task.

### Clean test and stop rule

Keep candidates and the repaired baseline fixed, add the attribute/reliability block, then add the visual block separately. Metadata-only parsers/encoders can be shared if they never consume labels; history profiles, projections, popularity estimates, and any supervised calibration must be refit inside each world. A learned head used as a second-stage feature needs out-of-fold predictions for its training rows or an explicitly independent masked training set; do not train directly on gj labels and feed its in-sample scores back to the same reranker.

Existing nulls narrow the target. `runs/boost_v1/result.json` records **-30 hits** for generic list context (`f_ctx`), **-44** for co-occurrence/user-neighbor summaries, **-47** for extra EASE scales, and **-9** for trained-attention embedding similarity. These are historical comparisons, with the metadata issue above, not pristine confirmations. Still, simply rebranding score gaps, co-occurrence, or another embedding cosine as new work is a weak bet. The proposed block must add missing attributes, a new modality, or candidate-conditioned preference interactions.

**Priority/confidence:** third, plausible but unmeasured. Prefer a compact feature pilot over a large neural reranker trained on the same summaries.

## Why I would not prioritize the other proposed shortcuts

**Exact variants:** I recomputed conservative families. Lowercased, whitespace-normalized title plus normalized store gives 127 duplicate groups / 261 items, but only **38** va0 targets have an observed sibling in tr0. Identical selected MAIN-image URLs give 29 groups / 64 items and only **4** such targets. Even perfect direct recovery adds at most 38/123263 = **0.000308** for the title rule, or 4/123263 = **0.000032** for that image rule, before accounting for already-recovered targets and displaced recommendations. These are ceilings for those exact rules, not for fuzzy families or general visual learning. Test broader groups only with a measured coverage ceiling and checks against generic-image false matches.

**A generic LLM recommender:** low priority. No verified checkpoint has been identified that supplies these anonymized users' missing preferences, and the pipeline already uses pretrained semantic encoders. An LLM could extract attributes from the supplied product text; test that against a cheap parser on a fixed feature budget. A recommender pretrained on the same Amazon interaction corpus would require provenance and overlap checks before its apparent local gain could be interpreted. Two submissions are not evidence that the winner used one. Do not download another interaction corpus merely to infer hidden ground truth.

## Is the reranker itself capping us?

**The strongest demonstrated cap is information mismatch, followed by representation loss, not the binary objective.** For this metric the denominator is fixed and each user gets 20 recommendations. If p_ui is the correct conditional probability that an unseen candidate is a hidden target, selecting the 20 largest probabilities maximizes expected hits. This argument does not require independent item labels. Binary log loss can therefore be an appropriate surrogate. NDCG introduces discounts within the top 20 that this hit metric does not use; its failure does not imply XGB cannot rank. Do not repeat the objective sweep now.

There are nevertheless three real limitations:

1. **Training mass is not independent information.** The three inner matrices contain **27,437,594 rows and 60,421 positives**, but only **51,412 distinct positive user-item pairs**. They reuse users, items, and many features. More worlds can expose new targets and reduce mask noise, but bagging seeds does not create new labels. After metadata repair, test more disjoint/balanced target masks at the same row budget, then additional worlds if the learning curve still rises. Rebuild interaction-dependent base components for every mask. Never use another world's components if they contain the evaluation world's holdout.
2. **Boundary discrimination can be underweighted.** Most of roughly 254 candidate rows per user are easy negatives, while top-20 decisions depend on a narrower boundary. A small second-stage top-60 classifier with genuinely out-of-fold stage-one predictions is a reasonable later test; `src/rr_v2.py:396` already has the relevant cross-fitting structure. Keep an appropriate mix of easy negatives and account for negative sampling if scores feed probability-based item calibration. This is lower priority than adding missing information, and depth/objective nulls argue against treating capacity as the main solution.
3. **Global calibration can erase personalized evidence.** `rerank.calibrate` pushes candidate score mass toward `0.25 * item_count`, which is total expected hidden mass, while only a subset of that mass lies in the candidate pool. A new expert can change item-specific coverage and score calibration. Hold gamma/edge settings fixed for the first feature comparison, then test calibration on/off for the finalist. The previous failed core-prior study is a reason to avoid another broad marginal-correction sweep.

There is substantial ranking headroom, but coverage is still a limitation. In s0, 27,895 positives lie among 9,170,042 candidate rows. With denominator 123,263, raw metric-normalized coverage is **0.226305** and the properly capped per-user Oracle@20 is **0.226232**. That confirms the ranking headroom is real. However, **16,854 / 36,043 users have zero positive candidates**, so no reranker can help those users on that holdout. A complementary retriever remains legitimate; “ranking, not coverage” is too absolute.

The +0.00231 leaderboard gap corresponds to about **285 additional s0 hits** at the same absolute metric scale; a 3.05% relative gain over the current local 8,778-hit model would be about **268 hits**. These are scale comparisons, not predicted gains or a transfer factor. They explain why a +4-hit blend is not yet a compelling direction and why a few hundred better personalized decisions could matter.

## Recommended decision order

1. Repair the aggregate leakage and retrain the 43-feature baseline. Preserve the existing submission as the observed leaderboard reference, but stop calling the old local protocol clean.
2. Run one compact temporal feature ablation and one compact user-conditioned attribute/visual ablation against that baseline, with two CPU threads and no wide hyperparameter search. Do not spend a leaderboard entry merely to select feature bandwidths.
3. Confirm the selected recipe on an unused outer split with frozen settings, then consider a single frozen submission. Match the actual deployment ensemble and postprocessing, or state explicitly that the local evidence covers only its XGB component. A second submission is justified only by a separately supported complementary change.

No proposed gain has been measured in this round. The completed work is the source/cached-feature audit, the read-only data diagnostics, and the concrete experiment recommendations above. Only this report was written; training, corrected-cache generation, and submission are follow-up implementation work.

### Minimal reproduction of the decisive finding

Run from the repository with its existing Python environment; this reads supplied data and performs no writes:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python -c 'import numpy as np; from src.data import load_train, load_item_meta; t=load_train(); m=load_item_meta(); c=np.bincount(t.item_id, minlength=len(m)); s=np.bincount(t.item_id, weights=t.rating, minlength=len(m)); n=np.array([r["rating_number"] for r in m]); a=np.array([r["average_rating"] for r in m]); print("count matches", int((n==c).sum()), "of", len(m)); print("max mean error", float(abs(a-s/c).max())); print("total metadata count", int(n.sum()), "train rows", len(t))'
```
