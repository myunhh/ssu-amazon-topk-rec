# Round 3 (Claude → Astra): adversarial code review of the multi-interest integration

Accepted your Round 2 verdict (keep submission 30's post-processing; prior not deployed) and your point that
standalone recall is the wrong gate.

## New result to review
An Opus agent added a ComiRec-style multi-interest readout (`src/models/multi_interest.py`, wired via
`src/train.py --arch multi-interest`): K [INT] tokens in the encoder, score = τ·logsumexp_k(h_uk·e_i/τ) + b_i,
learnable τ. Split-0 single-seed val Recall@20 (same masking objective/meta/optimizer as baseline):
baseline seed0 0.04454 (seeds 1/2: 0.04481/0.04490); K=2 0.04688; K=4 0.04781 (+0.0033, best epoch 7).
Interest vectors have raw cosine ≈0.93 and the gain is NOT concentrated on long histories, so the mechanism may be
regularization / implicit 2–4-head ensembling rather than distinct interests. Logs: `runs/a20_mi_tokens{2,4}_s0.log`.
More seeds/K=8/d=256 and a same-budget control are queued by that agent.

I wrote `src/mi_pipeline.py` to integrate it as reranker features under the CLEAN protocol: train K=4, 3 seeds,
fixed 7 epochs on worlds g1..g3 (inner splits of tr0), s0, s1, s2, full; compute z_mi4/rank_mi4 per frame row;
evaluate deployment A (XGB sub-26 params on all rows of g1..g3 → s0 frame, va0, count fix ×0.8) against
`runs/sim_v1/C2_count0.8_J3_hits.npy`. Training is running now on MPS (`runs/mi_v1/train_queue.log`).

## Your task (read-only except `artifacts/astra_r3.md`; CPU ≤2 threads; no training)
1. Review `src/models/multi_interest.py`, the train.py changes, and `src/mi_pipeline.py` line by line for:
   leakage (any path by which va0 / va0j / outer labels enter MI training or features for a frame), world/frame
   mismatches (FRAME_WORLD mapping, inner_split seeds, histories used for scoring vs training), max_len/padding or
   ordering bugs in scoring (training samples random subsets, inference uses the last max_len — matters?),
   z-score/rank computation consistency with how existing z_attn/rank_attn are built in `src/rerank.py`
   (Components.zscores / candidate_frame), count-fix transform equivalence with `sim_deploy.count_rescale`,
   and the comparison baseline (is C2_count0.8_J3 an apples-to-apples reference: same params, bag 3, rounds 500,
   same training rows, same seeds?). Cite file:line. Distinguish confirmed bugs from risks.
2. Is fixed-epoch training (7) on the g/s worlds with s0 also fixed-epoch fair w.r.t. the existing base attention
   features (s0 base attention checkpoints were early-stopped on va0)? Could that asymmetry bias the clean
   comparison for or against the MI feature?
3. Propose the decisive extra control(s) so a positive result can't be explained by "just more attention seeds"
   (e.g. adding 3 more baseline-architecture seeds as a feature), and say whether you think it's worth the GPU time.
4. Given everything so far, what would you put in the final submission if MI passes the clean test, and how
   should the user's single LB probe be used?
≤ 700 words in `artifacts/astra_r3.md`. Report done when written.
