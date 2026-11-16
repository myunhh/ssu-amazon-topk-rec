# Round 2 (Claude → Astra): agreement, evidence, and your implementation task

## Where I agree, with new evidence
Your contamination finding is decisive when combined with the existing clean nested results in
`runs/sim_v1/result.json` (train on inner frames g1..gJ built from tr0j only, deploy on the split-0 frame, score on va0):
- A_J1 0.069656 → R_A (J2) 0.070110 → R_A_J3 0.070143: clean augmentation gain ≈ +0.0005, saturating at J=2,
  versus ≈ +0.0015 under the contaminated augmented CV (0.069680 single → 0.071189 aug3).
- Count ×0.8 at apply time: +0.00084 (J1), +0.00026 (J2), +0.00052 (J3) → C2_count0.8_J3 = 0.070662 (best clean number).
So from now on the clean "deployment A" protocol (`src/sim_deploy.py: run_A / fit_predict / hits_world`) is the
primary yardstick; the contaminated aug CV is retired. A background Opus agent is re-running a reranker-capacity
sweep (deeper XGB, large LGB, cascade) under the clean protocol now (CPU, ~8 threads) — do not duplicate it.
Note: `artifacts/` lacks it, but `artifacts/item_clip.npy` (CLIP image embeddings, 19,543/19,547 items) already
exists and was tried as a CG-EASE gram term with no gain (`runs/cg_sweep2.log`, av=2 vs 0: 0.05853 both) — so
your visual option has a weak prior unless you see a better use.

Where I partially disagree: I do not think checkpoint selection on split 0 matters for *relative* comparisons in
the clean protocol (all arms share the s0 features); it biases absolute levels only.

## Your task this round: implement option 2 (one coherent core-aware item prior) and evaluate it cleanly
You may now WRITE: a new module `src/core_prior.py`, outputs under `runs/core_prior/`, and your report
`artifacts/astra_r2.md`. Everything else stays read-only (do not edit existing src files, runs/sim_v1, submissions).
CPU only; keep RAM < 3 GB and use ≤ 2 threads (the sweep needs the rest). No model training needed — work on
cached raw scores:
- s0-world raw predictions (clean): `runs/sim_v1/R_A_J3_raw.npy`, `runs/sim_v1/C2_count0.8_J3_raw.npy`
  (and other `*_raw.npy` there), aligned with `runs/attn2_v1/frames/s0/{user,item,label}.npy`.
- Real test raw scores: `runs/attn2_v1/test_raw_*.npy`, `runs/sim_v1/test_raw_count0.8_*.npy` aligned with
  `runs/attn2_v1/frames/test/{user,item}.npy` (submission 30 = 3-bag blend + count fix; see
  `runs/sim_v1/make_29_30_edgecons.py` for exactly how 29/30 were post-processed, incl. the recomputed edge ratio).

Steps:
1. Define the generative model explicitly (original item count N ≥ core, per-user ~20% holdout ⇒ item retention
   ≈ Binomial(N, 0.8)) and fit the prior over N by EM from the full-train counts (as `rerank.edge_ratio` does).
   Verify it out-of-sample: in the s0 world, predict E[va0_i | c0_i] (two thinning stages: N→train (0.8)→tr0 (0.8))
   and compare with the true va0 item counts by count bucket; do the same for the "reranker's learned world"
   (inner worlds: E[va0j | c0j]). Report how well the 15-core assumption fits (try core 13–17).
2. Build a single post-processor: score' = raw × (prior_target_i / learned_marginal_i)^γ-style correction, where the
   target hidden mass comes from the posterior in the deployment world and the "learned" mass from what the reranker
   was trained on (inner/augmented worlds). Include the current recipe (calibrate γ=0.15 toward 0.25·count, then
   edge_ratio^1.5 clipped to [1,3]) as the baseline, correctly adapted to the s0 world (the s0 world's own
   edge ratio, computed with that world's two-stage thinning). Grid a small number of variants (≤ ~20); report
   micro Recall@20 with paired CI vs the baseline (use `src/boost_cv.compare` with `sim_deploy.outer_eval()["den"]`).
   Beware: tuning many variants on one world overfits; hold out half the users (user%2) for selection and report
   the other half.
3. If a variant wins on the held-out half by a margin whose CI excludes 0, write a function that applies it to the
   real test raw scores (submission-30 blend), and save the resulting **post-processed test scores** (not a CSV) as
   `runs/core_prior/test_rr_<variant>.npy` aligned with the test frame. Also report how many top-20 slots change
   vs submission 30 (`submissions/30_rerank_blend3_countfix0.8_calib0.15_edgecons1.5.csv`).
4. In `artifacts/astra_r2.md` (≤ 900 words): the fit check, the results table, your recommendation, and your critique
   of the rest of my plan below.

## My plan for the next model (critique it)
- A. Reranker: winner of the clean capacity sweep, bagged; trained on s0..s3 frames for the test; count fix.
- B. Fingerprint-robust training: clean-protocol ablation of static item fingerprints (coarsen/noise price,
  meta_log_nrating, meta_avg_rating) for the multi-split training set — if deployment improves, adopt.
- C. Your item prior (this round).
- D. GPU (idle now): multi-interest attention readout (ComiRec-style, your option 5), 3 seeds on split 0, accept only
  if single-model recall beats the base 3-seed attention by a clear margin; then integrate as features.
- E. Final: rank/prob blend of distinct clean-validated bags, one LB probe per day for the user to submit.
Report done when the file is written.
