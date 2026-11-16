# Round 3: multi-interest integration review

**Verdict: the MI computation and world wiring look correct; the comparison needs an exact baseline reproduction and independent confirmation before a deployment claim.** No training was run; CPU checks used two threads and intercepted feature writes in memory.

## Findings

1. **Confirmed numerical discrepancy, impact unmeasured.** `src/mi_pipeline.py:196` computes popularity rescaling through float64; `src/sim_deploy.py:441` uses float32. On s0's 261 distinct popularity values, **22 differ**, by at most **4.77e-7**. Trees can distinguish adjacent values at thresholds. Use the shared transform and run `fit_eval(..., extra=[])` to reproduce cached baseline predictions/hits before attributing a small difference to MI.

2. **Confirmed cache-validation defect, no stale artifact demonstrated.** `mi_pipeline.py:50`, `:85`, and `:141` reuse files without verifying configuration, seed lists, checkpoint hashes, frame row identities, or count-fix settings. The feature guard checks only z, so interruption between `:123` and `:124` leaves a missing rank file that rerunning skips. Bind caches to a manifest and require both outputs. Current queue arguments consistently specify mi4/K4/three seeds; I found no actual mismatch.

3. **Selection risk: seven epochs are not independently fixed.** `mi_pipeline.py:33` references the s0 K4 experiment whose `summary.json` selected epoch 7 using va0; `train.py:218` performs that selection. Repeating epoch 7 for s0 seed 0 repeats the selected recipe. Selecting K4 on va0 adds another dependency. There is no direct va0 gradient leakage, but “clean” here describes interaction exclusion, not untouched model selection.

## Checks that passed

- `world_df` (`mi_pipeline.py:36`) and `FRAME_WORLD` (`:78`) agree: gj uses tr0 thinned with seed 100+j (`sim_deploy.py:45`); sj uses outer split j; test uses full train. Training (`:55`) and scoring (`:88`) reconstruct the same histories. A world's own held-out interactions are excluded. Other inner worlds may contain its labels, but all remain inside tr0 and cannot expose va0.
- Token padding and logits are correct (`multi_interest.py:55`, `:74`; `train.py:83`). CPU probes found padding/permutation differences below 6e-8, exact forward/encoded agreement, and exact K=1/base equivalence after matching weights.
- `frame_feats` (`mi_pipeline.py:95`) correctly restores unsorted rows and handles missing users and a partial batch. Exercising the real function matched the existing seed-normalize/sum/renormalize convention and unseen-item ranks (`rerank.py:74`, `:135`). All observed history items remain excluded even when input is truncated.
- Random training subsets versus latest-64 inference (`train.py:61`, `mi_pipeline.py:109`) is an inherited mismatch, not MI-specific. It affects **86 s0 users (0.239%)**, versus 166 full-world users. Report that stratum; it cannot be dismissed as nonexistent.
- Default `fit_eval` otherwise matches C2: g1/g2/g3 order, **27,437,594 rows / 60,421 positives**, identical XGB parameters, seeds 0/1/2, 500 rounds, QuantileDMatrix, probability averaging, and gamma .15 (`mi_pipeline.py:138`, `:167`; `sim_deploy.py:187`). Neither comparison arm applies deployment edge boosting. Changed `params`, `bag`, or `rounds` cease to isolate MI.

## Fairness and decisive controls

Seed-specific early stopping can favor existing attention over MI seeds 1/2 fixed at seven epochs; selecting MI's K/epoch on va0 can favor MI. Shared baseline features do **not** guarantee cancellation: augmented trees can rely on their selected errors differently. Freeze choices and confirm on an unused outer split with every component rebuilt.

After the zero-extra reproduction, add **three genuinely new baseline-architecture seeds**, e.g. 10-12, as exactly the same two z/rank features, with seven fixed epochs in g1/g2/g3/s0. Existing seeds 0-2 already contribute to the ten-seed baseline and are not an equivalent control. Compare base, base+extra-baseline, and base+MI. Approximately 30 minutes of training is worthwhile before wider/deeper sweeps. To identify mechanism, train K4 tokens with **mean affinity** instead of log-sum-exp at the same budget. High raw cosine alone does not prove collapsed item rankings.

## Submission and one LB probe

If MI wins against both controls and confirms independently, train its XGB bag on s0/s1/s2 with full-world MI features for test. Retain count correction and submission 30's calibration/edge recipe; choose any blend weight using the corresponding clean comparison. Do not simultaneously introduce untested capacity or fingerprint changes. Use the single LB probe for this frozen MI candidate against the known **0.07566** submission-30 reference, retaining 30 as fallback.
