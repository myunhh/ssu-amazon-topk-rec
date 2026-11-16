# Context reranker experiment, 2026-11-13

Goal: train a new candidate reranker, create a valid Top-20 submission, and have
GPT-6.1 Terra submit it through the user's existing Chrome session and read its score.

Hypothesis: daily item activity matching and visual/attribute preference provide
information absent from the existing 45-feature reranker. No Transformer superiority
is assumed: previous local trials did not establish an improvement in the final blend.

Features: fixed symmetric day windows 0/3/14/60, with a global-frequency prior;
CLIP cosine max/mean/top-three/positive-history mean; department and material affinity.
Interaction-derived features use only the observed history of their own world.
The existing two aggregate metadata features remain in every controlled arm, as
requested. They contain outer validation information. This is therefore a relative
competition experiment, not a leakage-free estimate of generalization.

Screen: baseline/time/preference/both, same g1 training frame, seed 0, depth 5,
eta .05, 500 rounds, identical quantile iterator and count correction. Evaluation
uses s0, full ground-truth denominator, calibration .15, fixed candidate rows.
Confirm the best feature configuration on g1/g2/g3, eta .02, 1500 rounds, seeds
0/1/2, against the saved 1500-round baseline. Report paired-user conditional
intervals and selection bias; a single split is not proof of broad superiority.
Train the selected model on s0/s1/s2 for deployment. Preserve the existing
post-processing and compare a single model and a blend with the saved components.
All full-fit scores are inference outputs, never used as validation predictions.

Acceptance: actual completed training logs/models and metrics; feature provenance;
submission format, users, unique items and seen-item exclusion verified; fresh
experiment audit; Terra-observed submission status and score (or an exact external
blocker). Existing models/files are not overwritten. No CLI submission is used.

## Resource amendment after the first pooled seed

The full-row confirmation completed seed 0: 8719 hits, versus 8741 for the old
same-seed baseline. Seed 1 was interrupted after its 900-iteration progress log;
no completed seed-1 result or full-row bag-3 result is claimed. vmmap observed a
9.3 GB footprint with 4.7 GB swapped, and iteration time rose sharply.

The current execution path is `src.context_sampled_pipeline`. It preserves all
positive training rows, independently samples 20% of negative training rows, and
gives sampled negatives weight 5 (positives weight 1). Thus the sampled loss is
an unbiased estimate of the full-row loss, but the fitted trees need not match.
Sampling uses training-world labels only. All validation candidates and the
123263 denominator remain unchanged. A sampled baseline and sampled preference
model use the same seed-0 negative rows for the controlled comparison. The new
preference model still uses seeds 0/1/2, depth 5, eta .02, 1500 rounds.

The original unsampled attempts remain available as evidence. This amendment
changes training, not the evaluation protocol, and must be disclosed in claims.

## Selection amendment after completed sampled preference ensemble

The sampled preference ensemble completed all three seeds and scored 8721 hits
(0.07075116), versus the previous full-row baseline ensemble's 8778. Its matched
seed-0 comparison also lost 25 hits to the sampled baseline. Preference features
are therefore excluded from final deployment. The in-progress preference test
fit was interrupted without a completed test checkpoint or submission.

The current runner is `src.context_control_pipeline`. It completes baseline
sampling seeds 1 and 2, combines them with the already completed seed 0, performs
the matched three-seed comparison, and evaluates 25/50/75% probability blends
with the existing baseline component. It trains the sampled 45-feature baseline
on s0/s1/s2 for deployment. The chosen positive blend weight is applied before
the existing rank-blend/calibration/edge procedure. The prior best remains the
reference; selection among new-containing candidates is not proof of improvement.
