Read-only CatBoost / cross-model blend audit. You are not alone in the workspace;
do not edit sources, models, caches or active jobs. Own only report
.omo/evidence/leaderboard_push_20261114/audit012-catboost-blend.md.
Actual GPT-6-Astra/high, same-family/provisional. CPU2, no GPU, no training,
no full Gram refits, no submissions/browser. Keep memory bounded (~1GB).

1. Completed CatBoost numeric72-feature validation:
   runs/leaderboard_push_20261114/catboost/fashion_d6_it1500_seed0/validation.
   Check model/manifest/checkpoint probability identities, rootT metadata,
   candidate alignment, sampling, and independently replay bounded real rows at
   ntree_end500/1000/1500 from model.cbm. Isolated CatBoost dependency is under
   runs/leaderboard_push_20261114/catboost/vendor. Verify global actual-GT hits
   for the three checkpoints; expected8636/8674/8705. Independent checks can
   reuse already audited raw-candidate/truth provenance with explicit scope.
2. Original CatBoost blend control was outside its frozen manifest. Independently
   verify catboost_blend_control_lock.json and reconstruct its25/50% blends
   against the existing CLIP/attribute base bag8647; check saved hit counts.
3. New src/push_model_blend.py is now running the fixed3checkpoint x2fraction
   grid against the NEW Fashion-Gram bag8761. Inspect implementation and completed
   artifacts as available under model_blends/rich_temporal_preference_fashiongram_cat.
   Verify exact three-seed XGB mean, mixed probability arithmetic, alignment,
   actual-GT metrics and comparators; no independent validation claim because
   s0 has been repeatedly used. The standalone CatBoost comparator is Fashion7
   seed0=8652; its old blend comparator is CLIP/attribute8647; new mix comparator
   is Gram bag8761. Do not confuse these.
4. Read-only preflight its optional CSV export: uses only auto31.build (never
   its API-submitting main), one blend3 file, same two legacy components and
   existing calibration/edge recipe. The whole final legacy blend still lacks
   a clean matched local reconstruction, so component gains are not full-CSV gains.

Give artifact-backed findings promptly. If deployment/export has not run, mark
that scope preflight only rather than certifying hypothetical submission bytes.
