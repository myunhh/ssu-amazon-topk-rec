# Repeated latent Self/Cross attention experiment

The model in `src/models/latent_cross.py` uses eight learned taste tokens. Each
independently initialized, pre-LayerNorm decoder block applies latent self
attention, cross attention over the same embedded history, and a feed-forward
network, with residuals and dropout. History has no positional encoding and
padding is excluded from cross attention. Mean pooling and LayerNorm produce a
user vector; shared item embeddings and item bias produce all-item logits.
Masked softmax NLL trains these logits using held-out history items as targets.

The existing candidate-specific `--cross` scorer is a separate architecture.
Old checkpoints without `arch` still load as the original history encoder.
The new architecture rejects the old cross/CG-bias, positional, and mean-pooling
options instead of silently ignoring them.

## Run

From the repository root, with the existing data, embeddings, baseline models,
and candidate cache present:

```sh
# On this Mac, LightGBM needs the OpenMP library bundled with torch.
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
.venv/bin/python -u -m src.latent_experiment
```

This runs local training, CV, and conditional full-data training/export. Completed
training configurations and individual CV fits are reused. Input hashes prevent
CV caches from being reused after inputs or relevant source files change. A
training run interrupted before its summary completes restarts that model from
scratch; optimizer state is not resumed. Run only one experiment process at once.

A single configuration can be trained through the existing CLI:

```sh
.venv/bin/python -u -m src.train --out runs/latent_example \
  --arch latent-cross --num-latents 8 --layers 2 --meta text --cats \
  --val-frac 0.2 --split-seed 0 --seed 0 --epochs 30 --patience 4
```

## Comparison and export rules

- Depths 2 and 4, each with seeds 0/1/2; dimension 128, four heads, FFN 512,
  dropout 0.2. Other optimizer/masking settings match the baseline.
- Per-user random 20% holdout, split seed 0; maximum 30 epochs, patience 4.
- Reuse submission 24's candidates and baseline features. Each depth contributes
  one feature from three seed-normalized model scores.
- Compare baseline, baseline + latent2, and baseline + latent4 with two user-ID
  folds, five LightGBM seeds, 600 rounds, and calibration gamma 0.15.
- Select using full-precision Recall@20. A tie or lower score creates no new
  submission. The reported paired-user confidence interval is conditional on
  these fitted models and does not correct for model selection.
- For a winner, retrain each seed on full data for its own best local epoch,
  retain the full baseline candidate pool, and apply edge boost 1.5.
- Validate exact test-user order, 20 unique unseen valid items per user, and
  compare SHA256, per-user order, and per-user sets with all prior CSVs. Reject
  recommendations identical to a prior submission, including order-only changes.
- Successful export goes to `submissions/26_rerank_v3_cgev_latent<depth>_bag5_calib0.15_edge1.5.csv`.

This holds the existing validation recipe fixed; it does not remove limitations
of the baseline's metadata or repeated holdout-based selection. Small CV gains
should not be presented as proven leaderboard gains.

## Artifacts and validation

- Local checkpoints: `runs/a20_latent<depth>_s<seed>/`.
- CV inputs, feature cache, fold models/predictions, exact results, and export
  decision: `runs/latent_cross_v1/`.
- Training log for the initial execution: `runs/latent_cross_training.log`.
- Run tests: `.venv/bin/python -m pytest tests -q` (same OpenMP environment).

Implementation verification: 25 tests passed. Deliberate mutations to padding
masking, gradient flow, architecture dispatch, training-score consistency,
invalid-option guards, strict score selection, comparison completeness, and
set-based duplicate detection each caused the corresponding tests to fail.
All mutations were restored. The existing seed-0 baseline checkpoint's CPU
prediction hash remained
`9e049fda4a3c2a1b40429b8717dbfbfc086e224b69f374180bd2a2a3c33e9833`.
A real four-layer MPS minibatch produced finite loss 10.27760 and changed the
learned latents. Full experiment results are recorded in the JSON artifacts when
the execution finishes.
