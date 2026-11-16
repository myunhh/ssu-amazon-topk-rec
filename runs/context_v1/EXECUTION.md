# Execution environment and attempts

All jobs reuse the existing local Python 3.13 virtual environment and XGBoost 3.4.1.
No remote GPU or dependency installation was used. Feature construction and all
four matched screens used OMP_NUM_THREADS=2 and MKL_NUM_THREADS=2.

The first confirmation attempt (`pipeline.log`, process 66138) was interrupted
with SIGINT before its first seed checkpoint because the shared OpenMP runtime
was capped at two threads. Exit status was 130 and no model/prediction artifact
was written; only the unchanged experiment manifest existed.

Setting OMP_NUM_THREADS=8 alone still reported two threads because
MKL_NUM_THREADS=2 affected the PyTorch-linked OpenMP library loaded by existing
imports. With both set to 8, threadpoolctl reported eight OpenMP threads. The
confirmation/deployment pipeline was restarted with that environment, retaining
the same data, seeds, model parameters and 1500-round schedule. The effective
thread change is an execution difference between screens and confirmation.

Superseded full-row pipeline invocation:

```sh
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib" \
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=2 \
VECLIB_MAXIMUM_THREADS=2 .venv/bin/python -u -m src.context_pipeline
```

Output: `runs/context_v1/pipeline_omp8.log`. The previous attempt log is preserved.
XGBoost's thread cap is documented in the
[v3.4.1 implementation](https://github.com/dmlc/xgboost/blob/v3.4.1/src/common/threading_utils.cc#L99-L112).

The separate Terra browser task is `01a1d335-dd24-7230-be2e-d5eee42348ea`.
Its initial Chrome readiness evidence is `browser/readiness.md`; no new CSV has
been submitted at this stage.

## Current sampled pipeline

The OMP8 full-row process 66747 completed seed 0, then was interrupted during
seed 1 after the 900-round log because of memory pressure. A live vmmap summary
reported physical footprint 9.3 GB and 4.7 GB of writable regions swapped out.
The completed seed-0 model and predictions are preserved. The interrupted
seed-1 model was not exported and is not counted as a result.

The active command is the same environment above with module
`src.context_sampled_pipeline`; output goes to `sampled_pipeline.log`.
Training retains every positive and weights 20%-sampled negatives by 5.
The four feature/sampling tests passed, as did Ruff and Python LSP diagnostics
for the new sampler. Evaluation remains on all original candidate rows.

The sampled preference confirmation completed, but its 8721 hits were below the
prior 8778-hit reference. Its deployment attempt was interrupted after the
400-round progress log and produced no finished model or CSV. The active runner
is now `src.context_control_pipeline`, using the same OMP8/MKL8 environment;
log: `control_pipeline.log`, selection: `final_selection.json`.
The captured historical memory output is `vmmap_full_attempt.txt`.

## Completed deployment

The control pipeline completed all three deployment seeds, their test predictions,
and both CSV exports at 15:18 Korea time. Outputs and SHA256 values are in
`submission_manifest.json`; `final_selection.json` is `artifacts_ready`.
Both files contain all 36,043 test users and 20 unique, in-range, unseen items per user.
The 35 blend differs from submission 32 for 3,942 users (mean Top-20 overlap 0.99449963).

The selection-rule description was qualified after execution to state that its
candidate list contains sampled-baseline components and excludes old-only.
The original executed wording remains in `control_pipeline.log`; no numeric values,
selection weights, models, predictions, or CSVs were changed by that correction.

Final modified exporter/control/sampling/blending source passed Ruff. The earlier
four feature/sampling tests passed. The completed matched-model reviewer response
and trace are `audit_matched_response.md` and
`.aris/traces/experiment-audit/2026-11-13_run01/002-matched-models-review`.
An intermediate sampling-only reviewer continuation was not captured as a raw
transcript before context compaction; the subsequent matched-model continuation
rechecked and superseded its completed-artifact findings. This is a trace gap,
not a claim of a separately preserved raw review.

## Completed Chrome submission

GPT-6.1 Terra submitted the file35 bytes once through native Chrome computer use.
The original long-path file chooser kept Open disabled. A verified byte-identical
copy at `/tmp/ssu_context35_6876f7ff.csv` enabled normal selection and upload.
The observed completed Public score was 0.07575 at 2026-11-13 15:28:17 Asia/Seoul,
versus prior submission32 at 0.07580. Quota changed from4 to3 only on the successful
submission. Evidence and preserved first-attempt details: `browser/result.md/json`.
No Kaggle CLI/API was used for submission or score retrieval. File34 was not submitted.
