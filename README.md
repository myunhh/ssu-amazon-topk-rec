# SSU DataScience — Amazon top-k recommendation

Kaggle `ssu-data-science-amazon-top-k-recommendation` (36,043 users, 19,547 items, micro Recall@20).
Best submission so far: #41, Public 0.07821.

All model fitting belongs on the Linux RTX 4090 server. The Mac prepares inputs and runs training-free checks.

| Where | What |
|---|---|
| `src/` | Candidate generation, feature builders and the GBDT reranker behind submissions 01–41 (produced on the Mac). Do not edit: the server self-check reproduces its results. |
| `src/gpu/` | Server pipeline: neural experts (`train_frozen`, `train_ft`, `encode_*`), feature emission (`emit`, `gram_swap`, `ordering`), reranker fitting, gates and export (`stack`), transport (`bundle`, `inputs`). |
| `scripts/` | `gpu_*.sh` run on the server, `mac_pack_inputs.sh` on the Mac. |
| `docs/GPU_RUNBOOK.md` | Step-by-step guide (Korean). |
| `docs/GPU_VERIFICATION.md` | What was verified without the server and what was not. |
| `refine-logs/EXPERIMENT_PLAN.md` | Ordering Artifact ablations, leakage boundaries and final-report requirements. |
| `DESIGN.md`, `runs/leaderboard_push_20261114/*.md` | Design and experiment history. |

Not in git: competition data (`kagglehub`), `runs/` caches, `artifacts/*.npy`, `submissions/`. The server gets what it
needs from release assets of this repository: `gpu-inputs-v1` (embeddings, images, model snapshot) and `gpu-stack-v1`
(reranker inputs, 7 worlds × 101 features).

```sh
# server
scripts/gpu_setup.sh stack                    # env, data, inputs, training-free self-check against the Mac results
scripts/gpu_stack.sh control                  # reference re-fit of the unchanged recipe
ORDERING=observed scripts/gpu_stack.sh validate ordering
ORDERING=shuffled scripts/gpu_stack.sh validate ordering_shuffled
scripts/gpu_run.sh e1                         # 5-seed expert ensembles
NOID=gpu_noid_s5 MI4=gpu_mi4_s5 scripts/gpu_stack.sh validate e1    # gates; deploy only on "promote": true
```

Training-free preparation checks on the Mac:

```sh
DYLD_LIBRARY_PATH=$PWD/.venv/lib/python3.13/site-packages/torch/lib \
PYTHONPATH=runs/leaderboard_push_20261114/catboost/vendor:$PWD \
.venv/bin/python -m pytest tests/test_gpu_bundle.py tests/test_gpu_stack.py tests/test_gpu_ordering.py tests/test_gpu_emit.py -q
```

`gpu_setup.sh` runs the complete GPU test set on the server, including opt-in fitting tests with `RUN_TRAINING_TESTS=1`.
Ordering is permitted only for this competition. Compare it with both an artifact-free control and shuffled user order.
The report must separate its effect from the conventional recommender improvements and disclose its generalization limits.
