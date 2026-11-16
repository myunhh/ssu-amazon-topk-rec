# SSU DataScience — Amazon top-k recommendation

Kaggle `ssu-data-science-amazon-top-k-recommendation` (36,043 users, 19,547 items, micro Recall@20).
Best submission so far: #41, Public 0.07821.

| Where | What |
|---|---|
| `src/` | Candidate generation, feature builders and the GBDT reranker behind submissions 01–41 (Mac, CPU/MPS). Hash-locked by on-disk manifests: do not edit. |
| `src/gpu/` | GPU ladder: neural experts trained on a 24GB CUDA box, turned into reranker features on the Mac. |
| `scripts/` | `gpu_*.sh` run on the GPU box, `mac_*.sh` on the Mac. |
| `docs/GPU_RUNBOOK.md` | Step-by-step guide for the GPU ladder (Korean). |
| `docs/GPU_VERIFICATION.md` | What was verified locally and what was not. |
| `DESIGN.md`, `runs/leaderboard_push_20261114/*.md` | Design and experiment history. |

Not in git: competition data (`kagglehub`), `runs/` caches, `artifacts/*.npy`, `submissions/`. The binary inputs the GPU
box needs are release assets of this repository (`gpu-inputs-v1`); results come back through release `gpu-results`.

```sh
# GPU box
scripts/gpu_setup.sh && scripts/gpu_run.sh e1 && scripts/gpu_push_factors.sh gpu_noid_s5 gpu_mi4_s5
# Mac
scripts/mac_fetch_factors.sh gpu_noid_s5 gpu_mi4_s5
```

Tests for the GPU ladder:

- Mac (all): `DYLD_LIBRARY_PATH=$PWD/.venv/lib/python3.13/site-packages/torch/lib PYTHONPATH=runs/leaderboard_push_20261114/fashion/vendor:$PWD .venv/bin/python -m pytest tests/test_gpu_*.py -q`
- GPU box (portable subset, also run by `scripts/gpu_setup.sh`): `test_gpu_factors.py`, `test_gpu_encode.py`, `test_gpu_inputs.py`, `test_gpu_ft.py`, `test_gpu_worlds.py`. `test_gpu_emit.py` and `test_gpu_gram_swap.py` need the Mac-only reranker stack.
