# SSU DataScience — Amazon top-k recommendation

Kaggle `ssu-data-science-amazon-top-k-recommendation` (36,043 users, 19,547 items, micro Recall@20).
Best user-reported Public score: **0.08958** for [`pc_tgt12_main.csv`](https://github.com/myunhh/ssu-amazon-topk-rec/releases/download/submission-models-20261124/pc_tgt12_main.csv): T6 XGBoost 20% + CatBoost 20% + ten pointwise MLPs 30% + ten listwise-loss MLPs 30%, item target E^1.2, calibration 0.10, no row normalization (reported 2026-11-24). The leaderboard is computed on the full test data.
The previous best, [`lb_g10_mlp60_main.csv`](runs/dse_rerank/lb_g10_mlp60_main.csv), scored 0.08956 with the same blend and calibration but target E ([scores](runs/dse_rerank/public_scores_20261123.json)). The new best gains 0.00002. The dev-best calibration variant `pc_row20` gained 13 dev hits but lost 0.00019 on Public; dev hit gains are not a reliable conversion to Public scores.
The 25/25/25/25 blend at calibration 0.10, [`lb_cmix_g10_main.csv`](runs/dse_rerank/lb_cmix_g10_main.csv), scored 0.08955 ([scores](runs/dse_rerank/public_scores_20261122.json)).
The same blend with calibration 0.15, [`near_list_cmix_main.csv`](runs/dse_rerank/near_list_cmix_main.csv), scored 0.08951 ([scores](runs/dse_rerank/public_scores_20261121.json)). Of the 2026-11-22 probes around it, MLP share 0.6 scored 0.08953, calibration 0.20 and MLP share 0.4 scored 0.08949, and 20 + 20 MLP members scored 0.08945.
The previous best was [`t6_near6_mlp10_main.csv`](runs/dse_rerank/t6_near6_mlp10_main.csv) at 0.089441 ([record](runs/dse_rerank/public_score.json)), then T6 [`t6_near6_bag3_main.csv`](runs/t6_features/t6_near6_bag3_main.csv) at 0.08891 and T3 [`bag3_main.csv`](runs/cf_candidate_upgrade/cases/final/results/order_observed/bag3_main.csv) at 0.08890; T3's [`submission.csv`](runs/cf_candidate_upgrade/submission.csv) is `bag3_full.csv` at 0.08029.
Root [`submission.csv`](submission.csv) remains `submissions/ordering_rank411.csv` (0.07931). None of these files requires retraining.
A context-aware reweighting of the same scores (`scripts/stack_blend.py`, 2026-11-20) lost to the fixed blend on dev (−38 hits, [`dse_results/stack/dev.json`](dse_results/stack/dev.json)) and produced no submission file.
Listwise-loss MLP members (`scripts/list_mlp.py`, 2026-11-20) beat the pointwise MLPs alone by 80 dev hits but added only +13 to the blend ([`dse_results/list/dev.json`](dse_results/list/dev.json)), below the +62 gate, so no submission file was produced.
Measuring why: the listwise MLPs mostly find the same true items XGBoost and CatBoost already find (cause `overlap`); the best re-weighting reached +31 hits, also below the gate ([`dse_results/list_weights/dev.json`](dse_results/list_weights/dev.json)).
Five near-miss files were then exported anyway (2026-11-21). On Public, the two blends without a weight search scored best (cmix 0.08951, cnew 0.08949) and the dev-best grid weights scored worst (0.08935).

The candidate-expansion run selected `order` using fixed validation gates for the full blend; `bag3_main.csv` omits the two legacy models.
The earlier `hillclimb_07931` experiment did not pass its gates or produce a submission. See [GPU_VERIFICATION.md](docs/GPU_VERIFICATION.md) for the comparisons and score receipts.

처음 보는 분은 [아마존 추천 과제: 무엇을 받고 어떻게 채점하나?](docs/T3_MAIN_STUDY.html#start)부터 읽는다. [T3 main 지식 그래프](docs/T3_MAIN_STUDY.html#graph)와 [사용자 한 명의 추천 목록 만들기](docs/T3_MAIN_STUDY.html#lab)도 같은 파일에 있다. HTML을 브라우저에서 열면 데이터나 GPU 없이 실습할 수 있다.

## Download the best submission and five unsubmitted candidates

[GitHub Release: submission-models-20261124](https://github.com/myunhh/ssu-amazon-topk-rec/releases/tag/submission-models-20261124) contains the six CSVs, trained weights, feature dependencies, `manifest.json` and `SHA256SUMS`. This repository is private; downloads require access. No Kaggle upload is performed.

The five candidates combine `tgt12` (Public 0.08958) with `row10` (0.08954). Their Public scores are **unmeasured**:

| Candidate CSV | Combination | Local hit change vs tgt12 |
|---|---|---:|
| `cb_rank_t65_main.csv` | Top20 ranks, 65% tgt12 | +10 |
| `cb_rank_t50_main.csv` | Top20 ranks, 50% tgt12 | +9 |
| `cb_score_t80_main.csv` | User-normalized scores, 80% tgt12 | +4 |
| `cb_rank_t80_main.csv` | Top20 ranks, 80% tgt12 | +2 |
| `cb_score_t65_main.csv` | User-normalized scores, 65% tgt12 | +1 |

These counts combine two overlapping local splits used for selection, not independent confirmation or Public predictions. All six recipes share **24 rerankers**: three XGBoost models, one CatBoost model, ten pointwise MLPs and ten listwise MLPs. The MLP checkpoints include fitted quantile boundaries and feature order, not just training configurations.

Use [the saved-model replay instructions](docs/GPU_VERIFICATION.md#saved-model-release-20261124) for this exact ensemble. They require the original Kaggle data and CUDA but do not retrain the MLPs. The general training pipeline below is a separate reconstruction path, not the command for reproducing these six files.

## Train from raw data

Preparation, training and inference run entirely on the Linux CUDA server in the active Conda environment.
No transferred inputs, private Release bundles, historical checkpoints or historical submission CSVs are required.

| Path | Purpose |
|---|---|
| `run_pipeline.sh` | Raw competition data → features → training → validation trials → selected-model inference → `submission.csv` |
| `src/gpu/prepare.py` | Download competition data and pinned public encoders; create text, review and image features |
| `src/gpu/pipeline.py` | Invoke existing candidate generators, expert trainers, legacy models and reranker in dependency order |
| `src/gpu/stack.py` | XGBoost/CatBoost fitting, fixed promotion gates and submission export |
| `src/gpu/hillclimb.py` | Bounded pairwise/NDCG ranking trials, held-apart user confirmation, guarded export without overwriting the original |
| `docs/GPU_RUNBOOK.md` | Commands, reconstruction choices, storage requirements and experiment rules |
| `docs/GPU_VERIFICATION.md` | Observed verification results, separated from historical records |
| `DESIGN.md`, `runs/leaderboard_push_20261114/*.md` | Model design and experiment history |

```sh
conda activate base

# Only on an unconfigured environment:
# scripts/gpu_setup.sh --env-only

./run_pipeline.sh
```

The launcher uses `$CONDA_PREFIX/bin/python`, not `.venv` or `uv`. Kaggle credentials and accepted competition rules
are needed for the first data download. The current GB10 Conda environment is already configured; do not reinstall it
before every run.

The default run reconstructs the 101-feature control, evaluates observed/shuffled file-order features and five-seed
NoID/MI4 ensembles, then deploys the best candidate passing the fixed validation gates. If no candidate passes,
it deploys the control. It does not upload to Kaggle or GitHub.

Outputs:

- `submission.csv`: validated `user_id,item_id`, all 36,043 test users, 20 distinct unseen items each.
- `runs/gpu_ladder/pipeline/selection.json`: validation counts, eligibility and selected recipe.
- `runs/gpu_ladder/pipeline/submission.json`: CSV hash and validation receipt.
- `runs/gpu_ladder/pipeline/logs/`: per-stage logs; expert seed logs also live under `runs/gpu_ladder/logs/`.

Large intermediate caches use a dedicated `/dev/shm/amazon-topk-*` directory by default. It consumes RAM and is lost
on reboot. Final test models, inference arrays and the submission remain on disk. Use `--scratch /path/to/new-directory`
on a sufficiently large persistent filesystem to keep intermediates across reboots. Existing user files are not deleted;
only generated scratch pickles are removed after conversion to candidate arrays.

Some historical preprocessing files were never committed. Review text formatting, legacy CLIP preparation and base
attention settings are explicitly reconstructed, so this is not a byte-for-byte reproduction of historical #41.
Ordering is competition-specific; its effect is tested against both the ordinary control and shuffled ordering.
