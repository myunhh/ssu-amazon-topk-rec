# Brief for GPT-6-Astra (ultra) — Round 1: diagnose and design the next model

You are a peer reviewer and co-designer for a Kaggle recommender in this directory
(`/Users/myunhh/orca/workspaces/DataScience`). We lost 1st place on the public LB and need the next model.
Claude (Opus) coordinates; you and Claude will debate. Be adversarial and quantitative. Read code yourself.

## Rules
- READ-ONLY on everything except your output file `artifacts/astra_r1.md` (write your answer there, markdown, English).
- You MAY run short read-only Python analyses with `.venv/bin/python` (numpy/pandas/scipy/xgboost/lightgbm).
  Do NOT train attention models, do NOT start long jobs (>10 min), do NOT touch `runs/`, `submissions/`, `src/`.
  Another process may be using the GPU (MPS); stay on CPU.
- ARIS research skills are installed under `.agents/skills/` (e.g. `analyze-results`, `experiment-audit`,
  `kill-argument`, `idea-creator`, `experiment-plan`). Use them where they help.
- Data: `~/.cache/kagglehub/competitions/ssu-data-science-amazon-top-k-recommendation/` (see `src/data.py`).

## Task / metric
Top-20 per user for 36,043 users; micro Recall@20 = Σ|top20∩GT| / Σ min(|GT|,20). Test GT = random 20% per user
of the ORIGINAL history (never in train). Item train counts peak at 14 and tail to 7 → original was ~15-core;
this "edge" effect is already used (`src/rerank.py: edge_ratio`, `calibrate`).

## History (read `DESIGN.md`, `artifacts/submission-results.json` (subs 01–14), `artifacts/codex_ideas.md`
(your earlier advice, many items since implemented), `LATENT_CROSS.md`, `runs/boost_v1/result.json`,
`runs/attn2_v1/result.json`, `runs/attn2_v1/decision.json`, `runs/sim_v1/result.json`, `src/sim_deploy.py`)

Public LB (local CV in parentheses, LB/local ratio):
- 02 EASE alone 0.05072 (0.04747, 1.068); 05 EASE+3-seed attention 0.05964 (0.05386, 1.107)
- 11 LightGBM reranker 0.06923 (0.06481, 1.068); 12: 0.07181 (0.06670, 1.077); 13: 0.07205 (0.06718, 1.073)
- 14 LGB bag5 0.07220 (0.06744, 1.071)
- 15–24: calibration gamma, edge boost, CG-EASE features; LB scores of 15–24 were not recorded (unknown).
  Submission 24 local CV 0.069932.
- 26 XGBoost reranker trained on 3 augmented holdout splits (splits 0,1,2) 0.07492 (0.071189, 1.052)
- 27 rank-blend of three XGB bags 0.07500 (0.071425, 1.050)
- 29 = 26 + apply-time count features ×0.8 + recomputed edge ratio: 0.07539
- 30 = 27 + same count fix: 0.07566  ← our best known. Someone has now passed us (their score unknown to us).

Current pipeline (`src/boost_cv.py`, `src/boost_split.py`, `src/boost_submit.py`, `src/attn2_rerank.py`,
`src/rerank.py`, `runs/sim_v1/make_29_30_edgecons.py`): components (EASE λ500, 10-seed set-attention with text/
category meta, BGE text KNN, review KNN, multi-window episode graphs, content-gram EASE) → blend top-200 +
per-expert top-30 candidates → ~45 features → XGBoost binary (trained on train-fold users of splits 0..k, each
split rebuilds every component on its own 80% train) → item calibration γ=0.15 → edge boost^1.5 → top-20.
Reranker-side feature additions have been saturating (many +/-0.0003 noise results in `runs/boost_v1/result.json`).
The neural set-transformer reranker lost (−0.0034). Bigger/deeper attention and latent cross-attention gave
no gain once seeds were averaged.

## Open puzzle (most important)
The LB/local ratio fell from ~1.07 (single-split LGB) to ~1.05 when training on augmented splits, while the
nested deployment simulation (`src/sim_deploy.py`, `runs/sim_v1`) predicts ~1.115 and only −0.00108 deployment
loss. Count rescaling ×0.8 recovered +0.0005–0.0007 on LB. Claude's current hypothesis (please attack it):
**multi-split item memorization leak** — item-constant features (price, meta_log_nrating, meta_avg_rating,
item_mean_rating …) fingerprint items; across splits 0..k the tree can learn each item's base count, so the
split-0 count deficit c'_i(split0) reveals how many of item i's interactions were held out in split 0
(including test-fold users' labels). That inflates local CV for augmented training and teaches a dependency
that does not exist in the real test world (only one realization of counts there). Other candidates: split-0
attention checkpoints were early-stopped on split-0 validation labels (selection leak in split-0 features
only), 80%→100% feature shift beyond counts, edge/calibration interactions.

## What I want in `artifacts/astra_r1.md`
1. Your verdict on the puzzle: which explanation(s) are most likely, with code references (file:line) and,
   if cheap, a quick quantitative check you ran. Propose the decisive experiment(s) for each hypothesis.
2. A ranked plan for the NEXT model (aim: +0.002 to +0.005 LB over 0.07566), 4–6 items, each with mechanism,
   why it adds signal/robustness the current pipeline lacks, implementation sketch (files/functions),
   validation recipe that would actually predict LB (given the puzzle), cost on an M1 Pro 16GB (MPS, no CUDA),
   expected gain and main risk. Include at least one option in the attention / model-scaling direction the
   user cares about, with an honest prior.
3. Anything in the current code you believe is a bug or leakage.
Keep it under ~1,500 words, dense. Finish by writing the file, then report done.
