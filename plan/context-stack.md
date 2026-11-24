---
title: Context-aware blend weights over the T6 + MLP10 reranker scores
slug: context-stack
status: abandoned
created: 2026-11-20
tier: base
review: passed
---

# Context-aware blend weights over the T6 + MLP10 reranker scores

## Request
> ㄱㄱ

Reply to the agent's proposal: "가중치를 상황별로 학습하기 (추천). 지금은 모든 사용자에게 25/25/50으로 같은 비율을 씁니다. 대신 작은 모델이 … 모델별 확률, 사용자 이력 길이, 상품 인기도를 보고 가중치를 정하게 합니다. … 지난번과 같은 기준을 씁니다. dev에서 +62건 이상이고, 새 분할에서 95% 구간이 0보다 커야 합니다. 통과하면 이번에는 제출 파일까지 만듭니다."

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | No Qwen. Improve the method behind the current best file `runs/dse_rerank/t6_near6_mlp10_main.csv` (Public 0.089441, `runs/dse_rerank/public_score.json`). | 2026-11-20, user message ("Qwen 안쓰고 현재 최고점 파일을 만든 방법에서 개선") |
| D2 | Replace the fixed 25/25/50 weights with weights that depend on the user and item context, on top of the existing model scores. | 2026-11-20, user "ㄱㄱ" to the proposal |
| D3 | Gates: cross-fitted dev ≥ +62 hits over the fixed blend; then one new-split check with block-bootstrap 95% lower bound > 0. | same |
| D4 | If both gates pass, produce a validated submission CSV (standing rule in `AGENTS.md`). Upload stays with the user. | 2026-11-20, `AGENTS.md` and the proposal |

## Goal
The user gets either a validated submission CSV whose context-aware blend beat the fixed MLP10 blend on dev and on a separate split, or a recorded stop with the numbers that failed.

## Acceptance criteria
- [ ] A1 `dse_results/stack/dev.json` reports, on the rebuilt dev case, cross-fitted hits for V1 (bucket weights) and V2 (LightGBM ranking stacker), the fixed MLP10 blend hits on the same scores, the chosen variant, its delta with block-bootstrap interval, and the gate decision.
- [ ] A2 If A1 passes, `dse_results/stack/holdout.json` reports the chosen stacker (fitted on all dev users) against the fixed blend on the holdout case, with the block-bootstrap interval and the gate decision; if A1 fails, this file records that the step was not run.
- [ ] A3 If both gates pass, `runs/dse_rerank/stack_main.csv` exists, passes `python -m src.validate_submission`, and `runs/dse_rerank/stack_export.json` records its SHA256 and mean overlap with the current best file; otherwise no CSV is written and the stop is recorded.
- [ ] A4 Earlier DSE records stay unchanged: no existing file under `dse_results/outputs/`, `dse_results/dse_log.csv`, or `runs/dse_rerank/t6_near6_mlp10_*` is modified.
- [ ] A5 README, `docs/GPU_VERIFICATION.md` and `refine-logs/EXPERIMENT_TRACKER_T6.md` record the outcome.

## Won't
- Qwen or any new base model; changing candidates, features or the T6/MLP training recipes.
- Using the confirm or final case truth for selection (final has none).
- Uploading to Kaggle, git commit or push.
- Re-running the stacker search after seeing holdout results.

## References
`docs/refs/` does not exist and no Context7 tool is available.

| Topic | Source (`docs/refs/…` or Context7 ID + query) | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| LightGBM lambdarank (`objective=lambdarank`, `group`) | https://lightgbm.readthedocs.io/en/stable/Parameters.html | 4.x | 4.7.0 installed | T1 |
| Existing harness (`frame`, `Scorer`, `fit_mlp`, `block_interval`) | `scripts/dse_rerank.py`, `scripts/cf_cases.py` | repo | repo | T1 |

Version mismatches: none.

Proposed `docs/refs/manifest.json` additions: none.

## Contracts
- Base scores per case (written by the harness into the case's `runs/dse_scores/`): `t6_seed0..2`, `t6_cat` from `dse_rerank.py prepare`, and the ten MLPs of `dse_results/configs/candidate.json` fitted by `stack_blend.py scores` with `dse_rerank.fit_mlp` and the same config files. Group scores: `xgb` = mean of the three T6 seeds, `cat`, `mlp` = mean of the ten MLPs. The fixed blend is `.25·xgb + .25·cat + .5·mlp` with item calibration γ = 0.15, exactly the current best recipe.
- Context: `n_obs_pct` = the within-case percentile rank of the user's observed review count among all users; `expected_pct` = the within-case percentile rank of the item's observed count among all items; `calib` = log of the γ = 1 calibration factor of the fixed blend for the item. Percentile ranks keep the scale equal between dev/holdout (80% observed) and final (100% observed).
- V1: users split into 4 buckets by `n_obs_pct` quartiles (edges 0.25/0.5/0.75, computed per case). Per bucket, weights on the (xgb, cat, mlp) simplex in steps of 0.1 plus the fixed point (.25, .25, .5) — 67 points — with γ = 0.15 and each point calibrated on its own blend; pick the point with the most hits on the fitting users (ties: the earliest point in the list, which places the fixed point last).
- V2: LightGBM `lambdarank` (eval metric ndcg@20, default `lambdarank_truncation_level`, 300 rounds, 15 leaves, learning rate 0.05, min_data_in_leaf 200, seed 0, deterministic), one query per user, features: the three group scores, their within-user ranks, the standard deviation of the ten MLP scores, `n_obs_pct`, `expected_pct`, `calib`. Top 20 by raw stacker score, γ = 0.
- Cross-fitting on dev: users split into two folds by alternating 128-user blocks of `C.user_order`; fit on one fold, score the other, sum hits over both.
- Gate 1: the variant with more cross-fitted dev hits is chosen (tie: V1); it passes when its delta over the fixed blend is ≥ +62 hits. Gate 2: the chosen variant refitted on all dev users, applied to the holdout case; passes when the lower bound of `Scorer.interval` (block bootstrap, seed `BOOTSTRAP_SEED` = 20261118) of its delta over the fixed blend is > 0.
- Fitted stackers persist in `dse_results/stack/` (`v1.json` weights and edges, `v2.txt` LightGBM model) so later cases need no dev scratch.
- Export on the final case uses the dev-fitted stacker unchanged and writes `runs/dse_rerank/stack_main.csv`; refused if it exists or fails the validator.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | — | authorization: local offline script; persistence: the JSON is the artifact |
| A2 | AT-02 | — | authorization: local offline script; persistence: the JSON is the artifact |
| A3 | AT-03 | AT-04 | authorization: no upload; persistence: file and receipt checked |
| A4 | AT-05 | — | authorization, failure: read-only comparison |
| A5 | AT-06 | — | authorization, persistence, failure: documents |

### AT-01 — dev cross-fit and gate 1
- Requirement: A1
- Preconditions / data: dev case prepared by `dse_rerank.py prepare --case dev`; ten MLP scores written by `stack_blend.py scores --case dev`
- Actions: `stack_blend.py dev`
- Expected outcome: exit 0; `dse_results/stack/dev.json` has `fixed_hits`, `v1_hits`, `v2_hits`, `chosen`, `delta_hits`, `interval`, `gate1` (true when delta ≥ 62); `fixed_hits` within ±60 of the stored DSE dev value 10,342
- Verification: `python -c` reading the JSON
- Owners: implementer main; executor main
- Evidence required: the printed numbers

### AT-02 — holdout and gate 2
- Requirement: A2
- Preconditions / data: AT-01 done; when `gate1` is true, the holdout case prepared and its MLP scores written; when `gate1` is false, no holdout prepare
- Actions: `stack_blend.py apply --case holdout`
- Expected outcome: `dse_results/stack/holdout.json` has `fixed_hits`, `stack_hits`, `delta_hits`, `interval`, `gate2` (true when the lower bound > 0); when `gate1` is false the file says `not_run`
- Verification: `python -c` reading the JSON
- Owners: implementer main; executor main
- Evidence required: the printed numbers

### AT-03 — submission file
- Requirement: A3
- Preconditions / data: `gate1` and `gate2` true; final case prepared and MLP scores written
- Actions: `stack_blend.py export`; `python -m src.validate_submission runs/dse_rerank/stack_main.csv`
- Expected outcome: validator prints `OK`; `stack_export.json` has the SHA256 equal to `sha256sum` of the CSV and the mean overlap with `runs/dse_rerank/t6_near6_mlp10_main.csv`
- Verification: the two commands and `sha256sum`
- Owners: implementer main; executor main
- Evidence required: validator output, SHA256, overlap

### AT-04 — no file on a failed gate
- Requirement: A3
- Preconditions / data: a run where either gate is false
- Actions: inspect `runs/dse_rerank/`
- Expected outcome: no `stack_main.csv`; the failing JSON states which gate failed and its numbers
- Verification: `ls runs/dse_rerank` and reading the JSON
- Owners: implementer main; executor main
- Evidence required: listing and gate fields

### AT-05 — earlier records untouched
- Requirement: A4
- Preconditions / data: SHA256 list of `dse_results/outputs/*`, `dse_results/dse_log.csv`, `runs/dse_rerank/t6_near6_mlp10_*` taken before T2, saved to `dse_results/stack/before.sha256`
- Actions: `sha256sum -c dse_results/stack/before.sha256`
- Expected outcome: every line OK
- Verification: the command
- Owners: implementer main; executor main
- Evidence required: command summary

### AT-06 — records updated
- Requirement: A5
- Preconditions / data: final JSON outputs
- Actions: read the README top block, the new `docs/GPU_VERIFICATION.md` section and the new tracker row
- Expected outcome: each states the dev delta, the holdout interval (or that it was not run) and the CSV path/SHA256 (or that none was written), matching the JSON
- Verification: script comparison of the dev delta and holdout lower bound against the JSON
- Owners: implementer main; executor main
- Evidence required: matched values

### Execution record
Candidate: cand-stack-20261120

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | dev.json: fixed 10342 (stored 10342), v1 10304, v2 10013, chosen v1, delta −38, interval [−0.000684, +0.000065], gate1 false | — |
| AT-02 | PASS | holdout.json: status not_run, reason gate1 failed on dev | — |
| AT-03 | BLOCKED | precondition gate1 and gate2 true not met | gate1 failed; export not run by design |
| AT-04 | PASS | runs/dse_rerank has no stack_main.csv; holdout.json names gate1 failure; dev.json holds the numbers | — |
| AT-05 | PASS | sha256sum -c dse_results/stack/before.sha256 → all 194 OK | — |
| AT-06 | PASS | README, GPU_VERIFICATION, tracker state −38 and no file; GPU_VERIFICATION and tracker carry lower bound −0.000684 matching dev.json | — |

## Tasks
### Phase 1: harness
- [x] T1 `scripts/stack_blend.py` (scores, dev, apply, export, driver) and `dse_results/run_stack.sh`
  - files: `scripts/stack_blend.py`, `dse_results/run_stack.sh`
  - scenarios: AT-01, AT-02, AT-03
  - refs: LightGBM lambdarank, Existing harness
  - check: `ruff check scripts/stack_blend.py`; `cd runs/cf_candidate_upgrade/execution && PYTHONPATH=$PWD:/home/yhmin/ssu-amazon-topk-rec/scripts python /home/yhmin/ssu-amazon-topk-rec/scripts/stack_blend.py --help`
  - evidence: ruff clean; --help prints usage from the execution cwd; synthetic smoke: fit_v1 returns 4x3 rows summing to 1 over 67 points, fit_v2 trains and predicts

### Phase 2: runs
- [x] T2 Snapshot hashes; release stale dev scratch (pid 544119 is dead); prepare dev; MLP scores; dev cross-fit; release dev
  - files: `dse_results/stack/`
  - scenarios: AT-01, AT-05
  - check: AT-01
  - evidence: run_stack.sh: dev prepare (receipts identical, t6 bag3 10,275), 10 MLP fits, stack dev → fixed 10,342, V1 10,304 (−38, [−0.000684, +0.000065]), V2 10,013; gate1 false; dev released
- [x] T3 Always run `stack_blend.py apply --case holdout`: with `gate1` false it only writes `not_run`; with `gate1` true it follows a holdout prepare and MLP scores, then releases holdout
  - files: `dse_results/stack/`
  - scenarios: AT-02, AT-04
  - check: AT-02
  - evidence: stack_blend.py apply --case holdout → holdout.json status not_run (gate1 failed); no holdout prepare
- [!] T4 Final export (only if gate 2 passes)
  - files: `runs/dse_rerank/stack_main.csv`, `runs/dse_rerank/stack_export.json`
  - scenarios: AT-03, AT-04
  - check: AT-03
  - blocked: gate1 failed on dev (−38 < +62); by plan no final prepare or export. Unblocks only with a new candidate that passes gate 1.

### Phase 3: records
- [x] T5 Update README, verification doc, tracker
  - files: `README.md`, `docs/GPU_VERIFICATION.md`, `refine-logs/EXPERIMENT_TRACKER_T6.md`
  - scenarios: AT-05, AT-06
  - check: AT-05, AT-06
  - evidence: README line 7, docs/GPU_VERIFICATION.md section 상황별 결합 가중치, tracker R617 (and R616 Public 0.089441) record the outcome

## Verification
- Build / lint / typecheck: `ruff check scripts/stack_blend.py`
- Tests: none added; the gates are the measurement
- Smoke: dev run end to end (AT-01)

Results (filled during run):
- `ruff check scripts/stack_blend.py` → All checks passed
- `dse_results/run_stack.sh` → exit 0 in 3,377 s; dev prepare receipts identical, fixed blend 10,342, V1 10,304, V2 10,013, gate 1 false, holdout `not_run`

## Risks and open questions
- Cost: each case needs its frames rebuilt (final took 44 min) plus ten MLP fits (6 min). Dev, holdout, final ≈ 2.5-3 h, sequential because each case scratch uses tmpfs (34 GB free). — recommended: stop after the first failed gate.
- MLP training is not byte-reproducible, so the fixed-blend hits will differ slightly from the stored 10,342 / 10,291. — recommended: compare only against the fixed blend recomputed on the same rebuilt scores.
- Choosing between V1 and V2 on dev adds selection; the stored fixed blend was itself the best of 17 on dev. — recommended: holdout is the deciding check; V2 never sees holdout labels.
- V2's scores are not probabilities, so the γ calibration is replaced by the `calib` feature. — recommended: keep γ = 0 for V2 as written.
- The holdout case was already used once, to confirm the fixed MLP10 blend (`DSE_REPORT.md`). Gate 2 is its second use. — recommended: accept; the stacker is chosen on dev only and the holdout is touched once for it.

## Plan review
- Round 1 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 68e515bd834b — verdict: REVISE
  - F1 [B4] `n_obs` and `expected` change scale in the final case (100% observed vs 80%) — status: fixed (within-case percentile ranks; V1 edges per case)
  - F2 [B2] nothing wrote `holdout.json` when gate 1 failed — status: fixed (T3 always runs `apply`; AT-02 precondition)
  - F3 [B2] bootstrap seed unnamed — status: fixed (`BOOTSTRAP_SEED` = 20261118 via `Scorer.interval`)
  - F4 [B4] T1 `--help` check fails from the repo root — status: fixed (execution cwd and PYTHONPATH)
  - Non-blocking notes adopted: holdout second use in Risks; scratch release in T2/T3; Public 0.089441 per `public_score.json`; fixed point added to the V1 grid and tie rules; lambdarank truncation stated and deterministic set
- Round 2 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 721ae7ed5179 — verdict: PASS
  - Non-blocking notes, already true in the implementation: grid order ascending by (xgb, cat) then the fixed point; LightGBM `force_row_wise` with fixed `num_threads`; `stack_blend.py dev` writes `v1.json` and `v2.txt`; percentile ranks use average ties (`pandas.rank(pct=True)`)

## Changes
- 2026-11-20: gate 1 failed (V1 −38 hits, V2 −329). As planned, T4 (final export) and AT-03 are blocked and no CSV exists. The plan is closed as abandoned so it does not stay active; requirements A1, A2, A4, A5 were met and A3's no-file branch (AT-04) held.
