---
title: Listwise-loss MLP members for the T6 + MLP10 blend
slug: listwise-mlp
status: done
created: 2026-11-20
tier: base
review: passed
---

# Listwise-loss MLP members for the T6 + MLP10 blend

## Request
> rr

"rr" is "ㄱㄱ" typed with the keyboard in English mode, answering the agent's question: "순위 학습 MLP로 진행할까요?" after proposing "한 사용자의 후보 전체를 순위로 학습하는 MLP … 같은 기준(+62건, 새 분할 95% 구간이 0 초과)을 통과하면 제출 파일까지 만듭니다."

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | No Qwen; add new reranker members to the method behind `runs/dse_rerank/t6_near6_mlp10_main.csv` (Public 0.089441). | 2026-11-20, user "Qwen 안쓰고 현재 최고점 파일을 만든 방법에서 개선" |
| D2 | The new members are MLPs trained with a per-user ranking (listwise) loss. The ranking runs over each user's sampled candidate list (all positives plus 20% of negatives) with a sampling correction, not over every candidate, to keep GPU memory equal to the pointwise MLPs. | 2026-11-20, user "rr" to the proposal; sampling detail added by the agent |
| D3 | Gates: dev ≥ +62 hits over the fixed MLP10 blend; then the holdout case with block-bootstrap lower bound > 0 (seed 20261118). | same proposal |
| D4 | Both gates pass → validated submission CSV (`AGENTS.md` rule); upload stays with the user. | `AGENTS.md` |

The dev frame rebuild (`dse_rerank.py prepare --case dev`, followed by `stack_blend.py scores --case dev`) was started before this plan was written. It uses only the frozen, already-reviewed harness, writes case scratch on tmpfs, rewrites `dse_results/outputs/dev_t{3,6}_bag3_hits.npy` and `baseline_dev.json` byte-identically, and writes status files in `dse_results/` and `dse_results/stack/`; no new code ran. T2 reruns `stack_blend.py scores --case dev` itself, which skips existing scores.

## Goal
The user gets either a validated submission CSV whose blend with listwise MLP members beat the fixed MLP10 blend on dev and on the holdout case, or a recorded stop with the numbers that failed.

## Acceptance criteria
- [x] A1 `dse_results/list/dev.json` reports dev hits for the fixed blend, `C_new` and `C_mix` (defined in Contracts), the chosen candidate, its delta with block-bootstrap interval, and the gate decision.
- [x] A2 `dse_results/list/holdout.json` reports the chosen candidate against the fixed blend on the holdout case with the interval and gate decision when gate 1 passed, or `not_run` when it failed.
- [x] A3 Both gates pass → `runs/dse_rerank/list_main.csv` passes the validator and `runs/dse_rerank/list_export.json` records its SHA256 and mean overlap with the current best file; otherwise no CSV.
- [x] A4 Existing records stay unchanged: every file listed in `dse_results/stack/before.sha256` still matches.
- [x] A5 README, `docs/GPU_VERIFICATION.md` and `refine-logs/EXPERIMENT_TRACKER_T6.md` record the outcome.

## Won't
- Qwen, new features, new candidates, or changes to T6 XGBoost/CatBoost and the ten pointwise MLPs.
- Tuning λ or architecture on dev beyond the two pre-registered candidates.
- Uploading, git commit or push.

## References
`docs/refs/` does not exist and no Context7 tool is available.

| Topic | Source (`docs/refs/…` or Context7 ID + query) | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| PyTorch `logsumexp`, `binary_cross_entropy_with_logits`, `OneCycleLR` | https://pytorch.org/docs/stable/ | 2.x | 2.14.1+cu130 | T1 |
| Existing harness (`Sampled`, `fit_mlp`, `Scorer`, `block_interval`, `stack_blend.scores`) | `scripts/dse_rerank.py`, `scripts/cf_cases.py`, `scripts/stack_blend.py` | repo | repo | T1 |

Version mismatches: none.

Proposed `docs/refs/manifest.json` additions: none.

## Contracts
- Listwise members: the same ten configs as `dse_results/configs/candidate.json` (architecture, dropout, epochs, learning rate, weight decay, seed, negative rate 0.2, quantile normal-score inputs), trained by `scripts/list_mlp.py` on the same sampled rows (`dse_rerank.Sampled`), saved as `runs/dse_scores/list_<name>.npy` in the case.
- Loss per step over a batch of 128 users (one user = one world's user; groups are contiguous because sampled rows keep frame order): mean weighted BCE as in `fit_mlp` plus λ = 1 × the mean over users with ≥ 1 positive of `−mean_{p∈P}(z_p − logsumexp_j(z_j + log w_j))`, where `w` is the row weight (1 for positives, 1/0.2 for kept negatives), which corrects the denominator for negative sampling. Output for blending: `sigmoid(z)`, the same scale as the pointwise MLPs. Epoch count unchanged; the OneCycle schedule spans the user-batch steps.
- Groups of scores: `xgb` = mean of the three T6 seeds, `cat`, `mlp_old` = mean of the ten pointwise MLPs, `mlp_list` = mean of the ten listwise MLPs.
- Fixed blend: `.25·xgb + .25·cat + .5·mlp_old`. `C_new`: `.25·xgb + .25·cat + .5·mlp_list`. `C_mix`: `.25·xgb + .25·cat + .25·mlp_old + .25·mlp_list`. All with item calibration γ = 0.15.
- Gate 1: the candidate with more dev hits (tie: `C_mix`) passes when its delta over the fixed blend is ≥ +62 hits. Gate 2: the same candidate on the holdout case passes when the `Scorer.interval` lower bound (seed 20261118) is > 0. Export on the final case writes `runs/dse_rerank/list_main.csv`; it is refused (non-zero exit, nothing written) unless both gates are true, if the file exists, or if the validator fails.
- Diagnostics in `dev.json`: mean and mean within-user standard deviation of `mlp_old` and `mlp_list`, so a gate failure can be traced to scale or to ranking.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | — | authorization: local offline script; persistence: the JSON is the artifact |
| A2 | AT-02 | — | authorization: local offline script; persistence: the JSON is the artifact |
| A3 | AT-03 | AT-04 | authorization: no upload; persistence: file and receipt checked |
| A4 | AT-05 | — | authorization, failure: read-only comparison |
| A5 | AT-06 | — | authorization, persistence, failure: documents |

### AT-01 — dev candidates and gate 1
- Requirement: A1
- Preconditions / data: dev case prepared; ten pointwise MLP scores present; `list_mlp.py fit --case dev` done
- Actions: `list_mlp.py dev`
- Expected outcome: exit 0; `dse_results/list/dev.json` has `fixed_hits`, `c_new_hits`, `c_mix_hits`, `chosen`, `delta_hits`, `interval`, `gate1` (true when delta ≥ 62); `fixed_hits` within ±60 of 10,342
- Verification: `python -c` reading the JSON
- Owners: implementer main; executor main
- Evidence required: printed numbers

### AT-02 — holdout and gate 2
- Requirement: A2
- Preconditions / data: AT-01 done; with `gate1` true, holdout prepared and both MLP sets fitted there
- Actions: `list_mlp.py apply --case holdout`
- Expected outcome: `dse_results/list/holdout.json` has `fixed_hits` (within ±60 of the stored holdout 10,291), `candidate_hits`, `delta_hits`, `interval`, `gate2`; with `gate1` false it says `not_run`
- Verification: `python -c` reading the JSON
- Owners: implementer main; executor main
- Evidence required: printed numbers

### AT-03 — submission file
- Requirement: A3
- Preconditions / data: AT-02 done; with both gates true, final prepared and both MLP sets fitted there
- Actions: `list_mlp.py export`; with both gates true also `python -m src.validate_submission runs/dse_rerank/list_main.csv` and `sha256sum`
- Expected outcome: with both gates true, validator `OK`, receipt SHA256 equals `sha256sum`, overlap recorded; with a false gate, `list_mlp.py export` exits non-zero and writes nothing
- Verification: the three commands
- Owners: implementer main; executor main
- Evidence required: validator output, SHA256, overlap

### AT-04 — no file on a failed gate
- Requirement: A3
- Preconditions / data: the run's final state, whatever the gates
- Actions: `ls runs/dse_rerank`; read `dev.json` and `holdout.json`
- Expected outcome: `list_main.csv` and `list_export.json` exist if and only if `gate1` and `gate2` are both true; on a false gate, its JSON names the gate and its numbers
- Verification: listing and JSON
- Owners: implementer main; executor main
- Evidence required: listing and gate fields

### AT-05 — earlier records untouched
- Requirement: A4
- Preconditions / data: `dse_results/stack/before.sha256`
- Actions: `sha256sum -c dse_results/stack/before.sha256 --quiet`
- Expected outcome: no failures
- Verification: the command
- Owners: implementer main; executor main
- Evidence required: command result

### AT-06 — records updated
- Requirement: A5
- Preconditions / data: final JSON outputs
- Actions: read the three documents
- Expected outcome: each states the dev delta and the holdout result (or `not_run`) and the CSV status, matching the JSON
- Verification: script comparison of the dev delta against `dev.json`
- Owners: implementer main; executor main
- Evidence required: matched values

### Execution record
Candidate: cand-list-20261120

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | dev.json: fixed 10342 (stored 10342), c_new 10355, c_mix 10338, chosen c_new, delta +13, interval [−0.000251, +0.000461], gate1 false | — |
| AT-02 | PASS | holdout.json status not_run, reason gate1 failed on dev | — |
| AT-03 | PASS | false gate: export exited 1 with 'export requires both gates'; no file written under runs/dse_rerank | — |
| AT-04 | PASS | ls runs/dse_rerank: public_score.json, t6_near6_mlp10_export.json, t6_near6_mlp10_main.csv only; gate1 false with numbers in dev.json | — |
| AT-05 | PASS | sha256sum -c dse_results/stack/before.sha256 --quiet → 194 files OK | — |
| AT-06 | PASS | README line 8, GPU_VERIFICATION section and tracker R618 state +13 (dev.json delta 13) and that no submission file exists | — |

## Tasks
### Phase 1: harness
- [x] T1 `scripts/list_mlp.py` (fit, dev, apply, export, driver), `dse_results/run_list.sh`, synthetic loss check
  - files: `scripts/list_mlp.py`, `dse_results/run_list.sh`
  - scenarios: AT-01, AT-02, AT-03
  - refs: PyTorch, Existing harness
  - check: `ruff check scripts/list_mlp.py`; a synthetic batch where raising a positive's logit lowers the listwise loss
  - evidence: ruff clean; synthetic list_loss: raising a positive logit by 2 lowers loss 1.5492 → 1.0415, a padded logit +100 leaves it unchanged, no positives gives 0, gradients finite

### Phase 2: runs
- [x] T2 Fit ten listwise MLPs on dev; evaluate candidates; gate 1; release dev
  - files: `dse_results/list/`
  - scenarios: AT-01, AT-05
  - check: AT-01
  - evidence: run_list.sh: scores skipped (present), 10 listwise fits 31-48 s each, dev.json fixed 10342, c_new 10355 (+13, [−0.000251, +0.000461]), c_mix 10338, gate1 false; dev released
- [x] T3 Always run `list_mlp.py apply --case holdout`; with gate 1 true, holdout prepare, both MLP sets, apply, release
  - files: `dse_results/list/`
  - scenarios: AT-02, AT-04
  - check: AT-02
  - evidence: list_mlp.py apply --case holdout → holdout.json not_run (gate1 failed)
- [x] T4 Always run `list_mlp.py export`: it refuses on a false gate; with both gates true it follows a final prepare and both MLP sets, then releases final
  - files: `runs/dse_rerank/list_main.csv`, `runs/dse_rerank/list_export.json`
  - scenarios: AT-03, AT-04
  - check: AT-03
  - evidence: list_mlp.py export → ValueError 'export requires both gates', exit 1; runs/dse_rerank has no list_* file

### Phase 3: records
- [x] T5 README, verification doc, tracker
  - files: `README.md`, `docs/GPU_VERIFICATION.md`, `refine-logs/EXPERIMENT_TRACKER_T6.md`
  - scenarios: AT-05, AT-06
  - check: AT-05, AT-06
  - evidence: README line 8, docs/GPU_VERIFICATION.md section 순위 손실 MLP 구성원, tracker R618

## Verification
- Build / lint / typecheck: `ruff check scripts/list_mlp.py`
- Tests: the synthetic loss check in T1
- Smoke: AT-01 end to end

Results (filled during run):
- `ruff check scripts/list_mlp.py` → All checks passed; synthetic `list_loss` check passed
- `dse_results/run_list.sh` → exit 0; 10 listwise fits (31-48 s each), dev fixed 10,342, `C_new` 10,355 (+13), `C_mix` 10,338, gate 1 false, holdout `not_run`, export refused

## Risks and open questions
- Cost: listwise batches gather padded user lists, so each member may take 1-3 min instead of 45 s; ten members ≈ 10-30 min per case. Holdout and final each need a 45-min frame rebuild plus both MLP sets. — recommended: stop at the first failed gate.
- Choosing between `C_new` and `C_mix` on dev adds selection; the fixed blend was itself the best of 17 on dev. — recommended: holdout decides.
- The holdout case was used once, to confirm the fixed MLP10 blend; the stacker plan never touched it (`not_run`). This would be its second use. — recommended: accept; candidates are chosen on dev only.
- `C_mix` averages 20 MLPs against the fixed blend's 10; in the DSE, more pointwise members alone raised dev hits (+56 with 5, +64 with 9, +67 with 10). — recommended: the records do not credit a `C_mix` gain to the listwise loss alone.

## Plan review
- Round 1 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: c71b88c02697 — verdict: REVISE
  - F1 [B2] AT-03 and AT-04 each covered only one gate outcome, so the plan could not reach done on either path — status: fixed (both scenarios state both outcomes; export refuses unless both gates are true; T4 always runs export)
  - Non-blocking notes adopted: scale diagnostics in `dev.json`; `C_mix` member-count caveat in Risks; D2 states the sampled list; line 24 lists every rewrite and T2 reruns scores itself; AT-02 holdout sanity band ±60 of 10,291
- Round 2 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 668d5b908a3b — verdict: PASS
  - Non-blocking notes, handled without changing the reviewed text: `run_list.sh` runs `stack_blend.py scores --case dev` first in T2; AT-03's "writes nothing" is read as "no file under `runs/dse_rerank/`" (the driver still logs a failed status in `dse_results/list/`)

## Changes
None yet.
