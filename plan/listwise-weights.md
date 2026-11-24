---
title: Measure why listwise MLPs gain alone but not in the blend, and re-weight
slug: listwise-weights
status: done
created: 2026-11-20
tier: base
review: passed
---

# Measure why listwise MLPs gain alone but not in the blend, and re-weight

## Request
> 측정 해봐

Reply to the agent's report after `plan/listwise-mlp.md`: listwise MLPs beat the pointwise MLPs alone by 80 dev hits but added +13 in the blend; the agent named two unmeasured causes (information overlap with XGBoost/CatBoost, or a 1.6× wider score spread shifting the effective 25/25/50 weights), said "원인은 확인하지 않았습니다", and asked whether to re-fit the blend weights with a holdout check and a submission file on success.

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | Measure both causes on dev, and re-fit the (XGBoost, CatBoost, listwise MLP) weights. | 2026-11-20, user "측정 해봐" |
| D2 | Same gates as before: dev ≥ +62 hits over the fixed blend, then holdout lower bound > 0 (seed 20261118); both pass → validated submission CSV, upload by the user. | earlier proposals and `AGENTS.md` |

The dev frame rebuild and both MLP score sets (`dse_rerank.py prepare --case dev`, `stack_blend.py scores --case dev`, `list_mlp.py fit --case dev`) were started before this plan was written, with the already-reviewed harness only; they write case scratch and the byte-identical baseline files listed in `plan/listwise-mlp.md`.

## Goal
The user learns, with numbers, whether the listwise MLPs' alone-gain is lost to overlap or to weighting, and gets a validated submission CSV if re-weighting passes both gates.

## Acceptance criteria
- [x] A1 `dse_results/list_weights/dev.json` reports on dev: alone hits of xgb, cat, mlp_old, mlp_list; mean top-20 overlap per user of mlp_old and mlp_list with xgb and with cat; hits added over the (xgb, cat) 50/50 blend's top-20 by each MLP group's top-20; `c_new_hits` (listwise blend at the old weights); the pre-registered scale point; both full grids with their best weights and hits; the chosen weights, delta over the fixed blend with interval, gate 1; and `cause` by the rule in Contracts.
- [x] A2 `dse_results/list_weights/holdout.json` holds the gate-2 result for the chosen weights, or `not_run` when gate 1 failed.
- [x] A3 `runs/dse_rerank/listw_main.csv` and `runs/dse_rerank/listw_export.json` exist if and only if both gates pass; the CSV passes the validator; on a false gate `export` exits non-zero and writes no file under `runs/dse_rerank/`.
- [x] A4 Every file in `dse_results/stack/before.sha256` still matches.
- [x] A5 README, `docs/GPU_VERIFICATION.md` and `refine-logs/EXPERIMENT_TRACKER_T6.md` record the `cause` value with its numbers and the gate outcome.

## Won't
- New features, candidates, models or MLP training changes (the listwise members are reused as trained by `list_mlp.py`).
- Any search beyond the two pre-registered grids.
- Uploading, git commit or push.

## References
`docs/refs/` does not exist and no Context7 tool is available.

| Topic | Source (`docs/refs/…` or Context7 ID + query) | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| Existing harness (`Scorer`, `parts_of`, `block_interval`, `list_mlp.fit`) | `scripts/dse_rerank.py`, `scripts/list_mlp.py`, `scripts/cf_cases.py` | repo | repo | T1 |

Version mismatches: none.

Proposed `docs/refs/manifest.json` additions: none.

## Contracts
- Parts per case: `list_mlp.parts_of` (rows xgb, cat, mlp_old, mlp_list). Fixed blend: (.25, .25, .5) on (xgb, cat, mlp_old), γ = 0.15.
- Grids: weights on the 3-simplex in steps of 0.05 (231 points, ascending by first then second weight) for (xgb, cat, mlp_old) and for (xgb, cat, mlp_list), each point ranked with γ = 0.15. The mlp_old grid is diagnostic only. The chosen weights are the mlp_list grid point with the most dev hits (ties: the earliest point).
- Overlap: mean over users of |top20(a) ∩ top20(b)| with each group ranked alone, γ = 0.15. Added hits: true items in top20(group) and not in top20(.5·xgb + .5·cat), summed over users; alone and added hits use γ = 0.15.
- `c_new_hits`: (.25, .25, .5) on (xgb, cat, mlp_list). Scale point (no search): (.25, .25, .5·r) on (xgb, cat, mlp_list), r = mean within-user std of mlp_old ÷ that of mlp_list in this run.
- Cause rule: `rw_list = grid_list best − c_new_hits`; `rw_old = grid_old best − fixed_hits` (the selection-noise reference); `info = added(mlp_list) − added(mlp_old)`. `cause = "weighting"` if `rw_list − rw_old ≥ 62`; otherwise `"overlap"` if `info < 62`; otherwise `"unresolved"`. `dev.json` also records `chosen_minus_grid_old_best`; a gain is credited to the listwise loss only if that value is > 0.
- Gate 1: chosen − fixed ≥ +62 dev hits. Gate 2: the chosen weights on the holdout case, `Scorer.interval` lower bound > 0 (seed 20261118); holdout fixed-blend hits within ±60 of 10,291 as a sanity band. Export: final case, the chosen weights, refused unless both gates are true, if the file exists, or if the validator fails.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | — | authorization: local offline script; persistence: the JSON is the artifact |
| A2 | AT-02 | — | authorization: local offline script; persistence: the JSON is the artifact |
| A3 | AT-03 | AT-04 | authorization: no upload; persistence: file and receipt checked |
| A4 | AT-05 | — | authorization, failure: read-only comparison |
| A5 | AT-06 | — | authorization, persistence, failure: documents |

### AT-01 — dev measurements and gate 1
- Requirement: A1
- Preconditions / data: dev prepared; `mlp_*` and `list_mlp_*` scores present in the dev case
- Actions: `list_weights.py dev`
- Expected outcome: exit 0; `dev.json` has `alone_hits` (4 groups), `overlap` (4 pairs), `added_over_xgb_cat` (2 groups), `c_new_hits`, `scale_point` (r and hits), `grid_old` and `grid_list` (all 231 hits, best weights, best hits), `fixed_hits` within ±60 of 10,342, `chosen`, `chosen_minus_grid_old_best`, `delta_hits`, `interval`, `gate1`, `cause` in {weighting, overlap, unresolved} matching the rule
- Verification: `python -c` reading the JSON
- Owners: implementer main; executor main
- Evidence required: printed numbers

### AT-02 — holdout and gate 2
- Requirement: A2
- Preconditions / data: AT-01 done; with gate 1 true, holdout prepared and both MLP sets present
- Actions: `list_weights.py apply --case holdout`
- Expected outcome: `holdout.json` has `fixed_hits` (±60 of 10,291), `candidate_hits`, `delta_hits`, `interval`, `gate2`; with gate 1 false, `not_run`
- Verification: `python -c` reading the JSON
- Owners: implementer main; executor main
- Evidence required: printed numbers

### AT-03 — export behavior
- Requirement: A3
- Preconditions / data: AT-02 done; with both gates true, final prepared and both MLP sets present
- Actions: `list_weights.py export`; with both gates true also the validator and `sha256sum`
- Expected outcome: both gates true → validator `OK`, receipt SHA256 equals `sha256sum`, overlap with the current best recorded; a false gate → exit non-zero, no file under `runs/dse_rerank/`
- Verification: the commands
- Owners: implementer main; executor main
- Evidence required: outputs

### AT-04 — file exists iff both gates pass
- Requirement: A3
- Preconditions / data: final state of the run
- Actions: `ls runs/dse_rerank`; read the gate JSONs
- Expected outcome: `listw_main.csv` and `listw_export.json` exist if and only if `gate1` and `gate2` are true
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
- Preconditions / data: final JSONs
- Actions: read the three documents
- Expected outcome: each states `cause` and the numbers behind it (`rw_list`, `rw_old`, `info`), the best list weights and the gate outcome, matching `dev.json`
- Verification: script comparison of `cause` and the chosen delta against `dev.json`
- Owners: implementer main; executor main
- Evidence required: matched values

### Execution record
Candidate: cand-listw-20261120

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | dev.json has alone_hits, overlap, added_over_xgb_cat, c_new_hits 10355, scale_point (r 0.611, 10354), both grids with 231 hits, fixed 10342, chosen, chosen_minus_grid_old_best 21, delta 31, interval, gate1 false, cause overlap matching rule (18−10<62, 35<62) | — |
| AT-02 | PASS | holdout.json status not_run | — |
| AT-03 | PASS | false gate: export exit 1, no file under runs/dse_rerank | — |
| AT-04 | PASS | runs/dse_rerank holds only public_score.json and t6_near6_mlp10_*; gate1 false | — |
| AT-05 | PASS | sha256sum -c dse_results/stack/before.sha256 --quiet → 194 OK | — |
| AT-06 | PASS | README line 9, GPU_VERIFICATION and tracker R619 state cause overlap with rw_list 18, rw_old 10, info 35 and +31; script check matched dev.json | — |

## Tasks
### Phase 1: harness
- [x] T1 `scripts/list_weights.py` (dev, apply, export, driver) and `dse_results/run_list_weights.sh`
  - files: `scripts/list_weights.py`, `dse_results/run_list_weights.sh`
  - scenarios: AT-01, AT-02, AT-03
  - refs: Existing harness
  - check: `ruff check scripts/list_weights.py`; `--help` from the execution cwd
  - evidence: ruff clean; --help from execution cwd; GRID 231 points summing to 1 and containing (.25,.25,.5); listed_in row-wise check correct

### Phase 2: runs
- [x] T2 Dev measurements and gate 1 (after the running dev rebuild and score fits); release dev
  - files: `dse_results/list_weights/`
  - scenarios: AT-01, AT-05
  - check: AT-01
  - evidence: run_list_weights.sh: scores skipped (present), dev.json fixed 10342, c_new 10355, chosen (0.05,0.3,0.65) 10373 (+31, [−0.000194, +0.000705]), cause overlap (rw_list 18, rw_old 10, info 35), gate1 false; dev released
- [x] T3 Always run `apply --case holdout`; with gate 1 true, holdout prepare, `stack_blend.py scores`, `list_mlp.py fit`, apply, release
  - files: `dse_results/list_weights/`
  - scenarios: AT-02, AT-04
  - check: AT-02
  - evidence: apply --case holdout → holdout.json not_run
- [x] T4 Always run `export`; with both gates true, final prepare, both score sets, export, release
  - files: `runs/dse_rerank/listw_main.csv`, `runs/dse_rerank/listw_export.json`
  - scenarios: AT-03, AT-04
  - check: AT-03
  - evidence: export → ValueError 'export requires both gates', exit 1; no listw_* file in runs/dse_rerank

### Phase 3: records
- [x] T5 README, verification doc, tracker
  - files: `README.md`, `docs/GPU_VERIFICATION.md`, `refine-logs/EXPERIMENT_TRACKER_T6.md`
  - scenarios: AT-05, AT-06
  - check: AT-05, AT-06
  - evidence: README line 9, GPU_VERIFICATION section 결합 이득 원인과 가중치 재조정, tracker R619

## Verification
- Build / lint / typecheck: `ruff check scripts/list_weights.py`
- Tests: none; the gates are the measurement
- Smoke: AT-01

Results (filled during run):
- `ruff check scripts/list_weights.py` → All checks passed
- `dse_results/run_list_weights.sh` → exit 0 in 1,385 s; cause `overlap`; best list weights (0.05, 0.3, 0.65) +31, gate 1 false, holdout `not_run`, export refused

## Risks and open questions
- Selection: the best of 231 dev grid points beats the fixed blend by chance alone; the +62 gate and the holdout check are the protection. — recommended: holdout decides; report the mlp_old grid's best gain as the noise reference.
- Cost: dev rebuild ~1 h is already running; the two grids take ~23 min (462 hits calls at ~2.9 s); holdout and final add ~1 h each when gates pass. — recommended: stop at the first failed gate.
- Dev and holdout truth pairs overlap by 20.3% (`docs/GPU_VERIFICATION.md`), so a little of the dev selection carries into gate 2. — recommended: accept and state it with the result.
- The holdout would be on its second use. — recommended: accept; weights are chosen on dev only.

## Plan review
- Round 1 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: f0da80716d15 — verdict: REVISE
  - F1 [B2] no rule turned the measurements into a named cause, and the listwise blend at the old weights was not re-measured — status: fixed (cause rule and `c_new_hits` in Contracts; AT-01 and AT-06 check `cause`)
  - Non-blocking notes adopted: `chosen_minus_grid_old_best` recorded and gain credit rule; 20.3% dev/holdout truth overlap in Risks; pre-registered scale point; full grids stored; γ stated for alone/added hits; grid time in Risks; runner starts with both score commands (skip existing)
- Round 2 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: cc962c6bc931 — verdict: PASS
  - Non-blocking notes, already true in the implementation: `run_list_weights.sh` starts with `stack_blend.py scores` and `list_mlp.py fit` (both skip existing); `dev.json` stores `rw_list`, `rw_old` and `info` under `cause_inputs`; the scale point uses γ = 0.15

## Changes
None yet.
