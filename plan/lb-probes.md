---
title: Public leaderboard probes around the cmix blend
slug: lb-probes
status: done
created: 2026-11-21
tier: base
review: passed
---

# Public leaderboard probes around the cmix blend

## Request
> 메모리에 기억하고, 다음 후보 생성해줘. 0.09는 넘고 0.1도 도전해보고 싶음

The user attached the Public scores of the five near-miss files: `near_list_cmix` 0.08951, `near_list_cnew` 0.08949, `near_listw_balanced` 0.08942, `near_stack_v1` 0.08941, `near_listw_best` 0.08935 (previous best 0.089441).

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | Record the scores in memory and records. | 2026-11-21, user message; done in `AGENTS.md`, README, `runs/dse_rerank/public_scores_20261121.json` before this plan |
| D2 | Produce the next submission candidates now, for the next five daily slots. | 2026-11-21, user message |
| D3 | The leaderboard is computed on the full test data (`handoff/README.md`), so Public is the final metric; dev differences of tens of hits did not predict Public order (the dev-best grid point scored worst). The probes are judged on Public. Dev numbers are still measured, after the export, and reported with the files as `AGENTS.md` requires; they do not gate the export. | agent decision from the recorded evidence, within `AGENTS.md` rules |
| D4 | Files are produced without a dev gate (user near-miss rule in `AGENTS.md` and D2); upload stays with the user. | 2026-11-21, user messages |

The larger work toward 0.09-0.1 (candidate recall for rare items, where 76% of dev true items are lost) is a separate plan; a read-only scout is mapping it. The final-case rebuild with the existing twenty MLP score sets was started before this plan with the reviewed harness.

## Goal
The user gets five validated Public probes that each move one setting of the current best blend (member count, MLP share up/down, calibration up/down), so tomorrow's scores show which direction to climb.

## Acceptance criteria
- [x] A1 Ten new MLP configs exist (`mlp_s5`-`mlp_s9`: the `mlp_a` architecture with seeds 5-9; `mlp_wd_s5`-`mlp_wd_s9`: the `mlp_w1024_d25` architecture with seeds 5-9), and the final case holds their pointwise and listwise scores.
- [x] A2 `runs/dse_rerank/lb_<name>_main.csv` exists for P1-P5 (Contracts), each passing `python -m src.validate_submission`, with `runs/dse_rerank/lb_<name>_export.json` recording SHA256, the blend, the member names of each MLP group, γ, the probed setting, the dev pointer `dse_results/lb/dev.json`, and mean overlap with `near_list_cmix_main.csv`; `dse_results/lb/base_check.json` records whether the recomputed base cmix CSV has the same SHA256 as `near_list_cmix_main.csv`.
- [x] A3 A second export run refuses to replace any existing file; every file in `dse_results/stack/before.sha256` and the five `near_*_main.csv` keep their SHA256.
- [x] A4 `docs/GPU_VERIFICATION.md` and `refine-logs/EXPERIMENT_TRACKER_T6.md` list the five probes with their dev numbers.
- [x] A5 `dse_results/lb/dev.json` reports, on a dev case rebuilt after the export with all forty MLP score sets, the hits of the fixed blend, base cmix and P1-P5, with each probe's delta to base cmix and to the fixed blend.

## Won't
- New features, new candidates, or Qwen. The 0.09-0.1 push through candidate recall is a separate decision (scout findings reported to the user).
- Re-recording the Public scores (D1 is done).
- Changing T6 XGBoost/CatBoost or the existing twenty MLPs.
- Uploading, git commit or push.

## References
`docs/refs/` does not exist and no Context7 tool is available.

| Topic | Source (`docs/refs/…` or Context7 ID + query) | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| Existing harness (`fit_mlp`, `fit_list_mlp`, `Scorer.top`, `frame`, validator, `Journal`) | `scripts/dse_rerank.py`, `scripts/list_mlp.py`, `scripts/near_export.py`, `src/validate_submission.py` | repo | repo | T1 |

Version mismatches: none.

Proposed `docs/refs/manifest.json` additions: none.

## Contracts
- Groups on the final case: `xgb` = mean of the three T6 seeds; `cat`; `old10` / `list10` = means of the existing ten pointwise / listwise MLPs; `old20` / `list20` = means over those ten plus the ten new seeds. Base = cmix: (.25, .25, .25, .25) on (xgb, cat, old10, list10), γ = 0.15. The fixed blend for dev reference is `list_mlp.FIXED`, (.25, .25, .5, 0) on the same groups, γ = 0.15.
- Probes, one setting moved each:
  - P1 `cmix20x2`: (.25, .25, .25, .25) on (xgb, cat, old20, list20), γ 0.15 (member count).
  - P2 `cmix_mlp60`: (.20, .20, .30, .30) on (xgb, cat, old10, list10), γ 0.15 (MLP share up).
  - P3 `cmix_mlp40`: (.30, .30, .20, .20) on (xgb, cat, old10, list10), γ 0.15 (MLP share down).
  - P4 `cmix_g20`: base weights, γ 0.20 (calibration up).
  - P5 `cmix_g10`: base weights, γ 0.10 (calibration down).
- CSV rows come from `Scorer.top(raw, γ)` over `load_test_users()`, written as `Scorer.csv` writes them; export refuses to replace an existing file and deletes a file that fails the validator.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | — | authorization: local offline script; failure: a missing score file raises in the export, which AT-02 would show as a non-zero exit |
| A2 | AT-02 | — | authorization: no upload; persistence: files and receipts re-read |
| A3 | AT-03 | — | authorization: read-only comparison; failure: the refusal is the check |
| A4 | AT-04 | — | authorization, persistence, failure: documents |
| A5 | AT-05 | — | authorization: local offline script; persistence: the JSON is the artifact |

### AT-01 — new members
- Requirement: A1
- Preconditions / data: final case prepared with the existing twenty score sets
- Actions: `lb_probe.py scores`
- Expected outcome: exit 0; `dse_results/configs/` has the ten new configs with the stated architectures and seeds; the final case's `runs/dse_scores/` has `mlp_s5..9`, `mlp_wd_s5..9`, `list_mlp_s5..9`, `list_mlp_wd_s5..9` (20 files)
- Verification: `ls` and a `python -c` read of the configs
- Owners: implementer main; executor main
- Evidence required: file listing and config fields

### AT-02 — five probe files
- Requirement: A2
- Preconditions / data: AT-01 done
- Actions: `lb_probe.py export`; validator and `sha256sum` on each file
- Expected outcome: five CSVs with validator `OK`; receipt SHA256 equals `sha256sum`; receipts show blend, member names of each MLP group, γ, probed setting, dev pointer `dse_results/lb/dev.json`, overlap with cmix; `dse_results/lb/base_check.json` holds both SHA256 values and the match flag
- Verification: commands and a `python -c` read of the receipts
- Owners: implementer main; executor main
- Evidence required: validator lines, SHA256 values, receipt fields

### AT-03 — no overwrite, earlier files intact
- Requirement: A3
- Preconditions / data: AT-02 done, before `release final`
- Actions: run `lb_probe.py export` again; `sha256sum -c dse_results/stack/before.sha256 --quiet`; compare the five `near_*_main.csv` and the five `lb_*_main.csv` hashes with their receipts
- Expected outcome: the second export exits non-zero with `refusing to replace`; all hashes match
- Verification: exit code, message, hash checks
- Owners: implementer main; executor main
- Evidence required: outputs

### AT-04 — records
- Requirement: A4
- Preconditions / data: AT-02 receipts and AT-05 output
- Actions: read the new sections
- Expected outcome: both documents list P1-P5 with SHA256 prefix, blend, γ, probed setting and dev numbers from `dse_results/lb/dev.json`
- Verification: script comparison of the SHA256 prefixes
- Owners: implementer main; executor main
- Evidence required: matched values

### AT-05 — dev numbers
- Requirement: A5
- Preconditions / data: dev case rebuilt after the export; forty MLP score sets fitted there
- Actions: `lb_probe.py dev`
- Expected outcome: exit 0; `dse_results/lb/dev.json` has `fixed_hits` within ±60 of 10,342, `cmix_hits`, and for each of P1-P5 its hits, `minus_cmix` and `minus_fixed`
- Verification: `python -c` reading the JSON
- Owners: implementer main; executor main
- Evidence required: printed numbers

### Execution record
Candidate: cand-lb-20261121

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | ten configs with stated architectures/seeds; 20 new score files (mlp_s5-9, mlp_wd_s5-9, list_ variants) fitted on final | — |
| AT-02 | PASS | five lb_*_main.csv validator OK; receipts SHA = sha256sum; receipts carry blend, member names, gamma, setting, dev pointer, overlap; base_check.json identical true (8e7a4651… both) | — |
| AT-03 | PASS | second export refused with 'refusing to replace'; before.sha256 194 OK and ten near/lb receipts match (rerun from repo root after runner path bug, see Changes) | — |
| AT-04 | PASS | both documents contain all five lb SHA256 prefixes and cmix dev 10,338 with per-probe deltas from dev.json | — |
| AT-05 | PASS | dev.json fixed 10342 (=stored), cmix 10338, P1 10336 (−2), P2 10346 (+8), P3 10338 (0), P4 10329 (−9), P5 10349 (+11); before.sha256 OK after T3 | — |

## Tasks
### Phase 1: harness
- [x] T1 Ten new MLP configs and `scripts/lb_probe.py` (scores and dev on `--case final|dev`, export, driver); `dse_results/run_lb.sh`
  - files: `dse_results/configs/mlp_s5.json`, `dse_results/configs/mlp_s6.json`, `dse_results/configs/mlp_s7.json`, `dse_results/configs/mlp_s8.json`, `dse_results/configs/mlp_s9.json`, `dse_results/configs/mlp_wd_s5.json`, `dse_results/configs/mlp_wd_s6.json`, `dse_results/configs/mlp_wd_s7.json`, `dse_results/configs/mlp_wd_s8.json`, `dse_results/configs/mlp_wd_s9.json`, `scripts/lb_probe.py`, `dse_results/run_lb.sh`
  - scenarios: AT-01, AT-02, AT-03, AT-05
  - refs: Existing harness
  - check: `ruff check scripts/lb_probe.py`; `--help` from the execution cwd
  - evidence: ten configs mlp_s5-9 (512 default) and mlp_wd_s5-9 ([1024,512,256], d .25) written; lb_probe.py ruff clean, --help lists scores/export/dev with --case; run_lb.sh parses

### Phase 2: runs
- [x] T2 Run `stack_blend.py scores` and `list_mlp.py fit` (skip existing), fit the new members on the final case, export P1-P5 with the base check, no-overwrite and hash checks (including `lb_*` against their receipts), release final
  - files: `runs/dse_rerank/lb_*`, `dse_results/lb/`
  - scenarios: AT-01, AT-02, AT-03
  - check: AT-01, AT-02, AT-03
  - evidence: 20 new MLP score sets fitted on final; five lb_*_main.csv exported, validator OK; base_check identical (recomputed cmix SHA 8e7a4651… = best file); second export refused; before.sha256 194 OK and ten near/lb receipts match (rerun from repo root, see Changes)
- [x] T3 Rebuild dev, fit all forty MLP score sets there (`stack_blend.py scores`, `list_mlp.py fit`, `lb_probe.py scores --case dev`), measure dev numbers, re-run the `before.sha256` check, release dev
  - files: `dse_results/lb/`
  - scenarios: AT-05
  - check: AT-05
  - evidence: dev rebuilt, 40 MLP score sets, lb_probe.py dev → fixed 10342, cmix 10338, P1 −2, P2 +8, P3 0, P4 −9, P5 +11 vs cmix; before.sha256 OK after T3; dev released

### Phase 3: records
- [x] T4 Verification doc and tracker
  - files: `docs/GPU_VERIFICATION.md`, `refine-logs/EXPERIMENT_TRACKER_T6.md`
  - scenarios: AT-04
  - check: AT-04
  - evidence: GPU_VERIFICATION section cmix 주변 Public 탐색 파일 and tracker R621 list five SHA prefixes, settings and dev deltas

## Verification
- Build / lint / typecheck: `ruff check scripts/lb_probe.py`
- Tests: none; validator and hashes are the checks
- Smoke: AT-02

Results (filled during run):
- `ruff check scripts/lb_probe.py` → All checks passed
- `run_lb.sh` export phase → five `lb_*` files validator OK, base check identical, second export refused (runner then stopped on the relative-path hash check; rerun from repo root passed, see Changes)
- Dev step → fixed 10,342, cmix 10,338, probes −2/+8/0/−9/+11; `before.sha256` OK; dev released

## Risks and open questions
- The probes move settings that changed Public by ±0.0001 so far; none is expected to reach 0.09 alone. — recommended: use them to pick a direction while the candidate-recall plan is prepared.
- New seeds retrained on the final case are not byte-reproducible. — recommended: accept, as for every earlier export.
- Cost: final rebuild running (~1 h); twenty new fits ~15 min; export ~5 min; T3 dev rebuild ~45 min plus forty fits ~25 min.

## Plan review
- Round 1 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 4e5a57bdcfae — verdict: REVISE
  - F1 [B3] dropping dev numbers conflicted with `AGENTS.md` (files are reported with dev numbers) — status: fixed (dev measured after the export in T3 and reported; A5/AT-05 added; export stays ungated)
  - Non-blocking notes adopted: base cmix recomputed and its SHA256 compared with the best file; runner starts with both score commands; receipts name each group's members; P3 groups stated; T2 files and AT-03 cover `dse_results/lb/` and `lb_*` receipts; A1 not-applicable reason fixed; Won't lines for D1 and the 0.09-0.1 deferral
- Round 2 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: cbdfa00a25d1 — verdict: REVISE
  - F2 [B3] AT-02 still expected `dev: not measured` and skipped member names and the base check — status: fixed (AT-02 matches A2)
  - F3 [B1] no task built the `dev` command or ran `scores` on dev — status: fixed (T1 builds `scores`/`dev` for both cases and lists AT-05; T3 names the dev score steps)
  - Non-blocking notes adopted: `before.sha256` re-checked after T3; fixed blend named in Contracts; T3 cost added; AT-04 precondition lists AT-05
- Round 3 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 147bff08f646 — verdict: PASS
  - Non-blocking notes, handled without changing the reviewed text: the groups are formed the same way on whichever case is scored; the T3 `before.sha256` result is reported with AT-05's evidence

## Changes
- 2026-11-21 T2: `run_lb.sh` ran `sha256sum -c dse_results/stack/before.sha256` from the execution directory, where the listed relative paths do not exist, so it stopped after the export and the refused second export. Re-run from the repo root: 194 files OK, all ten `near_*`/`lb_*` receipts match. The runner now changes to the repo root for both hash checks; the remaining steps (release final, T3) continue from there.
