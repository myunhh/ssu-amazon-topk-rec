---
title: Public probes round 2 around the calibration-0.10 blend
slug: lb-probes-2
status: done
created: 2026-11-22
tier: base
review: passed
---

# Public probes round 2 around the calibration-0.10 blend

## Request
> ㄱㄱ

Reply to the agent's proposal after the round-1 Public scores (calibration 0.10 → 0.08955, MLP share 0.6 → 0.08953, calibration 0.20 and MLP share 0.4 → 0.08949, 20 + 20 MLPs → 0.08945): "다음 5개는 이 방향으로 한 걸음씩 더 나간 파일을 추천합니다: 보정 0.10에 MLP 비중 0.6을 함께 적용, 보정 0.05, 보정 0, MLP 비중 0.7, 보정 0.05에 MLP 비중 0.6을 함께 적용 … 바로 만들까요?"

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | Produce the five proposed files for the next daily slots. | 2026-11-22, user "ㄱㄱ" |
| D2 | Every probe is a move from the current best `lb_cmix_g10_main.csv` (Public 0.08955); "MLP 비중 0.7" is taken at that file's calibration 0.10 so the five points form a small grid around the best (γ 0.10 line at s 0.5/0.6/0.7, s 0.5 line at γ 0.10/0.05/0, plus γ 0.05 at s 0.6). The literal alternative, s 0.7 at round 1's γ 0.15, is reported to the user as an option for the next round. | agent reading of the proposal, stated here and in the report |
| D3 | Public is the final metric (`AGENTS.md`); files are produced without a dev gate and reported with dev numbers measured after the export (`AGENTS.md`). Upload stays with the user. | `AGENTS.md`, user rules |

The final-case rebuild was started before this plan with the reviewed harness, chained as `dse_rerank.py prepare --case final && stack_blend.py scores --case final && list_mlp.py fit --case final`, so the twenty existing MLP score sets are fitted after the prepare; `run_lb2.sh` runs the two score commands again first (both skip existing files).

## Goal
The user gets five validated Public probes that step from the current best in the directions that rose in round 1 (lower calibration, higher MLP share), plus their dev numbers.

## Acceptance criteria
- [x] A1 `scripts/lb_probe.py` takes `--round 1|2` (default 1, keeping round 1's probe set, reference, base and output directory `dse_results/lb`); round 2 holds Q1-Q5 (Contracts), base (.25, .25, .25, .25) at γ 0.10, reference `lb_cmix_g10_main.csv`, loads only the ten-member groups, and writes its journal, base check and dev numbers under `dse_results/lb2/` through a `drive()` that passes `--round` to the in-case command.
- [x] A2 `runs/dse_rerank/lb_<name>_main.csv` exists for Q1-Q5, each passing `python -m src.validate_submission`, with `runs/dse_rerank/lb_<name>_export.json` recording SHA256, blend, member names, γ, probed setting, reference file and score, the dev pointer `dse_results/lb2/dev.json`, and mean overlap with the reference; `dse_results/lb2/base_check.json` records whether the recomputed base CSV has the same SHA256 as `lb_cmix_g10_main.csv`.
- [x] A3 A second round-2 export refuses to replace any file; every file in `dse_results/stack/before.sha256`, all `near_*` and `lb_*` CSVs written before this plan, and the round-1 records (`dse_results/lb/` JSON files and the five `lb_cmix*_export.json`) still match.
- [x] A4 `dse_results/lb2/dev.json` reports, on a dev case rebuilt after the export, the hits of the fixed blend, cmix (γ 0.15), the round-2 base (γ 0.10) and Q1-Q5, with each probe's delta to the base, to cmix and to the fixed blend.
- [x] A5 `docs/GPU_VERIFICATION.md` and `refine-logs/EXPERIMENT_TRACKER_T6.md` list Q1-Q5 with SHA256 prefix, setting and dev numbers.

## Won't
- New members, features, candidates, or Qwen; round 2 uses the existing ten pointwise and ten listwise MLPs.
- Re-running round 1 or changing its files and records.
- Uploading, git commit or push.

## References
`docs/refs/` does not exist and no Context7 tool is available.

| Topic | Source (`docs/refs/…` or Context7 ID + query) | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| Existing harness (`lb_probe.groups`, `csv_bytes`, `member_names`, `Scorer.top`, `list_mlp.FIXED`, validator) | `scripts/lb_probe.py`, `scripts/list_mlp.py`, `scripts/dse_rerank.py`, `src/validate_submission.py` | repo | repo | T1 |

Version mismatches: none.

Proposed `docs/refs/manifest.json` additions: none.

## Contracts
- Groups as in `plan/lb-probes.md`: (xgb, cat, old10, list10) on the scored case. MLP share s means weights ((1−s)/2, (1−s)/2, s/2, s/2).
- Round-2 base: s = 0.5, γ 0.10 (the recipe of `lb_cmix_g10_main.csv`). Probes:
  - Q1 `g10_mlp60`: s 0.6, γ 0.10.
  - Q2 `g05`: s 0.5, γ 0.05.
  - Q3 `g00`: s 0.5, γ 0 (no item calibration).
  - Q4 `g10_mlp70`: s 0.7, γ 0.10.
  - Q5 `g05_mlp60`: s 0.6, γ 0.05.
- Dev reference points: fixed blend `list_mlp.FIXED` (.25, .25, .5, 0) at γ 0.15; cmix s 0.5 at γ 0.15; the round-2 base.
- CSV rows from `Scorer.top(raw, γ)` over `load_test_users()`; export refuses to replace an existing file and deletes a file that fails the validator.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | — | authorization: local offline script; persistence: checked through AT-02 outputs |
| A2 | AT-02 | — | authorization: no upload; persistence: files and receipts re-read |
| A3 | AT-03 | — | authorization: read-only comparison; failure: the refusal is the check |
| A4 | AT-04 | — | authorization: local offline script; persistence: the JSON is the artifact |
| A5 | AT-05 | — | authorization, persistence, failure: documents |

### AT-01 — round option
- Requirement: A1
- Preconditions / data: edited `scripts/lb_probe.py`
- Actions: `ruff check scripts/lb_probe.py`; `--help` from the execution cwd; a `python -c` import printing, for rounds 1 and 2, the probe names, reference, base γ and `out_dir`
- Expected outcome: ruff clean; `--help` lists `--round`; round 1 prints the five `cmix*` names, `near_list_cmix_main.csv`, 0.15 and output directory `dse_results/lb`; round 2 prints Q1-Q5 names, `lb_cmix_g10_main.csv`, 0.10 and `dse_results/lb2`
- Verification: the commands
- Owners: implementer main; executor main
- Evidence required: command output

### AT-02 — five round-2 files
- Requirement: A2
- Preconditions / data: final case prepared, then the twenty existing MLP score sets fitted
- Actions: `lb_probe.py export --round 2`; validator and `sha256sum` on each file
- Expected outcome: five CSVs with validator `OK`; receipt SHA256 equals `sha256sum`; receipts show blend, member names, γ, setting, reference `lb_cmix_g10_main.csv` (0.08955), dev pointer `dse_results/lb2/dev.json`, overlap; `dse_results/lb2/base_check.json` holds both SHA256 values and the match flag
- Verification: commands and a `python -c` read of the receipts
- Owners: implementer main; executor main
- Evidence required: validator lines, SHA256 values, receipt fields, base check

### AT-03 — no overwrite, earlier files intact
- Requirement: A3
- Preconditions / data: AT-02 done, before `release final`
- Actions: `lb_probe.py export --round 2` again; from the repo root `sha256sum -c dse_results/stack/before.sha256 --quiet`; compare every `near_*` and `lb_*` CSV with its receipt; `sha256sum -c dse_results/lb2/round1_records.sha256` (snapshot of the round-1 records taken before T2)
- Expected outcome: the second export exits non-zero with `refusing to replace`; all hashes match (5 near, 5 round-1, 5 round-2 CSVs, and the round-1 records)
- Verification: exit code, message, hash checks
- Owners: implementer main; executor main
- Evidence required: outputs

### AT-04 — dev numbers
- Requirement: A4
- Preconditions / data: dev case rebuilt after the export; the twenty existing MLP score sets fitted there
- Actions: `lb_probe.py dev --round 2`; from the repo root `sha256sum -c dse_results/stack/before.sha256 --quiet` and `sha256sum -c dse_results/lb2/round1_records.sha256`
- Expected outcome: exit 0; `dse_results/lb2/dev.json` has `fixed_hits` within ±60 of 10,342, `cmix_hits`, `base_hits`, and for each of Q1-Q5 its hits, `minus_base`, `minus_cmix`, `minus_fixed`; the hash check passes
- Verification: `python -c` reading the JSON; the hash check output
- Owners: implementer main; executor main
- Evidence required: printed numbers and the hash check result

### AT-05 — records
- Requirement: A5
- Preconditions / data: AT-02 receipts and AT-04 output
- Actions: read the new sections
- Expected outcome: both documents list Q1-Q5 with SHA256 prefix, setting and dev numbers from `dse_results/lb2/dev.json`
- Verification: script comparison of the SHA256 prefixes and the base hits
- Owners: implementer main; executor main
- Evidence required: matched values

### Execution record
Candidate: cand-lb2-20261122

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | round 1: cmix20x2/cmix_mlp60/cmix_mlp40/cmix_g20/cmix_g10, near_list_cmix_main.csv, base γ 0.15, dse_results/lb; round 2: g10_mlp60/g05/g00/g10_mlp70/g05_mlp60, lb_cmix_g10_main.csv, base γ 0.10, dse_results/lb2; Q4 weights literal (0.15,0.15,0.35,0.35) | — |
| AT-02 | PASS | five CSVs validator OK (28953e93…, 7de60339…, ff429734…, a06bb343…, 6ae0b110…); receipts SHA match; receipts carry blend, ten-member names, γ, setting, reference lb_cmix_g10_main.csv (0.08955), dev pointer dse_results/lb2/dev.json, overlap; base_check identical true | — |
| AT-03 | PASS | second export exited non-zero with 'refusing to replace'; before.sha256 and round1_records.sha256 OK from repo root; 15 near/lb receipts match (5 near, 5 round-1, 5 round-2) | — |
| AT-04 | PASS | dev.json fixed 10342, cmix 10338, base 10349, probes with minus_base/minus_cmix/minus_fixed: Q1 10339, Q2 10324, Q3 10289, Q4 10337, Q5 10317; hashes passed after the dev step | — |
| AT-05 | PASS | both documents contain all five round-2 SHA256 prefixes and base dev hits 10,349 with per-probe deltas from dev.json | — |

## Tasks
### Phase 1: harness
- [x] T1 Add `--round` to `scripts/lb_probe.py` (rounds as data: probes, base, reference, output directory) and write `dse_results/run_lb2.sh`
  - files: `scripts/lb_probe.py`, `dse_results/run_lb2.sh`
  - scenarios: AT-01, AT-02, AT-03, AT-04
  - refs: Existing harness
  - check: AT-01
  - evidence: lb_probe.py rounds-as-data with --round (default 1); ruff clean; --help lists --round; run_lb2.sh parses

### Phase 2: runs
- [x] T2 Snapshot the round-1 records into `dse_results/lb2/round1_records.sha256`; fit the twenty existing MLP score sets on final (`stack_blend.py scores --case final`, `list_mlp.py fit --case final`; both skip existing); round-2 export with the base check; no-overwrite and hash checks; release final
  - files: `runs/dse_rerank/lb_*`, `dse_results/lb2/`
  - scenarios: AT-02, AT-03
  - check: AT-02, AT-03
  - evidence: run_lb2.sh: round-1 snapshot written; score commands skipped existing; five lb_* round-2 CSVs exported, validator OK; base_check identical (36b70787… = lb_cmix_g10_main.csv); second export refused; hashes: before.sha256 + round-1 records OK, 15 receipts match; final released
- [x] T3 Rebuild dev, fit the twenty existing MLP score sets there, round-2 dev numbers, hash check, release dev
  - files: `dse_results/lb2/`
  - scenarios: AT-04
  - check: AT-04
  - evidence: dev rebuilt, twenty MLP score sets, lb_probe.py dev --round 2 → fixed 10342, cmix 10338, base 10349, Q1 −10, Q2 −25, Q3 −60, Q4 −12, Q5 −32 vs base; hashes OK after dev; dev released

### Phase 3: records
- [x] T4 Verification doc and tracker
  - files: `docs/GPU_VERIFICATION.md`, `refine-logs/EXPERIMENT_TRACKER_T6.md`
  - scenarios: AT-05
  - check: AT-05
  - evidence: GPU_VERIFICATION section 보정 0.10 결합 주변 Public 탐색 2차 and tracker R622 list the five SHA prefixes, settings and dev deltas

## Verification
- Build / lint / typecheck: `ruff check scripts/lb_probe.py`
- Tests: none; validator and hashes are the checks
- Smoke: AT-02

Results (filled during run):
- `ruff check scripts/lb_probe.py` → All checks passed; AT-01 printout matched both rounds
- `dse_results/run_lb2.sh` → exit 0 in 3,581 s; five round-2 files validator OK, base check identical, second export refused, hashes OK after export and after dev, dev numbers written

## Risks and open questions
- Round-1 steps moved Public by +0.00004 at most; a 0.09 crossing needs about +0.00045 more, which these steps are unlikely to deliver alone. — recommended: keep climbing while the user decides on the rare-item candidate work.
- γ 0 removes the item calibration entirely; earlier dev runs had it losing 82 hits on the T6-only blend (`DSE_REPORT.md`, `b_t6_gamma00`). — recommended: keep it as the far end of the calibration direction; Public decides.
- The base check could fail (`identical: false`), which would mean the refit differs from the best file. — recommended: keep the exported files (they are still valid probes) but report the mismatch next to them; round 1's refit was byte-identical.
- Cost: final rebuild ~55 min (running), export ~5 min, dev rebuild and twenty fits ~1 h.

## Plan review
- Round 1 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 15bd4e986886 — verdict: REVISE
  - F1 [B5] T2 exported from a final case with no MLP scores in the plan text — status: fixed (the running chain already fits them after the prepare; T2, line 23 and AT-02 now name the two score commands, which the runner repeats first)
  - Non-blocking notes adopted: D2 states the γ 0.15 alternative for the report; round-1 records snapshotted and re-checked in AT-03/AT-04; `drive()` passes `--round` and uses the round's journal; round 2 loads only the ten-member groups; base-check mismatch rule in Risks; Q4 weights written as literals; AT-01 prints `out_dir`; A1 no longer claims byte-identical round-1 JSON layout
- Round 2 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: f8e8a5d30e87 — verdict: PASS
  - Non-blocking notes, already true in the implementation: `run_lb2.sh` starts after the rebuild chain exits; both `sha256sum -c` checks run from the repo root with repo-relative paths; Q4 uses the literal weights (.15, .15, .35, .35)

## Changes
None yet.
