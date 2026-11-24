---
title: Near-miss submission files and a dev miss analysis
slug: near-exports-miss
status: done
created: 2026-11-21
tier: base
review: passed
---

# Near-miss submission files and a dev miss analysis

## Request
> ㄱㄱ 그리고 점수가 조금 낮은거면 제출파일 뽑아줘. 이거 하루에 5번 포기할 수 없음

"ㄱㄱ" approves the agent's proposed miss analysis ("후보 안에 있는데 Top20 밖으로 밀린 정답들이 어떤 상품·사용자인지 표로 뽑아서, 새 특징 후보를 정합니다").

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | Candidates that missed the +62 gate but are close to the current best on dev get submission files anyway, to use the 5 daily submissions. | 2026-11-21, user message; saved to `AGENTS.md` |
| D2 | Run the miss analysis on dev: where true items sit relative to the current blend's Top20, by segment. | 2026-11-21, user "ㄱㄱ" |
| D3 | Upload stays with the user; files are reported with the fact that they missed the gate and their dev numbers. | `AGENTS.md` |

The final-case rebuild and both MLP score sets (`dse_rerank.py prepare --case final`, `stack_blend.py scores --case final`, `list_mlp.py fit --case final`) were started before this plan, with the already-reviewed harness only.

## Goal
The user gets five validated near-miss submission CSVs for today's Kaggle slots, and a table showing where the current blend loses true items, to choose the next feature work.

## Acceptance criteria
- [x] A1 `runs/dse_rerank/near_<name>_main.csv` exists for N1-N5 (Contracts), each passing `python -m src.validate_submission`, with `runs/dse_rerank/near_<name>_export.json` recording SHA256, the blend, dev hits, the dev fixed-blend hits and delta read from the source JSON, gate status `failed (+62 not met)`, and mean overlap with the current best file.
- [x] A2 `dse_results/miss/dev.json` reports, for dev truth pairs, the counts by position under the current blend (1-20, 21-50, 51-100, 101+, not a candidate) overall and by user history quartile, item observed-count bucket, candidate source, and nearest-holder distance bucket.
- [x] A3 Every file in `dse_results/stack/before.sha256` still matches, and `runs/dse_rerank/t6_near6_mlp10_main.csv` is unchanged.
- [x] A4 `docs/GPU_VERIFICATION.md` and `refine-logs/EXPERIMENT_TRACKER_T6.md` record the five files and the miss table.

## Won't
- New models, features or weight searches; the five blends come from the finished `context-stack`, `listwise-mlp` and `listwise-weights` measurements. Excluded: V2 stacker (−329), the old-MLP grid best (+10, the current recipe within noise), and the scale-matched diagnostic point (+12, nearly identical to N3).
- Uploading, git commit or push.
- Choosing feature work inside this plan (the table informs the user's next decision).

## References
`docs/refs/` does not exist and no Context7 tool is available.

| Topic | Source (`docs/refs/…` or Context7 ID + query) | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| Existing harness (`Scorer`, `frame`, `list_mlp.parts_of`, `rerank.calibrate`, validator) | `scripts/dse_rerank.py`, `scripts/list_mlp.py`, `src/rerank.py`, `src/validate_submission.py` | repo | repo | T1, T2 |

Version mismatches: none.

Proposed `docs/refs/manifest.json` additions: none.

## Contracts
- Near-miss blends, item calibration γ = 0.15, scored on the final case with `Scorer.csv`; weights on (xgb, cat, mlp_old, mlp_list) from `list_mlp.parts_of`:
  - N1 `listw_best`: (0.05, 0.30, 0, 0.65); dev 10,373, +31, best of 231 grid points (selection-inflated). Source `dse_results/list_weights/dev.json` (`grid_points`, `grid_list.hits`, `fixed_hits`).
  - N2 `listw_balanced`: (0.25, 0.35, 0, 0.40); dev 10,369, +27, tied for second with three other grid points; weights nearest the original balance among them. Same source.
  - N3 `list_cnew`: (0.25, 0.25, 0, 0.50); dev 10,355, +13, weights fixed before any search. Same source (`c_new_hits`).
  - N4 `list_cmix`: (0.25, 0.25, 0.25, 0.25); dev 10,338, −4. Source `dse_results/list/dev.json` (`c_mix_hits`, `fixed_hits`).
  - N5 `stack_v1`: the dev-fitted V1 bucket weights (`dse_results/stack/v1.json`) on (xgb, cat, mlp_old) through `stack_blend.stack_score(stack_blend.Case("final"), "v1")`; dev 10,304, −38 (cross-fitted). Source `dse_results/stack/dev.json` (`v1_hits`, `fixed_hits`).
  The export command reads these numbers from the source files; none is typed in.
- Export refuses to replace an existing file and deletes a file that fails the validator.
- Miss analysis on the dev case: rank of each true (user, item) pair under the fixed blend (.25, .25, .5 on xgb, cat, mlp_old; γ = 0.15; ties by item id as `Scorer.top`); positions grouped 1-20, 21-50, 51-100, 101+, and `absent` when the pair is not a candidate row. Segments: user observed-review quartile (`rank(pct=True)` over all users, then edges 0.25/0.5/0.75, as `stack_blend.py`), item observed-count bucket (0, 1-4, 5-19, 20-99, 100+), each candidate source flag (`candidate_from_order`, `candidate_from_noid`, `candidate_from_mi4`, `candidate_new`) as its own yes/no split over candidates, each split summing to the candidate count, and the nearest-holder inverse distance max(`order_left_inverse`, `order_right_inverse`) bucketed 0, (0, 0.1], (0.1, 0.5], (0.5, 1] over candidates. The dev scores come from the pointwise models only (no `list_*` files); the 1-20 count is recorded next to the earlier 10,342.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | AT-02 | authorization: no upload; persistence: files and receipts re-read |
| A2 | AT-03 | — | authorization: local offline script; persistence: the JSON is the artifact |
| A3 | AT-04 | — | authorization, failure: read-only comparison |
| A4 | AT-05 | — | authorization, persistence, failure: documents |

### AT-01 — five near-miss files
- Requirement: A1
- Preconditions / data: final case prepared; `mlp_*` and `list_mlp_*` scores present there
- Actions: `near_export.py export`; then for each file `python -m src.validate_submission <file>` and `sha256sum <file>`
- Expected outcome: five CSVs; validator `OK` for each; each receipt's SHA256 equals `sha256sum`; receipts show the blend, dev hits, fixed hits and delta from their source JSON, and `gate: failed (+62 not met)`
- Verification: the commands and a `python -c` read of the receipts
- Owners: implementer main; executor main
- Evidence required: validator lines, SHA256 values, receipt fields

### AT-02 — no overwrite
- Requirement: A1
- Preconditions / data: AT-01 done, before `release final`
- Actions: run `near_export.py export` again
- Expected outcome: exits non-zero with a `refusing to replace` message before writing; the five CSVs keep their SHA256
- Verification: exit code and `sha256sum`
- Owners: implementer main; executor main
- Evidence required: exit code and unchanged hashes

### AT-03 — miss table
- Requirement: A2
- Preconditions / data: dev case prepared; `mlp_*` scores present
- Actions: `near_export.py miss`
- Expected outcome: `dse_results/miss/dev.json` has `total` with the five position counts summing to the dev truth row count (123,771), the 1-20 count equal to the fixed blend's hits recomputed in the same run, and the four segment tables, each summing to its parent count
- Verification: `python -c` checking the sums
- Owners: implementer main; executor main
- Evidence required: printed totals and segment sums

### AT-04 — earlier records untouched
- Requirement: A3
- Preconditions / data: `dse_results/stack/before.sha256`
- Actions: `sha256sum -c dse_results/stack/before.sha256 --quiet`
- Expected outcome: no failures
- Verification: the command
- Owners: implementer main; executor main
- Evidence required: command result

### AT-05 — records
- Requirement: A4
- Preconditions / data: AT-01 and AT-03 outputs
- Actions: read the new sections
- Expected outcome: both documents list the five files with SHA256 prefix, weights, dev delta and gate status, and the overall position counts from `dev.json`
- Verification: script comparison of the SHA256 values and the 1-20 count
- Owners: implementer main; executor main
- Evidence required: matched values

### Execution record
Candidate: cand-near-20261121

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | five CSVs validator OK; receipt SHA256 = sha256sum for all five (9c06ead7…, e5a480ee…, 28f812ec…, 8e7a4651…, ffcacb3c…); dev deltas +31/+27/+13/−4/−38 from source JSONs; gate failed (+62 not met) | — |
| AT-02 | PASS | second export exited non-zero with 'refusing to replace'; sha256sum -c of the five files OK; ran before release final | — |
| AT-03 | PASS | dev.json: bands sum 123771 = truth rows; 1-20 10342 = fixed_blend_hits; user quartile and item-count tables sum 123771; per-flag yes/no and distance tables sum 29482 candidates | — |
| AT-04 | PASS | sha256sum -c dse_results/stack/before.sha256 --quiet → 194 OK (includes t6_near6_mlp10_main.csv) | — |
| AT-05 | PASS | GPU_VERIFICATION and tracker R620 list all five SHA256 prefixes, weights, dev deltas, gate status and the 1-20 count 10,342 | — |

## Tasks
### Phase 1: harness
- [x] T1 `scripts/near_export.py` (export, miss, driver)
  - files: `scripts/near_export.py`
  - scenarios: AT-01, AT-02, AT-03
  - refs: Existing harness
  - check: `ruff check scripts/near_export.py`; `--help` from the execution cwd
  - evidence: ruff clean; --help from execution cwd; dev_numbers reads N1 10373 (+31), N2 10369 (+27), N3 10355 (+13), N4 10338 (−4), N5 10304 (−38), fixed 10342 from the source JSONs

### Phase 2: runs
- [x] T2 Export N1-N5 on the final case (after the running rebuild); no-overwrite check; release final
  - files: `runs/dse_rerank/near_*`
  - scenarios: AT-01, AT-02
  - check: AT-01, AT-02
  - evidence: run_near.sh: five near_*_main.csv exported, validator OK each, receipts SHA match; second export refused with 'refusing to replace', hashes unchanged; final released
- [x] T3 Prepare dev, pointwise MLP scores, miss analysis, release dev
  - files: `dse_results/miss/`
  - scenarios: AT-03, AT-04
  - check: AT-03
  - evidence: dev prepare + pointwise scores + near_export.py miss → dev.json total 1-20 10342 (= fixed hits), 21-50 5841, 51-100 5912, 101+ 7387, absent 94289, sum 123771; dev released

### Phase 3: records
- [x] T4 Verification doc and tracker
  - files: `docs/GPU_VERIFICATION.md`, `refine-logs/EXPERIMENT_TRACKER_T6.md`
  - scenarios: AT-04, AT-05
  - check: AT-04, AT-05
  - evidence: GPU_VERIFICATION section 근접 후보 제출 파일과 놓친 정답 분석; tracker R620

## Verification
- Build / lint / typecheck: `ruff check scripts/near_export.py`
- Tests: none; validator and sums are the checks
- Smoke: AT-01

Results (filled during run):
- `ruff check scripts/near_export.py` → All checks passed
- `dse_results/run_near.sh` → exit 0; five near-miss CSVs validator OK, second export refused, dev miss table written (absent 76.2%)

## Risks and open questions
- The five files differ from the current best by small dev margins (+31 to −38; the measured intervals for N1, N3 and N5 include 0, N2 and N4 have none). Public may go either way. — recommended: submit in order N1, N2, N3, N4, N5 and keep the best Public as the final selection.
- MLPs retrained on the final case differ from the dev-run MLPs (not byte-reproducible). — recommended: accept; same recipe as every earlier export.
- Cost: final rebuild and scores ~1 h (running), export ~5 min; dev rebuild ~45 min plus analysis ~15 min.

## Plan review
- Round 1 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 5b3d879bb182 — verdict: REVISE
  - F1 [B2] the four source flags overlap, so a one-row-per-flag table cannot sum to the candidate count — status: fixed (each flag is its own yes/no split summing to the candidate count)
  - F2 [B3] slightly-below candidates (`c_mix` −4, V1 −38) were dropped without reason against the user's rule — status: fixed (added as N4 and N5; Won't names the remaining exclusions)
  - Non-blocking notes adopted: nearest-holder named as max of the two inverse columns; quartile convention cited; dev miss uses pointwise scores only and records the 1-20 count next to 10,342; AT-02 requires the refusal message and runs before `release final`; `fixed_hits` listed as a source field; interval claim corrected
- Round 2 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: e4267510c410 — verdict: REVISE
  - F3 [B3] T2 and AT-05 still described three files after A1/A4 moved to five — status: fixed (T2 exports N1-N5; AT-05 expects five files)
  - Non-blocking notes adopted: N5 names `stack_blend.Case("final")`; Won't names the scale-matched diagnostic point
- Round 3 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: c2bdaa66364b — verdict: PASS
  - Non-blocking note: "nearly identical to N3" for the scale point rests on dev hits only (10,354 vs 10,355; mlp_list weight 0.306 vs 0.5); read it as "close on dev"

## Changes
None yet.
