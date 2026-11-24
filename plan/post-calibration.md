---
title: Item-calibration variants on the current best blend
slug: post-calibration
status: done
created: 2026-11-23
tier: base
review: passed
---

# Item-calibration variants on the current best blend

## Request
> 메모리에 기억하고, 다음 제출할 파일 만들어줘. 아직도 0.09를 못넘음 좀 더 노력해봐

The user attached round-2 Public scores: MLP 0.6 at calibration 0.10 → 0.08956 (new best), MLP 0.7 → 0.08953, MLP 0.6 at calibration 0.05 → 0.08933, calibration 0.05 → 0.08929, calibration 0 → 0.08910.

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | Record the scores. | 2026-11-23, user; done in `AGENTS.md`, README, tracker R622, `runs/dse_rerank/public_scores_20261123.json` before this plan |
| D2 | Produce the next five submission files, aiming at 0.09 (about +54 dev hits over the best). | 2026-11-23, user |
| D3 | Weight and calibration-strength tuning has reached a plateau near 0.0896; the item calibration step itself is the largest post-processing lever measured (calibration 0 → 0.10 moved Public by +0.00045 and dev by +60 hits, in the same direction and size). This plan changes the calibration's form, not the models. | agent decision from the recorded evidence |
| D4 | Pre-specified single changes have tracked Public on dev; the five files are the five best of nine pre-registered variants on dev, reported with their dev numbers, without a dev gate (`AGENTS.md`). Upload stays with the user. | `AGENTS.md`, user rules |

The dev-case rebuild with the twenty existing MLP score sets was started before this plan with the reviewed harness (`dse_rerank.py prepare --case dev && stack_blend.py scores --case dev && list_mlp.py fit --case dev`).

## Goal
The user gets five validated submission files that change only the item-calibration step of the current best blend, chosen by dev hits among nine pre-registered variants, with their dev numbers.

## Acceptance criteria
- [x] A1 `dse_results/postcal/dev.json` reports dev hits for the base (current best recipe) and all nine variants V1-V9 (Contracts), each with its delta to the base, and the five variants chosen for export.
- [x] A2 `runs/dse_rerank/pc_<name>_main.csv` exists for the five chosen variants, each passing `python -m src.validate_submission`, with `runs/dse_rerank/pc_<name>_export.json` recording SHA256, the variant definition, dev hits and delta, and mean overlap with `lb_g10_mlp60_main.csv`; `dse_results/postcal/base_check.json` records whether the recomputed base CSV on the final case has the same SHA256 as `lb_g10_mlp60_main.csv`.
- [x] A3 A second export refuses to replace any file; every file in `dse_results/stack/before.sha256`, all `near_*`/`lb_*` CSVs against their receipts, and the round-1 records snapshot `dse_results/lb2/round1_records.sha256` still match.
- [x] A4 `docs/GPU_VERIFICATION.md` and `refine-logs/EXPERIMENT_TRACKER_T6.md` record the nine dev results and the five files.

## Won't
- New models, features, candidates, or Qwen; changing blend weights (fixed at the best recipe).
- Any variant outside V1-V9.
- Uploading, git commit or push.

## References
`docs/refs/` does not exist and no Context7 tool is available.

| Topic | Source (`docs/refs/…` or Context7 ID + query) | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| Existing harness (`list_mlp.parts_of`, `Scorer.top/hits/expected`, `rerank.calibrate`, validator, `Journal`) | `scripts/list_mlp.py`, `scripts/dse_rerank.py`, `src/rerank.py`, `src/validate_submission.py` | repo | repo | T1 |

Version mismatches: none.

Proposed `docs/refs/manifest.json` additions: none.

## Contracts
- Blend (fixed): p = (.20, .20, .30, .30) on (xgb, cat, old10, list10) from `list_mlp.parts_of`. Base = current best: `Scorer.top(p, 0.10)`, which applies `rerank.calibrate` (item factor (s·E_i / C_i)^γ, E_i = `Scorer.expected` = 0.25 × observed count, C_i = sum of p over the item's candidate rows, s = ΣC / ΣE over present items).
- Variants (all rank within user after the transformation with `Scorer.top(x, 0)` / `Scorer.hits(x, 0)`, so no second calibration is applied; ties by item id ascending; CSV rows through `lb_probe.csv_bytes(scorer, x, 0, cohort)`):
  - V1/V2/V3 `tgt12`/`tgt15`/`tgt20`: base form with γ 0.10 but target E_i^1.2 / E_i^1.5 / E_i^2.0 in place of E_i. Rationale: the dev miss analysis showed the share of an item's true pairs that are candidates rises with popularity (8.8% at 5-19 observed reviews, 22.5% at 20-99, 61.5% at 100+, roughly ∝ E^0.7), so the hidden mass that candidates can hold grows faster than E_i.
  - V4/V5/V6 `row10`/`row20`/`row30`: first scale each user's row so it sums to R_u = 0.25 × the user's observed count, then one base-form column step with γ 0.10 / 0.20 / 0.30 computed on the row-scaled scores.
  - V7/V8 `ipf10`/`ipf30`: five rounds of (row scaling to R_u, then column step with γ 0.10 / 0.30) on the running scores.
  - V9 `tgt30`: base form with γ 0.10, target E_i^3.0 (the far end of the target direction).
- Choice: the five variants with the most dev hits (ties: earlier in V1-V9 order) are exported, whatever their sign; the files carry `gate: none (near-miss rule)`.
- Export on the final case uses the same definitions (R_u and E_i from the final case's observed data), refuses to replace an existing file, deletes a file that fails the validator.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | — | authorization: local offline script; persistence: the JSON is the artifact |
| A2 | AT-02 | — | authorization: no upload; persistence: files and receipts re-read |
| A3 | AT-03 | — | authorization: read-only comparison; failure: the refusal is the check |
| A4 | AT-04 | — | authorization, persistence, failure: documents |

### AT-01 — dev variants
- Requirement: A1
- Preconditions / data: dev case prepared; twenty MLP score sets fitted there
- Actions: `post_calib.py dev`
- Expected outcome: exit 0; `dse_results/postcal/dev.json` has `base_hits` equal to 10,339 (the `g10_mlp60` dev hits in `dse_results/lb2/dev.json`; any other value fails AT-01 and is reported) and `column_step_check` equal to `base_hits`, hits and `minus_base` for V1-V9, and `chosen` with five names ordered by dev hits
- Verification: `python -c` reading the JSON
- Owners: implementer main; executor main
- Evidence required: printed table

### AT-02 — five files
- Requirement: A2
- Preconditions / data: AT-01 done; final case prepared with the twenty MLP score sets
- Actions: `post_calib.py export`; validator and `sha256sum` on each file
- Expected outcome: five CSVs with validator `OK`; receipt SHA256 equals `sha256sum`; receipts show the variant definition, dev hits and delta from `dev.json`, overlap; `base_check.json` holds both SHA256 values and the match flag
- Verification: commands and a `python -c` read of the receipts
- Owners: implementer main; executor main
- Evidence required: validator lines, SHA256 values, receipt fields

### AT-03 — no overwrite, earlier files intact
- Requirement: A3
- Preconditions / data: AT-02 done, before `release final`
- Actions: `post_calib.py export` again; from the repo root `sha256sum -c dse_results/stack/before.sha256 --quiet` and `sha256sum -c dse_results/lb2/round1_records.sha256 --quiet`; every `near_*`/`lb_*`/`pc_*` CSV against its receipt
- Expected outcome: the second export exits non-zero with `refusing to replace`; all checks pass
- Verification: exit code, message, hash checks
- Owners: implementer main; executor main
- Evidence required: outputs

### AT-04 — records
- Requirement: A4
- Preconditions / data: AT-01 and AT-02 outputs
- Actions: read the new sections
- Expected outcome: both documents list the base hits, the nine dev results and the five files with SHA256 prefix; any file below the base on dev is marked as such
- Verification: script comparison of the SHA256 prefixes, the base hits and the nine `minus_base` values
- Owners: implementer main; executor main
- Evidence required: matched values

### Execution record
Candidate: —

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | dse_results/postcal/dev.json: base_hits 10339, column_step_check 10339; V1-V9 minus_base +1,-13,-68,+6,+13,-99,-345,-2254,-207; chosen row20,row10,tgt12,tgt15,tgt20 | — |
| AT-02 | PASS | 5 pc_*_main.csv validator OK; base_check identical true (28953e93920995f2); receipts pc_*_export.json | — |
| AT-03 | PASS | second export: refusing to replace; hashes from repo root: before.sha256, round1_records OK, 20 receipts match; final released | — |
| AT-04 | PASS | docs/GPU_VERIFICATION.md 상품 보정 형태 변형 section and tracker R623 list base 10339, nine minus_base, five SHA prefixes matching sha256sum; below base on dev marked | — |

## Tasks
### Phase 1: harness
- [x] T1 `scripts/post_calib.py` (variant scoring, dev, export, driver) and `dse_results/run_postcal.sh`
  - files: `scripts/post_calib.py`, `dse_results/run_postcal.sh`
  - scenarios: AT-01, AT-02, AT-03
  - refs: Existing harness
  - check: `ruff check scripts/post_calib.py`
  - evidence: see AT records

### Phase 2: runs
- [x] T2 Dev variants (after the running dev rebuild); release dev
  - files: `dse_results/postcal/`
  - scenarios: AT-01
  - check: AT-01
  - evidence: see AT records
- [x] T3 Prepare final with the twenty MLP score sets; export the five chosen variants with the base check; no-overwrite and hash checks; release final
  - files: `runs/dse_rerank/pc_*`, `dse_results/postcal/`
  - scenarios: AT-02, AT-03
  - check: AT-02, AT-03
  - evidence: see AT records

### Phase 3: records
- [x] T4 Verification doc and tracker
  - files: `docs/GPU_VERIFICATION.md`, `refine-logs/EXPERIMENT_TRACKER_T6.md`
  - scenarios: AT-04
  - check: AT-04
  - evidence: see AT records

## Verification
- Build / lint / typecheck: `ruff check scripts/post_calib.py`
- Tests: `column_step_check` in AT-01
- Smoke: AT-01

Results (filled during run):
- ruff and `bash -n` clean. Dev base 10,339 = column step check 10,339. Variants vs base: tgt12 +1, tgt15 −13, tgt20 −68, row10 +6, row20 +13, row30 −99, ipf10 −345, ipf30 −2,254, tgt30 −207. Exported row20, row10, tgt12, tgt15, tgt20; validator OK; base check identical; second export refused; hashes OK (20 receipts). No variant reached +54.

## Risks and open questions
- None of the variants may reach +54 dev hits; the calibration form may already be near its best. — recommended: report the numbers honestly; if no variant gains, the next step is model-side (rare-item candidates) and needs the user's decision.
- Choosing five of nine on dev adds selection; earlier, the best of 231 points scored worst on Public. — recommended: nine pre-registered variants is a small search; report each file's dev delta and treat gains under ~15 hits as noise.
- The base check on the final case could fail (`identical: false`). — recommended: keep the files and report the mismatch next to them, as in `lb-probes-2`.
- V1-V3 and V9 are motivated by the dev miss analysis, so their dev numbers are not independent of how they were chosen. — recommended: say so in the report; Public decides.
- Cost: dev rebuild ~1 h (running), dev variants ~10 min, final rebuild ~1 h, export ~5 min.

## Plan review
- Round 1 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 429bc5fb5807 — verdict: REVISE
  - F1 [B2] AT-01's "expected near 10,339" had no tolerance — status: fixed (equals 10,339; any other value fails and is reported)
  - Non-blocking notes adopted: γ 0 scoring path and tie rule stated; T1 check runs the shared column step on dev and must equal `base_hits`; the weak variants g08/g12/tgt08 replaced by target exponents 1.5/2.0/3.0 with the coverage rationale; base-check mismatch rule; AT-04 compares the nine `minus_base` values
- Round 2 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: bb606202358f — verdict: REVISE
  - F1 — status: resolved (confirmed)
  - F2 [B5] T1's check needed the dev run owned by T2 — status: fixed (T1 check is ruff only; `column_step_check` equal to `base_hits` moved into AT-01)
  - Non-blocking notes adopted: draft parse issues fixed before move; AT-04 documents list the base hits; files below the base on dev are marked
- Round 3 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 09e791d5e868 — verdict: PASS
  - F2 — status: resolved (confirmed)
  - Non-blocking notes adopted: `dev()` raises when `base_hits` ≠ 10,339 or `column_step_check` ≠ `base_hits` (dev case kept, no export); marker text "below base on dev"; `bash -n` on the runner

## Changes
- Round-1 review: g08/g12/tgt08 replaced by target exponents 1.5/2.0/3.0 (recorded in Plan review).
- Round-3 note: `dev()` raises when AT-01's equalities fail.
