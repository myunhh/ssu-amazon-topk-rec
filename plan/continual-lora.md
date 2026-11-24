---
title: Continual LoRA snapshots across the test period
slug: continual-lora
status: abandoned
created: 2026-11-20
tier: base
review: pending
---

# Continual LoRA snapshots across the test period

## Request
> ㅇㅇ

Reply to the agent's question at the end of the `stream-coldstart-llm` run: "LoRA를 시간에 따라 여러 번 다시 학습하는 실험을 이어서 할까요? 학습 한 번에 약 4시간이 걸립니다."

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | Continue from `plan/stream-coldstart-llm.md`: same stream, generator B3, prompt, labels, scoring and LoRA settings. | 2026-11-20, user "ㅇㅇ" to the follow-up question |
| D2 | Re-train the LoRA adapter as time passes and compare it with the frozen adapter on later periods. | same |
| D3 | The agent chooses the snapshot schedule, row counts and controls (D4 of the previous plan still applies). | 2026-11-20, earlier delegation "알아서 실험 다" |

## Goal
The user learns whether updating the Qwen3-14B LoRA adapter with newly arrived events beats keeping the adapter trained before the test period, and whether any gain comes from newer data or just from more data.

## Acceptance criteria
- [ ] A1 `python -m src.stream_eval` additionally writes `test_pos` rows (every test-period event whose true item is in the B3 top 50) with a `window` field 1-3, and `results.json` gains `test_windows` with each window's start timestamp and event count; the existing `test`, `test_low` and `train_pool` rows and every existing `results.json` number stay identical.
- [ ] A2 `python -m src.stream_llm continual-train --snapshot s1|s2|s1old` trains each snapshot from its parent adapter on 1,000 rows; every training row is dated before the first window that snapshot is evaluated on, and the log records that bound.
- [ ] A3 `python -m src.stream_llm continual-report` writes `runs/stream_llm/continual/results.json` with Recall@20 over all events of window 2 for base, s0, s1, s1old and over all events of window 3 for base, s0, s1, s2, plus user-clustered bootstrap 95% intervals for s1−s0 and s1−s1old on window 2 and s1−s0, s2−s0, s2−s1 on window 3.
- [ ] A4 The run adds at most 1.5 GB on disk and leaves the Conda environment unchanged.
- [ ] A5 `runs/stream_llm/REPORT.md` gains a section with the A3 tables, the schedule, and what the comparison can and cannot show.

## Won't
- Kaggle submission, git commit or push.
- Changing the generator, prompt, labels or LoRA hyperparameters other than the warm-up length for continued training.
- Training from scratch at each window (only continued training from the parent adapter).
- Evaluating on window 1 (it trains s1).

## References
`docs/refs/` does not exist and no Context7 tool is available; official docs pinned by version.

| Topic | Source (`docs/refs/…` or Context7 ID + query) | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| PEFT LoRA (`PeftModel.from_pretrained(is_trainable=True)`, `merge_and_unload`) | https://huggingface.co/docs/peft/en/package_reference/peft_model | 0.22 | 0.22.0 in `.pydeps` | T2, T3 |
| transformers Qwen3 | https://huggingface.co/docs/transformers/en/model_doc/qwen3 | 5.x | 5.23.0 | T2, T3 |

Version mismatches: none.

Proposed `docs/refs/manifest.json` additions: none.

## Contracts
- Windows: the test period `[0.8N, N)` split into thirds by event index; window k covers `[0.8N + (k−1)·T/3, 0.8N + k·T/3)` with T = 123,189.
- `test_pos` rows use the existing sample row schema plus `window`; rows with `gt_rank = −1` are not written, and the window event counts in `results.json` are the denominators.
- Snapshots: s0 is the existing `runs/stream_llm/llm/adapter`. s1 = s0 continued on 1,000 rows drawn (seed 0) from window-1 `test_pos`. s2 = s1 continued on 1,000 rows from window-2 `test_pos`. s1old = s0 continued on 1,000 `train_pool` rows that s0 did not use (same seed-0 shuffle, rows 3,000-3,999). Continued training uses lr 1e-4, 10 warm-up steps then cosine, effective batch 16, 15% history drop, one epoch.
- Evaluations (all with history, merged adapter weights via `merge_and_unload`): (s0, w2), (s0, w3), (s1, w2), (s1, w3), (s2, w3), (s1old, w2). Every snapshot in a comparison is scored on the same rows through the same code path. base = B3 top 20 (`gt_rank < 20`).
- Outputs under `runs/stream_llm/continual/`: `<snapshot>/adapter`, `<snapshot>/train_log.json`, `eval_<snapshot>_w<k>.npz`, `results.json`.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | AT-02 | authorization: local offline script; persistence: covered by re-reading files |
| A2 | AT-03 | — | authorization: local offline script; failure: the date assertion aborts training by design |
| A3 | AT-04 | — | authorization: local offline script; persistence: the JSON is the artifact |
| A4 | AT-05 | — | authorization: no access change; failure: none to provoke |
| A5 | AT-06 | — | authorization, persistence, failure: a document |

### AT-01 — test_pos rows and windows
- Requirement: A1
- Preconditions / data: competition data, `artifacts/item_bge.npy`
- Actions: `python -m src.stream_eval`
- Expected outcome: exit 0; `results.json` has `test_windows` with three entries whose counts sum to 123,189; `llm_samples.jsonl` has `test_pos` rows, each with `gt_rank ≥ 0` and `window` in 1-3, and their count equals the generator's test Recall@50 times 123,189
- Verification: `python -c` reading both files
- Owners: implementer main; executor main
- Evidence required: window counts and `test_pos` row count

### AT-02 — earlier outputs unchanged
- Requirement: A1
- Preconditions / data: copies of `results.json` and the SHA256 of the non-`test_pos` lines of `llm_samples.jsonl`, taken before T1's run
- Actions: compare after the run
- Expected outcome: `results.json` equals the copy except for the new `test_windows` key and `seconds`; the non-`test_pos` lines hash to the same SHA256
- Verification: a `python -c` comparison
- Owners: implementer main; executor main
- Evidence required: the two comparison results

### AT-03 — snapshots respect time
- Requirement: A2
- Preconditions / data: AT-01 outputs; s0 adapter
- Actions: `python -m src.stream_llm continual-train --snapshot s1`, then `s2`, then `s1old`
- Expected outcome: each exits 0 and writes `train_log.json` with `rows` 1,000, `parent`, `max_train_ts`, and `eval_start_ts`, where `max_train_ts < eval_start_ts` (window 2 start for s1 and s1old, window 3 start for s2)
- Verification: `python -c` reading the three logs
- Owners: implementer main; executor main
- Evidence required: the three timestamp pairs and first/last losses

### AT-04 — continual comparison
- Requirement: A3
- Preconditions / data: AT-03 adapters
- Actions: the six `continual-eval` runs listed in Contracts, then `python -m src.stream_llm continual-report`
- Expected outcome: `runs/stream_llm/continual/results.json` has `w2` with n equal to window 2's event count and arms base, s0, s1, s1old; `w3` with window 3's count and arms base, s0, s1, s2; and the five named contrasts with intervals
- Verification: `python -c` reading the JSON
- Owners: implementer main; executor main
- Evidence required: printed table

### AT-05 — disk and environment
- Requirement: A4
- Preconditions / data: `runs/stream_llm/env_before.txt`; `du -sb runs/stream_llm/continual` absent before the run
- Actions: `du -sh runs/stream_llm/continual`; diff `pip list --format=freeze` against `env_before.txt`
- Expected outcome: ≤ 1.5 GB; no difference
- Verification: the two commands
- Owners: implementer main; executor main
- Evidence required: command output

### AT-06 — report section
- Requirement: A5
- Preconditions / data: AT-04 output
- Actions: read the new section of `runs/stream_llm/REPORT.md`
- Expected outcome: contains the schedule, both window tables, the five contrasts, and limitations; the s1−s0 and s2−s0 intervals match the JSON
- Verification: script comparison of those two intervals
- Owners: implementer main; executor main
- Evidence required: matched values

### Execution record
Candidate: —

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | NOT_RUN | — | — |
| AT-02 | NOT_RUN | — | — |
| AT-03 | NOT_RUN | — | — |
| AT-04 | NOT_RUN | — | — |
| AT-05 | NOT_RUN | — | — |
| AT-06 | NOT_RUN | — | — |

## Tasks
### Phase 1: data
- [ ] T1 Export `test_pos` rows and `test_windows`; keep earlier outputs identical
  - files: `src/stream_eval.py`
  - scenarios: AT-01, AT-02
  - check: AT-01 and AT-02

### Phase 2: snapshots
- [ ] T2 Shared training and scoring helpers; `continual-train`, `continual-eval`, `continual-report` commands; smoke on 16 rows
  - files: `src/stream_llm.py`
  - scenarios: AT-03, AT-04
  - refs: PEFT LoRA, transformers Qwen3
  - check: `python -m src.stream_llm continual-train --snapshot s1 --limit 16 --dry-out` and `python -m src.stream_llm continual-eval --snapshot s0 --window 2 --limit 8` exit 0; `pytest tests/test_stream_eval.py` still passes
- [ ] T3 Run the three trainings and six evaluations, then the report
  - files: `runs/stream_llm/run_continual.sh`
  - scenarios: AT-03, AT-04, AT-05
  - check: AT-03, AT-04, AT-05

### Phase 3: report
- [ ] T4 Report section
  - files: `runs/stream_llm/REPORT.md`
  - scenarios: AT-06
  - check: AT-06

## Verification
- Build / lint / typecheck: `ruff check src/stream_eval.py src/stream_llm.py`
- Tests: `pytest tests/test_stream_eval.py`
- Smoke: the two T2 commands

Results (filled during run):
- pending

## Risks and open questions
- Cost: about 8,950 test-period rows have the true item in the B3 top 50, so each window has about 2,980 scored rows. With merged weights (measured 0.78 s/row unmerged base speed), six evaluations cover about 14,900 rows (~3.3 h); three trainings of 1,000 rows at the measured 4.6 s/row take ~3.8 h. Total ~7.5 h. — recommended: keep; it runs unattended.
- Merging LoRA weights into bf16 changes logits slightly compared with the unmerged s0 numbers in the earlier report. — recommended: re-score s0 through the same merged path and compare only within this experiment.
- s1 sees 1,000 more rows than s0, so a gain could come from quantity rather than recency. — recommended: the s1old control, which adds 1,000 older rows instead.
- Window-level intervals at n ≈ 41,000 events will be about ±0.0012-0.0015 wide (from the previous run's ±0.0012 at n = 20,000 on a stronger effect). — recommended: report intervals as they are; do not add arms after seeing results.

## Plan review
Replaced by the first review round.

## Changes
- 2026-11-20: paused before review finished and before any code or GPU run. The user asked why no submission file came out of the earlier run and set a new standing rule (good experiment result → submission file). This plan produces no Kaggle submission, so it is abandoned until the user asks for it again.
