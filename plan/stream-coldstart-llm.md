---
title: Time-ordered cold-start stream with Qwen3-14B + LoRA + RAG reranking
slug: stream-coldstart-llm
status: done
created: 2026-11-20
tier: base
review: passed
---

# Time-ordered cold-start stream with Qwen3-14B + LoRA + RAG reranking

## Request
> 알아서 실험 다 도릴 것을 기준으로 권한 필요한거 말해주고, 실험을 위한 준비 및 진행까지 해봐

Earlier messages in the same session set the experiment: start from the first timestamp with no prior state, let time flow, and learn what people prefer (item/system cold start); keep disk use small instead of storing intermediates.

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | Model is `Qwen/Qwen3-14B` + LoRA + RAG over the user's own past purchases, ratings and reviews. Text model; no Qwen3.5/3.6/VL substitution. | `AGENTS.md` project memory, user-selected before 2026-11-20 |
| D2 | Use the existing local copy `/home/bangsan/model_download/Qwen3-14B` read-only; no download or copy. | 2026-11-20, user granted ACL read access; `yhmin` read of all 8 shards verified |
| D3 | Protocol is a time-ordered prequential stream from the first event with empty state: predict before revealing each event, then update. | 2026-11-20, user proposal in chat ("데이터의 맨 처음 시간선부터 시간이 흘러가면서") |
| D4 | The agent runs every experiment autonomously and chooses the deferred design details (CoT, training data, LoRA settings, evaluation procedure). | 2026-11-20, user message quoted in Request |
| D5 | No large intermediate files; the stream runs in RAM and keeps only small result arrays. | 2026-11-20, user concern about disk space in chat |

## Goal
The user gets measured answers, on one time-ordered protocol that is leak-free on its dev and test periods, to: how fast personalization overtakes popularity as users and items accumulate history, and whether Qwen3-14B + LoRA + RAG reranking beats the best non-LLM stream baseline.

## Acceptance criteria
- [x] A1 `python -m src.stream_eval --out runs/stream_llm/stream` writes `results.json` with Recall@20 for B0 global popularity, B1 recent popularity, B2 popularity + item-item CF, and B3 B2 + content similarity, on the warm-up, dev and test periods, each broken down by user-history bucket and item-prior-count bucket, plus a per-year table over the full stream. Warm-up and per-year numbers for B1-B3 carry a `hindsight` label because their settings were chosen on the later dev period; only dev and test numbers are claimed leak-free. Test differences B1−B0, B2−B1, B3−B2 and B3−B1 get user-clustered bootstrap 95% intervals.
- [x] A2 `pytest tests/test_stream_eval.py` passes: changing any event after event k leaves the top-20 lists of events up to k unchanged, and no list contains an item unseen before the event's day or an item the user already reviewed.
- [x] A3 `runs/stream_llm/llm/results.json` reports Recall@20 on the same fixed test-period samples for `base` (defined in Contracts), L1 zero-shot Qwen3-14B + RAG, L2 Qwen3-14B + LoRA + RAG, and L3 the L2 adapter without history, with user-clustered bootstrap 95% intervals of each arm minus `base` and a user-history breakdown.
- [x] A4 LoRA training reads only events dated before the test period starts; the training log records that bound, the loss curve and the adapter path.
- [x] A5 The experiment adds at most 2 GB on disk (`runs/stream_llm` plus `.pydeps`) and changes nothing in the shared Conda environment.
- [x] A6 `runs/stream_llm/REPORT.md` states the protocol, every table needed to read A1 and A3, the chosen design details with reasons, and the limitations.

## Won't
- Kaggle submission, git commit or push.
- Changes to the existing Kaggle pipeline, its features, or `submission.csv`.
- Recommending items never observed before the event's day (catalog membership is unknowable; `Date First Available` disagrees with first observation for 7,660 of 19,547 items).
- Chain-of-thought generation (decode is memory-bound at roughly 273 GB/s; one forward per event is the affordable budget).
- Continual LoRA updates across many time snapshots; one cutoff snapshot only.
- RL training; there is no logged exposure or counterfactual feedback.

## References
`docs/refs/` does not exist in this repository and no Context7 tool is available in this session; official docs pinned by version.

| Topic | Source (`docs/refs/…` or Context7 ID + query) | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| transformers Qwen3 loading, chat template `enable_thinking` | https://huggingface.co/docs/transformers/en/model_doc/qwen3 and model `README.md` in the local Qwen3-14B folder | 5.x | 5.23.0 installed | T4, T5, T6, T7 |
| PEFT LoRA (`LoraConfig`, `get_peft_model`, `PeftModel.from_pretrained`) | https://huggingface.co/docs/peft/en/package_reference/lora | latest release at install time | not installed; T1 installs into `.pydeps` | T4, T6, T7 |
| PyTorch sparse/dense ops, `torch.topk`, SDPA | https://pytorch.org/docs/stable/ | 2.x | 2.14.1+cu130 | T2, T3 |

Version mismatches: PEFT is pinned by T1 to whatever version imports cleanly with transformers 5.23.0; the version goes into the training log.

Proposed `docs/refs/manifest.json` additions: none (no reference pack in this repo).

## Contracts
- Event order: `train.csv` rows sorted by `(timestamp, original row index)`; N = 615,942. No two events of one user share a millisecond (measured).
- Periods by event index: warm-up `[0, 0.6N)`, dev `[0.6N, 0.8N)` (2020-11-23 → 2021-12-06), test `[0.8N, N)` (2021-12-06 → 2023-06-11). LLM training pool `[0.4N, 0.8N)`.
- State refresh: global state (popularity, item counts, co-occurrence, known-item set) updates at each UTC day boundary; user state (history, seen set) updates after each event.
- Candidates for event e: items with at least one event on an earlier UTC day, minus every item the user reviewed before e. An event whose item is unknown counts as a miss and is reported in item bucket `0`.
- Metric: one ground-truth item per event, so Recall@20 = hits / events (micro). Recall@50 is reported for the LLM candidate generator.
- Generator: the B0-B3 setup with the highest dev Recall@20, recorded as `generator` in `results.json`. `base` is its first 20 candidates; LLM arms rerank its first 50. An LLM arm runs a forward only on rows with `gt_rank ≥ 0`; rows with `gt_rank = −1` are misses in every arm and stay in the denominator.
- Buckets: user prior events `0, 1, 2, 3-4, 5-9, 10-19, 20+`; item prior events `0, 1-2, 3-9, 10-49, 50+`.
- Baselines: B0 popularity with no decay; B1 popularity with half-life τ; B2 = cf + λ·pop; B3 = cf + λ·pop + γ·content. Each component is min-max normalized per event over candidates. cf is cosine item-item co-occurrence over the user's last 50 items with recency weight d^r; content is bge-base item embeddings (`artifacts/item_bge.npy`, public encoder over provided metadata) against the user's recency-weighted mean profile. Grid and selection on dev only.
- LLM sample file `runs/stream_llm/stream/llm_samples.jsonl`, one row per sampled event: `event, split ∈ {train_pool, test, test_low}, user, item, ts, hist_n, cands[50]` (generator order), `gt_rank` (−1 if absent), `history: [[item, rating, ts], …]` (all prior events of the user, oldest first).
- Samples (seed 0): `test` 20,000 uniform from the test period; `test_low` every test-period event with 1-4 prior user events (4,882 measured; may overlap `test`); `train_pool` 80,000 uniform from `[0.4N, 0.8N)`, of which only rows with `gt_rank ≥ 0` are written.
- Prompt: Qwen chat template with `enable_thinking=False`; RAG history = all prior events if ≤ 15, else the 5 most recent plus the 10 highest mean bge similarity to the top-10 candidates, shown oldest first with date, rating, item title (≤ 90 chars) and review title (≤ 60 chars); 50 candidates labelled `A`-`Z`, `a`-`x` (all single tokens, verified). Score = logits of the 50 label tokens at the answer position; top-20 by score.
- LoRA: r=16, alpha=32, dropout 0.05 on q,k,v,o,gate,up,down; AdamW lr 1e-4, 30 warm-up steps then cosine; effective batch 16; one epoch; loss = 50-way cross-entropy on label logits; history replaced by "No history is available for this shopper." for 15% of training rows. Training rows are the written `train_pool` rows, shuffled with seed 0, capped at 3,000.
- Prompt freeze: smoke runs and prompt fixes use `train_pool` rows only; the prompt is frozen before any forward on `test` or `test_low`.
- Dependencies: `src/stream_llm.py` prepends the repo's `.pydeps` to `sys.path`, so commands need no `PYTHONPATH`.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | — | authorization: local offline script; persistence: covered by reading the written JSON |
| A2 | AT-02 | AT-03 | authorization: local offline script; persistence: tests use in-memory data |
| A3 | AT-04 | — | authorization: local offline script; failure: a missing adapter fails loudly by design and is not a deliverable |
| A4 | AT-05 | — | authorization: local offline script; boundary: covered by the timestamp assertion inside AT-05 |
| A5 | AT-06 | — | authorization: no access change; failure: none to provoke |
| A6 | AT-07 | — | authorization, persistence, failure: a document |

### AT-01 — baseline stream results
- Requirement: A1
- Preconditions / data: competition data in `~/.cache/kagglehub/competitions/ssu-data-science-amazon-top-k-recommendation`; `artifacts/item_bge.npy`
- Actions: `python -m src.stream_eval --out runs/stream_llm/stream`
- Expected outcome: exit 0; `results.json` has keys `periods`, `selected`, `generator`, `dev`, `test`, `by_user_bucket`, `by_item_bucket`, `by_year`, `test_ci`, `hindsight`; `by_user_bucket` and `by_item_bucket` each have scopes `warmup`, `dev`, `test`; each of B0-B3 has a test Recall@20 in [0, 1]; `periods.counts` sums to 615,942; `test_ci` has the four named pairs
- Verification: `python -c` reading the JSON and asserting the keys and the count sum
- Owners: implementer main; executor main
- Evidence required: the assertion output and the printed test Recall@20 table

### AT-02 — no future information
- Requirement: A2
- Preconditions / data: synthetic stream in the test: 8 users, 12 items, 60 events over 10 days
- Actions: `pytest tests/test_stream_eval.py -k future`
- Expected outcome: for each cut k, the top-20 lists of events 0..k are identical before and after randomizing every event after k
- Verification: pytest exit status
- Owners: implementer main; executor main
- Evidence required: pytest summary line

### AT-03 — candidate rules hold
- Requirement: A2
- Preconditions / data: the same synthetic stream
- Actions: `pytest tests/test_stream_eval.py -k candidates`
- Expected outcome: no list contains an item first seen on or after the event's day, or an item the user reviewed earlier
- Verification: pytest exit status
- Owners: implementer main; executor main
- Evidence required: pytest summary line

### AT-04 — LLM arms on fixed samples
- Requirement: A3
- Preconditions / data: `llm_samples.jsonl` from AT-01; adapter from AT-05
- Actions: `python -m src.stream_llm eval --arm zeroshot`, `--arm lora`, `--arm lora_nohist`, then `python -m src.stream_llm report`
- Expected outcome: `runs/stream_llm/llm/results.json` lists base, zeroshot, lora, lora_nohist for `test` and `test_low` with recall, hits, n, the bootstrap interval of the arm minus base, and user-bucket recall; n is 20,000 for `test` and 4,882 for `test_low`
- Verification: `python -c` reading the JSON
- Owners: implementer main; executor main
- Evidence required: printed table of arms and intervals

### AT-05 — training respects time
- Requirement: A4
- Preconditions / data: `llm_samples.jsonl`
- Actions: `python -m src.stream_llm train`
- Expected outcome: exit 0; `runs/stream_llm/llm/train_log.json` has `max_train_ts` < `test_start_ts`, a loss list, the PEFT version and the adapter path; the adapter directory loads with `PeftModel.from_pretrained`
- Verification: `python -c` comparing the two timestamps; AT-04 loading the adapter
- Owners: implementer main; executor main
- Evidence required: the comparison output and the first/last loss values

### AT-06 — disk and environment unchanged
- Requirement: A5
- Preconditions / data: `runs/stream_llm/env_before.txt`, written at the start of T1, holding `pip list --format=freeze` of the Conda base env and `df -B1 /`
- Actions: `du -sh runs/stream_llm .pydeps`; diff of the current `pip list --format=freeze` against the list in `env_before.txt`
- Expected outcome: total ≤ 2 GB; no difference in the Conda package list
- Verification: the two commands
- Owners: implementer main; executor main
- Evidence required: command output

### AT-07 — report readable
- Requirement: A6
- Preconditions / data: AT-01 and AT-04 outputs
- Actions: read `runs/stream_llm/REPORT.md`
- Expected outcome: contains the protocol, baseline tables by period, user bucket, item bucket and year, LLM arms with intervals, design choices with reasons, limitations (including Qwen3 pretraining data newer than the test period and the dataset's 12-event minimum per user)
- Verification: compare these five numbers in the report with the JSON files: test Recall@20 of B0, B1, B2 and B3 from `stream/results.json`, and the `test` interval of lora minus base from `llm/results.json`
- Owners: implementer main; executor main
- Evidence required: the five matched numbers

### Execution record
Candidate: cand-20261120-1214

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | python -m src.stream_eval exit 0 (608 s); key/scope/count/pair assertions pass; test Recall@20 B0 0.0250 B1 0.0332 B2 0.0373 B3 0.0460 | — |
| AT-02 | PASS | pytest tests/test_stream_eval.py → 4 passed (future-event tests pass for both configs; fail on the score-after-update mutant) | — |
| AT-03 | PASS | pytest tests/test_stream_eval.py → 4 passed (candidate tests pass; fail on the seen-mask-dropped mutant) | — |
| AT-04 | PASS | llm/results.json: test n=20000, test_low n=4882; base/zeroshot/lora/lora_nohist each with hits, recall20, minus_base interval, by_user_bucket | — |
| AT-05 | PASS | train_log.json max_train_ts 1638739008375 < test_start_ts 1638765396375; losses first 12.6291 last 4.0938; peft 0.22.0; adapter loaded by lora eval | — |
| AT-06 | PASS | du: runs/stream_llm 272M + .pydeps 12M = 294,545,301 bytes; pip freeze diff vs env_before.txt empty | — |
| AT-07 | PASS | REPORT.md test row B0 0.0250 B1 0.0332 B2 0.0373 B3 0.0460 and lora minus base +0.0031 [+0.0019, +0.0043] equal the JSON values (script check) | — |

## Tasks
### Phase 1: stream baselines
- [x] T1 Record `runs/stream_llm/env_before.txt`, then install PEFT and accelerate into repo-local `.pydeps` with `--no-deps`; ignore `.pydeps/` in git
  - files: `.gitignore`, `runs/stream_llm/env_before.txt`
  - scenarios: AT-06
  - refs: PEFT LoRA
  - check: `PYTHONPATH=.pydeps python -c "import peft, accelerate"` and an unchanged Conda `pip list`
  - evidence: pip install --no-deps --target .pydeps peft accelerate → peft 0.22.0, accelerate 1.16.0, no missing deps, 12M; Conda pip freeze diff vs env_before.txt empty
- [x] T2 Stream engine with daily global refresh, per-event user state, B0-B3 scoring, tests
  - files: `src/stream_eval.py`, `tests/test_stream_eval.py`
  - scenarios: AT-02, AT-03
  - refs: PyTorch
  - check: `pytest tests/test_stream_eval.py`
  - evidence: pytest tests/test_stream_eval.py → 4 passed; ruff clean; mutants (score after daily update, seen mask dropped) fail the tests
- [x] T3 Full run: dev grid, selection, final pass, aggregates, bootstrap, LLM sample export
  - files: `src/stream_eval.py`
  - scenarios: AT-01
  - refs: PyTorch
  - check: AT-01
  - evidence: python -m src.stream_eval → 608 s; AT-01 assertions pass; test Recall@20 B0 0.0250, B1 0.0332, B2 0.0373, B3 0.0460 (generator B3, d=0.6 interior after two dev-only grid extensions, see Changes)

### Phase 2: Qwen3-14B + LoRA + RAG
- [x] T4 Prompt builder with RAG retrieval, label scoring, train and eval commands, smoke on 8 rows
  - files: `src/stream_llm.py`
  - scenarios: AT-04, AT-05
  - refs: transformers Qwen3 loading, PEFT LoRA
  - check: `python -m src.stream_llm eval --arm zeroshot --split train_pool --limit 8` and `python -m src.stream_llm train --limit 16 --dry-out` finish
  - evidence: eval --arm zeroshot --split train_pool --limit 96 → exit 0, 0.75 s/row, prompt tokens mean 1479 max 1935, hit@20 on positives base 0.625 raw 0.615 cal 0.458; train --limit 16 --dry-out → exit 0, loss 12.63, adapter 246 MB (deleted after check). Prompt frozen here.
- [x] T5 Zero-shot arm on `test` and `test_low`
  - files: `src/stream_llm.py`
  - scenarios: AT-04
  - refs: transformers Qwen3 loading
  - check: `runs/stream_llm/llm/zeroshot.npz` has one row per `test` and `test_low` sample
  - evidence: eval --arm zeroshot → 1,833 scored of 24,882 rows in 1,435 s; test recall@20 0.0441 vs base 0.0469
- [x] T6 LoRA training on the time-bounded pool
  - files: `src/stream_llm.py`
  - scenarios: AT-05
  - refs: PEFT LoRA
  - check: AT-05
  - evidence: train → 3,000 rows, 188 steps, 13,832 s; loss 12.63 → 3.57-3.77 plateau; max_train_ts 1638739008375 < test_start_ts 1638765396375; peft 0.22.0
- [x] T7 LoRA arms with and without history; LLM report JSON
  - files: `src/stream_llm.py`
  - scenarios: AT-04
  - refs: PEFT LoRA
  - check: AT-04
  - evidence: eval --arm lora (2,604 s) and lora_nohist (1,758 s); report → test lora 0.0500, +0.0031 [+0.0019, +0.0043] vs base

### Phase 3: report
- [x] T8 Write the report and run every scenario
  - files: `runs/stream_llm/REPORT.md`
  - scenarios: AT-06, AT-07
  - check: AT-06, AT-07
  - evidence: runs/stream_llm/REPORT.md written; AT-06 and AT-07 pass

## Verification
- Build / lint / typecheck: `ruff check src/stream_eval.py src/stream_llm.py tests/test_stream_eval.py`
- Tests: `pytest tests/test_stream_eval.py`
- Smoke: AT-01 end to end on the real data, then `python -m src.stream_llm eval --arm zeroshot --split train_pool --limit 8`

Results (filled during run):
- `ruff check src/stream_eval.py src/stream_llm.py tests/test_stream_eval.py` → All checks passed
- `pytest tests/test_stream_eval.py` → 4 passed
- Smoke: `python -m src.stream_eval` → exit 0, 608 s; `python -m src.stream_llm eval --arm zeroshot --split train_pool --limit 96` → exit 0, 96 rows in 72 s
- Full: `runs/stream_llm/run_llm.sh` → zeroshot, train, lora, lora_nohist, report all exit 0 in 20,193 s

## Risks and open questions
- Measured cost: Qwen3-14B bf16 forward 2,150 tokens/s, a 2,048-token training step 3.3 s, peak 29.9 GiB. Forwards run only on rows with `gt_rank ≥ 0` (expected 5-15% of eval rows), so about 2,000-4,000 forwards per arm (~1 h) plus 3,000 training rows (~2.7 h). — recommended: keep the caps; halve `test` if the gt-in-top-50 rate exceeds 20%.
- Another user's GPU job could share the GB10 and its unified memory. — recommended: check free memory before each GPU step; wait rather than co-run if free memory is below 45 GiB.
- Root filesystem has 3.8 GB free and is shared. — recommended: write only small arrays and one adapter (~260 MB); check free space before training and abort if below 1.5 GB.
- Test-period users are mostly warm (95% have 5+ prior events), so test numbers say little about cold users. — recommended: report warm-up buckets with the `hindsight` label and add the `test_low` LLM sample.
- Qwen3's pretraining data is newer than the test period, so L1 and L2 may already know which items became popular; D1 fixes the model. — recommended: state it as a limitation; compare L3 (no history) with `base` on the same rows to see how much comes from item knowledge rather than the user's history.
- The dataset keeps only users with 12+ events, so every cold user is certain to become active later. — recommended: state it as a limitation of the cold-start numbers.

## Plan review
- Round 1 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 8527ec9940a4 — verdict: REVISE
  - F1 [B3] A1 reported breakdowns on dev/test only while cold events sit in warm-up; warm-up settings would be hindsight-tuned — status: fixed (A1 and AT-01 add warm-up scopes with a `hindsight` label; Goal claims leak-free only for dev and test)
  - F2 [B2] generator and base undefined — status: fixed (Contracts line on generator, base and gt_rank −1 rows)
  - F3 [B5] AT-06 needed a pre-T1 environment snapshot with no task or path — status: fixed (T1 writes `runs/stream_llm/env_before.txt`)
  - F4 [B2] AT-07 spot-check numbers unnamed — status: fixed (five numbers named)
  - Non-blocking notes adopted: train pool enlarged to 80,000 with only gt-in-top-50 rows written; forwards only on gt-in-top-50 rows with larger eval samples; two limitations added; bootstrap pairs named and user-clustered; `.pydeps` on `sys.path`; prompt frozen on `train_pool` before test forwards
- Round 2 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 08a2deae3aec — verdict: REVISE
  - F5 [B4] `test_low` count 5,372 included 0-history events; 1-4 gives 4,882 — status: fixed (Contracts and AT-04 say 4,882)
  - F6 [B3] Verification smoke ran eval on test rows before the prompt freeze — status: fixed (`--split train_pool` added)
  - Non-blocking notes adopted: T1 files list `env_before.txt`; L3 compared with `base` on the same rows; AT-01 key list names `periods`
- Round 3 — reviewer: reviewer (anthropic/claude-opus-5-5, effort default) — mode: independent — digest: 4159d0784f7f — verdict: PASS

## Changes
- 2026-11-20 T3: first run picked λ=1 and γ=1, the largest values in the grid, and dev Recall@20 rose monotonically in both (B3 0.0375, B2 0.0288 < B1 0.0296). Grid extended to λ ∈ {0.1, 0.3, 1, 3, 10, 30}, γ ∈ {0, 0.3, 1, 3, 10}, d ∈ {1.0, 0.9, 0.8}; selection stays dev-only and no LLM step had run. First-run log kept at `runs/stream_llm/stream_run1.log`.
- 2026-11-20 T3: second run selected λ=10, γ=3 (interior) but d=0.8, the smallest value, with dev Recall@20 rising as d fell (1.0 0.0452, 0.9 0.0483, 0.8 0.0503). d grid extended to {1.0, 0.9, 0.8, 0.7, 0.6, 0.5}; this is the last extension, and an edge pick after it is reported as such. Second-run log kept at `runs/stream_llm/stream_run2.log`.
- 2026-11-20 T3 result: third run picked d=0.6 (interior; 0.5 scored 0.05059 vs 0.05118).
- 2026-11-20 T4: the memory guard read `torch.cuda.mem_get_info`, which on the unified-memory GB10 reports MemFree (40 GiB) and excludes 74 GiB of reclaimable page cache, so the first smoke waited 30 min. The guard now reads MemAvailable from `/proc/meminfo`.
- 2026-11-20 T4: zero-shot smoke on 8 `train_pool` rows put the lowercase labels `a`-`x` about 4 nats below `A`-`Z` (mean label log-softmax −18.8 vs −14.9), so true items in positions 26-49 ranked last. Added a secondary scoring per arm: subtract the label prior measured on four content-free prompts (no history, every title "N/A"; Zhao et al. 2021). Raw label logits stay the primary score in A3; each arm also reports `<arm>_cal`. Eval logits are now saved as float32 so ties are not created by rounding.
