---
title: Handoff 서버 실험 최신화
slug: handoff-refresh
status: done
created: 2026-11-17
tier: base
review: passed
---

# Handoff 서버 실험 최신화

## Request
> handoff에 들어있는 모든 자료를 확인하고 현재 최신 실험까지 확인해서 최신화해줘.

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | handoff 전체 자료를 확인하고 최신 서버 실험까지 반영한다. | 2026-11-17 사용자 요청 |

## Goal
다음 담당자가 handoff만 읽어도 과거 Mac 기록, 현재 서버 제출본, 최신 미채택 실험과 남은 작업을 구분하고 원본 근거를 찾을 수 있다.

## Acceptance criteria
- [x] A1 handoff의 기존 23개 파일 전체를 읽거나 구조적으로 전수 검사하고, 역사적 기록의 범위와 현재 서버와의 차이를 기록한다.
- [x] A2 현재 선택된 ordering 모델, 제출 파일 SHA256, 사용자 보고 Public 0.07931, control·ordering·shuffled·E1 결과와 최신 hillclimb 미채택 사유를 실제 JSON·로그와 일치시킨다.
- [x] A3 재개 안내는 Conda·서버 단독 입력 재구성을 따르고, 과거 72/127 전송 장애와 .venv 명령을 현재 필수 절차로 제시하지 않는다. 과거 원본과 현재 근거의 경계, 검증 범위 및 미확인 사항을 명시한다.

## Won't
- 새 학습, 환경 설치, 모델 다운로드, Kaggle 제출·최종 선택 변경, Release 업로드, commit/push를 하지 않는다.
- 과거 원본 기록을 새 서버 결과로 덮어쓰거나 과거 검토 PASS를 이번 갱신 검토로 재사용하지 않는다.
- AGENTS.md의 Qwen/Qwen3-14B + LoRA + RAG 후속 구상을 실행하지 않는다.
- Public 점수나 실험 성능을 재측정하지 않는다. 저장된 실험 산출물과 제출 파일의 무결성만 확인한다.

## References
| Topic | Source | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| 저장소 제약 | AGENTS.md | 현 작업공간 | 현 작업공간 | T1,T2,T3 |
| 과거 인수인계 | handoff/ 전체 23개 파일 | 2026-11-17 Mac 스냅샷 | 보존 대상 | T1,T2,T3 |
| 서버 실행·검증 | README.md, docs/GPU_RUNBOOK.md, docs/GPU_VERIFICATION.md, refine-logs/EXPERIMENT_TRACKER.md | 2026-11-17 | 현 작업공간 | T1,T2,T3 |
| 실제 서버 결과 | runs/gpu_ladder/pipeline/, runs/gpu_ladder/stack/, runs/gpu_ladder/hillclimb_07931/ | 저장된 JSON·로그 | 현 작업공간 | T1,T2,T3 |
| 미래 실험 경계 | AGENTS.md | Qwen/Qwen3-14B 텍스트 모델 | 미실행 | T2 |

Version mismatches: 이전 handoff는 Python 3.12 .venv 및 Release 전송 경로다. 현재 문서는 Conda Python 3.13.9·GB10·원데이터 재구성 경로다. 현재 상태와 과거 이력을 분리한다.

Proposed docs/refs/manifest.json additions: 없음. 라이브러리 API나 모델 코드를 변경하지 않는다.

## Contracts
- 기존 RESULTS_RAW.jsonl, LOGS_RAW.jsonl, METRICS.csv와 과거 제출 01~41의 수치·해시는 역사적 근거로 보존한다.
- 원본과 같은 경로를 쓰는 현재 서버 결과는 별도 SERVER_EVIDENCE.jsonl에 source, bytes, sha256, data 또는 text로 보존한다. 과거 결과와 섞어 같은 실행으로 취급하지 않는다.
- 현재 제출본은 submission.csv 및 submissions/ordering_rank411.csv다. 두 파일의 SHA256과 pipeline/submission.json을 비교한다.
- 0.07931은 사용자 보고임을 유지한다. 리더보드 순위·제출 횟수·마감·공식 원문은 저장된 관측 시각을 명시하고 오늘 재조회했다고 주장하지 않는다.
- 변경 경로는 plan/handoff-refresh.md, plan/ACTIVE, handoff/ 내부다. 코드·학습 산출물·원본 제출 파일을 변경하지 않는다.
- historical SNAPSHOT.sha256는 과거 패키지의 checksum으로 보존한다. 현재 handoff의 checksum은 별도 CURRENT_SNAPSHOT.sha256로 제공하며 자신은 제외한다.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | 과거 JSON Pointer 전수 대조·원본 부재와 변경 구분 | 모델 재실행은 문서 정리 범위 밖 |
| A2 | AT-02 | 거부된 export와 기존 CSV 불변성 | 새 성능 실험·Kaggle 제출 없음 |
| A3 | AT-03 | 현재·과거 provenance 분리 및 경로 검증 | 계정 설정·서버 변경 없음 |

### AT-01 — 전체 자료와 역사적 근거 보존
- Requirement: A1
- Preconditions / data: handoff 기존 23개 파일, 840 JSON, 378 로그, 5,437 metric 행, 41 제출 행, 1,327 근거 경로, 1,590 snapshot 행.
- Actions: 전체 문서·원문을 읽고 CSV·JSON·JSONL·checksum을 전수 파싱한다. metric의 JSON Pointer를 원본 보관 JSON과 대조한다. 현 파일과 역사적 해시가 다른 경우 변경·부재를 구분한다.
- Expected outcome: 모든 입력 파일의 확인 결과가 남고 과거 metric·원본 내용·제출 01~41의 수치와 해시가 보존된다. 없는 과거 파일을 현재 검증 성공으로 표시하지 않는다.
- Verification: 읽기 전용 Python 구조·숫자·해시 대조 및 역사적 문서 검토 보고.
- Owners: implementer main; executor main
- Evidence required: 전수 검사 개수·오류·역사적 경로 존재 상태를 handoff/VERIFICATION.json에 기록.

### AT-02 — 최신 결과와 현재 제출본 일치
- Requirement: A2
- Preconditions / data: pipeline selection/submission, stack validation, hillclimb search/confirmation/export, 두 현재 CSV.
- Actions: JSON에서 수치·게이트·레시피를 읽고 문서·현재 레시피와 비교한다. 두 CSV를 SHA256 대조하고 기존 제출 validator로 검사한다. 새 SERVER_EVIDENCE.jsonl의 모든 source hash·data/text를 실제 파일과 비교한다.
- Expected outcome: control 8993, ordering 9298, shuffled 8987, E1 9018을 혼합 적중으로 표기한다. hillclimb 전체 +18, seed 최저 -28, not_promoted 및 new_csv null을 기록한다. 현재 CSV 두 개와 receipt hash가 같고 validator가 OK를 출력한다.
- Verification: python -m src.validate_submission submission.csv 및 JSON·해시 읽기 전용 비교.
- Owners: implementer main; executor main
- Evidence required: 값과 출처, CSV validator 출력, 새 evidence snapshot 일치 개수.

### AT-03 — 현재 재개 절차와 스냅샷 일관성
- Requirement: A3
- Preconditions / data: 갱신한 README, CONTINUE_ON_SERVER, LIVE_STATUS, ACCESS_LIMITS, INCUMBENT_RECIPE, EVIDENCE_SCOPE, TRANSFER_STATUS, REVIEW 및 최신 실험 해설.
- Actions: 현재 명령을 README·GPU_RUNBOOK과 비교한다. 링크·현재 근거 경로·JSON/CSV 파싱과 handoff/CURRENT_SNAPSHOT.sha256 검사를 실행한다.
- Expected outcome: 과거 전송 문제는 현재 차단 요인이 아니다. .venv 설치나 기존 historical CSV 강제 재현을 기본 절차로 요구하지 않는다. E2~E4와 Qwen3-14B 구상은 미실행이며 새로운 승인 없이 실행하지 않는다. 현재 snapshot checksum이 모두 맞는다.
- Verification: 읽기 전용 링크·경로·명령 대조, sha256sum -c handoff/CURRENT_SNAPSHOT.sha256.
- Owners: implementer main; executor main
- Evidence required: 명령 대조 결과·checksum 개수·미확인 외부 사실 목록.

### Execution record
Candidate: handoff-server-20261117

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | All 23 original files covered; 840 JSON, 378 logs, 5437 metric pointers parsed and compared. 41 historic submission rows preserved except scoped #41 note; 11 raw archive/source files byte-identical. Missing and regenerated historic source paths explicitly classified. | — |
| AT-02 | PASS | 439 source snapshots match; deployed 106 features and numeric tables match JSON; ordering 9298 and hillclimb 9316/+18/not_promoted remain separate. submission validator prints OK; original root and rank411 CSV hashes equal receipt 440c05a8... and are unchanged. | — |
| AT-03 | PASS | Conda/raw-data procedure replaces obsolete transfer prerequisites. Missing scratch and 66 dangling links documented without recovery. 48 local links and 2 shell syntax blocks pass; sha256sum -c handoff/CURRENT_SNAPSHOT.sha256 returns 24 OK; checksum 6564f96ba9488ad27630e288c52dbab185472763d20fd146e37706883db77028. | — |

## Tasks
### Phase 1: 근거 정리와 문서 갱신
- [x] T1 전체 자료의 확인 범위를 기록하고 최신 서버 근거 스냅샷을 추가한다.
  - files: `handoff/SERVER_EVIDENCE.jsonl`, `handoff/EVIDENCE_SCOPE.json`
  - scenarios: AT-01, AT-02
  - refs: 과거 인수인계, 실제 서버 결과
  - check: 기존 장부 전수 파싱·JSON Pointer 대조 및 현재 source와 snapshot 일치 검사.
  - evidence: Read all 23 existing handoff files via full document review and structured scan. All 5437 historical metric pointers, 378 embedded log hashes, 1218 index metadata joins and 439 current source/data/text snapshots match; historical source availability recorded separately.
- [x] T2 현재 상태·실험 해설·레시피·제출 장부·재개 절차를 갱신한다.
  - files: `handoff/README.md`, `handoff/CONTINUE_ON_SERVER.md`, `handoff/EXPERIMENTS_EARLY.md`, `handoff/EXPERIMENTS_RECENT.md`, `handoff/SUBMISSIONS.csv`, `handoff/INCUMBENT_RECIPE.json`, `handoff/LIVE_STATUS.json`, `handoff/ACCESS_LIMITS.json`, `handoff/TRANSFER_STATUS.json`
  - scenarios: AT-01, AT-02, AT-03
  - refs: 저장소 제약, 서버 실행·검증, 미래 실험 경계
  - check: 현재 source의 주요 수치·게이트·SHA256 대조, 기존 41개 CSV 행 수치·해시 보존.
  - evidence: All 41 historical submission rows preserve every field except the explicitly historical #41 note; two server artifacts added. 106 recipe features and model parameters match deployment spec. Four stack, three Cat-fraction, six ranking and three confirmation table rows match saved JSON. Eleven original archive/source files unchanged. Submission validator prints OK.
### Phase 2: 검증과 인계
- [x] T3 문서·원본·제출 파일을 검증하고 현재 범위의 검증 기록과 checksum을 남긴다.
  - files: `handoff/VERIFICATION.json`, `handoff/REVIEW.md`, `handoff/CURRENT_SNAPSHOT.sha256`
  - scenarios: AT-01, AT-02, AT-03
  - refs: 과거 인수인계, 서버 실행·검증, 실제 서버 결과
  - check: python -m src.validate_submission submission.csv; 현재 근거·링크·checksum 검증.
  - evidence: Existing submission validator exit 0 OK. Historical values and current source snapshots match. 48 local links, Markdown tables and 2 shell blocks pass; CURRENT_SNAPSHOT.sha256 verifies all 24 handoff files. Detailed scope and known missing scratch are recorded in handoff/VERIFICATION.json.

## Verification
- Build / lint / typecheck: 해당 없음. 모델·프로덕션 코드 변경 없음.
- Tests: 읽기 전용 Python으로 기존 JSONL/CSV 전체 파싱, JSON Pointer, source hash, recipe 및 장부 보존 대조.
- Smoke: python -m src.validate_submission submission.csv; 두 CSV와 receipt SHA256 동일성; sha256sum -c handoff/CURRENT_SNAPSHOT.sha256.

Results (filled during run):
- 기존 handoff 23개 파일 전체 확인. 과거 JSON 840개·로그 378개·metric 5,437개 전수 파싱과 JSON Pointer·로그 해시·index join 대조 통과.
- 현재 서버 근거 439개를 source hash 및 data/text와 대조해 일치 확인. 과거 원본·출처 파일 11개는 바이트 불변.
- 과거 제출 41행은 #41의 역사 범위 설명만 고쳤고 나머지 모든 칼럼을 보존했다. 현재 rank411·rank111 2행을 추가했다.
- 106개 특징과 학습 파라미터는 deployment spec과 일치한다. 스택 4행·Cat 비중 3행·rank 탐색 6행·확인 3행 수치가 실제 JSON과 일치한다.
- `python -B -m src.validate_submission submission.csv` exit 0, `OK`. root CSV·ordering_rank411·pipeline receipt의 SHA256이 모두 440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5다.
- 로컬 Markdown 링크 48개와 표 열 수 검사 통과. shell 블록 2개는 `bash -n`으로 문법만 검사했다.
- `sha256sum -c handoff/CURRENT_SNAPSHOT.sha256` exit 0, 24개 모두 OK. manifest SHA256은 6564f96ba9488ad27630e288c52dbab185472763d20fd146e37706883db77028이다.
- 모델 재학습·성능 재평가·Kaggle 조회·제출·다운로드·캐시 복구·commit/push는 실행하지 않았다.

## Risks and open questions
- 과거 경로가 현재 서버에서 없거나 같은 경로의 내용이 바뀌었다. 원본 JSONL을 보존하고 현재 근거에 별도 스냅샷 이름을 사용한다.
- 새 리더보드·최종 선택은 확인하지 않았다. 저장된 공개 페이지 관측과 사용자 보고를 구분하며 최종 선택은 UNKNOWN으로 유지한다.
- 현재 /dev/shm/amazon-topk-azlcujj9가 없고 dangling symlink 66개가 있다. 실행 결과와 CSV는 남아 있으나 pipeline 재개에는 별도 복구·재구성 작업이 필요하다. 원인은 확인하지 않았다.

## Plan review
- Round 1 — reviewer: RefreshPlanReview (reviewer route; runtime model metadata not exposed) — mode: independent — digest: 0c1e787ed2be — verdict: PASS
- Nonblocking note: 현재 scratch 디렉터리 부재와 dangling symlink 66개를 이미 존재하는 재개 차단 요인으로 기록한다. 복구나 학습 실행은 범위 밖이다.

## Changes
- 사용자가 승인 form에서 문서·근거 자료 갱신과 검증을 승인했다.
- 전체 조사에서 과거 문서의 반올림·비교 기준·CatBoost validation/deployment 행 수 혼동을 발견해 원본에 맞췄다. 실험 결과·채택 결정은 바꾸지 않았다.
- scratch 부재가 이미 발생한 상태임을 확인해 미래 위험 대신 현재 재개 제한으로 기록했다. 복구·삭제·새 실험은 추가하지 않았다.
