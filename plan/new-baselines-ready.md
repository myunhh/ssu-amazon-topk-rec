---
title: Prepare isolated ItemKNN, TGH and SASRec comparisons
slug: new-baselines-ready
status: done
created: 2026-11-17
tier: base
review: passed
---

# 새 기준선 준비: CF ItemKNN · TGH · SASRec

## Request
> 여기 조사된 것들 중에 현재 해본것과 안해본것 해보면 좋을것 분류해서 정리해줘

> 계획 및 구현까지 완료해두면,다른 작업 세션이 끝나면 내가 실행하도록 말해줄게

사용자는 범위 질문에서 다음 선택을 승인했다.
> 새 비교 실험: CF ItemKNN·TGH·SASRec을 별도 경로에 준비. 기존 세션의 코드·계획은 변경하지 않음

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | CF ItemKNN, TGH, SASRec 세 계열의 독립 비교 도구를 준비한다. | 범위 질문의 new_baselines 선택 |
| D2 | 실제 대회 데이터 학습·실험·제출 실행은 사용자가 나중에 별도로 지시한다. | 사용자의 실행 보류 요청 |
| D3 | 기존 후보 확장 세션과 쓰기 경로를 분리한다. plan/ACTIVE와 cf-candidate-upgrade 계획을 수정하지 않는다. | 범위 질문의 기존 세션 불변 조건 |
| D4 | 작은 합성 데이터의 CPU 단위검사와 CLI smoke만 이번 구현 검증에 사용한다. | 실행 보류 범위와 함께 제시한 구현 검증 방침 |

## Goal
현재 파이프라인을 바꾸지 않고, 사용자가 나중에 CF ItemKNN·TGH·SASRec을 동일 분할·전체 카탈로그에서 평가하거나 별도 Top20 CSV를 생성할 수 있는 실제 동작 코드를 준비한다. 이번 완료는 구현 준비 완료이며 실제 성능 개선 확인이 아니다.

## Acceptance criteria
- [x] A1 독립 CLI가 명시적 evaluate/export 명령에서만 모델을 실행하고 기존 코드·계획·제출본을 쓰지 않는다.
- [x] A2 CF ItemKNN이 관측 interaction의 cosine 공동구매 유사도로 미관측 후보를 추천하고 대각선·자기 관측 상품을 제외한다.
- [x] A3 TGH-1/TGH-2의 directed transition rings와 semantic/edge 점수를 구현하고 기존 BGE 임베딩 사용·seen 제외·Top20 예산 변경을 명시한다.
- [x] A4 SASRec이 causal self-attention·위치 embedding·다음 상품 positive/negative BCE로 학습하고 저장한 모델의 예측을 CPU에서 재현한다.
- [x] A5 동일 random20% split의 capped micro Recall@20·NDCG@20·후보 oracle를 구분하고, export는 유효한 미관측 고유 상품 CSV를 별도 출력한다.
- [x] A6 실제 대회 실험을 실행하지 않은 상태로 합성 CPU 검증 증거와 사용자가 나중에 실행할 명령을 남긴다.

## Won't
- 기존 src/gpu/, src/rerank.py, src/train.py, scripts/, tests/test_candidate_upgrade.py, plan/ACTIVE, plan/cf-candidate-upgrade.md 변경.
- GPU 작업, 실제 대회 데이터에 대한 모델 fit/evaluate/export, tmux 시작, 자동 큐·예약 작업.
- 외부 데이터·모델 다운로드, 패키지 설치, 외부 API를 통한 추론, Kaggle 업로드, commit/push.
- HSTU, ULTRA-HSTU, TIGER, DIGER, GLASS, LC-Rec, OneRec 또는 Qwen 추가.
- 새 후보를 현재 리랭커에 자동 연결하거나 새 모델의 성능 향상을 주장.

## References
| Topic | Source | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| R1 데이터·분할 | src/data.py: Histories, split_random, split_temporal, N_USERS, N_ITEMS | 현재 읽은 구현 | NumPy 2.3.5, pandas 3.1.1 | T1, T3 |
| R2 평가 | src/metrics.py: recall_at_k, ndcg_at_k; handoff/README.md | capped micro Recall@20 | 현재 프로젝트 | T1, T3 |
| R3 TGH | https://github.com/haoyuhan1/GraphRec/blob/2db502a1c7b6eb31452ace1cdf40953cd2a0a05e/src/tgh.py ; 같은 revision README | 2db502a1c7b6eb31452ace1cdf40953cd2a0a05e | 독립 재구현, 소스 복사·vendor 없음 | T2 |
| R4 SASRec | https://github.com/kang205/SASRec/blob/e3738967fddab206d6eeb4fda433e7a7034dd8b1/model.py ; 같은 revision modules.py | e3738967fddab206d6eeb4fda433e7a7034dd8b1 | PyTorch 재구현, TF 의존성 추가 없음 | T2 |
| R5 PyTorch | https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html | 2.14 | 2.14.1+cu130 | T2 |
| R6 SciPy | https://docs.scipy.org/doc/scipy-1.16.0/reference/generated/scipy.sparse.csr_matrix.html | 1.16.0 (1.16.3 문서 URL 404) | 1.16.3 | T1, T2 |
| R7 임베딩 | artifacts/item_bge_large_rich.npy.prepare.json; src/encode_large.py rich_text | BAAI/bge-large-en-v1.5 d4aa6901d3a41ba39fb536a557fa166f842b0e09 | 기존 19547×1024, 상품 메타텍스트만 | T2, T3 |

새 API 의존성은 추가하지 않는다. SciPy patch 버전 차이는 설치된 환경의 CPU 동작 검사로 확인한다. docs/refs와 Context7는 이 저장소/도구에 없으므로 확인한 공식 문서와 기존 API를 사용한다.

## Contracts

### 격리와 설계 선택
- 쓰기는 src/new_baselines/, tests/test_new_baselines.py, docs/NEW_BASELINES.md 및 이 계획으로 한정한다. 실행 시에는 사용자가 지정한 새 output 디렉터리만 만든다.
- 계획 도구는 항상 `--plan plan/new-baselines-ready.md`를 지정한다. plan/ACTIVE를 새 계획으로 교체하지 않는다. 설치된 plan-loop의 _active_file은 slug가 일치할 때만 ACTIVE를 삭제함을 확인했다.
- 기존 파이프라인에 model switch를 추가하는 안은 공유 writer 충돌 때문에 제외한다. 완전 별도 데이터/평가 체계 복사는 분할 drift 때문에 제외한다. 독립 모델·CLI가 기존 src.data/src.metrics의 안정된 read-only API를 재사용하는 안을 선택한다.

### 모듈과 API
- `src/new_baselines/common.py`: 입력 검사, 관측 Histories, deterministic unseen TopK, provenance 및 평가 산술. `rank_unseen(scores, seen, k)`는 score 내림차순/item_id 오름차순을 사용한다.
- `src/new_baselines/graph.py`: `ItemKNN(histories, n_items, neighbors=100, shrink=0)` 및 `TGH(histories, embeddings, variant, alpha=0.5)`; 두 모델은 `recommend(users, k)`를 제공한다.
- `src/new_baselines/sasrec.py`: `SASRecConfig`, `SASRec`, 관측 이력만 받는 fit 및 저장/로드. 외부 item ID는 0-based, 내부에서는 +1하고 0을 padding으로 예약한다.
- `src/new_baselines/__main__.py`: evaluate/export CLI, 모델 선택, output ownership, 예측 배열·JSON·CSV 저장. `__init__.py`는 import side effect가 없다.

### 입력과 비교 프로토콜
- 입력: 기존 로컬 train.csv(user_id,item_id,rating,timestamp), export용 test.csv(user_id), TGH용 명시적 .npy 임베딩. 네트워크 호출은 없다.
- 기본 n_users=36043, n_items=19547. 합성검사용으로만 CLI 인자에서 크기 변경 가능. 범위 밖 ID, 중복 interaction, 비유한 시각/임베딩, 잘못된 shape는 명시적 오류다.
- evaluate는 src.data.split의 random20%, seed0를 기본값으로 사용한다. temporal은 별도 선택이며 결과에 구분해 기록한다. 모델은 관측 부분만 받는다. hidden GT는 평가 함수에서만 사용한다.
- SASRec은 사전에 고정한 epoch 수만 학습한다. 평가 정답으로 epoch·hyperparameter를 고르지 않는다. 초기 기본값은 d64, 2 blocks, 2 heads, maxlen50, dropout0.2, batch256, Adam lr0.001/beta2=0.98, 50 epochs, model seed0다. 이는 최적화된 설정이나 논문 점수 재현 주장이 아니다.
- 모든 모델은 전체 카탈로그에서 seen을 제외한다. 사용자별 미관측 상품 수가 k보다 적으면 오류로 종료하고 잘못된 TopK를 만들지 않는다. 빈 이력은 관측 데이터의 popularity로 처리하고 이를 문서화한다.

### 알고리즘 경계
- ItemKNN: binary X, C=X.T@X, S_ij=C_ij/(sqrt(C_ii*C_jj)+shrink), diagonal0, source item별 양의 top-neighbors, score=X@S. Gram은 블록별로 구성해 전체 dense item×item 행렬을 유지하지 않는다.
- TGH: 시간순 관측 이력의 연속 쌍으로 directed edge count를 구성한다. BFS의 정확한 hop rings를 bounded cache로 계산한다. ring 내부 점수는 anchor cosine + 첫 ring에만 alpha*log1p(count)/row_max다.
- TGH-1 Top20 예산은 14/4/2, TGH-2는 마지막 상품 10/2와 그전 상품 6/2다. 다른 k에서는 같은 비율로 정수 예산을 배분한다. 부족분은 ring overflow, 이어서 미관측 semantic 순위로 채운다. TGH-2는 두 source 간 중복도 제외한다.
- TGH는 기존 BGE 메타텍스트 임베딩을 사용하고 모든 seen을 제외한다. 원 저장소의 FLAN-T5-XL, next-item leave-two-out, 기본 random padding과 다르므로 `TGH-1-BGE`/`TGH-2-BGE` adaptation으로 표시한다. 새 encoder를 다운로드하거나 원 논문 재현이라고 부르지 않는다.
- TGH의 Top20과 Top100은 quota가 달라 독립적으로 생성한다. Top100의 앞 20개를 Top20 지표에 재사용하지 않는다.
- SASRec: left padding, learned positional embedding, causal attention, pointwise ReLU FFN, shared item output embeddings, 관측 이력 전체를 제외한 uniform negative, padding을 제외한 BCE. 학습 target은 관측 이력의 다음 상품만이다. Future token 변경이 이전 위치의 점수를 바꾸지 않아야 한다.

### 산출물과 안전
- evaluate: 각 모델의 predictions.npz(users, topk, candidates), metrics.json과 통합 comparison.json. hits/denominator, capped Recall@k, NDCG@k, candidate oracle@k를 분리한다. 후보 oracle는 sum(min(candidate∩GT,k))/sum(min(|GT|,k))다.
- export: 전체 로컬 train을 학습 입력으로 사용하고 test 사용자 순서대로 별도 submission.csv와 predictions.npz를 생성한다. 평가 정답이 없으므로 validation/Public 점수를 만들지 않는다.
- manifest에는 명령 인자, 입력·관측·holdout·소스·임베딩 해시, 버전, 모델 설정과 프로토콜 차이를 기록한다. 입력 raw 해시와 관측 해시를 구별한다.
- 새 output 디렉터리를 배타적으로 생성한다. 존재하는 경로는 재사용/덮어쓰기하지 않는다. 실패 시 완료로 표시하지 않는다. 임의 삭제·자동 resume는 없다.
- SASRec 체크포인트는 config와 state_dict를 저장하고 weights_only 로드로 같은 예측을 복원한다. CPU 검사에는 작은 합성 이력만 사용한다.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | AT-05 | remote authorization: 네트워크·외부 서비스 없음 |
| A2 | AT-02 | AT-01 | persistence: 예측 산출물은 AT-05 |
| A3 | AT-03 | AT-01 | external encoder: 기존 로컬 파일만 사용 |
| A4 | AT-04 | AT-01, AT-05 | real GPU: 사용자가 실행 보류 |
| A5 | AT-05 | AT-01 | leaderboard: 제출하지 않음 |
| A6 | AT-06 | AT-05 | full performance: 명시적으로 이번 범위 밖 |

### AT-01 — 관측 경계와 TopK 안전
- Requirement: A1, A2, A3, A4, A5
- Preconditions / data: 작은 사용자·상품 fixture, 고정 observed 이력과 서로 다른 hidden GT, 동점 점수, 잘못된 ID/중복/shape, k보다 적은 unseen.
- Actions: 동일 observed로 모델 입력·예측을 구성하고 hidden GT만 바꾼다. rank 함수와 CLI 입력 실패 경계를 검사한다.
- Expected outcome: fit 입력·예측이 hidden GT에 의존하지 않음. seen·중복 없는 결정적 순위. 잘못된 입력과 부족한 unseen은 ValueError, 기존 경로 불변.
- Verification: tests/test_new_baselines.py의 protocol/ranking 테스트.
- Owners: implementer main; executor main
- Evidence required: pytest CPU 결과와 실패 입력의 명시적 오류.

### AT-02 — CF ItemKNN의 손계산 비교
- Requirement: A2
- Preconditions / data: 작은 binary user-item 행렬, neighbors 충분한 경우와 제한한 경우.
- Actions: dense cosine 손계산과 모델 score/추천을 비교한다.
- Expected outcome: self similarity0, 양의 top-neighbors만 유지, 동일 score와 unseen 순위. 텍스트 임베딩 없이 실행됨.
- Verification: tests/test_new_baselines.py ItemKNN 테스트.
- Owners: implementer main; executor main
- Evidence required: dense reference와의 수치 일치 assertion.

### AT-03 — TGH hop/edge/source 의미
- Requirement: A3
- Preconditions / data: 방향 chain·분기·cycle이 있는 합성 이력, 의도적으로 정한 semantic vectors, 짧거나 빈 이력.
- Actions: TGH-1/2의 exact-hop 순위, edge bonus, source 중복과 ring underfill을 검사한다.
- Expected outcome: 역방향 edge를 만들지 않음, 최단거리 ring 중복 없음, 예산과 overflow가 기대 상품 ID를 선택. seen·source 중복 없음, semantic padding으로 k개 확보.
- Verification: tests/test_new_baselines.py TGH 테스트.
- Owners: implementer main; executor main
- Evidence required: 기대 추천 ID와 quota 경계 assertion.

### AT-04 — SASRec causal 학습과 저장 복원
- Requirement: A4
- Preconditions / data: CPU, 고정 seed, d8/1 block/2 heads, dropout0, 짧은 합성 이력.
- Actions: future token만 변경해 prefix 출력을 비교하고, 반복된 고정 positive/negative 배치를 학습한다. 저장 후 새 객체로 load한다.
- Expected outcome: prefix 출력 불변, padding finite, 학습 후 고정 positive-vs-negative loss 감소, 저장 전후 추천/점수 일치, 입력 item0과 padding0 혼동 없음.
- Verification: tests/test_new_baselines.py SASRec 테스트.
- Owners: implementer main; executor main
- Evidence required: causal·loss·checkpoint assertion과 CPU 검사 결과.

### AT-05 — 실제 CLI 합성 evaluate/export
- Requirement: A1, A4, A5, A6
- Preconditions / data: tmp_path 아래 합성 train.csv/test.csv/embedding.npy, CPU, 작은 model/epoch, Top3와 후보5.
- Actions: 네 label(ItemKNN, TGH-1-BGE, TGH-2-BGE, SASRec)을 evaluate하고 export한다. 출력이 있는 경로로 다시 실행을 시도한다.
- Expected outcome: predictions·metrics·comparison의 산술이 독립 계산과 일치. export CSV는 test 사용자 순서·고유 unseen Top3, Public/validation 점수 없음. 기존 output 재사용은 거절하고 파일 바이트를 보존.
- Verification: pytest subprocess CLI scenario; 사용자용 --help 실제 실행.
- Owners: implementer main; executor main
- Evidence required: CLI exit code, 출력 파일 읽기·추천 검증, overwrite 거절 증거.

### AT-06 — 실행 보류와 안내
- Requirement: A6
- Preconditions / data: 코드·합성 CPU 검증 완료, 기존 세션의 파일은 쓰기 범위 밖.
- Actions: docs/NEW_BASELINES.md에 모델 차이·CLI 명령·결과 해석·실제 실험 미실행을 기록한다.
- Expected outcome: 실제 데이터 학습/GPU/download/upload 없이 구현 준비 완료. 사용자가 나중에 명시적으로 실행할 evaluate/export 명령이 있고 원본 제출 보존이 명시됨.
- Verification: 실제 --help와 안내 명령 인자 대조, 이번 tool 실행 기록 확인.
- Owners: implementer main; executor main
- Evidence required: CPU 검증 결과, 실행 안내 경로, REAL_EXPERIMENT_NOT_RUN 표기.

### Execution record
Candidate: new-baselines-cpu-v1

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | CPU pytest 16 passed: invalid IDs/duplicates/non-finite input, deterministic unseen TopK, held-out item changes leave observed hash and predictions unchanged. | — |
| AT-02 | PASS | Dense cosine reference matches ItemKNN scores; neighbor cap/shrink, seen exclusion and cold-user recommendations pass. | — |
| AT-03 | PASS | Directed exact 1/2/3-hop rings, edge-bonus rank reversal, independent cutoff quotas, overflow and two-source deduplication pass on synthetic fixtures. | — |
| AT-04 | PASS | CPU SASRec future-token invariance, finite padding, observed-only negatives, loss decrease, next-item margin and exact checkpoint score/prediction restore pass. | — |
| AT-05 | PASS | Subprocess evaluate/export completed for all four labels on synthetic data; metric arithmetic, unseen unique CSV rows, input errors and byte-preserving overwrite refusal pass. 16 tests passed in 8.94s. | — |
| AT-06 | PASS | docs/NEW_BASELINES.md records pinned references, BGE/seen/quota adaptations, verified CLI commands and REAL_EXPERIMENT_NOT_RUN. --help exit 0. Only synthetic CPU tests were executed. | — |

## Tasks
### Phase 1: 독립 구현
- [x] T1 관측 데이터·평가·출력 경계를 구현한다.
  - files: `src/new_baselines/__init__.py`, `src/new_baselines/common.py`, `tests/test_new_baselines.py`
  - refs: R1, R2, R6
  - scenarios: AT-01
  - check: 동결 후 protocol/ranking CPU tests.
  - evidence: AT-01 PASS; observed boundary and ranking tests included in 16 passing CPU tests.
- [x] T2 CF ItemKNN·TGH-1/2·SASRec을 구현한다.
  - files: `src/new_baselines/graph.py`, `src/new_baselines/sasrec.py`, `tests/test_new_baselines.py`
  - refs: R3, R4, R5, R6, R7
  - scenarios: AT-02, AT-03, AT-04
  - check: 동결 후 model CPU tests.
  - evidence: AT-02/03/04 PASS; all three model families exercised with synthetic CPU data.
- [x] T3 evaluate/export CLI와 합성 end-to-end 검증을 연결한다.
  - files: `src/new_baselines/__main__.py`, `tests/test_new_baselines.py`
  - refs: R1, R2, R7
  - scenarios: AT-01, AT-05
  - check: CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests/test_new_baselines.py
  - evidence: AT-05 PASS; actual CLI evaluate/export subprocesses verified. No competition data or GPU execution.

### Phase 2: 준비 완료
- [x] T4 검증 증거·원문과의 차이·실행 보류·나중 실행 명령을 기록한다.
  - files: `docs/NEW_BASELINES.md`, `plan/new-baselines-ready.md`
  - refs: R1, R2, R3, R4, R7
  - scenarios: AT-06
  - check: python3 -m src.new_baselines --help; 계획 finish check.
  - evidence: 16 CPU tests passed; CLI help observed; separate run guide completed; real experiments deferred by user.

## Verification
- 구현 중 tests/build/lint/formatter를 반복하지 않는다. 소유 파일 구현을 동결한 뒤 위 CPU test 파일을 한 번 실행하고 실패가 있으면 그 실패만 수정·재검사한다.
- Smoke: 합성 CSV와 embedding에서 evaluate/export를 subprocess로 실제 실행하는 AT-05.
- 실제 대회 데이터 학습·성능 평가·제출 생성: REAL_EXPERIMENT_NOT_RUN (사용자 실행 보류).
- 기존 계획은 다른 세션 소유이므로 검사·상태 전환 대상으로 사용하지 않는다.
- 실행 결과: `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests/test_new_baselines.py` → 16 passed in 8.94s. 합성 데이터의 실제 CLI evaluate/export, overwrite 거절, CF/TGH/SASRec 동작을 포함한다.
- CLI 확인: 같은 CPU 제한 환경에서 `python3 -m src.new_baselines --help` → exit 0, evaluate/export·모델 선택·분할·입출력·SASRec 설정 인자 표시.
- 원문 차이와 실행 명령은 `docs/NEW_BASELINES.md`에 기록했다. 실제 데이터 성능·GPU·시간·최대 메모리는 미검증이다.

## Risks and open questions
- TGH를 단순 무학습 그래프만으로 설명하면 부정확하다. 공식 구현은 semantic encoder를 사용한다. 기존 BGE 사용과 seen-safe adaptation을 결과 이름·manifest에 명시한다.
- random holdout은 next-item 문제와 다르다. 순차 모델 우세를 가정하지 않는다.
- cold item/짧은 이력과 같은 동점은 item_id 순서로 고정한다. 논문 수치와 직접 비교하지 않는다.
- 병렬 세션과 shared writes를 만들지 않는다. 새 인터페이스가 기존 코드 변경을 요구하면 이 범위에서는 연결하지 않는다.

## Plan review
- Round 1 — reviewer: self (openai-codex/gpt-6-astra) — mode: self — digest: 4a95eacf9207 — verdict: PASS
  - B1~B6: 세 모델·실행 보류·공유 파일 불변을 요구사항과 시나리오에 연결했다. TGH encoder/seen/quota 차이와 oracle 분모, SASRec padding/negative/causal/저장 복원, output 배타 생성 경계를 명시했다. blocking finding 없음. 독립 검토는 하지 않았다.
  - Draft check: errors=0, warnings=0. 사용자 설계 승인 후 독립 계획만 approved/running으로 전환한다.
  - 사용자 승인: 설계 승인 질문에서 `implement_only` 선택. 실제 실험은 계속 보류한다.

## Changes
- 기존 활성 계획을 이어받는 대신 사용자 선택에 따라 독립 경로의 세 기준선을 준비한다. 실제 실행은 후속 승인까지 보류한다.
