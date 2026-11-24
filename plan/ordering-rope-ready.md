---
title: Prepare user-order RoPE and hold experiment T5
slug: ordering-rope-ready
status: done
created: 2026-11-17
tier: base
review: passed
---

# 사용자 저장 순서 RoPE 구현과 T5 수동 대기

## Request
> GPU 실험을 진행하지 말고 구현만 진행해서 T5로 예약 걸어놔줘

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | GPU 실험을 실행하지 않고 구현만 준비한다. | 사용자의 최신 지시 |
| D2 | 향후 실험을 T5로 예약한다. 자동 실행은 하지 않는다. | 최신 지시의 GPU 실행 금지와 예약 요청을 함께 적용 |
| D3 | 직전 제안인 사용자 저장 순서 기반 RoPE를 대상으로 한다. 구매 시각 기반 SASRec 교체와 구분한다. | 직전 제안에 이어진 구현 요청; 아래 구현 승인에서 확정 |
| D4 | 이 계획의 T5는 독립 대기 등록이다. 다른 세션의 cf-candidate-upgrade T5와 plan/ACTIVE는 변경하지 않는다. | 기존 세션 불변 조건을 유지하는 보수적 해석; 아래 구현 승인에서 확정 |

## Goal
관측 사용자 이웃과 파일 저장 순서 거리를 사용하는 추천기를 독립 비교 CLI에 준비하고, 합성 CPU 검증만 마친 뒤 실제 실험 T5를 명시적 사용자 승인 대기로 남긴다.

## Acceptance criteria
- [x] A1 관측 interaction에 해당하는 리뷰만 먼저 걸러 첫 등장 사용자 순위를 만들며, 외부 holdout 행의 내용과 위치를 바꾸어도 입력과 예측이 변하지 않는다.
- [x] A2 같은 이웃 입력에서 위치 없음, 학습형 위치, RoPE를 선택해 학습·전체 카탈로그 추천·체크포인트 복원이 동작한다. 사용자 순서를 섞은 RoPE 대조도 제공한다.
- [x] A3 기존 evaluate/export CLI로 네 변형을 합성 데이터에서 실행하고 기존 모델 기본 선택·출력 보존·평가 정의를 유지한다.
- [x] A4 구현 검증은 GPU를 가린 합성 CPU 검사만 실행한다. 실제 대회 fit/evaluate/export, tmux, 다운로드, 업로드를 실행하지 않는다.
- [x] A5 독립 T5 예약 파일과 실행 안내가 준비되며 상태는 awaiting_explicit_gpu_approval, 자동 시작은 false다. 기존 활성 계획과 실행 프로세스를 변경하지 않는다.

## Won't
- 실제 GPU 접근·학습, 실제 대회 데이터 학습·평가·submission 생성, 기존 작업 종료를 감시하는 자동 실행.
- tmux/cron/at/systemd/상주 큐·예약 프로세스 생성, 패키지 설치, 모델·데이터 다운로드, Kaggle 업로드, commit/push.
- plan/ACTIVE, plan/cf-candidate-upgrade.md, src/gpu/, 기존 제출본·로그·실험 데이터 변경.
- Qwen·LoRA·RAG 도입, SASRec의 기존 구조·의미 변경, 기존 리랭커에 자동 연결.
- RoPE의 성능 향상 주장 또는 과거 최근성 위치 임베딩 결과를 RoPE 결과로 표시.

## References
| Topic | Source | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| R1 공지와 과거 결과 | handoff/sources/ORDERING_NOTICE_USER.md; handoff/RESULTS_RAW.jsonl; src/models/attention_rec.py | 저장된 공지 요약과 원본 결과 사본 | 사용자 저장 순서와 구매 시간순서를 구분 | T1, T5 |
| R2 기존 관측 순서 의미 | src/gpu/ordering.py make_index | 현재 소스 | 관측 필터 후 첫 등장 순위; 이 파일은 수정·import하지 않음 | T1 |
| R3 데이터와 평가 | src/data.py Histories/split; src/new_baselines/common.py | 현재 소스 | capped micro Recall, macro NDCG, candidate oracle | T1, T3, T4 |
| R4 PyTorch 구현 패턴 | src/new_baselines/sasrec.py; https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_dot_product_attention.html | 기존 기준선이 사용하는 PyTorch 2.14 API | 메타데이터 확인: torch 2.14.1+cu130, NumPy 2.3.5, pandas 3.1.1, pytest 8.4.2. 새 의존성 없음 | T2, T4 |
| R5 실행과 격리 | src/new_baselines/__main__.py; tests/test_new_baselines.py; docs/NEW_BASELINES.md | 현재 소스 | 명시적 evaluate/export, 새 출력 디렉터리만 허용 | T3, T4, T5 |

로컬 docs/refs 디렉터리는 없다. 기존 코드의 PyTorch/NumPy/pandas API를 재사용하며 외부 문서 패키지나 의존성을 추가하지 않는다. 공지는 LMS 원문 URL이 없는 사용자 전달 요약이다.

## Contracts

### 구조 선택과 쓰기 경계
- 대안 1: SASRec 위치 임베딩을 RoPE로 교체한다. 사용자 내부 구매 순서만 바꾸므로 이번 공지 신호와 다르다. 제외한다.
- 대안 2: 기존 GPU 후보 확장 파이프라인에 연결한다. 다른 세션의 쓰기 경로·동결 실행을 건드린다. 제외한다.
- 선택: src/new_baselines/order_rope.py에 관측 순서·컨텍스트·작은 양방향 추천기를 함께 둔다. 기존 CLI와 데이터/평가 함수를 재사용한다. 범용 attention 프레임워크나 새 runner를 만들지 않는다.
- 쓰기 허용 경로는 src/new_baselines/order_rope.py, src/new_baselines/__main__.py, tests/test_order_rope.py, docs/NEW_BASELINES.md, plan/ordering-rope-ready.md, plan/ordering-rope-t5.json이다.
- plan-loop는 항상 --plan plan/ordering-rope-ready.md를 지정한다. ACTIVE를 생성·교체하지 않는다.
- 중간 build/test/formatter는 실행하지 않는다. 한 명이 구현을 마치고 후보를 동결한 뒤 좁은 CPU 검사를 한 번 실행한다. 실패 수정 후에는 해당 실패만 재검사한다.

### 데이터와 위치
- 리뷰 입력은 로컬 JSONL의 정수 user_id/item_id를 읽는다. 리뷰 텍스트·timestamp·원시 행 간격·사용자 수치 ID를 위치 대용으로 사용하지 않는다.
- observed key 집합으로 리뷰를 먼저 필터링한 뒤 각 사용자의 첫 등장 순서에 0부터 연속 순위를 부여한다. 관측 key가 리뷰에 없거나 중복이면 실패한다. 관측하지 않은 리뷰의 삽입·이동은 압축된 순위를 바꾸지 않는다.
- 입력은 자신의 관측 상품 최대 64개와 반경 128 안 이웃의 관측 상품 최대 64개다. 자신은 기존 Histories의 최근 64개를 사용하되 시간 위치를 인코딩하지 않는다. 이웃은 거리, 저장 순위 순으로 방문하고 각 이웃에서 상품을 하나씩 돌아가며 선택한다. 선택은 결정적이며 같은 변형끼리 같다.
- 각 상품 토큰은 item ID, self/neighbor 역할, 대상 사용자와의 부호 있는 저장 순위 차이를 가진다. 자신은 위치 0이다. query 토큰도 위치 0이며 이 query의 출력으로 전체 상품을 점수화한다. 같은 이웃 상품의 여러 사용자 관측은 서로 다른 support 토큰으로 유지한다.
- 관측 이력이 없는 사용자는 기존 observed-only popularity로 추천한다. seen·중복·잘못된 item ID는 출력하지 않는다.
- shuffled 대조는 관측 사용자 집합만 고정 seed의 결정적 해시 순서로 섞고, 이웃·위치·컨텍스트를 모두 다시 만든다. 실제 순서 이웃을 유지한 채 숫자만 섞지 않는다.

### 모델과 학습
- OrderConfig는 hidden_dim=64, blocks=2, heads=2, dropout=0.2, epochs=50, batch_size=256, learning_rate=0.001, model seed=0, inner_fraction=0.2, inner_seed=20261117, shuffle_seed=20261116을 초기값으로 갖는다. 반경/상품 예산도 config와 manifest에 기록한다. 최적화된 설정이라는 주장은 하지 않는다.
- 양방향 self-attention과 pointwise FFN을 사용한다. query는 자신의 관측 이력과 이웃 support만 읽는다. causal mask는 사용하지 않는다.
- position은 none/learned/rope 중 하나다. learned는 [-radius, radius]의 부호 있는 위치 lookup이다. RoPE는 각 head의 query/key에만 회전을 적용한다. head 차원은 짝수여야 한다. angle(p,k)=p*10000^(-2k/head_dim)이며 value는 회전시키지 않는다.
- none은 같은 순서 이웃 입력에서 위치 인코딩만 제거한 대조다. Ordering 신호 전체를 제거한 대조라고 부르지 않는다.
- 훈련 입력 누수를 막기 위해 외부 observed에서 고정 seed의 내부 random20% supervision split을 만든다. 내부 holdout interaction과 그 리뷰는 훈련 순위·자기 이력·이웃 구성에서 제거한다. 이 감독 정답만 sampled BCE에 사용한다. true outer holdout은 evaluator만 사용한다.
- 학습은 사용자 query별 내부 holdout 양성과 관측 전체 이력 밖에서 뽑은 음성의 sampled BCE다. 모든 변형의 내부 split과 표본 seed는 같고, epoch 수는 평가 전에 고정한다. 추론 입력은 외부 observed 전체로 다시 만든다.
- 내부 관측 이력·감독 정답·미관측 음성이 모두 있는 사용자만 학습한다. 학습 가능한 사용자가 없으면 오류로 종료한다. 이력 1개뿐인 사용자와 cold 사용자도 추론에서는 유지한다.
- 공유 가중치 초기화·학습 난수 설정 순서를 맞춰 위치 모드 외의 불필요한 초기화 차이를 줄인다. 다중 seed 우월성을 주장하지 않는다.
- 체크포인트에는 config, n_items, state_dict를 저장한다. weights_only로 CPU 복원 후 명시적 device로 이동한다. optimizer resume는 제공하지 않으며 문서에 명시한다.

### 인터페이스와 산출물
- order_rope.py의 공개 경계는 리뷰 key 로더, OrderContext.from_frame(observed, review_keys, config), OrderRec의 score/recommend/save/load, fit_order_rec(observed, review_keys, n_users, n_items, config, device)다. fit은 실제 모델과 학습/관측 provenance를 반환한다.
- 기존 CLI에 order_none, order_learned, order_rope, order_rope_shuffled 선택을 추가한다. 기본 --models는 기존 itemknn/tgh1/tgh2/sasrec 네 개로 유지한다.
- --reviews는 이 계열을 선택할 때만 사용한다. 기본 경로는 기존 data_dir()/train_reviews.jsonl이다. 공통 차원·학습 옵션은 기존 옵션을 재사용하고, 순서 반경·자기/이웃 예산 옵션을 별도로 둔다.
- 기존 manifest/predictions/metrics/comparison/export/status 형식을 유지하고 리뷰 파일 해시, 내부 observed/target hash, 순위·컨텍스트 identity, position/order mode를 추가한다.
- 실행 중 입력·소스 해시 변경은 완료로 표시하지 않는다. 존재하는 --out은 재사용하지 않는다.
- 영구 결과는 실제 실행 지시가 있을 때만 생성한다. 이번 smoke 산출물은 pytest 임시 디렉터리에만 둔다.

### T5 예약
- plan/ordering-rope-t5.json의 id는 T5이고 scope는 ordering-rope다. 기존 cf-candidate-upgrade의 T5와 동일한 작업이 아니다.
- status=awaiting_explicit_gpu_approval, automatic_start=false, needs_explicit_user_approval=true로 저장한다.
- 선행 조건은 기존 GPU 실행 소유자의 작업 종료 확인과 사용자의 별도 실행 지시다. 어느 조건도 자동 감시하거나 충족으로 간주하지 않는다.
- 네 모델을 같은 random20% split에서 평가하는 argv, 고정 config, 새 out 경로, 구현 source hash, CPU 검사 증거를 포함한다. --device cuda는 미래 명령의 문자열일 뿐 이번에 실행하지 않는다.
- 예약 등록이 끝나면 구현 준비 계획은 완료할 수 있다. 실제 GPU 실험 완료로 표시하지 않는다.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | AT-04 | remote authorization: 로컬 입력만 사용 |
| A2 | AT-02 | AT-04 | GPU performance: 사용자 지시로 미실행 |
| A3 | AT-03 | AT-04 | leaderboard: 제출하지 않음 |
| A4 | AT-05 | AT-03 | real data/GPU: 이번 범위 밖 |
| A5 | AT-05 | AT-04 | scheduling recovery: 실행 scheduler를 만들지 않음 |

### AT-01 — 관측 순서와 컨텍스트의 누수 경계
- Requirement: A1
- Preconditions / data: 6명·24상품의 합성 observed/heldout과 interleaved 리뷰, 중복 및 누락 관측 key 변형.
- Actions: hidden 리뷰를 이동·추가하고 사용자 ID를 순서와 다르게 배치한다. 내부 supervision split을 만든 뒤 컨텍스트와 대상 사용자 자신의 입력을 검사한다.
- Expected outcome: 관측 순위·컨텍스트·예측은 hidden 리뷰 변경에 불변이다. supervision key는 관측 순위/자기 이력에 없고 이웃 사용자 자신의 관측은 허용한다. 누락·중복 관측 key는 명시적 오류다. shuffled는 이웃도 다시 만든다.
- Verification: tests/test_order_rope.py의 CPU fixture 검사.
- Owners: implementer main; executor main
- Evidence required: 입력 불변성·정확한 이웃 ID·실패 경계 assertions.

### AT-02 — 위치 방식과 실제 학습
- Requirement: A2
- Preconditions / data: d8/1 block/2 heads/dropout0의 합성 CPU 모델, 같은 입력과 고정 positive/negative.
- Actions: RoPE 위치를 공통 상수만큼 이동해 attention 결과를 비교하고 상대 거리를 바꾼다. 고정 배치를 반복 학습하고 네 변형으로 unseen TopK를 생성한다.
- Expected outcome: 공통 위치 이동은 float32 절대/상대 오차 1e-5 안에서 attention을 보존한다. 2차원 단위 query/key의 위치 차이가 1이면 첫 회전 쌍의 내적은 cos(1)과 일치한다. 고정 배치 손실은 감소한다. padding이 있어도 유한하며 seen·중복 없는 TopK다. 홀수 head 차원은 거부된다.
- Verification: tests/test_order_rope.py의 모델 동작 검사.
- Owners: implementer main; executor main
- Evidence required: RoPE 계산·추천·loss 검증 결과.

### AT-03 — 합성 evaluate/export end to end
- Requirement: A3, A4
- Preconditions / data: tmp_path의 합성 train/test/reviews, CPU, 1 epoch, 작은 모델과 Top3/candidate5.
- Actions: CLI evaluate로 네 변형을 비교하고 export로 별도 CSV를 생성한다. 기존 기준선 검사도 같은 CPU 실행에서 수행한다.
- Expected outcome: 실제 학습과 추천으로 metrics/comparison이 생성되고 독립 지표 산술과 일치한다. CSV는 요청 사용자 순서의 유효 unseen unique Top3이며 기존 출력은 보존된다. 기존 기본 모델 목록은 달라지지 않는다.
- Verification: CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests/test_order_rope.py tests/test_new_baselines.py
- Owners: implementer main; executor main
- Evidence required: 실제 subprocess 종료 코드와 생성 파일의 추천·지표 검증.

### AT-04 — 저장 복원과 입력 실패
- Requirement: A1, A2, A3, A5
- Preconditions / data: 학습한 합성 CPU checkpoint, 같은 관측 컨텍스트, 잘못된 입력과 이미 존재하는 출력 디렉터리.
- Actions: checkpoint를 새 객체로 복원해 점수를 비교한다. 잘못된 dimensions/ID/리뷰 누락과 출력 재사용을 시도한다.
- Expected outcome: 저장 전후 점수·추천이 일치한다. 잘못된 입력과 overwrite는 거부하고 기존 파일 바이트를 보존한다. GPU 실패를 CPU로 조용히 대체하지 않는다.
- Verification: tests/test_order_rope.py의 checkpoint·입력 거부 검사.
- Owners: implementer main; executor main
- Evidence required: 복원 동등성 및 보호된 출력 증거.

### AT-05 — 구현만 완료하고 T5는 대기
- Requirement: A4, A5
- Preconditions / data: CPU 검증 완료, 독립 T5 JSON과 docs/NEW_BASELINES.md.
- Actions: 실제 --help로 문서의 옵션을 확인하고 예약 JSON을 읽어 명령 인자와 대기 조건을 대조한다. 이번 실행 기록의 데이터·device·프로세스 생성 명령을 확인한다.
- Expected outcome: T5는 명시적 승인 대기이며 자동 시작 false다. 미래 CLI는 파싱 가능하다. 실제 데이터/GPU/tmux/download/upload 실행은 0건이며 공유 활성 계획은 수정하지 않는다. REAL_EXPERIMENT_NOT_RUN을 유지한다.
- Verification: CPU --help와 예약 argv의 parser 검증, tool 실행 기록, 예약 JSON.
- Owners: implementer main; executor main
- Evidence required: CPU 결과, T5 파일, 실행 안내와 실제 실험 미실행 표시.

### Execution record
Candidate: ordering-rope-cpu-v1-20261117

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | 38 CPU tests passed. Covered hidden-review invariance, exact signed neighbors, rebuilt shuffled neighborhoods, relative RoPE attention, loss decrease, checkpoint score equality, all four real-model evaluate/export subprocesses, independent metric arithmetic, unseen CSVs and overwrite refusal. Existing 16 baseline tests remain included. | — |
| AT-02 | PASS | 38 CPU tests passed. Covered hidden-review invariance, exact signed neighbors, rebuilt shuffled neighborhoods, relative RoPE attention, loss decrease, checkpoint score equality, all four real-model evaluate/export subprocesses, independent metric arithmetic, unseen CSVs and overwrite refusal. Existing 16 baseline tests remain included. | — |
| AT-03 | PASS | 38 CPU tests passed. Covered hidden-review invariance, exact signed neighbors, rebuilt shuffled neighborhoods, relative RoPE attention, loss decrease, checkpoint score equality, all four real-model evaluate/export subprocesses, independent metric arithmetic, unseen CSVs and overwrite refusal. Existing 16 baseline tests remain included. | — |
| AT-04 | PASS | 38 CPU tests passed. Covered hidden-review invariance, exact signed neighbors, rebuilt shuffled neighborhoods, relative RoPE attention, loss decrease, checkpoint score equality, all four real-model evaluate/export subprocesses, independent metric arithmetic, unseen CSVs and overwrite refusal. Existing 16 baseline tests remain included. | — |
| AT-05 | PASS | 38 synthetic CPU tests passed; CLI --help and dormant reservation argv validated. T5 remains awaiting explicit GPU approval, automatic_start=false, scheduled_process=null. No GPU/competition-data experiment, tmux/scheduler, download or upload was started; shared ACTIVE and the original execution owner's plan were not modified. | — |

## Tasks
### Phase 1: 독립 RoPE 구현
- [x] T1 관측 순서와 누수 없는 컨텍스트·내부 감독 분할을 구현한다.
  - files: `src/new_baselines/order_rope.py`, `tests/test_order_rope.py`
  - scenarios: AT-01, AT-04
  - refs: R1, R2, R3
  - check: 동결 후 AT-01/AT-04 CPU 검사.
  - evidence: Frozen ordering-rope-cpu-v1-20261117: CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests/test_order_rope.py tests/test_new_baselines.py -> 38 passed in 13.54s. Synthetic CPU fixtures only; no real-data or GPU experiments.
- [x] T2 위치 없음·학습형·RoPE 추천기와 학습·저장 복원을 구현한다.
  - files: `src/new_baselines/order_rope.py`, `tests/test_order_rope.py`
  - scenarios: AT-02, AT-04
  - refs: R3, R4
  - check: 동결 후 AT-02/AT-04 CPU 검사.
  - evidence: Frozen ordering-rope-cpu-v1-20261117: CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests/test_order_rope.py tests/test_new_baselines.py -> 38 passed in 13.54s. Synthetic CPU fixtures only; no real-data or GPU experiments.
- [x] T3 기존 CLI에 네 변형과 provenance를 연결한다.
  - files: `src/new_baselines/__main__.py`, `tests/test_order_rope.py`
  - scenarios: AT-03, AT-04
  - refs: R3, R5
  - check: 동결 후 합성 evaluate/export와 기존 기준선 호환 검사.
  - evidence: Frozen ordering-rope-cpu-v1-20261117: CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests/test_order_rope.py tests/test_new_baselines.py -> 38 passed in 13.54s. Synthetic CPU fixtures only; no real-data or GPU experiments.

### Phase 2: CPU 검증과 T5 대기 등록
- [x] T4 동결된 구현을 합성 CPU 데이터로 검증한다.
  - files: `tests/test_order_rope.py`, `plan/ordering-rope-ready.md`
  - scenarios: AT-01, AT-02, AT-03, AT-04
  - refs: R3, R4, R5
  - check: CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests/test_order_rope.py tests/test_new_baselines.py
  - evidence: Frozen ordering-rope-cpu-v1-20261117: CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests/test_order_rope.py tests/test_new_baselines.py -> 38 passed in 13.54s. Synthetic CPU fixtures only; no real-data or GPU experiments.
- [x] T5 실제 GPU 실험을 자동 실행 없는 승인 대기로 등록한다.
  - files: `plan/ordering-rope-t5.json`, `docs/NEW_BASELINES.md`, `plan/ordering-rope-ready.md`
  - scenarios: AT-05
  - refs: R1, R5
  - check: CPU CLI --help, 예약 argv 파싱, status/automatic_start 확인. 실제 명령은 실행하지 않는다.
  - evidence: Manual T5 JSON created with awaiting_explicit_gpu_approval, automatic_start=false and no scheduled process. Future argv parsed without execution, 8 source hashes matched, output directory absent. CPU CLI --help passed; docs updated.

## Verification
- Tests: CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests/test_order_rope.py tests/test_new_baselines.py
- CLI: CUDA_VISIBLE_DEVICES='' python3 -m src.new_baselines --help
- Smoke: AT-03의 작은 합성 evaluate/export subprocess만 실행한다.
- Plan: python3 /home/yhmin/.omp/agent/skills/plan-loop/scripts/plan_loop.py --plan plan/ordering-rope-ready.md --json check --phase finish
- GPU·실제 대회 데이터 성능: REAL_EXPERIMENT_NOT_RUN.

Observed results:
- Frozen candidate: ordering-rope-cpu-v1-20261117. Production changes are src/new_baselines/order_rope.py and src/new_baselines/__main__.py; consumer-visible regression coverage is tests/test_order_rope.py.
- The declared CPU pytest command passed all 38 tests in 13.54s. Synthetic CLI evaluate/export, four ordering variants, relative RoPE attention, training loss, score-equivalent checkpoint restoration, hidden-review invariance and overwrite protection passed. Existing baseline tests were included.
- CUDA_VISIBLE_DEVICES='' python3 -m src.new_baselines --help exited successfully and exposed all four order_* variants and their input-budget options.
- plan/ordering-rope-t5.json parsed successfully. Its future argv passed the actual CLI parser without calling run/fit; all 8 source hashes matched. status=awaiting_explicit_gpu_approval, automatic_start=false, scheduled_process=null, and the future output directory does not exist.
- GPU/competition-data experiments, tmux/schedulers, downloads and uploads were not run. No changes were made to plan/ACTIVE, cf-candidate-upgrade, its process, or existing submissions during this implementation.

## Risks and open questions
- 이웃 컨텍스트 모델 자체는 새 가설이며 RoPE가 성능을 높인다는 증거가 없다. 위치 없음과 학습형 대조를 같이 준비한다.
- 실제 데이터 실행 시간과 메모리는 이번 CPU 합성 검증으로 알 수 없다. 고정 입력 예산으로 크기를 제한하되 실제 GPU 적합성을 주장하지 않는다.
- 학습용 내부 관측과 추론용 전체 관측의 컨텍스트 밀도가 다르다. 같은 분할·입력 규칙을 모든 변형에 적용하고 provenance에 분리 기록한다.
- 다른 세션이 공통 CLI 파일을 변경하면 해당 변경을 보존하고 재확인한다. 공유 활성 계획의 자동 가드는 소유권을 부여하지 않는다.

## Plan review
- Round 1 — reviewer: self (openai-codex/gpt-6-astra) — mode: self — digest: c18b51d18bea — verdict: PASS
  - B1~B6 확인: 요청별 acceptance/scenario/task 연결, 관측 필터와 내부 감독 경계, 세 위치 방식의 동일 입력 비교, 기존 모델 기본값 보존, CPU-only 검증과 별도 T5 대기 등록을 확인했다. 열린 blocking finding 없음.
  - 위임 금지 조건으로 독립 검토는 수행하지 않았다. draft check는 errors=0, warnings=0이다. 사용자 구현 승인 전에는 source와 기존 계획을 변경하지 않는다.
  - 사용자 승인: 구현 승인 폼에서 approve_implementation_only를 선택했다. 사용자 저장 순서 RoPE 구현·합성 CPU 검증·독립 T5 승인 대기 등록만 허용하며 실제 GPU 실행은 금지한다.

## Changes
- 새 지시에 따라 구현과 수동 예약만 준비한다. 기존의 실제 실험 보류와 공유 계획 불변 조건을 유지한다.
