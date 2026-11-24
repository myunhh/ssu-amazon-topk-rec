---
title: Improve the 0.07931 recommendation submission
slug: recall-hillclimb
status: done
created: 2026-11-17
tier: base
review: passed
---

# Improve the 0.07931 recommendation submission

## Request
> 0.07931 점이야. 점수를 더 올릴 방법을 고안해서 학습 및 submission 생성해줘

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | 제출한 ordering_rank411.csv의 Public 점수는 0.07931이다. 사용자 관측을 사실로 기록하며 재제출로 확인하지 않는다. | 2026-11-17 사용자 메시지 |
| D2 | 점수 개선을 위한 모델 학습과 새 submission 생성을 요청했다. 이전 모델 로직 보존 요청은 이후 점수 우선 요청으로 변경됐다. | 현재 요청 및 앞선 대화 |
| D3 | 현재 Anaconda 환경에서 실행한다. 기존 다운로드와 학습 캐시를 재사용한다. | 앞선 사용자 요청 및 현재 환경 확인 |

## Goal
0.07931 제출본을 보존하면서, 저장된 106개 특징으로 랭킹 모델을 학습하고 사전에 정한 로컬 검증 기준을 통과한 새 제출 CSV를 만든다. Public 상승은 실제 제출 전에는 확정하지 않는다.

## Acceptance criteria
- [x] A1 `python -B -m src.gpu.hillclimb preflight`가 사용자 보고 Public 0.07931, 기존 CSV SHA256, 입력과 환경 정보를 기록한다. 기존 모델, CSV, world lock, feature cache를 변경하지 않는다.
- [x] A2 고정된 평가 명령이 기존 ordering 주력 혼합의 9298/123263 적중을 재현한다. 전체 검증 정답을 분모로 유지하고, 탐색 사용자와 확인 사용자를 결과 확인 전에 분리한다.
- [x] A3 `python -u -B -m src.gpu.hillclimb search`가 아래 두 랭킹 목적함수를 실제 학습한다. 각 시도에 모델, 예측, 설정, 실패 수, 학습 행 수, 사용자 그룹 수와 탐색 지표를 기록한다.
- [x] A4 `python -u -B -m src.gpu.hillclimb confirm`이 탐색 단계에서 선택한 설정 하나만 고정해 확인한다. 채택 기준을 통과하지 않은 설정은 최종 추천본으로 승격하지 않는다.
- [x] A5 `python -u -B -m src.gpu.hillclimb export`가 채택된 모델을 전체 데이터용 세계에서 학습하고 `submission_improved.csv`를 생성한다. 36043명마다 유효한 미관측 상품 20개를 추천하며 중복은 없다. 미채택이면 새 CSV를 만들지 않고 기존 0.07931 파일을 보존한 사실을 명시한다.
- [x] A6 기존 문서에 시도별 결과, 채택 여부, 정확한 제출 파일과 사용자 보고 점수를 기록한다. 실패나 미실행을 성공으로 쓰지 않고 새 Public 점수는 미측정으로 남긴다.

## Won't
- 환경 재설치, 대형 인코더 다운로드, 기존 신경망 전체 재학습, 효과가 없었던 E1 5-seed 재실행.
- 원본 Amazon 상호작용 또는 금지된 체크포인트 사용.
- 후보 상품 추가, 기존 ordering 특징의 정의 변경, 기존 stack의 승격 기준 수정.
- 이번 실행에서 legacy 최종 순위 비중, gamma, edge 보정 탐색. 4:1:1, 0.15, 1.5를 그대로 쓴다.
- 추가 outer split 세계 전체를 다시 만드는 실험. 기존 s0 재사용의 선택 편향을 명시한다.
- 기존 제출 파일 덮어쓰기, 사용자 파일 삭제, Kaggle 업로드, commit, push, 배포, 전역 설정 변경.
- 성능이 낮은 결과를 새 이름으로 복사해 개선본이라고 전달하기.

## References
Context7 도구와 `ctx7` CLI가 없고 `docs/refs/`도 없다. 공식 문서와 설치된 버전의 API를 사용한다. 새 reference pack을 만들거나 패키지를 설치하지 않는다.

| Topic | Source | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| R1 입력, 학습, 평가 계약 | `src/gpu/stack.py`, `src/gpu/worlds.py`, `src/world_rerank.py`, `src/context_sampling.py`, `src/sim_deploy.py` | 현재 소스 | 현재 소스 | T1, T2, T3, T4 |
| R2 랭킹 목적함수와 qid | https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html | stable, 2.0 이후 API | XGBoost 3.4.1 | T2, T3, T4, T5 |
| R3 랭킹 파라미터 | https://xgboost.readthedocs.io/en/stable/parameter.html#parameters-for-learning-to-rank-rank-ndcg-rank-map-rank-pairwise | stable, normalization 3.0 이후 | XGBoost 3.4.1 | T2, T3, T4, T5 |
| R4 QuantileDMatrix와 그룹 가중치 | https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.QuantileDMatrix | stable | XGBoost 3.4.1 | T2, T3, T4, T5 |
| R5 최종 제출 계약 | `src/push_rank_release.py`, `src/context_export.py`, `src/validate_submission.py` | 현재 소스 | 현재 소스 | T1, T5 |
| R6 현재 기준점 | `runs/gpu_ladder/stack/ordering/validation/completion.json`, `runs/gpu_ladder/pipeline/submission.json`, `docs/GPU_VERIFICATION.md` | 서버 실행 결과 | 2026-11-17 | T1, T4, T6 |
| R7 과거 실패와 검증 한계 | `runs/leaderboard_push_20261114/METHOD_REPORT_KO.md`, `TASKS.md`, `docs/GPU_RUNBOOK.md` | 과거 기록 및 현재 runbook | 현재 소스 | T1, T6 |

Version mismatches: 공식 stable 문서는 3.4.1 고정 snapshot이 아니다. 2.0~3.0부터 제공된 API만 사용하고 설치된 3.4.1에서 작은 실제 학습으로 확인한다. NumPy 2.3.5, pandas 3.1.1, SciPy 1.16.3, CatBoost 1.2.10의 기존 저장소 사용법을 유지한다.

Proposed `docs/refs/manifest.json` additions: 없음. 해당 저장소에 reference pack 생성 도구가 없다.

## Contracts

### 데이터와 소유권
- 단일 작성자는 main이다. 신규 모듈 `src/gpu/hillclimb.py`와 신규 회귀 테스트 `tests/test_gpu_hillclimb.py`를 만든다. 기존 학습·추론 모듈의 공개 API와 기본 동작은 바꾸지 않는다.
- 대안은 기존 stack의 전역 레시피를 옵션화하는 것이다. 기존 receipt와 승격 비교가 동일 레시피를 전제로 하므로 채택하지 않는다. 새 실험 명령은 기존 `Frame`, world 검증, metadata, 평가기와 exporter를 호출한다.
- 데이터 모양은 정렬된 후보 행 `(world, user, item, label, features[106])`이다. 검증 학습은 g1/g2/g3, 평가는 s0이다. 최종 학습은 s0/s1/s2, 추론은 test다.
- g1/g2/g3 후보는 각 약 914만 행이다. s0는 9162830행, test는 9117046행이다. 모든 세계에서 user 정렬과 행 길이 정합성을 확인했다.
- `stack.Frame.values`의 기존 metadata 교체와 학습/추론 count 변환을 그대로 사용한다. 검증 root metadata 및 기대 상품 질량은 s0의 관측 데이터만 사용한다. 검증 정답은 모델 입력이나 보정 추정에 사용하지 않는다.
- 랭킹 qid는 `world_index * N_USERS + user_id`다. 다른 세계의 같은 user를 같은 query로 합치지 않는다. 전체 후보 그룹을 유지하며 기존 pointwise의 음성 20% 샘플링과 행별 역확률 가중치를 ranking에 가져오지 않는다. DataIter의 batch 경계는 사용자 그룹을 쪼개지 않는다.
- 산출물은 `runs/gpu_ladder/hillclimb_07931/` 아래에 둔다. 설정, 입력 해시, source 해시, 버전, 모델과 예측 해시를 receipt에 기록한다. 캐시와 설정이 달라지면 재사용을 거부한다.
- 기존 root `submission.csv`와 `submissions/ordering_rank411.csv`의 SHA256 기준은 `440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5`다. 두 파일을 덮어쓰지 않는다.

### 평가와 탐색
- 주지표는 기존 capped micro Recall@20이다. 총 적중과 사용자별 적중 벡터를 함께 저장한다. 분모는 후보 안에 들어온 정답 수가 아니라 전체 s0의 123263이다. 부분집합은 해당 사용자의 기존 분모 합을 사용한다.
- Explain the Number 원칙을 적용한다. 기존 9298은 주력 혼합의 로컬 지표이며 최종 legacy rank411 전체의 지표가 아니다. 새 실험도 같은 구성 요소를 비교하며 Public이나 전체 블렌드 CV로 부르지 않는다.
- s0 관측 리뷰에서 만든 기존 ordering rank를 128명 연속 블록으로 나눈다. `default_rng(20261117)`로 블록을 섞어 앞 floor(0.6 * 블록수)를 탐색, 나머지를 확인에 둔다. 모든 사용자는 한 집합에만 속하며 분할을 `protocol.json`에 먼저 저장한다.
- 확인 사용자의 점수는 설정 선택 및 추가 seed 학습이 끝나기 전에는 산출하거나 보고하지 않는다. 이 사용자들도 과거 s0 실험에는 사용됐으므로 독립된 새 holdout이라고 주장하지 않는다.
- cached XGB bag과 CatBoost의 확률 혼합에서 CatBoost 비중 0.25, 0.50, 0.75를 탐색 사용자로만 비교한다. 동률이면 0.50에 가까운 값을 선택하고 다시 동률이면 작은 값을 선택한다. 선택한 혼합을 ranking의 고정 anchor로 삼는다.
- 두 ranking arm을 seed0으로 각각 학습한다. R_pair는 `rank:pairwise`, R_ndcg는 `rank:ndcg`다. 둘 다 depth5, eta0.03, 1000 rounds, hist, max_bin255, lambda10, min_child_weight5, colsample_bytree0.8, subsample1.0, topk pair method, pair count25, normalization=true, score_normalization=true다. CPU nthread16으로 실행한다. 환경 변경 없이 현재 검증된 CPU backend를 사용하며 CUDA 최적화 탐색은 하지 않는다.
- 랭킹 출력은 확률이 아니다. 사용자 내 anchor percentile rank와 ranking percentile rank를 alpha 0.10, 0.25, 0.50으로 혼합한다. 혼합 순서대로 해당 사용자의 정렬된 anchor 확률을 재배치한다. 이로써 사용자별 확률 값의 집합을 유지하며 기존 평가·출력 경로에 넣을 수 있다. 이를 확률 보정의 개선으로 주장하지 않는다.
- 동점은 기존 후보 행 순서로 안정 정렬한다. alpha0은 anchor와 정확히 같아야 한다. 원점수의 임의 단위나 음수에 영향을 받는 확률 평균은 금지한다.
- 탐색 지표가 가장 높은 설정 하나를 고른다. ranking이 anchor보다 탐색 적중 10개 이상 높지 않으면 anchor를 선택한다. 동률이면 anchor, 작은 alpha, R_pair 순으로 단순한 구성을 선택한다.
- ranking을 선택했을 때만 동일한 arm의 seed1/2를 학습한다. 각 seed의 rank 혼합 결과를 확률 공간에서 평균한 것을 최종 주력으로 쓴다. 선택한 CatBoost 비중과 alpha는 다시 탐색하지 않는다.
- 확인 전에 `selection_frozen.json`에 최종 설정과 예측 해시를 저장한다. 이후 실패해도 다른 설정으로 갈아타거나 확인 사용자에서 튜닝하지 않는다.

### 채택 기준과 종료
- 최종 후보와 기존 50:50 ordering 주력 9298을 비교한다. 전체 적중 +50 이상, 확인 사용자 적중 +15 이상, 확인 사용자의 user_id 짝수/홀수 집단 각각 비감소를 모두 요구한다.
- ranking이 선택된 경우 각 seed의 최종 주력 결과도 전체 기준점 대비 -10 이상이어야 한다. seed 반복은 새 데이터 분할 검증이 아니다.
- 128명 블록 단위 bootstrap 2000회, seed20261117로 paired 차이의 참고 구간을 기록한다. 과거 s0 선택 편향이 있으므로 유의성 확정이나 Public 예측에 쓰지 않는다.
- 기존 `stack.GATES`는 바꾸거나 우회하지 않는다. 서로 다른 ranking 목적함수는 그 모듈의 동일-recipe 비교 대상이 아니므로 이 계획의 별도 기준과 receipt로 관리한다.
- 최소 두 ranking arm의 seed0 학습과 cached 혼합 비교를 끝낸다. 최대 새 학습 수는 seed0 두 개, 선택 arm 확인용 두 개, 선택 arm 최종용 세 개로 7개다. 각 모델은 1000 rounds로 고정한다. 최종 CatBoost와 기존 XGB는 재학습하지 않는다.
- 두 arm과 확인 절차가 끝나면 자동으로 새 가설을 추가하지 않는다. 목표는 로컬 기준을 통과한 후보 하나다. 통과하지 못하면 개선 미확인으로 보고하고 기존 파일을 유지한다.
- 채택 시 같은 설정을 최종 세계에 적용한다. 기존 test용 anchor와 새 ranking 3-seed가 필요하며 `stack.export_tables(main, units=(4,))`로 최종 파일 하나만 만든다. 사용자가 어떤 파일을 제출할지 혼동하지 않도록 rank111은 새로 만들지 않는다.

### 실행 자원과 진행 기록
- 2026-11-17 확인 당시 디스크 여유 약12GiB, /dev/shm 여유 약16GiB, 사용 가능 RAM 약82GiB다. 공유 환경의 swap은 이미 약13GiB 사용 중이다. 기존 사용자 프로세스나 캐시는 중지·삭제하지 않는다.
- 큰 완성 feature matrix를 디스크에 복제하지 않는다. 이미 정렬된 memory-map 입력과 사용자 그룹 단위 iterator를 재사용한다. 동시에 두 모델을 학습하지 않는다.
- 새 산출물 시작 전 디스크 여유 4GiB 이상, 큰 QuantileDMatrix 생성 전 사용 가능 RAM 24GiB 이상을 요구한다. 부족하면 그 단계만 중단하고 부족량을 보고한다. 사용자가 가진 파일을 정리하지 않는다.
- Build the Lever 원칙을 적용한다. `preflight/search/confirm/export/run` 명령이 같은 설정과 receipt로 재현·재개를 담당한다. `run`은 순서대로 네 단계를 실행한다.
- `decision.tsv`에 가설, 설정, 기준점, 탐색/확인 결과, 채택 여부와 증거 경로를 남긴다. 학습은 100 rounds마다 로그를 출력한다. 첫 모델의 실측이 나오기 전 전체 소요시간을 확정하지 않는다.

## Scenarios

| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | AT-02 | 인증은 기존 로컬 파일과 환경만 사용하므로 해당 없음 |
| A2 | AT-01 | AT-02, AT-04 | UI 및 외부 권한 없음 |
| A3 | AT-03 | AT-02 | 네트워크 학습 입력 없음 |
| A4 | AT-04 | AT-02 | 추가 Public 조회 없음 |
| A5 | AT-05 | AT-02 | 업로드 권한은 사용하지 않음 |
| A6 | AT-06 | — | 새 문서 생성 대신 기존 문서 갱신 |

### AT-01 — 기준점과 평가 분리
- Requirement: A1, A2
- Preconditions / data: 현재 Anaconda, 기존 ordering validation/deployment receipt, 위 SHA256의 제출 파일과 7개 world cache가 있다.
- Actions: `python -B -m src.gpu.hillclimb preflight`를 실행한다.
- Expected outcome: 검증 지표 9298/123263, 사용자 보고 Public 0.07931, 중복 없는 탐색/확인 사용자 전체 36043명, 입력 경로·해시·환경이 기록된다. 원본 CSV와 receipt를 변경하지 않는다.
- Verification: 명령 JSON 출력과 `protocol.json`, `baseline.json`, 원본 CSV digest를 확인한다.
- Owners: implementer main; executor main
- Evidence required: 실제 명령 출력, 입력/출력 receipt, 양쪽 분할 사용자 수와 분모 합.

### AT-02 — 잘못된 그룹과 산출물 거부
- Requirement: A1, A2, A3, A4, A5
- Preconditions / data: 격리된 fixture에 다른 world에서 같은 user_id를 사용하는 query, 동점 점수, 경계에 걸친 query, 정답이 후보 밖에 있는 사용자, 변조된 receipt와 기존 출력 파일을 준비한다.
- Actions: `python -m pytest tests/test_gpu_hillclimb.py -q`를 실행한다.
- Expected outcome: world별 query가 분리되고 모든 행이 정확히 한 번 학습 입력에 들어간다. alpha0은 anchor와 일치하며 임의 양의 선형 score 변환으로 추천이 바뀌지 않는다. 후보 밖 정답도 분모에 포함된다. 확인 사용자 점수를 설정 선택에 쓰지 않는다. 변조 입력·실패한 승격·서로 다른 기존 출력의 덮어쓰기는 거부한다.
- Verification: 소비자에게 보이는 선택, 학습 그룹, 추천, 거부 동작에 대한 deterministic 회귀 테스트. 기존 구현 문구나 단순 wiring은 테스트하지 않는다.
- Owners: implementer main; executor main
- Evidence required: 테스트 실행 결과와 실제 작은 ranking fit의 추천 결과.

### AT-03 — 두 목적함수 실제 학습
- Requirement: A3
- Preconditions / data: AT-01과 AT-02가 통과하고 protocol 및 source candidate가 고정됐다.
- Actions: `python -u -B -m src.gpu.hillclimb search`를 실행한다.
- Expected outcome: 두 seed0 모델 각각 1000 rounds가 끝나고 g1/g2/g3에서만 학습한다. 전체 s0 후보에 유한한 예측이 생성된다. 탐색 집합에서만 CatBoost 비중 및 alpha별 결과를 기록한다. 행 수, query 수, 학습 횟수, 오류 수를 기록한다.
- Verification: 모델 학습 로그, 모델과 예측 해시, 전체 예측 정합성, 실제 표본 재추론과 저장 예측 비교.
- Owners: implementer main; executor main
- Evidence required: 두 실제 fit 완료 기록, 탐색 결과표, 예측 재현 결과.

### AT-04 — 선택 고정과 확인 게이트
- Requirement: A2, A4
- Preconditions / data: 탐색 결과가 있으며 확인 집합 점수는 아직 산출하지 않았다.
- Actions: `python -u -B -m src.gpu.hillclimb confirm`을 실행한다.
- Expected outcome: 탐색으로 선택한 설정 하나만 사용한다. ranking 선택 시 seed1/2를 추가 학습한다. 설정·예측을 봉인한 뒤 전체 및 확인 집합 paired 지표와 고정 게이트를 계산한다. 통과 또는 거부를 명확히 기록하며 거부 후 설정 재선택은 하지 않는다.
- Verification: selection_frozen과 comparison receipt의 순서·설정·예측 해시, 사용자별 차이 합 및 고정 임계값을 확인한다.
- Owners: implementer main; executor main
- Evidence required: 전체/탐색/확인 적중 수와 분모, seed 및 확인 집단별 차이, 참고 bootstrap 구간, 채택 여부.

### AT-05 — 최종 추론과 제출 파일 보존
- Requirement: A5
- Preconditions / data: AT-04 결과가 봉인되어 있다. 채택 시 test용 기존 확률과 legacy 두 벡터, s0/s1/s2/test 특징이 준비돼 있다.
- Actions: `python -u -B -m src.gpu.hillclimb export`를 실행한다. 채택 시 `python -m src.validate_submission submission_improved.csv` 및 `src.context_export.verify`를 실행한다.
- Expected outcome: 채택된 ranking은 같은 1000 rounds와 세 seed로 실제 최종 학습하며 추론 결과를 저장한다. 채택된 cached 혼합은 기존 실제 모델 예측을 사용한다. 최종 CSV는 36043명 각각 20개 중복 없는 유효 미관측 상품이다. 기존 0.07931 파일은 그대로다. 미채택이면 명시적인 not_promoted 결과를 반환하고 새 CSV를 만들지 않는다.
- Verification: 실제 모델 표본 재추론, 혼합·export 재구성, 두 validator 결과, 새 파일 SHA256과 기존 파일 불변 비교.
- Owners: implementer main; executor main
- Evidence required: 학습/추론 receipt, CSV 검증 결과와 SHA256. 미채택 시 거부 결과와 원본 보존 증거.

### AT-06 — 결과와 한계 전달
- Requirement: A6
- Preconditions / data: 탐색, 확인, export 또는 미채택 결과가 있다.
- Actions: README, GPU_VERIFICATION, GPU_RUNBOOK, EXPERIMENT_TRACKER와 이 계획의 실행 기록을 실제 결과로 갱신한다.
- Expected outcome: 사용자 보고 Public 0.07931과 새 로컬 검증을 구분한다. 두 가설의 실패도 남긴다. s0 재사용 및 주력 구성 요소만의 검증이라는 한계를 명시한다. 새 파일이 있을 때만 정확한 제출 링크를 제공한다.
- Verification: 기록된 수치와 명령을 실제 JSON/로그에 대조한다. 새 Public 상승을 주장하지 않는다.
- Owners: implementer main; executor main
- Evidence required: 기존 문서의 변경 내용, decision.tsv, 실제 결과 artifact 경로.

### Execution record
Candidate: ranking-v1

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | preflight exit 0; 9298/123263 reproduced; 21632 tuning and 14411 confirmation users; baseline_hits SHA f234ee0d matches saved original; both CSV hashes unchanged | — |
| AT-02 | PASS | 12 deterministic isolated tests passed; actual grouped XGBoost fit ranks every known-positive first; world/query boundary, score-unit invariance, alpha0, heldout-label isolation, full denominator, gate and tamper rejection verified | — |
| AT-03 | PASS | Both actual 1000-round fits completed with sealed models, finite full s0 predictions and exact 2048-row saved-model replay; search/results.json and models/validation/{pair,ndcg}_seed0/completion.json; fixed Cat fractions and six ranking combinations evaluated only on tuning users | — |
| AT-04 | PASS | selection_frozen SHA7998ce475dc53abb66cf093e439a0ef6eeb0d020d79097dc85e82ccd0eb1167c; settings pair alpha0.1 cat0.5 fixed before scoring confirmation; original thresholds unchanged; confirmation/comparison.json records rejection; no reselection | — |
| AT-05 | PASS | Actual export command took the approved non-promotion branch, reported new_csv null and unchanged original hashes; no failed candidate was retrained for test or delivered as improved; export.json comparison hash 177af9bce0d42499e453560f04cbbb4c9d6b17a8aa8a459233cc99d9493db461 | — |
| AT-06 | PASS | Documentation matches search/results.json, all four model completion receipts, confirmation/comparison.json and export.json; failed gates and no-new-CSV outcome explicit; original CSV hashes unchanged; self review and selection-bias limitations stated | — |

## Tasks
### Phase 1: 고정 평가와 학습 명령
- [x] T1 기존 Frame·world·metric·export를 재사용하는 preflight와 고정 protocol을 구현한다.
  - files: `src/gpu/hillclimb.py`, `tests/test_gpu_hillclimb.py`
  - scenarios: AT-01, AT-02
  - refs: R1, R5, R6, R7
  - check: `python -B -m src.gpu.hillclimb preflight`
  - evidence: preflight exit 0; baseline 9298/123263; tuning 21632 users/73965 denominator; confirmation 14411 users/49298 denominator; original CSV SHA256 unchanged; runs/gpu_ladder/hillclimb_07931/baseline.json
- [x] T2 그룹 보존 ranking 학습, rank 혼합, 선택·확인·추론, 봉인 receipt와 회귀 테스트를 구현하고 source candidate를 고정한다.
  - files: `src/gpu/hillclimb.py`, `tests/test_gpu_hillclimb.py`
  - scenarios: AT-02, AT-03, AT-04, AT-05
  - refs: R1, R2, R3, R4, R5
  - check: `python -m ruff check src/gpu/hillclimb.py tests/test_gpu_hillclimb.py` 및 `python -m pytest tests/test_gpu_hillclimb.py -q`
  - evidence: ruff passed; pytest tests/test_gpu_hillclimb.py: 12 passed in 1.25s, including an actual XGBoost query-group ranking fit; source candidate ranking-v1

### Phase 2: 실제 학습과 선택
- [x] T3 두 seed0 ranking 모델과 고정 CatBoost 혼합 후보를 탐색 사용자에서 비교한다.
  - files: `runs/gpu_ladder/hillclimb_07931/`
  - scenarios: AT-03
  - refs: R1, R2, R3, R4
  - check: `python -u -B -m src.gpu.hillclimb search`
  - evidence: search exit 0, 1214.26 seconds; pairwise and NDCG seed0 each trained 1000 rounds on 27419804 candidate rows in g1/g2/g3, 106 features; tuning winner pair alpha0.1 cat0.5 with 5630/73965 vs baseline 5610/73965; frozen tie-break chose pair; confirmation labels not scored
- [x] T4 선택한 설정을 고정하고 필요한 두 seed를 추가 학습한 뒤 확인 게이트를 적용한다.
  - files: `runs/gpu_ladder/hillclimb_07931/`
  - scenarios: AT-04
  - refs: R1, R2, R3, R4, R6
  - check: `python -u -B -m src.gpu.hillclimb confirm`
  - evidence: confirm exit 0, 1191.02 seconds; pair seed1/2 each 1000 rounds; settings frozen before confirmation; candidate 9316 vs 9298, +18 total, +16 confirmation, +9/+7 confirmation parity; seed deltas +9/-4/-28; fixed total and seed gates failed, promote=false

### Phase 3: 제출 파일과 증거
- [x] T5 채택된 설정만 최종 학습·추론하여 새 CSV를 검증하거나 미채택 거부 결과를 기록한다.
  - files: `runs/gpu_ladder/hillclimb_07931/`, `submission_improved.csv`
  - scenarios: AT-05
  - refs: R1, R2, R3, R4, R5
  - check: `python -u -B -m src.gpu.hillclimb export` 및 채택 시 `python -m src.validate_submission submission_improved.csv`
  - evidence: export exit 0; status not_promoted, new_csv null; no deployment fitting or new CSV because fixed gates failed; both original CSV SHA256 remain 440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5; runs/gpu_ladder/hillclimb_07931/export.json
- [x] T6 사용자 보고 점수, 모든 실험 결과, 선택 근거와 한계를 기존 문서에 반영한다.
  - files: `README.md`, `docs/GPU_VERIFICATION.md`, `docs/GPU_RUNBOOK.md`, `refine-logs/EXPERIMENT_TRACKER.md`, `plan/recall-hillclimb.md`
  - scenarios: AT-06
  - refs: R6, R7
  - check: 실제 receipt와 문서 수치를 대조하고 `plan_loop.py advance done --by main`을 실행한다.
  - evidence: README, GPU_RUNBOOK, GPU_VERIFICATION and EXPERIMENT_TRACKER updated from actual receipts; decision.tsv records all four fits, frozen selection, rejection and guarded export; user-reported Public 0.07931 distinguished from reused-s0 component metrics; no new Public claim

## Verification
- Build / lint / typecheck: `python -m ruff check src/gpu/hillclimb.py tests/test_gpu_hillclimb.py`. Python 프로그램이므로 별도 build는 없다.
- Tests: `python -m pytest tests/test_gpu_hillclimb.py -q`. 기존 역사적 manifest 의존 테스트를 광범위 재실행하거나 과거 모델 파일을 날조하지 않는다.
- Smoke: 실제 Anaconda에서 preflight, 두 ranking fit, 확인, 조건부 최종 학습·추론·CSV 검증. 새 API는 작은 실제 fit으로 먼저 검증한다.
- Prove It Works 원칙을 적용한다. 성공 주장은 실제 모델 추론과 생성 CSV를 기준으로 한다. 파일 존재나 코드 검토만으로 학습 완료·점수 개선을 주장하지 않는다.

Results (filled during run):
- `preflight` exit 0, 12.90초. 원본 9298/123263과 CSV SHA256을 재현했다. 탐색 21632명, 확인 14411명으로 고정했다.
- `ruff` 통과. `pytest tests/test_gpu_hillclimb.py -q`는 12 passed in 1.25s였다. 실제 작은 ranking fit과 그룹 경계·확인 label 격리·승격 거부를 포함한다.
- `search` exit 0, 1214.26초. pairwise와 NDCG seed0 각각 1000 rounds를 학습했다. CatBoost 50%를 유지하고, 탐색 5630/73965로 동률인 두 arm 중 고정 규칙에 따라 pairwise alpha0.1을 선택했다.
- `confirm` exit 0, 1191.02초. pairwise seed1/2를 추가했다. 네 모델 모두 27419804행·108129개 query·106열로 학습했고, 전체 s0 9162830행을 예측했다. 각 모델의 실제 2048행 재추론 오차는 0이었다.
- 최종 주력은 9316/123263으로 기존 대비 +18이다. 확인 사용자는 +16, 확인 짝·홀은 +9/+7이었다. seed별 전체 차이는 +9/-4/-28이다. 전체 +50과 seed -10 기준에 미달해 promote=false다.
- 조건부 블록 bootstrap 95% 구간은 [-0.0002444703, 0.0005265113]이다. s0 재사용 선택 편향을 보정하지 않으며 Public 개선을 뜻하지 않는다.
- `export` exit 0, 1.84초. 실제로 not_promoted, new_csv null을 반환했다. 승인 조건대로 test용 학습과 새 CSV 생성을 생략했다. 기존 두 CSV SHA256은 440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5로 유지됐다.
- README, GPU_RUNBOOK, GPU_VERIFICATION, EXPERIMENT_TRACKER와 decision.tsv에 사용자 보고 Public 0.07931, 모든 시도와 미채택 결과를 반영했다. 새 Public 점수, 업로드, commit 또는 push는 없다.

## Risks and open questions
- 로컬 주력 개선이 최종 rank411이나 Public 개선을 보장하지 않는다. 이번에는 나머지 최종 조합을 고정하고 이 한계를 보고한다. 전체 블렌드 비중 탐색은 누수 없는 legacy OOF 세트를 먼저 만드는 별도 범위다.
- s0는 이미 이전 실험에서 반복 사용했다. 이번 확인 집합을 새 데이터 독립 검증으로 표현하지 않는다. 확인 실패 후 추가 탐색을 하지 않는다.
- ranking은 같은 user와 서로 다른 world를 합치면 잘못된 pair를 만든다. qid에 world를 포함하고 작은 실제 모델 테스트로 검증한다.
- pairwise와 NDCG는 capped micro Recall@20의 정확한 미분 가능한 목적함수가 아니다. 실제 Top20 적중이 기준을 넘을 때만 채택한다.
- 성공을 보장할 수 없다. 고정 실험이 모두 실패하면 새 개선본을 날조하지 않고 기존 0.07931 파일을 유지한다. 이 조건까지 실행 승인에 포함한다.
- tmpfs 입력은 재부팅 시 사라진다. 현재 모두 존재한다. 실행 중 사라지면 누락 경로를 보고하고 원데이터 전체 재학습으로 조용히 확대하지 않는다.
- 2026-11-17 사용자가 실행 승인 폼에서 `run`을 선택했다. 계획은 approved를 거쳐 running으로 전환됐고, source candidate ranking-v1의 실제 학습을 시작했다.

## Plan review
- Round 1 — reviewer: self (openai-codex/gpt-6-astra, effort unavailable) — mode: self — digest: 1690d46d5228 — verdict: PASS
  - B1~B6을 점검했다. 열린 blocking finding은 없다. 신규 명령과 파일은 구현 예정이며, 재사용하는 기존 경로와 API는 읽기 전용으로 확인했다.
  - 호스트의 단일 작업 위임 제한에 따라 self review를 사용했다. 독립 또는 다른 모델 검토를 수행했다고 주장하지 않는다.
  - 비차단 위험은 s0 재사용, 주력 구성 요소만의 비교, Public 개선 불확실성이다. 기존 제출본 보존과 미채택 종료 조건을 승인 내용에 포함한다.

## Changes
- 2026-11-17 승인 범위 안에서 실행 중이다. 기본형 계획에는 state document가 없으므로 `node start`는 지원하지 않는다. 진행 중 작업은 native todo에, 완료와 증거는 plan-loop의 `node done`과 `scenario record`에 기록한다.
