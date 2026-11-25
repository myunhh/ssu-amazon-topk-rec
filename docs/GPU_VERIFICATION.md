# GPU 서버 준비 검증 기록

현재 서버 작업의 관측과 과거 검증을 구분한다. 과거 입력·점수의 재현 성공을 새 실행의 결과로 간주하지 않는다.

## 후보 확장 실험 (2026-11-17~18, 완료)

- 기존 대형 모델 도입안은 폐기했다. 기존 CF·Attention·NoID·MI4·GBDT와 허용된 Ordering 후보 검색을 사용한다.
- `pytest tests/test_candidate_upgrade.py tests/test_gpu_worlds.py tests/test_gpu_ordering.py -q`는 40개 통과했다.
  후보 보존·seen 제거·신규 특징, 숨긴 리뷰 불변성, checkpoint RNG 재개, 고정 버퍼 복원 동등성을 검사했다.
- 이후 추가한 후보 identity 변조·완료 cache 정리 검사 2개와 독립 workspace 초기화 검사 1개도 각각 통과했다.
- GB10에서 NoID·MI4 각각 16명의 관측 이력으로 두 epoch를 실제 학습했다.
  첫 epoch checkpoint를 새 모델 객체로 읽어 두 번째 epoch를 완료했고 가중치가 갱신됐다.
- 작은 800행 fixture에서 110열 XGB 1500 rounds, CatBoost 1000 iterations와 legacy 3-seed 500 rounds를 학습·추론했다.
  유한 확률과 양성의 더 높은 평균 점수를 확인했다. 대회 Recall 측정은 아니다.
- 첫 기동은 학습 전에 과거 `runs.auto_submit` import 의존성으로 실패했다. 해당 의존성을 legacy export 경계로 이동했다.
  tmux 서버의 launcher-lock FD 상속도 차단했다. 실패 영수증은 `runs/cf_candidate_upgrade_preflight_failed_20261117/`에 보존했다.
- 두 번째 기동의 `cf-candidate-upgrade`는 `attached=0`이고 실제 학습을 진행했다.
  두 번째 `start`는 `Already running`과 exit 2로 거부됐다.
- dev outer 관측은 492,171행, 내부 각 학습 관측은 394,462행이다.
  원본 lock 대신 `cases/dev/worlds.lock.json`, 필터링된 리뷰와 private ordering lock을 사용한다.
- dev 내부 s0의 base 10개, NoID, MI4, RT 3개 학습을 마쳤다. 이후 리뷰 집계의 새 출력 디렉터리 누락으로 중단됐다.
  `boost_split.review_agg`가 디렉터리를 만들고 원자적으로 저장하도록 수정했다. 새 경로·숨긴 리뷰 제외 회귀 1개가 통과했다.
- 실패 실행은 `runs/cf_candidate_upgrade_frame_failed_20261117/`에 보존했다. 수정된 소스로 새 protocol을 만들었다.
  변경 파일이 리뷰 저장 함수 하나뿐이고 학습 코드·레시피·입력이 동일함을 확인했다.
  완료 모델 15개의 파일 해시를 검증해 재사용했다. 당시 증거는 `runs/cf_candidate_upgrade_inputs_failed_20261117/model_reuse.json`에 있다.
- 다음 실행은 13,394,511행 후보와 rich·temporal 특징을 생성한 뒤 기존 CLIP 입력 연결 누락으로 중단됐다.
  전체 특징 생성기의 입력 의존성을 대조해 `item_clip.npy`를 고정 manifest에 추가했다. 다운로드는 하지 않았다.
  base·RT 13개는 해시 검증 후 재사용했다. 입력 identity가 달라진 NoID·MI4는 다시 학습했다.
  독립 workspace에서 실제 dev 관측 데이터와 64명의 후보 23,889행으로 전체 부가 특징 48열을 생성했다.
  joint 20열·Gram 7열·cross 13열·launch 8열의 행 정합성과 유한값 검사를 통과했다. 증거는 `runs/cf_candidate_upgrade/feature_smoke.json`이다.
- dev의 s0/s1/s2/s3/test 특징과 기준 seed0 재랭커 학습을 완료한 뒤, 이전 실행 재사용 과정에서 빠진 `evaluation/dev.csv` 때문에 평가가 중단됐다.
  고정 raw 입력과 seed0로 관측492171행·정답123771행을 재구성해 각각 현재 관측/보존 정답의 전체 CSV hash 일치와 교집합0을 확인했다.
  누락된 정답만 복원했고 source·protocol·완료 모델은 변경하지 않았다. 실제 evaluator가 기준 seed0를 처리했다.
  기준 seed0의 실제 평가까지 통과한 뒤 전체 비교를 재개했다.
- 별도 추가된 `src/new_baselines`로 인해 원래 작업 트리의 source 검사가 재개를 거부했다.
  사용자 코드를 변경하지 않고 기존 snapshot과 같은 해시의 launcher로 `execution/` workspace를 구성했다.
  기존 source/input 검사를 통과한 뒤 detached tmux를 재개했다. 복원·workspace 증거는 `evaluation_recovery.json`, `execution_workspace.json`에 있다.
- detached tmux가 exit 0으로 종료했다. dev·고정 확인 분할·전체 데이터 학습을 완료했고 `order`를 선택했다.
  원본 제출은 그대로 보존했으며 새 CSV는 `runs/cf_candidate_upgrade/submission.csv`다. 자동 업로드는 하지 않았다.

### 후보 선택과 확인 결과

dev seed0 탐색 결과다. 분모는 모두 capped 정답 수 123,263이다. oracle은 후보 상한이며 실제 추천 점수가 아니다.

| 후보 구성 | 후보 oracle20 | 주력 혼합 hits | 전체 rank411 hits |
|---|---:|---:|---:|
| base | 0.22569628 | 9274 | 8980 |
| neural | 0.23880645 | 9316 | 8984 |
| order | 0.23912285 | 10206 | 9134 |
| union | 0.25173004 | 10237 | 9021 |

사전 규칙대로 전체 rank411 적중 수가 가장 높은 `order`를 고정했다. 후보 상한이 가장 높은 `union`을 고른 것이 아니다.
NoID·MI4의 기존 점수 특징은 유지하지만, 이들의 Top50을 후보에 추가하는 구성은 최종 선택하지 않았다.

기준과 선택 후보의 bag3 결과다. 두 분할의 capped 분모는 각각 123,263이며, 같은 조건에서 재학습한 기준과 비교했다.

| 분할 | 구성 | 주력 혼합 hits | 전체 rank411 hits | 전체 Recall@20 | 전체 상대 개선 |
|---|---|---:|---:|---:|---:|
| dev seed0 | base | 9268 | 8979 | 0.07284424 | — |
| dev seed0 | order | 10203 | 9127 | 0.07404493 | +1.65% |
| confirm seed2026111701 | base | 9031 | 8734 | 0.07085662 | — |
| confirm seed2026111701 | order | 9875 | 8892 | 0.07213844 | +1.81% |

| 분할 | seed0 Δhits | seed1 Δhits | seed2 Δhits | seed 차이 평균 ± 표본 표준편차 |
|---|---:|---:|---:|---:|
| dev | 154 | 148 | 162 | 154.67 ± 7.02 |
| confirm | 145 | 130 | 160 | 145.00 ± 15.00 |

확인 분할의 순서 연속128명 블록 bootstrap 95% ΔRecall 구간은 `[0.00078637, 0.00178710]`이다.
dev 최소 개선량·확인 양의 개선·seed 하한·구간 하한 조건을 모두 통과해 `promoted`를 기록했다.
이 구간은 같은 데이터 재분할과 dev 선택 편향을 모두 제거한 일반화 보장이 아니다.

순서 제거·교란 대조는 dev seed0에서만 실행했다. 후보와 순서 특징을 함께 바꾼 package 비교다.

| Ordering 모드 | 주력 혼합 hits | 전체 rank411 hits |
|---|---:|---:|
| none | 8909 | 8823 |
| observed | 10206 | 9134 |
| shuffled | 8964 | 8847 |

실제 순서의 이득은 제거·교란 대조에서 유지되지 않았다. 대회 데이터 저장 순서에 의존하는 결과로 한정한다.
주력 혼합의 적중 수가 전체 블렌드보다 높았지만, 확인 결과를 본 뒤 결합 비율을 다시 선택하지 않았다.
기존 사용자 보고 Public 0.07931과 위 검증 점수는 서로 다른 평가다.

### Public 점수 (사용자 보고, 2026-11-18)

아래 Public 점수와 파일의 연결은 사용자 보고다. 도구로 제출하거나 Kaggle에서 재조회하지 않았다.

| 파일 | Public (사용자 보고) | 직전 행 대비 |
|---|---:|---:|
| `submissions/ordering_rank411.csv` | 0.07931 | — |
| `runs/cf_candidate_upgrade/submission.csv` | 0.08029 | +0.00098 (상대 +1.24%) |
| `runs/cf_candidate_upgrade/cases/final/results/order_observed/bag3_main.csv` | **0.08890** | **+0.00861** |
| `runs/cf_candidate_upgrade/cases/final/results/order_observed/seed0_main.csv` | 0.08875 | −0.00015 |

0.07931 → 0.08029의 상대 개선(+1.24%)은 해당 전체 블렌드의 로컬 개선(dev +1.65%, 확인 +1.81%)과 같은 방향이다. 서로 다른 holdout이므로 크기 차이의 원인은 특정하지 않는다.
`runs/cf_candidate_upgrade/submission.csv`는 `bag3_full.csv`와 바이트 단위로 같다. `bag3_main.csv`는 별도 파일로,
SHA256 `4af8c9fd2f16325506ec21128f2aaca14ab8bbbd95ba308b7fa7caa86e88b91c`가 최종 `bag3.json`과 일치하며 제출 검사는 `OK`다.
사용자 보고 기록은 각각 `runs/cf_candidate_upgrade/public_score.json`, `runs/cf_candidate_upgrade/public_score_main.json`이다. Kaggle 최종 선택 상태와 현재 순위는 확인하지 않았다.
`seed0_main.csv`는 로컬에서 `bag3_main.csv`보다 dev +3건, 확인 +19건이었지만 Public은 0.00015 낮았다. 이 크기의 로컬 차이는 Public 순서를 예측하지 못했다.

#### 다음 제출 판단

- `order_observed`의 최종 CSV 8개 중 `seed0_main.csv`만 `bag3_main.csv`보다 두 분할에서 모두 높았다. 차이는 dev +3 hits, 확인 +19 hits(각 분모 123,263). ΔRecall의 블록 bootstrap 95% 구간은 각각 [−0.000215, +0.000265], [−0.000122, +0.000428]이라 추가 제출 근거로 삼지 않는다.
- 같은 dev·모델 seed 0에서 주력 혼합은 `union` 10,237 hits, `order` 10,206 hits였다(+31; ΔRecall 95% 구간 [−0.000202, +0.000708]). 이 차이가 확인 분할에서 유지되는지는 아래 "union 확인 분할 평가"에서 검증했다.
- 위 구간은 각 분할의 관측 리뷰 사용자 첫 등장 순서로 128명씩 묶고, 같은 블록의 두 모델 적중 차이와 capped 분모를 함께 10,000회 재표집한 백분위 구간이다(seed 20261118). 기존 결과를 다시 비교한 탐색값이며 Public 개선을 보장하지 않는다.

#### union 확인 분할 평가 (2026-11-18, 미채택)

`scripts/cf_union_main.py`를 detached tmux `union-main`에서 실행했다(14:17~16:25 KST, 종료 코드 0). 저장된 모델로 확인 분할의 후보 특징을 다시 만들고 `union`을 seed 0·1·2로 학습했다.
다시 만든 5개 world의 특징 영수증은 완료된 실행의 영수증과 바이트 단위로 같았다. 따라서 `order`의 저장된 결과와 같은 특징에서 비교한 것이다.

| 주력 혼합 (확인 분할, 분모 123,263) | union | order | 차이 |
|---|---:|---:|---:|
| bag3 | 9860 | 9875 | −15 |
| seed0 | 9858 | 9894 | −36 |
| seed1 | 9874 | 9889 | −15 |
| seed2 | 9870 | 9881 | −11 |

- bag3 ΔRecall은 −0.000122, 블록 bootstrap 95% 구간은 [−0.000585, +0.000343]이다. 더 맞힌 사용자 389명, 덜 맞힌 사용자 403명이다.
- 후보 상한은 `union` 0.2488, `order` 0.2365로 `union`이 높지만 실제 Top20 적중은 늘지 않았다. dev의 +31은 확인 분할에서 재현되지 않았다.
- 실행 전에 정한 규칙(bag3 차이 > 0일 때만 전체 데이터 학습)에 따라 여기서 멈췄다. `union` 제출 파일은 만들지 않았고, 최고 파일은 `order`의 `bag3_main.csv`로 유지한다.
- 기록은 `runs/union_main_20261118/{confirm,status}.json`, 로그는 `runs/union_main_20261118.log`, 산출물은 `runs/cf_candidate_upgrade/cases/confirm/results/union_observed/`다. 완료된 실행의 상태·선택·제출 파일은 변경하지 않았다. 독립 검토는 수행하지 않았다.

#### Ordering 확장 아이디어의 사전 점검 (2026-11-18, CPU, 미채택)

dev와 확인 분할의 관측·정답으로 계산했다. 두 분할의 결과가 같은 방향이다. 아래 수치는 dev 기준이다.

- 파일상 거리 d인 이웃 한 명이 정답 상품을 보유한 비율은 d=1에서 1.05%, d=32에서 0.45%, d=128에서 0.25%이고 d=5000 대조는 0.23%다. 효과는 약 128명 안에서 사라진다.
- 순서 이웃 후보(현재 설정: 반경 128, 상위 50개)의 정답 수는 상위 20개 2,906건, 21~50위 766건, 51~100위 1,052건, 101~200위 2,010건이다. 슬롯당 정답률은 상위 20개가 0.40%, 그 밖은 0.06~0.07%여서 후보 수를 늘리는 실험은 하지 않는다.
- 반경 32 안 이웃의 미관측 상품 정답률은 나와 겹치는 관측 상품이 0개일 때 0.163%, 1개일 때 0.153%, 2개 이상일 때 0.449%(전체 슬롯의 0.5%)다. 겹침 기반 가중은 실험하지 않는다.
- 리뷰 파일은 사용자별로 연속 저장되어 있다. 사용자 순서와 구매 시각 중앙값의 순위 상관은 0.05로, 저장 순서가 시간순은 아니다.
- 이 점검은 후보 단독 통계이며 재랭커에 넣었을 때의 효과를 직접 측정한 것은 아니다.

### 새 기준선 단독 비교 (2026-11-18)

같은 dev 분할(random 20%, seed 0)에서 CF ItemKNN·TGH-1/2-BGE·SASRec을 단독으로 평가했다.
Top20 hits는 1513, 1218, 1530, 1734이고 같은 분할의 popularity는 2802, 당시 비교 대상인 `order`의 `bag3_full`은 9127이다.
네 모델 모두 popularity보다 낮아 재랭커와 제출본에 반영하지 않았다. 조건과 한계는 `docs/NEW_BASELINES.md`에 있다.

### 사용자 저장 순서 Attention 단독 비교, T5 (2026-11-18)

dev와 확인 분할에서 위치 없음·학습형 위치·RoPE·순서 교란 RoPE 네 모델을 단독으로 평가했다.
Top20 hits는 dev 1345, 1161, 1264, 1138이고 확인 분할 1275, 1220, 1289, 1251이다. 같은 분할의 popularity는 2802, 2813이고 `order`의 `bag3_main`은 10203, 9875다.
RoPE와 위치 없는 모델의 차이는 dev −81건, 확인 +14건으로 두 구간 모두 0을 포함한다. 재랭커와 제출본에 반영하지 않았다. 조건과 한계는 `docs/NEW_BASELINES.md`에 있다.

### T6 결합 분해와 진단 (2026-11-18)

계획은 `refine-logs/EXPERIMENT_PLAN_T6.md`, 추적표는 `refine-logs/EXPERIMENT_TRACKER_T6.md`다. 재학습 없이 T3가 보존한 `order` 모델로 test world 점수를 다시 만들었다.
실행은 `scripts/t6_order_blend.py`(tmux `t6-order-blend`, 18:21~18:49 KST, 종료 코드 0), 기록은 `runs/t6_order_blend/`다.

- 재현: dev·확인 분할 모두 XGBoost 3개, CatBoost 1개, legacy 6개의 raw 점수 해시가 저장 영수증과 일치했다. 다시 만든 `bag3_main.csv`·`bag3_full.csv`는 저장본과 바이트 단위로 같다.
- 결합 분해(dev, 분모 123,263). 거리 1은 같은 상품을 가진 가장 가까운 사용자가 저장 순서로 1칸 떨어진 정답 2,064쌍 중 적중 수다.

| 구성 | Top20 hits | 신규 후보의 Top20 진입 | 거리 1 hits |
|---|---:|---:|---:|
| legacy 1:1 + 주력 비중 4 + 현행 후처리 (`bag3_full`) | 9127 | 997 | 677 |
| 주력 비중 8 | 9384 | 1612 | 881 |
| 주력 비중 16 | 9882 | 3342 | 1296 |
| 주력 비중 32 | 10094 | 4472 | 1480 |
| 주력 단독 + 현행 후처리 | 10095 | 4700 | 1488 |
| 주력 단독 + 상품 보정 0.15 (`bag3_main`) | 10203 | 4643 | 1492 |
| 주력 단독, 보정 없음 | 10165 | 4531 | 1496 |

- 주력 비중을 올릴수록 hits가 단조 증가한다. `bag3_main`과 `bag3_full`의 차이 1,076건 중 968건은 legacy 순위 결합에서, 108건은 현행 후처리(remap·edge boost)에서 나온다.
- dev 최고가 `bag3_main` 자신이어서 사전 규칙(62 hits 이상 앞서는 변형만 확인 분할로)에 따라 주력 단독 + 보정 0.15를 유지한다. 확인 분할은 재현 검사(9875 / 8892)에만 썼다.
- 진단 표(`scripts/t6_diagnostics.py` → `runs/t6_order_blend/diagnostics.json`): 계획 문서 E2의 dev 수치가 전부 재현됐다. E3은 기준 후보 행 수·정답 수가 일치하고, 신규 정답 수는 순서 레시피에서 4건 이내, 교란 레시피에서 최대 44건 차이다. 이력 길이 버킷 표는 만들지 않았다.
- 같은 dev를 선택에 다시 쓴 결과이며 Public 개선의 근거가 아니다. 독립 검토는 수행하지 않았다.

### T6 근거리 순서 특징과 순서 Attention 재랭커 결합 (2026-11-18, 미채택)

`scripts/t6_features.py`로 `order` 후보와 110개 특징 위에 세 구성을 같은 프레임에서 비교했다. 기준은 저장된 T3 `order` 주력 혼합이다.
다시 만든 프레임 영수증은 완료된 실행과 바이트 단위로 같았다. 기록은 `runs/t6_features/{dev,confirm}.json`, 로그는 `runs/t6_features.log`다.

- `near6`: 기존 `OrderIndex`에서 계산한 6개(왼쪽·오른쪽 최근접 역거리, 양쪽 8 이내, ±2·±8 보유자 수, 양쪽 인접 보유).
- `attn`: 순서 Attention 2종(위치 없음, RoPE)을 world마다 그 world의 관측 이력으로 학습하고, 후보별 z-score와 카탈로그 순위 비율 4개를 특징으로 넣었다. 설정은 T5와 같다.
- `both`: 10개 모두.

| 분할 | 구성 | 주력 혼합 hits | 기준 hits | Δhits | 블록 95% ΔRecall |
|---|---|---:|---:|---:|---|
| dev seed0 | near6 | 10288 | 10206 | +82 | [+0.000179, +0.001141] |
| dev seed0 | attn | 10244 | 10206 | +38 | [−0.000106, +0.000722] |
| dev seed0 | both | 10246 | 10206 | +40 | [−0.000114, +0.000767] |
| dev bag3 | near6 | 10275 | 10203 | +72 | [+0.000131, +0.001031] |
| confirm bag3 | near6 | 9898 | 9875 | +23 | [−0.000253, +0.000627] |

- near6의 seed별 Δhits는 dev +82 / +81 / +74, 확인 분할 +19 / +34 / +12다.
- 거리 버킷: 거리 1 hits는 dev 1492 → 1542, 확인 1403 → 1449로 늘었다. 가까운 보유자가 없는 >128 버킷은 dev 3731 → 3720, 확인 3605 → 3584로 줄었다.
- dev에서 near6은 차이 62건·seed 하한을 통과했지만 ">128 버킷 hits가 줄지 않을 것" 조건에 미달해 규칙상 `not_promoted`였다. 사용자 결정으로 확인 분할을 진행했고 이탈로 기록했다.
- 확인 분할에서 Δ>0과 seed 하한은 통과했지만 블록 bootstrap 하한 > 0에 미달했다. 최종 판정은 `not_promoted`다.
- 2026-11-19에 사용자 결정으로 near6의 전체 데이터 학습을 실행해 `runs/t6_features/t6_near6_bag3_main.csv`를 만들었다(01:34~02:44 KST, 종료 코드 0, 상태 `exported_with_deviation`). 판정은 바뀌지 않았다. SHA256 `16dafbf31c6a73f627510e50580e9ccfc927865bd5e8e052cdbe2573f8bdb08b`, 제출 검사 `OK`, 업로드하지 않았다. 0.08890 파일과 사용자당 평균 18.50개가 겹치고 31,638명의 상품 구성이 다르다. 기존 `order_observed/bag3_main.csv`와 루트 `submission.csv`의 해시는 그대로다. Public 점수는 미확인이다.
- 순서 교란 대조(dev seed0): 교란 순서로 만든 near6은 8907, 저장된 교란 기준은 8964로 −57이다(구간 [−0.000893, −0.000016]). 실제 순서에서만 이득이 나타났다.
- 순서 Attention 점수는 단독 추가(+38)와 near6과의 결합(+40) 모두 62건 기준에 미달했다. 재랭커 결합은 채택하지 않는다.
- 한계: 기준 모델은 다시 학습하지 않고 저장된 결과를 썼다. Attention 모델은 조정하지 않은 단일 seed다. near6의 ±2·±8 보유자 수는 world별 관측 밀도로 정규화하지 않았다. 독립 검토는 수행하지 않았다.

### near6 제출 뒤 한 자리 교체 실험 (2026-11-19)

- 사용자 보고 Public은 `t6_near6_bag3_main.csv` 0.08891, 이전 최고 `bag3_main.csv` 0.08890이다. [점수 기록](../runs/t6_features/public_score.json)의 차이는 +0.00001이다. R608의 로컬 판정은 바뀌지 않았다.
- [`scripts/t6_one_swap.py`](../scripts/t6_one_swap.py)는 dev에서 관측된 보유자 거리만으로 교체 대상을 정했다. T3에만 있는 거리 >128 후보 중 순위가 가장 높은 상품을 골랐다(보유자 없음 포함). T6의 16~20위 중 공통 상품과 거리 1~2 상품을 제외한 최하위보다 T3 순위가 높을 때만 한 개 바꿨다.
- 13,018명에서 정답 97건을 넣고 95건을 빼서 적중 수가 10,275 → 10,277(+2)로 변했다. 교체 전후 둘 다 정답인 사용자 1명은 양쪽에 한 번씩 포함한다.
- [dev 결과](../runs/t6_followup/one_swap_dev.json): 분모 123,263, ΔRecall +0.00001623, 사용자 128명 블록 bootstrap 95% 구간 [−0.00019642, +0.00022888]. 사전 기준 +62건에 미달해 이 규칙은 확인 분할·새 홀드아웃 평가와 제출 파일 생성을 하지 않았다.

### 저장된 RoPE Top100의 후보 기여 (기존 confirm, 2026-11-19)

- RoPE를 다시 학습하지 않았다. 저장된 예측 파일과 관측·정답 분할의 해시가 T5 기록과 일치했다. RoPE Top100 정답은 4,682건이고 T6 Top20과 겹친 정답은 1,916건이다. 차집합 2,766건은 정답을 본 뒤 센 수이며 Top20 개선량이 아니다.
- [저장 목록으로 확인한 범위](../runs/t6_followup/rope_saved_bounds_confirm.json): 이 2,766건 중 적어도 124건은 같은 후보 또는 그 부분집합에서 산출한 다른 보존 목록 19개에 나온다. 원래 후보 전체 키 배열은 삭제됐고 SHA-256만 보존됐다.
- [confirm 후보 복원 결과](../runs/t6_followup/rope_coverage_confirm.json): `scripts/t6_rope_coverage.py`로 저장된 기본 모델과 관측 이력에서 후보 키만 CPU로 다시 계산했다. 복원한 후보에서는 2,766건 중 1,382건이 후보 안, 1,384건이 후보 밖이다. 후보 밖에서 RoPE가 제안한 전체 3,107,280쌍 중 정답 비율은 0.04454%였다.
- 원본과 복원본의 후보 내 정답 수(29,161)는 같지만 행 수는 10,798,662 대 10,798,667이고 두 키 배열 모두 원본 SHA-256과 다르다. 원래 T6 Top20의 상품 5건도 복원본에 없다. 따라서 안팎 분해는 CPU 복원값이며 원본과 정확히 같다고 확인하지 못했다. 이 작업은 RoPE 재학습이나 새 모델의 확인 분할 평가가 아니다.

### 재랭커 DevSearch와 새 분할 확인 (2026-11-19, 제출 전)

- 기준은 T6 near6 main(dev bag3 10,275)이다. 게이트는 탐색 전에 고정했다: dev에서 +62건 이상인 후보 하나만 새 outer 분할에서 한 번 채점하고, ΔRecall 95% 블록 bootstrap 하한이 0보다 커야 한다. 전체 기록은 [DSE_REPORT.md](../dse_results/DSE_REPORT.md)와 [dse_log.csv](../dse_results/dse_log.csv), 실행기는 `scripts/dse_rerank.py`다.
- dev 프레임을 다시 만들어 저장 모델 점수를 재생성했고, T6·T3 bag3 Top20이 저장된 CSV와 일치했다(10,275·10,203).
- 기준 미달로 닫은 축(dev): 보정 γ 0~0.4와 CatBoost 비중 30~70%(최고 +10), T3+T6 평균(−12), XGBoost 변형끼리의 결합(최고 +19), XGBoost 깊이·라운드·음성 표본·규제·학습 world 수 12종(−3~−74, 같은 seed 기준), LightGBM(−12), 상품 임베딩을 넣은 MLP(−67~−193). 학습 world 수는 1→2→3개에서 10,214→10,228→10,277이었다.
- 인접 순서 규칙도 닫았다. dev에서 거리 1 정답 2,064건 중 T6 Top20 밖은 522건이고, Top20 밖 후보의 정답률은 0.05~1.2%로 20위 자리 정답률 0.77% 이하다. 파일 순서에 전역 상품 순서가 있다는 가설(보유자 위치 표준편차/N 0.2914, 균등 0.2887)과 `user_id`·`item_id` 인접, `train.csv` 행 순서, `sample_submission.csv` 누출은 모두 확인되지 않았다.
- 양의 신호는 MLP 재랭커뿐이었다. 116개 특징의 분위수 정규점수를 입력으로 6에폭 학습한 완전연결망은 후보에 든 10개 기준 단독 10,197~10,272로 T6 XGBoost 단독(10,172~10,232)과 비슷했고, T6에 세 번째 구성원으로 넣으면 +25~+77이었다. 12·24에폭은 과적합했다(단독 10,043·9,801).
- 고정한 후보: T6 XGBoost bag3 25% + T6 CatBoost 25% + MLP 10개 50%([512,256,128]·드롭아웃 0.1과 [1024,512,256]·드롭아웃 0.25, 각 seed 0~4), 보정 0.15. dev 10,342(+67, 구간 [+0.000089, +0.001021]). MLP 결합 17개 중 최고값이라 선택 편향이 있다(범위 +24~+67).
- 새 분할(outer seed 2026111901)은 기반 모델·프레임·near6 특징·T6 near6 기준 모델을 모두 새로 학습했다. 정답 쌍은 dev와 20.3%, confirm과 20.5% 겹친다. [기준 기록](../dse_results/baseline_holdout.json): T6 bag3 10,212. [후보 기록](../dse_results/outputs/holdout_candidate.json): 10,291, **+79건**, ΔRecall +0.000641, 구간 **[+0.000154, +0.001118]**. 사전 기준을 통과했다. MLP를 하나씩 넣은 10개 결합도 +43~+92였다. 사용자 단위로는 470명에서 476건을 얻고 394명에서 397건을 잃었다.
- [제출용 파일](../runs/dse_rerank/t6_near6_mlp10_main.csv)([영수증](../runs/dse_rerank/t6_near6_mlp10_export.json)): final case의 프레임을 다시 만들어 T6·T3 bag3 CSV가 바이트 단위로 재생성되는 것을 확인한 뒤 MLP 10개를 학습해 만들었다. SHA256 `ad0ce75933660d67b7be22b1aff4b0882bdbcc25acb260c74fd8ec15ef9a71dc`, validator 오류 0건, T6 near6 제출본과 사용자당 평균 18.34개가 겹친다. 사용자가 직접 제출했고 Public 점수는 0.089441이다([점수 기록](../runs/dse_rerank/public_score.json), 2026-11-19 사용자 보고).
- 한계: 독립 검토를 받지 않았다. MLP 학습은 GPU 비결정성 때문에 바이트 단위로 재현되지 않는다. near6은 confirm +23건이 Public +0.00001에 그친 전례가 있다.

### 상황별 결합 가중치 (2026-11-20, 미채택)

- 계획은 [`plan/context-stack.md`](../plan/context-stack.md), 실행기는 `scripts/stack_blend.py`, 기록은 [`dse_results/stack/dev.json`](../dse_results/stack/dev.json)이다. dev 프레임을 다시 만들고 MLP 10개를 다시 학습했다. 고정 결합(T6 XGBoost 25% + CatBoost 25% + MLP 평균 50%, 보정 0.15)은 dev 10,342건으로 저장값과 같았다.
- V1: 사용자 관측 리뷰 수 백분위 4구간마다 (XGBoost, CatBoost, MLP) 가중치를 0.1 간격 격자와 고정점 중에서 골랐다. 128명 블록 교차 2-fold 결과 10,304건, −38건, ΔRecall 구간 [−0.000684, +0.000065].
- V2: LightGBM lambdarank(세 점수, 사용자 내 순위, MLP 표준편차, 이력·상품 백분위, 보정 계수) 교차 2-fold 결과 10,013건, −329건.
- 사전 기준 +62건에 미달해 holdout과 final은 실행하지 않았고 제출 파일도 만들지 않았다(`dse_results/stack/holdout.json`: `not_run`). 이전 DSE 기록 194개 파일의 SHA256은 그대로다.
- 전체 dev로 고른 구간별 가중치는 구간마다 달랐다(이력 하위 25%는 XGBoost 0.5·MLP 0.5, 그 위는 MLP 0.5-0.7). 하지만 반대 fold에 적용하면 고정 비율보다 낮았다. 고정 25/25/50이 이 세 점수의 결합에서 이미 한계에 가깝다.

### 순위 손실 MLP 구성원 (2026-11-20, 미채택)

- 계획은 [`plan/listwise-mlp.md`](../plan/listwise-mlp.md), 실행기는 `scripts/list_mlp.py`, 기록은 [`dse_results/list/dev.json`](../dse_results/list/dev.json)이다. 기존 MLP 10개와 같은 설정에 사용자별 softmax 순위 손실(λ = 1, 음성 표집 보정)을 BCE에 더해 10개를 새로 학습했다. 하나당 31~48초 걸렸다.
- MLP 묶음 단독 dev 적중은 순위 손실 10,331건, 기존 10,251건으로 +80건이다. 순위 손실 점수는 평균 0.0033 대 0.0025, 사용자 내 표준편차 0.0068 대 0.0042로 더 넓게 퍼졌다.
- 결합은 고정 10,342건 대비 `C_new`(MLP 자리를 순위 손실 묶음으로 교체) 10,355건(+13, 구간 [−0.000251, +0.000461]), `C_mix`(두 묶음 25%씩) 10,338건(−4)이었다.
- 사전 기준 +62건에 미달해 holdout은 `not_run`, export는 기준 미달로 거부됐고 제출 파일은 없다. 이전 DSE 기록 194개 파일의 SHA256은 그대로다.
- 단독 +80건이 결합에서 +13건으로 줄었다. 원인은 다음 절에서 측정했다.

### 순위 손실 MLP의 결합 이득 원인과 가중치 재조정 (2026-11-20, 미채택)

- 계획은 [`plan/listwise-weights.md`](../plan/listwise-weights.md), 실행기는 `scripts/list_weights.py`, 기록은 [`dse_results/list_weights/dev.json`](../dse_results/list_weights/dev.json)이다. dev 프레임과 두 MLP 묶음을 다시 만들었다(고정 결합 10,342, 순위 손실 묶음을 기존 비율에 넣은 결합 10,355).
- 겹침: 사용자당 Top20에서 XGBoost와 겹치는 상품은 기존 MLP 16.92개, 순위 손실 MLP 16.91개다. XGBoost·CatBoost 50:50 Top20에 없는 정답을 더 찾은 수는 기존 793건, 순위 손실 828건으로 차이가 35건이다. 단독 차이 80건 중 나머지는 XGBoost·CatBoost가 이미 찾는 정답이다.
- 가중치: 231개 격자 최고점은 순위 손실 묶음 (0.05, 0.3, 0.65) 10,373건으로 기존 비율보다 +18건, 기존 MLP 격자 최고점은 고정점보다 +10건이었다. 점수 폭을 맞춘 사전 고정점(비율 0.61)은 10,354건으로 기존 비율과 같았다.
- 사전 규칙의 판정은 `overlap`이다(재조정 이득 차 18 − 10 = 8 < 62, 추가 정보 35 < 62). 최고 가중치도 고정 결합 대비 +31건, 구간 [−0.000194, +0.000705]로 +62 기준에 미달해 holdout은 `not_run`, export는 거부됐고 제출 파일은 없다. 이전 DSE 기록 194개 파일의 SHA256은 그대로다.

### 기준 미달 근접 후보의 제출 파일과 dev 놓친 정답 분석 (2026-11-21)

- 계획은 [`plan/near-exports-miss.md`](../plan/near-exports-miss.md), 실행기는 `scripts/near_export.py`다. 사용자 지시로 +62 기준에 못 미쳤지만 dev에서 현재 최고 결합과 가까운 다섯 결합을 final case에서 내보냈다. 모두 validator `OK`, 업로드는 하지 않았다.

| 파일 | 결합 | dev 차이 | SHA256 앞 16자 | 현재 최고와 사용자당 겹침 |
|---|---|---:|---|---:|
| `runs/dse_rerank/near_listw_best_main.csv` | (xgb, cat, 순위 MLP) = (0.05, 0.30, 0.65) | +31 | `9c06ead765d86ff1` | 18.84 |
| `runs/dse_rerank/near_listw_balanced_main.csv` | (0.25, 0.35, 0.40) | +27 | `e5a480eeb9947009` | 19.15 |
| `runs/dse_rerank/near_list_cnew_main.csv` | (0.25, 0.25, 0.50) | +13 | `28f812ec5c819a4b` | 19.09 |
| `runs/dse_rerank/near_list_cmix_main.csv` | (xgb, cat, 기존 MLP, 순위 MLP) = (0.25, 0.25, 0.25, 0.25) | −4 | `8e7a465158048efa` | 19.48 |
| `runs/dse_rerank/near_stack_v1_main.csv` | 이력 4구간 가중치(V1) | −38 | `ffcacb3ca9227961` | 19.37 |

- 두 번째 export는 `refusing to replace`로 거부됐고 다섯 파일의 해시는 그대로였다.
- 놓친 정답 분석([`dse_results/miss/dev.json`](../dse_results/miss/dev.json)): dev 정답 123,771쌍 중 후보 안에 있는 것은 29,482쌍(23.8%)이다. 그중 Top20 10,342(현재 결합 적중 수와 같음), 21-50위 5,841, 51-100위 5,912, 101위 이하 7,387이다. 나머지 94,289쌍(76.2%)은 후보에 없다.
- 후보 누락은 드문 상품에 몰린다. 관측 등장 5-19회 상품은 정답의 91.2%가 후보 밖이고, 20-99회는 77.5%, 100회 이상은 38.5%다.
- 후보 안에서는 NoID·MI4·순서 검색이 제안한 상품의 Top20 비율이 59-73%이고, 어느 신경망 검색도 제안하지 않은 상품은 22%다. 가까운 보유자 역거리 0.5 초과 상품은 70.2%가 Top20에 든다. 이력이 가장 긴 사분위는 후보 안 Top20 비율이 31.5%로 가장 낮다(정답 수가 많은데 자리는 20개다).
- Public 결과(사용자 보고, [`public_scores_20261121.json`](../runs/dse_rerank/public_scores_20261121.json)): cmix 0.08951, cnew 0.08949, balanced 0.08942, v1 0.08941, best 0.08935. dev 차이 순서(+31, +27, +13, −4, −38)와 Public 순서가 맞지 않았다.

### cmix 주변 Public 탐색 파일 (2026-11-21)

- 계획은 [`plan/lb-probes.md`](../plan/lb-probes.md), 실행기는 `scripts/lb_probe.py`다. Leaderboard는 전체 test로 계산하므로 Public을 직접 목표로 삼아, 현재 최고 cmix에서 설정 하나씩만 바꾼 다섯 파일을 만들었다. 다시 계산한 cmix는 `near_list_cmix_main.csv`와 SHA256이 같았다([`base_check.json`](../dse_results/lb/base_check.json)).

| 파일 | 바꾼 설정 | SHA256 앞 16자 | cmix와 겹침 | dev 적중 (cmix 대비) |
|---|---|---|---:|---:|
| `runs/dse_rerank/lb_cmix20x2_main.csv` | MLP 구성원 20 + 20 (seed 5-9 추가) | `405976f1b14000c2` | 19.86 | 10,336 (−2) |
| `runs/dse_rerank/lb_cmix_mlp60_main.csv` | 가중치 (0.2, 0.2, 0.3, 0.3) | `6656d10c3601ee26` | 19.66 | 10,346 (+8) |
| `runs/dse_rerank/lb_cmix_mlp40_main.csv` | 가중치 (0.3, 0.3, 0.2, 0.2) | `566aca16092b93e7` | 19.64 | 10,338 (0) |
| `runs/dse_rerank/lb_cmix_g20_main.csv` | 보정 0.20 | `d78d820491fff5a4` | 19.25 | 10,329 (−9) |
| `runs/dse_rerank/lb_cmix_g10_main.csv` | 보정 0.10 | `36b707877d9adf5c` | 19.29 | 10,349 (+11) |

- dev는 export 뒤에 다시 만든 dev case에서 쟀다([`dse_results/lb/dev.json`](../dse_results/lb/dev.json)): 고정 결합 10,342, cmix 10,338. 모든 차이가 ±11건 안이다. 두 번째 export는 거부됐고, `before.sha256` 194개와 `near_*`·`lb_*` 영수증 10개가 모두 일치했다.
- Public(사용자 보고, [`public_scores_20261122.json`](../runs/dse_rerank/public_scores_20261122.json)): 보정 0.10 0.08955(새 최고), MLP 0.6 0.08953, 보정 0.20 0.08949, MLP 0.4 0.08949, MLP 20+20 0.08945.

### 보정 0.10 결합 주변 Public 탐색 2차 (2026-11-22)

- 계획은 [`plan/lb-probes-2.md`](../plan/lb-probes-2.md), 실행기는 `scripts/lb_probe.py --round 2`와 `dse_results/run_lb2.sh`다. 기준은 현재 최고 `lb_cmix_g10_main.csv`(0.08955)이고, 다시 계산한 기준 CSV가 이 파일과 SHA256이 같았다([`base_check.json`](../dse_results/lb2/base_check.json)). "MLP 비중 0.7"은 보정 0.10에서 만들었다(보정 0.15 쪽은 다음 후보로 남김).

| 파일 | 바꾼 설정 (MLP 비중, 보정) | SHA256 앞 16자 | 기준과 겹침 | dev 적중 (기준 10,349 대비) |
|---|---|---|---:|---:|
| `runs/dse_rerank/lb_g10_mlp60_main.csv` | 0.6, 0.10 | `28953e93920995f2` | 19.65 | 10,339 (−10) |
| `runs/dse_rerank/lb_g05_main.csv` | 0.5, 0.05 | `7de60339991c3648` | 19.32 | 10,324 (−25) |
| `runs/dse_rerank/lb_g00_main.csv` | 0.5, 0 | `ff429734ed950556` | 18.74 | 10,289 (−60) |
| `runs/dse_rerank/lb_g10_mlp70_main.csv` | 0.7, 0.10 | `a06bb343dd148385` | 19.37 | 10,337 (−12) |
| `runs/dse_rerank/lb_g05_mlp60_main.csv` | 0.6, 0.05 | `6ae0b110548be2a1` | 19.27 | 10,317 (−32) |

- dev는 export 뒤에 다시 만든 dev case에서 쟀다([`dse_results/lb2/dev.json`](../dse_results/lb2/dev.json)): 고정 결합 10,342, cmix 10,338, 기준 10,349. dev에서는 보정을 더 낮출수록 내려갔다. 두 번째 export는 거부됐고, `before.sha256`, 1차 기록 스냅샷, `near_*`·`lb_*` 영수증 15개가 모두 일치했다.

### 상품 보정 형태 변형 (2026-11-23)

- 계획은 [`plan/post-calibration.md`](../plan/post-calibration.md), 실행기는 `scripts/post_calib.py`와 `dse_results/run_postcal.sh`다. 결합은 당시 최고 `lb_g10_mlp60_main.csv`(0.08956)와 같고 상품 보정 단계만 바꿨다. 다시 계산한 기준 CSV가 이 파일과 SHA256이 같았다([`base_check.json`](../dse_results/postcal/base_check.json)).
- dev 기준 10,339, 복사한 보정 단계로 다시 잰 값도 10,339였다. 변형 9개의 dev(기준 대비): 목표 지수 1.2 +1, 1.5 −13, 2.0 −68, 3.0 −207 / 사용자 행 정규화 후 보정 0.10 +6, 0.20 +13, 0.30 −99 / 반복 균형(IPF) 0.10 −345, 0.30 −2,254 ([`dev.json`](../dse_results/postcal/dev.json)). 목표 지수 변형은 dev 놓친 정답 분석에서 나온 방향이라 dev 수치가 선택과 독립이 아니다.

| 파일 | 변형 | SHA256 앞 16자 | 기준과 겹침 | dev 적중 (기준 10,339 대비) | Public (기준 0.08956 대비) |
|---|---|---|---:|---:|---:|
| `runs/dse_rerank/pc_row20_main.csv` | 행 정규화 후 보정 0.20 | `dd71ff876a92db91` | 18.62 | 10,352 (+13) | 0.08937 (−0.00019) |
| `runs/dse_rerank/pc_row10_main.csv` | 행 정규화 후 보정 0.10 | `19b4e719865875cb` | 19.83 | 10,345 (+6) | 0.08954 (−0.00002) |
| `runs/dse_rerank/pc_tgt12_main.csv` | 목표 E^1.2 | `d76ada7a8a5fae24` | 19.63 | 10,340 (+1) | 0.08958 (+0.00002) |
| `runs/dse_rerank/pc_tgt15_main.csv` | 목표 E^1.5 | `b0f62e8aa4012146` | 19.16 | 10,326 (−13, below base on dev) | 0.08935 (−0.00021) |
| `runs/dse_rerank/pc_tgt20_main.csv` | 목표 E^2.0 | `2c864a2e6caa8014` | 18.42 | 10,271 (−68, below base on dev) | 0.08903 (−0.00053) |

- 다섯 파일 validator OK. 두 번째 export는 거부됐고, `before.sha256`, 1차 기록 스냅샷, `near_*`·`lb_*`·`pc_*` 영수증 20개가 모두 일치했다.
- Public은 2026-11-24 사용자 제공 Kaggle 제출 화면에서 기록했다([점수 원본](../runs/dse_rerank/public_scores_20261124.json)). 도구로 업로드하거나 Kaggle을 조회하지 않았다. `pc_tgt12`가 새 최고이며, 상대 개선은 이전 최고 대비 약 0.0223%다.
- dev 최고인 `row20`의 Public 하락으로 이전의 약 0.0897 예상은 틀렸다. dev 적중 수를 Public에 선형 환산하지 않는다. 실험 당시의 "+54 dev면 0.09" 추정도 예측 기준으로 쓰지 않는다. 11월 24일 당시 0.09까지 실제 Public 격차는 0.00042였다.

### tgt12와 row10의 점수·순위 결합 및 로컬 CV (2026-11-24)

- 사용자 요청으로 원점수 결합과 CSV 순위 결합을 각각 5개 비중으로 비교했다. 계획은 [`plan/calibration-blend.md`](../plan/calibration-blend.md), 실행기는 `scripts/calib_blend.py`와 `dse_results/run_calib_blend.sh`다.
- 점수 결합은 각 사용자의 전체 후보 점수 합을 1로 맞춘 뒤 가중 평균한다. 순위 결합은 부모 Top20의 합집합에서 가중 평균 순위를 쓰고, 한쪽에 없는 상품은 21위로 처리한다. `t65`는 tgt12 65% + row10 35%다.
- 로컬 분할은 기존 dev와 holdout이며 같은 데이터의 겹치는 재분할이다. 두 분할 모두 선택에 사용했으므로 독립 확인이나 서로 배타적인 2-fold CV가 아니다. 각 분모는 123,263, 합산 분모는 246,526이다. tgt12는 dev 10,340·holdout 10,298, row10은 10,345·10,280이다.
- 후보는 합산 적중, 두 분할 중 작은 적중 차이, 사전 고정 순서로 정렬했다. 로컬 최고 rank_t65는 기준 tgt12의 합산 20,638건에서 20,648건으로 증가했다. 합산 Recall은 0.083715308에서 0.083755872, 상대 개선은 0.0485%다. 이 차이를 Public 예상치로 환산하지 않는다([`cv.json`](../dse_results/calib_blend/cv.json)). Public은 11월 25일 사용자 제출 결과로 아래에 갱신했다.

| 후보 | dev 적중 차이 | holdout 적중 차이 | 합산 차이 | 내보냄 |
|---|---:|---:|---:|---|
| `rank_t65` | +8 | +2 | +10 | 예 |
| `rank_t50` | −1 | +10 | +9 | 예, dev 기준 미달 |
| `score_t80` | +1 | +3 | +4 | 예 |
| `rank_t80` | −1 | +3 | +2 | 예, dev 기준 미달 |
| `score_t65` | +3 | −2 | +1 | 예, holdout 기준 미달 |
| `rank_t35` | −7 | −2 | −9 | 아니오 |
| `score_t20` | +1 | −10 | −9 | 아니오 |
| `rank_t20` | +6 | −17 | −11 | 아니오 |
| `score_t35` | −4 | −8 | −12 | 아니오 |
| `score_t50` | −4 | −11 | −15 | 아니오 |

| 파일 | SHA256 |
|---|---|
| `runs/dse_rerank/cb_rank_t65_main.csv` | `17586463661de329c2488c05120b37909b496149118a0d641efd654ff184ffba` |
| `runs/dse_rerank/cb_rank_t50_main.csv` | `14f2a0dfa918513c4a6823d851bfd719f8ac92bbefef7accb7a8839023346b42` |
| `runs/dse_rerank/cb_score_t80_main.csv` | `0f9f2c4f23595465f30130fd987362fcd6219641cd4db412bb296f109b630312` |
| `runs/dse_rerank/cb_rank_t80_main.csv` | `f4e10c2eae80a936acaa49c73c3b564217bb4cba382825b036f3ef40238f30d4` |
| `runs/dse_rerank/cb_score_t65_main.csv` | `995800290c52a0378f1903193b85e78a574a586e1ece31fc2046f27d36de54c2` |

- 다섯 파일은 각각 test 사용자 36,043명 × 서로 다른 미관측 상품 20개이며 validator CLI가 모두 OK를 반환했다. 부모와 선택 파일 사이에 동일한 전체 추천 집합은 없다. rank_t65는 tgt12와 비교해 3,545명의 추천이 다르고, rank_t80은 146명만 다르다([`export.json`](../dse_results/calib_blend/export.json)).
- 두 부모와 점수·순위 방식의 네 끝점 CSV가 원본 SHA256과 일치했다. 두 번째 export는 덮어쓰기를 거부했다. `before.sha256`, `round1_records.sha256`, 기존 및 새 CSV 영수증 25개가 모두 일치했다. 저장한 로컬 Top20 배열 24개를 숨긴 정답과 직접 대조해 적중·집합 해시·선택 순서를 확인했다([검증 로그](../dse_results/calib_blend/logs/cv_verification.log)).
- runner는 exit 0으로 완료했고 세 case의 이번 scratch는 해제했다. 다른 tmpfs 데이터는 건드리지 않았다. 당시 runner는 업로드하지 않았고, 사용자가 11월 25일 다섯 파일의 제출 결과를 제공했다.

### 결합 후보 Public 결과 (2026-11-25)

사용자가 제공한 Kaggle 제출 완료 스크린샷에서 다섯 점수를 기록했다. API로 조회한 결과가 아니며, 공동 최고는 화면의 소수점 다섯 자리 표시 기준이다. [원본 점수 기록](../runs/dse_rerank/public_scores_20261125.json).

| 파일 | Public | 이전 최고 tgt12 대비 | 로컬 합산 적중 차이 |
|---|---:|---:|---:|
| `cb_score_t80_main.csv` | **0.08960** | +0.00002 | +4 |
| `cb_rank_t50_main.csv` | **0.08960** | +0.00002 | +9 |
| `cb_rank_t65_main.csv` | 0.08957 | −0.00001 | +10 |
| `cb_rank_t80_main.csv` | 0.08956 | −0.00002 | +2 |
| `cb_score_t65_main.csv` | 0.08954 | −0.00004 | +1 |

현재 최고는 `score_t80`과 `rank_t50`의 0.08960이고, 0.09까지 차이는 0.00040이다. 로컬 합산 최고였던 rank_t65는 Public 최고가 아니며, dev −1이었던 rank_t50은 공동 최고다. 로컬 적중 차이로 Public 순위를 예측하지 않는다.

`scripts/publish_models.py`는 최신 점수 기록의 SHA256을 기존 export 영수증과 대조하고, 두 최고 레시피를 `is_best_public=true`로 표시한다. 저장소 루트에서 `PYTHONPATH=.:scripts python scripts/publish_models.py best`로 두 레시피를 조회할 수 있다. 이 명령은 학습이나 파일 생성을 하지 않는다. 사용자 지시에 따라 추가 제출 CSV 생성은 중단했다.

### Saved-model Release 20261124

[비공개 GitHub Release](https://github.com/myunhh/ssu-amazon-topk-rec/releases/tag/submission-models-20261124)에 당시 최고점 `pc_tgt12_main.csv`와 결합 후보 다섯 개를 개별 CSV로 제공한다. 11월 25일 사용자 제출로 `cb_score_t80_main.csv`와 `cb_rank_t50_main.csv`가 Public 0.08960으로 공동 최고가 됐다. Release에 포함된 manifest와 검증 영수증은 11월 24일 게시 당시의 스냅샷이다. main의 manifest와 [최신 Public 기록](../runs/dse_rerank/public_scores_20261125.json)은 다섯 제출의 실제 점수를 반영한다.

현재 main에는 위 여섯 CSV와 공통 재랭커 가중치 24개가 원래 경로로 직접 포함돼 있다. [README의 파일·모델 링크](../README.md)에서 접근한다. 대용량 candidate 가중치와 특징 파일은 Release에 유지한다. 기존 실패 실행 백업과 실험 기록은 사용자 선택에 따라 삭제하지 않았다.

| Asset | 내용 |
|---|---|
| `rerankers-provenance.tar.gz` | XGBoost 3개, CatBoost 1개, pointwise MLP 10개, listwise MLP 10개, 분위수 경계·feature 순서·설정, 원본 T6 bag3 검증 CSV, protocol·lock·검증 기록 |
| `candidate-models.tar.gz` | final case의 전 world 후보 생성 가중치·NoID/MI4 factor·Top100 및 완료 영수증 |
| `static-features.tar.gz` | protocol에 SHA256으로 고정된 item/review/text/image feature 파일 10개 |
| `manifest.json`, `SHA256SUMS` | 코드 commit, 환경, 파일별 SHA256, 모델 구성, Public 상태와 로컬 CV 근거 |

가중치 저장·로딩은 `scripts/mlp_checkpoint.py`, 재현·패키징은 `scripts/publish_models.py`다. 원래 MLP 학습은 가중치를 남기지 않았으므로 동일 final 설정으로 20개를 복원하여 저장했다. 실행은 3,527.47초 후 exit 0으로 완료했다. 별도 프로세스로 로드한 20개 모델의 float32 예측이 학습 직후 배열과 원소별로 정확히 같았고, 두 부모 및 제출 CSV 여섯 개의 SHA256이 기존 파일과 일치했다. 여섯 validator가 모두 OK이며 각 파일은 36,043명 × 서로 다른 미관측 상품 20개다. 네 world의 frame 영수증과 frozen source도 변하지 않았다([검증 기록](../dse_results/publication/verification.json)).

`weights_only=True` 로딩, feature 순서 불일치 거부, 기존 체크포인트 덮어쓰기 거부를 사용한다. CPU throwaway 검사는 item embedding 유무, NaN·범위 밖 입력, 정확한 예측 왕복, 오류 입력과 원본 보존을 통과했다. 재현 완료 후 이번 final scratch만 해제했다. 새 clone의 전체 재구성은 별도로 실행하지 않았으며 아래 명령은 같은 frozen 경로와 저장 가중치를 사용한다.

#### 저장 모델에서 여섯 CSV 재현 확인

원본 데이터 네 파일은 배포하지 않는다. manifest의 데이터 SHA256과 같은 `train.csv`, `train_reviews.jsonl`, `test.csv`, `item_meta.jsonl`이 필요하다. 기존 작업 공간의 파일을 덮어쓰지 않도록 **새 clone**에서 실행한다. Release를 읽을 GitHub 권한과 데이터 이용 자격이 필요하다.

1. CUDA 환경을 준비한다. 이번 환경은 Python 3.13.9, PyTorch 2.14.1+cu130, NumPy 2.3.5, pandas 3.1.1, SciPy 1.16.3, XGBoost 3.4.1, CatBoost 1.2.10, NVIDIA GB10이다. 모델 압축 해제 후 tmpfs 여유 40 GiB와 디스크 여유 1 GiB를 실행 전에 검사한다. 다른 장비·버전의 비트 단위 동일성은 보장하지 않으며 해시가 다르면 실패한다.

2. 새 clone에 Release를 내려받고 SHA256을 확인한다.

   ```sh
   gh repo clone myunhh/ssu-amazon-topk-rec ssu-topk-release
   cd ssu-topk-release
   repo=$PWD
   assets=$(mktemp -d /dev/shm/submission-download.XXXXXX)
   gh release download submission-models-20261124 \
     --repo myunhh/ssu-amazon-topk-rec --dir "$assets"
   (cd "$assets" && sha256sum -c SHA256SUMS)
   git checkout "$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["code_commit"])' "$assets/manifest.json")"
   for bundle in candidate-models static-features rerankers-provenance; do
     tar -xzf "$assets/$bundle.tar.gz" -C "$repo"
   done
   mkdir -p "$repo/runs/dse_rerank"
   cp -n "$assets"/*_main.csv "$repo/runs/dse_rerank/"
   ```

3. `RAW`를 원본 네 파일이 있는 절대 경로로 설정하고 final case에 연결한다.

   ```sh
   RAW=/absolute/path/to/kaggle-data
   export REC_DATA_DIR="$RAW"
   case_data="$repo/runs/cf_candidate_upgrade/cases/final/data"
   mkdir -p "$case_data"
   for name in train.csv train_reviews.jsonl test.csv item_meta.jsonl; do
     ln -s "$RAW/$name" "$case_data/$name"
   done
   ```

4. frozen source로 후보 특징을 재구성하고 저장된 모델에서 추론한다.

   ```sh
   cd "$repo/runs/cf_candidate_upgrade/execution"
   PYTHONPATH="$PWD:$repo/scripts" python -u "$repo/scripts/publish_models.py" replay
   ```

   명령은 저장된 candidate 모델을 재사용하고 MLP 20개를 로드한다. 예측과 CSV 바이트를 다시 계산해 학습 영수증 및 다운로드된 CSV 해시와 비교한다. 원본 CSV는 덮어쓰지 않으며, 여섯 validator가 성공해야 완료한다. 정상 완료 후 이번 case의 큰 scratch만 해제한다. `build`는 가중치가 없는 최초 복원용이므로 Release 재현에는 사용하지 않는다.

### 최종 산출물 검증

- `python -m src.validate_submission runs/cf_candidate_upgrade/submission.csv`가 `OK`를 반환했다.
  36,043명의 정확한 test cohort, 사용자당 서로 다른 유효 상품20개, 관측 상품 추천0개를 확인했다.
- 새 CSV SHA256은 `86ea667cfe6bb35e5c03fa9c9631f8be109641cec3d8f9f6d752325af301ac62`다.
  루트 원본 SHA256은 `440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5`로 유지됐다.
- 실제 분할을 재구성해 관측/정답 CSV와 대조했다. dev·confirm의 관측/정답 교집합은0이고,
  각 case의 리뷰 key가 관측 key와 정확히 같았다. 216개 모델과 15개 특징 receipt의 world identity도 해당 분할과 일치했다.
- 저장한 dev·confirm bag3 CSV를 원본 정답으로 평가한 hit 벡터가 저장 벡터와 일치했다.
  main/full의 모든 seed·bag hit 벡터 합계도 결과 JSON과 일치했다.
- 누락된 raw 입력을 가진 임시 run은 실제 `run` 경로에서 export 전에 거부했고 CSV를 생성하지 않았다.
  frozen source·입력 hash 검사도 통과했다. 임시 run은 검사 후 삭제했다.
- `final_verification.json`, `export.json`, `comparison.json`, `selection.json`과 각 case의 `finished.json`을 보존한다.
  위 검증은 이 세션의 직접 실행 결과다. 독립·교차 모델 심사는 수행하지 않았다.

## 0.07931 기준 추가 랭킹 실험 (2026-11-17)

사용자가 `submissions/ordering_rank411.csv`의 Public **0.07931**을 보고했다. root `submission.csv`와 같은 파일이다.
이 점수는 사용자 관측이며 도구로 다시 제출해 확인하지 않았다. 아래 새 실험은 미채택했고 새 Public 점수는 없다.

- `src.gpu.hillclimb preflight` exit 0. 기존 주력 9,298/123,263 및 기존 hit 벡터 hash를 재현했다.
  관측 사용자 순서의 128명 블록으로 탐색 21,632명과 확인 14,411명을 나눴다.
- `ruff check src/gpu/hillclimb.py tests/test_gpu_hillclimb.py` 통과.
  `pytest tests/test_gpu_hillclimb.py -q`는 **12 passed in 1.25s**였다.
  실제 작은 XGBoost 학습, world 간 query 분리, batch 경계의 완전한 query 보존, alpha0,
  점수 단위 불변성, 확인 label 비사용, 전체 정답 분모, 승격·변조 거부를 검사했다.
- pairwise seed0/1/2와 NDCG seed0, 총 4개 모델을 각각 1,000 rounds 실제 학습했다.
  모델마다 g1/g2/g3의 27,419,804행, 108,129개 query, 106개 특징을 사용했다.
  현재 Conda의 XGBoost 3.4.1 CPU hist 16 threads를 썼다. 신경망 재학습이나 다운로드는 없었다.
- 각 모델은 s0 전체 9,162,830행을 예측했다. 저장 모델의 실제 2,048행 재추론은 최대 오차 0이었다.
  모델별 `completion.json`에 오류 0, 학습 행과 rounds, 모델·예측 hash가 기록돼 있다.
- `search` exit 0, wall 1,214.26초. CatBoost 50%를 유지했다.
  pairwise와 NDCG의 10% 순위 결합은 탐색에서 각각 5,630개로 동률이었다.
  고정 동률 규칙으로 pairwise를 선택했다. 25%와 50% 순위 결합은 더 낮았다.
- `confirm` exit 0, wall 1,191.02초. pairwise의 두 seed를 추가한 뒤 설정과 예측 hash를 봉인하고 확인 집합을 평가했다.
  이후 설정을 다시 선택하거나 기준을 낮추지 않았다.

| 집합 | 분모 | 기존 주력 적중 | 새 3-seed 결합 적중 | 차이 |
|---|---:|---:|---:|---:|
| 전체 s0 | 123,263 | 9,298 | 9,316 | +18 |
| 탐색 사용자 | 73,965 | 5,610 | 5,612 | +2 |
| 확인 사용자 | 49,298 | 3,688 | 3,704 | +16 |

확인 사용자의 짝·홀 차이는 +9/+7로 통과했지만, 전체 +50 기준에는 미달했다.
개별 seed의 전체 차이는 +9/-4/-28이다. 마지막 seed가 -10 하한에 못 미쳐 seed 기준도 실패했다.
블록 bootstrap 참고 95% 구간은 Recall 차이 [-0.00024447, 0.00052651]로 0을 포함한다.
과거 s0 선택 편향을 보정한 구간은 아니며, 최종 legacy 블렌드나 Public 개선의 증거로 사용하지 않는다.

`python -u -B -m src.gpu.hillclimb export`는 exit 0으로 `not_promoted`, `new_csv: null`을 반환했다.
최종 test용 ranking 학습과 새 CSV 생성은 실행하지 않았다. 기존 두 CSV의 SHA256은 아래 원본 값 그대로다.
실패 후보를 개선본이라고 전달하지 않으며, 이번 실행의 제출 파일은 여전히 기존 `submission.csv`다.

증거는 `runs/gpu_ladder/hillclimb_07931/`의 `baseline.json`, `protocol.json`, `search/results.json`,
`models/validation/*/completion.json`, `selection_frozen.json`, `confirmation/comparison.json`, `export.json`에 있다.
판단 기록은 `decision.tsv`다. 계획은 동일 세션 self review를 통과했으며 독립·다른 모델 검토는 수행하지 않았다.

## 서버 단독 입력·학습 경로 전환

- Kaggle 원데이터 5개 파일 다운로드 완료: train.csv, test.csv, item_meta.jsonl, train_reviews.jsonl, sample_submission.csv.
- 제공 상품 이미지 19,547개 중 19,543개 다운로드 완료, 결측 4개. 성공 이미지 합계 396,673,035 bytes.
- `src/gpu/prepare.py all` exit 0. 세계7개와 리뷰615,942행의 고정 hash 검증 통과.
  MiniLM (19547,384), BGE (19547,768), rich BGE (19547,1024), 리뷰 (615942,384), CLIP (19547,512) 생성 완료.
  FashionSigLIP 이미지·텍스트도 전체 19,547개를 CUDA에서 인코딩했다. 입력·revision·출력 해시는 각 manifest에 기록했다.
- `run_pipeline.sh --help`, 변경한 셸 3개의 `bash -n`, pipeline·export·stack·회귀 테스트 파일의 ruff 통과.
- 과거 CSV 없는 export의 정상 제출 검증 및 seen·항목 수·cohort 오류 거부 회귀: **1 passed in 1.32s**.
  기존 export 계약 2개도 통과했고, 과거 실제 CSV가 필요한 1개는 skip했다.
  새 테스트 fixture에 timestamp/rating이 빠진 두 실패는 실제 Histories 스키마에 맞춰 수정한 뒤 위 한정 테스트로 확인했다.
- 이미 실행한 export 검사를 제외한 나머지 계획 범위: `pytest tests/test_gpu_stack.py -k 'not export' -q`,
  **52 passed, 5 skipped, 4 deselected in 3.73s**. 파일 전체 검사 범위를 두 부분으로 나누어 확인했다.
- `run_pipeline.sh` 전체 실행 **exit 0**, wall time 37,148.65초(약 10시간 19분).
  준비·기본 모델·후보·특징·expert·legacy·대조군·개선 실험·최종 deployment와 CSV 검증을 모두 완료했다.
  소스 해시는 `runs/gpu_ladder/pipeline/source.sha256`에 고정했다.
- 대조군 spec은 101열, 선택된 `ordering` deployment는 순서 특징 5개를 더한 106열이다.
  XGBoost 1500 rounds·3 seed, CatBoost 1000 iterations, 확률 50:50, count factor 0.8은 동일하다.
- `submission.csv`: **36,043명 × 사용자당 서로 다른 상품 20개**, 관측 상호작용 0개.
  상품 범위·헤더·정확한 test cohort 검사와 `python -m src.validate_submission submission.csv`의 `OK`를 확인했다.
  `submissions/ordering_rank411.csv`와 동일 SHA256:
  `440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5`.
- 출력 검증 영수증: `runs/gpu_ladder/pipeline/submission.json`.
  최종 학습·promotion 로그: `runs/gpu_ladder/pipeline/logs/selected_deployment.log`.
  이 자동화는 Kaggle 제출을 실행하지 않았다. 이후 사용자가 같은 파일의 Public 0.07931을 보고했다.

### 고정 s0 검증 결과

아래 수치는 XGBoost/CatBoost 50:50 혼합의 적중 수다. 분모는 모두 123,263이다.
최종 test CSV의 4:1:1 rank 결합에 대한 Public 점수가 아니다.

| 구성 | 검증 적중 수 | 판정 |
|---|---:|---|
| control | 8,993 | 비교 기준 |
| ordering_shuffled | 8,987 | 순서 교란 음성대조, 배포 대상 아님 |
| ordering | 9,298 | control·교란 모델 양쪽의 모든 고정 게이트 통과, 최종 선택 |
| e1, NoID/MI4 5-seed | 9,018 | bag·짝홀·mixture 게이트 미달, 제외 |

`ordering`의 control 대비 bag 증가량은 355, 혼합 증가량은 305다. 교란 모델 대비 각각 353, 311이다.
E1은 bag +7, 혼합 +25여서 기존 임계값을 통과하지 못했다. E1이 미통과했으므로 조건부 결합 실험은 실행하지 않았다.
비교 원본은 각 모델의 `runs/gpu_ladder/stack/<label>/validation/compare_*.json`,
최종 선택은 `runs/gpu_ladder/pipeline/selection.json`에 있다. 단독 expert 보고서는
`runs/gpu_ladder/pipeline/logs/five_seed_experts.log`에 기록했다.

5-seed expert 실행은 로그 생성·마지막 기록 시각 기준 약 3시간 40분이었다. 이는 이번 장비의 관측이며 일반적인 속도 보장은 아니다.
반복 사용한 s0의 선택 편향과 저장 순서 신호의 데이터셋 의존성은 남아 있다.

새 경로는 원데이터와 공개 인코더로 입력을 생성한다. 과거 전송 입력을 받거나 historical CSV를 필수로 요구하지 않는다.
리뷰·legacy CLIP·기본 attention의 누락된 생성 설정을 명시적으로 복원하므로, 과거 #41과의 바이트 동일성을 주장하지 않는다.

## Conda GB10 환경 검증 (2026-11-16)

| 항목 | 관측 결과 |
|---|---|
| 실행 환경 | Conda `base`, `/home/yhmin/anaconda3/bin/python`, Python 3.13.9, Linux aarch64, NVIDIA GB10, 드라이버 580.142 |
| GPU 패키지 | torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA runtime 13.0 |
| 환경 전용 setup | `scripts/gpu_setup.sh --env-only` exit 0. 데이터 다운로드와 모델 fitting 없이 설치·검증 종료 |
| 의존성 검사 | setup의 `python -m pip check`가 `No broken requirements found.` 출력 |
| 공유 base 호환성 | pandas 3.1.1, Streamlit 1.56.0, Bottleneck 1.6.1. 기존 Streamlit의 pandas<3 충돌과 Bottleneck 버전 경고 해소 |
| NVIDIA wheel | cuSPARSELt 0.8.1의 잘못된 `manylinux2014_sbsa` 태그를 표준 wheel 도구로 `aarch64`로 수정. 패키지 버전·runtime payload RECORD 동일성 검사 통과 |
| native library 보존 | 설치 전후 `libcusparseLt.so.0` SHA256 `fbb03bbf8d2238670f24256c5452281c2a660162899b838bb4d0cc06dad027df` 일치 |
| 실제 CUDA | 64×64 행렬곱·backward·synchronize 성공. gradient가 기대값 128과 일치 |
| 잘못된 환경 거부 | 세 런처의 Conda 미활성·없는 Python 경로 6건, `--env-only stack` 1건이 모두 exit 2. 설치·학습 생성물 없음 |
| 모델 소스 보존 | 변경 전 `src/`의 Python·lock 파일 125개 SHA256과 모두 일치. 모델 구조·학습 설정·데이터 분할·추론 코드 수정 없음 |
| 패키지 실제 import | torchvision, sentence-transformers, transformers, open_clip, timm, XGBoost, CatBoost, LightGBM, kagglehub 모두 성공 |
| Conda CLI | `train_frozen`, `train_ft`, `encode_text`, `stack`의 `--help` 모두 exit 0, stderr 없음. `gpu_run.sh invalid`는 CUDA 확인 후 기대한 exit 2 |
| 기존 모델 GPU 실행 | 합성 입력으로 NoID·MI4의 CPU/GPU 출력 비교(`atol=rtol=1e-4`), GPU backward와 gradient 유한성 검사 통과. optimizer 갱신·가중치 저장 없음 |
| factor 회귀 검사 | `OMP_NUM_THREADS=4 python -m pytest tests/test_gpu_factors.py -q`: **4 passed in 18.56s** |
| 정적 검사 | 서버 셸 3개의 `bash -n`, `scripts/gpu_repair_wheel.py`의 ruff 통과 |

첫 setup은 패키지 설치 뒤 Streamlit 충돌과 NVIDIA wheel 태그 오류를 발견해 중단했다. 오류를 무시하는 방식은
사용하지 않았다. Streamlit을 호환 버전으로 갱신하고 NVIDIA wheel metadata와 RECORD를 재생성한 뒤 재검증했다.
별도 `.venv`는 생성하지 않았다. **위 환경 검증 단계 당시**에는 대회 데이터 다운로드, 전체 학습, 최종 추론·CSV 생성,
Kaggle 제출을 실행하지 않았다. 이후 서버 단독 실행의 진행 상황은 위 항목에 따로 기록한다.

## 이전 Mac 준비 검증 (2026-11-16)

아래 검증에서는 모델을 한 번도 fitting하지 않았다. 서버용 런처는 Mac에서 실행하면 설치·학습 전에 종료한다.

| 항목 | 실행한 검사 | 관측 결과 |
|---|---|---|
| 입력 전송 | Gram 그룹을 Release에서 새 clone으로 fetch·verify, 재실행 | 8개 파일 해시 일치, 재실행 시 8개 생략, 압축 임시 파일 0개 |
| 불완전 전송 | 일부 파일만 기록된 lock으로 fetch·verify | 다운로드 전에 거부하는 테스트 통과. stack 업로드는 아직 완료 확인 전 |
| 기존 특징 | `src.gpu.stack check --rows 3000` | 7개 world 모두 기존 101개 이름 일치 |
| 저장 모델 추론 | 같은 명령으로 XGBoost·CatBoost의 s0 첫 3,000행 비교 | 두 모델 모두 최대 절대오차 0 |
| 기존 평가 | 같은 명령으로 저장 예측 평가 | seed0 8,924, bag3 8,931, 혼합 9,001. 기존 per-user hit 벡터와 일치 |
| CSV 내보내기 | 같은 명령으로 기존 혼합 예측 내보내기 | 40번 SHA256 `63542f811431b60737526e85803b6d478c04e2e54f3cb1e5df88aee6d32743c9`, 41번 `32f990d6c938529bf20224e93d46ebbd45425440b437d1f740c6704ae1aca275`. 둘 다 원본 바이트와 일치 |
| 순서 입력 | `src.gpu.ordering verify` | 원본 리뷰 SHA256 `033c56b09376255539d801f7f9cb6eac59fa1e55d0f64cb4e1477d02caeb1611`, 615,942행, 36,043명. train.csv 쌍과 일치 |
| 실제 순서 특징 | `src.gpu.ordering build --mode observed --worlds s0` | 9,170,042행 × 5개 특징, 관측 순번이 있는 사용자 36,043명, density 0.7990541317201945 |
| 재랭커 연결 | s0 기본 root에 `ordering_observed` 추가, 첫 512행 조립 | 106개 특징, 추가 5열 모두 유한값 |
| 누수·경계·무결성 1차 | `pytest test_gpu_ordering.py test_gpu_stack.py test_gpu_bundle.py test_gpu_emit.py -k 'not export_reproduces_submission_41'` | 84 passed, 학습 테스트 4 skipped, 실제 CSV 테스트 1 deselected. 실제 CSV 경로는 위 CLI에서 검사 |
| 리뷰 수정 후 승격 회귀 검사 | `pytest tests/test_gpu_stack.py -k 'not export_reproduces_submission_41'`, 두 변경 파일의 ruff | 55 passed, 학습 테스트 4 skipped, CSV 테스트 1 deselected. 린트 통과 |
| 선택하지 않은 입력 그룹의 부재 | `pytest tests/test_gpu_bundle.py`, 해당 파일의 ruff | 23 passed, 린트 통과. 선택 그룹은 정상 복원·검증되고, 선택하지 않은 그룹은 0·1·2개 파일이 있어도 이를 막지 않음. 불완전한 그룹을 직접 검증하면 거부 |
| 린트·셸 | 변경한 8개 Python 파일의 ruff, 4개 서버 스크립트의 `bash -n` | 통과 |
| Mac 차단 | `gpu_setup.sh`, `gpu_run.sh`, `gpu_stack.sh`를 실제 실행 | 모두 exit 2, Linux 서버에서 실행하라는 메시지. 설치·학습 없음 |
| Linux 의존성 해석 | Python 3.12, x86_64-manylinux_2_28 대상으로 `uv pip compile` | 성공. torch 2.15.0, XGBoost 3.4.1, CatBoost 1.2.10, LightGBM 4.7.0, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1 |

단위 검사는 숨긴 리뷰 행의 이동·삭제 불변성, 분할된 사용자 블록, 경계 반경, 자기 소비 차단,
관측 이력이 없는 사용자, 순서와 독립적인 교란, 변경된 입력·출력 캐시, 실패·변경된 승격 결과 거부를 포함한다.
리뷰에서 발견한 두 허점도 수정했다. 승격은 검증 당시 s0 입력·manifest·world와 현재 값을 대조하고,
대조군 비교는 공통 입력·world·metadata가 다른 실행을 거부한다. 특징 재생성, label 변경,
world 변경, metadata 변경은 회귀 검사에서 거부됐고, 유효한 추가 root와 비기본 대조군은 통과했다.
순서 특징의 점수 효과는 측정하지 않았다. `probe`는 합성 fixture에서만 실행했다.

서버 학습과 CUDA는 아직 미검증이다. 실제-length fit, Linux에서의 설치, 전체 행 추론 오차,
실제·교란 순서 ablation 점수는 서버 실행 후 기록한다. 독립 리뷰 `ServerAcceptanceReview`는
R1·R2·C1~C3·F1이 해결된 후보에 PASS를 부여했다. 이는 코드 준비에 대한 판정이며,
진행 중인 stack Release 업로드의 완결성이나 서버 학습 성공을 보증하지 않는다.

## 이전 검증 기록 (Mac 학습 중단 지시 전)

| 항목 | 방법 | 결과 |
|---|---|---|
| 세계 분할 | `tests/test_gpu_worlds.py`: 7개 세계를 기존 `candidate_expansion.data_world`와 비교 | 일치. 관측 행 s0/s1/s2 492,171, g1~g3 394,462, test 615,942 |
| NoID 레시피 이식 | `train_frozen` 1 epoch, s0, seed 0, MPS | loss 9.48415025, 정답 3,409 (기존 기록 9.484150 / 3,409) |
| MI4 레시피 이식 | 같은 조건 | loss 9.33637935, 정답 4,672 (기존 9.336379 / 4,674; 차이 2는 float16 factor 반올림) |
| 특징 생성 | `tests/test_gpu_emit.py`: 기존 NoID g1 체크포인트 → factor → `emit`, 기존 `X.npy`의 512명과 비교 | float32 factor: z·logit 오차 < 1e-4, 확률 < 1e-6, 순위 차 ≤ 1. float16: z·logit < 2e-2, 순위 차 중앙값 0 |
| 재랭커 입력 호환 | 생성한 특징 루트를 `push_virtual.Frame`에 연결 | 101개 특징으로 로드 |
| 텍스트 인코더 | `encode_text`로 BGE-large 64개 재인코딩 | 기존 `item_bge_large_rich.npy`와 cosine 1.0 |
| 이미지 인코더 | `encode_image`, 작은 SigLIP, 16장 | 단위 벡터, FashionSigLIP과 쌍별 cosine 상관 0.906 |
| Content-Gram 교체 | `gram_swap`에 원본 임베딩을 넣어 g1 재생성 | 기존 특징과 모든 값 동일, 가중치 정확히 8.4 |
| 이미지 타워 분할 | `token_cache --limit 512` | 캐시 토큰 → 헤드 출력이 기존 임베딩과 cosine ≥ 0.9999998 |
| 대조군 재현 | `src.gpu.compare`를 대조군 자신에 적용 | bag 8,931, 혼합 9,001, 차이 0 |
| GPU 쪽 의존성 | xgboost·lightgbm·catboost import를 막고 GPU 쪽 모듈 전부 import | 성공 |
| 단위 테스트, 린트 | `pytest tests/test_gpu_*.py`, `ruff check src/gpu` | 통과 |
| 새 환경 설치 | 저장소를 새로 clone, Python 3.12 새 venv(xgboost·lightgbm 없음)에서 `scripts/gpu_setup.sh`를 그대로 실행 | 설치, Release에서 core 입력 다운로드, 입력·세계 7개 해시 검증, 테스트 통과 (5분). 이 환경에서 NoID 1 epoch도 loss 9.48415024 / 3,409로 동일. 이식 가능한 테스트 5개 파일은 34개 통과, 8개 건너뜀(Mac 전용 비교) |
| Linux 의존성 해석 | `uv pip compile requirements-gpu.txt --python-platform x86_64-manylinux_2_28 --python-version 3.12` | 해석 성공 (torch 2.15.0, transformers 5.23.0, sentence-transformers 6.3.0, open-clip-torch 4.2.2, pandas 3.1.1, numpy 2.5.5) |
| 전체 토큰 캐시 | `token_cache --device mps`, 19,547개 | 415초, 5.9GB, 이미지 없는 4개는 0, 재현 cosine ≥ 0.9999998 |
| 미세조정 흐름 | `train_ft` 30 step, s0, seed 0, MPS, `--tokens-on-cpu --grad-items 64 --batch 64` | 학습 전 정답 3,409 = 시작 모델 3,409 (step-0 게이트 통과), 30 step 후 3,414, factor·영수증 저장 |
| seed 병렬 학습 | seed 0·1을 별도 프로세스로 세계 7개 1 epoch, 이후 영수증 재생성 | 세계 7개 영수증 생성. 2-seed 앙상블 s0 3,864 (단일 seed 3,409) |
| 입력 묶음 | `scripts/mac_pack_inputs.sh core`, `images` 후 새 clone에서 `scripts/gpu_setup.sh images` | Release `gpu-inputs-v1`에 142MB, 1.29GB 자산. 새 clone에서 다운로드·해제 후 이미지 포함 19,548개 파일 해시 일치. pip으로 설치한 open_clip 4.2.2에서 이미지 타워 분할 테스트 통과 (35개 통과, 7개 건너뜀) |
| 7개 세계 특징 생성 | `emit`을 2-seed smoke expert의 세계 7개에 실행 | 모든 세계에서 Mac 정답 수 = 학습 쪽 영수증 정답 수 |
| 결과 전송 왕복 | `gpu_push_factors.sh` → Release → 다른 checkout에서 `mac_fetch_factors.sh` (macOS에서 실행) | factor·영수증·method 파일 sha256 동일, `report`가 읽음 |
| Mac 스택 검증 경로 | `scripts/mac_stack.sh validate`: NoID 특징을 1 epoch·2-seed smoke expert로 교체 | 끝까지 실행. bag 8,856(대조군 8,931 대비 −75), 혼합 8,884(9,001 대비 −117), `promote: false`. 약한 expert를 넣으면 게이트가 막는다는 것을 확인 |
| Mac 배포 경로 | `scripts/mac_stack.sh deploy` (같은 smoke 특징) | 끝까지 실행. CSV 2개 생성, 각각 36,043명 × 중복 없는 미관측 상품 20개, 1:1:1 대조 CSV 바이트 일치 검사 통과. 두 CSV와 smoke 모델은 검증 후 삭제했다 |

## 이전 Mac 검증 당시 확인하지 못한 것

- **CUDA에서는 아무것도 실행하지 않았다.** VRAM 사용량, 속도, runbook의 시간 추정은 모두 미측정이다.
- **Linux에서의 설치와 분할 재현.** 의존성 해석만 Linux 대상으로 확인했다. 분할이 다르면 `worlds verify`가 설치 단계에서 멈춘다.
- **bf16 미세조정.** CUDA 학습은 미검증이다. 현재 step-0 게이트는 모든 장비에서 float32로 계산하고, bf16 값은 진단 로그로만 남기도록 수정했다. 변경 후 CUDA 실행은 없었다.
- **실제 길이의 학습.** 29 epoch NoID, 8 epoch MI4, cosine+EMA 긴 학습, 여러 epoch 미세조정은 돌리지 않았다. 1 epoch와
  30 step까지만 확인했다. 따라서 runbook의 단독·스택 게이트를 통과할지는 알 수 없다.
- **큰 인코더.** Qwen3-Embedding-8B와 SigLIP2-so400m은 내려받거나 실행하지 않았다. 같은 코드 경로를 BGE-large와 작은 SigLIP으로만 확인했다.
- **Linux 결과 업로드와 전체 런처 실행.** 현재 `gpu_push_results.sh`의 Linux GNU tar 경로와 실제 서버의 `gpu_run.sh` 전체 학습은 실행하지 않았다. Mac 차단 경로와 셸 문법만 새로 확인했다.
- **점수.** 이 작업으로 새 제출 파일은 만들지 않았고, Public 점수 변화는 없다.
