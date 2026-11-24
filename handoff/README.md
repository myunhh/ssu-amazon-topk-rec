# Amazon Top-K 프로젝트 인수인계

2026-11-17 서버 산출물까지 갱신했다. 기존 Mac 실험 기록과 현재 Linux 서버 결과를 분리했다. 이번 갱신에서는 새 학습·다운로드·Kaggle 제출을 실행하지 않았다.

## 1. 먼저 알아야 할 현재 상태

| 구분 | 확인된 상태 | 근거 |
|---|---|---|
| 현재 유지할 제출본 | `submission.csv` = `submissions/ordering_rank411.csv`. Public **0.07931은 사용자 보고** | `runs/gpu_ladder/pipeline/submission.json`, `runs/gpu_ladder/hillclimb_07931/baseline.json` |
| 선택 모델 | `ordering`, 106개 특징. 서버 control 및 순서 교란 모델 양쪽의 고정 게이트 통과 | `runs/gpu_ladder/pipeline/selection.json`, `stack/ordering/validation/compare_*.json` |
| 서버 검증 | 주력 XGBoost/CatBoost 혼합은 ordering 9,298/123,263. 최종 4:1:1 전체 블렌드 CV는 아님 | `runs/gpu_ladder/stack/ordering/validation/it1000_cat50_evaluation.json` |
| 최신 추가 실험 | `hillclimb_07931` 미채택. 전체 +18은 +50 기준 미달, seed 최저 −28은 −10 하한 미달. `new_csv: null` | `runs/gpu_ladder/hillclimb_07931/confirmation/comparison.json`, `export.json` |
| E1 5-seed | 실행 완료했지만 스택 게이트 미달. `e1_ordering`, E1-long, E2~E4는 미실행 | [최신 실험 상세](EXPERIMENTS_RECENT.md#13-서버-실행과-최신-추가-실험-2026-11-17) |
| 저장된 공개 리더보드 관측 | 2026-11-17 03:21 UTC의 `m_yunhh` 5위, 0.07931, 31 entries. 이번에 순위·제출 횟수를 재조회하지 않음 | [관측 기록](LIVE_STATUS.json), [당시 원문](sources/LEADERBOARD_20261117.txt) |
| 과거 Mac 최고 | 번호 01~41 중 #41 Public 0.07821. 현재 서버 제출본과 다른 파일 | [과거·현재 레시피](INCUMBENT_RECIPE.json), [제출 장부](SUBMISSIONS.csv) |
| 현재 재개 제한 | `/dev/shm/amazon-topk-azlcujj9`가 없어 symlink 66개가 끊겨 있음. 제출 CSV·저장 결과·최종 모델은 남아 있음 | [현재 접근·캐시 상태](ACCESS_LIMITS.json) |
| 과거 입력 전송 | stack 72/127은 이전 Mac 전송 기록. 현재 원데이터 재구성 경로의 차단 요인이 아님 | [전송 이력](TRANSFER_STATUS.json), [현재 서버 절차](CONTINUE_ON_SERVER.md) |

현재 제출본 SHA256은 `440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5`다. 기존 #41의 `32f990d6…`와 다르다. 공개 페이지에서 본 같은 점수만으로 그 리더보드 항목과 파일을 연결하지 않는다. 파일별 0.07931은 별도 사용자 보고이며, 현재 Kaggle 최종 선택 상태는 미확인이다.

완료 영수증은 실행 당시의 기록이다. 현재 캐시 존재를 보증하지 않는다. `run_pipeline.sh`는 사라진 scratch를 감지하면 중단하므로, 이 작업공간에서 바로 학습을 재개할 수 있다고 가정하지 않는다.

## 2. 대회와 해결할 문제

| 항목 | 내용 |
|---|---|
| 대회 | [SSU-DataScience] Amazon top-k recommendation |
| Kaggle slug | `ssu-data-science-amazon-top-k-recommendation` |
| 도메인 | Amazon Clothing, Shoes and Jewelry |
| 입력 | 사용자·상품 interaction, 평점·시각, 상품 메타데이터, train 리뷰 |
| 예측 | `test.csv`의 각 사용자에게 관측하지 않은 상품 20개 추천 |
| 사용자·상품·학습 interaction | 36,043명, 19,547개, 615,942행 |
| validation | 별도 제공 없음. train에서 구성 |
| 지표 | capped micro Recall@20. 높을수록 좋음 |
| 제출 횟수 | 하루 최대 5회. UTC 00:00, 한국 시간 09:00 초기화 |
| 팀 | 최대 4명. 초대가 필요한 대회 |
| 마감 | **2026-12-04 23:59:59 KST**, UTC 14:59:59. 11월 17일 Overview에서 확인. 저장한 공식 Overview 원문(`sources/COMPETITION_OVERVIEW_20261117.txt`)에는 남은 일수 같은 상대 표기만 있다. 제목 줄의 실제 timestamp 관측은 `runs/leaderboard_push_20261114/browser/deadline_check.md`(수집 파일에 포함)를 본다 |
| 순위 | 대회 안내는 마감 시점 리더보드 점수를 기준으로 함. 현재 Leaderboard에 전체 test 데이터로 계산한다고 명시됨 |
| 수업 보고서 배점 | 이번에 확인한 페이지와 전달된 공지에는 구체적인 배점·제출 기한이 없음. 대회 마감과 보고서 기한을 같은 것으로 간주하지 않음 |

공식 출처는 [Overview](https://www.kaggle.com/competitions/ssu-data-science-amazon-top-k-recommendation/overview)와 [Rules](https://www.kaggle.com/competitions/ssu-data-science-amazon-top-k-recommendation/rules)다. 읽은 본문은 [Overview 원문](sources/COMPETITION_OVERVIEW_20261117.txt), [Rules 원문](sources/COMPETITION_RULES_20261117.txt)에 보존했다.

### 평가식과 제출 형식

```text
Recall@20 = Σ_u |Top20_u ∩ GT_u| / Σ_u min(|GT_u|, 20)
```

유저별 recall을 평균하는 macro 지표가 아니다. raw holdout 행 수와 capped 분모도 다를 수 있다. 현재 s0는 holdout 123,771행이지만 평가 분모는 123,263이다. 구현은 `src/metrics.py`다.

```csv
user_id,item_id
0,1523 887 42 991 102 55 301 88 9 1204 43 11 90 203 405 601 77 12 99 30
```

컬럼은 `user_id,item_id`다. `item_id` 한 칸에 공백으로 구분한 서로 다른 상품 ID 20개를 넣는다. 모든 test 사용자, 사용자당 한 행, 유효한 상품 ID, 해당 사용자의 train 상품 제외가 필요하다. 기존 검증 명령은 `python -m src.validate_submission FILE.csv`다.

### 데이터 사용 범위

- 제공 데이터 외의 외부 데이터셋은 허용하지 않는다.
- 공개 사전학습 텍스트·이미지 모델로 제공 메타데이터의 특징을 추출하는 것은 허용한다.
- 원본 Amazon Reviews를 내려받아 test 정답을 찾거나 학습·제출에 사용하는 행위는 금지다. 대회 규칙에 0점 처리가 명시돼 있다.
- 프로젝트는 Amazon Reviews 2023 학습 체크포인트인 BLaIR 같은 모델도 보수적으로 제외한다. 이는 외부 interaction 사용을 피하기 위한 프로젝트 결정이다.
- 데이터는 수업·대회 목적의 비상업적 연구·교육에 한정한다. 인수인계 묶음은 같은 팀의 허가된 서버에서만 사용한다. 자격 증명이나 데이터를 공개 저장소에 넣지 않는다.

## 3. 데이터와 경로

| 파일 | 역할·주요 컬럼 |
|---|---|
| `train.csv` | `user_id,item_id,rating,timestamp` |
| `test.csv` | 예측 대상 `user_id` |
| `sample_submission.csv` | 제출 형식 |
| `item_meta.jsonl` | `item_id,title,main_category,categories,store,features,description,details,price,images,average_rating,rating_number` |
| `train_reviews.jsonl` | `user_id,item_id,title,text,helpful_vote,verified_purchase` |

기본 데이터 경로는 `~/.cache/kagglehub/competitions/ssu-data-science-amazon-top-k-recommendation`이다. `REC_DATA_DIR` 환경변수로 바꿀 수 있다. `data/`에 원본 데이터가 있는 구조가 아니다.

기존 조사에서는 중복 `(user,item)`이 없고 사용자 이력 길이 중앙값은 14, 최소는 12다. `DESIGN.md`의 데이터 통계는 초기 조사 기록이다. 최신 실행의 동일성 판단에는 `src/gpu/worlds.lock.json`과 `src/gpu/ordering.lock.json`을 사용한다.

- train CSV SHA256은 `183de854f15b440ebbdf332dfa5c4b9a13812009fc637a043e09dc18f378d800`이다.
- 리뷰 원본 SHA256은 `033c56b09376255539d801f7f9cb6eac59fa1e55d0f64cb4e1477d02caeb1611`이다.
- ordering 실험에서는 JSONL 행을 정렬하거나 재저장하지 않는다. 파일의 바이트 순서가 실험 입력이다.

## 4. 과거 Mac 최고 41번과 현재 서버 레시피

아래 표는 과거 #41의 레시피다. [레시피 스냅샷](INCUMBENT_RECIPE.json)의 최상위는 현재 `ordering`이며, 과거 #41은 `historical_41`에 보존했다. 현재 서버는 같은 101개 기본 특징에 ordering 5개를 더하고 원데이터에서 입력을 다시 생성했다. NoID·MI4는 기존 seed0 구성이며, 미채택된 E1 5-seed로 바꾸지 않았다. 과거 #41의 바이트 재현 실험은 아니다.

| 부분 | 고정 레시피 |
|---|---|
| 후보·기존 점수 | EASE, Attention, 텍스트·리뷰, Episode, Content-Gram 계열의 기존 후보 프레임 |
| 기본 특징 | 기존 45개와 rich text·temporal support·preference 20개 |
| 추가 특징 | Fashion-Gram 7개, 텍스트·이미지 cross 13개, 상품 출시·활동 시각 8개, MI4 4개, NoID 4개 |
| 총 특징 | 101개. 이름에 `joint97_noid`가 있어도 실제 총수는 101개 |
| XGBoost | binary logistic, hist, depth 5, eta 0.02, 1,500 rounds, seed 0/1/2 평균 |
| CatBoost | CPU, depth 6, learning rate 0.04, 1,000 iterations, seed 0 |
| 주력 내부 혼합 | XGBoost bag3와 CatBoost를 50:50 혼합 |
| sampling | 모든 양성과 음성 20%, 음성 weight 5 |
| 통계 보정·후처리 | count factor 0.8, calibration gamma 0.15, edge 1.5 |
| 최종 41번 | 주력과 기존 `aug123`, `aug12_rt`를 사용자 내 percentile rank **4:1:1**로 결합. 주력 점수 분포로 remap한 뒤 보정 |
| 40번과의 차이 | 같은 주력에서 최종 순위 비중만 **1:1:1 → 4:1:1** |
| ordering 사용 여부 | 이 101개 기준 모델에는 이번에 추가한 ordering 5개가 없음 |

40번 Public 0.07731에서 41번 0.07821로 +0.00090, 상대 약 +1.16%를 관측했다. 이 두 제출만으로 4:1:1이 최적이라고 결론 내리지 않는다. 기존 모델 두 개의 test 예측은 `runs/sim_v1/test_raw_count0.8_aug123.npy`, `runs/sim_v1/test_raw_count0.8_aug12_rt.npy`다.

41번 파일명은 `41_rankmain4_rich_temporal_preference_joint97_noid_virtual_cat50_cf08_cal015_edge15.csv`다. 저장된 SHA256은 `32f990d6c938529bf20224e93d46ebbd45425440b437d1f740c6704ae1aca275`다. 현재 서버에는 과거 번호 제출 CSV가 없으며, 보관 장부의 해시를 이번에 실제 CSV와 다시 대조했다고 주장하지 않는다.

## 5. 검증 분할과 해석상 제한

| world | 관측 행 | 숨긴 행 | 역할 |
|---|---:|---:|---|
| `s0`, `s1`, `s2` | 각각 492,171 | 각각 123,771 | 전체 train의 사용자별 random 20%, split seed 0/1/2 |
| `g1`, `g2`, `g3` | 각각 394,462 | 각각 97,709 | s0 관측 부분 안에서 다시 random 20%, seed 101/102/103 |
| `test` | 615,942 | 정답 비공개 | 전체 train을 관측한 제출 world |

현재 validation 재랭커는 `g1/g2/g3 → s0`, 제출용 재랭커는 `s0/s1/s2 → test`다. 리뷰와 추가 ordering 특징은 각 world의 관측 데이터로 계산한다. 기존 root metadata는 로컬 평가의 outer 관측 T, 배포의 전체 train F를 공유하는 별도 프로토콜이다.

점수를 비교할 때 다음 경계를 유지한다.

1. 초기 random 10%, random 20%, temporal holdout, user-fold, nested g-world 검증은 서로 다른 조건이다. 한 줄의 학습 곡선처럼 이어 붙이지 않는다.
2. 예전 augmented split CV에는 정답이 다른 split 학습에 들어갈 수 있다는 오염 우려가 기록돼 있다. Public 점수는 실제 관측값이지만 해당 CV를 독립 일반화 성능으로 사용하지 않는다. 초기 문서의 오염 가설과 이후 확인된 metadata 오염은 구분한다.
3. `meta_avg_rating`, `meta_log_nrating`, root metadata와 count 보정은 독립적인 누수·가정 문제다. ordering의 숨긴 행 불변성 검사가 기존 101개 특징까지 안전하다고 증명하지 않는다.
4. s0를 반복해서 실험 선택에 사용했다. 사용자 짝·홀 비교는 독립 outer split이 아니다. seed 평균도 데이터 분할 반복과 다르다.
5. 단독 expert, XGBoost seed, XGBoost bag3, CatBoost 혼합, 최종 3모델 rank 블렌드는 다른 결과다. 특히 9,001 hits를 최종 41번 CV로 재사용하지 않는다.
6. `NOT_RUN`은 성능 결과가 없다는 뜻이다. 빈 로그나 생성된 파일만으로 실행 성공을 판단하지 않는다. 누락된 Public 점수는 0이 아니다.

## 6. Ordering Artifact 공지 반영

사용자가 전달한 공지는 이번 대회에서 파일 순서 활용을 허용했다. 활용 자체에는 보고서 가산점·감점이 없다. 일반 추천 모델의 설계·개선, 실험 타당성, 성능 분석이 평가 대상이다. 사용 방법, 효과, 일반화 가능성과 한계를 보고서에 명시해야 한다.

현재 추가 설계는 각 world의 관측 리뷰를 먼저 필터링한 뒤 사용자 첫 등장 순번을 만드는 방식이다. 사용자 ID 수치나 원본 행 간격을 순서 대신 쓰지 않는다. 자기 소비와 숨긴 정답을 집계에서 제외한다.

- 반경 2/8/32/128명 안의 다른 소비자 지지율 4개를 추가한다. 실제 이웃 수와 `관측 행 수 / 615,942`로 밀도를 보정한다.
- 가장 가까운 다른 소비자까지 거리의 역수 1개를 추가한다. 소비자가 없으면 0이다.
- 같은 후보와 학습 seed에서 `control`, `ordering`, `ordering_shuffled`를 비교한다. 교란 seed는 20261116이다.
- 서버 pipeline은 실제 순서 모델이 `control`과 `ordering_shuffled` 양쪽의 고정 스택 게이트를 모두 통과해야 채택한다.
- 후보 생성은 바꾸지 않으므로 후보 밖 정답을 복원하지 못한다.
- E1은 ordering 없이 먼저 평가했고 스택 게이트를 통과하지 못했다. 따라서 `e1_ordering`은 실행하지 않았다.

이전 Mac의 s0 관측 특징은 9,170,042행 × 5개였다. 서버 재구성 후 s0 후보는 9,162,830행이다. 실제 순서·교란·미사용의 서버 학습과 비교는 완료됐으며, 결과와 채택 근거는 [최신 실험 상세](EXPERIMENTS_RECENT.md#13-서버-실행과-최신-추가-실험-2026-11-17)에 있다. ordering 단독 Public ablation은 없으므로 0.07931의 향상분 전체를 순서 특징 효과로 해석하지 않는다.

## 7. 모든 실험 기록의 위치

| 파일 | 범위 |
|---|---|
| [초기·중기 실험](EXPERIMENTS_EARLY.md) | 과거 baseline, Attention, split·정규화·seed, CF, 내용 특징, reranker, latent·MI·count 보정, 제출 01~33 |
| [후기·최신 서버 실험](EXPERIMENTS_RECENT.md) | 과거 context부터 제출 34~41, 서버 control·ordering·E1, 최신 hillclimb 미채택 |
| [제출 장부](SUBMISSIONS.csv) | 과거 번호 CSV 01~41 및 현재 서버 rank411·rank111. 사용자 보고와 미측정 구분 |
| [과거 검색용 수치](METRICS.csv) | 이전 JSON의 수치 5,437개. 현재 서버 결과와 섞지 않음 |
| [과거 원본 JSON](RESULTS_RAW.jsonl) | 이전 작업공간 840개 파일의 구조화 내용 |
| [과거 원본 로그](LOGS_RAW.jsonl) | 이전 log, out, JSONL 378개. 빈 로그 포함 |
| [과거 근거 파일 목록](EVIDENCE_INDEX.jsonl) | 이전 1,327개 경로·크기·SHA256. 현재 경로의 존재·동일성을 뜻하지 않음 |
| [현재 서버 근거](SERVER_EVIDENCE.jsonl) | 접근 가능한 서버 자료 439개. JSON 253개와 텍스트 186개를 source·SHA256과 함께 보존 |
| [수집 범위](EVIDENCE_SCOPE.json) | 과거·현재 수집 규칙, 제외 항목과 누락 상태 |
| [현재 서버 절차](CONTINUE_ON_SERVER.md) | 제출본 확인, Conda 경로, scratch 부재, 재현·후속 실험의 경계 |
| [검증 결과](VERIFICATION.json), [검토 이력](REVIEW.md) | 이번 대조 결과와 이전 패키지 검토의 범위 |
| [현재 checksum](CURRENT_SNAPSHOT.sha256) | 현재 handoff 파일의 checksum. `SNAPSHOT.sha256`는 과거 전송 패키지 기록으로 보존 |

파일 수나 수치 행 수는 독립 실험 횟수가 아니다. 하나의 run에 여러 epoch·seed·manifest가 있고 같은 점수가 다른 기록에 반복될 수 있다. `METRICS.csv`는 과거 원본 숫자 색인이지 비교 가능한 결과만 모은 성능표가 아니다. 과거 구조화 내용은 `RESULTS_RAW.jsonl`, 현재 서버 자료는 `SERVER_EVIDENCE.jsonl`, 실험 계열별 해설은 두 EXPERIMENTS 문서에 있다.

과거 원본 경로 1,327개를 현재 서버와 대조하면 동일 90개, 변경 79개, 부재 1,158개다. 같은 경로에서 서버가 재생성한 값을 과거 실험에 소급하지 않는다. 현재 서버 자료는 `SERVER_EVIDENCE.jsonl`에서, 과거 값은 `RESULTS_RAW.jsonl`과 `LOGS_RAW.jsonl`에서 `source` 경로로 찾는다. 파일 수는 독립 실험 수가 아니다.

모델 가중치·대형 배열·원데이터·인코더 자산은 인수인계 근거 파일에 포함하지 않는다. 현재 없는 tmpfs 입력도 복원하지 않았다. 이전 tar와 `SNAPSHOT.sha256`는 현재 문서를 담은 새 패키지가 아니다. 이번에는 새 tar를 만들지 않았다.

이전 전송본에서 `ordering_observed/s0/manifest.json`을 제외한 것은 대응 `X.npy`가 빠졌기 때문이다. 그 예외를 현재 서버 파일 삭제 지시로 적용하지 않는다. 현재 존재하는 manifest·텐서는 보존하며, 다른 서버 이전 시 캐시 manifest만 실행 경로에 복원하지 않는다.

## 8. 남은 작업과 완료 기준

| 우선순위 | 해결할 것 | 완료 기준 |
|---|---|---|
| P0 | 완료된 제출본 보존 | `submission.csv`와 `ordering_rank411.csv`의 SHA256 일치. 미채택 hillclimb로 교체하지 않음 |
| 재학습 전 | 사라진 scratch 처리 범위 결정 | 원본 제출·결과·최종 모델을 보존한 별도 재구성 계획. 기존 receipt나 symlink를 임의 삭제하거나 게이트를 우회하지 않음 |
| P1 | 최종 앙상블 비중의 누수 없는 CV | 세 모델의 같은 분할 out-of-sample 예측으로 비교. 과거 9,001, 현재 9,298, 미채택 9,316 모두 전체 rank411 CV의 대체값이 아님 |
| P2 | E1-long·E2·E3·E4 | 현재 NOT_RUN. 원래 진입·승격 조건과 새 실행 승인을 먼저 확인 |
| 후속 설계 | `Qwen/Qwen3-14B + LoRA + RAG` | `AGENTS.md`에 저장된 구상만 있음. 사용자 과거 관측 구매·평점·리뷰를 제공하는 텍스트 모델이며 다운로드·구현·학습 미승인. Qwen3-Embedding-8B 실험과 구분 |
| P1 | 최종 보고서 | 일반 추천기 발전, 실제·교란 ordering 비교, E1·hillclimb 실패, 반복 s0 선택 편향과 일반화 한계, 현재 재현 제약 기록 |
| 제출 전 | Kaggle 최종 선택 직접 확인 | 현재 선택은 UNKNOWN. 확인된 더 높은 Public 점수 없이 0.07931 제출을 더 약한 실행으로 교체하지 않음. 저장된 대회 마감은 2026-12-04 23:59:59 KST이며 제출·선택은 별도 승인 필요 |

현재 사용자 지시는 자료 최신화다. 이 문서는 새 학습·캐시 삭제·업로드·배포·자동 제출·커밋을 승인하지 않는다.
