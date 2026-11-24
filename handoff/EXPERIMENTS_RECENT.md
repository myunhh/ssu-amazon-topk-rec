# 후기 실험과 최신 서버 결과

1~12장은 2026-11-13~14의 Mac 실험과 제출 34~41번을 보존한 참고 기록이다. 13장은 2026-11-17의 서버 실행과 최신 추가 랭킹 실험이다.
과거 실패·미실행 상태와 현재 서버 결과를 구분한다. 같은 source 경로라도 재생성된 값일 수 있으므로 과거 기록은 `RESULTS_RAW.jsonl`과 `LOGS_RAW.jsonl`, 현재 자료는 `SERVER_EVIDENCE.jsonl`에서 찾는다.
현재 캐시 상태와 재개 제한은 [서버 진행 절차](CONTINUE_ON_SERVER.md)에 있다.

범위: `runs/context_v1`, `runs/next_model_20261113`, `runs/rich_text_v1`, `runs/temporal_support_v1`,
`runs/slim_v1`, `runs/candidate_v1`, `runs/leaderboard_push_20261114`.
1~12장의 원본 기준 경로는 당시 Mac 저장소 `/Users/myunhh/orca/workspaces/DataScience`(이하 `ROOT`)다. 아래 과거 상대 경로가 현재 서버에도 같은 내용으로 존재한다는 뜻은 아니다.
`R` = `runs/leaderboard_push_20261114`.

작성 방식: 논의 문서(RESULTS.md 등)보다 결과 JSON·로그를 우선했다. 서로 어긋나면 어긋남을 표기했다.
이 문서가 직접 대조한 수치는 "JSON 대조"로 표시하지 않은 경우에도 아래 "근거 우선순위"를 따른다.

## 1. 과거 Mac 기록과 현재 상태의 경계

### 1.1 Public 점수의 출처

| 구분 | 값 | 출처 | 상태 |
|---|---|---|---|
| 과거 번호 01~41 중 식별된 최고 | #41 = **0.07821** | 사용자 제공 스크린샷 `R/browser/user_scores_40_41_20261114.png/.json` | 과거 기록. 현재 서버 CSV와 다른 파일 |
| 저장된 리더보드 관측 | 2026-11-17 03:21 UTC의 m_yunhh **5위, 0.07931**, 31 entries, 1위 0.08122 | [관측 기록](LIVE_STATUS.json), [당시 페이지 본문](sources/LEADERBOARD_20261117.txt) | 이번 갱신에서 재조회하지 않음 |
| 현재 서버 제출본 | `ordering_rank411.csv` = `submission.csv`, 사용자 보고 **0.07931** | `runs/gpu_ladder/pipeline/submission.json`, `hillclimb_07931/baseline.json` | 파일과 레시피 식별됨. 인증된 Kaggle 제출 이력·최종 선택은 미확인 |
| 과거 순위 기록 (2위, 0.07589, 1위 0.07811) | 2026-11-13 17:45 UTC | `R/browser/deadline_check.md`, `submission37.md` | **오래된 값**. 현재 순위·쿼터 아님 |

1~12장의 실험 비교에서 "최고"는 당시 번호 01~41의 식별된 최고를 뜻한다. 현재 유지할 서버 모델과 미채택 후속 실험은 13장을 따른다. 저장된 공개 페이지의 같은 점수만으로 그 리더보드 항목과 현재 파일을 연결하지 않는다.

### 1.2 같은 숫자라도 의미가 다른 점수 층

| 층 | 무엇인가 | 예 | 이 문서 기준 상태 |
|---|---|---|---|
| L0 Public | Kaggle 숨은 test, 파일 단위 | #35 0.07575, #37 0.07589, #40 0.07731, #41 0.07821 | 위 표와 5장 |
| L1 최종 앙상블 로컬 CV | 최종 CSV와 같은 3모델 순위 결합·gamma·edge를 로컬 홀드아웃에서 재현 | #40/#41 대응 값 | **NOT_RUN**. 기존 모델 두 개의 누수 없는 로컬 예측이 없고 `TASKS.md`에 이월됨 |
| L2 주력 구성요소 로컬 | XGB bag3 + CatBoost 50:50 확률 혼합만 | **9,001 / 123,263 = 0.07302272** | 측정됨. 반복 사용한 같은 s0에서 선택 |
| L3 XGB-only 로컬 | 101특징 XGB bag3 (세 seed 예측 확률 평균) | **8,931** (0.07245483) | 측정됨 |
| L4 단일 seed 로컬 | 한 학습 seed | 8,924 (seed0) | 측정됨 |
| 구 프로토콜 값 | 메타데이터 집계에 홀드아웃이 섞인 옛 비교 | 8,778(전체후보 bag3), 8,752(샘플링 seed0) | **현재 값과 직접 비교 불가** (2장) |

**9,001/123,263은 최종 rank411 CV가 아니다.** 9,001은 주력 모델 하나(XGB bag3 50% + Cat101 50%)의 로컬 점수다.
#40/#41은 거기에 기존 두 모델(`aug123`, `aug12_rt`)을 순위로 섞고, 분포 재매핑·gamma 0.15·edge 1.5를 적용한 파일이다. 이 전체의 로컬 점수는 한 번도 계산되지 않았다.
1~12장의 "rank411"은 과거 #41의 4:1:1 최종 순위 결합을 뜻한다. 13장의 서버 `ordering_rank411.csv`와 같은 파일이 아니다.

과거 로컬 점수 단위는 `hits / 123,263`인 capped micro Recall@20이다. 분모는 사용자별 정답 수를 20으로 제한한 합이다. 1~12장의 Mac 프로토콜은 36,043명, 후보 9,170,042행, 양성 후보 27,895행이다. 서버 재구성의 s0 후보 9,162,830행과 구분한다.
(후보 안에 있는 정답 27,895개 중 사용자당 20 제한 이론 상한은 27,886이고 16,854명은 후보에 정답이 없다. `runs/context_v1/RESULTS.md`, 감사 PASS.)

### 1.3 8,893 / 8,931 / 9,001 대비

| 이름 | hits | 무엇 | 비고 |
|---|---:|---|---|
| 39번 주력 | 8,893 | Joint97 XGB bag3 + 기존 72특징 Cat1000 25% | 39번 파일의 주력. 38번 주력은 8,792 |
| NoID101 XGB bag3 (Cat 없음) | **8,931** | 101특징 XGB bag3 (세 seed 예측 확률 평균, 세 seed 점수 평균 아님) | 자체로 97특징 bag(8,878) 대비 +53 |
| +기존 Cat72 25% | 8,926 | 위 bag과 기존 CatBoost 혼합 | bag 대비 −5. 기존 Cat은 새 모델에 이득 없음 |
| +새 Cat101 25% | 8,949 | | bag 대비 +18, CI [−0.000199, 0.000491] |
| +새 Cat101 50% | **9,001** | **채택** | bag 대비 +70 (467명 개선, 397명 악화, 사용자 짝수/홀수 +37/+33), CI [0.00009413, 0.00104165], 39번 주력 대비 +108 |

8,931(Cat 혼합 이전의 XGB 평균)과 9,001(선택한 주력)을 혼동하면 안 된다.
GPU 쪽 문서(`docs/GPU_RUNBOOK.md`, `docs/GPU_VERIFICATION.md`)는 8,931/9,001을 서로 다른 대조값으로 쓴다. 이 문서의 정의와 같다.
주의: 9,001의 CI는 같은 s0에서 모델·특징·혼합비를 고른 뒤 계산한 조건부 구간이며 선택 편향을 보정하지 않는다. 혼합비 후보는 25%와 50% 두 개였다.

## 2. 프로토콜과 메타데이터 주의

### 2.1 세계(world) 정의
- s0는 외부 홀드아웃인 random 20%, seed 0이다. 별도 표시가 없으면 로컬 점수는 s0에서 계산했다. 여러 번 재사용한 개발용 분할이며 독립 시험셋이 아니다.
- g1/g2/g3: s0의 관측 이력을 다시 얇게 나눈 내부 학습 세계. 재랭커는 g1~g3에서 학습하고 s0에서 평가한다.
- s0/s1/s2 + test: 배포용 학습 세계와 최종 예측. 메타데이터는 제공 train 전체(F)에서 집계.
- 모델 seed 0/1/2는 학습 난수일 뿐 새 분할이 아니다. "짝수/홀수 parity"는 사용자 ID로 나눈 두 부분 집계이며 독립 분할이 아니다.
- 신뢰 구간은 사용자 짝 차이의 정규근사(조건부). 부트스트랩도, 선택 보정도, 새 분할 변동도 아니다.

### 2.2 메타데이터 두 열(meta_avg_rating, meta_log_nrating)의 두 프로토콜
- 구 프로토콜(`context_v1`, `next_model_20261113`, `candidate_v1`, `slim_v1`, `temporal_support_v1`, `rich_text_v1`): 두 열이 train 전체 집계라 s0 정답이 일부 섞인다(`EVIDENCE.md`, 각 감사 "retained aggregate metadata contamination"). 새 특징은 관측 이력만 쓰지만 기반 45특징에 이 누수가 남는다.
- 신 프로토콜(`R`의 `root_fixed_*`): 로컬은 outer 관측 T로, 배포는 F로 집계(`R/ROOT_METADATA.md`). 배포에서 F 집계는 제공 메타데이터와 일치함을 확인했다. 외부 홀드아웃 H의 라벨은 들어가지 않는다. 내부 학습 세계의 학습 타깃은 집계에 들어갈 수 있다(배포와 같은 구조).
- 규모 단서: 같은 45특징·같은 20% 음성 샘플링 seed0 기준 구 프로토콜 8,752(`runs/context_v1/sampled_baseline.json`) → 신 프로토콜 8,467(`R/models/root_fixed_none/validation/seed0_evaluation.json`)로 −285 hits(−0.00231). 두 값에 다른 차이(세계 구성)가 더 있는지는 확인하지 못했다. 규모의 서술용 값이다.
- 구 프로토콜 점수와 신 프로토콜 점수를 한 표에 섞어 비교하지 않는다. 문서 안에서도 같은 특징 묶음의 부호가 프로토콜에 따라 뒤집혔다(4장 B·C1 참고, 예: 큰 텍스트 −9 → +51).
- 과거 Public 관측: 메타 두 열을 뺀 #33은 0.07506이었다(`EVIDENCE.md`). 이것이 숨은 test의 분할 규칙을 증명하지는 않는다.

### 2.3 선택 편향과 이월
- `R`의 평가 JSON은 82개(`models` 55, `model_blends` 12, `catboost` 9, `catboost_virtual` 6). 같은 s0에서 이 모두가 비교됐다. 27개 모델 디렉터리의 seed0, 세 개의 bag, 수십 개의 혼합비·체크포인트·gamma가 하나의 s0 위에서 선택에 쓰였다.
- 자동 평가 JSON의 `control` 필드는 대부분 `root_fixed_none` 또는 이미지 bag이다. 실제 "격리된" 대조가 아닐 수 있다. 예: Gram+Cross 자동 +310은 Gram 기준(+49)이 아니다. 이 문서는 RESULTS.md와 로그가 밝힌 **맞춘 대조(matched control)** 를 우선한다.
- 로컬→Public 전이율(1/4, 1/5 등)은 규칙이 아니다. 문서 자체가 부정한다. Public 점수 차이(0.07731 vs 0.07821 등)에는 신뢰 구간이 없다.

## 3. 이름 사전

| 이 문서/디렉터리 이름 | 뜻 | 특징 수 |
|---|---|---:|
| base45 | 기존 45개 추천 점수·사용자·상품 특징 (메타 두 열 포함) | 45 |
| rich | 큰 BGE-large-rich 텍스트 6특징 (`rich_text_v1` 블록) | +6 |
| temporal | 후보-조건부 CG 시간 지지 6특징 (`temporal_support_v1` 블록) | +6 |
| joint = rich_temporal | rich + temporal | 57 |
| preference = "CLIP/속성" = "이미지/속성" | CLIP cosine 4 + 부서 share + 소재 Jaccard 2 + 이미지 존재 1 | +8 → 65 |
| Gram7 (`fashiongram_*`) | FashionSigLIP Content-Gram 7특징 | +7 → 72 |
| MI4 (`semantic_mi4_id_*`) | 다중 관심사 4개 Transformer 점수 4 | +4 |
| Cross13 | FashionSigLIP 텍스트·이미지 교차 유사도 13 | +13 |
| Launch8 (`listing_*`) | 출시일·관측 시점 관계 8 | +8 |
| Joint97 | 65 + Gram7 + Cross13 + Launch8 + MI4 4 = 97 | 97 |
| NoID4 | ID 임베딩 없는 Transformer 점수 4 | +4 → 101 |
| 101특징 | 최종 주력 입력 | 101 |
| Cat72 / "기존 Cat" | Gram 72특징 CatBoost | 72 |
| Cat101 / "새 Cat" | 101특징 CatBoost | 101 |
| legacy `aug123`, `aug12_rt` | 이전부터 있던 두 모델의 확률 벡터 (`runs/sim_v1/test_raw_count0.8_*.npy`) | - |

특징 합산 검산: 45+6+6+8=65, +7=72, +13+8+4=97, +4=101. (JSON 특징 이름 목록과 audit025의 "45 base + 20 + 7 + 13 + 8 + 4 + 4 = 101"로 일치.)

## 4. 실험 가족별 기록

공통 설정(별도 명시가 없으면): XGBoost 3.4.1 `binary:logistic`, hist, depth 5, eta 0.02, 1500 round, subsample 0.8, colsample 0.8, min_child_weight 5, lambda 10, max_bin 255. 학습: 양성 전부 + 음성 20% 균등 추출(가중치 5). 추론: count correction 0.8(네 개 개수 열에만), calibration gamma 0.15. 아래 "Δ"는 표시한 대조 대비 적중 수 차이다.

### 4.A `context_v1` (2026-11-13 오전~오후, 구 프로토콜)
가설: 일 단위 상품 활동과 이미지/속성 선호가 base45에 없는 정보를 준다. 근거: `runs/context_v1/{PLAN,RESULTS,EVIDENCE,EXECUTION}.md`, `screen_*.json`, `sampled_*.json`, `final_selection.json`, `submission_manifest.json`, `control_pipeline.log`.

| ID | 변형 | 설정 | 결과 (hits) | Δ / 판단 | 근거 파일 |
|---|---|---|---:|---|---|
| CTX-01 | screen 기준 | g1 학습, seed0, depth5, eta .05, 500 tree | 8,589 | 기준 | `screen_baseline.json` |
| CTX-02 | + 일 단위 시간 8특징 (day0/3/14/60 max·mean) | 위와 동일 | 8,582 | −7 | `screen_time.json` |
| CTX-03 | + 이미지/속성 8특징 | 위와 동일 | 8,634 | **+45**, CI [−0.000263, 0.000993]; 짝수/홀수 −0.00008/+0.00081 (방향 불일치) | `screen_preference.json` |
| CTX-04 | + 시간 + 이미지/속성 (61열) | 위와 동일 | 8,536 | −53 | `screen_both.json` |
| CTX-05 | 전체 후보 확인(53특징) seed0 | g1/g2/g3, eta .02, 1500 | 8,719 | 같은 seed 기존 8,741 대비 −22 | `confirm_preference_seed0.json` |
| CTX-06 | 전체 후보 seed1 | 동일 | **결과 없음** | 900 round 로그 후 메모리 압박(9.3GB, 4.7GB swap)으로 KeyboardInterrupt. 모델 미저장 | `pipeline_omp8.log`, `vmmap_full_attempt.txt` |
| CTX-07 | CTX-05 seed0를 기존 3-seed에 25/50/75% 혼합 | s0 | 8,782 / 8,767 / 8,741 | 기존 8,778 대비 +4/−11/−37 (CI가 0 포함) | `seed0_plus_existing_bag3_a{25,50,75}.json` |
| CTX-08 | 샘플링 baseline seed0 (45특징, 20% 음성·가중 5) | 신 실행 경로 `src.context_sampled_pipeline` | 8,752 | 기존 bag3 8,778 대비 −26 | `sampled_baseline.json` |
| CTX-09 | 샘플링 preference seed0 | 동일 샘플링 | 8,727 | −25 vs CTX-08 | `sampled_preference_seed0.json` |
| CTX-10 | 샘플링 baseline 3-seed | | 8,738 | 기존 8,778 대비 **−40**, CI [−0.000684, 0.0000352] | `sampled_baseline_bag3.json` |
| CTX-11 | 샘플링 preference 3-seed | | 8,721 | CTX-10 대비 −17 (CI [−0.000623, 0.000347]), 기존 대비 −57 | `sampled_preference_matched_bag3.json` |
| CTX-12 | CTX-10 + 기존 3-seed 혼합 25/50/75% | 구성요소 혼합 | 8,775 / 8,759 / 8,755 | 기존 대비 −3/−19/−23 | `sampled_baseline_plus_old_a*.json` |
| CTX-13 | 배포용 샘플링 baseline 3 seed (s0/s1/s2) + 25% 혼합 | 45특징 | (로컬 점수 없음) | 모델·예측·혼합 벡터 해시 검산 통과 | `models/sampled_deploy_baseline/`, `submission_manifest.json` |
| CTX-14 | 배포용 샘플링 preference | | **결과 없음** | 400 round 로그 후 중단. 완성 모델·CSV 없음 | `models/sampled_deploy_preference/manifest.json`(manifest만), `EXECUTION.md` |

선택 규칙: "새 샘플링 baseline을 최소 25% 포함하는 구성요소 후보 중 최고"(old 단독 제외). 이 규칙에서도 `beats_old_component=false`(`final_selection.json`). 25%는 구성요소 안의 혼합비이며 최종 앙상블의 직접 점수 비중이 아니다. 8,775는 구성요소 값이다.

제출 파일:
- #34 (샘플링 baseline 단독 CSV): 학습 산출물, **제출하지 않음**.
- #35 (#32의 첫 구성요소를 0.75 기존 d5L + 0.25 신규로 교체, 나머지 두 모델·rank 1:1:1): Terra가 1회 제출, **Public 0.07575** (#32 0.07580 대비 −0.00005). `runs/context_v1/browser/result.md`. 최초 시도는 파일 선택창에서 Open이 비활성이라 업로드 전 차단(쿼터 미소모), 짧은 경로 사본으로 재시도.

실패·중단 기록:
- 첫 확인 파이프라인(`pipeline.log`): OMP 스레드 2로 제한되어 SIGINT(exit 130), 모델 산출물 없음. OMP/MKL 8로 재시작(`pipeline_omp8.log`).
- `selection.json`(stage `confirmation_training`), `sampled_selection.json`(stage `deployment_training`)은 중단된 과거 단계의 기록이며 최종 상태가 아니다. 최종은 `final_selection.json`(`artifacts_ready`).
- 샘플링-only 감사 이어가기의 원본 응답이 컨텍스트 압축 전에 저장되지 않았다(`EXECUTION.md`의 trace gap).
- 감사 3건: WARN(범위), PASS(모델·혼합·CSV 무결성). 검토자 gpt-6-astra/high, 같은 계열의 잠정 검토.

결론(문서와 JSON 일치): 시간·이미지/속성 특징의 이득은 재현되지 않았다. 샘플링은 메모리 문제를 줄였을 뿐 정확도 개선이 아니다.

### 4.B `next_model_20261113` 배치 (구 프로토콜, 새 제출 없음)
요약 JSON: `runs/next_model_20261113/results.json` (`status: completed`, `decision: retain_submission_32`, 새 CSV·배포 학습·제출 0건). 점수는 s0 capped micro Recall@20, 분모 123,263. 대조는 **행마다 다르다**(첫 행 3-seed 8,778, 나머지 1-seed 8,752).

| ID | 방법 | 폴더 | 범위 | 기준 | 결과 | Δ | 판단 |
|---|---|---|---|---:|---:|---:|---|
| NXT-01 | CG Top-50 후보 확장(신 후보 점수 ×0.75) | `candidate_v1` | 기존 3-seed 재랭커를 확장 후보에 그대로 적용 | 8,778 | 8,789 | +11 | 약한 양, 채택 보류 |
| NXT-02 | SLIM 4특징 추가(49열) | `slim_v1` | 1-seed XGB | 8,752 | 8,727 | −25 | 개선 없음 |
| NXT-03 | 후보-조건부 시간 지지 6특징(51열) | `temporal_support_v1` | 1-seed | 8,752 | 8,740 | −12 | 개선 없음 |
| NXT-04 | 큰 rich-text 6특징(51열) | `rich_text_v1` | 1-seed | 8,752 | 8,743 | −9 | 개선 없음 |

세부(모두 결과 JSON 대조):

**NXT-01 `candidate_v1`**
- 후보 검색 coverage (s0, 관측 이력만; 기존 후보 oracle20=0.22623):

| 소스 | 단독 R@20 | k=20/50/100 검색 정답 | 신규 정답 k=20/50/100 | 신규 행 k=100 | 정답 0명 구제 k=100 | union oracle20 k=100 |
|---|---:|---|---|---:|---:|---:|
| CG(Content-Gram EASE) | 0.05842 | 7,201 / 11,764 / 16,577 | 75 / 432 / **1,348** | 849,454 | 667 | 0.23714 |
| CLIP 이웃 | 0.00842 | 1,038 / 2,228 / 3,869 | 327 / 767 / **1,459** | 3,139,794 | 751 | 0.23804 |
| BGE-large rich TextKNN | 0.02872 | 3,540 / 6,253 / 9,546 | 230 / 797 / **1,926** | 2,057,854 | 910 | 0.24185 |

- 확장 후보 랭킹 6개 설정(기준 8,778, `ranking_screen.json`): CG20×0.75 8,781(+3), CG20×1 8,779(+1), CG50×0.75 **8,789(+11)**, CG50×1 8,789(+11), CG100×0.75 8,784(+6), CG100×1 8,788(+10). 선택한 CG50×0.75의 CI [−0.0000265, 0.000205]. 6개 설정 중 선택이라 선택 편향이 있다. 신규 후보를 넣으면 상품별 calibration도 바뀌므로 +11을 신규 정답 효과로만 읽을 수 없다.
- 오류 기록: `ranking.log`는 corrected 이전 실행(접미사 실패), `ranking_fixed.log`가 정정 실행. 감사: 최초 프로세스가 수정 전 코드를 로드했고 manifest는 수정 후 소스 해시를 가져 이 해시가 실행 바이트코드를 식별하지 못함(WARN, 현재 산출물은 일관).

**NXT-02 `slim_v1`**
- (L1,L2) 세 설정(상품당 공동 발생 이웃 400개, 양의 ElasticNet), s0 단독: (0.1,100) 5,279 hits (0.0428271), 신규 정답 Top20/50/100 = 110/446/1,150; (0.1,500) 5,241 (0.0425188), 72/432/1,213; **(1,100) 5,384 (0.0436790)**, 100/484/1,293 ← 선택. 이는 SLIM 전체 최적화 재현이 아닌 이웃 제한 근사다.
- g1/g2/g3 적합은 (1,100)만 수행. 반복 상한 도달 항목 g1 89, g2 57, g3 0. 두 세계 전체 항목의 직접 KKT 잔차 최대 2.53e−4/2.96e−4, 허용 이웃 밖 가중치 0(감사). 모든 적합이 정지 조건을 만족한다고 주장하지 않는다.
- 재랭커 seed0 8,727, 기준 대비 −25 (CI [−0.000640, 0.000235], 짝수/홀수 모두 음), 구 3-seed 대비 −51.
- **구현 오류와 중단**: 첫 특징 파이프라인이 seen 항목 점수를 0으로 되돌려 순위에 포함시켰다(감사가 발견). 그 실행(PID 88552)은 XGB 학습 중 중단되어 **완성 모델·점수가 없다**(`reranker_seen_rank_initial/`에 완성 모델 없음, 초기 캐시는 `features_seen_rank_initial/`에 보존). seen을 −inf로 마스킹해 모든 특징을 재생성해 보고했다. 단위 테스트 1개 통과(감사).
- 우연의 일치 주의: SLIM 재랭커(8,727)와 `sampled_preference_seed0`(8,727)은 서로 다른 배열이다(raw 해시 다름, CI 다름). `runs/context_v1/slim_seed0.json`은 SLIM 결과의 복사본(이름과 일치)이다.

**NXT-03 `temporal_support_v1`**: 후보 i와 관측 이력 j에 대해 양의 CG 계수를 j에 걸쳐 정규화하고 j의 실제 구매일 ±7/30/90일의 후보 활동 로그 lift(10 pseudo-count)를 합/최대. 8,740, matched Δ −12, CI [−0.000643, 0.000448]; 구 3-seed 대비 −38. 짝수/홀수 +0.00013/−0.00032(부호 불일치). 감사 단위 테스트 2개 통과. 캐시 identity에 `context_cache.py`가 빠진 재현성 WARN.

**NXT-04 `rich_text_v1`**: 1024차원 BGE-large-rich 임베딩의 KNN 점수·순위, 이력과의 max/mean/top3 cosine, 평점≥4 이력과의 평균(6특징). 8,743, matched Δ −9, CI [−0.000607, 0.000461], 구 3-seed 대비 −35, 짝수/홀수 모두 음. 감사: 5,981개 특징 행, 29,963개 예측 독립 재계산 일치.

배치 공통 한계: 감사 4건 모두 WARN. 선택 반복 s0, 모든 CI가 0 포함, 기존 45특징의 메타 누수. 후보/시간 캐시의 일부 의존성 해시 누락. 큰 텍스트 임베딩의 최초 인코더 revision은 재인코딩으로 검증하지 않았다. 5개 회귀 테스트와 ruff 통과는 문서 자기 보고다.

**부호 뒤집힘 주의(중요)**: 같은 rich·temporal 특징이 구 프로토콜의 단독 비교에서는 −9/−12였고, 신 프로토콜(`R`)에서는 seed0 +51/+22, 둘을 합친 joint가 +113이었다(4.C). 어느 쪽이 "참"인지 이 문서는 판정하지 않는다. 프로토콜(메타 집계, 세계 구성)이 결론을 바꾼다는 관측이다.

### 4.C `leaderboard_push_20261114` (신 프로토콜)

대조 표기: "none" = `root_fixed_none` 기준. "matched" = RESULTS.md가 명시한 같은 seed 직전 모델. 표의 hits는 해당 평가 JSON 또는 로그 값.

#### C1. 기준·블록 합산 (matched = none)
| ID | 변형 | seed0 / seed1 / seed2 | bag3 | Δ vs none | 비고 / CI |
|---|---|---|---:|---|---|
| LBP-01 | none (45특징) | 8,467 / 8,459 / 8,441 | **8,487** | 기준 | `R/models/root_fixed_none` |
| LBP-02 | + rich | 8,518 / 8,453 / 8,514 | 8,512 | +51/−6/+73, bag +25 | bag CI [−0.000274, 0.000680] |
| LBP-03 | + temporal (seed0만) | 8,489 | - | +22 | CI [−0.000363, 0.000720] |
| LBP-04 | + SLIM 4특징 (seed0만) | 8,435 | - | −32 | `root_fixed_slim` |
| LBP-05 | + preference 8특징 (seed0만) | 8,437 | - | −30 | `root_fixed_preference` |
| LBP-06 | + rich + temporal = **joint** | 8,580 / 8,541 / 8,551 | **8,613** | +113/+82/+110, bag **+126** | bag CI [0.000432, 0.001612]. 37번 주력 |
| LBP-07 | joint + preference(CLIP/속성) | 8,627 / 8,638 / 8,584 | **8,647** | vs joint +47/+97/+33, bag +34 | bag CI [−0.000173, 0.000725] (0 포함). vs none +160은 직전 대비가 아님 |
| LBP-08 | CG 후보 합집합(`root_expanded_none`) | 8,473 (seed0) | - | +6 | 후보 10,019,496행, 양성 29,243. 후보 확대만으로는 랭킹 이득 없음 |

LBP-07 이후 행의 matched 대조는 직전 단계다.

#### C2. 구조·특징 실험 중 채택하지 않은 것 (seed0, matched = LBP-07 8,627 또는 joint 8,580)
| ID | 변형 | hits | Δ | 상태 |
|---|---|---:|---:|---|
| LBP-09 | joint + 사용자 이웃 특징 8개(`neighbors`) | 8,582 | +2 vs joint | 제출 사유 부족 |
| LBP-10 | joint + hard-negative 샘플링(`hard60`: rank60 포함, easy 확률 0.1, 역확률 가중) | 8,533 | −47 vs joint | 제외 |
| LBP-11 | + 사용자 본인 리뷰 유사도(`personal`) | 8,605 | −22 vs LBP-07 | 제외 |
| LBP-12 | + rich Content-Gram 비율 7특징(`richgram`) | 8,644 | +17 | 작은 탐색, 추가 후보로만 |
| LBP-13 | + TF-IDF 단어/bigram 유사도(`lexical`) | 8,602 | −25 | 제외 |
| LBP-14 | + 범주형(`categories`: store/dept/midpath/leaf, 사용자 최빈 부서, 희소 군 <5→0) | 8,413 | **−214** (두 parity 모두 하락) | 제외 |
| LBP-15 | sentinel(−1e6) 결측 처리 + 20% 음성(`dense20`) | 8,605 | −22 | 제외. 결측 분기와 다른 모델 |
| LBP-16 | sentinel + 전체 음성 행(`densefull`) | 8,611 | −16 | 제외 (1500 round 1,536초) |
| LBP-17 | FREEDOM 학습 점수 4특징 stacker(`freedom`) | 8,614 | −13 | 제외 |
| LBP-18 | FREEDOM 새 후보 전용 compact 재랭커 단독 | 7,093 (R 0.05754) | none 대비 −1,374 | 단독 수치, 앙상블 아님 |
| LBP-19 | 위 후보 확률 ×0.5 / ×1.0를 기존 후보와 합쳐 Top20 | 8,646 / 8,653 | −1 / +6 vs 이미지 bag 8,647 | 새 후보 선택 43/1,789개, 신규 정답 0/6개. FREEDOM 배포 중단 |
| LBP-20 | 기존 full-row native XGB 대조 | **결과 없음** | - | ~12분 후 100 round 콜백 없이 자원 한계로 중단(약 11GB, 느림). `R/full_rows_screen.log` 0줄, `models/root_fixed_rich_temporal_preference_full/validation/`에 `sampling_method.json`만 |
| LBP-21 | 공변량(밀도) 가중 pilot (`src/push_covariate*.py`) | **NOT_RUN** (준비만) | - | 도메인 분류기 AUC .9995653/.9995659 (`R/models/root_fixed_rich_temporal_preference_fashiongram_covariate/validation/domain_training.json`의 `heldout_user_domain_auc[0,1]` = 0.9995652627/0.9995659325). 원 AUC ≈ 1은 개수 특징 소수점 표현에 의존. 추천 모델 미학습 (`covariate_prepare.log`, `models/*_covariate/validation/prepare_only.json`) |
| LBP-22 | 반올림 도메인 가중 joint97(`adapt`) | 8,829 | **−25** vs joint97 seed0 8,854 (parity −27/+2, CI [−0.000763, 0.000358]) | 제외. 도메인 분류기 재학습 AUC .9873/.9847. 높은 도메인 AUC ≠ 추천 개선 |

LBP-22의 자동 로그는 Gram 8,728 대비 +101로 표시하지만 관련 대조가 아니다(RESULTS.md가 명시). `R/models/root_fixed_rich_temporal_preference_fashiongram_covariate`에는 도메인 분류기 산출물만 있다.

#### C3. 독립 후보/표현 모델 (단독 점수, 분모 123,263, s0)
| ID | 모델 | 단독 hits | 요약 |
|---|---|---:|---|
| LBP-23 | AlphaRec 파생, τ=0.15, lr 1e-3, 2층 MLP(512→64) | 600 step 4,088 (best step550, final 3,545) | 신규 정답 Top100 2,089. smoke step2 2,379 |
| LBP-24 | 위, τ=0.10, lr 3e-4, 1600 step | best **step1500 4,370**, final 4,196 | RESULTS.md는 final만 기록 |
| LBP-25 | Alpha 점수를 joint seed0(8,580)에 가중 추가 | 가중 .05/.1/.2/.3/.5 → 8,590/8,579/8,591/8,509/8,361 | +10/−1/+11/−71/−219 (부호 혼재). 이후 학습 없음 |
| LBP-26 | 마스크 그래프 복원(`graph_denoise/hybrid_mask20`), 20% 가림 | best step800 4,196, final(1600) 3,761 | smoke step10 1,713. 최종 이득 미확인 |
| LBP-27 | FREEDOM 파생 aux0, 100 epoch | **5,823** (0.04724045), epoch95 5,821 | Top100 정답 15,586, 후보 밖 정답 1,920 |
| LBP-28 | 위 raw dot을 이미지 bag(8,647)에 가중 추가 | .05/.1/.2 → 8,651/8,664/8,632 | +4/+17/−15 |
| LBP-29 | FREEDOM smoke 1 epoch (`bge_clip_drop80`, aux .0001), aux0 smoke | 2,839 / 2,838 | smoke |
| LBP-30 | FREEDOM 월드(g1/g2/g3) | 완료 | s1은 epoch ~60/100에서 SIGTERM, 부분 산출물만 보존. 배포용 완성 모델 없음 |
| LBP-31 | 사용자 IDF-KNN (`user_neighbors`, s0만) | 3,268 (0.02651), Top100 7,838 | 내부 세계·재랭커·배포 없음 |
| LBP-32 | 사용자 이웃 검색(`neighbors`, s0) | 2,752, Top100 7,042 | 신규 정답 1,235. 재랭커 효과는 LBP-09 |

#### C4. Marqo FashionSigLIP 계열 (모두 pinned revision `c56244cc94f92419e8369fa71efdaf403b124ce8`)
인프라: 제공 URL 이미지 19,543장 다운로드(누락 ID 11391, 13965, 14106, 17484), 396,673,319 bytes. MPS 인코딩 450초, 19,547행 중 4개 영벡터. 텍스트 19,547×768(113초). 출시일 8특징 19,091개 날짜 파싱. CPU8/MPS32 첫 8벡터 최대차 8.2e-7.

| ID | 변형 | hits (seed0 / seed1 / seed2) | bag3 | Δ (matched = 이미지 bag/seed) | 판단 |
|---|---|---|---:|---|---|
| LBP-33 | 직접 유사도 7특징(`fashion`) | 8,652 / 8,594 / 8,641 | 8,659 | +25/−44/+57, bag **+12** | 약함, 일관성 낮음 |
| LBP-34 | **Content-Gram** 7특징(`fashiongram`; 가중 8.4, 양 cosine² , 평균 뺀 정규화) | 8,728 / 8,775 / 8,750 | **8,761** | +101/+137/+166, bag **+114**, CI [0.000302, 0.001548] | 채택된 핵심 블록 |
| LBP-35 | Gram 이미지 weight 32 (`gram_w32_virtual`) | 8,703 | - | **−25** vs 8,728 | 제외 |
| LBP-36 | Gram + 출시일 8 (`gram_launch`) | 8,757 | - | +29 vs Gram, parity +16/+13, CI [−0.000257, 0.000728] | seed0만 |
| LBP-37 | Gram + Cross13 (`gram_cross`) | 8,777 | - | **+49** vs Gram | seed0만. 자동 +150/+310은 대조가 다름 |
| LBP-38 | Gram + MI4 (`gram_mi4`) | 8,798 / 8,799 / 8,792 | **8,814** | +70/+24/+42, bag +53 | 3 seed |
| LBP-39 | Gram + ID Attention 번들 (`bundles/gram_attention`) | **NOT_RUN** | - | - | 번들만 준비, 랭커 로그 없음 |
| LBP-40 | **Joint97** = Gram + Cross13 + Launch8 + MI4 | 8,854 / 8,886 / 8,811 | **8,878** | vs Gram +126/+111/+61 (parity seed0 +63/+63), bag **+117**; vs MI4 bag +64 | Cross+Launch를 함께 추가한 것이라 개별 요인 아님 |
| LBP-41 | **NoID101** = Joint97 + NoID4 | 8,924 / 8,887 / 8,921 | **8,931** | vs Joint97 +70/+1/+110, bag **+53**, parity +19/+34, CI [−0.000104, 0.000964] | 채택. 0 포함 |

자동 JSON의 `control`은 대개 Gram bag이다. +53, +64, +117은 RESULTS.md·감사가 밝힌 대조(또는 직접 계산)다.

#### C5. Transformer(BGE-large-rich + FashionSigLIP 입력, 128차원 2층 4head, 마스크 복원) 단독
같은 s0에서 epoch를 고르고, 선택 epoch를 g1/g2/g3·배포 세계에 고정했다. 구조·난수·epoch 선택이 함께 바뀌므로 구조 하나의 순수 효과가 아니다.

| ID | 모델 | s0 선택 / 단독 hits | R@20 | 내부 g1/g2/g3 (진단) | 후보 밖 정답 Top100 / Top20 |
|---|---|---|---:|---|---|
| LBP-42 | 단일 벡터 ID (`attention`) | epoch 9/12, **5,683** (마지막 12 epoch 5,366) | 0.04610467 | 3,923 / 3,706 / 3,969 | 2,119 / 197 |
| LBP-43 | MI4 + ID (`attention_mi4_id`) | epoch 8/12, **6,096** (마지막 5,843) | 0.04945523 | 4,259 / 4,155 / 4,067 | 2,333 / 277 |
| LBP-44 | NoID (ID 임베딩 동결·상품 bias 유지, `attention_noid`) | epoch 29/30, **6,358** (마지막 6,294) | 0.05158077 | 4,575 / 4,594 / 4,534 | 2,460 / 242 |
| LBP-45 | 도메인 MI4 (FashionSigLIP 텍스트+이미지, `attention_domain_mi4`) | epoch 6/12, **6,175** (마지막 5,922) | - | **NOT_RUN** (s0 전용) | 2,400 / - |

LBP-42의 s1/s2 g-값은 5,383/5,546. 구 MiniLM 단일 기준 0.044539와 신 0.046105는 같은 s0 값이나 epoch·난수 진행이 달라 임베딩 효과만이 아니다. 과거 저장 실험의 ID 없는 0.047581, 관심사 4토큰 0.047808/0.047752는 단독 추천 값이며 최종 앙상블 개선 증거가 아니다. 도메인 MI4의 재랭커 결합은 NOT_RUN.

#### C6. CatBoost와 혼합비 (구성요소 단독·혼합, s0)
CatBoost 1.2.10(격리 vendor 설치; 첫 `pip` 시도는 "No module named pip"로 실패, uv로 설치), 대칭 depth 6, lr 0.04, l2 10, Bernoulli subsample .8, rsm .8, border 128, seed 0, 같은 20% 샘플 행·가중치를 사용했다. validation은 g1/g2/g3의 **5,534,431행**이다. s0/s1/s2 deployment의 5,565,150행과 다르다. 근거는 원본 로그 `catboost_joint101_validation.log`, `catboost_joint101_deployment.log`다.

| ID | 모델/혼합 | 500 tree | 1000 | 1500 | 판단 |
|---|---|---:|---:|---:|---|
| LBP-46 | **Cat72 단독**(72특징) | 8,636 | 8,674 | 8,705 | 대조 8,652(fashion seed0) 대비 −16/+22/+53 |
| LBP-47 | Cat72 + 이미지 bag(8,647) 25%/50% | 8,690 / 8,728 | 8,732 / 8,759 | 8,718 / 8,746 | 자동 control은 이미지 bag, +43~+112 |
| LBP-48 | Cat72 + **Gram bag(8,761)** 25%/50% | 8,774 / 8,767 | **8,792** / 8,766 | 8,785 / 8,775 | 선택 1000/25%: +31, parity +28/+3, CI [−0.000116, 0.000619] |
| LBP-49 | Cat72 1000 25% + MI4 bag(8,814) | - | **8,865** | - | +51 vs MI4 bag, parity +28/+23, CI [0.0000318, 0.000796]; vs 38번 주력 8,792 +73 |
| LBP-50 | Cat72 1000 25% + Joint97 bag(8,878) | - | **8,893** | - | +15, parity +5/+10, CI [−0.000258, 0.000502]. 39번 주력. `smoke_original`에서 같은 값·SHA 재현 |
| LBP-51 | Cat72 1000 25% + NoID101 bag(8,931) | - | 8,926 | - | **−5**. 기존 Cat은 새 모델에 이득 없음 |
| LBP-52 | **Cat101 단독**(101특징) | 8,900 | **8,912** | - (1500 tree 없음) | `catboost_virtual/joint101` |
| LBP-53 | Cat101 + 이미지 bag 25%/50% (자동 산출) | 8,773 / 8,886 | 8,794 / 8,904 | - | 올바른 혼합이 아님(이미지 bag과 혼합). 참고용 |
| LBP-54 | Cat101 + NoID101 bag **25%** | - | 8,949 | - | +18 vs 8,931 |
| LBP-55 | Cat101 + NoID101 bag **50%** | - | **9,001** | - | +70, **선택** (L2) |

Cat101 혼합비는 25%/50%만 시험(75% 등 NOT_RUN). Cat101을 1500 tree로 학습하지 않음.

#### C7. 사후 보정·주입 탐색 (모두 s0 구성요소 수준)
| ID | 탐색 | 결과 | 판단 |
|---|---|---|---|
| LBP-56 | calibration/edge 로컬 대응식 (`R/calibration/result.json`) | joint: 미보정 8,564 / cal.15 8,613 / +edge1.5 8,608; image: 8,604 / 8,647 / 8,651 | 보정 후에도 이미지 +43 유지(edge 적용 8,608→8,651). prior_retention .64, 지수 1.5 |
| LBP-57 | joint97+Cat main에 gamma 6개 (`gamma_joint97_cat/result.json`) | 0/.1/.15/.2/.3/.5 → 8,913/8,899/8,893/8,900/8,757/8,157 | gamma 0이 +20 (CI 0 포함, parity +17/+3). 최종은 gamma .15 유지 |
| LBP-58 | NoID 후보 밖 최상위 1개를 마지막 칸에 주입 (`novel_probe_noid.json`) | cutoff 1/3/5/10/20/50/100 → 8,889/8,888/8,869/8,848/8,798/8,757/8,754 | 기준 8,893 대비 전부 감소(−4~−139). cutoff 1은 CI가 0을 포함하지 않는 음수. 휴리스틱 폐기, 학습형 통합은 별개 |

#### C8. 배포 학습·제출 파일 (모든 단계의 CSV)
| 파일 | 주력 | 최종 결합 | 상태 |
|---|---|---|---|
| #36 | joint XGB bag3(57특징) 단독 | 없음 | 미제출 |
| #37 | 위 | 레거시 두 모델과 rank 1:1:1 | 제출, 0.07589 |
| #38 | Gram XGB bag3 75% + Cat72 25% | rank 1:1:1 | 미제출(보류) |
| #39 | Joint97 bag3 + Cat72 25% | rank 1:1:1 | 미제출(보류) |
| #40 | NoID101 bag3 50% + Cat101 50% | rank 1:1:1 | 사용자 제출, 0.07731 |
| #41 | 위 동일 | rank 4:1:1 | 사용자 제출, 0.07821 |

## 5. 최종 #41의 실제 구성과 근거

### 5.1 단계별 레시피 (코드 `src/push_rank_release.py`와 audit025로 확인)
1. **특징 101개**: base45(메타는 배포 시 F 집계) + rich 6 + temporal 6 + preference 8 + Gram 7 + Cross13 + Launch8 + MI4 4 + NoID 4.
2. **XGB**: 위 101특징, depth5 eta.02 1500 round, ranker seed 0/1/2 각각 s0/s1/s2 세 세계를 합쳐 학습(양성 전부 + 음성 20% 가중 5, 표본 seed 41000+100×seed+world). test 9,120,590행 확률의 float64 평균 = `raw_0.npy` (SHA 244d43f6...). 표본: seed0 s0/s1/s2 1,855,136/1,856,906/1,853,108행(가중 질량 9,164,100/9,173,718/9,155,276), 양성 27,895/27,703/27,566.
3. **CatBoost**: 같은 101특징·같은 seed0 표본의 1000 tree(5,565,150행). 모델 SHA 6ceb4196..., 확률 SHA 62a686fa....
4. **주력 확률** = 0.5 × XGB 평균 + 0.5 × Cat101. 9,120,590행 전체가 이 식과 정확히 일치(audit025). SHA af9462e18446e1a0....
5. **순위 결합**(사용자별 후보 내 백분위 순위, 동순위 평균): #41은 `(4×main + aug123 + aug12_rt)/6`, 즉 2/3, 1/6, 1/6. #40은 `(main + aug123 + aug12_rt)/3`.
6. 결합 순위 순서대로 **주력 확률의 정렬된 다중집합을 재배정**(주력 분포 remap).
7. 상품 질량 calibration gamma 0.15(기대 질량 = 0.25 × 전체 F의 상품 개수), 그리고 edge 보정 지수 1.5(관측 개수 분포의 이항 우도 EM 300회, 지지 15..5999, 로컬 split0 기대 개수 보간, 클리핑 [1,3]).
8. 사용자별 상위 20개. 36,043명 전원, 사용자당 20개 고유·유효·미관측.

레거시 두 모델(`runs/sim_v1/test_raw_count0.8_aug123.npy`, SHA 10774ba2...; `..._aug12_rt.npy`, SHA ff133ace...)은 이전 실험 산출물이다. 내부 구성은 [초기·중기 실험](EXPERIMENTS_EARLY.md)에 있다. 최종 결합은 새 주력, 레거시1, 레거시2의 3모델이다.

#40과 #41의 **차이는 5단계의 비중뿐**이다. 주력 확률·보정 입력·remap 방식·gamma·edge는 같다(#41 생성 시 단위 1 대조 실행이 #40과 바이트 단위로 일치).

### 5.2 재현 명령 (PLAN.md 기록, 이 문서가 재실행하지 않음)
- 표준 CSV: `src.push_blend_variant --variant cat101_50 --group rich_temporal_preference_joint97_noid_virtual --cat-dir <new full Cat dir> --iterations 1000 --fraction .50 --deployment --export` (`PYTHONPATH=R/catboost/vendor:$PWD`).
- 가중 CSV: `src.push_rank_release` with `--main-units 4` (표준 대조가 정확 일치해야 작동).
- Cat101: 같은 다섯 root(Gram, Cross, Launch, MI4, NoID), label `joint101`, `--iterations 1000`, `--deployment`.
- 코드 소스 SHA: `src/push_rank_release.py` 8b61984b...(audit025 기재), `runs/auto_submit/auto31.py` fa4e7e9e....

### 5.3 증거 경로
- 감사: `.omo/evidence/leaderboard_push_20261114/audit025-final101-release.md` (XGB 세 체크포인트와 Cat의 512행 실제 추론 일치, 9,120,590 평균·혼합 일치, 두 CSV의 720,860 순서 항목과 바이트 정확 재구성, 사용자 36,043·20 고유 미관측). 로컬 선택(9,001)은 audit024, NoID 번들·월드는 audit023.
- 릴리스 영수증: `R/model_blends/cat101_50/rich_temporal_preference_joint97_noid_virtual_cat/deployment/{release_identity,release_completion,completion,manifest}.json`, `R/rank_weighted/af9462e18446_w4/{identity,release}.json`.
- 모델: `R/models/root_fixed_rich_temporal_preference_joint97_noid_virtual/deployment/`, `R/catboost_virtual/joint101/fashion_d6_it1000_seed0/deployment/model.cbm`.
- CSV: `submissions/40_...cat50_...csv`(63542f81...), `submissions/41_rankmain4_..._cat50_cf08_cal015_edge15.csv`(32f990d6...).
- 40 vs 41 집합 차이: 32,853명, 평균 Top20 겹침 0.91693117(기술 통계일 뿐 성능 아님).
- 감사 성격: 파일·산출물 정확성 PASS, 성능 주장은 WARN. 검토자는 gpt-6-astra/high로 같은 모델 계열의 잠정 검토.

### 5.4 최종 주력 증거 요약 (9,001 대비 검증 가능한 수치)
- `R/model_blends/cat101_50/.../validation/it1000_cat50_hits.npy` 합 9,001, `bag_hits.npy`(NoID101) 합 8,931, cat101_25 합 8,949. 차이 +70, 짝수 인덱스 +37, 홀수 +33, 개선 467명·악화 397명, 차이 합의 표준오차 약 29.8(조건부, 선택 비보정). (이 세 배열을 직접 합산해 확인함.)
- 로컬 recall 0.07302272와 Public 0.07731/0.07821은 **서로 다른 대상**이다. 분모·데이터·최종 결합이 달라 비교하지 않는다.

## 6. 제출 기록과 Public 증거 (34~41)

기계 판독용 제출 기록은 [SUBMISSIONS.csv](SUBMISSIONS.csv)에 있다. 아래 미제출·업로드 차단은 당시 기록의 상태다. 인증된 최신 제출 이력은 조회하지 못했으므로 이후 별도 수동 제출 여부는 UNKNOWN이다.

| id | 상태 | Public | 증거 | 비고 |
|---:|---|---:|---|---|
| 34 | 미제출 | - | `runs/context_v1/RESULTS.md` | 학습 산출물 |
| 35 | Terra 제출, Complete | **0.07575** | `runs/context_v1/browser/result.md/.json` (2026-11-13 15:28:17 KST) | #32 0.07580 대비 −0.00005 |
| 36 | 미제출 | - | `R/RESULTS.md`, `TERRA37.md` | |
| 37 | Terra 제출, Complete | **0.07589** | `R/browser/submission37.json/.md` (2026-11-13 17:18:25 UTC) | #32 대비 +0.00009. 당시 2위, 1위 0.07811, 쿼터 3→2 |
| 38 | 미제출 | - | `R/browser/submission38.json` (20:45:24 UTC blocked_before_upload) | 이후 HOLD |
| 39 | 미제출 | - | `R/browser/submission39.json` (21:58:06 UTC blocked_before_upload) | HOLD |
| 40 | **사용자** 제출, Complete | **0.07731** | `R/browser/user_scores_40_41_20261114.png/.json` (2026-11-14 11:53:27 KST 파일명 시각) | Terra 23:13:40 UTC 시도는 차단(`submission40.json`), 이후 사용자가 제출. 쿼터/순위 미표시 |
| 41 | **사용자** 제출, Complete | **0.07821** | 위와 같음 | 과거 번호 01~41 중 식별 최고. 40 대비 +0.00090, 37 대비 +0.00232 |

주의:
- 40/41의 파일 식별은 화면의 파일명 앞 8자리 해시(`63542f81`, `32f990d6`)와 로컬 `/tmp` 별칭 기록에 의존한다. 화면에 전체 SHA는 없다.
- Terra의 40/41 차단 영수증(`submission40/41.json`, `FINAL_DELIVERY.md`의 "40번은 업로드 이전에 차단, 41번은 미시도"와 `TERRA_FINAL.md`, `GOAL_BLOCKER.md`)은 **역사 기록**이다. 사용자 스크린샷이 이를 대체한다. 미제출로 취급하거나 중복 제출하지 않는다.
- 같은 화면에서 40이 "23s ago", 41이 "now"로 표시된다. 두 제출은 수십 초 간격이다. 쿼터 영향은 미확인.
- 과거 Mac 수집만으로는 0.07931 파일을 식별하지 못했다. 이번 서버 대조에서는 `ordering_rank411.csv`에 대한 사용자 보고와 파일 해시를 확인했다. 과거 #41에 0.07931을 붙이지 않는다.
- 로컬과 Public의 관측 차이는 전이율이 아니다. #32→#35는 구성요소 −3 hits와 Public −0.00005다. #32→#37의 +126 hits는 새로운 root-fixed 대조군 대비이며 #32와 직접 비교한 CV가 아니다. Public은 +0.00009다. #37→#40은 같은 root-fixed 프로토콜에서 여러 특징·모델 변경을 합친 주력 8,613→9,001과 Public +0.00142다. #40→#41의 전체 로컬 CV는 NOT_RUN이며 Public은 +0.00090이다.

## 7. 종결된 실패·기각 가족 요약 (이유와 상태)

| 가족 | 마지막 측정 | 결정 |
|---|---|---|
| 일 단위 시간 (context) | 8,582 vs 8,589 (g1 screen) | 이득 없음 |
| 이미지/속성 단독 (구 프로토콜) | screen +45 → 샘플링 3-seed −17 | 재현 실패. 단 신 프로토콜에서 joint 위에 +34 (CI 0 포함) |
| 샘플링 학습 | 3-seed −40 vs 구 | 정확도 이득 아님(메모리 절감) |
| 후보 확장(CG/CLIP/TextKNN/FREEDOM/Alpha/Graph/User-KNN) | 최대 +11 / +6 | 검색 coverage는 늘었으나 최종 랭킹 이득 약함. 후보 밖 정답 2,000여 개가 Top20 이득이 되지 않음 |
| SLIM | −25 / −32 | 기각 |
| hard-negative | −47 | 기각 |
| 개인 리뷰, TF-IDF, 범주형, sentinel 결측(20%·전체) | −22, −25, −214, −22, −16 | 기각 |
| FREEDOM stacker/rescue | −13, −1/+6 | 기각, 배포 중단 |
| Alpha·그래프 복원 점수 추가 | ≤ +11 | 기각 |
| 반올림 도메인 가중 | −25 | 기각 |
| Gram 이미지 weight 32 | −25 | 기각 |
| NoID 후보 주입 | 전 cutoff 하락 | 휴리스틱 기각 |
| 기존 Cat72를 NoID101에 25% | −5 | 이득 없음 |
| gamma 변경 | gamma0 +20(CI 0 포함) | 최종 .15 유지 |
| 공변량 가중, Gram+Attention 번들, 도메인 MI4 결합, Cat101 75%/1500, Cross·Launch 개별 3-seed | NOT_RUN | 시도하지 않음 |

## 8. 중단·오류·무결과 시도 목록

| 위치 | 무엇이 | 상태 |
|---|---|---|
| `context_v1/pipeline.log` | OMP 스레드 2 제한 상태 SIGINT, exit 130 | 산출물 없음 |
| `context_v1/pipeline_omp8.log` | 전체 후보 seed1 900 round에서 중단 | 모델 미저장 |
| `context_v1` 샘플링 preference 배포 | 400 round 후 중단 | 모델·CSV 없음 |
| `context_v1/browser/result.md` 첫 시도 | 파일 선택창 Open 비활성 | 업로드 전 차단, 쿼터 미소모 |
| `slim_v1` 첫 특징 캐시 | seen 점수를 0으로 되돌린 순위 오류, XGB 학습 중 중단 | 완성 모델 없음, 캐시 보존 |
| `candidate_v1/ranking.log` | corrected 이전 실행 접미사 실패 | `ranking_fixed.log`로 대체 |
| `R` native full-row XGB | ~12분 후 중단 | 무결과 (`full_rows_screen.log` 비어 있음) |
| `R` 이미지 배포 seed1 | 일시정지 후 종료, seed0는 해시 재사용 후 재개 | 완료 (`image_deployment_resume.log`) |
| `R` FREEDOM 배포 s1 | epoch ~60에서 SIGTERM | 부분 산출물만 |
| `R` FREEDOM 큐 부모 | SIGSTOP 후 재개 | 정상 완료 g1/g2/g3 |
| `R/catboost_install.log` | pip 없음 | uv로 대체 설치 |
| `R` 공변량 pilot | 분류기만 | 추천 모델 NOT_RUN |
| `R` Gram+Attention 번들 | 번들만 | NOT_RUN |
| `R` 도메인 MI4 | s0 전용 | 결합 NOT_RUN |
| Terra 브라우저 (38, 39, 40, 41, goal 재개 2회) | `cgWindowNotFound`(-10005), extension timeoutMs | 자동 업로드는 차단. 이후 사용자 스크린샷으로 40·41번만 제출 완료를 확인 |
| Terra 20:10 UTC 상태 확인 | 리더보드·쿼터 읽기 실패 | 값 미관측 |

## 9. 오래되었거나 충돌하는 주장

1. `R/RESULTS.md` 맨 위("두 제출 남음, 1위 0.07811 격차 0.00222, 1위 목표 활성"): 2026-11-13 17:18 UTC 기록. **오래된 값**. 이후 Public과 리더보드는 6장과 1.1을 따른다.
2. `R/FINAL_DELIVERY.md`의 "사용할 파일" 표에서 40번이 우선순위 1, 41번이 2로 표시: 제출 이전 기록. Public은 41번이 더 높다. 같은 파일 하단의 "이전 자동 업로드 시도" 절(cgWindowNotFound, "미시도")도 역사 기록.
3. `R/PLAN.md`의 "다음 제출 약 21:00 UTC", "최대 두 제출 가능", "38/39 보류" 등 일정·쿼터 문장, `TERRA_FINAL.md`의 "released ... deadline 23:41 UTC", `GOAL_BLOCKER.md`: 모두 역사 기록. 최종 상태는 사용자 스크린샷.
4. `R/METHOD_REPORT_KO.md`의 "현재 선택/현재 최고"는 당시 #41의 0.07821을 뜻한다. 현재 서버 제출본의 사용자 보고 0.07931과 그 레시피는 13장에서 별도로 다룬다.
5. `runs/context_v1/{selection,sampled_selection}.json`: 중단된 단계의 stage 값. 최종은 `final_selection.json`.
6. 자동 평가 JSON의 `control`/`comparison`: 이미지 bag·Gram bag 등 부적절한 대조일 수 있다(예: gram_cross +310/+150, noid101 +170, Cat101 이미지 bag 혼합). 맞춘 대조는 RESULTS.md 문장 또는 로그를 따른다. RESULTS.md 자체도 "자동 로그가 8,728 대비 +101로 쓰지만 관련 대조 아님"이라고 명시한다.
7. 같은 특징의 구/신 프로토콜 수치 충돌(rich −9 vs +51, temporal −12 vs +22, SLIM −25 vs −32, preference +45/−17 vs −30/+34). 프로토콜 차이의 관측이며 어느 한쪽이 틀렸다는 뜻이 아님.
8. RESULTS.md가 Alpha 1600 step "final 4,196"만 쓰고 best step1500의 4,370을 적지 않음. JSON이 우선.
9. `R/RESULTS.md`는 "FREEDOM full-world queue stopped; partial s1 preserved"로 두 번 기술해 중복되나 사실 모순은 아님.
10. `runs/context_v1/EVIDENCE.md`의 "일 단위 시간·이미지/속성 특징이 재랭커를 좋게 한다는 주장: 개선 미확인"은 구 프로토콜 결론. 신 프로토콜에서 joint(+126)는 별개 결과.
11. `runs/context_v1/RESULTS.md` 제목이 "차기 모델 실험 결과"이고 `next_model_20261113/RESULTS.md`도 "차기 모델 추가 실험 결과"라 두 배치의 이름이 겹친다. 전자는 context(35번 제출), 후자는 후속 4방법 배치.

## 10. 커버리지와 한계

읽거나 대조한 것:
- 문서: 범위 7개 폴더의 PLAN/RESULTS/EVIDENCE/EXECUTION/METHOD_REPORT_KO/FINAL_DELIVERY/GOAL_BLOCKER/ROOT_METADATA/ALPHA_PLAN/TERRA37·38·39·FINAL, `candidate/rich/temporal/slim` 감사 MD(발췌), `context_v1` 감사 MD, `audit025`.
- 결과 JSON·로그: `R/models/*/validation`의 평가 JSON 55개 전체 표, `model_blends` 12, `catboost` 9, `catboost_virtual` 6 평가, `calibration/result.json`, `gamma_joint97_cat/result.json`, `novel_probe_noid.json`, alpha/graph/freedom 결과 JSON, `fashion/attention*` 결과·완료 JSON, `rank_weighted/*`, `release_*`, `browser/*` 중 submission37~41·user_scores·deadline_check·readiness·status 등, `R/*.log` 마지막 줄 전수(약 130개), `context_v1`, `candidate_v1`, `slim_v1`, `rich_text_v1`, `temporal_support_v1` 핵심 JSON.
- 직접 계산한 것: 해시(SHA-256) 8개 CSV, `bag_hits.npy`/`cat101_25`/`cat101_50`/`root_fixed_none bag` 합계와 parity.
- 파일 수: `context_v1` 153, `next_model_20261113` 2, `rich_text_v1` 27, `temporal_support_v1` 27, `slim_v1` 47, `candidate_v1` 43, `leaderboard_push_20261114` 41,906(이미지 19,547 포함).

읽지 않았거나 직접 확인하지 못한 것:
- `.npy`/`.ubj`/`.pt` 바이너리(위 세 hit 배열 제외). 모델을 다시 불러 추론하지 않았다.
- audit009~024 개별 보고서 전문과 `.aris` trace 전문. RESULTS.md와 audit025, 필요 시 grep한 구절로 대신함. `.omo/evidence/leaderboard_push_20261114/`에 audit009~025(17건)와 초기 보고서 8건(root-metadata, variants-alpha, completed-bag-methods, deployment-freedom, image-review, freedom-trained, rescue-categorical, fashion-preflight)의 파일 존재는 확인했다.
- `src/` 전체. `src/push_rank_release.py` 전문만 읽었다.
- 다운로드한 이미지 19,547개, 비전 vendor 코드.
- 과거 Mac 수집 당시에는 0.07931 파일·레시피를 확인하지 못했다. 현재 서버 파일의 출처는 13장에서 보완했다. 공개 페이지의 순위·제출 횟수는 여전히 저장된 관측이며 재조회하지 않았다.
- "시간·메모리·쿼터" 같은 운영 값은 RESULTS.md/PLAN.md의 자기 보고. 감사·재계산한 것과 구분하지 못한 곳이 있다.
- 통계: 1~12장의 CI는 원문의 조건부 정규근사를 옮겼다. 독립 분할 검증이나 다중 비교 보정은 없다. 13장의 추가 실험은 별도 조건부 블록 bootstrap 구간이다.

항목 수(이 문서 안의 ID): `CTX-` 14, `NXT-` 4(+서브 변형 다수), `LBP-` 58. 제출 레코드 34~41 8건(점수 있음 4건: 35, 37, 40, 41; 점수 없음·미제출 4건: 34, 36, 38, 39). `R/*.log`는 124개를 마지막 줄 기준으로 훑었다.

## 11. 과거 전송 계획과 현재 서버 경로
과거 9,001/8,931은 Mac 저장 모델 재현을 위한 기준이었다. 현재 서버는 원데이터에서 입력을 재구성했고 서버 control을 별도로 학습했다. 이전 Release 전송 계획을 현재 필수 절차로 적용하지 않는다.
최종 3모델 앙상블의 누수 없는 CV는 여전히 미실행이다. 13장의 서버 스택·hillclimb 결과도 주력 구성 요소의 검증이며 이 전체 CV를 대신하지 않는다.

## 12. 원본 증거 경로 색인

- 리더보드 푸시 요약: `R/RESULTS.md`, `R/METHOD_REPORT_KO.md`, `R/FINAL_DELIVERY.md`, `R/PLAN.md`, `R/ROOT_METADATA.md`.
- 모델 평가: `R/models/<group>/validation/{seed*_evaluation,bag_evaluation,extra_comparison,dense_comparison,categorical_comparison,sampling_comparison,rescue_evaluation}.json`.
- 배포 모델: `R/models/<group>/deployment/`, `R/model_blends/*/deployment/`, `R/catboost*/**/deployment/`.
- 혼합: `R/model_blends/*/validation/*_evaluation.json`, `R/catboost*/**/validation/*_evaluation.json`.
- 외부 신경 모델: `R/alpha/`, `R/graph_denoise/`, `R/freedom/`, `R/fashion/attention*/`.
- 브라우저: `R/browser/`, `runs/context_v1/browser/`.
- 감사: `.omo/evidence/{context_v1,candidate_v1,slim_v1,rich_text_v1,temporal_support_v1,leaderboard_push_20261114}/`, `.aris/traces/experiment-audit/2026-11-13_run01/`, `2026-11-14_run01/`.
- 구 프로토콜 배치: `runs/context_v1/`, `runs/next_model_20261113/results.json`, `runs/candidate_v1/ranking_screen.json`, `runs/slim_v1/`, `runs/temporal_support_v1/seed0.json`, `runs/rich_text_v1/seed0.json`.
- 제출 CSV: `submissions/{34..41}_*.csv`.
- [과거 원본 구조화 기록](RESULTS_RAW.jsonl), [과거 근거 경로·해시](EVIDENCE_INDEX.jsonl), [공개 관측과 현재 서버 상태](LIVE_STATUS.json)를 함께 제공한다. ID(`CTX-`, `NXT-`, `LBP-`)별 근거 경로로 과거 원본 데이터를 찾을 수 있다.

## 13. 서버 실행과 최신 추가 실험 (2026-11-17)

이 절은 현재 서버의 실제 JSON·로그를 기준으로 한다. 완료된 실행의 결과를 재측정하지 않았고, 원본 receipt를 수정하지 않았다. 서버의 접근 가능한 자료 439개를 [SERVER_EVIDENCE.jsonl](SERVER_EVIDENCE.jsonl)에 보존했다.

### 13.1 입력 재구성과 서버 실행

Conda Python 3.13.9, GB10 ARM64, torch 2.14.1+cu130 환경에서 대회 원데이터부터 특징·학습·검증·CSV까지 실행했다. 현재 소스와 실행 당시 `pipeline/source.sha256`의 8개 해시가 일치한다. XGBoost 3.4.1, CatBoost 1.2.10, numpy 2.3.5는 deployment spec에 기록된 버전이다.

리뷰 텍스트 처리·기본 CLIP·기본 Attention의 누락된 생성 설정은 명시적으로 재구성했다. 따라서 과거 #41과 바이트 동일한 재현이 아니다. 원본 world와 리뷰 순서 lock는 유지했다. 준비 기록, 전처리 차이와 실행 검증은 `docs/GPU_VERIFICATION.md`와 `docs/GPU_RUNBOOK.md`를 따른다.

### 13.2 E0·E1 스택 비교

g1/g2/g3로 학습하고 s0에서 평가했다. 분모는 모두 123,263이다. 혼합은 XGB bag3와 CatBoost의 50:50 확률 평균이며 최종 legacy rank411 전체 CV가 아니다.

| 구성 | 특징 수 | XGB bag3 hits | Cat50 혼합 hits | 혼합 Recall@20 | 결정 |
|---|---:|---:|---:|---:|---|
| control | 101 | 8,934 | 8,993 | 0.07295782 | 서버 비교 기준 |
| ordering_shuffled | 106 | 8,936 | 8,987 | 0.07290915 | 음성대조, 배포 제외 |
| ordering | 106 | 9,289 | 9,298 | 0.07543221 | 양쪽 대조군의 모든 고정 게이트 통과, 선택 |
| e1, NoID·MI4 5-seed | 101 | 8,941 | 9,018 | 0.07316064 | bag·짝홀·혼합 게이트 실패 |

스택 게이트는 bag +40 이상, 모든 seed −10 이상, 사용자 짝·홀 비감소, 혼합 +30 이상이다. ordering은 control 대비 bag +355·혼합 +305, 교란 대비 +353·+311이다. E1은 control 대비 bag +7·혼합 +25여서 미채택했다. E1의 seed 기준은 통과했지만 bag 짝수 사용자 차이는 음수였다.

근거는 `runs/gpu_ladder/stack/<label>/validation/{bag_evaluation,it1000_cat50_evaluation,compare_control}.json`, `ordering/validation/compare_ordering_shuffled.json`, `runs/gpu_ladder/pipeline/selection.json`이다.

5-seed expert 단독 결과도 남아 있다. 아래는 `pipeline/logs/five_seed_experts.log`의 ensemble hits이며 재랭커 혼합 점수와 다르다. 모두 분모 123,263이다.

| expert | s0 | s1 | s2 |
|---|---:|---:|---:|
| NoID 5-seed | 6,621 | 6,401 | 6,466 |
| MI4 5-seed | 6,867 | 6,765 | 6,774 |

단독 expert 이득만으로 스택 승격을 대신하지 않았다. `e1_ordering`은 선행 E1 실패로 미실행이다. E1-long·E2·E3·E4도 현재 서버 결과가 없다.

### 13.3 현재 제출본과 Public 출처

`pipeline/submission.json`은 `submission.csv`의 source를 `submissions/ordering_rank411.csv`로 기록한다. 두 파일의 SHA256은 `440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5`다. 36,043명 각각에 서로 다른 미관측 상품 20개가 들어 있다.

현재 레시피는 ordering 106개 특징, XGB 1,500 rounds·seed 0/1/2, CatBoost 1,000 iterations·seed0, 확률 50:50, count factor 0.8이다. 최종 test 예측은 주력과 legacy 두 모델을 4:1:1로 결합하고 gamma 0.15·edge 1.5를 적용했다.

Public 0.07931은 `hillclimb_07931/baseline.json`과 `docs/GPU_VERIFICATION.md`에 기록된 사용자 보고다. 자동 제출이나 이번 인증 API 조회의 결과가 아니다. 생성 당시 `selection.json`의 `public_score: unmeasured`는 그대로 보존한다. rank111 대안의 Public 점수와 Kaggle 최종 선택은 UNKNOWN이다.

### 13.4 최신 hillclimb 탐색

기존 ordering을 기준으로 pairwise와 NDCG 목적함수를 비교했다. 관측 사용자 순서의 128명 블록으로 탐색 21,632명과 확인 14,411명을 나눴다. 탐색 분모는 73,965, 확인 분모는 49,298이다. 확인 사용자도 과거 s0 실험에는 사용됐으므로 새 독립 holdout이 아니다.

CatBoost 비중은 저장 예측으로 비교했다. `hillclimb_07931/search/results.json`의 탐색 결과다.

| CatBoost 비중 | 탐색 hits |
|---|---:|
| 25% | 5,604 |
| 50% | 5,610 |
| 75% | 5,584 |

50%를 유지하고 rank 목적함수의 사용자 내 순위 결합 비중 alpha를 비교했다. 아래는 각 arm의 seed0 결과다.

| 목적함수 | alpha 0.10 | alpha 0.25 | alpha 0.50 |
|---|---:|---:|---:|
| pairwise | 5,630 | 5,554 | 5,463 |
| NDCG | 5,630 | 5,596 | 5,519 |

고정 동률 규칙으로 pairwise·alpha 0.1을 선택했다. pairwise seed1·2를 추가해 총 pairwise 3개와 NDCG 1개 모델을 학습했다. 각 모델은 1,000 rounds, g1/g2/g3의 27,419,804행·108,129 query·106개 특징을 사용했다.

각 `models/validation/*/completion.json`은 errors 0, s0 예측 9,162,830행, 당시 2,048행 재추론 최대 오차 0을 기록한다. 이번 최신화가 이 추론을 다시 실행한 것은 아니다.

### 13.5 고정 후보 확인과 미채택

`selection_frozen.json`으로 설정과 예측 hash를 고정한 뒤 `confirmation/comparison.json`을 기록했다.

| 집합 | 분모 | 기준 hits | pairwise 3-seed 결합 hits | 차이 |
|---|---:|---:|---:|---:|
| 전체 s0 | 123,263 | 9,298 | 9,316 | +18 |
| 탐색 사용자 | 73,965 | 5,610 | 5,612 | +2 |
| 확인 사용자 | 49,298 | 3,688 | 3,704 | +16 |

확인 +16은 +15 기준을 통과했고 확인 짝·홀 +9/+7도 통과했다. 전체 +18은 +50 기준에 미달했다. 개별 seed 차이 +9/−4/−28 중 마지막은 −10 하한보다 낮았다. `promote`는 false다.

조건부 블록 bootstrap 95% Recall 차이 구간은 [−0.00024447, +0.00052651]로 0을 포함한다. 반복 s0 선택 편향을 보정한 구간이나 Public 개선의 증거가 아니다.

`export.json`은 `status: not_promoted`, `new_csv: null`을 기록했다. 최종 test ranking 학습이나 새 CSV는 만들지 않았고 기존 제출본을 보존했다. 마지막 판단 기록은 `decision.tsv`의 2026-11-17 02:38:19 UTC export 행이다.

### 13.6 현재 남은 제약

- 전체 4:1:1 블렌드의 누수 없는 CV는 미실행이다. 9,316을 새 제출 모델의 성능으로 보고하지 않는다.
- scratch `/dev/shm/amazon-topk-azlcujj9`가 현재 없고 symlink 66개가 끊겨 있다. 실행 당시 검증 성공과 지금 재학습 가능 여부는 다르다.
- E1-long·E2~E4와 `Qwen/Qwen3-14B + LoRA + RAG` 구상은 새 실험 승인이 아니다. 후자는 별도 미설계 텍스트 모델 구상이다.
- 외부 리더보드·제출 이력·최종 선택은 이번에 재조회하지 않았다.

