---
title: Conventional candidate-aware recommender upgrade
slug: cf-candidate-upgrade
status: done
created: 2026-11-17
tier: base
review: passed
---

# 기존 추천기 개선: NoID·MI4 후보 통합과 재학습

## Request
> 현재 점수와 Ordering Effext(LMS 공지 내용으로써 데이터 정렬?에 따라 점수에 영향을 미침)을 바탕으로 다음 모델 설계해줘.

> 설계 끝나면 실험 및 submission까지 뽑아줘. 실험은 tmux로 이 로컬이 끊겨도 돌아가도록 해줘

> Qwen말고 다른 방법은 없나? 이건 너무 사기치는 것 같아서 기존의 방식에서 개선하는 방향을 가보고 싶은데

> ㄴㄴ Qwen처럼 Open Weight모델 중 크기가 큰 모델에 대한건 제외하고, Ordering같은 기법들은 모든 방법을 동원하여 점수를 올려줘

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | 이번 실행에서 Qwen·LoRA·RAG를 제외하고 기존 추천 방식 개선을 택한다. | 사용자의 최신 답변 |
| D2 | 설계 후 실제 실험과 제출용 CSV를 만들고, 장시간 실행은 detached tmux에서 유지한다. | 사용자의 추가 요청 |
| D3 | 현재 Public 0.07931 제출본은 보존한다. Kaggle 업로드·최종 선택 변경은 요청되지 않았다. | 기존 사용자 보고와 실행 범위 |
| D4 | 큰 Open Weight 모델은 제외하되 Ordering 등 규칙이 허용한 기법을 활용해 점수를 높인다. Ordering을 기존 수준으로 제한하지 않는다. | 사용자의 Ordering 정책 선택 답변 |

이전 Qwen 설계는 abandoned다. 설치·모델 다운로드·학습을 하지 않았으며 이 문서만 활성 계획으로 사용한다. 사용자는 기존 방식의 개선·Ordering 활용·tmux 실험·CSV 생성을 승인했다. 고정 비교 실험으로 후보를 선택하며 모든 가능한 기법을 무제한 탐색한다는 뜻으로 확대하지 않는다.

## Goal
기존 협업 필터링·Attention·GBDT 모델이 찾은 유효 상품을 후보 단계에서 놓치는 문제를 개선하고, 후보 생성과 학습의 분포를 맞춘 새 모델을 tmux에서 실험해 별도 submission CSV를 생성한다.

## Acceptance criteria
- [x] A1 Qwen/대형 Open Weight 모델·새 외부 데이터·새 인코더 없이 기존 CF·NoID·MI4·GBDT와 허용된 Ordering 기법으로 구현한다.
- [x] A2 기존 후보 C0를 보존하고 같은 관측 world의 NoID/MI4 Top50 및 Ordering 이웃 Top50을 선택적으로 합친다. 중복·seen·잘못된 ID를 제거하고 신규 후보에도 모든 특징을 계산한다.
- [x] A3 확장 후보로 학습한 재랭커를 같은 후보 생성법의 평가/test world에 적용한다. 숨긴 interaction·리뷰가 학습/집계/후보에 들어가지 않는다.
- [x] A4 같은 검증 조건의 기준/확장 후보를 비교하고, 후보 oracle·주력 혼합·전체 블렌드·Public을 분리한다. 성능 미달도 정직하게 기록한다.
- [x] A5 실제 실험·최종 학습·추론이 detached tmux에서 진행하며 로그·상태·체크포인트·완료 영수증을 보존한다. 중복 실행과 설정이 다른 resume은 거부한다.
- [x] A6 기존 제출본을 변경하지 않고 36,043명의 유효한 Top20 CSV를 별도로 생성·검증한다. 채택되지 않은 후보에는 not_promoted를 표시하고 업로드하지 않는다.

## Won't
- Qwen, LoRA, RAG, CoT, 자유 생성 추천, 새 사전학습 모델 다운로드.
- 사용자 ID/숨긴 행 간격을 순서 대용으로 사용하거나, 공지의 허용 범위를 외부 Amazon 정답 사용으로 확대.
- 과거 실패한 마지막 칸 후보 주입, 신규 후보에 옛 모델을 재학습 없이 적용, 기존 승격 기준 완화.
- 기존 데이터·symlink·제출본 삭제, 전역 설정 변경, 유료 원격 자원, 자동 Kaggle 업로드·커밋.
- 후보 정답 증가를 Recall 증가라고 보고하거나 성능 상승을 보장하기.

## References
| Topic | Source | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| R1 현재 결과 | runs/gpu_ladder/pipeline/selection.json; runs/gpu_ladder/stack/ordering/validation/compare_control.json; runs/gpu_ladder/hillclimb_07931/confirmation/comparison.json | 현재 원본 JSON | main hits 9298/123263; Public 0.07931 사용자 보고 | T1, T4 |
| R2 공지·평가 | handoff/sources/ORDERING_NOTICE_USER.md; handoff/sources/COMPETITION_OVERVIEW_20261117.txt; handoff/EXPERIMENTS_RECENT.md | 저장된 원문·사용자 공지 요약 | capped micro Recall@20 | T1, T4, T5 |
| R3 후보·학습 | src/rerank.py candidate_frame/Components; src/gpu/train_frozen.py; src/gpu/factors.py; src/gpu/emit.py; src/gpu/stack.py | 현재 코드 | torch 2.14.1+cu130; XGB 3.4.1; CatBoost 1.2.10 | T2, T3, T4 |
| R4 데이터·출력 | src/data.py; src/gpu/worlds.py; src/gpu/pipeline.py; src/sim_deploy.py; src/push_rank_release.py; src.validate_submission | 현재 코드 | 기존 7 worlds 및 새 확인 split | T1, T3, T4, T5 |
| R5 실제 후보 자료 | runs/attn2_v1/frames/s0/{user,item,label}.npy; fashion/attention_noid 및 attention_mi4_id/features_seed0/s0/top100.npy | 현재 서버 산출물 | s0 9162830 후보 | T1, T2 |

새 라이브러리 API·의존성은 추가하지 않는다. 기존 코드와 설치 버전을 재사용한다. R2의 LMS 자료는 사용자가 전달한 공지의 요약이며 직접 LMS에 접속한 원문 증거는 아니다.

## Contracts

### 근거와 선택 이유

현재 파일은 ordering_rank411.csv, 사용자 보고 Public 0.07931이다. 같은 s0 주력 XGB/CatBoost 혼합에서 순서 미사용 8993, 실제 순서 9298, 교란 8987 hits다. E1의 expert 5-seed 교체는 +25로 승격 실패, pairwise 혼합은 +18과 seed 최저 −28로 실패했다. 단순 seed/목적함수 재탐색보다 후보-학습 연결을 바꾼다.

기존 NoID/MI4의 Top100과 실제 현재 s0 후보를 직접 대조했다. 라벨은 원본 split 정답과 일치함을 검사했다. 분모 123263이며 s0는 이미 여러 번 선택에 쓰인 데이터다.

| 각 expert에서 추가할 범위 | 실제 신규 후보 행 | 후보 안으로 들어오는 추가 정답 | 후보 정답 0명이던 사용자 중 구제 | 합집합 oracle20 |
| --- | ---: | ---: | ---: | ---: |
| 기존 C0 | 0 | 0 | 0 | 0.22631284 |
| Top16 | 134710 | 303 | 163 | 0.22877100 |
| Top32 | 415451 | 870 | 439 | 0.23337092 |
| Top50 | 843253 | 1643 | 807 | 0.23960962 |
| Top100 | 2421780 | 4064 | 1971 | 0.25924243 |

**선택: 각 Top50.** 신규 행은 기존 대비 약 9.2%이며, Top100의 큰 확대보다 보수적이다. 이는 후보 상한 측정으로 고른 초기 레시피이지 최종 추천 성능 최적값이 아니다. 추가 정답 1643개를 실제 Top20에서 맞힐 수 있다는 뜻이 아니다. 과거 후보 확장에서도 이 전환이 실패했으므로 재학습·대조군 검증이 핵심이다.

### 모델

1. 기본 후보 C0: 기존 blend Top200 + 기존 expert별 Top30 합집합. 기존 후보를 제거하지 않는다.
2. 신규 후보: 관측 world로 학습한 NoID Top50·MI4 Top50, 그리고 관측 리뷰 첫 등장 순서에서 반경128명의 관측 상품을 거리 역수와 이력 길이로 가중한 Ordering Top50. 사용자의 관측 상품과 C0 중복을 제거한다.
3. 표현: 기존 BGE-large-rich/FashionSigLIP 고정 특징과 128차원·2층·4-head Attention을 그대로 사용한다. NoID는 ID embedding 없이 의미 표현, MI4는 4개의 관심 벡터를 사용하는 기존 모델이다. 새로운 LLM이 아니다.
4. 학습: NoID 29 epochs, MI4 8 epochs, 기존 masked-set objective와 seed0 recipe를 우선 고정한다. epoch/5-seed 증가를 이번 실험의 개선점으로 섞지 않는다.
5. 재랭커: 기존 101개 일반 특징에 `candidate_from_noid`, `candidate_from_mi4`, `candidate_from_order`, `candidate_new` 출처 특징을 추가한다. 이미 있는 각 expert의 z/rank/logit/probability를 중복 추가하지 않는다. Ordering 경로에는 기존 5개 순서 특징을 사용한다. 순서 완전 제거 대조에서는 후보와 출처 비트의 순서 정보도 제거한다.
6. 후보 안에 새로 들어온 상품에도 기존 특징을 모두 계산하고, 모든 훈련 world의 후보도 동일하게 확장한다. 순서가 다른 기존 배열을 붙이거나 신규 상품의 미계산 점수를 임의 0으로 채우지 않는다.
7. XGB binary logistic depth5/eta0.02/1500 rounds seed0/1/2, CatBoost depth6/lr0.04/1000 iterations seed0, 혼합 50:50를 고정한다. 양성 전체/음성20% weight5, count factor0.8, 기존 보정도 비교 양쪽에서 동일하게 적용한다.
8. 최종 legacy 두 모델을 포함한 4:1:1 결합은 동일 후보에서의 점수로 수행한다. 새로운 상품의 legacy 점수가 없으면 기존 배열을 0-padding하지 않고 해당 특징/점수를 생성한다.

후보 포함 비트는 각 Top50 집합 포함 여부이고 `candidate_new`는 C0 밖인지다. 기본 후보에도 출처 비트를 계산한다. seen 마스크는 최종 후보 합집합에도 적용한다. tie는 item_id 순서로 고정하고 실제 후보 identity를 특징·예측 manifest에 바인딩한다.

### Ordering 및 후보 선택

Ordering 인덱스는 원본 리뷰에서 관측 interaction만 먼저 필터링한 뒤 첫 등장 순위를 만든다. 사용자의 수치 ID, 시간순 정렬, 숨긴 행의 위치는 사용하지 않는다. 신규 후보 점수는 반경128 안의 다른 사용자 v에 대해 `1[i∈H_v] / ((1+distance(u,v))*sqrt(|H_v|))`를 합한다. 이 점수의 Top50 unseen만 proposal로 제공한다. 순서 사용은 대회 전용임을 보고한다.

dev에서는 같은 기준점으로 다음 네 후보 구성을 비교한다.
- `base`: 원 후보 + 기존 Ordering 특징.
- `neural`: 원 후보 + NoID/MI4 Top50 + Ordering 특징.
- `order`: 원 후보 + Ordering 이웃 Top50 + Ordering 특징.
- `union`: 원 후보 + 두 검색 경로 + Ordering 특징.

먼저 같은 seed0 XGB/CatBoost와 동일 full-blend 조건으로 탐색하고, full Recall가 가장 높은 신규 구성 하나를 고정한다. 동점은 후보 행 수가 작은 것, 그 다음 neural/order/union 순서다. 기준과 선택 후보만 seed1/2를 추가해 bag3로 확인한다. 일반 추천 경로의 비사용 대조와 전체 Ordering 교란 대조도 seed0로 보고한다. 교란은 후보·특징·출처 비트까지 모두 재생성하며 실제 순서 후보를 재사용하지 않는다. 이 제거 실험은 설명용이며 확인 결과를 보고 새 후보를 고르는 데 쓰지 않는다.

출처 특징과 후보 확대를 함께 바꾼 package 비교임을 밝힌다. 후보 상한 증가와 재랭킹 적중 증가를 따로 기록하며, 같은 후보에서 source flag만으로 생긴 효과를 후보 확대만의 효과라고 부르지 않는다.

### 검증

개발 outer는 기존 s0(seed0 random20%)를 사용한다. 각 실행은 outer 관측만 담은 독립 train.csv·필터링된 리뷰와 원본 public metadata를 입력으로 받아 기존 배포형 학습을 재사용한다. 그 관측 안의 split0/1/2가 주력 재랭커 훈련 world이고, legacy aug123은 split0/1/2/3, aug12_rt는 split0/1/2를 사용한다. 각 base 모델·리뷰/빈도 집계는 자기 world의 관측으로만 학습한다. 외부 outer 정답은 별도 evaluator만 읽는다. 따라서 기존 g1/2/3 캐시를 복원해 끼워 넣지 않으며 개발 기준점도 같은 새 실행에서 재학습한다.

확인용 random20% outer seed2026111701을 결과 확인 전에 고정한다. 그 outer 관측만으로 동일한 내부 모델과 특징을 재생성하고, dev에서 고정한 후보 구성을 한 번 확인한다. 다른 split에서 학습한 모델이나 전체 train 집계가 확인 정답을 보지 않도록 한다. 새 split은 같은 데이터의 재분할이지 새로운 독립 데이터셋은 아니다.

일반 추천의 비사용 경로에서는 Ordering 후보·특징·출처를 모두 제거한다. 동일 모델 학습 seed0/1/2를 대응 비교하고 capped micro Recall@20, per-user hits, 신규 후보가 최종 Top20에 들어간 수/적중 수, 이력 길이·상품 빈도별 손익을 기록한다. oracle20=Σ min(|C_u∩GT_u|,20)/Σ min(|GT_u|,20)이다.

주력 혼합과 최종 rank411은 따로 평가한다. 기존 9298 hits를 전체 rank411 기준점으로 대용하지 않는다. 같은 outer에서 legacy까지 out-of-sample 예측을 만들어 비교한다. 루트 metadata의 full/outer 공유를 새 확인 world에 그대로 이식하지 않는다.

제안 승격 기준: dev 전체 최종 모델 ΔRecall≥0.0005, 새 확인 outer ΔRecall>0, 대응 seed 최저 hits 차이≥−10, 순서 연속128명 블록 paired bootstrap의 확인 ΔRecall 95% 하한>0. 기존 E0 게이트는 변경하지 않는다. 이득이 없으면 not_promoted로 기록한다. 조건부 구간은 데이터 재사용·모델 선택 편향 전부를 제거하지 않는다.

최종 비교용 CSV는 정상 실험 완료 후 별도 생성한다. 성능 미달이라도 후보 CSV와 검증 결과는 제공하되 기존 0.07931 파일을 교체하지 않는다. 입력 무결성 실패 시에는 export를 중단한다. Public 점수는 제출 전에는 unknown이다.

### 실행·저장 계약

실험 루트 `runs/cf_candidate_upgrade/`, launcher `scripts/cf_candidate_run.sh`, worker `src/gpu/candidate_upgrade.py`를 신규 작성한다. 기존 파이프라인의 기본 실행 결과와 경로는 유지한다. 고정 소스 snapshot/hash와 raw/observed/candidate identity를 manifest에 기록한다.

실험 데이터는 별도 world 입력과 경로를 사용하며 기존 runs를 덮어쓰지 않는다. 단일 세계에서 후보·특징을 모두 만든 뒤 필요한 배열만 보존하는 방식으로 메모리를 제한한다. 영구 디스크 여유가 9.6GiB이고 /dev/shm 약44GiB이므로 대형 재생성 가능 후보 특징은 전용 scratch에 두고 로그·설정·모델·선택 결과·CSV는 영구 저장한다. 남은 공간을 검사하고 부족하면 명시적으로 중단하며 다른 사용자 파일을 지우지 않는다.

새 대형 모델이나 의존성을 설치하지 않는다. checkpoint는 현재+직전만 유지하고, 완료한 모델의 optimizer checkpoint는 이 실행이 생성한 것만 정리할 수 있다. 원본 제출과 기존 모델은 보존한다. scratch는 재부팅 시 사라지며 manifest에 근거해 이 실행의 중간 자료만 재구성한다.

실제 장시간 command는 detached tmux 한 세션 안에서만 실행한다. absolute cwd/Python, 단일 실행 lock, append 로그, 원자적 status.json, 단계 완료 영수증, epoch checkpoint/RNG 상태를 사용한다. resume은 같은 protocol/source에만 허용한다. tmux remain-on-exit를 켜고 프로세스 exit code를 보존한다. 터미널 연결 종료와 서버 재부팅은 구분하며 재부팅 후 자동 실행을 약속하지 않는다.

### 구현 경계

- `src/rerank.py`: 기존 candidate_frame에 명시적인 per-user proposal 입력을 추가하고 seen-safe 합집합을 계산. 기존 호출자 9곳의 사용법을 LSP로 확인했으며 기존 기본 후보 경로의 의미는 유지한다.
- `src/gpu/candidate_upgrade.py`: world별 준비/후보 생성/전체 특징/학습/paired 비교/최종 export를 조정한다. 기존 CF·feature·GBDT 구현을 재사용하고, 새로운 일반 추천 프레임워크를 중복 구현하지 않는다.
- `src/gpu/worlds.py`, `src/gpu/ordering.py`, `src/gpu/pipeline.py`, `src/gpu/stack.py`, `src/gpu/train_frozen.py`: 새 world·출력 경로·후보 identity·checkpoint를 explicit 계약으로 전달하는 데 필요한 변경만 한다. 원래 lock와 기존 runs는 수정하지 않는다.
- `tests/test_candidate_upgrade.py`: 후보 합집합/seen/empty/shape, 숨긴 행 불변성, score identity, checkpoint/중복 실행/export 실패 경계만 검증한다.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | AT-04 | authorization: 외부 다운로드·API 호출 없음 |
| A2 | AT-02 | AT-03 | persistence: 최종 저장은 AT-05에서 검사 |
| A3 | AT-03 | AT-02 | authorization: 관측 world 경계만 사용 |
| A4 | AT-04 | AT-05 | — |
| A5 | AT-06 | AT-05 | — |
| A6 | AT-05 | AT-06 | — |

### AT-01 — 기존 방식과 근거
- Requirement: A1
- Preconditions / data: R1/R5 원본과 고정 recipe.
- Actions: protocol의 모델 종류·데이터·feature schema를 기록하고 s0 candidate coverage를 재사용 가능한 명령으로 출력한다.
- Expected outcome: Qwen/LLM/새 인코더/외부 데이터 없음. R5 Top50의 신규 후보843253, 추가 정답1643, oracle0.23960962를 기존 자료에 대한 관측으로 표시하며 새 모델 점수로 표시하지 않는다.
- Verification: protocol과 원본 coverage 산술 대조. 기존 모델 재학습을 관측 확인 용도로 실행하지 않는다.
- Owners: implementer main; executor main
- Evidence required: protocol.json, coverage.json, 출처.

### AT-02 — 후보 합집합의 실제 동작
- Requirement: A2, A3
- Preconditions / data: 작은 사용자·상품 fixture에 기존 후보, 두 신경 expert와 순서 이웃의 중복/seen/빈 후보를 섞고 명확한 점수 순서를 준다.
- Actions: proposal 합집합을 만들고 각 후보 특징을 계산한다. 잘못된 ID와 mismatched row identity도 전달한다.
- Expected outcome: C0 보존, 유효 unseen unique 후보만 포함, 신규 후보도 계산된 유한 특징. invalid ID와 다른 identity 배열은 오류. 출처 비트가 후보 실제 포함과 일치한다.
- Verification: python -m pytest -q tests/test_candidate_upgrade.py
- Owners: implementer main; executor main
- Evidence required: consumer-visible 후보·특징/거부 결과.

### AT-03 — 확인 world 누수 차단
- Requirement: A2, A3
- Preconditions / data: fixed observed rows와 별도 heldout interaction/review를 가진 fixture 및 실제 확인 outer manifest.
- Actions: heldout 내용·위치를 바꿔 관측 기반 후보·집계·리뷰·순서 특징을 비교하고 학습 artifact의 관측 key hash를 확인한다.
- Expected outcome: 관측 산출물 불변, label은 감독/평가 경계에만 결합, 자기 seen 추천0개. outer truth를 학습한 다른 world 모델 사용0개. 원본 production lock 불일치는 쓰기 전 거부.
- Verification: tests/test_candidate_upgrade.py와 실제 world provenance.
- Owners: implementer main; executor main
- Evidence required: world manifest, 불변성 결과, 학습 입력 identity.

### AT-04 — 후보 상한과 실제 최종 성능 분리
- Requirement: A1, A4
- Preconditions / data: 같은 world/seed의 기준과 확장 후보, 고정된 비중/보정, full blend의 out-of-sample legacy 예측.
- Actions: oracle/main/full 지표와 per-user hits를 구해 2×2 비교하고 dev·확인 게이트를 적용한다.
- Expected outcome: 동일 분모의 paired 비교, 전체 정답 capped 분모 유지, candidate coverage를 Recall로 대용하지 않음. 명시한 모든 승격 조건이 참일 때만 promote=true. 미달도 완료 결과로 기록.
- Verification: comparison.json 및 evaluator의 per-user hits 합계, source identity.
- Owners: implementer main; executor main
- Evidence required: main/full/ablation 비교, 확인 구간, promote 이유.

### AT-05 — 새 CSV와 기존 파일 보존
- Requirement: A4, A5, A6
- Preconditions / data: 정상 완성 모델, 원본 submission SHA256 440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5, 별도 run.
- Actions: 별도 후보 CSV를 생성하고 python -m src.validate_submission runs/cf_candidate_upgrade/submission.csv를 실행한다. 누락 입력 fixture의 export 거부도 검사한다.
- Expected outcome: 36043 users, 각20 unique unseen valid items, errors=0, 원본 제출 변화0. 성능 미달이면 not_promoted 표시. 무결성 실패는 CSV 생성 거부. Kaggle 업로드0건.
- Verification: 실제 validator와 export guard 결과, 원본 보존 영수증.
- Owners: implementer main; executor main
- Evidence required: submission.csv, export.json, validator, 원본 hash.

### AT-06 — 연결과 무관한 실험
- Requirement: A5, A6
- Preconditions / data: 실제 worker/launcher, 고정 protocol, 독립 tmux session.
- Actions: detached 시작 후 실제 worker PID와 로그를 확인한다. 중복 시작은 거부하고, 짧은 실제 학습의 epoch checkpoint에서 resume한다.
- Expected outcome: attached=0 상태에서 실제 진행, completed stage 중복 학습0개, protocol 변경 resume 거부. 종료 code·완료/오류 상태 보존, 원본 제출 유지.
- Verification: tmux list-panes, 실제 process/log/status/checkpoint 및 마지막 CSV validator.
- Owners: implementer main; executor main
- Evidence required: session/PID/log, resume 위치, 최종 receipt.

### Execution record
Candidate: cf-candidate-v4-20261117

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | protocol.json records only existing static encoders/CF/Attention/GBDT and no downloads; preliminary_coverage.json distinguishes original candidate oracle from trained Recall. | — |
| AT-02 | PASS | Candidate fixtures passed, changed candidate identity rejected. Complete isolated feature smoke on actual dev observations: 23889 rows for 64 users, joint20+Gram7+cross13+launch8=48 columns all aligned/finite. Actual GPU expert resume and 110-column reranker smoke remain valid; feature_smoke.json and smoke.json retained. | — |
| AT-03 | PASS | Prior hidden-review invariance/seen and changed-identity tests passed. Actual dev/confirm/final partitions and review key sets rechecked: heldout intersection0; 216 model receipts and15 frame receipts match reconstructed private worlds. Actual dev/confirm bag3 outputs have no observed recommendations. final_verification.json records evidence. | — |
| AT-04 | PASS | order selected from four frozen dev seed0 arms. Bag3 full dev8979→9127 and confirm8734→8892 on denominator123263; all six paired seed deltas positive and block128 CI[0.0007863696790197553,0.0017871039480000532]. Four frozen gates true. CSV-derived bag hit vectors and every main/full seed/bag vector sum match results. none/observed/shuffled ablations and separate oracle/main/full metrics retained; Public unknown. | — |
| AT-05 | PASS | Actual python -m src.validate_submission runs/cf_candidate_upgrade/submission.csv returned OK. Exact36043-user cohort and20 unique valid unseen items each. CSV SHA86ea667cfe6bb35e5c03fa9c9631f8be109641cec3d8f9f6d752325af301ac62; original SHA440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5 unchanged. Actual run with missing raw-input fixture rejected before export and created no CSV. export.json/final_verification.json; uploaded=false. | — |
| AT-06 | PASS | Actual tmux attached0 execution/resume observed; final pane dead1 exit0 and status completed. Duplicate launch exit2, actual source-change resume refusal, GPU epoch checkpoint/RNG resume, and completion artifact reuse verified earlier. Frozen snapshot workspace preserved unrelated edits. Models/results/finished receipts retained; final CSV validator OK. run.log, execution_workspace.json, final_verification.json. | — |

## Tasks
### Phase 1: 입력과 후보 통합
- [x] T1 새 실행 경로·world manifest·coverage 명령을 구현한다.
  - files: `src/gpu/candidate_upgrade.py`, `src/gpu/worlds.py`, `src/gpu/ordering.py`, `runs/cf_candidate_upgrade/protocol.json`
  - refs: R1, R2, R4, R5
  - scenarios: AT-01, AT-03
  - check: AT-01 산술과 AT-03 관측 경계.
  - evidence: Private dev data.json/worlds.lock.json created: 492171 outer observed, 394462 inner observed; worker-init isolated-source regression passed; protocol.json freezes raw/static/source hashes and preliminary coverage.
- [x] T2 NoID·MI4 proposal 합집합과 전체 특징 정합성을 연결한다.
  - files: `src/rerank.py`, `src/gpu/candidate_upgrade.py`, `src/gpu/pipeline.py`, `tests/test_candidate_upgrade.py`
  - refs: R3, R4, R5
  - scenarios: AT-02, AT-03
  - check: python -m pytest -q tests/test_candidate_upgrade.py
  - evidence: 40 targeted tests passed; proposal union preserves C0, rejects invalid/seen IDs, computes new-pair features; 800-row 110-feature real XGB/CatBoost/legacy smoke passed.

### Phase 2: 재학습과 분리 실행
- [x] T3 기존 추천기·재랭커의 새 world/후보 학습과 체크포인트를 연결하고 tmux launcher를 구현한다.
  - files: `src/gpu/candidate_upgrade.py`, `src/gpu/train_frozen.py`, `src/gpu/stack.py`, `scripts/cf_candidate_run.sh`, `tests/test_candidate_upgrade.py`
  - refs: R3, R4
  - scenarios: AT-03, AT-06
  - check: AT-06 실제 tmux smoke·resume와 AT-03 provenance.
  - evidence: GB10 NoID and MI4 both resumed epoch1 checkpoint into epoch2; detached tmux attached=0 and live training epoch3 observed; duplicate launcher refused with exit2; 2 new integrity/cleanup tests and isolated worker-init regression passed.
- [x] T4 동결된 후보 레시피의 dev/새 확인 실험과 full-blend 비교를 실행한다.
  - files: `src/gpu/candidate_upgrade.py`, `runs/cf_candidate_upgrade/comparison.json`
  - refs: R1, R2, R3, R4
  - scenarios: AT-04
  - check: AT-04 실제 full/main 평가와 승격 판단.
  - evidence: Detached tmux completed exit0; order selected. Same-world bag3 full hits dev 8979→9127 (+148), confirm 8734→8892 (+158), capped denominator123263. Paired seed deltas [154,148,162]/[145,130,160]; fixed bootstrap CI [0.0007863696790197553,0.0017871039480000532]; all frozen gates true. Saved per-user hit sums match every main/full seed and bag score. selection.json/comparison.json and observed/none/shuffled evaluations retained.

### Phase 3: 제출 파일
- [x] T5 최종 모델을 학습해 별도 submission을 만들고 실험·실행 방법을 기록한다.
  - files: `src/gpu/candidate_upgrade.py`, `runs/cf_candidate_upgrade/submission.csv`, `runs/cf_candidate_upgrade/export.json`, `docs/GPU_RUNBOOK.md`, `docs/GPU_VERIFICATION.md`
  - refs: R1, R2, R4
  - scenarios: AT-05, AT-06
  - check: python -m src.validate_submission runs/cf_candidate_upgrade/submission.csv; 원본 보존과 tmux 최종 상태.
  - evidence: Full-data order bag3 trained and exported; actual validator OK, exact36043-user cohort, no seen/duplicate/invalid items, original SHA preserved. Missing-input export rejection passed. final_verification.json/export.json retained; GPU_RUNBOOK.md and GPU_VERIFICATION.md updated with raw comparisons, limitations and exact CSV path. No upload, commit or baseline overwrite.

## Verification
설계 당시에는 s0의 user/item/label을 실제 split truth와 대조한 뒤 Top16/32/50/100 후보 통합의 coverage를 계산했다. 이 측정은 최종 모델 개선이 아니라 후보 상한이다. candidate_frame의 참조9곳을 LSP로 확인했다. GPU는 GB10이며 기존 torch/XGB/CatBoost와 tmux를 재사용했다.

구현 후: 관련 단위 검사 한 번, 실제 tmux GPU smoke/epoch resume, 고정 dev/outer 비교, 실제 submission validator. 실패는 수정 후 해당 검사만 다시 수행한다. 기존 user-reported Public 점수를 재제출로 확인하지 않는다.

2026-11-18 완료 검증: detached tmux exit0, 고정 `order` 선택 및 승격 조건 전부 통과. 실제 CSV validator `OK`, 정확한36043명 cohort, 기존 제출 SHA256 보존. dev/confirm bag3 CSV를 실제 정답으로 평가해 저장 hit 벡터와 대조했다. 3개 case의 관측/리뷰와 216개 모델·15개 특징 receipt의 world identity가 고정 분할과 일치했다. 누락 raw 입력 임시 run은 export 전에 거부됐고 CSV0개였다. 증거는 `runs/cf_candidate_upgrade/final_verification.json`, `comparison.json`, `export.json`과 `docs/GPU_VERIFICATION.md`다. 새 Public은 미확인이며 독립 심사는 수행하지 않았다.

## Risks and open questions
- 후보 확대가 Top20 이득으로 이어지지 않을 수 있다. 같은 후보에서 재학습하고 출처를 명시해 과거 주입 실험과 구별한다.
- Ordering과 기존 추천기 개선을 모두 허용한다는 사용자 결정이 확정됐다. 일반 추천 기여·순서 의존성을 분리하고, 확인 결과를 본 뒤 탐색 범위를 늘리지 않는다.
- 저장 공간이 작다. 대형 중간 특징만 전용 tmpfs에 두고 checkpoint/결과를 영구 보존한다. 실제 공간 측정으로 stage 시작을 제한한다.
- 일부 기존 g-world 캐시/모델은 소실됐다. 독립 outer 관측 입력에서 배포형 학습을 새로 구성하므로 오래된 receipt를 덮어쓰거나 누락 입력을 가짜 점수로 대체하지 않는다.
- 새 outer도 같은 데이터의 재분할이다. Public 상승과 외부 일반화는 미확인으로 남긴다.

## Plan review
- Round 1 — reviewer: self (openai-codex/gpt-6-astra) — mode: self — digest: b7460d52eb8f — verdict: REVISE
  - F1 [B2] 최종 새 모델에서 Ordering을 유지할지 제외할지 명시해야 실행 경로가 결정된다 — status: fixed (사용자가 큰 모델만 제외하고 Ordering 등 허용 기법을 모두 활용하도록 명시; D4와 네 후보 arm 반영)
Draft check errors=0, warnings=0. Qwen 제외·기존 모델 재학습·tmux·원본 제출 보존·미측정 성능 구분을 자체 검토했다. 독립 검토는 하지 않았다.
- Round 2 — reviewer: self (openai-codex/gpt-6-astra) — mode: self — digest: 81bc61d12f50 — verdict: PASS
  - Ordering 정책과 누수 경계, 후보 생성부터 full blend까지의 학습 일치, 기존 파일 보존을 재검토했다. legacy 학습의 s0 포함을 소스에 맞게 바로잡았다. 독립 검토는 수행하지 않았다. 실행 승인은 D2·D4의 사용자 지시를 따른다.

## Changes
Qwen 설계를 폐기하고 사용자가 원하는 기존 추천 모델 개선으로 전환했다. 설계의 핵심 근거로 현재 서버 후보 배열에서 직접 측정한 검색 상한을 추가했다. tmux 실험·별도 CSV·기존 제출본 보존 요청은 유지한다.
- 사용자 정책 확정에 따라 Ordering 이웃 후보와 neural/order/union 비교를 추가했다. 대형 모델 없이 실행하며, outer 관측을 독립 입력으로 삼아 기존 배포형 학습을 재사용하도록 검증 경계를 구체화했다.
- 구현은 worker 조정과 모델/특징 생성을 `src/gpu/candidate_upgrade.py`, `src/gpu/candidate_models.py`, `src/gpu/candidate_frames.py`로 나눈다. 기존 학습 함수의 전역 상태 변경 대신 별도 source snapshot·관측 입력 workspace를 사용한다. T1~T5의 쓰기 범위에 이 두 보조 모듈을 포함한다.
- 저장 공간 제약 때문에 새 base Attention 체크포인트는 고정 `item_feat`·`item_tokens`를 중복 저장하지 않고 해시로 참조한다. `src/train.py`의 loader는 해당 버퍼를 현재 고정 입력에서 복원하고 해시·나머지 state의 strict 일치를 검사한다. 기존 체크포인트 형식은 그대로 읽는다. T3에 이 파일과 로드 동등성 검사를 포함한다.
- 각 outer 완료 뒤 모델·CSV·per-user hits·입출력 해시와 world receipt는 영구 보존한다. 디스크가 9.5GiB뿐이므로 재생성 가능한 대형 후보 열과 raw 확률 배열은 완료 영수증에 해시·삭제 목록을 남긴 뒤 이 실행이 생성한 파일만 정리한다. 전체 launcher 재개는 완료 outer를 건너뛰며, 진행 중 outer의 checkpoint와 배열은 유지한다.
- 첫 tmux 기동은 학습 전 `worker-init`에서 실패했다. 독립 workspace에서 `context_export.verify`를 가져올 때 무관한 과거 `runs.auto_submit` 모듈까지 import한 것이 원인이다. `src/context_export.py`의 해당 의존성을 실제 legacy export 함수 내부로 옮기고, source만 복사한 workspace의 실제 초기화 회귀 검사를 T1에 추가했다. tmux 서버가 launcher lock FD를 상속한 문제도 해당 FD를 닫고 실행하도록 고쳤다. 실패 실행은 별도 경로로 보존하고 새 frozen protocol로 다시 시작한다.
- 두 번째 실행은 dev s0의 base 10개·NoID·MI4·RT 3개 학습 후 `boost_split.review_agg`의 부모 디렉터리 누락으로 중단됐다. T4 범위에 해당 저장 함수의 디렉터리 생성·원자적 저장과 회귀 검사를 추가한다. 실패 실행은 별도 보존하고 새 source protocol로 분기한다. 변경되지 않은 학습 코드·입력·레시피와 완료 모델 해시를 검증한 모델만 새 실행에 재사용하며, 이전 protocol 해시를 바꾸어 재개하지 않는다.
- 세 번째 실행은 후보 13,394,511행과 rich·temporal 특징을 만든 뒤 preference 특징에 필요한 기존 `item_clip.npy`가 isolated 입력 목록에 없어 중단됐다. “열거한 고정 입력만으로 전체 특징 경로가 닫힌다”는 가정을 `context_cache`, rich·temporal·gram·cross·launch의 실제 의존성과 대조했고 CLIP 누락을 확인했다. 기존 CLIP 파일을 고정 입력 manifest에 추가한다. 재실행 전에 실제 관측 데이터와 작은 후보 묶음으로 전체 48개 부가 특징을 독립 workspace에서 생성한다. 입력 manifest가 바뀌므로 새 protocol을 만들고, identity가 그대로인 base·RT 13개만 재사용한다. NoID·MI4는 새 입력 manifest로 다시 학습한다.
- 네 번째 실행은 dev의 다섯 world와 기준 모델 학습을 마친 뒤 evaluator의 `evaluation/dev.csv` 누락으로 중단됐다. 이전 실행을 재사용할 때 관측 입력만 옮기고 root의 평가 입력을 빠뜨린 것이 원인이다. 보존된 실행과 현재 실행의 raw hash·outer seed·관측 manifest는 동일하다. 고정 seed로 재구성한 관측/정답의 전체 CSV hash를 각각 현재 관측/보존 정답과 대조한 뒤 누락된 정답만 복원한다. frozen 소스·protocol·학습 산출물을 바꾸거나 학습을 처음부터 다시 하지 않는다. 실제 완료 예측을 evaluator로 검증하고 동일 tmux 명령으로 재개한다.
- 복원 전 source 검사가 별도로 추가된 `src/new_baselines/*.py` 5개 때문에 정상 거부됐다. 기존 protocol에 포함된 소스의 변경은 없다. 사용자 작업은 수정하지 않으며 `runs/cf_candidate_upgrade/execution/`에 기존 frozen snapshot과 동일 해시의 launcher를 두고 원래 입력·출력 경로만 연결한다. 해당 workspace에서 기존 source 검사를 그대로 통과시켜 재개한다. protocol 해시 목록에서 새 파일을 임의 제외하거나 현재 작업 트리를 되돌리지 않는다.
- 다른 세션이 T4/T5를 “cf-candidate-upgrade는 다른 세션 소유이며 실행 소유자가 확인 후 재개”로 차단했다. 이 세션은 사용자 D2/D4 승인으로 해당 tmux 실행과 완료 watcher `bg_6`를 시작한 원래 실행 소유자다. 이번 자동 종료 알림을 받아 실패 상태와 원인을 확인했으므로 인수 없이 원래 실행을 재개한다. 다른 세션의 새 기준선 코드·실행은 변경하지 않는다. 고정 split 재구성 검사에서 관측492171행·정답123771행의 CSV hash가 각각 현재 관측/보존 정답과 정확히 일치하고 교집합0임을 확인했다.
