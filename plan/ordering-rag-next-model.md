---
title: Ordering-aware hybrid recommendation with Qwen3-14B LoRA and history RAG
slug: ordering-rag-next-model
status: abandoned
created: 2026-11-17
tier: base
review: pending
---

# 다음 모델 설계: Ordering 후보 확장 + Qwen3-14B 개인 이력 재랭킹

## Request
> 현재 점수와 Ordering Effext(LMS 공지 내용으로써 데이터 정렬?에 따라 점수에 영향을 미침)을 바탕으로 다음 모델 설계해줘.

> 추가 요청: 설계 끝나면 실험 및 submission까지 뽑아줘. 실험은 tmux로 이 로컬이 끊겨도 돌아가도록 해줘

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | 현재 제출본은 ordering_rank411이고 Public 0.07931은 사용자 보고값이다. 재제출로 확인하지 않는다. | README.md, handoff/LIVE_STATUS.json, 이전 사용자 보고를 보존한 baseline.json |
| D2 | 사용자가 기억하도록 선택한 모델은 Qwen/Qwen3-14B + LoRA + RAG이다. RAG에는 해당 사용자의 관측 구매·평점·리뷰를 제공한다. | 프로젝트 메모리 |
| D3 | 설계 이후 구현·실험·제출용 CSV 생성까지 진행하며, 장시간 실험은 분리된 tmux 세션에서 실행한다. | 현재 사용자의 추가 요청 |
| D4 | 기존 0.07931 제출본은 보존하고 새 CSV를 별도 저장한다. Kaggle 업로드·최종 선택 변경은 하지 않는다. | 요청은 submission 생성까지이며 업로드 지시는 없음 |

아래 수치 중 기존 결과는 **관측 기록**, 하이퍼파라미터·새 모델의 이점은 **제안/가설**이다. 새 모델 성능은 아직 NOT_RUN이다. 사용자가 설계 후 실행까지 요청했으며, 이 문서는 그 실행의 단일 계획이다. 형식 검사·자체 검토와 자원 배치 결정을 마친 뒤 run으로 전환한다.

## Goal
검증된 일반 추천기를 보존하면서 파일 순서의 후보 검색 효과와 Qwen의 개인별 의미 판단 효과를 분리해 측정하고, 연결 종료와 무관하게 실험을 완료해 별도 제출 CSV와 채택 여부를 남긴다.

## Acceptance criteria
- [ ] A1 기존 Public·주력 혼합 CV·최종 앙상블 CV를 구분한 비교표와 원본 경로를 남긴다. 현재 숫자를 새 모델 성능으로 재사용하지 않는다.
- [ ] A2 world의 관측 행만으로 순서 인덱스·RAG·집계 특징을 만든다. 숨긴 행 수정이 입력·예측을 바꾸지 않는 검사를 통과한다.
- [ ] A3 기존 후보를 보존한 채 Ordering 신규 후보를 사용자당 최대 32개 추가하고, 확장 후보에서 재학습한다. 후보 oracle과 실제 Top20 적중을 각각 출력한다.
- [ ] A4 고정 Qwen3-14B의 LoRA 및 점수 헤드가 개인 이력을 받아 후보별 유한한 실수 점수를 내며, 본체 가중치와 후보 입력 순서는 결과에 부당한 영향을 주지 않는다.
- [ ] A5 같은 분할의 전체 rank411과 새 최종 모델을 비교하고, Ordering·LoRA·RAG 제거 실험을 분리한다. 미채택도 정상 실험 결과로 기록한다.
- [ ] A6 기존 제출본을 보존하면서 완성된 새 모델의 별도 36,043명 × 서로 다른 미관측 상품 20개 CSV를 생성·검증한다. 성능 미달은 not_promoted로 표시하되 비교용 CSV와 구분하고, 입력 무결성 실패 때는 CSV를 만들지 않는다. 업로드는 하지 않는다.
- [ ] A7 실험·최종 학습·추론이 detached tmux에서 진행되고, 재접속 없이 로그·상태·체크포인트·완료/실패 영수증을 남긴다. 중복 실행은 거부하고 명시적 resume은 완성 단계와 저장 checkpoint를 재사용한다.

## Won't
- Kaggle 업로드·최종 선택 변경, 커밋, 유료 원격 자원 사용, 다른 사용자의 파일 삭제.
- 외부 Amazon interaction·원본 리뷰·그 데이터에 특화된 추천 체크포인트 사용.
- Qwen3.5/3.6/VL 또는 Qwen3-Embedding-8B로 모델을 임의 변경.
- Qwen으로 상품 ID 20개를 자유 생성하거나, 이유/CoT를 정답처럼 생성해 학습.
- 사용자 ID의 대소, 원본 JSONL의 숨긴 행 간격, 검증 정답을 순서 신호로 사용.
- 기존 scratch·깨진 symlink·제출본 삭제, 기존 승격 기준 완화, 실패 실험의 조용한 교체.
- Public 0.08 이상 또는 특정 순위 달성을 보장하는 주장. 새 random split을 새로운 독립 데이터셋이라고 부르는 주장.

## References
| Topic | Source | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| R1 점수·채택 | runs/gpu_ladder/pipeline/selection.json; runs/gpu_ladder/stack/ordering/validation/compare_control.json; compare_ordering_shuffled.json; runs/gpu_ladder/hillclimb_07931/confirmation/comparison.json | 현재 서버 원본 JSON | 서버 실행 기록 | T1, T5 |
| R2 공지·평가지표 | handoff/sources/ORDERING_NOTICE_USER.md; handoff/sources/COMPETITION_OVERVIEW_20261117.txt; handoff/README.md | 저장된 공지 요약·공식 Overview | 이번 대회 | T1, T2, T5, T6 |
| R3 기존 구현·실패 | src/gpu/ordering.py; handoff/EXPERIMENTS_RECENT.md; docs/GPU_RUNBOOK.md | 현재 소스·장부 | ordering 106특징 | T1, T2, T3, T5 |
| R4 Qwen 모델 | https://huggingface.co/Qwen/Qwen3-14B/blob/40c069824f4251a91eefaf281ebe4c544efd3e18/README.md ; 같은 revision의 config.json | revision 40c069824f4251a91eefaf281ebe4c544efd3e18 | transformers 5.23.0 설치 관측 | T4 |
| R5 LoRA | https://huggingface.co/docs/peft/main/en/package_reference/lora | main 문서, 설치 버전 아님 | peft·accelerate 미설치 관측 | T4 |
| R6 실행 제약 | handoff/ACCESS_LIMITS.json; requirements-gpu.txt; 이번 importlib.metadata 조회 | 저장된 캐시 상태와 로컬 설치 정보 | torch 2.14.1+cu130; numpy 2.3.5; XGBoost 3.4.1; CatBoost 1.2.10 | T1, T4, T6 |

LMS 게시 원문·URL·게시일은 확보되지 않았다. R2의 공지 자료는 사용자가 전달한 내용의 요약이며 직접 LMS를 확인한 증거가 아니다. 공식 모델 문서와 PEFT 문서를 직접 확인했다. PEFT main 문서와 실제 설치 버전의 호환성은 아직 검증하지 않았다. 필요한 PEFT/accelerate만 프로젝트 전용 경로에 설치하고 정확한 버전을 protocol에 고정하며, 기존 torch/transformers와 전역 설정은 변경하지 않는다.

## Contracts

### 1. 현재 점수에서 얻은 근거

Public 기준은 0.07931이다. 아래는 모두 같은 s0 분모 123,263의 **주력 XGB/CatBoost 혼합**이며 최종 4:1:1 앙상블 점수가 아니다.

| 구성 | 적중 | Recall@20 | 해석 |
| --- | ---: | ---: | --- |
| 순서 미사용 control | 8,993 | 0.07295782 | 동일 서버 비교 기준 |
| 순서 교란 | 8,987 | 0.07290915 | 5개 열 추가 자체의 대조군 |
| 실제 순서 | 9,298 | 0.07543221 | control 대비 +305, 교란 대비 +311 |
| NoID·MI4 5-seed E1 | 9,018 | 0.07316064 | control 대비 +25지만 고정 게이트 실패 |
| 추가 pairwise 혼합 | 9,316 | 0.07557824 | 실제 순서 대비 +18; seed 최저 −28로 미채택 |

실제 순서의 control 대비 차이는 Recall +0.00247438, 상대 +3.39%다. 이는 동일 조건 로컬 비교이며 Public 증가량이 아니다. 과거 Mac #41 Public 0.07821 → 현재 0.07931에는 입력 재구성 등 다른 차이도 있으므로 전부 Ordering 효과라고 해석하지 않는다. 최종 rank411 전체의 누수 없는 CV는 NOT_RUN이다.

[추론] 현재 증거는 목적함수·seed 수만 늘리기보다 **새로운 유효 신호**를 보태는 방향을 지지한다. 다만 과거 CG/텍스트/이미지 후보 확장은 coverage 증가에 비해 최종 이득이 작았으므로, Ordering 후보 확장도 성공을 전제하지 않는다.

### 2. Ordering Effect의 정확한 의미

공지의 Ordering Artifact는 train_reviews.jsonl에서 **가까이 등장하는 사용자들이 같은 상품을 소비하는 경향**이다. 구매 시간순이라는 뜻이 아니고, 임의로 CSV를 정렬하면 성능이 오른다는 뜻도 아니다. 원본 리뷰 파일을 정렬·재저장하지 않는다.

Recall@20은 추천한 20개 상품의 집합이 같으면 그 20개 안의 순서를 바꿔도 같다. 이번 설계는 20개에 들어올 상품의 선택을 바꾸는 것이다. LLM 프롬프트에 후보를 나열할 때 생기는 위치 편향과도 별개의 문제다.

이용은 이번 대회에 한해 허용됐다는 전달 공지를 따른다. 일반 추천의 보편적 신호로 주장하지 않고, 활용 방법·효과·한계를 보고서에 분리한다. 사용 자체의 별도 가산점·감점은 없다는 것이 요약의 내용이다.

### 3. 선택한 구조와 대안

선택: **기존 CF/content 후보 + Ordering 후보 → 기존 계열 GBDT/legacy 결합 → 상위 40개만 개인 RAG-Qwen 재랭킹 → Top20**.

| 역할 | 설계 | 이유 |
| --- | --- | --- |
| 일반 추천 경로 | 기존 EASE·Attention·텍스트·리뷰·Content-Gram 등의 후보/점수 유지 | 검증된 일반 추천 신호 보존 |
| 대회 전용 경로 | Ordering 인덱스로 신규 상품 최대 32개 검색, 기존 5개 순서 특징 유지 | 현재는 후보 안에서만 활용하는 신호를 후보 검색에도 사용 |
| 1차 재랭커 | 동일 구조 XGB bag3 + CatBoost 50:50, legacy rank 4:1:1, 기존 보정 | 학습목적·혼합비 동시 변경을 피함 |
| 의미 재랭커 | Qwen3-14B + LoRA + 작은 binary score head, 관측 개인 이력 RAG | 상품 ID 생성 대신 적합도 점수만 출력 |
| 최종 결합 | 상위 40개 안에서 기존 최종 점수 순위와 Qwen 순위의 작은 비중 결합 | 기존 모델을 기본값으로 유지하고 효과를 분리 |

대안 1: Qwen 단독으로 모든 상품을 직접 추천. 기각: 상품 ID는 자연어 의미가 없고, 미관측/중복 제약·전 상품 검색·비용까지 LLM이 떠안는다.
대안 2: Ordering-only graph/KNN으로 주력 교체. 기각: 공지의 일반 추천 모델링 목적과 일반화 설명이 약해지며, 강한 기존 CF/content 점수를 버린다.
대안 3: 선택한 하이브리드. 대회 특수 신호와 개인 의미 신호를 서로 독립적으로 끌 수 있는 작은 경계를 선택한다. 새 범용 프레임워크나 외부 벡터 DB는 추가하지 않는다.

### 4. Ordering 후보 검색

각 world의 관측 interaction 집합 O로 원본 리뷰를 **먼저 필터링**하고, 남은 리뷰에서 사용자 첫 등장 순위 r(u)를 계산한다. 기존 src/gpu/ordering.py의 make_index/OrderIndex가 이 정의의 소유자다. 자기 자신과 자신의 관측 상품은 제외한다.

초기 검색 점수는 다음 고정식으로 한다. H_v는 v의 관측 상품 집합이다.

s_order(u,i) = Σ_v 1[i ∈ H_v] / ((1 + |r(u)-r(v)|) × sqrt(|H_v|)), where v != u and 1 <= |r(u)-r(v)| <= 128.

거리 가중과 이력 길이 보정은 **새 가설**이다. 사용자별 s_order 상위 상품 중 기존 후보 C0에도 없고 H_u에도 없는 상품을 최대 32개 추가한다. 동점은 item_id 오름차순으로 고정한다. 신규가 32개 미만이면 있는 것만 추가하며, 0개이면 C0 그대로다. 원래 후보를 밀어내지 않는다.

후보 합집합 C=C0∪C_order에 모든 기존 특징을 계산하고 **훈련 world도 같은 방식으로 확장해 재학습**한다. 새 상품에 기존 모델을 무조건 적용하거나 마지막 추천 칸에 주입하지 않는다. 기존 점수를 계산할 수 없는 행은 임의 0으로 메우지 않고 오류로 중단한다. 정상적인 통계상 미관측은 명시적 결측 계약과 구별한다.

저장할 진단: 신규 후보 수, 신규 정답 수, 정답 후보 0명 중 구제된 사용자 수, 원 후보/확장 후보/Top40의 oracle20, 실제 최종 적중 차이. oracle20은 Σ min(|C_u∩GT_u|,20) / Σ min(|GT_u|,20)이다. 후보가 정답을 포함한다는 사실을 추천 적중으로 보고하지 않는다.

순서 반경 2/8/32/128의 기존 지지율 4개와 가장 가까운 타 소비자 거리 역수는 유지한다. 관측 순서가 없는 사용자는 순서 후보가 없고 순서 특징은 기존 정의를 따른다. 사용자×전체 상품의 새 dense 행렬 대신 인덱스 주변 사용자들의 sparse 이력을 집계한다.

### 5. Qwen RAG 입력과 출력

모델은 Qwen/Qwen3-14B@40c069824f4251a91eefaf281ebe4c544efd3e18로 고정한다. Qwen3 텍스트 체크포인트이며 이미지 모델·임베딩 전용 모델이 아니다.

RAG 저장소는 해당 world의 **사용자 본인의 관측 interaction과 리뷰**, 제공된 상품 메타데이터뿐이다. 외부 검색, 다른 사용자의 비공개 이력, 숨긴 정답 리뷰는 넣지 않는다. 사용자 이력 자체가 작으므로 외부 검색 서비스 없이 기존 BGE 상품 표현으로 이력 내부 검색을 한다.

후보마다 메타데이터 유사도 상위 개인 이력 6개와, 중복을 제외한 관측 시각 최신 2개를 최대 8개 제공한다. 유사도 동점은 item_id, 최신 동점은 timestamp/item_id로 결정한다. 부족하면 있는 이력만 쓴다. 리뷰 앞부분은 이력당 최대 96 tokenizer tokens, 전체 입력은 1,536 tokens로 제한한다. 후보 정보·질문은 보존하고, 넘으면 낮은 검색순위 이력부터 제거한다.

각 이력의 title/category/관측 rating/timestamp/review, 후보의 title/category/features/price를 제공한다. 후보가 아직 관측되지 않았다는 조건을 유지한다. 실제로 관측하지 않은 선호·성별·체형·구매 이유를 LLM이 만들어 RAG에 넣지 않는다. 본인 ID, 임의 item ID, 파일 순위, 기존 모델 순위, 정답 라벨은 의미 입력에서 제외한다. 내부 join에 쓰는 ID와 프롬프트에 보이는 텍스트를 분리한다. 가격 결측은 문자열 missing으로 명시한다. 리뷰는 구분자로 감싼 데이터이며 그 안의 명령을 시스템 지시로 취급하지 않는다.

출력은 생성 문장이 아니라 마지막 유효 토큰의 hidden state 위 작은 linear head의 logit z(u,i)다. backbone과 LoRA의 추론 경로만 사용하며, 전체 vocabulary LM head나 장문 생성은 실행하지 않는다. enable_thinking=False를 사용하고 CoT는 학습·추론 모두 제외한다. 후보를 한 번에 목록으로 보여주지 않는 pointwise scorer라 후보 목록 위치를 직접 학습하지 않는다. padding 위치가 마지막 유효 토큰 선택을 바꾸지 않도록 검사한다.

초기 설정은 측정된 최적값이 아니라 다음 한 가지 보수적 출발점이다.

| 항목 | 초기 제안 |
| --- | --- |
| 학습 정밀도 | BF16 backbone, LoRA와 score head만 학습; 지원 여부를 실제 smoke에서 확인 |
| LoRA | r=16, alpha=32, dropout=0.05; q_proj/k_proj/v_proj/o_proj; 실제 모듈명이 일치하지 않으면 중단 |
| optimizer | AdamW, learning rate 1e-4, weight decay 0.01 |
| batch | microbatch 1, gradient accumulation 32, gradient checkpointing |
| schedule | 1 epoch, warmup 3%, 이후 cosine decay; 첫 실험에서 epoch 탐색 안 함 |
| 감독 데이터 | 사용자당 최대 2개의 관측 interaction을 별도 샘플로 가림; 양성당 음성 4개 |
| 음성 | 2개는 미관측 균등 표본, 2개는 메타 유사도 기반 어려운 표본; 이미 알려진 양성과 중복 제외 |
| 목적함수 | sampled binary cross entropy with logits; 생성 이유/교사 CoT 없음 |

양성은 **가린 실제 interaction**이지 rating≥4 상품만이 아니다. 평가 대상은 interaction이므로 1점 리뷰도 관측 interaction이면 양성이다. 음성은 진짜 비선호라는 사실이 아니라 미관측 표본이며 false negative 가능성을 기록한다. 검증 정답을 음성 제외 목록으로 읽지 않는다.

각 감독 샘플에서 가린 target의 리뷰·평점·시각은 이력과 검색 인덱스에서 제외한다. target의 공개 상품 속성만 후보 정보로 남긴다. Qwen 학습용 어려운 음성은 메타데이터 검색으로 고르며, 해당 target을 학습한 재랭커의 정답 유리한 순위를 입력하지 않는다. 샘플 비율로 학습한 sigmoid를 실제 구매 확률이라고 해석하지 않는다.

### 6. 최종 결합

S_base는 신규 후보에서 재학습하고 기존 rank411·보정까지 완료한 점수다. 상위 40개 안에서 큰 값이 좋은 percentile R_base, R_qwen을 계산한다.

S_final(u,i) = (1 − alpha) R_base(u,i) + alpha R_qwen(u,i).

alpha 후보는 0, 0.05, 0.10, 0.20으로 제한하며 dev에서만 선택한다. 동점은 alpha가 작은 쪽, 상품 동점은 기존 순위 다음 item_id로 결정한다. alpha=0은 기존 Top20과 완전히 같아야 한다. Top40 밖 상품은 Qwen 단계에서 승격하지 않는다. 따라서 이 단계의 상한은 Top40 oracle이며, LLM이 후보 밖 정답까지 찾는다고 주장하지 않는다.

기존 확률 분포 remap·count 보정을 Qwen 결합 뒤 임의로 다시 수행하지 않는다. 순서 후보가 효과 없으면 이를 제외한 구조와 Qwen의 효과를 별도로 측정하되, 확인 결과를 본 뒤 레시피를 바꿔 동일 확인 집합에 재승격하지 않는다.

### 7. 학습·검증 경계와 비교 실험

s0는 이미 여러 번 선택에 사용됐으므로 개발용이다. 최종 확인은 사용자별 random 20%의 새 outer split 두 개, seed 2026111701/2026111702로 고정한다. 이는 새로운 **분할**이지 새 독립 데이터가 아니다. random holdout으로 미래 시각 예측 성능을 주장하지 않는다.

각 outer 관측 O에서 seed 101/102/103의 inner world를 만든다. 각 inner의 후보·CF/content 모델·동적 metadata·Ordering 인덱스는 그 inner 관측만 사용한다. 재랭커는 inner의 숨긴 라벨과 out-of-sample 특징으로 학습한다. outer 모델은 O만으로 학습해 outer 정답을 한 번 평가한다. 외부 정답이 다른 학습 world에 들어간 s0/s1/s2 캐시를 새 outer에 재사용하지 않는다.

개인 Qwen scorer도 각 outer의 O만으로 mask 학습하며 outer 정답은 학습·RAG·epoch 선택에 들어가지 않는다. dev의 Qwen도 dev 관측만 사용한다. alpha는 dev 결과로 고정한다. 모든 동적 평점/빈도 집계를 각 world의 관측 데이터에서 다시 만들며, 제공 metadata의 외생 속성과 interaction 집계를 구별한다.

**전체 rank411 검증 선행:** 주력뿐 아니라 legacy aug123/aug12_rt도 동일 outer 정답을 사용하지 않은 예측으로 구성한다. 기존 test용 legacy 배열이나 오염 가능성이 있는 다른 split 배열을 끼워 넣지 않는다. 현재의 9,298을 최종 블렌드 기준점으로 대신 쓰지 않는다. 새 누수 차단 프로토콜에서는 기존 방식도 같은 조건으로 다시 학습하며 숫자가 달라질 수 있다.

| 실험 | 비교 목적 | 고정/변경 |
| --- | --- | --- |
| B0 일반 모델 | 대회 특수 신호 없는 기준 | 원 후보, 순서 특징 없음, Qwen 없음 |
| B1 현행 Ordering 구조 | 실제 순서 특징 효과 | B0와 같은 원 후보, 순서 5특징만 추가 |
| B2 Ordering 후보 확장 | 검색 경로의 추가 효과 | B1 + 신규 32개 이내, 전체 후보 재학습 |
| B3 Frozen-Qwen + RAG | 큰 고정 표현 자체의 기여 | B2 + backbone 고정/score head만 학습 |
| B4 LoRA-Qwen + RAG | 선택한 최종 설계 | B3와 동일 데이터, LoRA도 학습 |
| B5 LoRA-Qwen, 개인 RAG 없음 | 개인 이력 기여 | 후보 메타만으로 별도 adapter/head 재학습; 추론 때만 이력을 빼는 실험 아님 |
| B6 전체 Ordering 교란 | 대회 특수 순서 의존성 | 사용자 순위 seed 20261116 교란, 후보·특징·재랭커·Top40 모두 재생성; Qwen 개인 이력은 그대로 |

B2~B5의 동적 통계·후보·GBDT 설정은 같게 한다. B6는 후보까지 바뀌는 **전체 경로 효과**이며, 후보를 고정했던 B0/B1의 특징 효과와 구분한다. 각 제거 실험의 alpha 선택도 동일한 dev 후보 집합 안에서 끝내고, 확인 평가 후 변경하지 않는다. B5의 기준 candidate/GBDT는 B4와 동일하다.

두 outer 결과를 보기 전에 모델 설정·alpha·입력 hash를 동결한다. 같은 모델 구조의 난수 seed 0/1/2를 대응 비교하며, split 반복과 학습 seed 반복을 서로 독립 표본처럼 세지 않는다. 각 구성요소의 채택 여부는 dev에서 결정하고 최종 확인은 선택된 한 레시피의 승격 판단에만 쓴다. 확인의 제거 실험은 설명 자료이며 새 레시피 선택 기회로 쓰지 않는다.

새 최종 모델의 제안 승격 기준: 전체 Top20의 두 outer 평균 ΔRecall@20 ≥ +0.0005, 두 outer 각각 Δ>0, 각 대응 학습 seed의 적중 차이 ≥ −10. +0.0005는 s0 분모에서 약 62개 적중이며 기존 0.07931을 대체할 보장이 아니라 미리 정한 최소 효과 크기다. Ordering 순위 연속 128명 블록 단위 paired bootstrap 95% 구간도 보고하고, 각 outer에서 하한>0일 때만 통계적 양의 근거라고 부른다. 구간이 0을 포함하면 승격하지 않는다. 기존 E0 스택 게이트는 변경하지 않는다.

구간은 블록 외 독립성·재사용 데이터·dev 선택에 조건부이며, 선택 편향 전체를 제거하지 않는다. 사용자 이력 길이, 상품 관측 빈도, Ordering 지지 유무별 손익도 같이 기록한다. 외부 Public 개선은 제출 후 실제 관측해야만 주장한다.

### 8. 자원·입출력·구현 경계

36,043명 × 40후보 = test만 **1,441,720 pair forward**다. LoRA는 학습 파라미터를 줄이지만 14B 추론 연산을 없애지 않는다. 전체 체크포인트의 BF16 가중치는 14,768,307,200 × 2 bytes ≈ 29.54GB이고, 이는 optimizer·activation·KV 등을 포함한 실행 메모리가 아니다. GB10에서 처리 시간·최대 메모리는 측정되지 않았다.

첫 GPU 검사는 dev의 결정론적 2,048 pair로 tmux 안에서 수행한다. 길이 분포, pair/s, GPU peak allocated/reserved, host RSS를 기록하고, forward와 backward를 따로 잰다. 전체 소요 추정은 실측 pair/s와 실제 학습 pair 수로 산출하며 추정이라고 표기한다. 32 train step에서도 nonfinite/OOM이 나면 멈춘다. 자동으로 작은 Qwen·4bit·다른 커널로 바꾸지 않는다. 입력 길이·정밀도 변경은 새 설정으로 기록한다.

관측 자원: NVIDIA GB10, RAM available 약 111GiB, 영구 디스크 여유 9.6GiB, /dev/shm 여유 약 44GiB. Qwen 캐시가 없고 peft·accelerate도 미설치다. 영구 디스크에 29.54GB 모델을 받을 수 없다. 권고 배치는 전용 /dev/shm/amazon-order-rag-v1 아래 모델 및 재생성 가능한 중간 자료를 단계별로 교대 사용하고, adapter/head/optimizer checkpoint·예측·로그·CSV는 runs/order_rag_v1에 보존하는 것이다. 원본 데이터·기존 캐시·다른 /dev/shm 항목은 삭제하지 않는다. 모델 캐시는 재부팅 시 사라지므로 resume 때 동일 revision을 다시 확보해야 한다. 임시 자료 정리는 이 실행이 manifest에 등록한 전용 경로만 대상으로 한다.

전역 Python 환경을 변경하지 않는 프로젝트 전용 dependency 경로를 사용한다. 신규 코드와 입력을 동결한 뒤 scripts/order_rag_run.sh로 독립 tmux 세션을 시작한다. 작업 프로세스는 absolute cwd/Python 경로, 단일 실행 lock, 로그 append, 원자적 status.json, 단계 완료 manifest를 사용한다. 학습은 250 optimizer step마다 adapter/head/optimizer/RNG/진행 위치를 영구 checkpoint로 저장한다. resume은 manifest와 설정 hash가 같은 완료 단계만 건너뛴다. 실패 시 exit code·단계·오류를 남기고 조용히 다른 모델로 대체하지 않는다.

터미널/SSH 연결 종료는 tmux 작업을 종료하지 않는다. 서버 재부팅·프로세스 강제 종료·OOM까지 계속 실행되는 것은 아니며, 그 경우 별도 resume이 필요하다. remain-on-exit를 켜고 세션명·attach 명령·로그 경로를 사용자에게 제공한다. 초기 실제 worker PID와 분리 상태를 확인하고, 최종적으로 CSV validator 및 완료 영수증을 확인한다.

후속 구현의 호출자 관점은 explicit observed-world 입력으로 후보, 점수, 비교 결과를 받는 형태다. 새 코드 위치는 구현 제안이며 현재 존재하는 CLI처럼 안내하지 않는다.

- src/gpu/order_rag_data.py (신규): ObservedWorld와 MaskedExample, world별 입력 manifest/개인 검색/target 차단을 소유.
- src/gpu/ordering.py (기존): 순서 인덱스의 단일 정의를 유지; 신규 후보 검색을 같은 인덱스에 추가.
- src/gpu/qwen_reranker.py (신규): 고정 backbone, adapter/head, tokenize·batch·train·score·save/reload를 소유. API score_pairs(world, pairs, artifact) → 같은 행 순서의 float32 logit.
- src/gpu/order_rag.py (신규): 기존 후보·특징·학습 구성요소를 explicit world로 연결하고 비교·승격·별도 CSV를 조정. 기존 worlds/bundle/stack/emit/pipeline의 경로 계약은 이 입력을 전달하도록 확장하며 기본 실행 의미는 유지.
- protocol.json: 원본/관측/정답 split hash, 순서 mode/seed, 후보 레시피, 모델 revision, 패키지 버전, alpha, seed, artifact 식별을 단일 소스로 보존.
- pairs 배열: world, user_id, item_id, source_mask를 식별하고 label은 감독/평가 경계에서만 결합. feature/score 배열은 pair identity와 행 수 hash가 다르면 거부.
- comparison.json: 분모, 전체 모델/구성요소 구분, per-user hits, 각 게이트, promote, 이유. 성능 반려여도 별도 candidate_csv를 생성하고 not_promoted를 표시한다. 무결성 실패 시 candidate_csv=null이며 기존 제출은 유지한다.

새 API를 추가할 때 내부 호출자는 explicit world로 이행하며 숨겨진 root metadata 공유 경로를 남기지 않는다. 기존 증거 파일은 수정하지 않는다. 실험용 CSV 생성은 기존 주력 모델 승격/교체와 다른 동작이며 기존 stack 승격 게이트를 우회하거나 낮추지 않는다.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | AT-06 | authorization: 공개/로컬 근거 읽기; persistence: 원본 기록은 수정하지 않음 |
| A2 | AT-02 | AT-04 | authorization: 입력 범위는 world manifest로 강제 |
| A3 | AT-03 | AT-02 | authorization: 로컬 후보 연산만 수행 |
| A4 | AT-05 | AT-04 | — |
| A5 | AT-06 | AT-07 | authorization: Public 업로드 없음 |
| A6 | AT-07 | AT-03 | — |
| A7 | AT-08 | AT-07 | — |

### AT-01 — 기존 결과의 비교 범위 보존
- Requirement: A1
- Preconditions / data: R1 원본 JSON, 사용자 보고 Public 0.07931, 최종 전체 CV NOT_RUN.
- Actions: 저장된 hits/denominator를 읽어 비교표를 계산하고 각 행에 main/full/Public scope를 기록한다.
- Expected outcome: control 8993, shuffled 8987, ordering 9298, E1 9018, hillclimb 9316; ordering 차이 +305/+311; 원본 파일 변화 없음. 새 모델/Public/전체 CV로 전사된 행 0개.
- Verification: 표와 JSON 값 대조 및 float 계산; 모델 재실행 없음.
- Owners: implementer main; executor main
- Evidence required: 비교표와 원본 경로, 산술 출력.

### AT-02 — 숨긴 행 불변성과 순서 경계
- Requirement: A2, A3
- Preconditions / data: 관측 순서에서 서로 이웃인 사용자 3명과 숨긴 interaction/리뷰를 포함한 synthetic fixture; 원본 lock는 production 경계에서 별도 적용.
- Actions: 관측 행을 고정하고 숨긴 행의 위치·내용·길이를 바꿔 index/후보/특징/RAG를 다시 만든다. 사용자 ID는 비단조 값으로 설정하고, 자기 소비·순서 없는 사용자·교란 모드도 검사한다.
- Expected outcome: 숨긴 행 변화로 관측 산출물이 변하지 않는다. 가까운 사용자 판단은 ID 크기가 아닌 관측 첫 등장이다. 자기 소비 추천 0개, 순서 없는 사용자의 신규 순서 후보 0개. 원본 production hash가 틀리면 쓰기 전 중단.
- Verification: tests/test_order_rag_data.py와 기존 ordering 경로의 관련 검사; 변경된 행동만 실행.
- Owners: implementer main; executor main
- Evidence required: 후보·특징·RAG 동일성 및 거부 출력.

### AT-03 — 신규 후보 학습과 후보 상한
- Requirement: A3, A6
- Preconditions / data: 원 후보에 없는 정답이 순서 이웃의 관측 이력에만 존재하는 fixture와, 신규 후보가 전혀 없는 fixture.
- Actions: 순서 신규 후보를 만들고 전체 특징을 계산해 동일 레시피의 학습 행으로 연결한다. 기존 후보/expanded/Top40 oracle 및 Top20 결과를 분리 출력한다.
- Expected outcome: 원 후보 보존, 신규 최대 32개, seen/중복 0개. 후보 정답 증가를 Top20 적중으로 자동 인정하지 않는다. 신규 0개는 원 후보와 동일. 특징 행 누락/순서 불일치 시 추론·CSV 생성 거부.
- Verification: tests/test_order_rag_data.py의 consumer-visible 후보/identity 검사와 실제 dev의 candidate report.
- Owners: implementer main; executor main
- Evidence required: candidate_report.json, feature identity, actual final hits.

### AT-04 — RAG target 차단과 label 의미
- Requirement: A2, A4
- Preconditions / data: target에만 특정 문자열을 넣은 리뷰, 낮은 rating의 관측 target, 8개 미만 이력, 긴 리뷰·명령문 포함 리뷰 fixture.
- Actions: masked sample과 후보별 RAG를 만들고 token budget/target exclusion을 검사한다. negative 생성기에 outer 정답 접근을 주지 않는다.
- Expected outcome: target 리뷰·평점·시각은 입력에서 제외되고 낮은 rating도 interaction label은 1이다. 최대 이력 8개/입력 1536 tokens, 후보 메타는 보존된다. 리뷰 내용은 데이터로 구분되고 외부 도구 호출은 없다. 이력 없음도 빈 이력을 명시해 유한 점수를 낸다.
- Verification: tests/test_order_rag_data.py 및 실제 tokenizer를 사용한 budget 검사.
- Owners: implementer main; executor main
- Evidence required: 비식별 fixture prompt/token counts/label과 접근 경계 결과.

### AT-05 — 실제 Qwen 학습·저장·추론
- Requirement: A4
- Preconditions / data: 다운로드·설치·smoke 별도 승인, pinned 모델, dev의 결정론적 2048 pair, 독립 output 디렉터리.
- Actions: BF16 지원을 확인하고 32 train step을 실행한다. score/gradient 대상을 확인하고 adapter/head 저장 후 재로딩한다. pair 순서와 padding batch를 바꿔 identity로 재정렬해 비교한다.
- Expected outcome: finite loss/logits, 본체 파라미터 고정, adapter/head만 갱신, 저장 전후 및 batch 재배치 logit 최대 절대 차이 0.01 이내. OOM/nonfinite/모듈 불일치는 명시적 실패이며 모델 교체·전체 학습 자동 실행 없음.
- Verification: 실제 forward/backward smoke; tests/test_qwen_reranker.py는 저장/target 파라미터/마스킹 edge만 담당.
- Owners: implementer main; executor main
- Evidence required: smoke.json, trainable parameter 목록, reload 차이, pair/s·입력 길이·memory 측정.

### AT-06 — 전체 모델의 누수 차단 비교
- Requirement: A1, A5
- Preconditions / data: dev에서 동결한 B0~B6 설정, 새 outer 두 개와 그 inner worlds, 각 세계 관측만으로 재학습한 모든 구성요소.
- Actions: 전체 rank411/B4 및 제거 실험의 Top20을 평가한다. full/main을 분리하고 candidate oracle·per-user hits·seed·블록 구간·집단별 손익·게이트를 저장한다.
- Expected outcome: 동일 outer 내 paired 비교, 분모는 모든 정답의 capped 합, 후보 안 정답만을 분모로 쓰지 않음. alpha=0은 base Top20과 동일. Contracts의 모든 승격 조건이 참일 때만 promote=true; 결과가 나빠도 비교 자체는 완료로 기록한다.
- Verification: comparison.json과 frozen protocol, 각 학습 artifact의 observed-row provenance, 실제 evaluator 출력 대조.
- Owners: implementer main; executor main
- Evidence required: full-model comparison, ablation report, frozen hashes, provenance, uncertainty report.

### AT-07 — 별도 CSV와 기존 제출 보존
- Requirement: A5, A6, A7
- Preconditions / data: 기존 제출 SHA256 440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5, 별도 run 디렉터리, 게이트 실패/입력 누락 fixture와 실제 모델 결과.
- Actions: 입력 누락 경로의 쓰기 거부를 확인한다. 정상 완료한 모델을 전체 관측 train으로 확정 recipe에 따라 학습하고 별도 CSV를 만든 뒤 python -m src.validate_submission FILE.csv를 실행한다.
- Expected outcome: 입력 무결성 실패 시 candidate_csv=null, 원본 변화 없음. 정상 결과는 성능 채택 여부와 별도로 CSV를 생성해 36043 users/20 distinct unseen items, validator errors=0을 확인한다. 미채택은 not_promoted로 표시하고 기존 제출을 대체하지 않는다. API 업로드·최종 선택 변경 0건.
- Verification: export guard 검사와 실제 submission validator; 원본 보존 영수증.
- Owners: implementer main; executor main
- Evidence required: export.json, validator 출력, 원본 보존 hash, tmux 완료 상태.

### AT-08 — 분리 실행과 재시작
- Requirement: A7
- Preconditions / data: 실제 실행 launcher, 고정 protocol, 독립 tmux 세션명, 저장된 adapter checkpoint와 완료 단계 fixture.
- Actions: detached 세션을 시작하고 worker PID/로그를 읽는다. 같은 run의 중복 시작을 시도해 거부를 확인한다. 분리 상태에서 실제 GPU smoke가 진행됨을 확인하고, 별도 짧은 smoke 실행의 checkpoint에서 resume한다.
- Expected outcome: tmux attached=0에서 실제 worker가 진행하고 로그/상태가 갱신된다. 중복 worker 0개, 완료 단계는 재학습하지 않으며 부분 학습은 동일 설정 checkpoint로 이어진다. 실패는 exit code와 상태에 남고, 기존 제출본은 바뀌지 않는다.
- Verification: tmux list-panes와 실제 process/status/checkpoint; tests/test_order_rag_export.py의 launcher 상태·resume 계약 검사.
- Owners: implementer main; executor main
- Evidence required: 세션명/PID/실제 smoke 로그, checkpoint resume 위치, 완료 또는 오류 영수증.

### Execution record
Candidate: —

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | NOT_RUN | 실행용 통합 시나리오는 미실행; 설계 근거의 산술 대조는 아래 기록 | — |
| AT-02 | NOT_RUN | — | — |
| AT-03 | NOT_RUN | — | — |
| AT-04 | NOT_RUN | — | — |
| AT-05 | NOT_RUN | — | — |
| AT-06 | NOT_RUN | — | — |
| AT-07 | NOT_RUN | — | — |
| AT-08 | NOT_RUN | — | — |

## Tasks
### Phase 1: 관측 경계와 전체 기준점
- [ ] T1 독립 실행 경로·world provenance·전체 rank411 기준점을 구성한다.
  - files: `src/gpu/order_rag_data.py`, `src/gpu/order_rag.py`, `src/gpu/worlds.py`, `src/gpu/bundle.py`, `src/gpu/stack.py`, `src/gpu/emit.py`, `src/gpu/pipeline.py`, `runs/order_rag_v1/protocol.json`, `runs/order_rag_v1/baseline/`
  - refs: R1, R2, R3, R6
  - scenarios: AT-01, AT-02, AT-06
  - check: AT-01 원본 대조; AT-02 입력 불변성; baseline의 main/full 분리와 모든 모델의 outer-truth 비접근 provenance.
- [ ] T2 같은 순서 인덱스로 신규 후보를 생성하고 확장 후보의 특징·학습을 연결한다.
  - files: `src/gpu/ordering.py`, `src/gpu/order_rag.py`, `tests/test_order_rag_data.py`, `runs/order_rag_v1/candidates/`
  - refs: R2, R3
  - scenarios: AT-02, AT-03
  - check: AT-02/AT-03; python -m pytest -q tests/test_order_rag_data.py

### Phase 2: 개인 이력 의미 재랭커
- [ ] T3 개인 RAG와 관측 mask/음성 표본 생성기를 구현한다.
  - files: `src/gpu/order_rag_data.py`, `tests/test_order_rag_data.py`, `runs/order_rag_v1/examples/`
  - refs: R2, R3, R4
  - scenarios: AT-04
  - check: AT-04; target 정보 비포함과 token budget 검사.
- [ ] T4 승인된 환경에서 pinned Qwen의 frozen/LoRA scorer를 구현하고 실제 GPU smoke를 측정한다.
  - files: `src/gpu/qwen_reranker.py`, `tests/test_qwen_reranker.py`, `scripts/order_rag_run.sh`, `runs/order_rag_v1/models/`, `runs/order_rag_v1/smoke.json`
  - refs: R4, R5, R6
  - scenarios: AT-04, AT-05, AT-08
  - check: AT-05/AT-08의 실제 tmux GPU 학습·reload·2048 pair 추론, 설치 버전과 전용 캐시 경로 기록.

### Phase 3: 분리 실험과 제출 후보 판단
- [ ] T5 B0~B6의 dev 선택을 동결하고 새 outer 두 개에서 최종 전체 모델을 평가한다.
  - files: `src/gpu/order_rag.py`, `runs/order_rag_v1/comparison.json`, `runs/order_rag_v1/ablations/`
  - refs: R1, R2, R3, R4
  - scenarios: AT-06
  - check: AT-06; Contracts의 고정 게이트와 블록 불확실성, candidate/main/full/Public 구분.
- [ ] T6 별도 CSV와 기존 제출 보존을 구현하고 방법·한계·tmux 사용법을 기록한다.
  - files: `src/gpu/order_rag.py`, `tests/test_order_rag_export.py`, `scripts/order_rag_run.sh`, `runs/order_rag_v1/export.json`, `runs/order_rag_v1/submission.csv`, `docs/GPU_VERIFICATION.md`, `docs/GPU_RUNBOOK.md`
  - refs: R1, R2, R6
  - scenarios: AT-07, AT-08
  - check: AT-07/AT-08; python -m src.validate_submission runs/order_rag_v1/submission.csv, 원본 보존·채택 여부·tmux 완료 영수증.

## Verification
설계 단계에서 수행한 것:
- 저장된 서버 원본 JSON 대조와 Python 산술: 8993/123263=0.07295782, 8987/123263=0.07290915, 9298/123263=0.07543221, 차이 +305/+311 확인. 새 학습·재추론은 아님.
- Qwen 공식 모델 카드/API/config 조회: 모델 ID·revision·파라미터 수·non-thinking 지원 확인. 모델 가중치 다운로드는 하지 않음.
- importlib.metadata: transformers 5.23.0, torch 2.14.1+cu130; peft/accelerate 미설치. GPU 속도나 적합성을 검증한 것은 아님.
- plan-loop의 draft check 및 설계 자체 검토 결과는 Plan review에 기록한다. 계획 형식 검사이며 모델 성능 검증이 아니다.

실행 승인 후의 좁은 검사:
- python -m pytest -q tests/test_order_rag_data.py tests/test_qwen_reranker.py tests/test_order_rag_export.py
- AT-05/AT-08 실제 tmux GPU smoke, AT-06 전체 모델의 동결 확인 실험, AT-07 실제 validator.
- 새 CLI는 아직 없으므로 실행 가능한 학습 명령처럼 적지 않는다. 구현 시 위 계약을 한 entrypoint에 노출하고 tmux launcher와 실제 사용 명령을 runbook에 기록한다.

## Risks and open questions
- **후보 확장 효용:** 과거 coverage 개선이 Top20 개선으로 잘 전환되지 않았다. 권고: oracle 증가와 실제 재학습 이득을 따로 측정하고 무효이면 제거한다.
- **Qwen 효과·비용 미확인:** 텍스트를 잘 이해하는 것과 interaction Recall을 높이는 것은 다르다. 권고: 2048-pair 실측 후 full run의 비용을 보고; 성능이 없으면 채택하지 않는다. 1,441,720회라는 pair 수를 속도 측정값으로 오해하지 않는다.
- **환경·저장 공간:** PEFT/accelerate 미설치, 디스크 9.6GiB, GB10 BF16 학습·커널·peak memory 미검증. 권고: 기존 환경 불변의 전용 dependency 경로 및 RAM 모델 캐시, 영구 adapter/checkpoint. 원본 데이터 정리는 하지 않는다.
- **전체 기준점:** legacy 모델과 집계 특징의 world 경계를 정리해야 하므로 현재 주력 점수에 새 점수를 단순히 더할 수 없다. 권고: 이 작업을 생략하지 않고 Phase 1에 둔다.
- **일반화:** 원본 파일 순서 의존성, 반복 사용한 데이터의 선택 편향, pretrained 모델의 학습 corpus 미공개 부분이 있다. 권고: Ordering 제거 실험을 일반 추천 경로의 근거로 별도 보고하고 외부 미래 데이터 일반화는 주장하지 않는다.
- **승인 범위:** 사용자가 설계 후 실험 및 CSV 생성과 tmux 실행을 추가 요청했다. 설치·다운로드는 필요한 로컬 의존성과 고정 공개 모델에 한정한다. Kaggle 업로드·서버 재부팅·다른 파일 삭제·유료 연산·전역 설정 변경은 범위 밖이다.

## Plan review
- Round 1 — reviewer: self (openai-codex/gpt-6-astra) — mode: self — digest: 01cf3df811cb — verdict: PASS
  - F1 [B2] task files의 경로 문법이 plan checker와 맞지 않음 — status: fixed (backticked path patterns로 수정; draft check errors=0, warnings=0)
  - F2 [B3] 최초 설계 전용 범위가 추가 실행·tmux·CSV 요청과 충돌함 — status: fixed (D3/D4, A6/A7, AT-07/08, T4/T6와 자원·재시작 계약 반영)
  - F3 [B4] 영구 디스크에 원본 BF16 모델을 저장할 여유가 없음 — status: fixed (9.6GiB 여유를 기록하고 전용 RAM 모델 캐시와 영구 checkpoint를 분리; 기존 데이터 삭제 금지)
Solo 직접 검토이며 독립 검토는 하지 않았다. 구조·근거·실행 계약의 자체 검토 통과이지 모델 품질이나 GPU 실행 성공을 뜻하지 않는다. 실제 자원 배치 선택은 실행 전에 확정한다.

## Changes
- 사용자 추가 요청으로 설계 전용에서 구현·tmux 실험·CSV 생성까지 확장했다. 기존 제출본 보존과 Kaggle 비업로드는 유지한다.
- 실제 디스크 여유가 모델 가중치보다 작아 전용 RAM 캐시와 영구 checkpoint를 분리하는 자원 배치를 제안했다.
- 성능 채택과 비교용 CSV 생성을 구분했다. 성능 미달이면 기존 제출을 유지하면서 새 CSV를 not_promoted로 기록한다.
