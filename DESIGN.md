# Amazon Top-K 추천 시스템 설계서

> 10장에 로컬 검증 결과(2026-11-06)가 있다. 구현은 `src/`, 전체 실행은 `./run_pipeline.sh`.

대회: [SSU-DataScience] Amazon top-k recommendation (Kaggle)
핵심 구상(ChatGPT.md): **관측 이력 -> Attention 인코더 -> 사용자 벡터 h_u -> 전체 아이템 내적 점수 -> 숨긴 아이템 복원 Softmax 학습**

---

## 0. 확정된 사실 (대회 페이지 + 로컬 데이터 집계)

| 항목 | 값 | 설계에 주는 의미 |
|---|---|---|
| 유저 / 아이템 / train 행 | 36,043 / 19,547 / 615,942 | 전체 아이템 Softmax가 배치 256 기준으로도 가볍다 (256 x 19,547 logits) |
| 유저당 train 이력 길이 | 최소 12, 중앙값 14, 90% 24, 99% 49, 최대 387 | "이력이 너무 짧은 유저" 처리는 불필요. 시퀀스 길이 상한 64면 99%+를 그대로 담는다 |
| 아이템 등장 횟수 | 최소 7, 중앙값 20, 최대 4,617 | 콜드 아이템 없음. 모든 ID 임베딩이 학습 가능 |
| 인기도 집중도 | 상위 20개 아이템 = 전체의 2.2%, 상위 1,000개 = 24.5% | 인기도 추천은 약하다. 개인화와 롱테일 처리가 성패를 가른다 |
| 중복 (user, item) | 0건 | 중복을 같은 split에 묶는 처리는 불필요 |
| 평점 분포 | 5점 62.9%, 4점 17.2%, 3점 10%, 1~2점 각 5% | 평점은 정답 필터가 아니라 입력 특징으로만 쓴다 |
| 시간 범위 | 2006-07 ~ 2023-06, 2023-04부터 월 719 -> 96 -> 17건으로 급감 | test가 시간순 분할인지 미확정 (9장 참고) |
| 메타 커버리지 | title/categories/images 100%, store 99.9%, features 99.5%, price 90%, description 42% | title + categories + store + features가 주력 텍스트 특징 |
| test 규칙 | 정답 아이템은 해당 유저의 train에 없음 | 추론 시 train 아이템은 반드시 -inf 처리 |
| 리더보드 (작성 시점) | 1위 0.06014, LightGCN baseline 0.04187 | 1차 목표: 0.042 돌파, 2차 목표: 0.06 이상 |

### 평가 지표는 "유저 평균"이 아니라 "전체 합산(micro)" Recall@20

```
Recall@20 = sum_u |Top20_u ∩ GT_u| / sum_u min(|GT_u|, 20)
```

ChatGPT.md는 유저별 Recall을 평균하는 식이었는데, 대회 지표는 **맞힌 개수의 전체 합 / 정답 개수의 전체 합**이다. 정답이 많은 유저(=이력이 긴 유저)의 비중이 더 크다. 로컬 평가기도 반드시 이 식으로 구현한다.

---

## 1. 전체 파이프라인

```
train.csv ──► [Split] 유저별 랜덤 10% → V_u (고정 validation), 나머지 H_u^train
                 │
item_meta ──► [Item Feature] 텍스트 임베딩 m_i, 카테고리/브랜드/가격 ID
reviews  ──► [Review Feature] (H_u^train 행만) 리뷰 임베딩
                 │
                 ▼
         [Model] HistoryAttentionRec
          입력 토큰 x_j = E_ID[i_j] + E_rating[r_j] (+ W_meta m_{i_j})
          [USER] + 이력 토큰 → Transformer Encoder (양방향, 위치 임베딩 없음)
          h_u = Z[0]
          s_u = h_u · E_out^T + b        (19,547개 점수)
                 │
     학습: H_u^train 안에서 매 step 20%를 숨겨 M_u, 나머지 O_u 입력
           Loss = 후보 I \ O_u 위 Softmax에서 M_u의 평균 -log p
                 │
     검증: H_u^train 전체 입력 → train 아이템 -inf → Top20 vs V_u (micro Recall@20)
                 │
     제출: 전체 train으로 재학습 → 전체 train 아이템 -inf → Top20
                 │
         [Ensemble] EASE / LightGCN 점수와 rank 융합 (가중치는 validation으로 결정)
```

---

## 2. 데이터 분할과 로컬 평가

1. **고정 validation**: 유저마다 이력의 10%를 랜덤 추출해 `V_u`로 둔다. 최소 1개 (이력 12개 유저는 1개, 20개 유저는 2개). seed 고정.
2. **학습용 가리기**는 `H_u^train` 안에서만 매 step 새로 뽑는다. `V_u`는 입력에도, 복원 정답에도 절대 들어가지 않는다.
3. **로컬 지표**: micro Recall@20 (0장 식). 보조로 NDCG@20도 기록한다.
4. **신뢰도 점검**: 같은 모델을 seed만 바꾼 split 2~3개로 돌려 지표 편차를 확인한다. 편차보다 작은 개선은 개선으로 치지 않는다.
5. **로컬↔리더보드 대응 확인**: 처음 몇 번의 제출로 로컬 점수 순위와 LB 순위가 일치하는지 본다. 일치하지 않으면 split 가정(9장)이 틀린 것이다.

---

## 3. 핵심 모델: HistoryAttentionRec

### 3.1 입력

- 아이템 ID 임베딩 `E_ID ∈ R^{19547×d}`, d = 128
- 평점 임베딩 `E_rating ∈ R^{5×d}`: 관측 이력 토큰에 더한다
- `[USER]` 토큰 1개 (학습 파라미터, 모든 유저 공통 초기값)
- 패딩 + key padding mask. 시퀀스 상한 64. 이보다 긴 유저(1% 미만)는 학습 때 매 epoch 랜덤 64개 서브샘플, 추론 때는 최근 64개 (또는 랜덤 여러 번 평균 — 비교 실험)
- **위치 임베딩 / causal mask 없음**: 이력을 집합으로 읽는다 (test가 랜덤 분할이라는 가정과 일치)

### 3.2 인코더

- Transformer Encoder 2층, 4헤드, FFN 4d, dropout 0.2, pre-LN
- `h_u = LayerNorm(Z_u[0])`

### 3.3 점수

```
s_{u,i} = h_u · e_i^out + b_i
```

- 기본은 **입력/출력 임베딩 공유** (`E_out = E_ID`, 또는 메타 결합 후의 최종 아이템 벡터). 데이터가 유저당 ~15개로 얇아서 파라미터 공유가 일반화에 유리할 가능성이 크다. 분리 버전은 비교 실험으로 둔다.
- `b_i`는 아이템 인기 편향을 흡수한다.

### 3.4 학습 목표: 숨긴 아이템 복원

- 매 step 유저마다 `H_u^train`의 20%를 숨김 (최소 1개 숨김, 최소 1개 입력 유지). 숨긴 아이템은 **ID·평점·리뷰·메타 특징 모두** 입력에서 제거한다 (토큰 자체를 빼므로 [MASK] 토큰은 필요 없다).
- 후보 집합 `C_u = I \ O_u` (입력에 보인 아이템은 logits를 -inf). 추론 시 train 아이템을 제외하는 규칙과 일관된다.
- Loss: `L_u = -(1/|M_u|) Σ_{i∈M_u} log softmax(s_u)[i]`
- 같은 유저를 한 epoch에 여러 번 다른 마스크로 보는 augmentation (예: 유저당 2~4개 뷰)으로 데이터 부족을 보완한다.

### 3.5 하이퍼파라미터 출발점

| 항목 | 출발값 | 탐색 범위 |
|---|---|---|
| d | 128 | 64, 128, 256 |
| 층 / 헤드 | 2 / 4 | 1~3 / 2~8 |
| 가리기 비율 | 0.2 | 0.1 ~ 0.4 |
| dropout | 0.2 | 0.1 ~ 0.5 |
| 옵티마이저 | AdamW lr 1e-3, wd 1e-2 | lr 3e-4 ~ 3e-3 |
| 배치 | 256 유저 | 128 ~ 1024 |
| 종료 | validation Recall@20 기준 early stopping (patience 5 epoch) | |

장비: M1 Pro에서는 PyTorch MPS로 충분하다 (전체 파라미터 약 2.5M + Transformer). 막히면 Kaggle Notebook GPU.

---

## 4. 특징 확장 (단계별로 하나씩 넣고 Recall@20이 오르는지 확인)

| 단계 | 추가 내용 | 구현 | 주의 |
|---|---|---|---|
| F1 | rating 임베딩 | 3.1에 포함 | 숨긴 아이템 평점은 입력 금지 |
| F2 | 아이템 텍스트 | title + categories + store + features를 문장 임베딩 모델(예: all-MiniLM-L6-v2, 384차원)로 1회 사전 계산 → `e_i = E_ID[i] + W_meta m_i` | 메타는 test 누출 위험 없음 (상품 자체 정보) |
| F3 | 범주형 메타 | categories 계층 각 레벨, store, price 구간을 각각 임베딩해 합산 | 희소 store는 빈도 하한(예: 5회) 미만을 UNK로 |
| F4 | 이미지 | MAIN 이미지 thumb을 CLIP으로 임베딩해 F2와 같은 방식으로 결합 | 19,547장 다운로드 비용. F2가 효과 있을 때만 진행 |
| F5 | 리뷰 | 유저가 쓴 리뷰(관측 이력 행만) 임베딩을 해당 토큰에 추가 | validation/숨긴 행의 리뷰 금지. 아이템 단위 리뷰 집계도 H_u^train 행만 |
| F6 | 시간 | 유저 내 최근성 순위 버킷 임베딩 | 9장의 LB 실험 결과가 "시간순 분할"일 때만 의미 있음 |

이 데이터는 인기도가 평평하고 아이템당 등장 수가 적어서(중앙값 20), ID만으로는 롱테일 아이템 표현이 부실하다. **F2(텍스트 메타)가 가장 기대 이득이 크다.**

---

## 5. 비교 대상과 앙상블

| 모델 | 목적 |
|---|---|
| Popularity (train 아이템 제외) | 하한선. 파이프라인 검증용 |
| Mean-pooling 버전 (Attention 제거, 나머지 동일) | Attention 자체의 기여를 분리 |
| EASE (아이템-아이템 closed form, λ 탐색) | 이 규모(아이템 2만)에서 보통 매우 강한 CF 기준선. 19,547² 그램 행렬 역행렬 1회 (fp32 약 1.5GB) |
| LightGCN | 대회 baseline (LB 0.04187) 재현 및 비교 |
| 앙상블 | 각 모델 점수를 유저 내 rank 또는 z-score로 정규화 후 가중합. 가중치는 validation으로 결정 |

Attention 모델이 EASE보다 낮게 나오면 그 자체가 중요한 결과다. 그 경우에도 두 모델은 오류 패턴이 달라서 앙상블 이득이 날 가능성이 높다.

---

## 6. 실험 로드맵

| 단계 | 내용 | 통과 기준 |
|---|---|---|
| S0 | 데이터 로더, split, micro Recall@20 평가기, 제출 파일 검증기 (유저 전원, 20개, 중복 없음, train 아이템 없음) | Popularity 제출이 LB에서 정상 채점 |
| S1 | EASE, Mean-pooling, HistoryAttentionRec (ID만) | Attention ≥ Mean-pooling, 로컬 순위와 LB 순위 일치 |
| S2 | F1 rating, 가리기 비율·dropout·d 튜닝 | LB 0.042 (LightGCN) 돌파 |
| S3 | F2/F3 메타 결합 | 로컬 Recall이 split 편차 이상으로 상승 |
| S4 | F4/F5 (S3가 효과 있을 때) | 동일 |
| S5 | 앙상블 + 전체 train 재학습 + seed 평균 | LB 0.06 이상 |

**제출 예산**: 하루 5회. 로컬 검증에서 이긴 후보만 제출하고, 매 제출의 (설정, 로컬 점수, LB 점수)를 표로 기록한다.

---

## 7. 누출 방지 체크리스트

- [ ] `V_u` 행은 입력, 복원 정답, 리뷰 집계, 아이템 통계(인기도, 평균 평점 재계산) 어디에도 쓰지 않는다.
- [ ] 숨긴 아이템 `M_u`의 평점·리뷰는 그 step의 입력에서 빠진다.
- [ ] 검증 시 제외 목록은 `H_u^train`, 제출 시 제외 목록은 전체 train. `V_u`는 검증 때 제외하지 않는다.
- [ ] item_meta의 `average_rating`, `rating_number`는 원본 전체 리뷰 기준이라 test 상호작용이 섞여 있을 수 있다. 쓰더라도 별도 실험으로 분리하고, 효과가 비정상적으로 크면 의심한다.
- [ ] 원본 Amazon Reviews 데이터 다운로드 금지 (대회 규칙).

---

## 8. 코드 구조 제안

```
data/
  kaggle_data_download.py   # 기존
src/
  data.py        # 로드, 유저별 split, 배치 생성(가리기 포함)
  metrics.py     # micro Recall@20, NDCG@20
  features.py    # 메타 텍스트/범주 특징 사전 계산 → .npy 캐시
  models/
    attention_rec.py   # HistoryAttentionRec (+ mean-pooling 옵션)
    ease.py
    lightgcn.py
  train.py       # 학습 + early stopping (설정은 yaml/argparse)
  predict.py     # 전체 train 재학습 모델로 top-20, train 아이템 제외
  ensemble.py    # 점수 정규화 + 가중 융합
  validate_submission.py
experiments.md   # (설정, 로컬, LB) 기록
```

---

## 9. 미확정 사항과 확인 방법

**test가 랜덤 분할인가, 유저별 최근 아이템인가?**
대회 안내는 랜덤 10% validation을 권장하지만, 이것이 test 생성 방식을 보장하지는 않는다. 또 train의 월별 건수가 2023-03 5,477건 → 2023-04 719건 → 2023-06 17건으로 급감한다. 원본 데이터의 끝자락일 수도 있고, 유저별 최근 상호작용이 test로 빠진 흔적일 수도 있다.

확인 방법 (제출 2회):
1. 전체 기간 인기도 Top-20 제출
2. 최근 N개월(예: 2022-06 이후) 인기도 Top-20 제출

(2)가 (1)보다 뚜렷하게 높으면 시간순 분할일 가능성이 크다. 그 경우 validation을 "유저별 최근 10%"로 바꾸고, F6(시간 특징)과 위치/최근성 정보가 있는 순차 모델(SASRec류)을 비교 대상에 추가한다. 비슷하면 지금 설계(집합 기반, 랜덤 마스킹)를 유지한다.

---

## 10. 로컬 검증 결과 (2026-11-06)

조건: 유저별 랜덤 10% hold-out (split seed 0, train 557,216행 / val 58,726행, 겹침 0), micro Recall@20, M1 Pro MPS. 모든 수치는 `runs/*.log`, `runs/*/summary.json`에 있다. Kaggle 제출은 하지 않았다.

| 모델 | 설정 | val Recall@20 | NDCG@20 | best epoch |
|---|---|---|---|---|
| Popularity | train 아이템 제외 | 0.0236 | 0.0157 | - |
| Mean-pooling (S1 ablation) | ID + rating, d=128 | 0.0369 | 0.0202 | 4 |
| LightGCN | d=64, 3층, BPR, batch 32768, lr 5e-3 | 0.0380 | - | 50 |
| HistoryAttentionRec (ID + rating) | 2층 4헤드 d=128, mask 0.2, dropout 0.2 | 0.0407 | 0.0221 | 15 |
| EASE | λ=500 (200: 0.0468, 1000: 0.0466, 3000: 0.0446) | 0.0475 | 0.0258 | - |
| HistoryAttentionRec + F2 + F3 | + MiniLM 텍스트 임베딩 + 카테고리/브랜드/가격 토큰 | 0.0472 | 0.0252 | 6 |
| 앙상블 EASE + LightGCN | 가중치 0.25 / 0.5 | 0.0494 | 0.0266 | - |
| **앙상블 EASE + LightGCN + Attention(F2+F3)** | 가중치 0.25 / 0.5 / 1.0 (유저별 z-score 후 가중합) | **0.0529** | **0.0283** | - |

### 판단

- **설계는 의도대로 작동한다.** 숨긴 아이템 복원 Softmax 학습으로 Attention 모델이 실제로 학습되고, Popularity의 1.7배가 나온다.
- **Attention 자체의 기여가 있다.** 같은 설정의 Mean-pooling보다 +10% (0.0369 → 0.0407). Mean-pooling은 epoch 4 이후 급격히 과적합한다.
- **메타 피처(F2+F3)가 가장 큰 개선이다.** ID만 쓴 Attention 대비 +16% (0.0407 → 0.0472), 수렴도 epoch 15 → 6으로 빨라졌다. 4장에서 예상한 대로 롱테일 아이템 표현을 보완한다.
- **단일 모델로는 EASE와 비슷하다** (0.0472 vs 0.0475). 하지만 오류 패턴이 달라서 3-way 앙상블이 EASE 단독 대비 +11% (0.0529)를 낸다.
- 두 Attention 모델 모두 best epoch 이후 val이 떨어진다 (train loss는 계속 감소). 정규화(dropout 0.3~0.5, weight decay, 가리기 비율)를 튜닝할 여지가 크다.
- 앙상블 수치는 낙관적이다: 가중치를 같은 val split의 8,000명 부분집합에서 grid로 고른 뒤 같은 val 전체에서 채점했다. 가중치가 3개뿐이라 편향은 크지 않을 것으로 보이지만, 다른 split seed나 LB로 확인하기 전까지는 확정치가 아니다. Attention의 best epoch 선택도 같은 val을 썼다.
- 리더보드 대응은 아직 미확인이다. 로컬 0.0529가 LB에서 어떻게 나오는지 첫 제출로 확인해야 한다 (6장 S1 통과 기준).

### 산출물

- `submissions/01_ensemble3_ease500_lgcn_attnmeta.csv`: 위 3-way 앙상블을 전체 train으로 재학습해 생성 (Attention은 best epoch 6으로 full 재학습, LightGCN은 50 epoch). `src.validate_submission` 통과.
- `submissions/02_ease500_single.csv`: EASE 단독 제출 후보 (검증 통과).
- 재현: `./run_pipeline.sh` (완료된 단계는 건너뛴다).

### 다음 실험 후보 (우선순위 순)

1. LB 확인: `submissions/01_ensemble3_ease500_lgcn_attnmeta.csv`와 `submissions/02_ease500_single.csv`를 제출해 로컬↔LB 순위 일치 여부 확인 (9장의 인기도 2회 제출 실험 포함)
2. Attention 정규화 튜닝 (dropout, weight decay, mask ratio, views)
3. 앙상블 가중치 grid 확장 (현재 최적이 grid 경계 1.0에 걸려 있음)
4. F4(이미지), F5(리뷰) — F2/F3가 효과가 있었으므로 설계상 진행 조건 충족
