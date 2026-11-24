# CF ItemKNN · TGH-BGE · SASRec · 사용자 저장 순서 RoPE 비교 도구

**상태: 기존 네 기준선의 random20% 비교는 2026-11-18에 실제 데이터로 실행했다. 결과는 아래 "실제 실행 결과"에 있다.**
RoPE 실험(T5)도 2026-11-18에 dev·확인 두 분할로 실행했다. 결과는 "T5 실제 실행 결과"에 있다. export는 실행하지 않았다. 자동 실행·예약 프로세스·다운로드·Kaggle 제출은 없다.

## 실제 실행 결과 (2026-11-18, random20% seed0)

사용자 지시로 아래 "1. 동일 random20% 비교" 명령을 인자 변경 없이 detached tmux `new-baselines-s0`에서 실행했다.
종료 코드 0, `status.json`은 `complete`다. 런처 로그 기준 실행 시간은 4분 53초(13:44:54~13:49:47 KST), 장치는 `cuda`, 출력은 139MB다.
산출물은 `runs/new_baselines_s0/`, 로그는 `runs/new_baselines_s0.log`다.

분모는 123,263, 사용자는 36,043명, 관측 492,171행, 정답 123,771행이다.

| 모델 | Top20 hits | capped micro Recall@20 | NDCG@20 | Top100 후보 상한 hits | 후보 상한 Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| CF ItemKNN | 1513 | 0.012275 | 0.007236 | 3962 | 0.032143 |
| TGH-1-BGE | 1218 | 0.009881 | 0.006124 | 3533 | 0.028662 |
| TGH-2-BGE | 1530 | 0.012412 | 0.007116 | 4081 | 0.033108 |
| SASRec | 1734 | 0.014067 | 0.010344 | 5204 | 0.042219 |

같은 분할의 참고값이다. 두 값 모두 이 실행 뒤에 따로 계산했다.

| 참고 | Top20 hits | Recall@20 |
| --- | ---: | ---: |
| 관측 popularity (관측 상품 제외, 동점 item_id 오름차순) | 2802 | 0.022732 |
| 0.08029 제출본 `order` 전체 블렌드 (`cf_candidate_upgrade` dev, `bag3_full`; 0.08890의 `bag3_main`과 다름) | 9127 | 0.074045 |

확인한 사실:

- 이 실행의 관측 분할은 `runs/cf_candidate_upgrade/cases/dev/data/train.csv`와 행 수가 같고, 원본에서 그 관측 행을 뺀 정답으로 `predictions.npz`를 다시 채점하면 네 모델의 hits와 후보 상한 hits가 `comparison.json`과 일치한다. Top20 안의 관측 상품은 0개다.
- 네 모델 모두 같은 분할의 popularity보다 낮다. 가장 높은 SASRec도 popularity hits의 62%, `order` 블렌드 hits의 19%다.
- 네 모델의 Top100 후보 상한(최대 0.042)은 `order` 블렌드의 실제 Top20 Recall(0.074)보다 낮다.
- `order` 블렌드 Top20에 없는 정답을 각 모델 Top100이 포함한 수는 ItemKNN 1893, TGH-1 2466, TGH-2 2631, SASRec 3285다. 이 정답들이 기존 재랭커의 후보 집합에 이미 들어 있는지는 확인하지 않았다. 따라서 이 숫자는 결합 이득의 근거가 아니다.
- 로그에 Traceback·Error·Warning·nan이 없다. SASRec의 epoch별 학습 loss는 1.3096에서 0.5030으로 내려갔다(작업자 보고, `sasrec/training.json`).

해석의 한계:

- 모든 설정은 실행 전에 고정한 기본값이다. ItemKNN은 shrink 0, SASRec은 50 epochs 고정이며 조정하지 않았다. popularity보다 낮은 원인이 설정인지 구현 결함인지는 진단하지 않았다.
- random 분할은 사용자 이력의 임의 20%를 숨긴다. 마지막 상품에서 출발하는 TGH와 다음 상품을 예측하는 SASRec의 전제와 맞지 않는다. 시간순 분할 결과는 없다.
- split seed 0, model seed 0의 단일 실행이다. 반복 실행의 분산은 측정하지 않았다.
- 이 결과로 기존 재랭커나 제출본을 변경하지 않았다. 독립 검토는 수행하지 않았다.

## T5 실제 실행 결과 (2026-11-18, 사용자 저장 순서 Attention 4종)

사용자 지시로 `plan/ordering-rope-t5.json`의 인자를 그대로 detached tmux `rope-t5`에서 실행했다. 실행 전 예약 소스 해시 8개가 모두 일치했다.
같은 인자에 `--split-seed 2026111701`만 바꾼 확인 분할 실행을 이어서 돌렸다. 두 실행 모두 종료 코드 0, `status.json`은 `complete`, 장치는 `cuda`다.
소요 시간은 각각 약 10분(16:50:54~17:00:53, 17:00:53~17:10:51 KST), 출력은 각 154MB다. 산출물은 `runs/ordering_rope_T5_s0/`, `runs/ordering_rope_T5_confirm/`, 로그는 `runs/ordering_rope_T5.log`다.

두 분할 모두 분모 123,263, 관측 492,171행, 정답 123,771행이다. `cf_candidate_upgrade`의 dev·확인 분할과 행 수가 같고, 그 정답으로 다시 채점한 hits가 `comparison.json`과 일치한다. Top20 안의 관측 상품은 0개다.

| 모델 | dev Top20 hits | dev Recall@20 | 확인 Top20 hits | 확인 Recall@20 |
| --- | ---: | ---: | ---: | ---: |
| `order_none` (위치 없음) | 1345 | 0.010912 | 1275 | 0.010344 |
| `order_learned` (학습형 위치) | 1161 | 0.009419 | 1220 | 0.009898 |
| `order_rope` (RoPE) | 1264 | 0.010254 | 1289 | 0.010457 |
| `order_rope_shuffled` (순서 교란 RoPE) | 1138 | 0.009232 | 1251 | 0.010149 |
| 참고: 관측 popularity | 2802 | 0.022732 | 2813 | 0.022821 |
| 참고: `order`의 `bag3_main` (Public 0.08890 구성) | 10203 | 0.082774 | 9875 | 0.080113 |

사용자 128명 블록 paired bootstrap(10,000회, seed 20261118)의 ΔRecall 95% 구간이다.

| 비교 | dev Δhits | dev 95% 구간 | 확인 Δhits | 확인 95% 구간 |
| --- | ---: | --- | ---: | --- |
| RoPE − 위치 없음 | −81 | [−0.001334, +0.000024] | +14 | [−0.000575, +0.000809] |
| 학습형 − 위치 없음 | −184 | [−0.002177, −0.000799] | −55 | [−0.001087, +0.000192] |
| RoPE − 순서 교란 RoPE | +126 | [+0.000361, +0.001689] | +38 | [−0.000366, +0.000984] |
| 위치 없음 − 순서 교란 RoPE | +207 | [+0.000993, +0.002362] | +24 | [−0.000517, +0.000900] |

확인한 사실:

- RoPE는 위치 없는 모델보다 dev에서 81건 낮고 확인 분할에서 14건 높다. 두 구간 모두 0을 포함한다. RoPE가 위치 표현으로 이득을 준다는 근거는 없다.
- 학습형 위치는 두 분할 모두 위치 없는 모델보다 낮다.
- 실제 순서와 교란 순서의 차이는 dev에서만 구간이 0을 넘는다. 확인 분할에서는 +24~+38건으로 구간이 0을 포함한다.
- 네 모델 모두 같은 분할의 popularity의 절반 이하이고 `bag3_main`의 12~13%다.
- `bag3_main` Top20에 없는 정답을 Top100에 포함한 수는 위치 없음 3028/2876건, RoPE 2973/2759건(dev/확인)이다. 이 정답이 재랭커 후보에 이미 있는지는 확인하지 않았다.

해석의 한계:

- 모든 설정은 예약 파일의 고정값(d64, 2 blocks, 50 epochs)이며 조정하지 않았다. 모델 전체가 popularity보다 낮은 수준이라, 위치 표현 간 비교가 잘 학습된 모델에서도 유지되는지는 알 수 없다.
- 분할마다 model seed 0의 단일 실행이다. 학습 seed 분산은 측정하지 않았다.
- 단독 모델 평가다. 재랭커 특징으로 넣었을 때의 효과는 측정하지 않았다.
- 이 결과로 재랭커와 제출본을 변경하지 않았다. export와 Kaggle 제출은 하지 않았다. 독립 검토는 수행하지 않았다.
- 예약 파일 `plan/ordering-rope-t5.json`은 다른 세션 소유여서 수정하지 않았다. 그 파일의 `awaiting_explicit_gpu_approval` 상태는 이 실행 이전 기록이다.

## 구현과 검증 범위

- 코드: `src/new_baselines/`. 기존 GPU pipeline, reranker, 후보 확장 계획, `plan/ACTIVE`, 기존 submission은 변경하지 않는다.
- 계획: 기존 기준선은 `plan/new-baselines-ready.md`, RoPE 구현은 `plan/ordering-rope-ready.md`다. plan-loop에는 해당 `--plan`을 명시하며 공유 `plan/ACTIVE`를 사용하지 않는다.
- 검증: `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests/test_order_rope.py tests/test_new_baselines.py` → **38 passed**.
- 검증 데이터: 임시 디렉터리의 합성 interaction·리뷰·임베딩만 사용했다. 실제 CLI evaluate/export, RoPE 상대 위치·padding·학습·저장 복원, hidden 리뷰 변경 불변성, 기존 기준선 동작을 확인했다.
- 미검증: 시간순 분할 성능, 최대 GPU 메모리, 기존 최종 앙상블에 결합했을 때의 이득. 네 기준선과 순서 Attention 모델이 기존 Public 점수를 개선한다는 근거는 없다.

## 모델

| CLI 이름 | 방법 | 제한·차이 |
| --- | --- | --- |
| `itemknn` | binary 공동구매 cosine, 상품별 양의 top-100 이웃, score=X·S | 텍스트 KNN이 아님. 기본 shrink=0. dense 전체 Gram을 만들지 않고 블록별 희소 계산 |
| `tgh1` | 마지막 관측 상품의 정확한 directed 1/2/3-hop rings | 결과 이름 `TGH-1-BGE`; Top20 예산 14/4/2 |
| `tgh2` | 마지막·그전 관측 상품 각각의 1/2-hop rings | 결과 이름 `TGH-2-BGE`; 예산 10/2 + 6/2, source 간 중복 제외 |
| `sasrec` | 위치 embedding, causal attention, pointwise FFN, next-item sampled BCE | d64, 2 blocks, 2 heads, maxlen50, dropout0.2, 고정 50 epochs. 검증 정답으로 epoch 선택 안 함 |
| `order_none` | 사용자 저장 순서 이웃 + 위치 인코딩 없는 양방향 Attention | 다른 순서 모델과 동일 입력. Ordering 전체를 제거한 대조는 아님 |
| `order_learned` | 같은 이웃 입력 + 부호 있는 사용자 순위 차이의 학습형 위치 embedding | 구매 시간순 위치가 아님 |
| `order_rope` | 같은 이웃 입력 + query/key RoPE | query 위치 0, 자기 이력 0, 이웃은 상대 사용자 순위 |
| `order_rope_shuffled` | 사용자 순서를 섞은 RoPE 대조 | 관측 사용자 순서를 고정 seed로 섞고 이웃·위치를 모두 재생성 |

### TGH는 원 논문의 점수 재현이 아니다

[공식 TGH 구현](https://github.com/haoyuhan1/GraphRec/blob/2db502a1c7b6eb31452ace1cdf40953cd2a0a05e/src/tgh.py)은 semantic 임베딩도 사용한다. 이번 도구는 원 구현의 FLAN-T5-XL을 다운로드하지 않고, 이미 있는 BGE 메타텍스트 임베딩을 입력으로 받는다.

유지한 것: 시간순 관측 이력의 directed transition count, 정확한 최단거리 hop rings, anchor cosine, 첫 ring의 `0.5 * log1p(edge_count)/row_max`, ring 예산과 overflow.

대회용 변경: 모든 관측 상품 제외, Top20/Top100별 예산 확대, 미관측 semantic 순위로 부족분 보충, item_id 동점 처리, random20%의 다중 정답 평가. 원 저장소의 기본 random padding/leave-two-out 조건과 다르다. 따라서 결과를 TGH 원 논문 벤치마크 수치와 직접 비교하지 않는다.

기본 사용 파일은 `artifacts/item_bge_large_rich.npy`다. 각 행은 같은 번호의 item_id이며 열은 embedding 차원이다. prepare 영수증이 있으면 배열 해시·shape와 대조한다. 다른 임베딩 파일을 임의로 넣고 같은 BGE 조건이라고 보고하지 않는다.

[SASRec 원 구현](https://github.com/kang205/SASRec/tree/e3738967fddab206d6eeb4fda433e7a7034dd8b1)의 알고리즘을 PyTorch로 구현했다. 원 TF 실행의 초기화·표본 평가 수치까지 재현한다는 뜻은 아니다. 원문 코드나 데이터는 vendor하지 않았다.

### 사용자 저장 순서 RoPE

`src/new_baselines/order_rope.py`의 작은 양방향 추천기다. SASRec의 위치 임베딩을 교체한 모델은 아니다. 공지의 사용자 간 파일상 근접성을 입력으로 삼는다.

- 리뷰 JSONL에서 관측 `(user_id, item_id)`만 먼저 남긴 뒤 첫 등장 사용자 순위를 압축한다. 숨긴 행의 위치·간격과 사용자 수치 ID를 위치로 쓰지 않는다. 누락·중복 관측 key는 오류다.
- 자신의 최근 관측 상품 최대64개와 반경128 안 이웃의 상품 최대64개를 읽는다. 이웃은 가까운 사용자부터 순회하며 상품을 하나씩 번갈아 고른다. 각 토큰은 상품·자기/이웃 역할·부호 있는 사용자 순위 차이를 가진다.
- 위치 없는 대조도 같은 이웃 입력을 사용한다. 이 비교는 같은 입력에서의 위치 표현 차이를 본다. `order_rope_shuffled`는 이웃 자체까지 다시 만들어 실제 저장 순서 의존성을 확인하는 별도 대조다.
- 외부 observed 안에서 seed20261117의 random20% 내부 감독 split을 만든다. 감독 interaction과 리뷰는 훈련 입력·순위에서 제거한다. 감독 양성과 전체 observed 밖 음성의 sampled BCE로 학습하며 실제 외부 holdout은 평가에만 쓴다. 추론 컨텍스트는 외부 observed 전체로 만든다.
- 초기 설정은 d64/2 blocks/2 heads/dropout0.2/50 epochs/batch256/lr0.001이다. 학습 가능한 자기 관측·감독 정답·음성이 없으면 실패한다. cold 사용자는 관측 popularity로 추천한다. 최적화된 설정이나 성능 개선 주장은 없다.

세 위치 방식의 공통 초기화와 학습 seed를 맞춘다. 내부 seed와 shuffle seed20261116, 입력·순위·컨텍스트 해시는 manifest와 training.json에 남긴다. `OrderRec.load(path, device)`는 가중치를 복원하며, 같은 리뷰·관측 frame·config로 만든 `OrderContext`에서 점수를 재현한다. optimizer resume는 제공하지 않는다.

이전 최근성 위치 Attention의 랜덤 holdout 하락은 RoPE 결과가 아니다. 실제 데이터 성능과 실행 시간은 "T5 실제 실행 결과"에 있다. 최대 GPU 메모리는 측정하지 않았다.

## 나중에 실행할 명령

"1. 동일 random20% 비교"와 "4. T5"를 2026-11-18에 실행했다. export는 실행하지 않았다. 설치된 Conda 환경에서 실행한다. 새 의존성 설치는 필요하지 않다.

### 1. 동일 random20% 비교

```bash
python3 -m src.new_baselines evaluate \
  --models itemknn tgh1 tgh2 sasrec \
  --embeddings artifacts/item_bge_large_rich.npy \
  --split random --fraction 0.2 --split-seed 0 \
  --device cuda \
  --out runs/new_baselines_s0
```

`--device`는 SASRec과 `order_*` 신경 모델에 적용한다. ItemKNN·TGH는 NumPy/SciPy CPU 계산이다. GPU 실패 시 CPU로 조용히 바꾸지 않는다. CPU에서 실행하려면 명시적으로 `--device cpu`를 사용한다. 모델을 생략하면 기존 네 기준선만 선택되며 RoPE가 자동 추가되지 않는다.

기본 원데이터 경로는 `REC_DATA_DIR` 또는 `~/.cache/kagglehub/competitions/ssu-data-science-amazon-top-k-recommendation`다. `--train PATH`로 다른 로컬 입력을 지정할 수 있다. 데이터가 없으면 실패하며 다운로드하지 않는다.

시간순 비교는 `--split temporal`과 **새 출력 경로**를 사용한다. random 결과와 같은 조건처럼 섞지 않는다. 모델별 실행도 `--models itemknn`처럼 명시할 수 있다.

### 2. 선택한 모델을 전체 train으로 학습해 별도 CSV 생성

아래 `sasrec`은 명령 예시이며, 채택된 최종 모델이라는 뜻이 아니다.

```bash
python3 -m src.new_baselines export \
  --models sasrec \
  --device cuda \
  --out runs/new_baselines_sasrec_full
```

`--users PATH`는 export 대상 `user_id` CSV다. 기본값은 같은 데이터 디렉터리의 `test.csv`. TGH export에는 평가 때와 같은 `--embeddings`를 명시한다. 비교에서 변경한 SASRec 설정은 export에도 동일하게 전달해야 한다. export는 자동 모델 선택·자동 검증 설정 복사를 하지 않는다.

결과는 `runs/new_baselines_sasrec_full/sasrec/submission.csv`다. 기존 루트 `submission.csv`를 교체하거나 Kaggle에 제출하지 않는다.

### 3. 옵션 확인

```bash
python3 -m src.new_baselines --help
```

기본 `--top-k 20 --candidate-k 100`. `--n-users`/`--n-items`는 합성 검사 등 다른 크기의 로컬 입력용이며 대회 실행에서는 기본값을 유지한다. 어떤 사용자에게도 요청한 수만큼 미관측 상품이 없으면 명시적으로 실패한다.

### 4. T5 사용자 저장 순서 RoPE 비교 (2026-11-18 실행 완료)

예약 파일은 `plan/ordering-rope-t5.json`이다. 기존 `cf-candidate-upgrade`의 T5와 별개이며, 그 계획이나 프로세스에 연결하지 않았다. 사용자의 실행 지시를 받아 아래 명령을 실행했다. 정확한 인자와 구현 해시는 예약 JSON에 고정되어 있다.

같은 출력 경로는 이미 존재하므로 다시 실행하려면 새 `--out` 경로가 필요하다.

```bash
python3 -m src.new_baselines evaluate \
  --models order_none order_learned order_rope order_rope_shuffled \
  --split random --fraction 0.2 --split-seed 0 --model-seed 0 \
  --n-users 36043 --n-items 19547 --top-k 20 --candidate-k 100 \
  --hidden-dim 64 --blocks 2 --heads 2 --dropout 0.2 \
  --epochs 50 --batch-size 256 --learning-rate 0.001 \
  --order-radius 128 --order-own-items 64 --order-neighbor-items 64 \
  --device cuda --out runs/ordering_rope_T5_s0
```

리뷰 기본 경로는 같은 데이터 디렉터리의 `train_reviews.jsonl`이다. 필요하면 `--train`과 `--reviews`로 로컬 경로를 명시한다. `--maxlen`은 SASRec 전용이고, 순서 모델의 입력 예산은 `--order-own-items`/`--order-neighbor-items`다. 실행 전에 예약 소스 해시와 로컬 입력을 확인해야 하며, 출력 경로가 존재하면 새 경로를 지정해야 한다.

## 결과 읽기

실행 디렉터리는 반드시 새 경로여야 한다. 기존 디렉터리면 빈 디렉터리도 거부한다. 자동 덮어쓰기·재시작·삭제는 없다. 실패 결과를 완료 결과로 사용하지 않는다.

| 파일 | 내용 |
| --- | --- |
| `manifest.json` | 모든 인자, raw/observed/holdout 해시, 소스 해시, 임베딩 identity, 설치 버전, 프로토콜 차이 |
| `status.json` | `running`/`failed`/`complete`; 완료 확인의 기준 |
| `<model>/predictions.npz` | `users`, `topk`, `candidates`; 행은 users 순서 |
| `<model>/metrics.json`, `comparison.json` | evaluate의 모델별·통합 지표 |
| `export.json`, `<model>/submission.csv` | export 영수증·CSV. 검증/Public 점수는 만들지 않음 |

SASRec과 `order_*`는 추가로 `model.pt`와 `training.json`을 저장한다. SASRec 복원 점수에는 같은 관측 이력이, OrderRec에는 같은 관측·리뷰·순서 설정의 컨텍스트가 필요하다. 체크포인트는 추론 복원용이며 optimizer/RNG resume를 제공하지 않는다.

- `capped_micro_recall = hits / Σ min(|GT_u|, k)`; 현재 대회와 같은 정의다.
- `ndcg`는 정답이 있는 사용자별 NDCG의 평균이다.
- `candidate_oracle_capped_recall = Σ min(|candidates_u ∩ GT_u|, k) / Σ min(|GT_u|, k)`는 후보 집합에서 도달 가능한 상한이며 실제 Top20 점수가 아니다.
- **TGH의 Top20과 Top100은 별도로 생성한다.** ring 예산이 달라 Top100의 앞 20개를 Top20으로 읽으면 안 된다.
- 모델에는 관측 이력만 전달한다. 빈 이력 사용자는 관측 데이터 popularity로 처리하며 동점은 item_id 오름차순이다. 전체 학습 분포와 random/temporal 검증 조건은 구분한다.

이번 도구는 후보·기준선 비교 준비다. 현재 XGBoost/CatBoost 재랭커에 후보를 자동 삽입하지 않는다. 그 결합의 효과는 이후 별도 실험이 필요하다.
