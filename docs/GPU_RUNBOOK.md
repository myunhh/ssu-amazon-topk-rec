# GPU 사다리 실행 가이드 (24GB VRAM)

현재 최고 제출은 41번, Public 0.07821이다. 이 문서는 24GB CUDA 장비에서 신경망 expert를 학습·추론하고,
그 결과를 Mac의 기존 재랭커에 넣어 새 제출 파일을 만드는 절차다.

## 1. 무엇을 GPU로 돌리는가

| 구분 | 실행 위치 | 이유 |
|---|---|---|
| 인코더 추론, expert 학습·전체 상품 점수 추론 (`src/gpu/train_frozen`, `train_ft`, `encode_*`, `token_cache`) | GPU 장비 | 여기만 GPU가 필요하다 |
| 후보 행 특징 생성(`emit`), XGBoost bag3 + CatBoost 재학습, CSV 내보내기 | Mac | 한 번에 약 25분인 CPU 작업이고, 필요한 캐시 26GB(세계 7개 × 101개 특징)와 해시로 잠긴 기존 코드가 Mac에 있다 |

두 장비 사이로는 작은 파일만 오간다. 모두 이 비공개 저장소의 GitHub Release 자산이다.

```mermaid
flowchart LR
  M1[Mac: 입력 묶음<br/>gpu-inputs-v1] --> G[GPU: 학습·추론<br/>factor 파일]
  G --> R[Release gpu-results]
  R --> M2[Mac: emit → 재랭커 → 게이트]
  M2 --> C[제출 CSV]
```

**모델을 단순히 키우는 방향은 채택하지 않았다.** 상호작용이 61만 건뿐이라 사용자 Transformer를 넓히거나 깊게 해도
이득이 없었다(d=256은 seed 평균 후 이득 0, 4층은 재랭커에서 −33). 크기는 사전학습 인코더(8B 텍스트 임베더,
so400m 이미지)와 이미지 타워 미세조정에 쓴다. 후보 밖 상품 주입, 그래프 모델, GPU GBDT, LLM 재랭커는 기존 실험
결과가 반대 방향이라 제외했다. 근거는 `runs/leaderboard_push_20261114/METHOD_REPORT_KO.md`.

기대치(측정값 아님): 사다리 전체가 로컬 주력 기준 +50~+120 정답, Public으로는 대략 +0.0002~+0.0007.
큰 도약이 아니라 근소한 우위를 넓히는 작업이다.

## 2. 준비

### Mac (1회, 이미 수행했다면 생략)

```sh
scripts/mac_pack_inputs.sh core     # 임베딩 3개 (~135MB): E1, E2 텍스트
scripts/mac_pack_inputs.sh images   # 상품 이미지 + FashionSigLIP 스냅샷 (~1.3GB): E2 이미지, E3
```

### GPU 장비

필요한 것: `uv`, `gh`(이 저장소 접근 권한으로 로그인), Kaggle 인증(`~/.kaggle/kaggle.json` 또는
`KAGGLE_USERNAME`/`KAGGLE_KEY`, 대회 규칙 동의), 디스크 약 40GB(Qwen3-8B 16GB, 토큰 캐시 6GB 포함).

```sh
gh repo clone <owner>/<repo> && cd <repo>
scripts/gpu_setup.sh            # 환경, 대회 데이터, core 입력, 검증
scripts/gpu_setup.sh images     # E2 이미지 arm과 E3를 돌릴 때 추가
```

`gpu_setup.sh`는 두 가지를 확인하고 실패하면 멈춘다.

- `python -m src.gpu.worlds verify`: 7개 세계(g1, g2, g3, s0, s1, s2, test)의 분할이 Mac과 비트 단위로 같은지
  (`src/gpu/worlds.lock.json`). 다르면 pandas/numpy 버전을 Mac(pandas 3.1, numpy 2.5)에 맞춘다.
- `python -m src.gpu.inputs verify`: 받은 입력 파일의 sha256 (`src/gpu/inputs.lock.json`).

## 3. 사다리

각 단계는 게이트를 통과해야 다음으로 간다. 단독 게이트는 GPU 장비에서, 스택 게이트는 Mac에서 본다.
단독 점수는 s0 하나만 보지 않는다. s0은 여러 번 선택에 쓰여 약 240개 낙관적이므로 s1/s2를 함께 본다.

### E1. 기존 expert 2종의 5-seed 앙상블 (먼저 실행)

현재 재랭커의 NoID·MI4 특징은 seed 하나로 만든 것이다. 같은 레시피를 5 seed로 학습해 점수를 평균한다.

```sh
scripts/gpu_run.sh e1                      # gpu_noid_s5 (29 epoch), gpu_mi4_s5 (8 epoch), 세계 7개
scripts/gpu_run.sh e1-long 40              # 선택: cosine+EMA 긴 학습, s0·s1만
scripts/gpu_run.sh e1-long 80              #   40과 80 중 s0·s1 합이 큰 쪽을
scripts/gpu_run.sh e1-long 80 all          #   세계 7개로 확장
scripts/gpu_push_factors.sh gpu_noid_s5 gpu_mi4_s5
```

| 게이트 | 기준 |
|---|---|
| 이식 확인 | `gpu_noid_s5`의 s0 seed별 정답이 약 6,150~6,450 밖이면 이식 오류 |
| NoID 단독 | 앙상블 s0 ≥ 6,600, s1 ≥ 6,300, s2 ≥ 6,330 |
| MI4 단독 | 앙상블 s0 ≥ 6,346 |
| 긴 학습 채택 | `gpu_noid_s5` 대비 s0, s1 모두 상승할 때만 |

예상 시간(추정): `gpu_noid_s5` 약 70분, `gpu_mi4_s5` 약 25분, 긴 학습 전체 약 3시간. 프로세스당 VRAM 2GB 미만.
학습 루프가 CPU 바운드라 seed 5개를 병렬 프로세스로 돌린다(`THREADS`, `SEEDS` 환경변수로 조절).

긴 학습을 채택하면 이후 전송·특징 생성·스택 명령에서 `gpu_noid_s5` 자리에 `gpu_noid_long_e<N>`을 쓴다
(`gpu_push_factors.sh`, `emit --expert`, `NOID=runs/gpu_ladder/gpu_noid_long_e<N>/features`). E3는 어느 쪽을 채택하든
`gpu_noid_s5` 체크포인트에서 시작한다.

### E2. 더 큰 고정 인코더

```sh
scripts/gpu_run.sh e2-encode               # Qwen3-Embedding-8B(1024차원 MRL), SigLIP2-so400m-384
scripts/gpu_run.sh e2 qwen                 # 텍스트만 교체, s0·s1
scripts/gpu_run.sh e2 so400m               # 이미지 추가, s0·s1
scripts/gpu_run.sh e2 both                 # 둘 중 하나라도 통과했을 때만
scripts/gpu_run.sh e2 <통과한 arm> all
scripts/gpu_push_factors.sh gpu_noid_<arm> --embeddings
```

게이트: `gpu_noid_s5` 앙상블 대비 s0 ≥ +150, s1 ≥ +100. 미달이면 고정 인코더 교체는 여기서 끝낸다.
Qwen3-8B는 fp16 가중치 약 15GB다. 메모리 부족이면 `--batch`를 줄이거나 4B
(`Qwen/Qwen3-Embedding-4B@5cf2132abc99cad020ac570b19d031efec650f2b`)로 직접 실행한다.

### E3. FashionSigLIP 이미지 타워 부분 미세조정

마지막 2개 블록과 풀링 헤드(약 2,126만 파라미터)를 추천 목적함수로 학습한다. E1의 `gpu_noid_s5` 체크포인트에서
시작하므로 E1이 같은 장비에 있어야 한다.

```sh
scripts/gpu_run.sh e3-cache                # 토큰 캐시 5.9GB, 원본 임베딩 재현 검사 포함
scripts/gpu_run.sh e3 8                    # s0·s1, seed 0 1 2, epoch마다 EMA 점수 기록
scripts/gpu_run.sh e3 <고른 epoch> all     # 로그에서 고른 epoch 수로 세계 7개 재학습
scripts/gpu_push_factors.sh gpu_noid_ft_e<epoch>
```

| 게이트 | 기준 |
|---|---|
| step-0 일치(자동) | 학습 전 정답 수(float32로 계산)가 E1의 같은 seed와 ±10 이내. 벗어나면 즉시 중단. 로그의 `step0_hits_train_precision`은 bf16 값으로 참고용 |
| VRAM(자동) | 20 step 후 최대 21GiB 초과 시 중단. `FT_TOKENS_ON_CPU=1 scripts/gpu_run.sh e3 …`로 재실행하고, 그래도 넘으면 `FT_GRAD_ITEMS=384`를 더한다(레시피가 달라지므로 expert 이름이 `gpu_noid_ft_e<epoch>_g384`가 된다) |
| 단독 | 같은 3 seed의 E1 대비 s0 ≥ +200, s1 ≥ +150 |

s0만 오르고 s1이 따라오지 않으면 과적합이므로 중단한다. 예상(추정): 4090에서 세계당 약 50분.

### E4. 새 이미지 임베딩으로 Content-Gram 재구성 (Mac)

Content-Gram은 지금까지 가장 큰 단일 이득(+114)을 낸 특징군이다. E2 이미지 임베딩이 있을 때만 한다.

```sh
export DYLD_LIBRARY_PATH=$PWD/.venv/lib/python3.13/site-packages/torch/lib   # Mac에서 lightgbm/xgboost가 쓰는 libomp
scripts/mac_fetch_factors.sh --embeddings
.venv/bin/python -m src.gpu.gram_swap --image artifacts/gpu/item_image_siglip2_so400m.npy --tag so400m --worlds g1 g2 g3 s0
GRAM=runs/gpu_ladder/gram_so400m scripts/mac_stack.sh validate gram_so400m
# 게이트 통과 후 배포: 나머지 세계의 Gram 특징을 만든 뒤 deploy
.venv/bin/python -m src.gpu.gram_swap --image artifacts/gpu/item_image_siglip2_so400m.npy --tag so400m --worlds s1 s2 test
GRAM=runs/gpu_ladder/gram_so400m scripts/mac_stack.sh deploy gram_so400m
```

이미지 가중치는 조정 대상이 아니다. 새 Gram의 평균 질량을 원본과 같게 자동으로 맞춘다.

## 4. Mac: 특징 생성, 재랭커, 제출 파일

Mac의 `src.gpu.emit`, `src.gpu.compare`, `src.gpu.gram_swap`은 lightgbm/xgboost를 불러오므로 셸마다 한 번
`DYLD_LIBRARY_PATH`를 설정한다(`mac_stack.sh`는 스스로 설정한다).

```sh
export DYLD_LIBRARY_PATH=$PWD/.venv/lib/python3.13/site-packages/torch/lib
scripts/mac_fetch_factors.sh gpu_noid_s5 gpu_mi4_s5
.venv/bin/python -m src.gpu.emit --expert gpu_noid_s5 --worlds g1 g2 g3 s0
.venv/bin/python -m src.gpu.emit --expert gpu_mi4_s5 --worlds g1 g2 g3 s0
NOID=runs/gpu_ladder/gpu_noid_s5/features MI4=runs/gpu_ladder/gpu_mi4_s5/features scripts/mac_stack.sh validate e1
```

`emit`은 GPU 장비가 기록한 분할 해시와 정답 수를 다시 확인한다. `mac_stack.sh validate`는 g1~g3로 학습해 s0을
예측하고, 101개 특징 주력 모델(bag 8,931 / 혼합 9,001)과 사용자 단위로 비교한다.

| 스택 게이트 (`src.gpu.compare`) | 기준 |
|---|---|
| XGBoost bag3 | 대조군 대비 ≥ +40 |
| seed별 | 세 seed 모두 ≥ −10 |
| 사용자 짝·홀 | 둘 다 ≥ 0 |
| CatBoost 50:50 혼합 | 대조군 대비 ≥ +30 |

`promote: true`일 때만 배포 학습을 한다. 이후 단계는 직전 통과 스택을 대조군으로 삼는다.

```sh
export DYLD_LIBRARY_PATH=$PWD/.venv/lib/python3.13/site-packages/torch/lib
.venv/bin/python -m src.gpu.compare --label e2 --variant e2_50 --control e1 --control-variant e1_50
```

배포:

```sh
export DYLD_LIBRARY_PATH=$PWD/.venv/lib/python3.13/site-packages/torch/lib
.venv/bin/python -m src.gpu.emit --expert gpu_noid_s5 --worlds s1 s2 test
.venv/bin/python -m src.gpu.emit --expert gpu_mi4_s5 --worlds s1 s2 test
NOID=runs/gpu_ladder/gpu_noid_s5/features MI4=runs/gpu_ladder/gpu_mi4_s5/features scripts/mac_stack.sh deploy e1
```

`deploy`는 s0·s1·s2로 학습해 test를 예측하고 `submissions/`에 CSV 두 개를 만든다: 순위 결합 1:1:1과
4:1:1(41번과 같은 방식). 제출은 직접 한다. 한 번에 한 가지만 바꿔 제출해야 원인을 알 수 있다.

## 5. 지켜야 할 것

- `src/gpu/` 밖의 기존 `src/*.py`는 수정하지 않는다. 해시로 잠긴 캐시가 전부 무효가 된다.
- expert 하나의 세계 7개는 반드시 같은 장비에서 학습한다. MPS와 CUDA 결과를 섞지 않는다.
- 한 번의 학습 안에서 s0 점수가 가장 좋은 epoch를 고르지 않는다. 모든 세계가 마지막 epoch 가중치를 쓴다. 긴 학습의
  총 epoch(40/80)와 E3의 epoch 수는 s0·s1로 한 번 정해 고정하는 레시피 선택이다. 이 선택 때문에 s0 스택 점수가
  낙관적일 수 있으므로 s1/s2 단독 점수와 실제 제출로 확인한다.
- Amazon Reviews 2023으로 학습된 체크포인트(BLaIR 등)는 쓰지 않는다. 원본 상호작용 데이터 사용 금지 규칙과 충돌한다.
- 게이트 수치는 GPU 결과를 보기 전에 정했다. 결과를 본 뒤 낮추지 않는다.

## 6. 검증 범위

`docs/GPU_VERIFICATION.md`에 Mac에서 실제로 확인한 항목과 확인하지 못한 항목을 적었다.
