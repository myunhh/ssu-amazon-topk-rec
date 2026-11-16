# GPU 서버 실행 가이드 (RTX 4090, 24GB)

현재 최고 제출은 41번, Public 0.07821이다. **학습은 전부 서버에서 한다.** Mac은 데이터를 묶어 올리는 일만 하고
아무것도 학습하지 않는다.

## 1. 역할

| 위치 | 하는 일 |
|---|---|
| Mac | 서버에 없는 입력을 GitHub Release로 올린다 (1회). 학습 없음 |
| 서버 | 인코더 추론, expert 학습(GPU), 후보 특징 생성, 재랭커(XGBoost bag3 + CatBoost) 재학습, 게이트 판정, 제출 CSV 생성 |

```mermaid
flowchart LR
  M[Mac: Release 업로드<br/>gpu-inputs-v1, gpu-stack-v1] --> S1[서버: setup + 자체 검사]
  S1 --> S2[expert 학습<br/>gpu_run.sh]
  S2 --> S3[재랭커 재학습<br/>gpu_stack.sh validate]
  S3 -->|promote: true| S4[gpu_stack.sh deploy<br/>제출 CSV]
```

**모델을 단순히 키우는 방향은 채택하지 않았다.** 상호작용이 61만 건뿐이라 사용자 Transformer를 넓히거나 깊게 해도
이득이 없었다(d=256은 seed 평균 후 이득 0, 4층은 재랭커에서 −33). 크기는 사전학습 인코더(8B 텍스트 임베더,
so400m 이미지)와 이미지 타워 미세조정에 쓴다. 후보 밖 상품 주입, 그래프 모델, LLM 재랭커는 기존 실험 결과가
반대 방향이라 제외했다. 근거는 `runs/leaderboard_push_20261114/METHOD_REPORT_KO.md`.

Ordering Artifact 사용이 이번 대회에 한해 허용되었다. 먼저 기존 추천기를 그대로 둔 상태에서 순서 특징의 추가 효과를
분리해 확인한다. 실험 근거와 보고서 항목은 `refine-logs/EXPERIMENT_PLAN.md`, 실행 상태는
`refine-logs/EXPERIMENT_TRACKER.md`에 기록한다. 추가 점수와 서버 소요 시간은 아직 측정하지 않았다.

## 2. 준비

### Mac (1회, 완료 여부는 `docs/GPU_VERIFICATION.md` 참고)

```sh
scripts/mac_pack_inputs.sh core                       # 임베딩 3개 (142MB)
scripts/mac_pack_inputs.sh images                     # 상품 이미지 + FashionSigLIP 스냅샷 (1.3GB)
.venv/bin/python -m src.gpu.bundle pack --group stack # 재랭커 입력: 세계 7개 × 101개 특징 (원본 27GB, 업로드 약 19GB)
.venv/bin/python -m src.gpu.bundle pack --group gram  # Content-Gram 입력 (E4용, 0.5GB)
```

`bundle pack`은 중단 후 다시 실행하면 올라간 파일을 건너뛴다. 끝나면 `src/gpu/stack.lock.json`을 커밋한다.

### 서버

필요한 것: `uv`, `gh`(이 저장소 접근 권한으로 로그인), Kaggle 인증(`~/.kaggle/kaggle.json` 또는
`KAGGLE_USERNAME`/`KAGGLE_KEY`, 대회 규칙 동의), 디스크 약 80GB(재랭커 입력 27GB, Qwen3-8B 16GB, 토큰 캐시 6GB,
환경과 모델 캐시), RAM 32GB 이상 권장(CatBoost 학습 시 약 10GB).

```sh
gh repo clone myunhh/ssu-amazon-topk-rec && cd ssu-amazon-topk-rec
scripts/gpu_setup.sh stack            # 환경, 대회 데이터, core 입력, 재랭커 입력, 검증
scripts/gpu_setup.sh images gram      # E2 이미지 arm·E3, E4를 돌릴 때 추가
```

### 기존 환경에서 E1 시작

런처는 활성 Conda가 아니라 저장소의 `.venv/bin/python`을 사용한다. 이 환경에
`requirements-gpu.txt`가 설치되어 있고 core 입력 4개의 해시가 검증되었다면 환경 설치를 반복할 필요 없다.
E1에는 `images`, `gram`, `stack` 입력이 필요 없다.

대회 데이터가 없다면 먼저 Kaggle 대회 페이지에서 참가·규칙 동의를 완료한다.
[API 설정](https://www.kaggle.com/settings/api)에서 발급한 토큰은 채팅이나 명령행에 쓰지 말고
아래 로그인 프롬프트에 입력한다.

```sh
.venv/bin/python -c 'import kagglehub; kagglehub.login(); print(kagglehub.competition_download("ssu-data-science-amazon-top-k-recommendation"))'
```

저장소 루트에서 실행한다. 검증 실패 시 학습을 시작하지 않으며, 성공하면 터미널 연결이 끊겨도 계속 학습한다.
RTX 4090 한 장·CPU 32스레드에서는 seed 5개, 프로세스당 CPU 4스레드로 시작한다.

```sh
mkdir -p runs/gpu_ladder/logs
if .venv/bin/python -m src.gpu.inputs verify --group core &&
   .venv/bin/python -m src.gpu.worlds verify; then
  nohup env CUDA_VISIBLE_DEVICES=0 THREADS=4 SEEDS="0 1 2 3 4" scripts/gpu_run.sh e1 \
    > runs/gpu_ladder/logs/e1.log 2>&1 < /dev/null &
  echo "E1 PID: $!"
fi
```

진행 로그: `tail -F runs/gpu_ladder/logs/gpu_noid_s5_seed0.log runs/gpu_ladder/logs/gpu_mi4_s5_seed0.log`.
MI4 로그는 NoID 학습이 끝난 뒤 생성된다. 전체 실행 오류·최종 보고서는 `runs/gpu_ladder/logs/e1.log`에 남는다.
이 명령은 expert 학습만 한다. 이후 재랭커 검증·제출 CSV 생성에는 완성된
`src/gpu/stack.lock.json`과 `stack` Release 입력이 별도로 필요하다.

`gpu_setup.sh`는 다음을 확인하고 실패하면 멈춘다. 다시 실행하면 끝난 부분은 건너뛴다.

- `src.gpu.worlds verify`: 세계 7개(g1, g2, g3, s0, s1, s2, test)의 분할이 Mac과 비트 단위로 같은지.
- `src.gpu.inputs verify`, `src.gpu.bundle fetch`: 받은 모든 파일의 sha256.
- `src.gpu.ordering verify`: `train_reviews.jsonl`의 sha256, 행 수, 사용자·상품 쌍이 고정 입력과 같은지.
- `src.gpu.stack check` (학습 없음): Mac에서 저장한 XGBoost·CatBoost 모델을 서버가 조립한 s0 특징에 적용해 Mac의
  예측과 같은지, 정답 수 8,931 / 9,001이 재현되는지, Mac의 주력 점수로 내보낸 CSV가 40·41번 파일과 바이트 단위로
  같은지. 이 검사를 통과하면 서버의 특징 조립·평가·내보내기 경로가 Mac과 같다는 뜻이다.

## 3. 대조군 (서버에서 1회)

XGBoost와 CatBoost는 장비가 다르면 결과가 조금 달라진다. 그래서 비교 기준은 Mac의 수치가 아니라 **서버에서 같은
레시피로 다시 학습한 대조군**이다.

```sh
scripts/gpu_stack.sh control          # g1~g3 학습 → s0 예측, CPU 재랭커 학습
```

기대: bag 약 8,931, 혼합 약 9,001에서 수십 개 이내. 크게 다르면 이후 단계를 멈추고 원인을 찾는다.

## 4. 사다리

각 단계는 단독 게이트(expert 자체 점수)와 스택 게이트(재랭커에 넣었을 때)를 차례로 통과해야 다음으로 간다.
단독 점수는 s0 하나만 보지 않는다. s0은 여러 번 선택에 쓰여 약 240개 낙관적이므로 s1/s2를 함께 본다.

### E0. Ordering Artifact 비교

대회 공지가 허용한 저장 순서만 사용한다. 리뷰를 각 world의 관측 `(user,item)`으로 먼저 필터링한 뒤
사용자 첫 등장 순번을 만든다. 다른 사용자의 관측 소비만 집계하고, 검증 정답과 자기 사용자의 소비는 제외한다.
숫자 user ID, 원본 파일의 행 간격, 리뷰 본문은 순서 특징으로 쓰지 않는다.

```sh
.venv/bin/python -m src.gpu.ordering probe --mode observed --worlds s0 s1 s2
.venv/bin/python -m src.gpu.ordering probe --mode shuffled --worlds s0 s1 s2
ORDERING=observed scripts/gpu_stack.sh validate ordering
ORDERING=shuffled scripts/gpu_stack.sh validate ordering_shuffled
.venv/bin/python -m src.gpu.stack compare --label ordering --control ordering_shuffled
```

순서 교란 seed는 20261116, 이웃 반경은 2/8/32/128명으로 고정한다. 반경별 밀도 보정 지지율 4개와
가장 가까운 소비자까지의 역거리 1개를 추가한다. 후보 집합과 기존 101개 특징은 그대로 유지한다.
두 모델은 각각 `control`과 비교한다. 실제 순서 모델은 기존 스택 게이트를 통과하고, 교란 모델보다 bag3·혼합 적중 수가
모두 높을 때만 채택한다. 마지막 비교 명령의 `promote`는 더 엄격한 기존 스택 임계값도 적용한다.
`probe`는 학습 없이 거리별 후보 정밀도와 후보 밖 정답 수를 기록한다. 순서 교란 모델은 배포하지 않는다.
실제 순서와 교란 순서의 비교 조건은 수동 채택 조건이다. 자동 deploy 게이트는 지정한 `CONTROL`과의 비교를 검사한다.

사용자 짝·홀 비교는 독립 분할 검증이 아니다. 같은 s0를 반복 사용한 선택 편향과 이웃 사용자 간 상관을 보고서에 적는다.
기존 101개 특징의 보정 방식은 이번 변경으로 새로 검증되는 것이 아니다.

```sh
# 위 조건을 확인한 뒤에만 실행한다. 실패한 comparison이나 다른 특징 레시피는 deploy가 거부한다.
ORDERING=observed scripts/gpu_stack.sh deploy ordering
```

E1은 순서 특징 없이 먼저 비교한다. E0와 E1이 통과하면 다음 명령으로 결합 효과만 따로 확인한다.

```sh
CONTROL=e1 ORDERING=observed NOID=gpu_noid_s5 MI4=gpu_mi4_s5 scripts/gpu_stack.sh validate e1_ordering
CONTROL=e1 ORDERING=observed NOID=gpu_noid_s5 MI4=gpu_mi4_s5 scripts/gpu_stack.sh deploy e1_ordering
```

결합 모델의 ordering 효과는 같은 NOID·MI4·GRAM을 사용하는 대조군과 비교한다. plain `control`과 비교하면 expert 교체 효과가 섞인다.

최종 보고서에는 미사용·실제 순서·교란 순서의 결과를 모두 남긴다. 저장 순서가 바뀌면 사라질 수 있는
데이터셋 종속 신호이며, 다른 도메인에서의 일반화 이득으로 주장하지 않는다.

### E1. 기존 expert 2종의 5-seed 앙상블

현재 재랭커의 NoID·MI4 특징은 seed 하나로 만든 것이다. 같은 레시피를 5 seed로 학습해 점수를 평균한다.

```sh
scripts/gpu_run.sh e1                      # gpu_noid_s5 (29 epoch), gpu_mi4_s5 (8 epoch), 세계 7개
NOID=gpu_noid_s5 MI4=gpu_mi4_s5 scripts/gpu_stack.sh validate e1
```

| 단독 게이트 | 기준 |
|---|---|
| 이식 확인 | `gpu_noid_s5`의 s0 seed별 정답이 약 6,150~6,450 밖이면 이식 오류 |
| NoID | 앙상블 s0 ≥ 6,600, s1 ≥ 6,300, s2 ≥ 6,330 |
| MI4 | 앙상블 s0 ≥ 6,346 |

선택: cosine+EMA 긴 학습.

```sh
scripts/gpu_run.sh e1-long 40              # s0·s1만
scripts/gpu_run.sh e1-long 80              # 40과 80 중 s0·s1 합이 큰 쪽을
scripts/gpu_run.sh e1-long 80 all          # 세계 7개로 확장
NOID=gpu_noid_long_e80 MI4=gpu_mi4_s5 scripts/gpu_stack.sh validate e1_long
```

`gpu_noid_s5` 대비 s0, s1이 모두 오를 때만 채택한다. E3는 어느 쪽을 채택하든 `gpu_noid_s5` 체크포인트에서 시작한다.

예상 시간(추정): `gpu_noid_s5` 약 70분, `gpu_mi4_s5` 약 25분, 긴 학습 전체 약 3시간. 프로세스당 VRAM 2GB 미만.
학습 루프가 CPU 바운드라 seed 5개를 병렬 프로세스로 돌린다(`THREADS`, `SEEDS` 환경변수로 조절).

### E2. 더 큰 고정 인코더

```sh
scripts/gpu_run.sh e2-encode               # Qwen3-Embedding-8B(1024차원 MRL), SigLIP2-so400m-384
scripts/gpu_run.sh e2 qwen                 # 텍스트만 교체, s0·s1
scripts/gpu_run.sh e2 so400m               # 이미지 추가, s0·s1
scripts/gpu_run.sh e2 both                 # 둘 중 하나라도 통과했을 때만
scripts/gpu_run.sh e2 <통과한 arm> all
NOID=gpu_noid_<arm> MI4=gpu_mi4_s5 scripts/gpu_stack.sh validate e2
```

단독 게이트: `gpu_noid_s5` 앙상블 대비 s0 ≥ +150, s1 ≥ +100. 미달이면 고정 인코더 교체는 여기서 끝낸다.
Qwen3-8B는 fp16 가중치 약 15GB다. 메모리 부족이면 `src.gpu.encode_text`를 `--batch`를 줄여 직접 실행하거나 4B
(`Qwen/Qwen3-Embedding-4B@5cf2132abc99cad020ac570b19d031efec650f2b`)를 쓴다.

### E3. FashionSigLIP 이미지 타워 부분 미세조정

마지막 2개 블록과 풀링 헤드(약 2,126만 파라미터)를 추천 목적함수로 학습한다. E1의 `gpu_noid_s5` 체크포인트에서 시작한다.

```sh
scripts/gpu_run.sh e3-cache                # 토큰 캐시 5.9GB, 원본 임베딩 재현 검사 포함
scripts/gpu_run.sh e3 8                    # s0·s1, seed 0 1 2, epoch마다 EMA 점수 기록
scripts/gpu_run.sh e3 <고른 epoch> all     # 로그에서 고른 epoch 수로 세계 7개 재학습
NOID=gpu_noid_ft_e<epoch> MI4=gpu_mi4_s5 scripts/gpu_stack.sh validate e3
```

| 게이트 | 기준 |
|---|---|
| step-0 일치(자동) | 학습 전 정답 수(float32로 계산)가 E1의 같은 seed와 ±10 이내. 벗어나면 즉시 중단. 로그의 `step0_hits_train_precision`은 bf16 값으로 참고용 |
| VRAM(자동) | 20 step 후 최대 21GiB 초과 시 중단. `FT_TOKENS_ON_CPU=1 scripts/gpu_run.sh e3 …`로 재실행하고, 그래도 넘으면 `FT_GRAD_ITEMS=384`를 더한다(레시피가 달라지므로 expert 이름이 `gpu_noid_ft_e<epoch>_g384`가 된다) |
| 단독 | 같은 3 seed의 E1 대비 s0 ≥ +200, s1 ≥ +150 |

s0만 오르고 s1이 따라오지 않으면 과적합이므로 중단한다. 예상(추정): 세계당 약 50분.

### E4. 새 이미지 임베딩으로 Content-Gram 재구성

Content-Gram은 지금까지 가장 큰 단일 이득(+114)을 낸 특징군이다. E2 이미지 임베딩이 있을 때만 한다.
`scripts/gpu_setup.sh gram`이 먼저 필요하다. 닫힌 해라서 GPU는 쓰지 않는다(세계당 약 2분, RAM 약 10GB).

```sh
.venv/bin/python -m src.gpu.gram_swap --image artifacts/gpu/item_image_siglip2_so400m.npy --tag so400m --worlds g1 g2 g3 s0
GRAM=runs/gpu_ladder/gram_so400m scripts/gpu_stack.sh validate gram_so400m
# 게이트 통과 후 배포 전에 나머지 세계의 특징을 만든다
.venv/bin/python -m src.gpu.gram_swap --image artifacts/gpu/item_image_siglip2_so400m.npy --tag so400m --worlds s1 s2 test
```

이미지 가중치는 조정 대상이 아니다. 새 Gram의 평균 질량을 원본과 같게 자동으로 맞춘다.

## 5. 스택 게이트와 제출 파일

`scripts/gpu_stack.sh validate LABEL`은 교체할 expert의 특징을 만들고(`src.gpu.emit`), g1~g3로 재랭커를 학습해 s0을
예측한 뒤 대조군과 사용자 단위로 비교한다.

| 스택 게이트 (`src.gpu.stack compare`) | 기준 |
|---|---|
| XGBoost bag3 | 대조군 대비 ≥ +40 |
| seed별 | 세 seed 모두 ≥ −10 |
| 사용자 짝·홀 | 둘 다 ≥ 0 |
| CatBoost 50:50 혼합 | 대조군 대비 ≥ +30 |

`"promote": true`일 때만 배포한다. `deploy`는 `require-promotion`으로 완료된 검증 결과와 특징 레시피를 확인한 뒤
학습을 시작한다. 다음 단계는 직전에 통과한 스택을 대조군으로 삼으며, validate와 deploy에 같은 `CONTROL`을 지정한다
(`CONTROL=e1 NOID=… scripts/gpu_stack.sh validate e2`).

```sh
NOID=gpu_noid_s5 MI4=gpu_mi4_s5 scripts/gpu_stack.sh deploy e1    # s0·s1·s2 학습 → test 예측
scripts/gpu_push_results.sh e1                                     # 선택: CSV와 보고서를 Release gpu-results로
```

`deploy`는 `submissions/e1_rank111.csv`(순위 결합 1:1:1)와 `submissions/e1_rank411.csv`(4:1:1, 41번과 같은 방식)를
만든다. 제출은 직접 한다. 한 번에 한 가지만 바꿔 제출해야 원인을 알 수 있다.

## 6. 지켜야 할 것

- `src/gpu/` 밖의 기존 `src/*.py`는 수정하지 않는다. `stack check`의 재현 검사가 깨진다.
- `gpu_setup.sh`, `gpu_run.sh`, `gpu_stack.sh`는 Mac에서 실행하면 학습·설치 전에 종료한다. CUDA가 없으면 expert 학습을 시작하지 않는다.
- expert 하나의 세계 7개는 반드시 같은 장비에서 학습한다.
- 한 번의 학습 안에서 s0 점수가 가장 좋은 epoch를 고르지 않는다. 모든 세계가 마지막 epoch 가중치를 쓴다. 긴 학습의
  총 epoch(40/80)와 E3의 epoch 수는 s0·s1로 한 번 정해 고정하는 레시피 선택이다. 이 선택 때문에 s0 스택 점수가
  낙관적일 수 있으므로 s1/s2 단독 점수와 실제 제출로 확인한다.
- Amazon Reviews 2023으로 학습된 체크포인트(BLaIR 등)는 쓰지 않는다. 원본 상호작용 데이터 사용 금지 규칙과 충돌한다.
- 게이트 수치는 결과를 보기 전에 정했다. 결과를 본 뒤 낮추지 않는다.

## 7. 검증 범위

`docs/GPU_VERIFICATION.md`에 Mac에서 실제로 확인한 항목과 확인하지 못한 항목을 적었다.
