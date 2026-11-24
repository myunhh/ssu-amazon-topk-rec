# GPU 서버 실행 가이드 (Linux CUDA, Conda)

사용자 보고 최고 Public 점수는 **0.08890**이며, 파일은 `runs/cf_candidate_upgrade/cases/final/results/order_observed/bag3_main.csv`다.
같은 실행의 `runs/cf_candidate_upgrade/submission.csv`는 `bag3_full.csv`와 동일한 **0.08029** 파일이다.
현재 경로는 **Linux CUDA 서버 한 대에서 원데이터 준비·학습·검증·추론을 모두 수행**한다.
Mac 전송, GitHub Release 입력, 과거 체크포인트와 제출 CSV는 필요하지 않다.

서버 런처는 활성 Conda 환경의 `$CONDA_PREFIX/bin/python`을 사용한다. 현재 확인한 장비는 GB10 ARM64이며,
환경 검증 결과는 `docs/GPU_VERIFICATION.md`에 기록한다. 아래 기존 RTX 4090 시간 추정은 GB10 측정값이 아니다.

기존 제출본은 루트 `submission.csv`와 `submissions/ordering_rank411.csv`이며 Public 0.07931을 보존한다.
후보 확장 실험의 사전 승격 기준은 `order` 전체 블렌드에서 통과했다. 최고 점수를 받은 파일은 같은 후보에 주력 모델만 적용한 결과다.
두 결과 모두 보존했다. 도구로 업로드하거나 루트 제출본을 교체하지 않았다.

## 완료한 후보 확장 실험과 tmux 재개

새 실험은 기존 0.07931 제출본을 보존한다. Qwen이나 새 공개 가중치를 받지 않는다.
기존 후보와 NoID·MI4 Top50, 관측 리뷰 순서 이웃 Top50의 조합을 재학습해 비교했다.
최종 선택은 Ordering 이웃 후보만 추가한 `order`다. 아래 명령은 상태 확인·동일 실행 재개용이며 제출을 위해 다시 돌릴 필요는 없다.
설계와 승격 조건은 `plan/cf-candidate-upgrade.md`, 결과는 `docs/GPU_VERIFICATION.md`에 있다.

```sh
runs/cf_candidate_upgrade/execution/scripts/cf_candidate_run.sh start
runs/cf_candidate_upgrade/execution/scripts/cf_candidate_run.sh status
tmux attach -t cf-candidate-upgrade
```

`start`는 detached 세션을 만들며 중복 실행을 거부한다. 터미널 연결 종료는 학습을 중단하지 않는다.
서버 재부팅은 tmux를 종료한다. 같은 명령으로 다시 시작하면 저장한 epoch checkpoint에서 재개하고,
사라진 전용 tmpfs 특징은 다시 만든다. 소스·입력이 바뀐 resume은 거부한다.
현재 실행은 `execution/`의 동결 소스 workspace에서 재개한다. 이후 추가된 `src/new_baselines`와 분리하며,
기존 protocol의 소스·입력 해시 검사를 그대로 적용한다. 출력은 원래 `runs/cf_candidate_upgrade/`에 남는다.

- 로그와 진행 상태는 `runs/cf_candidate_upgrade/run.log`, `status.json`에 기록한다.
- dev와 확인용 outer, 최종 학습은 서로 다른 관측 데이터와 모델을 사용한다.
- `selection.json`은 dev 선택, `comparison.json`은 새 확인 split까지 포함한 판정이다.
- 새 파일은 `runs/cf_candidate_upgrade/submission.csv`이며 제출 validator가 `OK`를 반환했다.
- `export.json`은 `promoted`, `uploaded=false`다. 이는 내부 검증 판정이며 Kaggle 점수 개선을 뜻하지 않는다.
- 모델·CSV·per-user hits·해시는 영구 보존한다. 완료 outer의 재생성 가능한 대형 배열만 정리하고 목록을 남긴다.

학습 중인 source snapshot은 수정하지 않는다. 현재 실행 여부와 완료·실패는 `status.json`으로 구분한다.
이전 실행의 입력을 재사용할 때 `cases/<name>/data*`와 root의 `evaluation/<name>.csv`는 하나의 분할 묶음이다.
둘 중 하나만 옮기지 않는다. 정답은 학습 workspace 밖에 유지하고, raw hash·고정 seed로 재구성한 관측/정답의
전체 CSV hash가 보존본과 일치하는지 학습 전에 확인한다. 이번 누락 복원 증거는 `evaluation_recovery.json`에 있다.

## 1. 실행 경로

`run_pipeline.sh`는 기존 모델 함수를 순서대로 호출한다. 101열 대조군을 만든 뒤 E0·E1을 비교하고,
고정 게이트를 통과한 구성 중 검증 혼합 적중 수가 가장 높은 모델로 `submission.csv`를 생성한다.
통과한 개선 모델이 없으면 대조군을 사용한다. Kaggle 제출과 GitHub 업로드는 자동 실행하지 않는다.

**모델을 단순히 키우는 방향은 채택하지 않았다.** 상호작용이 61만 건뿐이라 사용자 Transformer를 넓히거나 깊게 해도
이득이 없었다(d=256은 seed 평균 후 이득 0, 4층은 재랭커에서 −33). 크기는 사전학습 인코더(8B 텍스트 임베더,
so400m 이미지)와 이미지 타워 미세조정에 쓴다. 후보 밖 상품 주입, 그래프 모델, LLM 재랭커는 기존 실험 결과가
반대 방향이라 제외했다. 근거는 `runs/leaderboard_push_20261114/METHOD_REPORT_KO.md`.

Ordering Artifact 사용이 이번 대회에 한해 허용되었다. 실험 근거와 보고서 항목은
`refine-logs/EXPERIMENT_PLAN.md`를 참고한다. 실제 비교는 `runs/gpu_ladder/stack/*/validation/compare_*.json`,
최종 선택은 `runs/gpu_ladder/pipeline/selection.json`에 기록한다.

## 2. 현재 Conda 환경에서 실행

현재 서버는 Conda `base`, Python 3.13.9, torch 2.14.1+cu130을 사용한다. 이미 환경 설치와 CUDA 검증을
끝냈으므로 설치를 반복하지 않는다. 처음 설정하는 서버에서만 `scripts/gpu_setup.sh --env-only`를 실행한다.
인자 없는 `scripts/gpu_setup.sh`는 환경 설치에 이어 원데이터 다운로드와 인코더 특징 생성까지 수행한다.
기존 `stack`, `images`, `gram` 입력 그룹 인자는 더 이상 사용하지 않는다.

```sh
cd /home/yhmin/ssu-amazon-topk-rec
conda activate base
./run_pipeline.sh
```

이 명령은 아래 모든 단계를 실행하며 마지막에 제출 형식·cohort·중복·상품 범위·관측 이력을 검증한다.
단계별 재실행은 해당 이름을 인자로 넘긴다. 앞 단계의 입력이 있어야 한다.

| 순서 | 명령 | 수행 내용 |
|---|---|---|
| 1 | `./run_pipeline.sh prepare` | Kaggle 데이터, MiniLM/BGE/CLIP/FashionSigLIP 다운로드·인코딩 |
| 2 | `./run_pipeline.sh base` | 기본 attention 10-seed 검증·전체 학습, 리뷰 평균 벡터 |
| 3 | `./run_pipeline.sh frames` | g1~g3, s0~s3, test의 기존 후보·45열 특징 |
| 4 | `./run_pipeline.sh features` | joint20, Fashion Gram7, cross13, launch8 |
| 5 | `./run_pipeline.sh experts` | 기존 seed0 NoID·MI4 특징 각4열 |
| 6 | `./run_pipeline.sh legacy` | review/time attention, legacy XGB bag, count0.8 추론 |
| 7 | `./run_pipeline.sh control` | 대조군 XGB 3-seed + CatBoost 검증 |
| 8 | `./run_pipeline.sh improve` | E0 실제/교란 순서, E1 5-seed, 통과 시 결합 비교와 최종 선택 |
| 9 | `./run_pipeline.sh submit` | 선택 모델 deployment 학습·추론, rank411을 `submission.csv`로 저장·검증 |

Kaggle 최초 다운로드에는 인증과 대회 규칙 동의가 필요하다. 기존 인증이나 데이터 캐시가 있으면 로그인은
반복하지 않는다. 인증이 없는 서버에서는 토큰을 채팅·명령행에 노출하지 말고 다음 프롬프트를 사용한다.

```sh
python -c 'import kagglehub; kagglehub.login()'
```

### 복원한 전처리와 대조군

과거 일부 생성 코드·설정이 저장소에 없으므로 과거 점수나 파일 해시의 완전 재현을 주장하지 않는다.

- 리뷰: 비어 있지 않은 `title`, `text`를 개행으로 연결한다. MiniLM max length 256, L2 정규화, float16이며
  `(user,item)`이 train의 615,942개 상호작용과 정확히 일치하는지 확인한다.
- 기본 이미지: 제공된 MAIN 이미지에 `sentence-transformers/clip-ViT-B-32`의 표준 전처리를 적용한다.
  성공한 행을 정규화하고 결측 행은 재정규화하지 않은 평균 벡터로 채운다. FashionSigLIP의 결측 행은 기존 방식대로 0이다.
- 기본 attention: text+category, d128·2층·4head, dropout/mask 0.2, max_len64, batch256, views2,
  AdamW lr0.001·wd0.01, seed0~9. s0는 random20%·최대60 epoch·patience5이고,
  다른 검증 세계는 각 seed의 선택 epoch를 재사용한다. 전체 데이터 모델은 기존 기록대로 7 epoch다.
- seed0 NoID는 s0 최대30/나머지29 epoch, MI4-ID는 s0 최대12/나머지8 epoch인 기존 레시피다.
- 재랭커는 45+20+36=101열, XGB 1500 rounds·3 seed, CatBoost 1000 iterations, 확률 50:50 혼합이다.
  최종 추론은 legacy 두 점수와 사용자 내 순위를 4:1:1로 결합하고 기존 count 보정·calibration·edge boost를 적용한다.

공개 인코더 revision과 입력·출력 해시는 `*.prepare.json` 및 기존 Fashion manifest에 남는다.
기존 `worlds.lock.json`, `ordering.lock.json`은 변경하지 않는다. 새로 만든 입력에 과거 `inputs.lock.json`이나
과거 모델·CSV가 필요한 `stack check`를 적용하지 않는다. 실제 학습의 spec/completion과 제출 validator로 검증한다.

### 저장 공간과 재실행

후보 배열·모델·인코더 캐시가 크다. 현재 디스크 여유만으로 중복 중간 파일을 모두 보관할 수 없어
전용 `/dev/shm/amazon-topk-*`에 내부 검증 세계, 중복 joint 입력, 임시 pickle을 둔다.
경로는 `runs/gpu_ladder/pipeline/scratch.json`에 기록한다. tmpfs는 RAM을 사용하며 재부팅하면 사라진다.
최종 test 모델, deployment 예측과 CSV는 디스크에 남긴다. 이 설정에서 중간 단계 재개는 scratch가 남아 있을 때 가능하다.

지속 저장소가 충분하면 첫 실행 때 `./run_pipeline.sh --scratch /large-disk/new-amazon-cache`를 지정한다.
기존 실행의 scratch를 중간에 다른 경로로 바꾸지 않는다. 작업 전 여유 공간을 확인하며 사용자 파일을 지우지 않는다.
캐시 해시나 학습 설정이 달라지면 조용히 덮어쓰지 않고 중단한다. 동시에 두 전체 pipeline을 실행하지 않는다.

로그는 `runs/gpu_ladder/pipeline/logs/`, E1 seed 로그는 `runs/gpu_ladder/logs/`에 남는다.
선택 근거는 `selection.json`, 최종 CSV 검증 결과는 `submission.json`이며 둘 다 pipeline 디렉터리에 있다.
기본 attention은 최대 5개 seed 프로세스를 병렬 실행한다. `--parallel-seeds 1`로 순차 실행할 수 있다.
이 옵션은 초기 attention/legacy에 적용되며 E1은 기존 5-seed 런처를 사용한다.

### 처음 환경을 설치하는 경우

공유 base의 Streamlit 1.51.0은 pandas 3.x와 충돌한다. 이 서버는 Streamlit 1.56.0과 Bottleneck 1.6.1로
호환성을 확인했다. setup은 공식 cu130 인덱스에서 PyTorch를 설치하고 `pip check`와 CUDA 행렬곱·역전파를 검사한다.
NVIDIA ARM cuSPARSELt wheel의 내부 `sbsa` 태그 오류는 `scripts/gpu_repair_wheel.py`가 표준 wheel 도구로
`aarch64` 태그와 RECORD를 재생성한다. 버전·runtime payload를 유지하고 native library SHA256 일치를 확인한다.

## 3. 대조군

비교 기준은 과거 수치가 아니라 **같은 서버·같은 복원 입력으로 학습한 대조군**이다.
`./run_pipeline.sh control`은 g1~g3로 학습하고 s0에서 평가한다. 과거의 bag 8,931·혼합 9,001과 같다고 가정하지 않는다.

## 4. 사다리

자동 pipeline은 E0와 E1을 비교한다. 단독 expert 점수는 s0/s1/s2에 기록하고, 채택은 아래 고정 스택 게이트로 결정한다.
s0를 반복 사용한 선택 편향이 있으므로 다른 분할과 Public 성능이 같은 방향이라고 보장하지 않는다.

### E0. Ordering Artifact 비교

대회 공지가 허용한 저장 순서만 사용한다. 리뷰를 각 world의 관측 `(user,item)`으로 먼저 필터링한 뒤
사용자 첫 등장 순번을 만든다. 다른 사용자의 관측 소비만 집계하고, 검증 정답과 자기 사용자의 소비는 제외한다.
숫자 user ID, 원본 파일의 행 간격, 리뷰 본문은 순서 특징으로 쓰지 않는다.

```sh
python -m src.gpu.ordering probe --mode observed --worlds s0 s1 s2
python -m src.gpu.ordering probe --mode shuffled --worlds s0 s1 s2
ORDERING=observed scripts/gpu_stack.sh validate ordering
ORDERING=shuffled scripts/gpu_stack.sh validate ordering_shuffled
python -m src.gpu.stack compare --label ordering --control ordering_shuffled
```

순서 교란 seed는 20261116, 이웃 반경은 2/8/32/128명으로 고정한다. 반경별 밀도 보정 지지율 4개와
가장 가까운 소비자까지의 역거리 1개를 추가한다. 후보 집합과 기존 101개 특징은 그대로 유지한다.
두 모델은 각각 `control`과 비교한다. 자동 pipeline은 실제 순서 모델이 `control`과 교란 모델 양쪽에 대해
기존 스택 게이트를 모두 통과해야 채택한다. `probe`는 학습 없이 거리별 후보 정밀도와 후보 밖 정답 수를 기록한다.
순서 교란 모델은 배포하지 않는다. 직접 `deploy`를 호출하면 지정한 `CONTROL`에 대한 게이트만 검사하므로,
수동 실행에서도 실제/교란 순서 비교를 생략하지 않는다.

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

아래 절대값은 과거 입력에서 정한 참고치이며, 새 전처리의 재현 성공 여부를 판정하는 기준은 아니다.
자동 pipeline은 실제 s0/s1/s2 결과를 보고하고 동일 입력의 대조군 대비 스택 게이트를 적용한다.

| 과거 단독 점수 참고 | 기준 |
|---|---|
| NoID s0 seed별 | 약 6,150~6,450 |
| NoID 앙상블 | s0 ≥ 6,600, s1 ≥ 6,300, s2 ≥ 6,330 |
| MI4 앙상블 | s0 ≥ 6,346 |

아래 긴 학습과 E2~E4는 수동 확장 실험이며 기본 pipeline에는 포함하지 않는다.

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
기본 pipeline의 `frames` 단계까지 생성한 입력을 사용한다. 닫힌 해라서 GPU는 쓰지 않는다. 기존 시간·RAM 추정은 세계당 약 2분·10GB다.

```sh
python -m src.gpu.gram_swap --image artifacts/gpu/item_image_siglip2_so400m.npy --tag so400m --worlds g1 g2 g3 s0
GRAM=runs/gpu_ladder/gram_so400m scripts/gpu_stack.sh validate gram_so400m
# 게이트 통과 후 배포 전에 나머지 세계의 특징을 만든다
python -m src.gpu.gram_swap --image artifacts/gpu/item_image_siglip2_so400m.npy --tag so400m --worlds s1 s2 test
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
```

`deploy`는 `submissions/e1_rank111.csv`와 `submissions/e1_rank411.csv`를 만든다.
전체 pipeline은 선택한 모델의 rank411을 루트 `submission.csv`로 옮기고 동일 SHA256과 제출 계약을 확인한다.
Kaggle 업로드는 별도로 직접 수행한다.

## 6. 지켜야 할 것

- 학습 중에는 manifest에 기록된 소스·입력을 변경하지 않는다. 캐시 검사를 우회하거나 과거 lock을 새 값으로 덮어쓰지 않는다.
- 서버 런처는 활성 Conda를 요구하고 CUDA가 없으면 학습을 시작하지 않는다.
- expert 하나의 세계 7개는 반드시 같은 장비에서 학습한다.
- E1은 모든 세계에서 고정한 최종 epoch를 사용한다. 대조군의 기존 s0 epoch 선택과 구분한다.
  긴 학습의 총 epoch나 E3 예산을 고를 때도 s0 선택 편향을 기록하고 s1/s2를 함께 본다.
- Amazon Reviews 2023으로 학습된 체크포인트(BLaIR 등)는 쓰지 않는다. 원본 상호작용 데이터 사용 금지 규칙과 충돌한다.
- 게이트 수치는 결과를 보기 전에 정했다. 결과를 본 뒤 낮추지 않는다.

## 7. 검증 범위

`docs/GPU_VERIFICATION.md`에 현재 서버의 실제 관측과 과거 검증 기록을 구분해 적었다.

## 8. 추가 랭킹 실험 재현

`src.gpu.hillclimb`는 기존 106열 특징과 실제 모델 예측을 재사용한다. 기존 `run_pipeline.sh`를 다시 실행하지 않는다.
현재 Conda 환경의 XGBoost 3.4.1 CPU hist, 16 threads로 실행했다. 환경 설치나 다운로드는 추가하지 않았다.

```sh
conda activate base
python -u -B -m src.gpu.hillclimb run
```

명령 내부 순서는 `preflight`, `search`, `confirm`, `export`다. 완료된 결과는 봉인된 receipt를 검사한 뒤 재사용한다.
같은 설정을 재실행해도 기존 0.07931 제출본을 덮어쓰지 않는다.

1. 관측 순서의 128명 블록을 고정 seed로 나눠 탐색 사용자 21,632명과 확인 사용자 14,411명을 분리한다.
2. CatBoost 비중 25%, 50%, 75%를 탐색 사용자에서 비교한다.
3. 전체 후보 query를 보존한 `rank:pairwise`와 `rank:ndcg`를 각각 1,000 rounds 학습한다.
4. 사용자 내 순위 결합 비중 10%, 25%, 50%를 비교한다. 선택한 설정만 두 seed를 추가 학습하고 확인 집합을 평가한다.
5. 전체 적중 +50 이상, 확인 적중 +15 이상, 확인 집단 짝·홀 비감소, 모든 seed -10 이상일 때만 최종 학습과 CSV 생성을 허용한다.

이번 결과는 pairwise 10% 결합, CatBoost 50%다. 전체 적중은 18개 증가했지만 한 seed가 28개 감소해 미채택했다.
`export`는 `status: not_promoted`, `new_csv: null`로 종료했다. `submission_improved.csv`를 생성하지 않았다.
기존 승격 기준이나 receipt를 수정해 export를 강제하지 않는다.

기록은 `runs/gpu_ladder/hillclimb_07931/`의 `protocol.json`, `search/results.json`,
`selection_frozen.json`, `confirmation/comparison.json`, `export.json`, `decision.tsv`에 있다.
확인 사용자도 과거 s0 실험에는 사용됐으므로 독립된 새 holdout이 아니다. 검증 수치는 주력 구성 요소에 대한 것이며
최종 4:1:1 블렌드 전체나 Public 점수가 아니다. 모든 학습 결과와 검증 범위는 `GPU_VERIFICATION.md`에 기록했다.
