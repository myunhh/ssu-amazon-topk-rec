# GPU 사다리 검증 기록 (2026-11-16, Mac M1 Pro / MPS)

GPU 장비에는 접근할 수 없었다. 아래는 Mac에서 실제로 실행해 확인한 것과, 확인하지 못한 것이다.

## 확인한 것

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

## 확인하지 못한 것

- **CUDA에서는 아무것도 실행하지 않았다.** VRAM 사용량, 속도, runbook의 시간 추정은 모두 미측정이다.
- **Linux에서의 설치와 분할 재현.** 의존성 해석만 Linux 대상으로 확인했다. 분할이 다르면 `worlds verify`가 설치 단계에서 멈춘다.
- **bf16 미세조정.** CUDA에서는 이미지 헤드가 bfloat16 autocast로 돈다. Mac 검증은 float32였다. step-0 게이트(±10)가
  bf16 반올림만으로 걸릴 가능성이 있다. 걸리면 오류 문구와 달리 캐시·분할 문제가 아닐 수 있으니, 차이가 수십 개 이내인지 먼저 본다.
- **실제 길이의 학습.** 29 epoch NoID, 8 epoch MI4, cosine+EMA 긴 학습, 여러 epoch 미세조정은 돌리지 않았다. 1 epoch와
  30 step까지만 확인했다. 따라서 runbook의 단독·스택 게이트를 통과할지는 알 수 없다.
- **큰 인코더.** Qwen3-Embedding-8B와 SigLIP2-so400m은 내려받거나 실행하지 않았다. 같은 코드 경로를 BGE-large와 작은 SigLIP으로만 확인했다.
- **GNU tar/find.** `scripts/gpu_push_factors.sh`는 macOS의 bsdtar로만 실행했다. Linux의 GNU tar에서는 돌려 보지 않았다.
- **`scripts/gpu_run.sh`.** bash 문법과 seed 실패 처리 로직만 확인했다. 같은 명령을 손으로 실행해 검증했고 스크립트 자체는 돌리지 않았다.
- **점수.** 이 작업으로 새 제출 파일은 만들지 않았고, Public 점수 변화는 없다.
