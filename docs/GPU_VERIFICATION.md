# GPU 서버 준비 검증 기록

GPU 장비에는 접근할 수 없었다. 아래는 Mac에서 실제로 실행해 확인한 것과, 확인하지 못한 것이다.

## 이번 변경의 검증 (2026-11-16)

아래 검증에서는 모델을 한 번도 fitting하지 않았다. 서버용 런처는 Mac에서 실행하면 설치·학습 전에 종료한다.

| 항목 | 실행한 검사 | 관측 결과 |
|---|---|---|
| 입력 전송 | Gram 그룹을 Release에서 새 clone으로 fetch·verify, 재실행 | 8개 파일 해시 일치, 재실행 시 8개 생략, 압축 임시 파일 0개 |
| 불완전 전송 | 일부 파일만 기록된 lock으로 fetch·verify | 다운로드 전에 거부하는 테스트 통과. stack 업로드는 아직 완료 확인 전 |
| 기존 특징 | `src.gpu.stack check --rows 3000` | 7개 world 모두 기존 101개 이름 일치 |
| 저장 모델 추론 | 같은 명령으로 XGBoost·CatBoost의 s0 첫 3,000행 비교 | 두 모델 모두 최대 절대오차 0 |
| 기존 평가 | 같은 명령으로 저장 예측 평가 | seed0 8,924, bag3 8,931, 혼합 9,001. 기존 per-user hit 벡터와 일치 |
| CSV 내보내기 | 같은 명령으로 기존 혼합 예측 내보내기 | 40번 SHA256 `63542f811431b60737526e85803b6d478c04e2e54f3cb1e5df88aee6d32743c9`, 41번 `32f990d6c938529bf20224e93d46ebbd45425440b437d1f740c6704ae1aca275`. 둘 다 원본 바이트와 일치 |
| 순서 입력 | `src.gpu.ordering verify` | 원본 리뷰 SHA256 `033c56b09376255539d801f7f9cb6eac59fa1e55d0f64cb4e1477d02caeb1611`, 615,942행, 36,043명. train.csv 쌍과 일치 |
| 실제 순서 특징 | `src.gpu.ordering build --mode observed --worlds s0` | 9,170,042행 × 5개 특징, 관측 순번이 있는 사용자 36,043명, density 0.7990541317201945 |
| 재랭커 연결 | s0 기본 root에 `ordering_observed` 추가, 첫 512행 조립 | 106개 특징, 추가 5열 모두 유한값 |
| 누수·경계·무결성 1차 | `pytest test_gpu_ordering.py test_gpu_stack.py test_gpu_bundle.py test_gpu_emit.py -k 'not export_reproduces_submission_41'` | 84 passed, 학습 테스트 4 skipped, 실제 CSV 테스트 1 deselected. 실제 CSV 경로는 위 CLI에서 검사 |
| 리뷰 수정 후 승격 회귀 검사 | `pytest tests/test_gpu_stack.py -k 'not export_reproduces_submission_41'`, 두 변경 파일의 ruff | 55 passed, 학습 테스트 4 skipped, CSV 테스트 1 deselected. 린트 통과 |
| 선택하지 않은 입력 그룹의 부재 | `pytest tests/test_gpu_bundle.py`, 해당 파일의 ruff | 23 passed, 린트 통과. 선택 그룹은 정상 복원·검증되고, 선택하지 않은 그룹은 0·1·2개 파일이 있어도 이를 막지 않음. 불완전한 그룹을 직접 검증하면 거부 |
| 린트·셸 | 변경한 8개 Python 파일의 ruff, 4개 서버 스크립트의 `bash -n` | 통과 |
| Mac 차단 | `gpu_setup.sh`, `gpu_run.sh`, `gpu_stack.sh`를 실제 실행 | 모두 exit 2, Linux 서버에서 실행하라는 메시지. 설치·학습 없음 |
| Linux 의존성 해석 | Python 3.12, x86_64-manylinux_2_28 대상으로 `uv pip compile` | 성공. torch 2.15.0, XGBoost 3.4.1, CatBoost 1.2.10, LightGBM 4.7.0, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1 |

단위 검사는 숨긴 리뷰 행의 이동·삭제 불변성, 분할된 사용자 블록, 경계 반경, 자기 소비 차단,
관측 이력이 없는 사용자, 순서와 독립적인 교란, 변경된 입력·출력 캐시, 실패·변경된 승격 결과 거부를 포함한다.
리뷰에서 발견한 두 허점도 수정했다. 승격은 검증 당시 s0 입력·manifest·world와 현재 값을 대조하고,
대조군 비교는 공통 입력·world·metadata가 다른 실행을 거부한다. 특징 재생성, label 변경,
world 변경, metadata 변경은 회귀 검사에서 거부됐고, 유효한 추가 root와 비기본 대조군은 통과했다.
순서 특징의 점수 효과는 측정하지 않았다. `probe`는 합성 fixture에서만 실행했다.

서버 학습과 CUDA는 아직 미검증이다. 실제-length fit, Linux에서의 설치, 전체 행 추론 오차,
실제·교란 순서 ablation 점수는 서버 실행 후 기록한다. 독립 리뷰 `ServerAcceptanceReview`는
R1·R2·C1~C3·F1이 해결된 후보에 PASS를 부여했다. 이는 코드 준비에 대한 판정이며,
진행 중인 stack Release 업로드의 완결성이나 서버 학습 성공을 보증하지 않는다.

## 이전 검증 기록 (Mac 학습 중단 지시 전)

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
- **bf16 미세조정.** CUDA 학습은 미검증이다. 현재 step-0 게이트는 모든 장비에서 float32로 계산하고, bf16 값은 진단 로그로만 남기도록 수정했다. 변경 후 CUDA 실행은 없었다.
- **실제 길이의 학습.** 29 epoch NoID, 8 epoch MI4, cosine+EMA 긴 학습, 여러 epoch 미세조정은 돌리지 않았다. 1 epoch와
  30 step까지만 확인했다. 따라서 runbook의 단독·스택 게이트를 통과할지는 알 수 없다.
- **큰 인코더.** Qwen3-Embedding-8B와 SigLIP2-so400m은 내려받거나 실행하지 않았다. 같은 코드 경로를 BGE-large와 작은 SigLIP으로만 확인했다.
- **Linux 결과 업로드와 전체 런처 실행.** 현재 `gpu_push_results.sh`의 Linux GNU tar 경로와 실제 서버의 `gpu_run.sh` 전체 학습은 실행하지 않았다. Mac 차단 경로와 셸 문법만 새로 확인했다.
- **점수.** 이 작업으로 새 제출 파일은 만들지 않았고, Public 점수 변화는 없다.
