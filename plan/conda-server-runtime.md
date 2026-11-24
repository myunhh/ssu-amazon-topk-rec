---
title: 현재 Conda 환경에서 GPU 런처 실행
slug: conda-server-runtime
status: done
created: 2026-11-16
tier: base
review: passed
---

# 현재 Conda 환경에서 GPU 런처 실행

## Request
> 지금 Anaconda 환경 써야함 현재 Anaconda 환경 확인하고, 여기서 돌릴 수 있도록 수정해줘. 만들 모델의 로직은 수정하지 말고
>
> 그러면 기존 코드를 수정하더라도 전체 로직이 바뀌지 않게 의존성 문제 전부 해결해서 진행해줘

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | 현재 활성 Anaconda 환경을 사용한다. 별도 venv로 전환하지 않는다. | 2026-11-16 사용자 요청 |
| D2 | 모델 로직을 수정하지 않는다. | 2026-11-16 사용자 요청 |
| D3 | 의존성 오류를 남기는 검증 축소안을 거부했다. 기존 코드를 수정하더라도 전체 로직을 보존하고 의존성 문제를 모두 해결한다. | 2026-11-16 후속 사용자 요청 |

확인한 환경은 `/home/yhmin/anaconda3`의 `base`, Python 3.13.9, Linux aarch64, NVIDIA GB10, 드라이버 580.142다. 다른 Conda 환경은 없다. torch, torchvision, xgboost, catboost, lightgbm, kagglehub는 설치되지 않았다. pandas는 2.3.3이며 프로젝트 요구사항은 3.0 이상이다.

## Goal
현재 활성 Conda 환경에서 기존 GPU 설치·학습·추론 명령을 실행할 수 있도록 Python 선택과 패키지 설치 경로를 변경하고, 모델 소스를 그대로 보존한다.

## Acceptance criteria
- [x] A1 서버 런처 3개는 `$CONDA_PREFIX/bin/python`만 사용하고 `.venv`를 생성하거나 선택하지 않는다. 비활성 Conda 환경은 부작용 전에 거부한다.
- [x] A2 현재 base에서 환경 전용 setup이 필요한 패키지를 설치하고 실제 GB10 CUDA 연산과 역전파를 성공한다. 새 패키지 의존성 충돌을 만들지 않는다.
- [x] A3 `src/`의 모델·학습·데이터·평가·추론 코드와 lock 파일은 변경하지 않는다. 기존 factor 동작 테스트가 현재 환경에서 통과한다.
- [x] A4 서버 문서의 명령은 활성 Conda Python을 사용하고, Mac 전용 명령과 과거 검증 기록은 유지한다. 실제 검증과 미검증 범위를 구분한다.

## Won't
- 모델 구조, 손실, optimizer, epoch, seed, 데이터 분할, 특징, 앙상블 비중, 게이트, 출력 형식 변경.
- `src/` 파일 또는 requirements의 모델 패키지 최소 버전 완화.
- 다른 Conda 환경 생성, Python 교체, conda 자체 업그레이드, 사용자 전역 설정 변경.
- 대회 데이터 다운로드, Release 업로드, 전체 학습, 제출 CSV 생성, Kaggle 제출, git commit 또는 push.
- 기존 stack Release와 `stack.lock.json`의 미완료 문제 해결.

## References
`docs/refs/`와 Context7 도구가 없으므로 공식 문서와 현재 명령 출력을 사용한다.

| Topic | Source | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| Conda 활성 환경과 pip | https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html | stable, Using pip in an environment | 현재 Conda base, Python 3.13.9 | T1, T2, T3 |
| pip 설치와 dry-run | https://pip.pypa.io/en/stable/cli/pip_install/ | 26.3 문서, 사용 옵션은 현재 25.3에서도 제공 | pip 25.3 | T1, T2 |
| GB10 PyTorch wheel | https://discuss.pytorch.org/t/nvidia-dgx-spark-support/223677 | PyTorch 유지관리자의 cu130 설치 안내 | 현재 cp313 aarch64 후보 torch 2.14.1+cu130, torchvision 0.29.1+cu130 | T1, T2, T3 |
| 기존 실행 계약 | `scripts/gpu_setup.sh`, `scripts/gpu_run.sh`, `scripts/gpu_stack.sh`, `requirements-gpu.txt`, `pyproject.toml` | 현재 checkout | Python >=3.12,<3.14 | T1, T2 |
| 학습·검증 불변 조건 | `docs/GPU_RUNBOOK.md`, `docs/GPU_VERIFICATION.md`, `tests/test_gpu_factors.py` | 현재 checkout | src 코드 유지 | T2, T3 |

Version mismatches: 문서는 RTX 4090과 x86_64 Python 3.12를 기준으로 작성되었다. 이번 검증은 GB10 aarch64 Python 3.13.9에서 별도로 기록한다. pip 최신 문서와 설치 버전의 차이는 이미 존재하는 install, --dry-run, --index-url, -r 옵션으로 제한한다.

Proposed `docs/refs/manifest.json` additions: 없음. 이 저장소에는 reference-pack 관리 도구가 없다.

추가 참조: [wheel tags 공식 문서](https://wheel.readthedocs.io/en/stable/reference/wheel_tags.html), 설치된 wheel 0.45.1의 `wheel/cli/tags.py`. 표준 도구가 WHEEL과 RECORD만 재생성하고 나머지 payload를 복사하는 경로를 확인했다. Streamlit 1.56.0의 공식 PyPI metadata는 `pandas<4,>=1.4.0`을 허용한다.

## Contracts
- Python 실행파일은 단일 절대 경로 문자열 `$CONDA_PREFIX/bin/python`이다. 쉘에서 인용하여 실행하고 `-u`는 별도 인자로 전달한다.
- Conda 비활성 또는 Python 실행파일 부재 시 명확한 활성화 안내와 nonzero 종료를 제공한다. system Python, `.venv`, CPU로 자동 전환하지 않는다.
- `gpu_setup.sh --env-only`는 Conda 패키지 설치와 CUDA 확인 후 종료한다. 데이터 다운로드와 프로젝트 학습 테스트를 실행하지 않는다. 이 옵션은 다른 입력 그룹과 함께 받지 않는다.
- setup은 공식 cu130 인덱스에서 torch와 torchvision을 먼저 설치하고 기존 `requirements-gpu.txt`를 같은 Python의 pip으로 설치한다. 기존 충족 패키지를 일괄 업그레이드하거나 `--user`를 사용하지 않는다.
- 기존 `gpu_setup.sh [stack] [images] [gram]`의 입력·검증 흐름과 `gpu_run.sh`, `gpu_stack.sh`의 모델 인자는 유지한다.
- base 패키지 설치는 계획 승인 후 수행한다. pandas 등 요구사항에 미달하는 패키지는 올라갈 수 있다. resolver 또는 pip check가 새로운 충돌을 보이면 강제 설치나 무관한 패키지 삭제로 우회하지 않는다.
- 원본 코드 해시를 먼저 기록하고 작업 후 확인한다. requirements의 버전 제약은 유지한다.
- NVIDIA ARM wheel의 `manylinux2014_sbsa` 오기만 표준 wheel 도구로 재패키징한다. 패키지 이름·버전·METADATA와 모든 runtime payload를 보존하고 설치 전후 native library SHA256을 비교한다. `pip check`는 계속 필수 게이트다.
- 기존 base의 Streamlit은 pandas 3.x를 허용하는 1.56.0으로, Bottleneck은 pandas 요구 버전으로 갱신한다. 프로젝트 의존성에 Streamlit을 새로 추가하지 않는다.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | AT-02 | authorization: 로컬 CLI이며 별도 권한 모델 없음. persistence: AT-01의 새 프로세스 확인으로 검사 |
| A2 | AT-01 | AT-03 | authorization: base 변경은 사용자 승인 후 실행. failure와 boundary는 AT-02 및 CUDA 확인에서 검사 |
| A3 | AT-04 | AT-03 | authorization, persistence: 모델 파일에 쓰지 않으며 전후 해시로 확인 |
| A4 | AT-05 | AT-02 | authorization, persistence: 기존 문서의 실행 절차를 변경하고 원격 작업은 실행하지 않음 |

### AT-01 - 현재 Conda 환경 설치와 선택
- Requirement: A1, A2
- Preconditions / data: 현재 base 활성 상태. Python 3.13.9. 승인된 패키지 변경. `.venv` 없음.
- Actions: `scripts/gpu_setup.sh --env-only` 실행 후 별도 `$CONDA_PREFIX/bin/python` 프로세스로 sys.executable, torch와 torchvision 버전, CUDA 장치를 출력한다.
- Expected outcome: exit 0. 실행파일이 현재 CONDA_PREFIX 아래에 있다. CUDA 사용 가능. `.venv`, 대회 데이터, expert 출력이 생성되지 않는다.
- Verification: 실제 CLI 출력과 새 Python 프로세스의 import 및 경로 확인. 설치 전후 pip check 결과 대조.
- Owners: implementer main; executor main
- Evidence required: 환경 전용 setup 출력, interpreter 경로, 패키지 버전, pip check 결과.

### AT-02 - 비활성 또는 잘못된 Conda 환경 거부
- Requirement: A1, A4
- Preconditions / data: `env -u CONDA_PREFIX` 및 존재하지 않는 CONDA_PREFIX를 지정한 subprocess. 현재 실제 base는 변경하지 않는다.
- Actions: 각 조건에서 `scripts/gpu_setup.sh --env-only`, `scripts/gpu_run.sh e1`, `scripts/gpu_stack.sh control`을 실행한다.
- Expected outcome: 모두 nonzero로 종료하며 Conda 활성화 또는 해당 Python 경로 오류를 안내한다. pip, 학습, 다운로드는 시작되지 않는다.
- Verification: subprocess의 exit code와 stderr를 확인하는 일회성 검증. 설치·학습 생성물이 없는지 확인한다.
- Owners: implementer main; executor main
- Evidence required: 6개 거부 시나리오의 exit code와 오류 메시지.

### AT-03 - GB10 연산과 실제 CLI import
- Requirement: A2, A3
- Preconditions / data: AT-01 완료. 대회 데이터와 모델 입력은 필요하지 않다.
- Actions: CUDA에서 64x64 float32 텐서의 행렬곱과 scalar loss backward를 실행하고 synchronize한다. 같은 Python으로 `src.gpu.train_frozen`, `src.gpu.train_ft`, `src.gpu.encode_text`, `src.gpu.stack`의 `--help`를 실행한다. `scripts/gpu_run.sh invalid`도 실행한다.
- Expected outcome: CUDA 결과와 gradient가 유한값이며 모든 --help는 exit 0이다. 런처는 CUDA 확인 이후 unknown rung 오류로 종료한다. 실제 모델 fitting은 없다.
- Verification: 직접 Python CUDA smoke와 모듈 CLI subprocess 출력.
- Owners: implementer main; executor main
- Evidence required: GPU 이름, torch CUDA 버전, 연산 성공, CLI별 exit code와 런처 오류.

### AT-04 - 모델 소스와 기존 추론 동작 보존
- Requirement: A3
- Preconditions / data: 편집 전 src Python 및 lock 파일의 SHA256 목록. 기존 `tests/test_gpu_factors.py`.
- Actions: 변경 후 저장한 SHA256 목록을 검사하고 `OMP_NUM_THREADS=4 "$CONDA_PREFIX/bin/python" -m pytest tests/test_gpu_factors.py -q`를 실행한다.
- Expected outcome: 모든 원본 소스 해시 일치. 기존 NoID·MI4 factor 재현, 앙상블 평균, seen masking 및 평가 분모 테스트가 통과한다.
- Verification: sha256sum -c 및 명시한 pytest 파일 1회 실행.
- Owners: implementer main; executor main
- Evidence required: 해시 검사 결과와 pytest 통과 수.

### AT-05 - 문서와 실제 실행 절차 일치
- Requirement: A4
- Preconditions / data: 변경한 서버 런처와 환경 검증 결과.
- Actions: README와 runbook의 서버 명령을 현재 Conda 사용 방식으로 갱신하고 AT-01 및 AT-03으로 환경 준비와 CLI 예제를 확인한다. GPU_VERIFICATION에 관측한 결과만 추가한다.
- Expected outcome: 서버 절차에 uv 또는 .venv 요구가 남지 않는다. Mac 절차와 과거 검증 기록은 보존된다. 모델 입력 부족 및 전체 학습 미실행이 명시된다.
- Verification: 문서 변경 범위 확인과 이미 실행한 CLI 증거를 연결한다. 추가 학습은 실행하지 않는다.
- Owners: implementer main; executor main
- Evidence required: 갱신한 문서 경로와 실제 명령 결과의 대응.

### Execution record
Candidate: conda-runtime-v2

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | scripts/gpu_setup.sh --env-only exited 0; /home/yhmin/anaconda3/bin/python, torch 2.14.1+cu130, CUDA 13.0, NVIDIA GB10. pip check clean; actual CUDA matrix multiplication and backward passed; no model fitting or data download. | — |
| AT-02 | PASS | Previously executed all 7 rejection scenarios: three launchers without CONDA_PREFIX, three with missing Conda Python, and setup --env-only stack; each exited 2 before installing/fitting. The checked guard blocks are unchanged by the subsequent wheel repair addition. | — |
| AT-03 | PASS | Actual base Python imported 9 required packages; four GPU module --help commands exited 0 with empty stderr; gpu_run.sh invalid passed CUDA preflight then exited 2 as expected. CUDA matrix backward passed; existing NoID and MI4 models matched CPU/GPU outputs at atol=rtol=1e-4 and produced finite GPU gradients. No optimizer updates or saved weights. | — |
| AT-04 | PASS | All 125 original src Python and lock files matched the pre-change SHA256 baseline; no src edits afterward. OMP_NUM_THREADS=4 python -m pytest tests/test_gpu_factors.py -q: 4 passed in 18.56s. | — |
| AT-05 | PASS | README and GPU_RUNBOOK use active Conda and preserve Mac-only commands; shared-base upgrades are documented before setup. GPU_VERIFICATION records observed GB10 results separately from historical Mac evidence and explicitly excludes full training, input verification and submission. | — |

## Tasks
### Phase 1: Conda 실행 경로
- [x] T1 서버 런처 3개의 Python 선택과 setup의 환경 전용 설치 경로 변경
  - files: `scripts/gpu_setup.sh`, `scripts/gpu_run.sh`, `scripts/gpu_stack.sh`
  - scenarios: AT-01, AT-02, AT-03
  - refs: Conda 활성 환경과 pip, pip 설치와 dry-run, GB10 PyTorch wheel, 기존 실행 계약
  - check: `bash -n scripts/gpu_setup.sh scripts/gpu_run.sh scripts/gpu_stack.sh`; AT-02의 CLI 거부 시나리오
  - evidence: bash -n passed; inactive and invalid Conda prefixes rejected by all three launchers with exit 2; env-only plus group rejected; no runtime artifacts created

### Phase 2: 현재 환경 검증
- [x] T4 NVIDIA wheel 플랫폼 metadata 수정과 base 호환성 충돌 해소
  - files: `scripts/gpu_repair_wheel.py`, `scripts/gpu_setup.sh`, `requirements-gpu.txt`
  - scenarios: AT-01, AT-03, AT-04
  - refs: wheel tags 공식 문서, pip 설치와 dry-run
  - check: 원본과 재패키징 wheel의 payload RECORD 동일성, 설치 전후 native library SHA256 동일성, `python -m pip check`
  - evidence: Environment-only setup exited 0. Streamlit 1.56.0 and Bottleneck 1.6.1 installed. cuSPARSELt 0.8.1 wheel metadata repaired with unchanged payload RECORD and native SHA256 fbb03bbf8d2238670f24256c5452281c2a660162899b838bb4d0cc06dad027df. pip check: No broken requirements found.
- [x] T2 승인한 base 의존성 설치와 CUDA·CLI·factor 동작 검증
  - files: `plan/conda-server-runtime.md`
  - scenarios: AT-01, AT-03, AT-04
  - refs: pip 설치와 dry-run, GB10 PyTorch wheel, 학습·검증 불변 조건
  - check: `scripts/gpu_setup.sh --env-only`; `python -m pip check`; AT-03 CUDA smoke; `OMP_NUM_THREADS=4 python -m pytest tests/test_gpu_factors.py -q`; 모델 소스 해시 검사
  - evidence: Active Anaconda base installation, clean dependency check, real CUDA execution, model CPU/GPU equivalence, CLI checks and 4 existing factor tests all passed.

### Phase 3: 지침 갱신
- [x] T3 서버 문서를 Conda 기준으로 갱신하고 관측한 검증 결과 기록
  - files: `README.md`, `docs/GPU_RUNBOOK.md`, `docs/GPU_VERIFICATION.md`
  - scenarios: AT-05
  - refs: Conda 활성 환경과 pip, GB10 PyTorch wheel, 학습·검증 불변 조건
  - check: AT-05. 이미 완료한 실제 CLI 검증을 연결하며 전체 학습은 실행하지 않는다.
  - evidence: Updated README, docs/GPU_RUNBOOK.md and docs/GPU_VERIFICATION.md with current Conda usage, dependency remediation, actual verification and unexecuted full-training/submission boundaries.

## Verification
- Shell: `bash -n scripts/gpu_setup.sh scripts/gpu_run.sh scripts/gpu_stack.sh`.
- CLI failure: AT-02의 Conda 미활성 및 잘못된 prefix 6개 시나리오.
- Environment smoke: `scripts/gpu_setup.sh --env-only`, 새 프로세스의 CUDA 행렬곱·backward, 모듈 --help 4개와 런처 invalid rung.
- Regression: `OMP_NUM_THREADS=4 python -m pytest tests/test_gpu_factors.py -q`.
- Preservation: 편집 전후 src 파일 SHA256 일치.
- 한 변경 후보에 대해 위 검증을 한 번 실행한다. 실패가 있으면 원인을 수정한 새 후보의 해당 검사만 재실행한다.

Results (filled during run): 아직 구현 또는 패키지 설치를 실행하지 않았다.

## Risks and open questions
- 현재 base는 공유 환경이다. pandas 3.x 등으로 올라가면 다른 프로젝트에 영향을 줄 수 있다. 권고안은 사용자가 지정한 현재 환경을 유지하되 설치 전 resolver와 기존 pip check 결과를 대조하고 충돌을 강제 무시하지 않는 것이다.
- 디스크 여유는 기존 조사에서 약 45GB였다. 환경 설치 후 전체 입력과 학습에는 추가 공간 확보가 필요하다. 사용자 데이터를 삭제하지 않는다.
- stack 입력과 lock 미완료는 환경 변경과 별개다. 실제 제출 파이프라인의 완료를 주장하지 않는다.
- GPU 세대와 torch 버전이 달라 수치가 기존 Mac과 완전히 같다고 보장할 수 없다. world·입력·스택 재현 게이트를 그대로 둔다.
- 독립된 두 구현 영역이 없는 변경이다. 위임 제한에 따라 메인 세션이 계획 self review와 구현을 담당한다.

## Plan review
- Round 1 — reviewer: self (openai-codex/gpt-6-astra) — mode: self — digest: 6033e9734191 — verdict: PASS
  - B1–B6를 대조했다. 사용자 요구, 변경 파일, 실행 전제와 검증 시나리오가 연결되며 blocking finding은 없다.
  - 단일 변경 범위의 위임 제한 때문에 self review를 사용했다. base 패키지 변경은 승인 대상이다.

## Changes
- 첫 setup의 패키지 설치 후 pip check가 Streamlit의 pandas<3 제약과 NVIDIA wheel의 잘못된 sbsa 플랫폼 태그를 보고했다. 실제 GB10 matmul·backward와 네 개 모듈 --help는 성공했다.
- 사용자가 오류를 남기는 검증 축소를 거부하고 로직 보존을 전제로 완전한 의존성 해결을 요청했다. T4를 추가하고 wheel 패키징 도구를 환경 의존성에 추가한다. NVIDIA runtime 바이너리와 PyTorch 버전은 바꾸지 않는다.
- T4는 현재 base 패키지 갱신과 설치용 metadata 수정만 수행한다. 모델 소스, 학습 설정, requirements의 기존 모델 버전 제약은 그대로 유지한다.
