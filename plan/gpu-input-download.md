---
title: Conda 서버 입력 다운로드와 검증
slug: gpu-input-download
status: abandoned
created: 2026-11-16
tier: base
review: pending
---

# Conda 서버 입력 다운로드와 검증

## Request
> 파일 다운까지 해서 진행해줘

앞선 요청의 제약을 유지한다.
> 지금 Anaconda 환경 써야함 현재 Anaconda 환경 확인하고, 여기서 돌릴 수 있도록 수정해줘. 만들 모델의 로직은 수정하지 말고

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | 현재 Anaconda base를 사용하고 모델 로직은 수정하지 않는다. | 앞선 사용자 요청과 완료된 conda-server-runtime 계획 |
| D2 | 실제 파일 다운로드까지 진행한다. | 2026-11-16 사용자 요청 |

## Goal
현재 서버에 대회 데이터와 내려받을 수 있는 입력을 설치하고, 실제 무결성 검사와 남은 외부 입력 목록으로 학습 준비 상태를 구분한다.

## Acceptance criteria
- [ ] A1 Kaggle 대회 데이터 다운로드 후 `python -m src.gpu.worlds verify`와 `python -m src.gpu.ordering verify`가 성공한다.
- [ ] A2 core 및 images Release 아카이브의 SHA256과 `src.gpu.inputs verify`가 성공한다.
- [ ] A3 공개된 stack 72개·gram 8개 자산을 Release SHA256으로 검증해 기존 경로로 추출하고 수신 영수증을 남긴다. 원본 stack.lock.json이 없으므로 원본 lock 검증 통과와 혼동하지 않는다.
- [ ] A4 기존 모델·lock을 수정하거나 입력을 임의 재생성하지 않는다. 다운로드 후 가용 공간과 누락된 stack 55개 및 원본 lock 미확보 상태, 다음 실행 명령을 기록한다.

## Won't
- 모델 소스, 학습 설정, 임베딩, 특징, 분할을 변경하거나 원본 lock을 로컬 파일에 맞춰 재생성하지 않는다.
- 패키지 설치를 반복하지 않는다. 기존 데이터 삭제, 사용자 파일 덮어쓰기, 커밋·업로드·Kaggle 제출은 하지 않는다.
- 이번 파일 준비에서 전체 학습·재랭커 fitting이나 선택 단계 E2의 대형 Qwen/SigLIP2 모델 다운로드는 시작하지 않는다.
- 미공개 파일을 대체하거나 전체 스택 준비 완료로 표시하지 않는다.

## References
| Topic | Source | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| 서버 순서·경로 | `docs/GPU_RUNBOOK.md`, `scripts/gpu_setup.sh` | 현재 저장소 | 현재 저장소 | T1, T2, T3, T4 |
| 입력 계약 | `src/gpu/inputs.py`, `src/gpu/inputs.lock.json`, `scripts/mac_pack_inputs.sh` | 현재 저장소 | 현재 저장소 | T2 |
| stack·gram 경로와 gzip | `src/gpu/bundle.py` | 현재 저장소 | 현재 저장소 | T3 |
| 데이터 분할·순서 | `src/gpu/worlds.py`, `src/gpu/worlds.lock.json`, `src/gpu/ordering.lock.json` | 현재 저장소 | 현재 저장소 | T1 |
| Kaggle 다운로드 | https://github.com/Kaggle/kagglehub 및 설치본 competition_download docstring | 현재 공식 문서 | kagglehub 1.0.3 | T1 |
| GitHub 다운로드 | https://cli.github.com/manual/gh_release_download | 현재 공식 문서 | 설치된 gh | T2, T3 |
| 고정 Release 목록 | `plan/gpu-input-assets.json` | 2026-11-16 API 응답 | 2개 아카이브·80개 gzip | T2, T3, T4 |

Version mismatches: 없음. 실행에는 기존 프로젝트 명령과 설치본 다운로드 API만 사용한다.
Proposed `docs/refs/manifest.json` additions: 없음. 저장소에 reference pack이나 fetch-refs 도구가 없다.

## Contracts
- Python은 `/home/yhmin/anaconda3/bin/python`이며 대회 handle은 `ssu-data-science-amazon-top-k-recommendation`이다. 기본 kagglehub 캐시를 사용한다.
- GitHub 소스는 `myunhh/ssu-amazon-topk-rec`의 `gpu-inputs-v1`, `gpu-stack-v1`이다. 인증 토큰을 로그나 명령행에 노출하지 않는다.
- plan/gpu-input-assets.json의 asset name, size, SHA256을 다운로드 전에 고정한다. archive 및 gzip은 추출 전에 압축 바이트를 검증한다.
- tar는 승인된 artifacts 및 runs/leaderboard_push_20261114/fashion 경로의 일반 파일·디렉터리만 수용한다. 경로 탈출, 링크, 소스 파일 덮어쓰기를 허용하지 않는다.
- stack·gram의 대상은 bundle.GROUPS와 asset_name/asset_path 계약으로 제한한다. 파일별로 다운로드·해시 확인·임시 파일 추출·검증·배치한 뒤 이번 작업의 압축 임시 파일만 삭제한다.
- 기존 대상 파일이 있으면 일치 여부를 확인한다. 불일치는 덮어쓰지 않고 중단한다.
- 디스크 여유는 시작 시 37GiB이다. 추출 크기를 확인하고 5GiB 여유를 유지한다. 불가능하면 해당 작업을 BLOCKED로 기록하고 다른 가능한 작업을 완료한다.
- 원본 stack.lock.json은 로컬, GitHub 유일한 main 브랜치 및 두 Release 모두에 없다. 원본 Mac SSH 연결도 없다. 새로운 lock을 합성하지 않는다. Release digest 검증과 원본 lock 검증은 별개다.
- 완료 조건은 수신 가능한 파일의 검증과 준비 상태 보고이다. 미공개 stack 55개와 원본 lock은 원본 Mac의 bundle pack 완료 및 전달이 필요하다. 해당 한계는 승인 요약에서 명시한다.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | 인증 실패 시 기존 인증 절차 안내, 규칙 동의 우회 금지 | 새 인증 기능 구현 없음 |
| A2 | AT-02 | 압축·추출 파일 해시와 경로 검사 | 모델 fitting 불필요 |
| A3 | AT-03 | 기존 파일 불일치 시 덮어쓰기 금지, 디스크 여유 검사 | 없는 원본 lock 검증은 주장하지 않음 |
| A4 | AT-04 | 소스·lock 보존, 미공개 파일 명시 | 배포·제출 없음 |

### AT-01 — 대회 데이터의 원본 분할과 순서 재현
- Requirement: A1
- Preconditions / data: 현재 Kaggle access_token 파일, 고정 대회 handle, 기존 world·ordering lock.
- Actions: kagglehub.competition_download 실행 후 worlds verify와 ordering verify 실행.
- Expected outcome: 기본 캐시에 데이터가 있고 world 7개 및 ordering 검사가 exit 0. lock 파일은 그대로다.
- Verification: 실제 CLI 출력과 반환 코드.
- Owners: implementer main; executor main
- Evidence required: 캐시 경로, world 검증 출력, ordering 검증 출력.

### AT-02 — core와 이미지 입력 설치
- Requirement: A2
- Preconditions / data: gpu-inputs-v1의 core·images tar, 기존 inputs.lock.json.
- Actions: gh release download, 압축 SHA256 검사, 경로 검사 및 안전 추출, inputs verify --group core와 --group images.
- Expected outcome: core 4개와 이미지 manifest·모델·각 이미지가 기존 lock과 일치한다.
- Verification: 압축 SHA256과 두 verify 명령 exit 0.
- Owners: implementer main; executor main
- Evidence required: 아카이브 해시와 검증된 파일 수.

### AT-03 — 공개된 stack·gram 파일 수신
- Requirement: A3
- Preconditions / data: 고정 gpu-stack-v1 목록 80개, GROUPS stack 127개·gram 8개, 원본 lock 없음.
- Actions: 공개된 대상 각각을 다운로드하고 압축 SHA256·크기를 확인한다. gzip을 임시 파일로 추출해 CRC 완료와 추출 해시·크기를 영수증에 기록하고 기존 경로에 배치한다.
- Expected outcome: stack 72개·gram 8개가 기존 경로에 존재하며 Release digest 검증 영수증이 있다. 원본 stack.lock.json은 만들지 않는다.
- Verification: 실제 다운로드 및 추출 결과와 수신 파일 수. 읽기 가능한 npy/json도 형식 확인한다.
- Owners: implementer main; executor main
- Evidence required: 자산별 압축 해시, 추출 SHA256·크기, 수신 영수증.

### AT-04 — 소스 보존과 남은 입력 상태
- Requirement: A4
- Preconditions / data: 다운로드·검증 결과, 고정 Release 목록, 기존 bundle.GROUPS.
- Actions: 수신·미공개 파일 목록과 디스크 여유를 기록한다. 원본 lock이 없어 bundle verify와 전체 stack check는 실행할 수 없음을 구분하고 다음 명령을 정리한다.
- Expected outcome: 모델 소스와 기존 lock 변경 없음. stack 미공개 55개 및 원본 lock 미확보가 명시된다. 데이터·core가 통과했을 때만 E1 시작 가능으로 보고한다.
- Verification: 실행 기록의 쓰기 경로, 파일 수신 목록, df 출력, AT-01·AT-02 결과.
- Owners: implementer main; executor main
- Evidence required: 최종 준비 상태와 남은 외부 의존성 목록.

### Execution record
Candidate: —

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | NOT_RUN | — | — |
| AT-02 | NOT_RUN | — | — |
| AT-03 | NOT_RUN | — | — |
| AT-04 | NOT_RUN | — | — |

## Tasks
### Phase 1: 데이터와 core
- [ ] T1 대회 데이터를 받아 world·ordering 검증
  - files: `/home/yhmin/.cache/kagglehub/**`, `plan/gpu-input-download.md`
  - scenarios: AT-01
  - refs: Kaggle 다운로드, 데이터 분할·순서
  - check: `python -m src.gpu.worlds verify && python -m src.gpu.ordering verify`
- [ ] T2 core·images를 받아 원본 lock으로 검증
  - files: `artifacts/*.npy`, `runs/leaderboard_push_20261114/fashion/**`, `bundles/**`
  - scenarios: AT-02
  - refs: 입력 계약, GitHub 다운로드, 고정 Release 목록
  - check: `python -m src.gpu.inputs verify --group core && python -m src.gpu.inputs verify --group images`

### Phase 2: 공개 stack 입력과 준비 상태
- [ ] T3 공개된 stack·gram 80개 다운로드·검증·수신 영수증 기록
  - files: `artifacts/*.npy`, `runs/**`, `plan/gpu-input-receipts.jsonl`, `bundles/**`
  - scenarios: AT-03
  - refs: stack·gram 경로와 gzip, GitHub 다운로드, 고정 Release 목록
  - check: 고정 자산 80개가 모두 SHA256·크기·gzip 검증을 통과하고 기존 경로에 존재
- [ ] T4 남은 파일 목록과 다음 실행 명령 기록
  - files: `plan/gpu-input-download.md`, `plan/gpu-input-missing.json`
  - scenarios: AT-04
  - refs: 서버 순서·경로, 고정 Release 목록
  - check: 수신 수량·누락 목록·디스크 여유와 실제 통과한 검사 범위 보고

## Verification
- Build / lint / typecheck: 코드 변경이 없으므로 불필요.
- Tests: 기존 inputs/worlds/ordering 검증 명령과 다운로드 해시 검사만 실행한다. GPU 테스트나 설치를 반복하지 않는다.
- Smoke: 실제 대회 데이터와 core를 이용한 world·ordering·input verification.

Results (filled during run): 아직 다운로드 전.

## Risks and open questions
- 원본 lock과 stack 55개가 게시되지 않았다. 현재 수신 가능한 자료를 검증해 확보하고 미공개 자료를 임의 대체하지 않는 범위를 승인받는다.
- 디스크 37GiB는 전체 E2/E3 학습까지의 권장 80GB보다 작다. 압축 파일을 하나씩 처리하고 최소 5GiB를 남기며 대형 선택 인코더는 받지 않는다.
- Kaggle 자격 파일은 있지만 실제 대회 접근은 다운로드에서 확인한다. 규칙 동의나 만료 인증이 필요하면 이 부분만 차단하고 GitHub 파일은 계속 받는다.
- Throughput checkpoint: 직접 실행한다. 네트워크·디스크 작업은 파일별 검증 단위로 처리한다. worker 분산이나 병렬 압축 해제로 디스크 여유를 소진하지 않는다. 작업 완료 이벤트는 native background job 결과를 사용하며 폴링하지 않는다.

## Plan review
- Round 1 — reviewer: self (OpenAI gpt-6-astra) — mode: self — digest: a0720250bf4e — verdict: PASS
  - B1–B6 확인. 모델 보존, 다운로드 후 검증, 디스크 경계, 미공개 입력의 한계를 명시했다. 단일 작업 위임 금지로 독립 리뷰는 실행하지 않았다.

## Changes
없음.
