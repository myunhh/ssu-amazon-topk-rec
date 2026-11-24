---
title: Mac 입력 전송 없는 서버 학습·추론
slug: server-submission
status: done
created: 2026-11-16
tier: base
review: passed
---

# Mac 입력 전송 없는 서버 학습·추론

## Request
> mac 전송같은거 싹다 빼고 학습/츄론해서 submission.csv 나오게 해주셈 그냥

추가 승인:
> 그냥 이전 결과랑 달라도 점수만 높으면 댐 전체 로직 검톻고 더 높은 점수를 위한 학습 및 추론해

기존 제약:
> 지금 Anaconda 환경 써야함 현재 Anaconda 환경 확인하고, 여기서 돌릴 수 있도록 수정해줘. 만들 모델의 로직은 수정하지 말고

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | Anaconda base와 GB10 서버에서 수행하고 모델 로직을 보존한다. | 최초 환경 수정 요청 |
| D2 | Mac 입력 전송을 기다리는 계획을 폐기하고 서버 학습·추론으로 submission.csv를 만든다. | 2026-11-16 다운로드 승인 질문에 대한 사용자 답변 |
| D3 | 실제 Kaggle 업로드는 하지 않는다. 산출물은 로컬 submission.csv다. | 사용자 요청의 명시된 산출물 |
| D4 | 과거 결과와 달라도 되며, 전체 로직을 검토하고 검증 점수 개선을 위한 학습·추론을 실행한다. 미기록 부분의 복원과 개선 후보 비교를 허용한다. | 2026-11-16 실행 승인 질문에 대한 사용자 직접 지시 |

## Goal
Mac 입력 없이 원본 데이터부터 서버 학습·추론을 실행하고, 같은 고정 검증에서 대조군과 개선 후보를 비교해 가장 나은 통과 구성의 submission.csv를 만든다.

## Acceptance criteria
- [x] A1 Mac의 수동 전송이나 미공개 Release·lock을 요구하지 않는 실행 경로가 있다.
- [x] A2 현재 주력을 대조군으로 재구축하고 입력·분할·특징·손실·결합 로직을 검토한다. 미기록 부분의 복원 설정과 개선 실험의 변경점을 기록하며 과거 결과의 정확 재현으로 주장하지 않는다.
- [x] A3 현재 Conda와 CUDA에서 실제 입력 생성·학습·추론을 완료하고 단계별 로그와 모델 산출물이 남는다.
- [x] A4 루트 submission.csv에 test 사용자 36,043명 각각 중복 없는 유효한 미관측 상품 20개가 있고 `python -m src.validate_submission submission.csv`가 OK를 출력한다.
- [x] A5 순서 특징과 5-seed 앙상블을 같은 고정 평가기로 비교한다. 사전 게이트를 통과한 개선만 채택하고, 없으면 대조군을 유지한다. 측정하지 않은 Public 개선을 주장하지 않는다.

## Won't
- Kaggle 제출, GitHub 업로드, 커밋, 다른 사용자 데이터 삭제.
- 예측·가중치·입력의 가짜 생성 또는 없는 historical lock을 검증된 것처럼 취급.
- 학습을 시작만 하고 전체 요청을 완료로 보고.
- 공개 점수나 원래 CSV와의 바이트 일치를 측정 없이 주장.

## References
| Topic | Source | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| 현재 모델 | runs/leaderboard_push_20261114/METHOD_REPORT_KO.md, FINAL_DELIVERY.md | 현재 저장소 | 41번 모델 | 전체 실행 |
| 서버 학습·내보내기 | scripts/gpu_stack.sh, src/gpu/stack.py | 현재 저장소 | XGBoost bag3 + CatBoost1000 | 전체 실행 |
| 텍스트·이미지 | src/features.py, src/fashion_images.py, src/fashion_encoder.py, src/fashion_text.py | 현재 저장소 | FashionSigLIP c56244cc94f92419e8369fa71efdaf403b124ce8 | 입력 생성 |
| 특징·neural 전문가 | src/fashion_cross.py, src/fashion_gram.py, src/launch_features.py, src/fashion_noid.py, src/fashion_attention.py, src/gpu/train_frozen.py | 현재 저장소 | 기존 NoID·MI4 및 101개 특징 | 입력 생성·학습 |
| 제출 계약 | src/data.py, src/validate_submission.py | 현재 저장소 | 36043명·19547상품·Top20 | 최종 검증 |
| 후보와 legacy 모델 | src/rerank.py, src/boost_cv.py, src/boost_split.py, src/attn2.py, src/attn2_rerank.py, src/sim_deploy.py, runs/sim_v1/make_29_30.py | 현재 저장소 | 45개 기반 특징과 aug123/aug12_rt | T2 |
| 복원 근거 | runs/context_v1/EVIDENCE.md:29-33, artifacts/codex_brief.md:36-45, artifacts/submission-results.json | 현재 기록 | MiniLM, clip-ViT-B-32, 10-seed base attention | T1, T2 |
| 공개 인코더 API | https://sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html | 현재 공식 문서 | sentence-transformers 6.3.0 | T1 |
| snapshot API | https://huggingface.co/docs/huggingface_hub/package_reference/file_download | 현재 공식 문서 | 설치된 huggingface_hub | T1 |

Version mismatches: 환경 차이는 기존 Conda 계획에서 설치·CUDA·factor 테스트로 검증했다. 실제 전체 모델 경로는 이번 실행에서 확인한다.
Proposed docs/refs/manifest.json additions: 없음. 저장소에 reference pack 도구가 없다.

## Contracts
- 현재 주력은 101개 특징 XGBoost 세 seed + CatBoost1000을 50:50으로 결합하고 기존 두 예측과 4:1:1 순위 결합한다.
- 루트 run_pipeline.sh는 과거 01번 EASE/LightGCN/Attention 모델이다. 현재 모델 대신 그대로 실행하지 않는다.
- 원본 학습·특징 함수를 재사용한다. 모델 구조, masked-set 손실, 분할, 후보 top200 및 5개 expert top30 union, 45+20+36 특징 순서, count 보정과 순위 결합을 바꾸지 않는다. 누락된 생산 코드는 아래 복원 계약으로 구현하며 사용자 승인 전 실행하지 않는다.
- NoID·MI4 원본 함수는 torch.device 인자를 받는다. FashionSigLIP encoder도 device 인자를 받는다. CLI의 MPS 제한과 모델 계산 자체를 구분한다.
- 최종 경로는 저장소 루트 submission.csv다. 전 사용자의 중복·범위·seen 제외를 검사하고 원본 export와 동일한 바이트로 배치한다.
- 새 실행 경로는 `run_pipeline.sh`에서 활성 Conda로 `python -m src.gpu.pipeline`을 실행하는 하나의 순차 파이프라인이다. 재사용 가능한 입력 생성은 `src.gpu.prepare`에 모은다. 별도 범용 DAG 프레임워크는 만들지 않는다.
- 원본 Kaggle 4개 파일을 기본 캐시에 받고 기존 worlds·ordering lock을 검증한다. 이 lock들은 수정하지 않는다. GitHub Release나 Mac 파일은 요청하지 않는다.
- 공개 checkpoint revision은 다음으로 고정한다. MiniLM `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, sentence-transformers/clip-ViT-B-32 `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f`, BGE-base `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`, BGE-large `d4aa6901d3a41ba39fb536a557fa166f842b0e09`. 공개 모델 API에서 확인한 값이다.
- MiniLM·BGE 짧은 텍스트는 기존 `features.item_text`를 그대로 쓴다. 카테고리도 기존 생성기를 쓴다. BGE-large-rich는 기존 `encode_large`의 길이512·문자수순 batch16·정규화·행 순서 복원을 유지하고 MPS 지정만 CUDA 우선으로 바꾼다.
- 리뷰의 미기록 부분은 제공된 각 행의 비어 있지 않은 title과 text를 줄바꿈으로 연결하고, MiniLM 길이256·L2 정규화·float16으로 고정한다. `review_minilm.npz`에 user/item/emb를 저장한다. 전체 train 키와 1:1 일치를 확인하고 world별 평균은 기존 `review_agg`의 float64 집계를 재사용한다. 과거 미저장 스크립트를 정확히 복원했다는 주장은 하지 않는다.
- CLIP의 미기록 부분은 기존 `fashion_images`가 제공 URL에서 받은 MAIN 이미지를 기록에 있는 sentence-transformers/clip-ViT-B-32와 표준 preprocess로 encode·L2 정규화한다. 누락 이미지는 성공 이미지의 평균 벡터를 그대로 넣어 기존 `Preferences`의 norm 판정을 유지한다. 다른 이미지 모델로 교체하지 않는다.
- 원래 base attention validation 설정은 미저장이다. `src.train`의 text+cats, d128/layers2/heads4, dropout .2, mask .2, max_len64, lr .001, wd .01, batch256, views2, random20% split seed0, 학습 seed0..9, 예산60epoch/patience5로 새 validation을 실행한다. split/inner는 새 summary의 best_epoch를 기존 코드로 재사용하고 full10seed는 기록대로 7epoch로 고정한다.
- g1/g2/g3와 s0/s1/s2/test의 45열 후보, legacy aug123용 s3를 기존 생성기로 만든다. s0는 `R.build_val_frame` + time/episode/CG 특징으로 필요한 45열만 저장하며 사용하지 않는 latent 모델은 학습하지 않는다.
- 대조군은 `push_runner.prepare`의 joint20, 기존 fashion_gram/cross/launch, FashionSigLIP, MI4 seed0(s0 예산12·나머지8epoch), NoID seed0(s0 예산30·나머지29epoch)를 사용한다. 5-seed GPU expert는 별도 E1 실험으로만 비교한다.
- legacy review/time attention3seed를 기존 CLI로 validation·split1/2·full 학습하고 기존 특징을 만든다. aug123은 s0/s1/s2/s3, aug12_rt는 s0/s1/s2를 쓰며 원래 XGBoost3seed·500round·전체 후보 학습을 유지한다. count0.8 재추론은 원래 make_29_30의 필요한 두 분기만 재사용한다.
- 주력은 기존 `src.gpu.stack fit --label control`과 `--deployment`로 학습한다. XGBoost3seed1500round, 20% 음성/가중치5, CatBoost1000, 50:50 혼합, 최종4:1:1/gamma.15/edge1.5를 유지한다. control이므로 개선 실험의 promotion을 위조하지 않는다.
- historical #41은 비교 보고서 전용이며 새 export의 전제에서 뺀다. `context_export.verify`의 reference를 명시적 optional로 바꾸고 cohort·범위·중복·seen 검증은 모두 유지한다. 자기 자신을 과거 참조로 전달하지 않는다.
- 37GiB의 여유에 전체 중간 파일을 영구 저장하지 않는다. 새 pickle·joint 구성요소·inner-world 중간 출력은 실행 전용 `/dev/shm` scratch에 둘 수 있게 한다. 기존 사용자 파일은 이동·삭제하지 않는다. 모델과 최종CSV는 디스크에 남긴다. 두 filesystem의 여유를 확인해 최소5GiB를 유지한다. RAM scratch는 재부팅하면 사라지므로 필요하면 재생성한다.
- 최적화 지표는 고정 s0의 공식 capped micro Recall@20과 사용자별 정답 수다. 원본 world·후보·평가 분모를 동결한다. XGB3seed 개별·평균, Cat 혼합, 사용자 짝/홀 차이를 기존 `stack.compare`로 기록한다. 기존 gate는 bag≥+40, 각seed≥−10, 양쪽parity≥0, 혼합≥+30이다. 반복 s0 선택의 낙관성과 Public 미확인을 명시한다.
- E0는 observed와 shuffled ordering을 각각 control에 비교하고 observed가 shuffled보다도 높은 경우만 채택한다. E1은 기존5seed NoID/MI4와 s0/s1/s2 standalone 결과를 기록한 뒤 control과 같은 스택에서 비교한다. 둘 다 통과하면 e1_ordering을 e1과 비교한다. 비교 결과와 동일한 recipe만 deployment에 사용하며 기존 promotion gate를 우회하지 않는다.
- 종료 조건은 E0/E1 및 통과 시 결합 비교를 마치고, 통과 후보 중 검증 혼합 정답 수가 가장 높은 구성 또는 control의 실제 submission.csv가 검증되는 것이다. 실제 점수 개선이 없으면 그 사실을 그대로 보고한다.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-01 | Conda/CUDA가 없으면 변경 전에 실패 | Mac 인증·Release upload는 제거 |
| A2 | AT-02 | 미기록 복원 설정 명시, 원본 world lock 불변 | 미기록 입력 때문에 과거 예측값 일치는 요구하지 않음 |
| A3 | AT-03 | 입력identity, 기존 파일 비덮어쓰기, 용량 경계 | 외부 서비스로 공개하지 않음 |
| A4 | AT-04 | 참조CSV 없이 검증, 잘못된 출력 거부 | Kaggle Public 평가 미실행 |
| A5 | AT-05 | 같은 분할·후보·분모, seed별·parity 게이트, shuffled 음성대조 | 실제 Public은 Kaggle 제출 전 미확인 |

### AT-01 — 서버 단독 원데이터와 특징 생성
- Requirement: A1
- Preconditions / data: 현재 Conda base, GB10, Kaggle token, 원데이터와 생성 배열 없음.
- Actions: 새 prepare로 원데이터·공개 모델을 받고 기존 worlds/ordering 검증과 전체 입력의 키·shape·유한성·hash 검사를 실행한다.
- Expected outcome: Mac/Release 접근 없이 필요한 입력이 생성되고 world7개가 고정 lock과 일치한다. 새 manifest에 checkpoint revision과 복원 설정이 남는다.
- Verification: 실제 CLI 로그, 데이터 건수, 배열shape, hash, 기존 verify exit 0.
- Owners: implementer main; executor main
- Evidence required: 다운로드 출처, manifest, worlds/ordering 출력.

### AT-02 — 현재 모델 구성 유지
- Requirement: A2
- Preconditions / data: AT-01의 실제 데이터와 명시한 복원 설정.
- Actions: 기존 후보 생성·feature 함수·학습 함수를 호출하고 101열 순서와 model spec·고정epoch·seed·혼합 설정을 기록한다.
- Expected outcome: 45+20+36열, 기존 NoID/MI4, 원래 XGB/Cat/legacy 레시피와 최종4:1:1을 사용한다. 구조·손실·분할 변경 없음.
- Verification: source 변경 대상, 실행command/log, 저장 model spec과 feature manifests.
- Owners: implementer main; executor main
- Evidence required: 학습 설정과 특징명, 실행 로그, 변경 대상 목록.

### AT-03 — 학습과 추론 실제 완료
- Requirement: A3
- Preconditions / data: 전체 입력 생성 완료, disk/scratch 여유 확인.
- Actions: run_pipeline.sh를 실행해 validation·deployment·legacy count-score·main export까지 기다린다.
- Expected outcome: 전체 단계 exit 0. 주력 completion과 입력identity를 검증할 수 있고 실제 모델의 예측이 생성된다. 기존 사용자 데이터를 삭제하지 않는다.
- Verification: 프로세스 종료 코드, 기존 finished 검사, 생성 모델·예측 파일, 용량.
- Owners: implementer main; executor main
- Evidence required: 단계별 완료 로그와 model receipts.

### AT-04 — submission.csv 실제 출력
- Requirement: A4
- Preconditions / data: historical #41 CSV 없음, AT-03의 새 추론 있음.
- Actions: rank411 출력을 root submission.csv에 배치하고 강한 cohort 검사와 `python -m src.validate_submission submission.csv`를 실행한다. optional reference 회귀 테스트로 잘못된 seen/중복 등의 거부도 확인한다.
- Expected outcome: 36,043명, 각20상품, 중복·범위밖·seen 없음, 헤더user_id,item_id, validator OK. rank411과 같은 SHA256.
- Verification: 실제 파일 hash, cohort와 전체 추천 검사, 한정 회귀 테스트.
- Owners: implementer main; executor main
- Evidence required: CSV 경로, SHA256, rows, validator 출력.

### AT-05 — 점수 개선 실험과 최종 선택
- Requirement: A5
- Preconditions / data: 실제 control validation 결과와 동일한 world·후보·데이터 identity.
- Actions: 기존 ordering observed/shuffled와 E1 5-seed 비교를 실행한다. 각각 control과 비교하고 둘 다 통과하면 결합을 e1과 비교한다. 게이트와 검증 혼합 정답 수로 최종 구성을 선택한다.
- Expected outcome: 결과마다 학습seed·분모·정답·delta·promote가 남는다. 불통과 실험은 채택하지 않고 가장 나은 통과 모델로 추론한다. 임계값을 결과에 맞춰 낮추지 않는다.
- Verification: 기존 compare/require-promotion, standalone report, 고정된 입력/recipe 해시, 최종 선택 기록.
- Owners: implementer main; executor main
- Evidence required: baseline과 후보의 검증 보고서, 최종 선택 이유, 해당 모델의 deployment completion.

### Execution record
Candidate: server-source-v1. 소스 해시: `runs/gpu_ladder/pipeline/source.sha256`. 실제 전체 실행 exit 0, wall time 37,148.65초. 선택된 ordering deployment와 submission.csv 검증 완료.

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | Kaggle 5개 파일과 이미지 19,543개·결측4개 준비. prepare all exit 0; 세계7개와 리뷰615,942행 hash 검증 통과; text/review/CLIP/Fashion 전체 배열 생성. `runs/gpu_ladder/pipeline/prepare.log`, 각 prepare/Fashion manifest | — |
| AT-02 | PASS | control validation spec 101열(45+20+7+13+8+4+4), ordering deployment 106열. XGB1500·3seed/Cat1000·50:50/count0.8 동일; 기존 모델 함수로 실제 학습. `runs/gpu_ladder/stack/{control/validation,ordering/deployment}/spec.json`, 각 모델·특징 manifest | — |
| AT-03 | PASS | `run_pipeline.sh` 전체 exit 0, 모든 단계 완료. 선택 deployment의 finished 검사와 실제 예측·모델 저장 완료. `runs/gpu_ladder/pipeline/run.log`, `stack/ordering/deployment/completion.json` | — |
| AT-04 | PASS | `submission.csv`: 36043명×20개, unique user36043, seen0; 강한 cohort/중복/범위 검사 및 CLI `OK`. rank411과 SHA256 `440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5` 동일. `pipeline/submission.json`, `logs/validate_submission.log` | — |
| AT-05 | PASS | 분모123263에서 control8993, ordering9298, shuffled8987, e1 9018. ordering은 control·교란 양쪽 모든 게이트 통과. E1은 bag/짝홀/mixture 미달로 제외하여 조건부 결합 미실행. 선택 모델 require-promotion·deployment·CSV 완료. `pipeline/selection.json`, 각 validation/compare_*.json | — |

## Tasks
### Phase 1: 서버 실행 경로
- [x] T1 원데이터와 공개 encoder로 필요한 입력을 만드는 prepare
  - files: `src/gpu/prepare.py`, `src/encode_large.py`
  - scenarios: AT-01, AT-02
  - refs: 텍스트·이미지, 복원 근거, 공개 인코더 API, snapshot API
  - check: 실제 prepare 출력과 전체 입력manifest, world/order 검증
- [x] T2 기존 producer를 순서대로 호출하는 학습·추론 driver와 Conda launcher
  - files: `src/gpu/pipeline.py`, `run_pipeline.sh`, `scripts/gpu_setup.sh`
  - scenarios: AT-01, AT-02, AT-03
  - refs: 후보와 legacy 모델, 서버 학습·내보내기, 특징·neural 전문가
  - check: 실제 전체 pipeline 종료와 model completion
- [x] T3 historical CSV 의존성을 제거하고 제출 검증 유지
  - files: `src/context_export.py`, `src/gpu/stack.py`, `tests/test_gpu_stack.py`
  - scenarios: AT-04
  - refs: 제출 계약, 서버 학습·내보내기
  - check: optional reference 한정 회귀 테스트, 실제 CSV 검증

### Phase 2: 실행과 전달
- [x] T4 frozen candidate로 입력 다운로드·학습·추론 완료
  - files: `artifacts/**`, `runs/**`, `submissions/**`, `submission.csv`, `plan/server-submission.md`
  - scenarios: AT-01, AT-02, AT-03, AT-04
  - refs: 전체 producer 계약
  - check: `run_pipeline.sh` exit 0, 실제 model/CSV 검사
- [x] T6 고정 평가에서 개선 후보를 비교하고 선택 모델로 최종 추론
  - files: `runs/gpu_ladder/**`, `submissions/**`, `submission.csv`, `plan/server-submission.md`
  - scenarios: AT-05, AT-04
  - refs: docs/GPU_RUNBOOK.md의 E0/E1 및 스택 게이트, 기존 gpu.ordering/report/stack
  - check: control·observed·shuffled·E1 결과와 통과 여부, 선택 모델의 require-promotion과 CSV 검증
- [x] T5 실행 절차와 관측 결과 갱신
  - files: `README.md`, `docs/GPU_RUNBOOK.md`, `docs/GPU_VERIFICATION.md`, `plan/server-submission.md`
  - scenarios: AT-01, AT-04
  - refs: 실행 로그와 입력/모델manifest
  - check: Mac 전제 없는 절차, 복원 한계와 실제 CSV 검증 결과 명시

## Verification
- Build / lint / typecheck: 변경 shell의 bash -n, 새 Python과 변경 함수의 한정 ruff.
- Tests: `python -m pytest tests/test_gpu_stack.py -q`를 candidate 고정 후 한 번 실행한다. 실패하면 원인 수정 뒤 영향 범위만 재실행한다.
- Smoke: 합성 제출을 완료로 간주하지 않는다. 실제 전체 pipeline과 실제 submission.csv 검증을 요구한다.
- Throughput checkpoint: 읽기 전용 scout2명으로 후보 생성과 최종 결합을 독립 추적했다. 구현은 공유된 기존 producer와 밀접하므로 main이 담당한다. 모델 계산 병렬화·근사로 레시피를 바꾸지 않고 파일별 검증과 scratch 배치로 용량을 지킨다.

Results (filled during run):
- 원데이터 다운로드와 `python -m src.gpu.prepare all` 완료(exit 0). item text (19547,384), BGE (19547,768), rich BGE (19547,1024), review (615942,384), CLIP (19547,512), Fashion image/text 전체 catalog 생성.
- 변경 Python 한정 ruff, 셸3개 bash -n, 실제 Conda `run_pipeline.sh --help` 통과.
- export 기존 계약2개 통과·historical CSV1개 skip. optional-reference 회귀는 fixture의 timestamp/rating 누락을 고친 뒤 1 passed; 실제 최종 CSV도 강한 검증과 CLI `OK`를 확인했다.
- 계획한 stack 테스트 파일의 나머지 범위도 검사했다: `-k 'not export'`는 52 passed, 5 skipped, 4 deselected. export/rest를 합쳐 전체 파일 범위를 확인했다.
- `run_pipeline.sh` 전체 실행 완료(exit 0). ordering 모델로 실제 제출 파일을 생성·검증했다. README/runbook/verification에 절차와 실제 결과를 기록했다.
- 초기 attention seed는 독립 프로세스 최대5개로 실행한다. 각 모델의 목적함수·정밀도·optimizer·epoch 계산은 기존 함수를 그대로 사용한다.
- prepare 완료 직후 디스크32GiB, scratch44GiB 여유 확인. 중복 pickle·joint 원본·내부 세계는 전용 scratch로 배치하고 final test 모델·CSV는 디스크에 둔다.
- 고정 검증에서 ordering은 control 대비 bag +355, 혼합 +305로 모든 게이트 통과. E1은 bag +7, 혼합 +25이며 bag·짝홀·mixture 미달로 제외했다. 임계값 변경·추가 실험·Kaggle 업로드는 하지 않았다.
- 최종 산출물 `submission.csv`, 영수증 `runs/gpu_ladder/pipeline/submission.json`. 전체 실행 10시간19분, 5-seed expert만 로그 기준 약3시간40분이었다.

## Risks and open questions
- 리뷰 MiniLM producer, 옛 CLIP 전체 전처리, base attention validation 설정이 저장되지 않았다. 사용자는 과거 결과 차이를 허용하고 점수 개선을 지시했다. 복원 설정을 고정하고 검증 가능한 새 학습으로 진행한다.
- 사용자 승인에 따라 정확 재현을 목표에서 제외한다. Public 점수 상승은 사전 보장하지 않으며 고정 검증과 음성대조로만 채택을 결정한다.
- 실행 시작 전 관측은 디스크37GiB, RAM 가용112GiB, /dev/shm 여유44GiB였다. 사용자 기존 파일을 삭제하지 않았다. 전용 tmpfs 중간 캐시는 재부팅 시 사라지며, 최종 test 모델·deployment 예측·CSV는 디스크에 보관했다.

## Plan review
- Round 1 — reviewer: self (OpenAI gpt-6-astra) — mode: self — digest: eb8b14c7d480 — verdict: PASS
  - B1–B6 자체 검토. 사용자 추가 지시를 A5/AT-05/T6에 반영했다. 두 독립 scout의 소스 추적 결과와 기존 평가·promotion 계약을 사용한다. 목표는 검증 기반 선택이며 Public 점수를 보장하지 않는다.

## Changes
- 이전 gpu-input-download 계획은 사용자 요구에 따라 abandoned로 종료했다. 파일 수신만 하는 계획에서 실제 학습·추론·CSV 완성으로 목표를 변경했다.
- 미기록 부분 복원과 점수 개선을 위한 학습·추론을 사용자가 승인했다. A5/AT-05/T6으로 고정 평가·E0/E1 비교·최종 선택을 추가하고 별도 확인 없이 실행한다.
