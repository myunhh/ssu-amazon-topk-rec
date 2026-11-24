# 서버 결과 확인과 실험 재개

2026-11-17 현재 서버 상태를 기준으로 한다. 모든 명령은 프로젝트 루트에서 실행한다. 과거 Mac 전송 절차가 아니라, 완료된 제출본 보존과 현재 재개 조건을 안내한다.

## 1. 이미 생성된 제출본을 사용한다

현재 제출본은 `submission.csv`이며 `submissions/ordering_rank411.csv`와 바이트가 같다. 선택 모델은 `ordering`이다. Public 0.07931은 사용자 보고이며 이번 갱신에서 Kaggle를 재조회하거나 제출하지 않았다.

```sh
conda activate base
python -m src.validate_submission submission.csv
sha256sum submission.csv submissions/ordering_rank411.csv
```

정상 결과는 `OK`와 두 파일에 같은 SHA256이다.

```text
440c05a838e5186bd25342fc3aaab024f10f95165c215654e02e65f4dbbc75a5
```

검증 영수증은 `runs/gpu_ladder/pipeline/submission.json`이다. 36,043명 각각에 중복 없는 미관측 상품 20개를 담는다. `ordering_rank111.csv`는 함께 생성된 대안이며 Public 점수는 미측정이다. 과거 번호 #41과 현재 rank411을 같은 파일로 취급하지 않는다.

최신 `hillclimb_07931`은 미채택이다. `export.json`의 `status`는 `not_promoted`, `new_csv`는 `null`이다. 그 결과로 기존 CSV를 교체하거나 제출 파일 생성을 강제하지 않는다.

## 2. 현재는 캐시 복구 없이 학습을 재개할 수 없다

`runs/gpu_ladder/pipeline/scratch.json`이 가리키는 `/dev/shm/amazon-topk-azlcujj9`는 현재 없다. 이 디렉터리를 가리키는 symlink 66개가 끊겨 있다. 목록과 관측 시각은 [ACCESS_LIMITS.json](ACCESS_LIMITS.json)에 있다.

영향 범위는 내부 검증 world의 후보·특징과 test 이외의 expert 체크포인트다. 디스크에 남은 제출 CSV, validation·deployment 결과 JSON, 최종 모델과 로그는 구분해 보존한다. 단계 완료 JSON이 남았다고 입력까지 남았다고 판단하지 않는다.

`src/gpu/pipeline.py`의 `scratch_layout`은 기존 receipt의 디렉터리가 없으면 `Scratch storage disappeared` 오류를 내도록 구현돼 있다. 기존 실행에 다른 `--scratch`를 지정하는 것도 거부한다. 이 동작은 소스에서 확인했으며 오류를 재현하려고 학습 런처를 실행하지 않았다.

재학습이 필요하면 다음 조건을 먼저 충족한다.

1. 기존 CSV·결과·최종 모델·설정·로그를 보존한다.
2. 새 작업 디렉터리에서 원데이터를 재구성할지, 기존 실행을 복구할지 별도 계획으로 정한다.
3. 충분한 지속 저장소를 확보한다. 새 실행은 `--scratch`로 아직 없는 지속 저장소 경로를 선택할 수 있다.
4. 현재 소스·인코더 revision·world·ordering lock를 기준으로 검증한다. 과거 모델이나 CSV와의 바이트 동일성을 요구하지 않는다.

이번 최신화에서는 캐시 복구, 파일 삭제, receipt 수정, 재학습을 하지 않았다. 사라진 디렉터리의 원인은 확인하지 않았다. tmpfs 특성만으로 재부팅이 원인이었다고 단정하지 않는다.

## 3. 현재 실행 경로는 Conda와 원데이터 재구성이다

기존 서버는 Conda `base`, Python 3.13.9, Linux ARM64, NVIDIA GB10을 사용했다. 실행 당시 torch는 2.14.1+cu130이었다. 실제 환경 검증은 [GPU_VERIFICATION.md](../docs/GPU_VERIFICATION.md), 명령 전체는 [GPU_RUNBOOK.md](../docs/GPU_RUNBOOK.md)에 있다.

런처는 `$CONDA_PREFIX/bin/python`을 사용한다. Mac `.venv`, `uv`, GitHub Release 입력 묶음은 현재 필수 경로가 아니다. 이미 설정된 환경을 다시 설치하지 않는다. 새 서버의 최초 설정에만 `scripts/gpu_setup.sh --env-only`를 쓴다. 인자 없는 setup은 데이터 다운로드와 인코더 특징 생성까지 수행한다.

현재 원데이터 기반 pipeline은 다음 순서다. 아래는 재구성 승인을 받은 새 실행의 단계이며, 지금 캐시가 사라진 작업공간에서 바로 실행하라는 지시가 아니다.

| 단계 | 실행 내용 |
|---|---|
| `prepare` | 대회 원데이터, MiniLM·BGE·CLIP·FashionSigLIP 준비 |
| `base` | 기본 Attention 10-seed와 리뷰 평균 |
| `frames`, `features` | 후보·45개 기본 특징과 joint20·Fashion Gram7·cross13·launch8 |
| `experts`, `legacy` | 기존 seed0 NoID·MI4, legacy 두 모델 |
| `control` | 101개 특징의 서버 XGBoost·CatBoost 기준 학습 |
| `improve` | 실제·교란 ordering, E1 5-seed, 통과한 경우 결합 비교와 선택 |
| `submit` | 선택 레시피의 test 학습·추론과 CSV 검증. Kaggle 업로드가 아님 |

전체 진입점은 `./run_pipeline.sh`다. 완료된 이번 실행의 소스 해시는 `runs/gpu_ladder/pipeline/source.sha256`에 있다. 현재 소스 8개와 일치함을 갱신 시 확인했다.

과거 `TRANSFER_STATUS.json`의 stack 72/127 및 Gram 8/8은 이전 Release 이름 비교 기록이다. `STACK_FILES.txt`, `GRAM_FILES.txt`는 과거 전송 목록이다. 현재 원데이터 경로를 위해 나머지 55개를 업로드할 필요는 없다. `gpu_setup.sh stack`, `gpu_setup.sh images gram`은 현재 인자가 아니다.

과거 40·41번 CSV를 요구하는 `stack check`도 현재 재구성 검증으로 사용하지 않는다. 서버의 입력 spec·completion과 제출 validator가 현재 근거다.

## 4. 채택된 모델과 실패한 실험을 구분한다

현재 레시피는 [INCUMBENT_RECIPE.json](INCUMBENT_RECIPE.json)의 최상위에 있다. 과거 #41은 그 파일의 `historical_41`에 있다.

- `ordering`은 원래 101개 특징에 관측 순서 5개를 추가했다. NoID·MI4는 seed0 구성을 유지했다.
- 스택 고정 게이트는 XGB bag3 +40 이상, 각 seed −10 이상, 사용자 짝·홀 비감소, Cat50 혼합 +30 이상이다.
- 실제 ordering은 `control`과 `ordering_shuffled` 양쪽의 고정 게이트를 통과했다. 교란 모델은 배포 대상이 아니다.
- E1의 NoID·MI4 5-seed는 실행했지만 bag·짝홀·혼합 게이트를 통과하지 못했다. `e1_ordering`은 실행하지 않았다.
- 최신 ranking 후보는 pairwise 10%, CatBoost 50%다. 전체 +18과 seed 최저 −28 때문에 미채택됐다. 확인 사용자 +16만 보고 승격시키지 않는다.

정확한 수치와 모든 탐색 arm은 [EXPERIMENTS_RECENT.md](EXPERIMENTS_RECENT.md#13-서버-실행과-최신-추가-실험-2026-11-17)에 있다. `pipeline/selection.json`의 `public_score: unmeasured`는 CSV 생성 당시 기록이다. 이후 사용자 보고 0.07931을 반영하려고 원본 receipt를 고치지 않는다.

현재 9,298과 미채택 9,316은 주력 혼합의 s0 적중 수다. 최종 legacy 두 모델을 포함한 4:1:1 전체 CV도, Public 점수도 아니다.

## 5. 남은 실험은 별도 승인 후 진행한다

E1-long, E2의 Qwen3-Embedding-8B·SigLIP2-so400m, E3 이미지 타워 미세조정, E4 Gram 교체는 현재 서버에서 NOT_RUN이다. 기존 runbook의 시간·VRAM 추정은 새 측정값이 아니다. 실행하려면 입력을 복구하고 단계별 조건·대조군·예산을 먼저 고정한다.

`AGENTS.md`의 `Qwen/Qwen3-14B + LoRA + RAG`는 나중에 설계할 별도 텍스트 추천 실험이다. RAG는 사용자의 과거 관측 구매·평점·리뷰를 제공하는 방향이다. 모델 다운로드·구현·학습은 승인되지 않았다. CoT, 학습 데이터, LoRA, 평가 절차도 아직 정하지 않았다. Qwen3-Embedding-8B나 Qwen3-VL로 바꾸어 기억하지 않는다.

최종 블렌드 CV는 여전히 남아 있다. 새 주력과 `aug123`, `aug12_rt`의 같은 분할 out-of-sample 예측을 마련하고, 실제 제출의 percentile rank·분포 remap·gamma 0.15·edge 1.5를 동일하게 적용해야 한다. 기존 주력 적중 수로 전체 CV를 대신하지 않는다.

보고서에는 미사용·실제 순서·교란 순서, E1과 ranking 미채택, 반복 s0 선택 편향, ordering의 저장 순서 의존성과 일반화 한계를 남긴다.

## 6. 증거와 제출 선택을 보존한다

프로젝트 루트에서 현재 인수인계 파일의 checksum을 확인한다.

```sh
sha256sum -c handoff/CURRENT_SNAPSHOT.sha256
```

`SNAPSHOT.sha256`는 이전 Mac 전송 패키지 기록이다. 현재 서버에서 그 1,590개 원본 전체가 존재한다고 가정하지 않는다. 이번 갱신은 새 tar를 만들지 않았으며, 과거 tar에 최신 서버 결과가 들어 있다고 주장하지 않는다.

과거 값은 `RESULTS_RAW.jsonl`, `LOGS_RAW.jsonl`, `METRICS.csv`에서 찾는다. 현재 서버의 접근 가능한 원본은 `SERVER_EVIDENCE.jsonl`에서 source 경로로 찾는다. 현재 파일과 과거 보관 기록이 같은 경로라도 내용이 다를 수 있다.

Kaggle 최종 선택은 아직 UNKNOWN이다. 저장된 마감은 2026-12-04 23:59:59 KST다. 마감 전 인증된 Submissions 화면에서 실제 파일과 선택 상태를 확인한다. 검증된 더 높은 Public 점수 없이 0.07931 제출을 더 약한 파일로 교체하지 않는다.

`src.kaggle_submit watch`, `runs/auto_submit/` 자동화, `gpu_push_results.sh`를 기본 재개 단계에 넣지 않는다. 업로드·최종 선택 변경·commit/push는 별도 승인 대상이다.
