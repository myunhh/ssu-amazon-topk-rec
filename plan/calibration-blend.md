---
title: tgt12와 row10의 점수·순위 결합과 로컬 CV
slug: calibration-blend
status: done
created: 2026-11-24
tier: base
review: passed
---

# tgt12와 row10의 점수·순위 결합과 로컬 CV

## Request
> 다음 제출 파일 만들어줘.

> row 10도 그렇게 점수가 떨어지는거는 아니라서 tgt12 + row10 되나?

> 둘다 해서 로컬 CV로 검증 후 5개 후보 알려줘

| ID | Decision | Confirmed |
| --- | --- | --- |
| D1 | 다음 제출 파일을 만든다. 업로드는 사용자가 한다. | 사용자 요청 및 프로젝트 메모리 |
| D2 | 후보 확장보다 `pc_tgt12`와 `pc_row10` 결합을 먼저 다룬다. | 2026-11-24 사용자 작업 중 요청 |
| D3 | 기존 파일의 Public은 각각 0.08958과 0.08954다. | 사용자 스크린샷, `runs/dse_rerank/public_scores_20261124.json` |
| D4 | 원점수 결합과 CSV 순위 결합을 모두 로컬 CV에서 평가한 뒤 5개 후보를 전달한다. | 2026-11-24 실행 선택 질문에 대한 사용자 명시 지시 |

## Goal
사용자가 다음 제출에 쓸 수 있도록 두 결합 방식의 고정 후보 10개를 dev·holdout에서 비교하고, 중복 추천을 제외한 상위 5개의 CSV와 검증 근거를 만든다.

## Acceptance criteria
- [x] A1 `dse_results/calib_blend/dev.json`과 `holdout.json`에 두 원본과 고정 후보 10개의 적중·기준 대비 차이·분모가 기록된다. dev 부모는 10,340과 10,345, 분모는 123,263으로 재현되어야 한다. `cv.json`에 두 분할의 합산 Recall@20 순서와 중복을 제외한 선택 결과가 기록된다.
- [x] A2 CV 순서에서 선택한 다섯 `runs/dse_rerank/cb_<method>_t<percent>_main.csv`가 생성되고 각각 `python -m src.validate_submission <file>`에서 OK를 반환한다. 파일마다 test 사용자 36,043명 전원에게 중복 없는 미관측 상품 20개를 제공하며, 부모 또는 서로 간에 전체 추천 상품 집합이 동일하지 않다.
- [x] A3 `dse_results/calib_blend/endpoints.json`에서 복원한 두 원본 CSV의 SHA256이 기존 파일과 일치한다. 모든 새 파일은 SHA256·방식·비중·두 분할 CV 값·부모 파일·검증 결과를 담은 영수증을 갖고, 두 번째 export는 덮어쓰기를 거부한다. 사용자별 상품 집합 기준 부모 및 파일 간 차이를 보고한다.
- [x] A4 기존 `before.sha256`, `round1_records.sha256`, 기존 near/lb/pc CSV 영수증이 모두 일치한다. 검증 문서와 R624 추적 행에 결과를 기록하고 Public은 미측정으로 남긴다.

## Won't
- 후보 확장, 새로운 기본 모델·LoRA 학습, 사전 고정한 10개 밖의 추가 비중 탐색, 원본 CSV 덮어쓰기.
- Top20 CSV 순위 결합과 전체 후보 점수 결합의 정보를 혼동하기. 두 방식은 별도 후보로 평가한다.
- dev 적중 차이를 Public 점수로 환산하거나 0.09 돌파를 보장하기.
- 업로드, commit, push, 패키지 설치, 다른 작업의 scratch나 데이터 삭제.

## References
| Topic | Source | Docs version | Project version | Used by |
| --- | --- | --- | --- | --- |
| 원점수와 보정 | `scripts/post_calib.py`: blend, transformed; `scripts/list_mlp.py`: parts_of | 현재 저장소 | 현재 저장소 | T1,T2,T3 |
| 재생성·격리 | `scripts/dse_rerank.py`: prepare, release; `scripts/cf_cases.py`: case_env, in_case, rebuild_frames | 현재 저장소 | 현재 저장소 | T1,T2,T3 |
| 순위·CSV | `scripts/dse_rerank.py`: Scorer; `scripts/lb_probe.py`: csv_bytes; `src/validate_submission.py` | 현재 저장소 | 현재 저장소 | T1,T2,T3 |
| 실행 순서 | `dse_results/run_postcal.sh`; `plan/post-calibration.md` | 완료된 이전 실행 | 동일 실행 환경 | T1,T2,T3 |
| 사용자별 점수 합 | https://numpy.org/doc/2.3/reference/generated/numpy.bincount.html | NumPy 2.3 | 2.3.5 | T1 |
| 파일 잠금 | https://docs.python.org/3.13/library/fcntl.html | Python 3.13 | 3.13.9 | T1 |
| 기존 결과 | `dse_results/postcal/dev.json`; `runs/dse_rerank/pc_tgt12_export.json`; `runs/dse_rerank/pc_row10_export.json` | 2026-11-23 실행 | 현재 파일 | T2,T3,T4 |

Version mismatches: 없음. `docs/refs`와 Context7 도구가 없어 설치된 버전에 맞는 공식 문서를 직접 읽었다. pandas 3.1.1의 CSV 직렬화는 기존 `lb_probe.csv_bytes`를 재사용한다.

Proposed docs/refs/manifest.json additions: 없음. 새 참조팩은 만들지 않는다.

## Contracts
- 측정된 부모 파일 차이: 36,043명 중 14,601명의 추천 상품 집합이 다르다. 사용자당 평균 19.566295813334072개가 겹치며 양쪽 각각 고유 추천은 총 15,632개다. 같은 기본 모델의 보정 차이이므로 독립 모델 앙상블이 아니다.
- dev, holdout, final은 기존 case를 사용한다. holdout은 seed 2026111901의 기존 재분할이다. dev와 holdout은 같은 데이터에서 만든 겹치는 두 로컬 분할이지 서로 독립적인 2-fold 표본이 아니다. 결과 명칭은 `two_local_splits`로 기록한다.
- dev와 final의 `runs/dse_scores`는 이전 정상 release로 현재 없다. 각 case에서 prepare → `stack_blend.py scores` → `list_mlp.py fit`으로 원점수를 복원한다. 기존 설정·seed를 그대로 쓰며 새로운 모델 종류를 학습하지 않는다.
- 공통 점수 p는 `post_calib.blend(scorer)`로 얻는다. `a = transformed(scorer, p, observed, VARIANTS['tgt12'])`, `b = transformed(..., VARIANTS['row10'])`를 사용한다.
- `score` 방식: 같은 Scorer의 `(user,item)` 순서인 1차원 float64 배열을 사용한다. 사용자별 합 A_u, B_u로 각각 나눈 뒤 `q_w = w*a/A_u + (1-w)*b/B_u`로 결합한다. 점수가 유한·비음수이고 사용자별 합이 양수인지 경계에서 확인하며 실패 시 멈춘다. 보정은 다시 적용하지 않는다.
- `rank` 방식: 각 부모의 Top20만 사용한다. 합집합 상품에 `percent*rank_a + (100-percent)*rank_b`를 정수로 계산해 낮은 순서대로 20개를 뽑는다. 한쪽에 없는 상품의 순위는 21이다. 동점은 상품 id 오름차순이다. 이는 21위 이하 점수를 알 수 없는 CSV 결합의 근사이며 그 값을 실제 21위라고 주장하지 않는다.
- 후보 순서는 score_t80, score_t65, score_t50, score_t35, score_t20, rank_t80, rank_t65, rank_t50, rank_t35, rank_t20이다. 이름의 숫자는 tgt12 비중이고 나머지는 row10이다. 결과를 보고 다른 비중을 추가하지 않는다.
- `score` Top20은 `Scorer.top(q_w,0)`으로 구한다. 두 방식의 비중 0과 100 끝점은 원본 b와 a의 Top20과 정확히 같아야 한다. Top20 평가용 키는 Scorer.hits와 동일한 `user*10**6+item`이며, 이 구현의 원본 적중과 Scorer.hits 결과가 같아야 한다.
- 각 로컬 분할에서 원본·10개 후보의 Top20 int32 배열과 사용자별 적중 배열을 `dse_results/calib_blend/arrays/<case>/`에 저장한 뒤 scratch를 해제한다. 큰 프레임·전체 후보 점수는 영구 디스크에 복사하지 않는다.
- CV는 `sum(hits across dev,holdout)/sum(denominators)`로 계산한다. 후보 순서는 합산 적중 내림차순, 두 분할 중 작은 기준 대비 적중 차이 내림차순, 위의 고정 후보 순서로 정한다. 기준은 각 분할의 tgt12다. 별도의 성능 게이트는 없으며 음수 결과는 명시한다. Public 예측은 하지 않는다.
- 두 분할 모두에서 부모와 추천 집합이 완전히 같은 후보는 제외한다. 후보끼리 두 분할의 추천 집합이 모두 같으면 CV 순서상 첫 후보만 남긴다. 각 사용자 행을 상품 id로 정렬한 int32 little-endian 배열의 SHA256을 사용한다. `cv.json`에 전체 순위·제외 사유·상위 5개를 저장한다.
- final에서도 10개 후보를 계산하되 CV 순서대로 부모 또는 이미 선택한 파일과 추천 집합이 같은 후보를 건너뛰어 5개를 고른다. final의 정답·Public은 선택에 쓰지 않는다. 두 단계 중 어느 쪽에서든 서로 다른 후보가 5개 미만이면 그 사실을 기록하고 export를 중단한다. 부족분을 숨기거나 같은 추천을 다른 파일명으로 채우지 않는다.
- final 부모 CSV SHA256은 각각 `d76ada7a8a5fae246f86916eb6084e59abede92ef9b9af981713d04cee199423`, `19b4e719865875cb0a6c38cfe129350f9897b70a892d8b55be00890542f994d9`다. 각 끝점도 동일해야 한다. 불일치하면 새 CSV 쓰기 전에 멈춘다.
- `scripts/calib_blend.py`는 `evaluate --case dev|holdout`, `select`, `export`, `in-evaluate`, `in-export` 명령을 제공한다. 기존 C.Journal과 worker.lock LOCK_NB를 재사용한다. 기존 소스·학습 설정은 변경하지 않는다. CSV 직렬화는 lb_probe.csv_bytes의 `user_id,item_id` 및 행 순서를 동일하게 따른다.
- runner는 dev 복원·평가·해제 → holdout 복원·평가·해제 → CV 선택 → final 복원·부모 확인·export·재export 거부·해시 확인·해제 순서다. 실패한 case는 진단용으로 남기고 다음 단계로 진행하지 않는다. pipeline의 실제 종료 코드를 보존한다.
- case 명령은 `runs/cf_candidate_upgrade/execution`에서 `PYTHONPATH=$PWD:/home/yhmin/ssu-amazon-topk-rec/scripts /home/yhmin/anaconda3/bin/python`으로 실행한다. 해시 확인은 저장소 루트에서 한다.
- 시작 전 디스크 1 GiB와 tmpfs 40 GiB 이상 여유를 확인하며, 기존 rebuild_frames의 공간 게이트도 유지한다. 현재 디스크 약 2.3 GB, tmpfs 약 44 GB다. `/dev/shm/dskv_awq`는 건드리지 않는다. 여유가 부족하면 삭제하지 않고 멈춘다.
- 기존 near/lb/pc CSV와 영수증은 변경하지 않는다. 이번 출력 namespace의 CSV 또는 영수증이 존재하면 export가 `refusing to replace`로 실패한다. 검증 실패 시 이번 export가 새로 만든 해당 CSV만 제거한다.
- 영수증은 방식·비중·파일 SHA256·추천 집합 해시·두 분할 적중·합산 Recall·기준 대비 차이·부모와 평균 교집합·바뀐 사용자 수를 기록한다. `uploaded: false`, `public_score: null`이다.

## Scenarios
| Requirement | Happy path | Other checks | Not applicable (reason) |
| --- | --- | --- | --- |
| A1 | AT-02 | AT-01 | authorization: 로컬 계산이며 외부 계정 접근 없음 |
| A2 | AT-03 | AT-04 | authorization: 업로드 없음 |
| A3 | AT-03 | AT-01, AT-04 | — |
| A4 | AT-04 | — | boundary: 기존 영수증·기록과 숫자 대조 |

### AT-01 — 점수·순위 결합의 끝점과 경계
- Requirement: A1,A3
- Preconditions / data: T1 구현 완료. `user=[0,0,0,1,1,1]`, 각 사용자 상품 id `[0,1,2]`, `a=[0.6,0.3,0.1,20,30,50]`, `b=[5,3,2,0.5,0.2,0.3]`.
- Actions: 점수 방식의 비중 0과 1 순위를 원본과 비교하고 비중 0.5를 계산한다. a의 사용자 0 행에 7, 사용자 1 행에 0.01을 곱한 뒤 재계산한다. 별도 입력에서 a의 첫 사용자 행을 0으로 만들거나 a[0]을 NaN 또는 -1로 바꾼다. 순위 방식에는 `left=[[1,2,3]]`, `right=[[3,2,4]]`를 쓰고 이 작은 검사만 누락 순위를 k+1=4로 계산한다.
- Expected outcome: 점수 끝점 순위가 원본과 같다. 0.5 결과는 `[0.55,0.30,0.15,0.35,0.25,0.40]`이며 양의 행 스케일 변경 후에도 같다(rtol 1e-12, atol 1e-15). 잘못된 입력 세 가지는 ValueError. 순위 50% 결과는 `[2,3,1]`, 100%와 0%는 각각 left와 right다.
- Verification: 단일 throwaway 검사 출력. 파일은 유지하지 않는다.
- Owners: implementer main; executor main
- Evidence required: 검사 통과 출력.

### AT-02 — 두 로컬 분할 평가와 CV 선택
- Requirement: A1
- Preconditions / data: 각 case의 prepare·점수 생성 완료, 단일 worker 사용.
- Actions: `calib_blend.py evaluate --case dev`, holdout도 같은 명령으로 평가한다. 두 평가가 끝나면 `calib_blend.py select`를 실행한다.
- Expected outcome: dev 부모 적중 10340·10345와 분모 123263이 일치한다. 두 case 모두 부모의 직접 Top20 평가가 Scorer.hits와 같고, 두 방식 끝점 Top20이 원본과 같다. 후보 10개의 적중·차이·분모가 기록된다. cv.json은 계약의 합산·동점·중복 제외 규칙과 같고 최소 5개가 남는다. 재현 실패 또는 5개 미만이면 nonzero로 종료하고 final을 시작하지 않는다.
- Verification: dev.json, holdout.json, cv.json, 저장된 Top20·적중 배열로 숫자와 집합 해시를 대조한다.
- Owners: implementer main; executor main
- Evidence required: 두 분할 및 CV 표, 선택 후보 5개와 제외 사유.

### AT-03 — 부모 해시 재현과 제출 파일 5개
- Requirement: A2,A3
- Preconditions / data: AT-02 통과, final prepare·점수 생성 완료, 새 출력 경로가 존재하지 않음.
- Actions: export에서 두 부모와 두 방식 끝점의 해시를 확인한다. 10개 final 후보를 CV 순서로 검토해 중복을 제외한 5개를 쓰고 각각 validator CLI를 실행한다.
- Expected outcome: 부모·끝점 CSV가 계약 SHA256과 일치하고 validator 5개가 OK다. 각 영수증에 계약 필드가 있다. 최종 추천 집합은 부모 및 선택 파일끼리 모두 다르다. 부모 재현 실패나 서로 다른 후보 5개 미만이면 CSV 쓰기 전에 nonzero로 종료한다.
- Verification: endpoints.json, export.json, cb_*_export.json, validator 로그 및 추천 집합 해시.
- Owners: implementer main; executor main
- Evidence required: 5개 경로·SHA256·검증 결과·두 분할 CV 수치·추천 집합 비교 표.

### AT-04 — 덮어쓰기 거부와 기존 결과 보존·기록
- Requirement: A2,A3,A4
- Preconditions / data: AT-03 직후 final scratch가 아직 존재함.
- Actions: export를 다시 호출하고 실패 문구를 확인한다. 저장소 루트에서 `sha256sum -c dse_results/stack/before.sha256 --quiet`, `sha256sum -c dse_results/lb2/round1_records.sha256 --quiet`, 기존 near/lb/pc와 새 cb 영수증의 CSV 해시 대조를 한다. final을 해제한다. 문서·R624와 JSON 수치를 비교한다.
- Expected outcome: 두 번째 export가 `refusing to replace`로 실패하고 모든 기존 및 새 CSV 해시가 영수증과 같다. 문서의 10개 CV 결과와 선택된 5개 방식·비중·CV 차이·SHA 접두사가 JSON과 같고 Public은 미측정으로 표시한다.
- Verification: `logs/second_export.log`, `logs/run.log`, `logs/run.exit`, JSON·문서 대조 출력.
- Owners: implementer main; executor main
- Evidence required: 덮어쓰기 거부, 해시 통과, runner exit 0, 문서 수치 일치.

### Execution record
Candidate: —

| Scenario | Status | Observed result and evidence | Blocker |
| --- | --- | --- | --- |
| AT-01 | PASS | ruff 및 bash -n 통과. throwaway 검사: 사용자별 합 정규화, 행 척도 불변성, 두 방식 끝점, NaN/음수/영합 거부, 순위 누락·동점, 집합 중복 판정, 사용자별 적중 계산 통과. | — |
| AT-02 | PASS | logs/cv_verification.log: 두 case의 부모+10후보 Top20 총24배열을 숨긴 정답과 직접 대조. dev 부모10340/10345, holdout10298/10280, 분모각123263. 합산·정렬·중복검사통과. 선택 rank_t65,rank_t50,score_t80,rank_t80,score_t65. | — |
| AT-03 | PASS | endpoints.json identical=true: 두 부모 및 네 끝점 SHA256 일치. export.json 선택5개 각각36043명x20, validator OK, 추천집합서로다름. final 중복 제외 없음. logs/run.log 및 cv_verification.log. | — |
| AT-04 | PASS | 두번째 export refusing to replace, 고정 해시 두 목록 및 CSV영수증25개일치, final해제, runner exit0. docs/GPU_VERIFICATION.md와 R624의 10개 CV값·5개경로·SHA256및접두사·Public미측정 표기 대조통과. | — |

## Tasks
### Phase 1: 결합 경로
- [x] T1 점수·순위 결합, CV 선택과 case runner 구현
  - files: `scripts/calib_blend.py`, `dse_results/run_calib_blend.sh`
  - scenarios: AT-01,AT-02,AT-03,AT-04
  - refs: 원점수와 보정, 재생성·격리, 순위·CSV, 사용자별 점수 합, 파일 잠금, 실행 순서
  - check: `/home/yhmin/anaconda3/bin/python -m ruff check scripts/calib_blend.py`; `bash -n dse_results/run_calib_blend.sh`; AT-01
  - evidence: scripts/calib_blend.py 및 run_calib_blend.sh 구현. AT-01 PASS.

### Phase 2: 재현과 제출
- [x] T2 dev·holdout 복원·평가·해제 후 CV 선택
  - files: `dse_results/`, `runs/cf_candidate_upgrade/cases/dev/`, `runs/cf_candidate_upgrade/cases/holdout/`
  - scenarios: AT-02
  - refs: 실행 순서, 기존 결과
  - check: AT-02
  - evidence: runner exit0; dev·holdout 복원·평가·해제 완료. AT-02 PASS.
- [x] T3 final 복원·부모 재현·export·보존 확인·해제
  - files: `dse_results/`, `runs/dse_rerank/cb_*`, `runs/cf_candidate_upgrade/cases/final/`
  - scenarios: AT-03,AT-04
  - refs: 실행 순서, 기존 결과, 순위·CSV
  - check: AT-03 및 AT-04의 export·해시 부분
  - evidence: AT-03 PASS. 두번째export refusing to replace, before/round1 해시 및 CSV영수증25개일치. final해제. runner exit0. AT-04문서부분은T4에서완료.

### Phase 3: 전달
- [x] T4 검증 문서와 실험 추적 갱신
  - files: `docs/GPU_VERIFICATION.md`, `refine-logs/EXPERIMENT_TRACKER_T6.md`
  - scenarios: AT-04
  - refs: 기존 결과
  - check: AT-04의 문서 대조 부분
  - evidence: 검증 문서와 R624 기록완료. AT-04 숫자대조 PASS.

## Verification
- Build / lint / typecheck: `/home/yhmin/anaconda3/bin/python -m ruff check scripts/calib_blend.py`; `bash -n dse_results/run_calib_blend.sh`
- Tests: AT-01의 점수 정규화·순위 누락·끝점·오류 입력 throwaway 검사.
- Smoke: `bash dse_results/run_calib_blend.sh`로 AT-02~AT-04의 실제 파일 경로 검증. 자동 재실행하지 않는다.

Results (filled during run):
- ruff와 bash -n, AT-01의 점수·순위 경계 검사가 통과했다.
- runner는 10,381초 후 exit 0으로 완료했다. dev·holdout의 부모와 후보 Top20 배열 24개를 숨긴 정답에 직접 대조했다. CV 합산 분모 246,526, tgt12 적중 20,638, 최상위 rank_t65 적중 20,648이다. 로그: `dse_results/calib_blend/logs/cv_verification.log`.
- 선택은 rank_t65(+10), rank_t50(+9), score_t80(+4), rank_t80(+2), score_t65(+1)이며 괄호는 합산 기준 대비 적중 차이다. 두 부모·네 끝점 SHA256 재현, 다섯 파일 validator OK, 추천 집합 중복 없음, 덮어쓰기 거부, 기존·새 CSV 영수증 25개 및 두 고정 해시 목록 일치를 확인했다.
- 검증 문서와 R624의 10개 CV 행, 선택한 다섯 파일 경로·SHA256을 산출물과 대조했다. Public은 미측정이다.

## Risks and open questions
- 두 부모는 추천 20개 중 평균 19.57개가 같고 기본 모델도 같다. 결합 이득이 없거나 음수일 수 있다. Public 개선은 미측정으로 보고한다.
- 사용자별 정규화는 원본 순위를 바꾸지 않으나 수치적 동점에서 차이가 나면 끝점 검사가 멈춘다. 검사를 완화하지 않고 원인을 해결한다.
- 영구 디스크가 거의 가득 찼다. tmpfs와 기존 모델을 재사용하며 공간 부족은 삭제가 아닌 중단으로 처리한다.
- 총 시간은 약 3시간 20분 예상이다. 기존 case 재생성 체인이 약 58분 걸렸고 이번에는 세 case를 순차 복원한다. 추가 코드·검증 시간을 포함한다.
- 두 로컬 분할은 겹치는 재분할이고 둘 모두 후보 선택에 사용한다. CV 최상위를 독립 검증 통과라고 주장하지 않는다.
- 사용자는 두 방식의 로컬 CV 평가 후 5개 전달을 명시 지시했다. 변경된 계약을 재검토한 후 이 지시를 실행 승인으로 기록한다.

## Plan review
- Round 1 — reviewer: self (openai-codex/gpt-6-astra) — mode: self — digest: 0ba9d041be83 — verdict: PASS
  - 호스트의 단일 작업 위임 제한에 따라 자체 검토했다. 독립 검토가 아니다.
  - F1 [B2] AT-01의 예시와 허용 오차가 불명확함 — status: fixed (사용자·점수 배열, 기대값, 허용 오차, 오류 입력을 명시)
  - B1: D1~D4를 A1~A4와 연결하고 모든 시나리오의 실행자를 main으로 지정했다.
  - B3: 결합 우선 요청, 제출 검증, 업로드 금지, 기존 결과 보존과 충돌하지 않는다.
  - B4: 부모 점수·해시는 기존 결과에서 확인했고 재생성 및 scoring API는 기존 코드를 재사용한다.
  - B5: 코드 완료 후 dev, dev 통과 후 final, final 검증 후 문서 순서로 실행한다. 공용 scratch는 순차 사용한다.
  - B6: 다른 작업의 데이터 삭제, 외부 업로드, commit, push는 하지 않는다.
  - Machine check: draft errors=0, warnings=0. 실행 승인은 아직 받지 않았다.
  - 사용자 변경 요청으로 이 round의 digest는 이전 원점수 단독 계획에 해당한다. 다음 round에서 변경된 부분을 다시 검토한다.
- Round 2 — reviewer: self (openai-codex/gpt-6-astra) — mode: self — digest: a74c742379cf — verdict: PASS
  - 사용자 변경 요청과 변경된 계약·시나리오를 자체 재검토했다. 독립 검토는 아니다.
  - B1/B3: 두 방식, 두 로컬 분할, 5개 제출 요구가 A1~A4와 T1~T4에 연결된다.
  - B2: 순위 누락값·동점 규칙, CV 합산·동점 규칙, 부모·후보 중복 제외 및 부족 시 중단이 명시되어 있다.
  - B4/B5: stack_blend와 list_mlp의 CLI가 holdout을 지원하고, holdout의 기존 T6 모델이 있다. 두 평가 후 select, select 후 final 순서다.
  - B6: 기존 데이터 보존과 사용자 업로드 원칙을 유지한다.
  - Machine check: draft errors=0, warnings=0.
  - 실행 승인 근거: 사용자 ask 응답 "둘다 해서 로컬 CV로 검증 후 5개 후보 알려줘". 원점수 단독안을 사용자가 두 방식 비교로 변경하여 실행 지시했다.

## Changes
- 사용자 승인 응답 "둘다 해서 로컬 CV로 검증 후 5개 후보 알려줘"에 따라 CSV 순위 결합을 추가하고 dev·holdout 합산으로 10개 중 중복 없는 5개를 선택한다.
