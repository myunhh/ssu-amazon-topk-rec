# T6 실험 계획: Ordering 신호를 보존하는 최종 결합

**Problem**: 사용자가 보고한 T3 Public 제출 점수는 `bag3_main.csv` 0.08890, `bag3_full.csv` 0.08029다. 같은 후보에서 main이 0.00861 높다.
**Method Thesis**: main과 full은 legacy 모델 두 개의 순위 결합과 후처리가 함께 다르다. T6는 로컬에서 이 두 효과를 분리하고, 거리 1~2의 근거리 지지 특징이 main 기준선을 더 개선하는지 검토한다.
**Date**: 2026-11-18

번호 해석: T3 = 후보 확장 실험(`plan/cf-candidate-upgrade.md`), T4 = 새 기준선 비교(`runs/new_baselines_s0/`, 오늘 완료), T5 = 순서 RoPE(`plan/ordering-rope-t5.json`, 승인 대기). 이 문서는 계획이며 T6의 학습·제출·소스 수정은 하지 않았다.

기존 `refine-logs/EXPERIMENT_PLAN.md`, `EXPERIMENT_TRACKER.md`는 R000~R012 서버 기록이라 덮어쓰지 않고 `_T6` 파일을 따로 둔다.

## 근거: T3 기록에서 읽은 것

로컬 Recall@20의 분모는 capped 정답 수 123,263이다. "관측"은 저장된 T3 산출물에서 계산한 값이고, "설계 진단"은 CPU로 읽기 전용 계산한 값이다(학습 없음, 파일 미생성, dev 분할만 사용). 두 Public 점수의 출처는 사용자가 알려 준 제출 결과다(R601).

### E1. 두 제출본(main·full)의 로컬 비교 — 관측

출처: `runs/cf_candidate_upgrade/cases/{dev,confirm}/results/*/bag3_{main,full}_hits.npy`, `comparison.json`, `selection.json`.

| 분할 | 구성 | full hits | main hits | main − full | 순서 128명 블록 bootstrap 95% (ΔRecall) |
|---|---|---:|---:|---:|---|
| dev seed0 | order (T3 선택) | 9,127 | 10,203 | +1,076 (+11.8%) | [0.00763, 0.00984] |
| confirm seed2026111701 | order | 8,892 | 9,875 | +983 (+11.1%) | [0.00693, 0.00905] |
| dev seed0 | base (후보 확장 없음) | 8,979 | 9,268 | +289 | [0.00170, 0.00298] |
| confirm | base | 8,734 | 9,031 | +297 | [0.00181, 0.00303] |
| dev seed0, bag1 | none (순서 완전 제거) | 8,823 | 8,909 | +86 | 미계산 |

- seed별 main − full: dev 1,072 / 1,058 / 1,047, confirm 1,029 / 1,031 / 1,014.
- full의 Top20에 들어간 신규(order) 후보는 997행·172 적중, main은 4,643행·957 적중이다.
- legacy 두 모델(`aug123`, `aug12_rt`)의 입력에는 순서 특징 5개와 후보 출처 특징 4개가 없다(`src/gpu/candidate_frames.py`의 `Frame(..., legacy=...)`).
- main CSV는 주력 확률에 인기 보정 0.15만 적용한다. full은 legacy 순위 결합에 더해 분포 remap·edge boost·count 보정을 거친다. 둘 중 어느 쪽이 손실 원인인지는 아직 분리되지 않았다.

### E2. 손실이 생기는 위치 — 관측 (dev)

정답 쌍을 "같은 상품을 가진 가장 가까운 관측 사용자까지의 저장 순서 거리"로 나눴다. none·shuffled는 seed0(bag1), 나머지는 bag3.

| 최근접 거리 | 정답 쌍 | order main | order full | base main | none main | shuffled main |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2,064 | 1,492 | 677 | 691 | 408 | 410 |
| 2 | 904 | 443 | 305 | 309 | 261 | 262 |
| 3–8 | 3,394 | 914 | 867 | 875 | 831 | 847 |
| 9–32 | 9,039 | 1,371 | 1,357 | 1,359 | 1,332 | 1,352 |
| 33–128 | 22,836 | 2,252 | 2,243 | 2,288 | 2,273 | 2,287 |
| >128 | 85,534 | 3,731 | 3,678 | 3,746 | 3,804 | 3,806 |
| 합계 | 123,771 | 10,203 | 9,127 | 9,268 | 8,909 | 8,964 |
| (양쪽 모두 8 이내) | 1,747 | 1,633 | 767 | 801 | 497 | 500 |

- main − full 1,076 중 815(76%)가 거리 1에서 발생한다. full의 거리 1 적중(677)은 후보 확장이 없는 base main(691) 수준이다.
- Ordering 이득(order main − none main = 1,294)은 거리 1(+1,084)과 2(+182)에 몰려 있다. 거리 3 이상 합계는 +28이다.
- 양쪽 이웃이 모두 8 이내에서 그 상품을 가진 정답은 이미 93.5% 회수된다.

### E3. Ordering 검색을 더 넓힐 여지 — 설계 진단 (dev)

C0는 `runs/attn2_v1/frames/s0/{user,item}.npy`(9,162,830행, 정답 27,901)를 대용으로 썼다. T3 레시피의 재계산값(신규 1,631,985행·신규 정답 1,662)이 T3 기록(1,633,290행·1,655)과 맞는다.

| 레시피 | K=50 신규 정답 | K=100 | K=200 | K=200 신규 행 |
|---|---:|---:|---:|---:|
| T3: 반경 128, 1/(1+d) | 1,662 | 2,198 | 3,230 | 6,662,428 |
| 같은 레시피, 사용자 순서 교란 | 423 | 854 | 1,674 | 6,752,983 |
| 반경 128, 균등 가중 | 1,755 | 2,461 | 3,642 | 6,229,795 |
| 균등 가중, 순서 교란 | 782 | 1,403 | 2,466 | 6,282,545 |
| 반경 512, 균등 가중 | 1,637 | 2,541 | 4,121 | 5,671,269 |

- 교란 대비 초과분은 K=50에서 1,239, K=100에서 1,344, K=200에서 1,556이다. 행을 4배로 늘려도 순서 고유 정답은 약 300개만 는다.
- 나머지 증가는 교란에서도 나오는 인기 기반 정답이다. T3에서 그런 후보(NoID·MI4 Top50, 신규 정답 1,619)는 main Top20 적중이 60개뿐이었다.
- ±2 이내 이웃 중 2명 이상이 가진 미관측 쌍은 11,584개이고 정답 1,290개(11.1%)다. 교란에서는 6,489쌍·58개다.
- 관측 상품을 하나 이상 공유하는 이웃만 쓰는 게이팅은 거리 3–32에서 정밀도 0.13~0.16%로, 기존 후보 평균(0.30%)보다 낮다.

### E4. 테스트 시점 동작 — 관측

- `cases/final/results/order_observed/bag3_main.csv`는 T3가 이미 만든 파일이다. 오늘 `python -m src.validate_submission`이 `OK`를 반환했다. SHA256 `4af8c9fd2f16325506ec21128f2aaca14ab8bbbd95ba308b7fa7caa86e88b91c`.
- final에서 main과 full의 사용자당 Top20 교집합 평균은 17.83이다. dev 17.27, confirm 17.31보다 약간 크다. 테스트에서는 두 파일의 차이가 dev의 약 80% 규모다.

## Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|---|---|---|---|
| C1. 같은 후보에서 주력 출력(main)이 legacy 결합·추가 후처리를 쓴 full보다 높다. | 재학습 없는 두 제출본의 차이다. | dev·confirm 대응 비교(E1)와 두 Public 점수(B1)는 확보. 결합과 후처리 각각의 영향은 B2에서 분리한다. | B1, B2 |
| C2. 남은 Ordering 여지는 거리 1~2에 있고, 근거리 지지 구조 특징이 그 miss를 줄인다. | Ordering을 더 쓸 가치가 있는지와 어디서 멈출지를 정한다. | dev 선택 → confirm 1회 확인에서 T3 게이트 통과, 거리 1·2 버킷 회수율 상승, 교란·제거 대조 | B3, B4 |
| Anti-claim A1. main의 이득은 dev·confirm을 본 뒤 고른 사후 선택 효과다. | 가설이 T3 두 분할을 본 뒤에 나왔다. | 로컬과 별도로 제출한 두 파일의 Public 비교(B1), 효과 크기 대 구간, base·none 구성에서도 같은 부호 | B1 |
| Anti-claim A2. 손실 원인은 legacy가 아니라 remap·edge·count 후처리다. | 원인에 따라 고칠 대상이 다르다. | 결합 비중 × 후처리 유무 격자 | B2 |
| Anti-claim A3. C2의 이득은 특징 수 증가 때문이다. | 순서 구조의 기여를 분리해야 한다. | 같은 특징 수의 교란 순서 대조 | B3 |

주장하지 않는 것: Ordering 이득의 일반화. 제거·교란 대조에서 이득이 사라진다는 T3 결과를 그대로 유지하고 모든 표에 none·shuffled를 함께 적는다.

## Paper Storyline

- Main paper must prove: 같은 모델·후보에서 결합 방식만 바꿔 생긴 차이(E1), 그 손실이 순서 거리 1에 집중된다는 사실(E2), Public 확인(B1), 결합 비중 곡선(B2).
- Appendix can support: 근거리 순서 특징 추가(B3), 버킷별 회수율 표와 이력 길이별 손익(B4), Ordering 검색 포화 진단(E3), T4 기준선과의 위치 비교.
- Experiments intentionally cut:
  - Ordering 후보 확대(K·반경·가중): E3에서 순서 고유 정답이 포화.
  - NoID·MI4 후보 추가(union): dev seed0 main 10,237 대 order 10,206, 차이가 seed 변동 범위.
  - 유사 이웃 게이팅: E3에서 정밀도가 기존 후보보다 낮음.
  - seed 추가·ranking 목적함수: R009~R011에서 실패.
  - RoPE 모델의 스택 통합: T5 결과가 나온 뒤의 별도 과제.
  - Frontier(LLM) 구성: 주장하지 않음. 사용자 결정 D1·D4로 제외했고 `Qwen3-14B + LoRA + RAG`는 별도 후속 설계다.

## Experiment Blocks

### Block 1: 기존 두 제출본의 Public 결과 (R601 완료)
- Claim tested: C1, A1.
- Why this block exists: 로컬의 main 우위가 두 파일의 실제 Public 제출 점수에서도 나타났는지 확인한다.
- Dataset / split / task: 대회 test 36,043명 Top20. 로컬 근거는 dev seed0, confirm seed2026111701(E1).
- Compared systems: T3 `order_observed`의 `bag3_main.csv`와 `bag3_full.csv`. 후자는 `runs/cf_candidate_upgrade/submission.csv`와 같은 파일 해시다.
- Metrics: Public capped Recall@20(사용자 보고). 보조로 E1의 로컬 hits.
- Setup details: 새 학습 없음. T3 final의 XGB seed0/1/2 + CatBoost 50:50, 인기 보정 0.15. 파일은 E4에 기록.
- Result: 사용자 보고 Public은 main 0.08890, full 0.08029다. 차이 +0.00861로 성공 기준(main > full)을 충족했다. T6의 비교 기준은 main이며, R601을 위해 다시 제출하지 않는다.
- Table / figure target: 본문 표 1(결합 방식 × 분할 × Public).
- Status: 완료 (기존 T3 제출 결과 사용, T6 신규 제출 없음).

### Block 2: 결합 분해 (Simplicity check)
- Claim tested: C1, A2.
- Why this block exists: "legacy를 전부 빼는 것"이 가장 단순한 선택이다. 작은 비중의 legacy나 후처리 일부가 더 나은지 확인하지 않으면 단순함이 방어되지 않는다.
- Dataset / split / task: dev에서 선택, confirm에서 1회 확인. T3가 보존한 모델(`cases/*/models`, `results/*/seed*.ubj`, `cat/model.cbm`, legacy `.ubj`)로 test world 프레임과 raw 점수만 재생성한다. 재학습 없음.
- Compared systems (실행 전 고정, 7개):
  - legacy 1:1에 주력 비중 4(현행), 8, 16, 32 + 현행 후처리.
  - 주력 단독 + 현행 후처리(legacy만 제거).
  - 주력 단독 + 인기 보정 0.15(= 현재 main CSV).
  - 주력 단독, 보정 없음.
- Metrics: capped Recall@20 hits, 거리 버킷별 hits(E2 형식), 신규 후보의 Top20 진입 수.
- Setup details: order 구성 bag3. 새 하위 명령으로 구현하고 실행 루트는 `runs/t6_order_blend/`, tmux 세션은 `t6-order-blend`. `runs/cf_candidate_upgrade/`는 해시 검증 후 읽기만 한다.
- Success criterion: dev 최고 변형과 "주력 단독 + 보정 0.15"의 차이가 62 hits(ΔRecall 0.0005) 미만이면 가장 단순한 주력 단독을 확정한다. 62 이상 앞서는 변형이 있으면 confirm에서 Δ>0과 블록 bootstrap 하한>0일 때만 그 변형을 채택한다.
- Failure interpretation: 비중을 올릴수록 단조 증가하면 legacy는 보완 신호가 없다. 중간 비중이 최고면 legacy에 순서 외 보완 신호가 있으므로 그 비중으로 final을 다시 내보낸다. "legacy 제거 + 현행 후처리"가 full과 비슷하게 낮으면 원인은 후처리다(A2 지지).
- Table / figure target: 본문 그림 1(주력 비중 대 hits 곡선), 표 2(후처리 분해).
- Priority: MUST-RUN

### Block 3: 근거리 순서 특징 (Novelty isolation)
- Claim tested: C2, A3.
- Why this block exists: E2에서 거리 1 miss 572개, 거리 2 miss 461개가 남는다. 현재 순서 특징 5개는 좌우를 구분하지 않고 밀도로 정규화한 지지율만 준다.
- Dataset / split / task: dev seed0에서 screen, 기준·후보만 bag3, confirm 1회 확인, 통과 시 final 학습·export. T3와 같은 world 분리와 누수 경계(관측 리뷰만으로 순위 생성, 숨긴 행 위치 미사용).
- Compared systems: order 구성 110특징(T3 main) 대 +6특징(116). 대조는 dev seed0의 교란 순서 +6, 순서 제거.
- 추가 특징 6개(모두 기존 `OrderIndex`에서 계산): 왼쪽 최근접 역거리, 오른쪽 최근접 역거리, 양쪽 모두 8 이내 여부, ±2 이내 보유자 수, ±8 이내 보유자 수, 양쪽 인접(거리 1) 동시 보유 여부.
- Metrics: main-only capped Recall@20 hits, 거리 버킷별 회수율, seed별 대응 차이.
- Setup details: XGB depth5/eta0.02/1500 rounds seed0/1/2 + CatBoost depth6/lr0.04/1000, 50:50, 후보·가중·보정은 T3와 동일. 결합은 B2에서 확정한 방식.
- Success criterion: T3와 같은 게이트. dev ΔRecall ≥ 0.0005, confirm Δ>0, 대응 seed 최저 차이 ≥ −10 hits, confirm 블록 bootstrap 하한 > 0. 추가로 거리 1 회수율이 0.723보다 오르고 >128 버킷 hits가 줄지 않을 것.
- Failure interpretation: 게이트 미달이면 기존 5개 특징과 트리 분할이 근거리 구조를 이미 회수한 것이다. Ordering 활용은 T3 구성에서 포화로 결론짓고 `not_promoted`로 기록한다. 교란 대조도 같이 오르면 이득은 순서가 아니라 특징 수·인기 효과다.
- 기대 규모(추정): 상한은 거리 1·2 miss 중 순서 고유분 약 600~900 hits, 현실적으로 +50~250 hits(+0.5~2.5%).
- Table / figure target: 부록 표(특징 추가 ablation), 부록 그림(버킷별 회수율).
- Priority: NICE-TO-HAVE. B1의 Public 조건은 충족됐다. B2가 끝난 뒤에만 시작한다.

### Block 4: 진단 표 고정 (Failure analysis)
- Claim tested: C1·C2의 해석 근거.
- Why this block exists: E2·E3은 오늘 일회성으로 계산했고 재현 스크립트가 저장돼 있지 않다. 보고서에 쓰려면 저장된 명령과 출력이 필요하다.
- Dataset / split / task: dev, confirm의 저장된 Top20 CSV와 정답.
- Compared systems: order main, order full, base main, none, shuffled, B2·B3의 최종 변형.
- Metrics: 최근접 거리 버킷별 정답 수·hits, 이력 길이 버킷별 hits, Ordering 검색 레시피별 신규 정답(E3).
- Setup details: CPU만 사용. 출력은 `runs/t6_order_blend/diagnostics.json`.
- Success criterion: E2·E3의 수치가 스크립트 출력으로 재현된다.
- Failure interpretation: 불일치하면 이 문서의 해당 수치를 정정하고 그에 의존한 결정을 다시 본다.
- Table / figure target: 부록 진단 표, 보고서의 "Ordering 활용 방법·영향·한계" 절.
- Priority: MUST-RUN (GPU 0)

## Run Order and Milestones

| Milestone | Goal | Runs | Decision Gate | Cost | Risk |
|---|---|---|---|---|---|
| M0 (완료) | 기존 두 제출본의 Public 비교 | R601 | main 우위 확인. 이후 기준선은 main | 신규 제출 0회, GPU 0 | Public에 한한 비교 |
| M1 | 재채점 경로 구현과 재현 검사 | R602, R603 | 재생성한 raw 점수의 Top20이 T3 저장 CSV와 일치: dev hits 차이 ≤ 5, 사용자당 교집합 평균 ≥ 19.9. 미달이면 M2 중단 | 구현·검증 약 2~3시간, GPU 약 20분 | GPU 비결정성으로 완전 일치가 안 될 수 있음. 바이트 일치 대신 위 허용 오차 사용 |
| M2 | 결합 분해 | R604, R605 | Block 2 기준으로 결합 방식 확정 | GPU 약 1시간(추정: T3 타임스탬프 기준 world 프레임 6~12분 × 2 + 추론) | 선택에 dev 재사용. confirm은 1회만 사용 |
| M3 | 근거리 순서 특징 | R606~R609 | Block 3 게이트. 미달이면 export 없이 `not_promoted` | GPU 약 6~7시간(추정), detached tmux | 기대 규모가 작음. 디스크·tmpfs 한계 |
| M4 | 진단 표 고정과 문서화 | R610 | Block 4 재현 | CPU 약 10분 | 없음 |

완료: M0. 남은 필수 단계: M1, M2, M4. 선택 단계: M3.

## Compute and Data Budget
- Total estimated GPU-hours: must-run 약 1.5시간, nice-to-have 포함 시 약 8~9시간. 모두 T3 실행 타임스탬프에서 환산한 추정이다.
- Data preparation needs: 없음. 새 데이터·모델 다운로드 없음. T3 보존 모델과 입력을 해시 검증 후 재사용.
- Human evaluation needs: 없음. B1은 사용자가 이미 알려 준 제출 결과로 완료했다.
- Biggest bottleneck: 디스크. `/`의 여유가 4.0GiB(사용률 100%)다. 재생성 프레임은 world당 약 6GiB라 `/dev/shm`(여유 44GiB)에만 둔다. M2는 world 2개 이하, M3은 5개 world를 순차 생성·정리한다.

## Risks and Mitigations
- Risk: Public 점수 차이만으로 legacy 결합 또는 후처리 하나를 원인으로 단정한다. Mitigation: B2에서 두 요인을 분리한다.
- Risk: 가설이 T3의 dev·confirm을 본 뒤에 세워졌다. Mitigation: 이미 본 Public을 이후 변형의 독립 평가로 취급하지 않고, B3은 dev에서만 선택한다.
- Risk: 프레임 재생성이 T3와 미세하게 다르다. Mitigation: M1 재현 게이트를 통과해야 M2를 시작한다.
- Risk: 디스크 부족으로 다른 세션 작업까지 실패한다. Mitigation: 단계 시작 전 여유 공간 검사, 영구 저장은 결과 JSON·CSV·로그만.
- Risk: 다른 세션과의 충돌(T3 소유 세션, T5 예약). Mitigation: 전용 실행 루트·tmux 세션, `runs/cf_candidate_upgrade/`·`plan/ordering-rope-t5.json` 불변, GPU는 한 번에 한 실험.
- Risk: Ordering 의존 점수를 일반 추천 성능으로 오해한다. Mitigation: 모든 결과 표에 none·shuffled 병기, 대회 한정 신호임을 명시.

## Final Checklist
- [x] Main paper tables are covered (B1 표 1, B2 그림 1·표 2)
- [x] Novelty is isolated (B3: 같은 후보·모델에서 특징 6개만 추가, 교란 대조 포함)
- [x] Simplicity is defended (B2: 주력 단독 대 비중 격자)
- [x] Frontier contribution is explicitly not claimed
- [x] Nice-to-have runs are separated from must-run runs
- [ ] 독립 검토: 수행하지 않음
