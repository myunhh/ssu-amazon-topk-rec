# Tasks

## Active

- [ ] **GPU 서버 실행 (RTX 4090)** - 2026-11-16 사용자 요청. 학습은 전부 서버에서 하고 Mac에서는 학습하지 않는다. 코드는 `src/gpu/`, 절차는 `docs/GPU_RUNBOOK.md`, 검증 기록은 `docs/GPU_VERIFICATION.md`. 저장소 `myunhh/ssu-amazon-topk-rec`(비공개), 입력은 Release `gpu-inputs-v1`, `gpu-stack-v1`.
  - 서버에서 `scripts/gpu_setup.sh stack` → `scripts/gpu_stack.sh control` → E0 실제·교란 순서 비교 → `scripts/gpu_run.sh e1` → expert 스택 검증. `"promote": true`와 검증 레시피 일치를 확인한 뒤에만 `deploy`.
  - 서버(CUDA·Linux)에서는 아직 한 번도 실행하지 않았다. 첫 실행의 `gpu_setup.sh` 검사 결과부터 확인한다.
  - 이후 E2(Qwen3-8B, SigLIP2-so400m) → E3(이미지 타워 미세조정) → E4(Content-Gram 교체). 각 단계 게이트는 runbook에 고정했다.
- [ ] **Ordering Artifact 적용 및 효과 분리** - 사용자 전달 대회 공지에 따라 이번 대회에서 사용한다. 계획은 `refine-logs/EXPERIMENT_PLAN.md`, 실험 추적은 `refine-logs/EXPERIMENT_TRACKER.md`.
  - 원본 `train_reviews.jsonl` 순서 해시를 고정한다. 각 world의 관측 리뷰를 먼저 필터링하고 사용자 첫 등장 순번의 이웃 소비를 집계한다. 검증 정답과 자기 소비는 쓰지 않는다.
  - `ORDERING=observed scripts/gpu_stack.sh validate ordering`, `ORDERING=shuffled scripts/gpu_stack.sh validate ordering_shuffled`를 같은 control과 비교한다. 반경 2/8/32/128, 교란 seed 20261116을 고정한다. fit 전에 s0/s1/s2의 순서별 `probe`를 기록한다.
  - 최종 보고서에 실제·교란·미사용 결과, 추천 모델과의 결합 효과, 저장 순서 종속성, 선택 편향과 일반화 한계를 명시한다. 서버 실험은 아직 미실행이다.
- [ ] **로컬 CV로 최종 앙상블 비중 튜닝** - 2026-11-14 사용자 요청. 다음 실험으로 대기하며, 지금은 학습·제출을 시작하지 않는다. 실행 시점 미정.
  - 근거: 사용자 제공 제출 완료 화면에서40번(순위1:1:1)0.07731,41번(4:1:1)0.07821. 같은 주력 모델에서 최종 비중 변경으로 Public+0.00090을 관측했다. 스크린샷과 수치는 runs/leaderboard_push_20261114/browser/user_scores_40_41_20261114.{png,json}에 보관한다.
  - 먼저 새 주력과 기존 두 모델 모두 같은 분할의 out-of-sample 예측으로 전체 앙상블 CV를 재현한다. 기존9,001/123,263은 주력 구성 요소만의 점수이므로 최종 블렌드 CV로 재사용하지 않는다. 메타데이터·통계·보정 추정에 검증 정답이 들어가지 않게 한다.
  - 주력 내부 XGBoost bag3:CatBoost1000=50:50을 고정하고, 최종 순위 비중을 우선 탐색한다. 시작 대조군은1:1:1 및4:1:1, 사전 정의한 주력 비중 후보는1/2/3/4/5/6/8(기존 두 모델은 각1)이다. 필요하면 기존 두 모델 간 비중과 내부 XGBoost:Cat 비중을 별도 단계로 비교한다.
  - 후보 집합·seen 제외·순위 변환·gamma.15·edge1.5의 검증용 구현을 통일하고 공식 capped micro Recall@20으로 비교한다. 기존 두 모델의 적합한 로컬 예측이 없으면 누수 없는 예측을 먼저 생성한다.
  - 한 분할에서 후보를 좁힌 뒤 추가 홀드아웃 분할에서 확인한다. 학습 seed 반복과 데이터 분할 반복을 구분하고, 점수·적중 수·사용자별 차이·불확실성을 기록한다. Public 두 점만으로4:1:1을 최적이라고 결론 내리지 않는다.
  - 다음 산출물: 동일한 전체 파이프라인의 CV 비중 비교표, 선택 근거, 고정된 최종 설정과 필요시 새 제출 CSV. 현재41번0.07821 및 원본 모델/CSV/해시는 보존한다.

## Waiting On

## Someday

## Done
