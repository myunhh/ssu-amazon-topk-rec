# 서버 실험 추적

갱신: 2026-11-17. 실제 서버 산출물과 사용자 보고 점수를 구분한다. `NOT_RUN`은 실행 결과가 없다는 뜻이다.

| Run ID | 목적 | 시스템 | 분할 | 지표 | 우선순위 | 상태 |
|---|---|---|---|---|---|---|
| R000 | 입력 복원·검증 | raw preparation, world·ordering 고정 | 7 worlds | 입력 hash와 행 정합성 | MUST | 완료. 과거 전송 모델 기반 stack check는 적용하지 않음 |
| R001 | 기준 재학습 | control, 101개 특징 | g1/g2/g3 → s0 | 혼합 8,993/123,263 | MUST | 완료 |
| R002 | 실제 순서 효과 | ordering, 106개 특징 | g1/g2/g3 → s0 | 혼합 9,298/123,263 | MUST | control·교란 모델 대비 고정 게이트 통과 |
| R003 | 순서 교란 대조 | ordering_shuffled | g1/g2/g3 → s0 | 혼합 8,987/123,263 | MUST | 완료, 배포 대상 아님 |
| R004 | 일반 추천 모델 개선 | E1 NoID·MI4 5-seed | 7 worlds, 스택 s0 | 혼합 9,018/123,263 | MUST | bag·짝홀·mixture 기준 실패, 제외 |
| R005 | 개선 모델과 순서 결합 | e1_ordering | g1/g2/g3 → s0 | E1 대비 차이 | E1 통과 필요 | 미실행, E1 미통과 |
| R006 | 큰 인코더·미세조정 | E2/E3/E4 | 기존 runbook 분할 | 고정 게이트 | 별도 확장 | NOT_RUN |
| R007 | 최종 파일 | ordering rank411 | s0/s1/s2 → test | 36,043명 × 20개, 사용자 보고 Public 0.07931 | MUST | 완료. 기존 submission.csv 보존 |
| R008 | 주력 혼합 비중 | CatBoost 25/50/75% | s0 탐색 사용자 | 저장 예측 비교 | 추가 실험 | 기존 50% 유지 |
| R009 | pairwise ranking | 1,000 rounds seed0, alpha 0.1/0.25/0.5 | g1/g2/g3 → s0 탐색 | 최고 5,630/73,965 | 추가 실험 | alpha0.1 선택, NDCG와 동률 규칙 적용 |
| R010 | NDCG ranking | 1,000 rounds seed0, alpha 0.1/0.25/0.5 | g1/g2/g3 → s0 탐색 | 최고 5,630/73,965 | 추가 실험 | 동률 규칙에 따라 추가 seed는 미실행 |
| R011 | 고정 후보 확인 | pairwise 3-seed, alpha0.1, Cat50% | s0 전체·확인 사용자 | 전체 9,316, 확인 3,704 | 추가 실험 | 미채택. 전체 +18, seed 최저 -28로 기준 실패 |
| R012 | 추가 후보 export | 고정 승격 검사 | confirmation → test | not_promoted, new_csv null | MUST | 정상 거부. 새 CSV와 test용 학습 없음 |

R001~R007의 근거는 `runs/gpu_ladder/stack/*/validation`, `runs/gpu_ladder/pipeline/selection.json`,
`runs/gpu_ladder/pipeline/submission.json`이다. Public 0.07931은 사용자 보고이며 자동 업로드나 조회 결과가 아니다.

R008~R012의 전체 시도와 불확실성은 `runs/gpu_ladder/hillclimb_07931/search/results.json`,
`confirmation/comparison.json`, `export.json`, `decision.tsv` 및 `docs/GPU_VERIFICATION.md`에 기록했다.
확인 사용자는 이번 탐색에서 분리했지만 과거 s0 실험에는 사용됐다. 새 독립 holdout이나 최종 전체 블렌드의 검증이라고 부르지 않는다.
