# 서버 실험 추적

날짜: 2026-11-16. `NOT_RUN`은 성능 결과가 없다는 뜻이다. 기존 Mac 검증은 서버 실행 결과가 아니다.

| Run ID | 목적 | 시스템 | 분할 | 지표 | 우선순위 | 상태 |
|---|---|---|---|---|---|---|
| R000 | 학습 없는 이식 확인 | stack check, ordering 입력·누수 검사 | 7 worlds | 원본 해시·예측·CSV 일치 | MUST | 서버 NOT_RUN |
| R001 | 기준 재학습 | control, 기존 101개 특징 | g1/g2/g3 → s0 | seed·bag3·혼합 hits, Recall@20 | MUST | NOT_RUN |
| R002 | 실제 순서 효과 | ordering | g1/g2/g3 → s0 | R001 대비 paired 차이 | MUST | NOT_RUN |
| R003 | 순서 교란 대조 | ordering_shuffled, 순서 seed 20261116 | g1/g2/g3 → s0 | R001·R002 대비 차이 | MUST | NOT_RUN |
| R004 | 일반 추천 모델 개선 | E1 NoID·MI4 5-seed | 7 worlds, 스택 s0 | 단독·스택 게이트 | MUST | NOT_RUN |
| R005 | 개선 모델과 순서 결합 | e1_ordering | g1/g2/g3 → s0 | E1 대비 차이 | R002·R003 통과 시 | NOT_RUN |
| R006 | 큰 인코더·미세조정 | E2/E3/E4 | 기존 runbook 분할 | 각 단계의 고정 게이트 | 선행 게이트 통과 시 | NOT_RUN |
| R007 | 최종 파일 | 선택한 고정 레시피 | s0/s1/s2 → test | CSV 검증, 제출 후 Public | MUST | NOT_RUN |

표의 결과는 해당 run의 `runs/gpu_ladder/stack/<label>/validation` JSON과 입력 manifest를 근거로 갱신한다. 최종 보고서에는 실패한 ordering·shuffled 결과도 포함한다.
