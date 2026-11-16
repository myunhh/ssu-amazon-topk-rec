# GPU 사다리 검증 기록 (2026-11-16, Mac M1 Pro / MPS)

GPU 장비에는 접근할 수 없었다. 아래는 Mac에서 실제로 실행해 확인한 것과, 확인하지 못한 것이다.

## 확인한 것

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
