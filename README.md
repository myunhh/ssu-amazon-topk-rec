# SSU DataScience — Amazon top-k recommendation

Kaggle `ssu-data-science-amazon-top-k-recommendation`. 사용자 36,043명, 상품 19,547개, 평가 지표는 micro Recall@20이다. Leaderboard는 전체 test 데이터로 계산한다.

## 제출 파일

**공동 최고점: [cb_score_t80_main.csv](runs/dse_rerank/cb_score_t80_main.csv), [cb_rank_t50_main.csv](runs/dse_rerank/cb_rank_t50_main.csv) — Public 0.08960.** 2026-11-25 사용자 Kaggle 스크린샷의 표시 점수 기준이다. 이전 최고 [pc_tgt12_main.csv](runs/dse_rerank/pc_tgt12_main.csv) 0.08958 대비 +0.00002다.

아래 다섯 파일은 **main에 CSV 파일로 저장돼 있고, 모두 사용자가 Kaggle에 제출했다.** `tgt12`와 `row10`(Public 0.08954)을 결합한 결과다. [전체 Public 점수·SHA256 기록](runs/dse_rerank/public_scores_20261125.json).

| 제출 파일 | 결합 방식 · tgt12 비중 | Public | 로컬 합산 적중 차이 |
|---|---|---:|---:|
| [cb_score_t80_main.csv](runs/dse_rerank/cb_score_t80_main.csv) | 사용자별 정규화 점수 · 80% | **0.08960** | +4 |
| [cb_rank_t50_main.csv](runs/dse_rerank/cb_rank_t50_main.csv) | Top20 순위 · 50% | **0.08960** | +9 |
| [cb_rank_t65_main.csv](runs/dse_rerank/cb_rank_t65_main.csv) | Top20 순위 · 65% | 0.08957 | +10 |
| [cb_rank_t80_main.csv](runs/dse_rerank/cb_rank_t80_main.csv) | Top20 순위 · 80% | 0.08956 | +2 |
| [cb_score_t65_main.csv](runs/dse_rerank/cb_score_t65_main.csv) | 사용자별 정규화 점수 · 65% | 0.08954 | +1 |

적중 차이의 기준은 `tgt12`다. 두 로컬 분할은 겹치는 재분할이고 둘 모두 후보 선택에 사용했다. 위 차이는 독립 검증이나 Public 예상치가 아니다. [전체 로컬 CV 결과](dse_results/calib_blend/cv.json).

여섯 CSV 모두 사용자 36,043명에게 서로 다른 미관측 상품 20개를 제공한다. 저장 모델에서 다시 계산한 CSV의 SHA256이 원본과 같고 validator가 모두 OK다. [파일별 SHA256·모델 명세](dse_results/publication/manifest.json), [재현 검증 기록](dse_results/publication/verification.json).

2026-11-25 사용자 지시에 따라 추가 제출 파일 생성은 중단했다. 기존 CSV와 가중치를 사용한다.

## 실제 학습 모델과 코드

여섯 제출은 **공통 재랭커 24개**를 사용한다. 아래 가중치 파일도 Release 링크가 아니라 **main에 직접 포함**돼 있다.

| 모델 | main의 가중치 | 최종 점수 비중 | 재현 코드 |
|---|---|---:|---|
| XGBoost 3개 평균 | [seed0](runs/cf_candidate_upgrade/cases/final/results/t6_near6/seed0.ubj), [seed1](runs/cf_candidate_upgrade/cases/final/results/t6_near6/seed1.ubj), [seed2](runs/cf_candidate_upgrade/cases/final/results/t6_near6/seed2.ubj) | 20% | [dse_rerank.py](scripts/dse_rerank.py) |
| CatBoost 1개 | [model.cbm](runs/cf_candidate_upgrade/cases/final/results/t6_near6/cat/model.cbm) | 20% | [dse_rerank.py](scripts/dse_rerank.py) |
| Pointwise MLP 10개 평균 | [mlp_*.pt](runs/dse_rerank/checkpoints_20261124/) | 30% | [dse_rerank.py](scripts/dse_rerank.py) |
| Listwise MLP 10개 평균 | [list_mlp_*.pt](runs/dse_rerank/checkpoints_20261124/) | 30% | [list_mlp.py](scripts/list_mlp.py) |

MLP 체크포인트는 실제 `state_dict`, 학습한 분위수 변환 경계, feature 순서와 설정을 포함한다. [저장·로딩 코드](scripts/mlp_checkpoint.py), [학습 설정](dse_results/configs/).

부모 `tgt12`는 공통 점수에 상품 기대 빈도 목표 `E^1.2`, 보정 0.10을 적용하며 row 정규화는 하지 않는다. `row10`은 사용자별 row 보정 후 상품 보정 0.10을 적용한다. [보정 코드](scripts/post_calib.py), [점수·순위 결합 코드](scripts/calib_blend.py).

공동 최고 `score_t80`은 두 부모의 사용자별 합 정규화 점수를 80:20으로 결합한다. `rank_t50`은 부모 Top20의 합집합에서 순위를 50:50으로 결합하며, 한쪽에 없는 상품은 21위로 처리한다. 둘 다 기존 공통 모델을 사용한다.

[최고점 조회 코드](scripts/publish_models.py)는 최신 Public 기록과 CSV SHA256을 연결해 공동 최고 두 레시피를 반환한다. 아래 명령은 파일을 생성하거나 학습하지 않는다.

```sh
PYTHONPATH=.:scripts python scripts/publish_models.py best
```

## 전체 재현에 필요한 파일

[submission-models-20261124 Release](https://github.com/myunhh/ssu-amazon-topk-rec/releases/tag/submission-models-20261124)에는 후보 생성 가중치 72개, 필수 item/review/text/image 특징 10개와 provenance도 있다. 이 대용량 의존성은 main에 넣지 않고 Release로 제공한다. 저장소가 비공개이므로 다운로드 권한이 필요하다.

1. [저장 모델 재현 안내](docs/GPU_VERIFICATION.md#saved-model-release-20261124)에 따라 Release와 SHA256을 확인한다.
2. 원본 Kaggle 데이터와 같은 CUDA 환경을 준비한다. 데이터 원본과 인증정보는 배포하지 않는다.
3. [publish_models.py](scripts/publish_models.py)의 `replay`로 저장 모델의 예측과 여섯 CSV 해시를 확인한다. MLP 재학습은 하지 않는다.

이번 가중치는 NVIDIA GB10, Python 3.13.9, PyTorch 2.14.1+cu130에서 검증했다. 다른 환경의 비트 단위 동일성은 보장하지 않는다.

## 별도의 기본 학습 파이프라인

```sh
conda activate base
./run_pipeline.sh
```

원본 데이터부터 기본 모델을 학습하는 경로다. 위 여섯 제출을 그대로 재현하는 명령은 아니다. 최초 다운로드에는 Kaggle 인증과 대회 규칙 동의가 필요하다. 이미 구성된 Conda 환경을 매번 재설치하지 않는다.

[GPU 실행 안내](docs/GPU_RUNBOOK.md), [파이프라인 코드](src/gpu/pipeline.py). 자동 Kaggle/GitHub 업로드는 하지 않는다.

## 실험 기록

이전 최고점은 `pc_tgt12_main.csv`의 0.08958, 그 전은 `lb_g10_mlp60_main.csv`의 0.08956이었다. 점수·실험 근거는 [GPU 검증 기록](docs/GPU_VERIFICATION.md), [T6 실험 추적](refine-logs/EXPERIMENT_TRACKER_T6.md), [초기 인수인계](handoff/README.md)에 보존한다.

**루트의 [submission.csv](submission.csv)는 과거 기준선 0.07931이다. 최신 제출 파일은 맨 위의 여섯 CSV를 사용한다.** 기존 백업과 실험 파일은 삭제하지 않았다.

과제 설명과 대화형 실습은 [T3 main 지식 그래프](docs/T3_MAIN_STUDY.html#start)에서 볼 수 있다.
