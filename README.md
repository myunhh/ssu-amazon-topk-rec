# SSU DataScience — Amazon top-k recommendation

Kaggle `ssu-data-science-amazon-top-k-recommendation`의 최종 제출 파일 [cb_score_t80_main.csv](runs/dse_rerank/cb_score_t80_main.csv)(Public **0.08960**, 공동 최고)를 만드는 데 사용한 코드와 학습된 모델이다.

- 제출 CSV SHA256: `0f9f2c4f23595465f30130fd987362fcd6219641cd4db412bb296f109b630312`
- 이 브랜치에는 코드, 재정렬기 24개, 설정·검증 기록이 들어 있다. 용량이 큰 후보 생성기 모델은 아래 링크에서 받는다.
- 실험 기록, 문서, 다른 제출 파일을 포함한 이전 main의 전체 내용은 [Backup 브랜치](https://github.com/myunhh/ssu-amazon-topk-rec/tree/Backup)에 있다.

## 모델 다운로드

| 받을 것 | 링크 | 크기 |
|---|---|---:|
| **전체 묶음** — 이 브랜치의 코드와 모델 106개 전부 | [cb_score_t80_code_models.zip](https://github.com/myunhh/ssu-amazon-topk-rec/releases/download/cb-score-t80-code-models/cb_score_t80_code_models.zip) | 1.45GB |
| 후보 생성기 모델만 — 가중치 72개, Top-100 후보 10개 | [candidate-models.tar.gz](https://github.com/myunhh/ssu-amazon-topk-rec/releases/download/submission-models-20261124/candidate-models.tar.gz) | 1.41GB |
| 재정렬기 24개 | 이 브랜치에 포함: [XGBoost·CatBoost](runs/cf_candidate_upgrade/cases/final/results/t6_near6/), [MLP 20개](runs/dse_rerank/checkpoints_20261124/) | 45MB |
| 정적 특징 10개 — 재추론에만 필요 | [static-features.tar.gz](https://github.com/myunhh/ssu-amazon-topk-rec/releases/download/submission-models-20261124/static-features.tar.gz) | 740MB |

전체 묶음 하나만 받으면 코드와 모든 모델이 들어 있다.

```sh
curl -L -O https://github.com/myunhh/ssu-amazon-topk-rec/releases/download/cb-score-t80-code-models/cb_score_t80_code_models.zip
echo "61f6a83f962be44e91f637337f4e76c7e1dfa365682a1a26c65c056abbc41802  cb_score_t80_code_models.zip" | sha256sum -c
unzip cb_score_t80_code_models.zip
```

이 저장소를 clone했다면 후보 생성기 모델만 추가로 받아 저장소 최상위에 푼다. `runs/cf_candidate_upgrade/cases/final/models/` 아래에 풀린다.

```sh
git clone https://github.com/myunhh/ssu-amazon-topk-rec && cd ssu-amazon-topk-rec
curl -L -O https://github.com/myunhh/ssu-amazon-topk-rec/releases/download/submission-models-20261124/candidate-models.tar.gz
echo "79b03d068f683abd4cefe18482262339002cce10f396bd17d4fb76634701ea77  candidate-models.tar.gz" | sha256sum -c
tar -xzf candidate-models.tar.gz
```

모델 파일별 SHA256은 [manifest.json](dse_results/publication/manifest.json)에 있다.

## 파이프라인과 대응하는 코드·모델

| 단계 | 코드 | 저장된 모델 |
|---|---|---|
| 1. 후보 생성기 학습, 후보·특징 프레임 구성 | [candidate_upgrade.py](src/gpu/candidate_upgrade.py) (실행: [cf_candidate_run.sh](scripts/cf_candidate_run.sh), [cf_cases.py](scripts/cf_cases.py)) | `runs/cf_candidate_upgrade/cases/final/models/` — 가중치 72개 (다운로드) |
| 2. 순서 근접 특징(near6) 추가 | [t6_features.py](scripts/t6_features.py) (`feature-near`) | — |
| 3. XGBoost 3개 + CatBoost 1개 학습 | [t6_features.py](scripts/t6_features.py) (`fit`), [stack.py](src/gpu/stack.py) | [seed{0,1,2}.ubj, cat/model.cbm](runs/cf_candidate_upgrade/cases/final/results/t6_near6/) |
| 4. Pointwise MLP 10개 학습 | [dse_rerank.py](scripts/dse_rerank.py) (`fit_mlp`), [mlp_checkpoint.py](scripts/mlp_checkpoint.py) | [mlp_*.pt](runs/dse_rerank/checkpoints_20261124/) |
| 5. Listwise MLP 10개 학습 | [list_mlp.py](scripts/list_mlp.py) (`fit_list_mlp`) | [list_mlp_*.pt](runs/dse_rerank/checkpoints_20261124/) |
| 6. 재정렬기 24개 가중 결합, 사후 보정 | [post_calib.py](scripts/post_calib.py) | — |
| 7. 두 보정 결과의 점수 결합, Top-20 선택 | [calib_blend.py](scripts/calib_blend.py) | — |
| 8. 저장 모델 재추론, 제출 형식 검증 | [publish_models.py](scripts/publish_models.py), [validate_submission.py](src/validate_submission.py) | — |

최종 점수는 다음과 같이 계산한다.

1. 공통 점수 = XGBoost 3개 평균 20% + CatBoost 20% + Pointwise MLP 10개 평균 30% + Listwise MLP 10개 평균 30%.
2. 공통 점수에 두 가지 사후 보정을 각각 적용한다.
   - `tgt12`: 상품 기대 빈도 목표 `E^1.2`, 보정 강도 0.10, 행 정규화 없음.
   - `row10`: 사용자별 행 정규화 후 상품 보정 0.10.
3. `score_t80`: 두 결과를 사용자별 합으로 정규화한 뒤 `tgt12` 80% + `row10` 20%로 결합하고, 사용자마다 상위 20개를 고른다.

## 구성

### 코드

| 경로 | 내용 |
|---|---|
| [scripts/](scripts/) | 재정렬기 학습, 보정, 결합, 재추론 스크립트 12개. 진입점에서 import되는 파일만 담았다. |
| [src/](src/) | 실행 당시 고정한 소스 128개. [protocol.json](runs/cf_candidate_upgrade/protocol.json)의 `source_sha256`과 일치한다. 후보 생성기, 특징 구성, 트리 모델 학습, 제출 검증 코드가 여기에 있다. |
| `runs/cf_candidate_upgrade/execution/`, `runs/cf_candidate_upgrade/cases/final/src/` | 위 `src/`와 같은 소스의 사본이다. 재추론 명령이 이 위치의 소스와 해시를 검사하므로 함께 담았다. |
| `requirements-gpu.txt`, `pyproject.toml` | 의존성 목록 |

고정 소스에는 이 제출이 직접 호출하지 않는 과거 실험 모듈도 들어 있다. 실행 시 전체 목록의 해시를 검사하므로 빼지 않았다.

### 모델

| 경로 | 내용 | 개수 | 위치 |
|---|---|---:|---|
| `runs/cf_candidate_upgrade/cases/final/results/t6_near6/seed{0,1,2}.ubj` | XGBoost 재정렬기 | 3 | 이 브랜치 |
| `runs/cf_candidate_upgrade/cases/final/results/t6_near6/cat/model.cbm` | CatBoost 재정렬기 | 1 | 이 브랜치 |
| `runs/dse_rerank/checkpoints_20261124/mlp_*.pt` | Pointwise MLP 재정렬기 | 10 | 이 브랜치 |
| `runs/dse_rerank/checkpoints_20261124/list_mlp_*.pt` | Listwise MLP 재정렬기 | 10 | 이 브랜치 |
| `runs/cf_candidate_upgrade/cases/final/models/<world>/{base0~9,rt0~2}/model.pt` | 후보 생성기 가중치 | 62 | 다운로드 |
| `runs/cf_candidate_upgrade/cases/final/models/<world>/{noid,mi4}/factors.npz` | 후보 생성기 factor | 10 | 다운로드 |
| `runs/cf_candidate_upgrade/cases/final/models/<world>/{noid,mi4}/top100.npy` | factor 모델의 Top-100 후보 | 10 | 다운로드 |

`<world>`는 `s0`, `s1`, `s2`, `s3`, `test`이다. 재정렬기는 `s0`·`s1`·`s2`에서 학습하고 `test`에서 추론한다. `s3`에는 `rt0~2`가 없다. MLP 체크포인트에는 가중치와 함께 분위수 변환 경계, 특징 순서, 설정이 들어 있다.

### 설정·기록

| 경로 | 내용 |
|---|---|
| [dse_results/configs/](dse_results/configs/) | MLP 10종의 학습 설정과 결합 구성 |
| [dse_results/publication/](dse_results/publication/) | 모델 명세(`manifest.json`), 재추론 검증 기록(`verification.json`), MLP 학습 기록 |
| [dse_results/calib_blend/](dse_results/calib_blend/) | 점수·순위 결합 결과와 로컬 검증 기록 |
| `runs/cf_candidate_upgrade/protocol.json`, `cases/final/*.json`, `cases/final/frame_receipts/` | 고정 소스·데이터 해시, 분할 정보, 특징 프레임 영수증 |
| `runs/cf_candidate_upgrade/cases/final/results/t6_near6/*.json`, `bag3_main.csv` | 트리 모델 학습 기록과 검증용 CSV |
| [public_scores_20261125.json](runs/dse_rerank/public_scores_20261125.json) | Public 점수 기록 |

## 포함하지 않은 것

- **원본 Kaggle 데이터 4개** (`train.csv`, `test.csv`, `item_meta.jsonl`, `train_reviews.jsonl`). 대회 규칙상 배포하지 않는다.
- **정적 특징을 만든 공개 사전학습 인코더의 가중치.** 추출된 특징은 위 `static-features.tar.gz`에 있다.
- **다른 제출 CSV 5개.** [Release submission-models-20261124](https://github.com/myunhh/ssu-amazon-topk-rec/releases/tag/submission-models-20261124)와 Backup 브랜치에 있다.

## 환경

NVIDIA GB10(aarch64), Python 3.13.9, PyTorch 2.14.1+cu130, NumPy 2.3.5, pandas 3.1.1, SciPy 1.16.3, XGBoost 3.4.1, CatBoost 1.2.10에서 학습하고 추론했다. 같은 환경에서는 저장 모델의 예측 배열과 제출 CSV가 바이트 단위로 재현됐다([verification.json](dse_results/publication/verification.json)). 다른 장비나 버전에서는 바이트 단위 동일성을 보장하지 않는다.

## 저장 모델로 재추론하기

저장소를 clone한 폴더(또는 전체 묶음을 푼 폴더)를 `$repo`라 한다.

1. 후보 생성기 모델, 정적 특징, 나머지 제출 CSV 다섯 개를 받는다. `replay`는 여섯 CSV를 함께 검증한다.

   ```sh
   cd "$repo"
   base=https://github.com/myunhh/ssu-amazon-topk-rec/releases/download/submission-models-20261124
   for bundle in candidate-models static-features; do
     curl -L -O "$base/$bundle.tar.gz" && tar -xzf "$bundle.tar.gz"
   done
   for name in pc_tgt12 cb_rank_t65 cb_rank_t50 cb_rank_t80 cb_score_t65; do
     curl -L -o "runs/dse_rerank/${name}_main.csv" "$base/${name}_main.csv"
   done
   ```

   전체 묶음을 풀었다면 `candidate-models`는 이미 들어 있으므로 받지 않아도 된다.

2. 원본 데이터 네 파일을 연결한다.

   ```sh
   RAW=/absolute/path/to/kaggle-data
   export REC_DATA_DIR="$RAW"
   mkdir -p "$repo/runs/cf_candidate_upgrade/cases/final/data"
   for name in train.csv train_reviews.jsonl test.csv item_meta.jsonl; do
     ln -s "$RAW/$name" "$repo/runs/cf_candidate_upgrade/cases/final/data/$name"
   done
   ```

3. 고정 소스 위치에서 재추론한다. `/dev/shm`에 40GiB 이상의 여유가 필요하다.

   ```sh
   cd "$repo/runs/cf_candidate_upgrade/execution"
   PYTHONPATH="$PWD:$repo/scripts" python -u "$repo/scripts/publish_models.py" replay
   ```

   저장된 후보 모델과 재정렬기 24개를 불러와 예측과 CSV 바이트를 다시 계산하고, 기록된 해시와 비교한다. 재학습은 하지 않는다.

최고점 레시피만 조회하려면 `$repo`에서 아래 명령을 실행한다. 학습이나 파일 생성은 하지 않는다.

```sh
PYTHONPATH=.:scripts python scripts/publish_models.py best
```
