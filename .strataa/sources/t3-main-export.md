# T3 `order_observed/bag3_main` 근거 발췌

2026-11-18. 아래 코드 블록은 각 경로의 표시된 줄을 그대로 옮겼다. 코드 발췌는 계산 규칙의 근거이고, 제출 점수의 출처는 사용자 보고 JSON이다.

`runs/cf_candidate_upgrade/snapshot/src/gpu/candidate_upgrade.py:254-259`

```python
    count = len(seeds)
    cat = np.load(cat_path)
    xgb_predictions = [np.load(directory / f"seed{s}_0.npy") for s in seeds]
    main = .5 * np.mean(xgb_predictions, axis=0) + .5 * cat
    full = load_train()
    expected = .25 * np.bincount(full.item_id, minlength=N_ITEMS)
```

`runs/cf_candidate_upgrade/snapshot/src/gpu/candidate_upgrade.py:269-273`

```python
        calibrated = R.calibrate(raw.astype(np.float64), test.item, expected, .15)
        top = pd.DataFrame({"user": test.user, "item": test.item, "score": calibrated})
        top = top.sort_values(["user", "score", "item"], ascending=[True, False, True]).groupby("user").head(20)
        strings = top.groupby("user").item.apply(lambda v: " ".join(map(str, v)))
        pd.DataFrame({"user_id": cohort, "item_id": strings.reindex(cohort).to_numpy()}).to_csv(directory / f"{label}_main.csv", index=False)
```

`runs/cf_candidate_upgrade/snapshot/src/rerank.py:396-401`

```python
def calibrate(p: np.ndarray, items: np.ndarray, expected: np.ndarray, gamma: float) -> np.ndarray:
    """Scale each item's scores toward its expected hidden mass, rescaled to the candidate pool's total score."""
    col = np.bincount(items, weights=p, minlength=N_ITEMS)
    present = np.unique(items)
    s = col.sum() / expected[present].sum()
    return p * ((s * expected / np.maximum(col, 1e-9)) ** gamma)[items]
```

`runs/cf_candidate_upgrade/public_score_main.json:2-9`

```text
  "file": "runs/cf_candidate_upgrade/cases/final/results/order_observed/bag3_main.csv",
  "csv_sha256": "4af8c9fd2f16325506ec21128f2aaca14ab8bbbd95ba308b7fa7caa86e88b91c",
  "public_score": 0.08890,
  "score_source": "USER_REPORTED, 2026-11-18; the user named this file. No Kaggle query or upload by tooling.",
  "previous_file": "runs/cf_candidate_upgrade/submission.csv",
  "previous_public_score": 0.08029,
  "previous_score_receipt": "runs/cf_candidate_upgrade/public_score.json",
  "delta_public": 0.00861
```
