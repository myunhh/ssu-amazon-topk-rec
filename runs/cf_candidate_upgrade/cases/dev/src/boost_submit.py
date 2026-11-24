"""Test submission for the label-augmented reranker: submission 24's test recipe (full-train components,
blend top-200 + expert top-30 candidates, FEATS_V3 + CG ev, bag 5, calibration 0.15, edge boost 1.5) with the
LightGBM bag trained on split-0 rows plus the rows of extra holdout splits (all users).

`--k` with no splits reproduces submission 24 as a check of the pipeline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import boost_cv as B
from src import rerank as R
from src.boost_split import split_dir
from src.data import N_ITEMS, Histories, load_test_users, load_train
from src.train import pick_device

TEST_FRAME = B.OUT / "test_frame.pkl"


def test_frame() -> pd.DataFrame:
    if TEST_FRAME.exists():
        return pd.read_pickle(TEST_FRAME)
    full = load_train()
    comp = R.Components(Histories.from_df(full), R.FULL_ATTN, "item_review_full.npy", pick_device())
    tf = R.candidate_frame(comp, R.item_stats(full), load_test_users(), 200, 30)
    R.add_time_feats(tf, full)
    R.add_episode_feats(tf, comp.hist)
    R.add_cg_feats(tf, comp.hist, "item_review_full.npy", "ev")
    tf = tf[["user", "item", *B.BASE_FEATURES]]
    tf.to_pickle(TEST_FRAME)
    return tf


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--learner", choices=["lgb", "xgb"], default="lgb")
    p.add_argument("--bag", type=int, default=5)
    a = p.parse_args()
    feats = B.BASE_FEATURES
    frames = [None, *a.k]  # None = split 0
    sizes = [len(B.load_frame()) if f is None else len(pd.read_pickle(split_dir(f) / "frame.pkl")) for f in frames]
    X = np.empty((sum(sizes), len(feats)), np.float32)
    y = np.empty(sum(sizes), np.float32)
    pos = 0
    for f, n in zip(frames, sizes):  # fill one frame at a time to bound peak memory
        d = B.load_frame() if f is None else pd.read_pickle(split_dir(f) / "frame.pkl")
        X[pos : pos + n], y[pos : pos + n] = d[feats].to_numpy(np.float32), d["label"].to_numpy()
        pos += n
        del d
    tag = f"{a.learner}_k{'_'.join(map(str, a.k)) or 'none'}"
    models = []
    if a.learner == "xgb":
        import xgboost as xgb
        dtrain = None
        for s in range(a.bag):
            path = B.OUT / f"test_model_{tag}_seed{s}.json"
            if not path.exists():
                if dtrain is None:
                    dtrain = xgb.QuantileDMatrix(X, y, max_bin=255)
                p = {"objective": "binary:logistic", "tree_method": "hist", "max_depth": 5, "eta": 0.05,
                     "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5.0, "lambda": 10.0,
                     "max_bin": 255, "nthread": 8, "seed": s}
                xgb.train(p, dtrain, 500).save_model(str(path))
                print(json.dumps({"test_model": s, "rows": len(y)}), flush=True)
            m = xgb.Booster()
            m.load_model(str(path))
            models.append(lambda Z, m=m: m.predict(xgb.DMatrix(Z)))
        del dtrain
    else:
        for s in range(a.bag):
            path = B.OUT / f"test_model_{tag}_seed{s}.txt"
            if not path.exists():
                lgb.train(B.params_for(s), lgb.Dataset(X, y, feature_name=feats), 600).save_model(str(path))
                print(json.dumps({"test_model": s, "rows": len(y)}), flush=True)
            m = lgb.Booster(model_file=str(path))
            models.append(lambda Z, m=m: m.predict(Z))
    del X, y
    tf = test_frame()
    Z = tf[feats].to_numpy(np.float32)
    rr = np.mean([m(Z) for m in models], 0)
    full = load_train()
    tr, va = B.split0()
    ti = tf["item"].to_numpy()
    rr = R.calibrate(rr, ti, 0.25 * np.bincount(full.item_id, minlength=N_ITEMS), 0.15)
    rr = rr * (R.edge_ratio(full, tr, va) ** 1.5)[ti]
    t = pd.DataFrame({"user": tf["user"].to_numpy(), "item": ti, "rr": rr})
    top = t.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
    rec = top.groupby("user")["item"].apply(lambda s: " ".join(map(str, s)))
    users = load_test_users()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"user_id": users, "item_id": rec.reindex(users).to_numpy()}).to_csv(a.out, index=False)
    print(json.dumps({"wrote": a.out}), flush=True)


if __name__ == "__main__":
    main()
