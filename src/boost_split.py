"""Label augmentation: rebuild submission 24's candidate frame on another random 20% holdout split.

Every interaction-derived component is rebuilt from split k's train part only:
attention seeds (fixed epoch counts from the split-0 runs, no early stopping), EASE, text/review KNN,
item review aggregate (mean MiniLM embedding of the split's train reviews), episode graphs, CG-EASE,
item stats and time features. The reranker then trains on split-0 + split-k rows of the train-fold users
and is evaluated on split-0 rows of the test-fold users only (folds by user id % 2).
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import boost_cv as B
from src import rerank as R
from src.data import N_ITEMS, N_USERS, Histories, load_train, split
from src.train import build_model, pick_device, train_step


def split_dir(k: int) -> Path:
    return B.OUT / f"split{k}"


def attn_paths(k: int) -> list[str]:
    return [str(split_dir(k) / f"attn_s{s}" / "model.pt") for s in range(len(R.VAL_ATTN))]


def train_attn(k: int) -> None:
    tr, _ = split(load_train(), "random", 0.2, k)
    hist = Histories.from_df(tr)
    device = pick_device()
    for s, ref in enumerate(R.VAL_ATTN):
        out = Path(attn_paths(k)[s])
        if out.exists():
            continue
        summary = json.loads((Path(ref).parent / "summary.json").read_text())
        cfg = {**summary["cfg"], "split_seed": k, "epochs": int(summary["best_epoch"]), "out": str(out.parent)}
        torch.manual_seed(cfg["seed"])
        rng = np.random.default_rng(cfg["seed"])
        model = build_model(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        t0 = time.monotonic()
        for ep in range(1, cfg["epochs"] + 1):
            model.train()
            order = np.concatenate([rng.permutation(N_USERS) for _ in range(cfg["views"])])
            losses = [train_step(model, opt, hist, order[i : i + cfg["batch"]], rng, cfg, device)
                      for i in range(0, len(order), cfg["batch"])]
            print(json.dumps({"seed": s, "epoch": ep, "loss": float(np.mean(losses))}), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": cfg, "state": model.state_dict(), "epoch": cfg["epochs"]}, out)
        print(json.dumps({"saved": str(out), "sec": round(time.monotonic() - t0)}), flush=True)
        del model, opt
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def review_agg(k: int, tr: pd.DataFrame) -> Path:
    """Item vector = mean MiniLM embedding of the item's reviews in split k's train part (reproduces
    artifacts/item_review_val20.npy exactly for k = 0)."""
    path = split_dir(k) / "item_review.npy"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    z = np.load(R.ARTIFACTS / "review_minilm.npz")
    keep = pd.MultiIndex.from_arrays([z["user"], z["item"]]).isin(pd.MultiIndex.from_arrays([tr.user_id, tr.item_id]))
    assert keep.sum() == len(tr)
    it = z["item"][keep]
    S = np.zeros((N_ITEMS, z["emb"].shape[1]))
    np.add.at(S, it, z["emb"][keep].astype(np.float64))
    temporary = path.with_suffix(".partial.npy")
    np.save(temporary, S / np.maximum(np.bincount(it, minlength=N_ITEMS), 1)[:, None])
    temporary.replace(path)
    return path


def build_frame(k: int) -> None:
    out = split_dir(k) / "frame.pkl"
    if out.exists():
        return
    tr, va = split(load_train(), "random", 0.2, k)
    hist = Histories.from_df(tr)
    rev = str(review_agg(k, tr).resolve())  # ARTIFACTS / absolute path -> absolute path
    t0 = time.monotonic()
    comp = R.Components(hist, attn_paths(k), rev, pick_device())
    df = R.candidate_frame(comp, R.item_stats(tr), np.arange(N_USERS), 200, 30)
    del comp
    gc.collect()
    print(json.dumps({"stage": "candidates", "rows": len(df), "sec": round(time.monotonic() - t0)}), flush=True)
    gset = pd.DataFrame({"user": va.user_id, "item": va.item_id, "label": 1})
    df = df.merge(gset, on=["user", "item"], how="left").fillna({"label": 0})
    df["label"] = df["label"].astype(np.int32)
    R.add_time_feats(df, tr)
    R.add_episode_feats(df, hist)
    R.add_cg_feats(df, hist, rev, "ev")
    den = sum(min(len(g), 20) for g in Histories.from_df(va).items)
    print(json.dumps({"stage": "frame_done", "rows": len(df), "positives": int(df.label.sum()),
                      "cand_recall": float(df.label.sum() / den), "linear_blend": R.recall_from_frame(
                          df, "z_blend", Histories.from_df(va).items), "sec": round(time.monotonic() - t0)}), flush=True)
    keep = ["user", "item", "label", *B.BASE_FEATURES]
    df = df[keep]
    for c in B.BASE_FEATURES:
        df[c] = df[c].astype(np.float32)
    df.to_pickle(out)


def run_cv(ks: list[int], name: str, bag: int = 5, learner: str = "lgb") -> None:
    """Train on split-0 + split-k rows of train-fold users; evaluate on split-0 rows of test-fold users."""
    df0 = B.load_frame()
    feats = B.BASE_FEATURES
    expected, den = B.gt_denominators()
    base = np.load(B.BASE_PRED / "baseline_hits.npy")
    extra = [pd.read_pickle(split_dir(k) / "frame.pkl") for k in ks]
    f0 = df0["user"].to_numpy() % 2
    raw = np.zeros(len(df0))
    B.PRED_DIR.mkdir(parents=True, exist_ok=True)
    for fold in (0, 1):
        preds = []
        for s in range(bag):
            path = B.PRED_DIR / f"{name}_fold{fold}_seed{s}.npy"
            if not path.exists():
                parts = [df0.loc[f0 != fold, feats + ["label"]]] + [e.loc[e["user"].to_numpy() % 2 != fold, feats + ["label"]]
                                                                     for e in extra]
                X = np.concatenate([p[feats].to_numpy(np.float32) for p in parts])
                y = np.concatenate([p["label"].to_numpy() for p in parts])
                del parts
                t0 = time.monotonic()
                Xte = df0.loc[f0 == fold, feats].to_numpy(np.float32)
                if learner == "xgb":
                    np.save(path, B.fit_xgb(X, y, Xte, s, {"learner": "xgb"}))
                else:
                    import lightgbm as lgb
                    m = lgb.train(B.params_for(s), lgb.Dataset(X, y, feature_name=feats), 600)
                    np.save(path, m.predict(Xte))
                del X, y
                print(json.dumps({"fit": name, "fold": fold, "seed": s, "sec": round(time.monotonic() - t0)}), flush=True)
            preds.append(np.load(path))
        raw[f0 == fold] = np.mean(preds, 0)
    np.save(B.OUT / f"{name}_raw.npy", raw)
    hits = B.hits_of(df0, raw, expected)
    np.save(B.OUT / f"{name}_hits.npy", hits)
    B.record(name, {"augment_splits": ks, "bag": bag, "learner": learner, **B.compare(hits, base, den)})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["attn", "frame", "cv"])
    p.add_argument("--k", type=int, nargs="+", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--bag", type=int, default=5)
    p.add_argument("--learner", choices=["lgb", "xgb"], default="lgb")
    a = p.parse_args()
    for k in a.k:
        assert k != 0, "split 0 is the evaluation split"
        split_dir(k).mkdir(parents=True, exist_ok=True)
    if a.cmd == "attn":
        for k in a.k:
            train_attn(k)
    elif a.cmd == "frame":
        for k in a.k:
            build_frame(k)
    else:
        run_cv(a.k, a.name or "aug_" + "_".join(map(str, a.k)), a.bag, a.learner)


if __name__ == "__main__":
    main()
