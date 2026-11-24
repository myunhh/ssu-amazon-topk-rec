"""Multi-interest attention (src/models/multi_interest.py) as a reranker feature, validated with the CLEAN protocol.

Worlds (each = a training-interaction set; every MI model is trained only on its world, fixed epochs, no early stop):
  g1..g3 : inner splits of tr0 (src/sim_deploy.inner_split)        -> features for runs/sim_v1/inner{j} frames
  s0..s3 : outer split k train parts (split(train, random, .2, k))  -> features for runs/attn2_v1/frames/s{k}
  full   : all of train                                             -> features for runs/attn2_v1/frames/test
Features per frame row: z_<tag> (seed-summed, renormalized z-score over unseen items) and rank_<tag>.

Clean evaluation = sim_deploy "deployment A": XGBoost (submission-26 params) trained on ALL rows of g1..g3,
applied to the s0 frame, scored on va0 (calibration 0.15), with and without count features x0.8 at apply time.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import torch

from src import boost_cv as B
from src import sim_deploy as S
from src.data import N_USERS, Histories, load_train, split
from src.ensemble import zscore_unseen
from src.rerank import ranks_of, renorm
from src.train import build_model, load_checkpoint, pad_batch, pick_device, train_step

OUT: Final = Path("runs/mi_v1")
REF_CFG: Final = "runs/a20_mi_tokens4_s0/summary.json"
BASE_CFG: Final = "runs/a20_base_random/summary.json"


def world_df(world: str) -> pd.DataFrame:
    if world == "full":
        return load_train()
    if world.startswith("g"):
        return S.inner_split(int(world[1:]))[0]
    return split(load_train(), "random", 0.2, int(world[1:]))[0]


def ckpt(tag: str, world: str, seed: int) -> Path:
    return OUT / tag / world / f"s{seed}" / "model.pt"


def train_world(tag: str, world: str, seed: int, k: int, epochs: int, d: int = 128) -> None:
    out = ckpt(tag, world, seed)
    if out.exists():
        return
    if k > 0:
        base = json.loads(Path(REF_CFG).read_text())["cfg"]
        cfg = {**base, "num_interests": k, "d": d}
    else:  # k == 0: baseline architecture (control: genuinely new seeds of HistoryAttentionRec)
        cfg = json.loads(Path(BASE_CFG).read_text())["cfg"]
    cfg = {**cfg, "seed": seed, "epochs": epochs, "split_seed": world, "full": world == "full", "out": str(out.parent)}
    hist = Histories.from_df(world_df(world))
    device = pick_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    t0 = time.monotonic()
    for ep in range(1, epochs + 1):
        model.train()
        order = np.concatenate([rng.permutation(N_USERS) for _ in range(cfg["views"])])
        losses = [train_step(model, opt, hist, order[i : i + cfg["batch"]], rng, cfg, device)
                  for i in range(0, len(order), cfg["batch"])]
        print(json.dumps({"tag": tag, "world": world, "seed": seed, "epoch": ep, "loss": float(np.mean(losses))}),
              flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "epoch": epochs}, out)
    print(json.dumps({"saved": str(out), "sec": round(time.monotonic() - t0)}), flush=True)
    del model, opt
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    gc.collect()


FRAME_WORLD: Final = {"g1": "g1", "g2": "g2", "g3": "g3", "s0": "s0", "s1": "s1", "s2": "s2", "s3": "s3",
                      "test": "full"}


@torch.no_grad()
def frame_feats(tag: str, frame: str, seeds: list[int], batch: int = 256) -> None:
    d = S.fpath(frame)
    if (d / f"z_{tag}.npy").exists() and (d / f"rank_{tag}.npy").exists():
        return
    world = FRAME_WORLD[frame]
    hist = Histories.from_df(world_df(world))
    X = hist.csr()
    device = pick_device()
    models = []
    for s in seeds:
        m, cfg = load_checkpoint(ckpt(tag, world, s), device)
        models.append((m, cfg["max_len"]))
    u, it = np.load(d / "user.npy").astype(np.int64), np.load(d / "item.npy").astype(np.int64)
    o = np.argsort(u, kind="stable")
    us, its = u[o], it[o]
    bnd = np.searchsorted(us, np.arange(N_USERS + 1))
    users = np.flatnonzero(np.diff(bnd) > 0)
    z_s = np.full(len(us), np.nan, np.float32)
    r_s = np.full(len(us), np.nan, np.float32)
    t0 = time.monotonic()
    for st in range(0, len(users), batch):
        ub = users[st : st + batch]
        seen = X[ub]
        rows, cols = np.repeat(np.arange(len(ub)), np.diff(seen.indptr)), seen.indices
        tot = 0
        for m, ml in models:
            items, ratings = pad_batch([hist.items[x][-ml:] for x in ub], [hist.ratings[x][-ml:] for x in ub])
            lg = m(torch.from_numpy(items).to(device), torch.from_numpy(ratings).to(device)).float().cpu().numpy()
            tot = tot + zscore_unseen(lg, seen)
        z = renorm(tot, rows, cols)
        zz = z.copy()
        zz[rows, cols] = -np.inf
        rk = ranks_of(zz)
        sel = np.arange(bnd[ub[0]], bnd[ub[-1] + 1])
        lr = np.searchsorted(ub, us[sel])
        z_s[sel] = z[lr, its[sel]]
        r_s[sel] = rk[lr, its[sel]]
    z_out, r_out = np.empty_like(z_s), np.empty_like(r_s)
    z_out[o], r_out[o] = z_s, r_s
    assert not np.isnan(z_out).any()
    np.save(d / f"z_{tag}.npy", z_out)
    np.save(d / f"rank_{tag}.npy", r_out.astype(np.float32))
    print(json.dumps({"feats": tag, "frame": frame, "rows": len(u), "sec": round(time.monotonic() - t0),
                      "z_mean": float(z_out.mean())}), flush=True)


# ----------------------------------------------------------------------------- clean evaluation

def fit_eval(name: str, extra: list[str], bag: int = 3, count_fix: bool = True, params: dict | None = None,
             rounds: int = 500) -> dict:
    """Deployment A with extra feature columns: train on all rows of g1..g3, predict s0, score on va0."""
    import xgboost as xgb

    pdir = OUT / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    frames = ["g1", "g2", "g3"]
    feats = S.FEATS + extra
    paths = [pdir / f"{name}_seed{s}.npy" for s in range(bag)]
    if not all(p.exists() for p in paths):
        n = [len(np.load(S.fpath(f) / "user.npy", mmap_mode="r")) for f in frames]
        Xtr = np.empty((sum(n), len(feats)), np.float32)
        y = np.empty(sum(n), np.float32)
        pos = 0
        for f, c in zip(frames, n):
            Xtr[pos : pos + c, : len(S.FEATS)] = S.Xof(f)
            for j, e in enumerate(extra):
                Xtr[pos : pos + c, len(S.FEATS) + j] = np.load(S.fpath(f) / f"{e}.npy")
            y[pos : pos + c] = np.load(S.fpath(f) / "label.npy")
            pos += c
            gc.collect()
        dtr = xgb.QuantileDMatrix(Xtr, y, max_bin=255)
        del Xtr
        gc.collect()
        Xte = np.empty((len(np.load(S.fpath("s0") / "user.npy", mmap_mode="r")), len(feats)), np.float32)
        Xte[:, : len(S.FEATS)] = S.Xof("s0")
        for j, e in enumerate(extra):
            Xte[:, len(S.FEATS) + j] = np.load(S.fpath("s0") / f"{e}.npy")
        if count_fix:  # exactly sim_deploy's float32 transform on the base columns
            Xte[:, : len(S.FEATS)] = S.count_rescale(0.8)(Xte[:, : len(S.FEATS)])
        t0 = time.monotonic()
        for s, p in enumerate(paths):
            if p.exists():
                continue
            m = xgb.train({**S.XGB_PARAMS, **(params or {}), "seed": s}, dtr, rounds)
            np.save(p, m.inplace_predict(Xte))
            print(json.dumps({"fit": name, "seed": s, "sec": round(time.monotonic() - t0)}), flush=True)
            del m
            gc.collect()
        del dtr, Xte
        gc.collect()
    raw = np.mean([np.load(p) for p in paths], 0)
    u, i, lab = S.s0_frame()
    ev = S.outer_eval()
    hits = S.hits_world(u, i, lab, raw, ev["expected"])
    np.save(OUT / f"{name}_hits.npy", hits)
    np.save(OUT / f"{name}_raw.npy", raw)
    ref = "C2_count0.8_J3" if count_fix else "R_A_J3"
    res = {"name": name, "extra": extra, "bag": bag, "count_fix": count_fix, "params": params or {}, "rounds": rounds,
           "recall": float(hits.sum() / ev["den"].sum()),
           f"vs_{ref}": B.compare(hits, np.load(S.SIM / f"{ref}_hits.npy"), ev["den"])}
    path = OUT / "result.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = res
    path.write_text(json.dumps(data, indent=2))
    print(json.dumps(res), flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "feats", "eval"])
    p.add_argument("--tag", default="mi4")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--worlds", nargs="*", default=["g1", "g2", "g3", "s0", "s1", "s2", "full"])
    p.add_argument("--frames", nargs="*", default=["g1", "g2", "g3", "s0"])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--name", default=None)
    p.add_argument("--bag", type=int, default=3)
    p.add_argument("--no-count-fix", dest="count_fix", action="store_false")
    p.add_argument("--extra", nargs="*", default=None, help="explicit extra columns (empty = base features only)")
    a = p.parse_args()
    if a.cmd == "train":
        for s in a.seeds:
            for w in a.worlds:
                train_world(a.tag, w, s, a.k, a.epochs, a.d)
    elif a.cmd == "feats":
        for f in a.frames:
            frame_feats(a.tag, f, a.seeds)
    else:
        extra = [f"z_{a.tag}", f"rank_{a.tag}"] if a.extra is None else [e for e in a.extra if e]
        fit_eval(a.name or f"A_J3_{a.tag}{'_cf' if a.count_fix else ''}", extra, a.bag, a.count_fix)


if __name__ == "__main__":
    main()
