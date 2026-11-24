from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from src.data import N_ITEMS, N_USERS, Histories, load_train, split
from src.metrics import ndcg_at_k, recall_at_k, topk_from_scores
from src.models.multvae import MultVAE
from src.train import pick_device


def build_vae(cfg: dict) -> MultVAE:
    return MultVAE(N_ITEMS, cfg["hidden"], cfg["latent"], cfg["dropout"])


def load_vae(path: Path, device) -> MultVAE:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_vae(ck["cfg"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval()


@torch.no_grad()
def vae_scores(model: MultVAE, X: sp.csr_matrix, users: np.ndarray, device) -> np.ndarray:
    model.eval()
    logits, _ = model(torch.from_numpy(X[users].toarray()).to(device))
    return logits.float().cpu().numpy()


def run(cfg: dict) -> dict:
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = pick_device()
    df = load_train()
    if cfg["full"]:
        tr_df, gt = df, None
    else:
        tr_df, va_df = split(df, cfg["split"], cfg["val_frac"], cfg["split_seed"])
        gt = Histories.from_df(va_df).items
    X = Histories.from_df(tr_df).csr()
    X.data[:] = 1.0
    model = build_vae(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps_per_epoch = -(-N_USERS // cfg["batch"])
    anneal_steps = max(1, int(cfg["anneal_frac"] * cfg["epochs"] * steps_per_epoch))
    out_dir = Path(cfg["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    users = np.arange(N_USERS)
    best, best_epoch, bad, step, log = -1.0, 0, 0, 0, []
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        t0, losses = time.time(), []
        for ub in np.array_split(rng.permutation(N_USERS), steps_per_epoch):
            x = torch.from_numpy(X[ub].toarray()).to(device)
            logits, kl = model(x)
            nll = -(torch.log_softmax(logits, dim=1) * x).sum(1).mean()
            beta = cfg["beta"] * min(1.0, step / anneal_steps)
            loss = nll + beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            step += 1
        rec = {"epoch": ep, "loss": float(np.mean(losses)), "beta": beta, "sec": round(time.time() - t0, 1)}
        if gt is not None and ep % cfg["eval_every"] == 0:
            tk = topk_from_scores(lambda ub: vae_scores(model, X, ub, device), users, X, batch=2048)
            rec.update(recall20=recall_at_k(tk, gt), ndcg20=ndcg_at_k(tk, gt))
            if rec["recall20"] > best:
                best, best_epoch, bad = rec["recall20"], ep, 0
                torch.save({"cfg": cfg, "state": model.state_dict()}, out_dir / "model.pt")
            else:
                bad += 1
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if gt is not None and bad >= cfg["patience"]:
            break
    if gt is None:
        torch.save({"cfg": cfg, "state": model.state_dict()}, out_dir / "model.pt")
    summary = {"cfg": cfg, "best_epoch": best_epoch, "best_recall20": best, "log": log}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--hidden", type=int, default=600)
    p.add_argument("--latent", type=int, default=200)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.2)
    p.add_argument("--anneal-frac", dest="anneal_frac", type=float, default=0.8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--batch", type=int, default=500)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--eval-every", dest="eval_every", type=int, default=5)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", dest="split_seed", type=int, default=0)
    p.add_argument("--val-frac", dest="val_frac", type=float, default=0.2)
    p.add_argument("--split", default="random", choices=["random", "temporal", "earliest"])
    p.add_argument("--full", action="store_true")
    s = run(vars(p.parse_args()))
    print(json.dumps({"best_epoch": s["best_epoch"], "best_recall20": s["best_recall20"]}), flush=True)


if __name__ == "__main__":
    main()
