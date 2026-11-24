from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import assert_never

import numpy as np
import torch

from src.data import N_ITEMS, N_USERS, Histories, load_train, split
from src.metrics import ndcg_at_k, recall_at_k
from src.models.attention_rec import HistoryAttentionRec
from src.models.latent_cross import Architecture, InvalidLatentConfiguration, LatentCrossConfig, LatentCrossRec
from src.models.multi_interest import MultiInterestRec

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pad_batch(seqs_items: list[np.ndarray], seqs_ratings: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    L = max(1, max(len(s) for s in seqs_items))
    items = np.full((len(seqs_items), L), N_ITEMS, dtype=np.int64)
    ratings = np.zeros((len(seqs_items), L), dtype=np.int64)
    for r, (it, rt) in enumerate(zip(seqs_items, seqs_ratings)):
        items[r, : len(it)] = it
        ratings[r, : len(rt)] = rt
    return items, ratings


def masked_batch(
    hist: Histories,
    users: np.ndarray,
    rng: np.random.Generator,
    max_len: int,
    mask_ratio: float,
    chrono: bool = False,
    last_frac: float = 0.0,
):
    in_items, in_ratings, targets = [], [], []
    for u in users:
        it, rt = hist.items[u], hist.ratings[u]
        n = len(it)
        n_mask = int(min(max(1, round(mask_ratio * n)), n - 1))
        if chrono:
            if rng.random() < last_frac:
                tgt = np.arange(n - n_mask, n)
            else:
                tgt = rng.choice(n, n_mask, replace=False)
            inp = np.setdiff1d(np.arange(n), tgt)[-max_len:]
        else:
            perm = rng.permutation(n)
            tgt, inp = perm[:n_mask], perm[n_mask:][:max_len]
        in_items.append(it[inp])
        in_ratings.append(rt[inp])
        targets.append(it[tgt])
    items, ratings = pad_batch(in_items, in_ratings)
    return items, ratings, targets


def multi_hot(rows: list[np.ndarray], device: torch.device) -> torch.Tensor:
    r = np.repeat(np.arange(len(rows)), [len(x) for x in rows])
    c = np.concatenate(rows)
    out = torch.zeros(len(rows), N_ITEMS, device=device)
    out[torch.from_numpy(r).to(device), torch.from_numpy(c).to(device)] = 1.0
    return out


def train_step(model, opt, hist, users, rng, cfg, device) -> float:
    items, ratings, targets = masked_batch(
        hist, users, rng, cfg["max_len"], cfg["mask_ratio"], cfg.get("chrono", False), cfg.get("last_frac", 0.0)
    )
    it = torch.from_numpy(items).to(device)
    table = model.item_table()
    h, hist_z, is_pad = model.encode(it, torch.from_numpy(ratings).to(device), table)
    logits = model.score_encoded(h, table)
    shown = torch.zeros(len(it), N_ITEMS + 1, dtype=torch.bool, device=device)
    shown.scatter_(1, it, True)
    shown = shown[:, :N_ITEMS]
    tgt = multi_hot(targets, device)

    def masked_nll(lg, sh, tg):
        logp = torch.log_softmax(lg.masked_fill(sh, float("-inf")), dim=1)
        return -(logp.masked_fill(sh, 0.0) * tg).sum(1).div(tg.sum(1)).mean()

    loss = masked_nll(logits, shown, tgt)
    if model.cross:
        with torch.no_grad():
            top = logits.masked_fill(shown, float("-inf")).topk(model.cross_k, dim=1).indices
        tpad, _ = pad_batch(targets, targets)
        tpad = torch.from_numpy(tpad).to(device)
        drop = (tpad == N_ITEMS) | (tpad.unsqueeze(-1) == top.unsqueeze(1)).any(-1)
        cand = torch.cat([top, tpad.clamp(max=N_ITEMS - 1)], dim=1)
        lg = logits.gather(1, cand) + model.cross_scores(hist_z, is_pad, table, cand)
        mask = torch.cat([torch.zeros_like(top, dtype=torch.bool), drop], dim=1)
        loss = loss + masked_nll(lg, mask, tgt.gather(1, cand).masked_fill(mask, 0.0))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item()


@torch.no_grad()
def score_batches(model, hist: Histories, users: np.ndarray, max_len: int, device, batch: int = 256):
    """Yields (user_batch, logits) with every item already in hist set to -inf."""
    model.eval()
    for s in range(0, len(users), batch):
        ub = users[s : s + batch]
        items, ratings = pad_batch([hist.items[u][-max_len:] for u in ub], [hist.ratings[u][-max_len:] for u in ub])
        logits = model(torch.from_numpy(items).to(device), torch.from_numpy(ratings).to(device))
        seen = multi_hot([hist.items[u] for u in ub], device).bool()
        yield ub, logits.masked_fill(seen, float("-inf"))


def topk_model(model, hist, users, max_len, device, k=20) -> np.ndarray:
    return np.concatenate(
        [lg.topk(k, dim=1).indices.cpu().numpy() for _, lg in score_batches(model, hist, users, max_len, device)]
    )


def load_item_feat(meta: str) -> torch.Tensor | None:
    if meta == "none":
        return None
    return torch.from_numpy(np.load(ARTIFACTS / f"item_{meta}.npy"))


def build_model(cfg: dict) -> HistoryAttentionRec:
    if cfg.get("arch") == "multi-interest":
        if cfg.get("cross") or cfg.get("cg_bias") or cfg["pooling"] != "attention":
            raise ValueError("multi-interest requires attention pooling and no cross/cg-bias flags")
        return MultiInterestRec(
            N_ITEMS, num_interests=cfg["num_interests"], readout=cfg.get("mi_readout", "tokens"),
            tau=cfg.get("mi_tau", 0.5), learn_tau=cfg.get("mi_learn_tau", True),
            d=cfg["d"], n_layers=cfg["layers"], n_heads=cfg["heads"], dropout=cfg["dropout"],
            item_feat=load_item_feat(cfg["meta"]),
            item_tokens=torch.from_numpy(np.load(ARTIFACTS / "item_cat_tokens.npy")) if cfg.get("cats") else None,
            use_rating=cfg["use_rating"], pos=cfg.get("pos", "none"), max_len=cfg["max_len"],
            use_id=cfg.get("use_id", True),
        )
    match Architecture(cfg.get("arch", "attention")):
        case Architecture.LATENT_CROSS:
            if cfg.get("cross") or cfg.get("cg_bias") or cfg.get("pos", "none") != "none" or cfg["pooling"] != "attention":
                raise InvalidLatentConfiguration("latent-cross requires default pooling/position and no cross/cg-bias flags")
            return LatentCrossRec(
                LatentCrossConfig(
                    n_items=N_ITEMS, d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"],
                    dropout=cfg["dropout"], num_latents=cfg.get("num_latents", 8),
                    use_rating=cfg["use_rating"], use_id=cfg.get("use_id", True),
                ),
                load_item_feat(cfg["meta"]),
                torch.from_numpy(np.load(ARTIFACTS / "item_cat_tokens.npy")) if cfg.get("cats") else None,
            )
        case Architecture.ATTENTION:
            pass
        case unknown:
            assert_never(unknown)
    return HistoryAttentionRec(
        N_ITEMS,
        d=cfg["d"],
        n_layers=cfg["layers"],
        n_heads=cfg["heads"],
        dropout=cfg["dropout"],
        pooling=cfg["pooling"],
        item_feat=load_item_feat(cfg["meta"]),
        item_tokens=torch.from_numpy(np.load(ARTIFACTS / "item_cat_tokens.npy")) if cfg.get("cats") else None,
        use_rating=cfg["use_rating"],
        pos=cfg.get("pos", "none"),
        max_len=cfg["max_len"],
        use_id=cfg.get("use_id", True),
        cross=cfg.get("cross", False),
        cross_k=cfg.get("cross_k", 200),
        cg_bias=cfg.get("cg_bias"),
    )


def load_checkpoint(path: Path, device) -> tuple[HistoryAttentionRec, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"])
    for name, checksum in ck.get("external_buffers", {}).items():
        if name not in ("item_feat", "item_tokens") or name in ck["state"]:
            raise ValueError("invalid external checkpoint buffer")
        value = model.get_buffer(name)
        if hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest() != checksum:
            raise ValueError(f"checkpoint buffer changed: {name}")
        ck["state"][name] = value
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), ck["cfg"]


def run(cfg: dict) -> dict:
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = pick_device()
    df = load_train()
    if cfg["full"]:
        tr_df, va_hist = df, None
    else:
        tr_df, va_df = split(df, cfg.get("split", "random"), cfg["val_frac"], cfg["split_seed"])
        va_hist = Histories.from_df(va_df)
    hist = Histories.from_df(tr_df)
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    out_dir = Path(cfg["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    users = np.arange(N_USERS)
    best, best_epoch, bad, log = -1.0, 0, 0, []
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        t0 = time.time()
        order = np.concatenate([rng.permutation(N_USERS) for _ in range(cfg["views"])])
        losses = [
            train_step(model, opt, hist, order[s : s + cfg["batch"]], rng, cfg, device)
            for s in range(0, len(order), cfg["batch"])
        ]
        rec = {"epoch": ep, "loss": float(np.mean(losses)), "sec": round(time.time() - t0, 1)}
        if va_hist is not None:
            tk = topk_model(model, hist, users, cfg["max_len"], device)
            rec["recall20"] = recall_at_k(tk, va_hist.items)
            rec["ndcg20"] = ndcg_at_k(tk, va_hist.items)
        log.append(rec)
        print(json.dumps(rec), flush=True)
        score = rec.get("recall20", ep)
        if score > best:
            best, best_epoch, bad = score, ep, 0
            torch.save({"cfg": cfg, "state": model.state_dict(), "epoch": ep}, out_dir / "model.pt")
        else:
            bad += 1
            if va_hist is not None and bad >= cfg["patience"]:
                break
    summary = {"best_epoch": best_epoch, "best_recall20": best if va_hist is not None else None, "log": log}
    (out_dir / "summary.json").write_text(json.dumps({"cfg": cfg, **summary}, indent=1))
    return summary


def parse_args() -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default="attention", choices=["attention", "latent-cross", "multi-interest"])
    p.add_argument("--num-latents", type=int, default=8)
    p.add_argument("--num-interests", dest="num_interests", type=int, default=4, help="multi-interest: K user vectors")
    p.add_argument("--mi-readout", dest="mi_readout", default="tokens", choices=["tokens", "cross"],
                   help="multi-interest: K [INT] tokens in the encoder, or K queries cross-attending after it")
    p.add_argument("--mi-tau", dest="mi_tau", type=float, default=0.5, help="multi-interest: (initial) log-sum-exp temperature")
    p.add_argument("--mi-fixed-tau", dest="mi_learn_tau", action="store_false", help="multi-interest: keep tau fixed")
    p.add_argument("--pooling", default="attention", choices=["attention", "mean"])
    p.add_argument("--meta", default="none", help="none or a feature name under artifacts/item_<name>.npy")
    p.add_argument("--cats", action="store_true", help="add category/store/price token embeddings")
    p.add_argument("--no-rating", dest="use_rating", action="store_false")
    p.add_argument("--no-id", dest="use_id", action="store_false", help="content-only item table (needs --meta and/or --cats)")
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--mask-ratio", dest="mask_ratio", type=float, default=0.2)
    p.add_argument("--max-len", dest="max_len", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--views", type=int, default=2)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", dest="split_seed", type=int, default=0)
    p.add_argument("--val-frac", dest="val_frac", type=float, default=0.1)
    p.add_argument("--split", default="random", choices=["random", "temporal", "earliest"])
    p.add_argument("--pos", default="none", choices=["none", "recency"])
    p.add_argument("--chrono", action="store_true", help="keep input in time order instead of shuffling")
    p.add_argument("--last-frac", dest="last_frac", type=float, default=0.0, help="with --chrono: share of users whose targets are their latest items")
    p.add_argument("--cross", action="store_true", help="add a target-aware cross-attention term (candidate attends over history)")
    p.add_argument("--cross-k", dest="cross_k", type=int, default=200,
                   help="the cross term is trained on and applied to the dot score's top-k unseen items")
    p.add_argument("--cg-bias", dest="cg_bias", default=None,
                   help="symmetric item-item matrix (.npy) added as a learned per-head attention bias between history tokens")
    p.add_argument("--full", action="store_true", help="train on all of train.csv for --epochs (no validation)")
    return vars(p.parse_args())


if __name__ == "__main__":
    run(parse_args())
