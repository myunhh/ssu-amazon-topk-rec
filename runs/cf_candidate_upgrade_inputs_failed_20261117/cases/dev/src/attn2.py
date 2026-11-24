"""Attention model v2: the base HistoryAttentionRec recipe plus more per-token data columns.

Extra inputs (each optional):
  * meta: one or several item feature matrices (artifacts/item_<name>.npy), concatenated and projected;
  * review: the user's own review of each history item (artifacts/review_minilm.npz, MiniLM 384-d), projected
    and added to that history token;
  * time: absolute month embedding on each token + a learned per-head attention bias on the log2 day gap
    between every pair of history tokens;
  * tq: time-conditioned readout. Query = user token + month embedding of a query time, keys = encoded history
    tokens (+ gap bias between query time and token time). Trained with each masked item's timestamp as its
    query; at inference the item scores are a mixture (log-mean-softmax) over queries at the user's observed
    timestamps (hidden items are a random sample of the user's timeline).

Masked / held-out interactions are removed as tokens, so their reviews and timestamps never enter the input.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.data import N_ITEMS, N_USERS, load_train, split
from src.metrics import recall_at_k
from src.train import ARTIFACTS, multi_hot, pick_device

MS_PER_DAY = 86_400_000
T0_DAYS = 13_000.0  # 2005-08; month index = (days - T0) / 30.44
N_MONTH = 240
N_GAP = 16


# ----------------------------------------------------------------------------- data

@dataclass
class Seqs:
    items: list[np.ndarray]
    ratings: list[np.ndarray]
    days: list[np.ndarray]
    rev: list[np.ndarray]  # row index into review_minilm.npz emb, -1 if missing

    @classmethod
    def from_df(cls, df: pd.DataFrame) -> "Seqs":
        z = np.load(ARTIFACTS / "review_minilm.npz")
        key = pd.DataFrame({"user_id": z["user"], "item_id": z["item"], "rev": np.arange(len(z["user"]))})
        key = key.drop_duplicates(["user_id", "item_id"], keep="first")
        df = df[["user_id", "item_id", "rating", "timestamp"]].merge(key, on=["user_id", "item_id"], how="left")
        df["rev"] = df["rev"].fillna(-1).astype(np.int64)
        df = df.sort_values(["user_id", "timestamp"], kind="stable")
        uid = df["user_id"].to_numpy()
        b = np.searchsorted(uid, np.arange(N_USERS + 1))
        it, rt = df["item_id"].to_numpy(), df["rating"].to_numpy().astype(np.int64)
        dy = (df["timestamp"].to_numpy() / MS_PER_DAY).astype(np.float64)
        rv = df["rev"].to_numpy()
        sl = [slice(b[u], b[u + 1]) for u in range(N_USERS)]
        return cls([it[s] for s in sl], [rt[s] for s in sl], [dy[s] for s in sl], [rv[s] for s in sl])


def pad(rows: list[np.ndarray], fill, dtype) -> np.ndarray:
    L = max(1, max(len(r) for r in rows))
    out = np.full((len(rows), L), fill, dtype=dtype)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out


def make_inputs(S: Seqs, users, idx_lists) -> dict[str, np.ndarray]:
    return {
        "items": pad([S.items[u][ix] for u, ix in zip(users, idx_lists)], N_ITEMS, np.int64),
        "ratings": pad([S.ratings[u][ix] for u, ix in zip(users, idx_lists)], 0, np.int64),
        "days": pad([S.days[u][ix] for u, ix in zip(users, idx_lists)], 0.0, np.float32),
        "rev": pad([S.rev[u][ix] for u, ix in zip(users, idx_lists)], -1, np.int64),
    }


def to_dev(d: dict[str, np.ndarray], device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device) for k, v in d.items()}


# ----------------------------------------------------------------------------- model

def month_index(days: torch.Tensor) -> torch.Tensor:
    return ((days - T0_DAYS) / 30.44).long().clamp(0, N_MONTH - 1)


def gap_bucket(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a: (B, Q), b: (B, L) days -> (B, Q, L) log2(1 + |gap days|) bucket."""
    g = (a.unsqueeze(-1) - b.unsqueeze(1)).abs()
    return torch.log2(1.0 + g).long().clamp(0, N_GAP - 1)


class Attn2Rec(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d, H = cfg["d"], cfg["heads"]
        self.cfg, self.d, self.H = cfg, d, H
        self.item_emb = nn.Embedding(N_ITEMS, d)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        self.rating_emb = nn.Embedding(6, d, padding_idx=0)
        nn.init.normal_(self.rating_emb.weight, std=0.02)
        metas = [m for m in cfg["meta"].split(",") if m and m != "none"]
        if metas:
            feat = np.concatenate([np.load(ARTIFACTS / f"item_{m}.npy").astype(np.float32) for m in metas], 1)
            self.register_buffer("item_feat", torch.from_numpy(feat))
            self.meta_proj = nn.Linear(feat.shape[1], d, bias=False)
        else:
            self.item_feat = None
        tok = torch.from_numpy(np.load(ARTIFACTS / "item_cat_tokens.npy")).long()
        self.register_buffer("item_tokens", tok)
        self.token_emb = nn.Embedding(int(tok.max()) + 1, d, padding_idx=0)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        if cfg["review"]:
            z = np.load(ARTIFACTS / "review_minilm.npz")
            self.register_buffer("rev_emb", torch.from_numpy(z["emb"]), persistent=False)  # fp16
            self.rev_proj = nn.Linear(z["emb"].shape[1], d, bias=False)
            nn.init.normal_(self.rev_proj.weight, std=0.02)
        if cfg["time"] or cfg["tq"]:
            self.month_emb = nn.Embedding(N_MONTH, d)
            nn.init.normal_(self.month_emb.weight, std=0.02)
        if cfg["time"]:
            self.gap_bias = nn.Parameter(torch.zeros(H, N_GAP))
        self.in_drop = nn.Dropout(cfg["dropout"])
        self.user_tok = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, H, 4 * d, cfg["dropout"], batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        if cfg["tq"]:
            self.tq_attn = nn.MultiheadAttention(d, H, dropout=cfg["dropout"], batch_first=True)
            self.tq_gap = nn.Parameter(torch.zeros(H, N_GAP))
            self.tq_norm = nn.LayerNorm(d)
        self.bias = nn.Parameter(torch.zeros(N_ITEMS))

    def item_table(self) -> torch.Tensor:
        t = self.item_emb.weight + self.token_emb(self.item_tokens).sum(1)
        if self.item_feat is not None:
            t = t + self.meta_proj(self.item_feat)
        return t

    def encode(self, b: dict[str, torch.Tensor], table: torch.Tensor):
        items = b["items"]
        is_pad = items == N_ITEMS
        x = table[items.clamp(max=N_ITEMS - 1)] + self.rating_emb(b["ratings"])
        if self.cfg["review"]:
            r = b["rev"]
            rv = self.rev_proj(self.rev_emb[r.clamp(min=0)].float())
            x = x + rv.masked_fill((r < 0).unsqueeze(-1), 0.0)
        if self.cfg["time"]:
            x = x + self.month_emb(month_index(b["days"]))
        x = self.in_drop(x.masked_fill(is_pad.unsqueeze(-1), 0.0))
        B, L = items.shape
        x = torch.cat([self.user_tok.expand(B, -1, -1), x], 1)
        pad_full = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=items.device), is_pad], 1)
        if self.cfg["time"]:
            bias = torch.zeros(B, self.H, L + 1, L + 1, device=items.device)
            gb = gap_bucket(b["days"], b["days"])  # B, L, L
            bias[:, :, 1:, 1:] = self.gap_bias[:, gb].permute(1, 0, 2, 3)
            bias = bias.masked_fill(pad_full.view(B, 1, 1, L + 1), float("-inf"))
            Z = self.encoder(x, mask=bias.reshape(B * self.H, L + 1, L + 1))
        else:
            Z = self.encoder(x, src_key_padding_mask=pad_full)
        return self.out_norm(Z[:, 0]), Z[:, 1:], is_pad

    def readout(self, h, hist, is_pad, days, qdays):
        """Time-conditioned user vectors (B, Q, d) for query times qdays (B, Q)."""
        B, Q = qdays.shape
        L = hist.shape[1]
        q = h.unsqueeze(1) + self.month_emb(month_index(qdays))
        gb = gap_bucket(qdays, days)  # B, Q, L
        mask = self.tq_gap[:, gb].permute(1, 0, 2, 3)  # B, H, Q, L
        mask = mask.masked_fill(is_pad.view(B, 1, 1, L), float("-inf")).reshape(B * self.H, Q, L)
        o, _ = self.tq_attn(q, hist, hist, attn_mask=mask, need_weights=False)
        return self.tq_norm(q + o)

    def scores(self, b, table=None, qdays=None, qmask=None) -> torch.Tensor:
        """All-item scores (B, N). With tq: log-mean-softmax mixture over the query times."""
        table = self.item_table() if table is None else table
        h, hist, is_pad = self.encode(b, table)
        if not self.cfg["tq"]:
            return h @ table.T + self.bias
        hq = self.readout(h, hist, is_pad, b["days"], qdays)  # B, Q, d
        lp = torch.log_softmax(hq @ table.T + self.bias, -1)  # B, Q, N
        lp = lp.masked_fill(~qmask.unsqueeze(-1), float("-inf"))
        return torch.logsumexp(lp, 1) - torch.log(qmask.sum(1, keepdim=True).float())


# ----------------------------------------------------------------------------- training

def train_step(model, opt, S: Seqs, users, rng, cfg, device) -> float:
    inp_idx, tgt_idx = [], []
    for u in users:
        n = len(S.items[u])
        n_mask = int(min(max(1, round(cfg["mask_ratio"] * n)), n - 1))
        perm = rng.permutation(n)
        tgt_idx.append(perm[:n_mask])
        inp_idx.append(perm[n_mask:][: cfg["max_len"]])
    b = to_dev(make_inputs(S, users, inp_idx), device)
    table = model.item_table()
    h, hist, is_pad = model.encode(b, table)
    it = b["items"]
    shown = torch.zeros(len(users), N_ITEMS + 1, dtype=torch.bool, device=device)
    shown.scatter_(1, it, True)
    shown = shown[:, :N_ITEMS]
    if not cfg["tq"]:
        logits = h @ table.T + model.bias
        tgt = multi_hot([S.items[u][t] for u, t in zip(users, tgt_idx)], device)
        logp = torch.log_softmax(logits.masked_fill(shown, float("-inf")), 1)
        loss = -(logp.masked_fill(shown, 0.0) * tgt).sum(1).div(tgt.sum(1)).mean()
    else:
        qk = cfg["tq_train_q"]
        tsub = [t[:qk] for t in tgt_idx]  # targets are already a random permutation
        qd = torch.from_numpy(pad([S.days[u][t] for u, t in zip(users, tsub)], 0.0, np.float32)).to(device)
        qi = torch.from_numpy(pad([S.items[u][t] for u, t in zip(users, tsub)], -1, np.int64)).to(device)
        valid = (qi >= 0) & ~shown.gather(1, qi.clamp(min=0))  # duplicates of an input item carry no target
        hq = model.readout(h, hist, is_pad, b["days"], qd)  # B, Q, d
        logits = (hq @ table.T + model.bias).masked_fill(shown.unsqueeze(1), float("-inf"))
        lp = torch.log_softmax(logits, -1).gather(2, qi.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        per_user = lp.masked_fill(~valid, 0.0).sum(1) / valid.sum(1).clamp(min=1)
        loss = -per_user.mean()
        if cfg.get("tq_aux", 0.0) > 0:  # keep the plain user-token readout trained too
            tgt = multi_hot([S.items[u][t] for u, t in zip(users, tgt_idx)], device)
            lp0 = torch.log_softmax((h @ table.T + model.bias).masked_fill(shown, float("-inf")), 1)
            loss = loss + cfg["tq_aux"] * (-(lp0.masked_fill(shown, 0.0) * tgt).sum(1).div(tgt.sum(1)).mean())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss.item()


def query_times(days: np.ndarray, nq: int) -> np.ndarray:
    if len(days) <= nq:
        return days
    return days[np.round(np.linspace(0, len(days) - 1, nq)).astype(int)]


@torch.no_grad()
def score_batches(model, S: Seqs, users: np.ndarray, device, batch: int = 128):
    """Yields (user batch, all-item scores with the user's own items set to -inf); input = latest max_len items."""
    model.eval()
    cfg = model.cfg
    ml = cfg["max_len"]
    table = model.item_table()
    for s in range(0, len(users), batch):
        ub = users[s : s + batch]
        idx = [np.arange(len(S.items[u]))[-ml:] for u in ub]
        b = to_dev(make_inputs(S, ub, idx), device)
        qd = qm = None
        if cfg["tq"]:
            q = [query_times(S.days[u], cfg["tq_infer_q"]) for u in ub]  # all observed (input-part) timestamps
            qd = torch.from_numpy(pad(q, 0.0, np.float32)).to(device)
            qm = torch.from_numpy(pad([np.ones(len(x), bool) for x in q], False, bool)).to(device)
        sc = model.scores(b, table, qd, qm)
        seen = multi_hot([S.items[u] for u in ub], device).bool()
        yield ub, sc.masked_fill(seen, float("-inf"))


def topk(model, S, users, device, k=20) -> np.ndarray:
    return np.concatenate([sc.topk(k, 1).indices.cpu().numpy() for _, sc in score_batches(model, S, users, device)])


def run(cfg: dict) -> dict:
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = pick_device()
    df = load_train()
    if cfg["full"]:
        tr, va = df, None
    else:
        tr, va = split(df, "random", cfg["val_frac"], cfg["split_seed"])
    S = Seqs.from_df(tr)
    gt = None
    if va is not None and cfg["eval"]:
        gt = [g for g in Seqs.from_df(va).items]
    model = Attn2Rec(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    users = np.arange(N_USERS)
    train_users = users
    if cfg["user_frac"] < 1.0:  # nested, fixed subsample (seed 123) for the scaling curve
        train_users = np.sort(np.random.default_rng(123).permutation(N_USERS)[: int(cfg["user_frac"] * N_USERS)])
    best, best_ep, bad, log = -1.0, 0, 0, []
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        t0 = time.time()
        order = np.concatenate([rng.permutation(train_users) for _ in range(cfg["views"])])
        losses = [train_step(model, opt, S, order[i : i + cfg["batch"]], rng, cfg, device)
                  for i in range(0, len(order), cfg["batch"])]
        rec = {"epoch": ep, "loss": float(np.mean(losses)), "sec": round(time.time() - t0, 1)}
        if gt is not None:
            rec["recall20"] = recall_at_k(topk(model, S, users, device), gt)
        log.append(rec)
        print(json.dumps(rec), flush=True)
        score = rec.get("recall20", ep)
        if score > best:
            best, best_ep, bad = score, ep, 0
            torch.save({"cfg": cfg, "state": model.state_dict(), "epoch": ep}, out / "model.pt")
        else:
            bad += 1
            if gt is not None and bad >= cfg["patience"]:
                break
    summary = {"cfg": cfg, "best_epoch": best_ep, "best_recall20": best if gt is not None else None, "log": log}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def load_model(path: str | Path, device) -> Attn2Rec:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Attn2Rec(ck["cfg"])
    m.load_state_dict(ck["state"], strict=False)
    return m.to(device).eval()


# ----------------------------------------------------------------------------- reranker features

def frame_feats(u: np.ndarray, i: np.ndarray, train_df: pd.DataFrame, ckpts: list[str], name: str, device,
                batch: int = 128) -> dict[str, np.ndarray]:
    """Seed-summed renormalized z-score (z_<name>) and its within-user rank among unseen items (rank_<name>) per
    frame row (u, i), computed from the histories of `train_df` only (a split's train part, or all of train for test)."""
    from src.data import Histories
    from src.ensemble import zscore_unseen
    from src.rerank import ranks_of, renorm

    S = Seqs.from_df(train_df)
    X = Histories.from_df(train_df).csr()
    o = np.argsort(u, kind="stable")
    us, its = u[o].astype(np.int64), i[o].astype(np.int64)
    bnd = np.searchsorted(us, np.arange(N_USERS + 1))
    users = np.flatnonzero(np.diff(bnd) > 0)
    models = [load_model(c, device) for c in ckpts]
    z_s = np.full(len(us), np.nan, np.float32)
    r_s = np.full(len(us), np.nan, np.float32)
    for s in range(0, len(users), batch):
        ub = users[s : s + batch]
        seen = X[ub]
        rows, cols = np.repeat(np.arange(len(ub)), np.diff(seen.indptr)), seen.indices
        tot = 0
        for m in models:
            (_, sc), = list(score_batches(m, S, ub, device, batch=len(ub)))
            tot = tot + zscore_unseen(sc.float().cpu().numpy(), seen)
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
    return {f"z_{name}": z_out, f"rank_{name}": r_out}


def parse_args() -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--meta", default="text")
    p.add_argument("--review", action="store_true")
    p.add_argument("--time", action="store_true")
    p.add_argument("--tq", action="store_true")
    p.add_argument("--tq-train-q", dest="tq_train_q", type=int, default=8)
    p.add_argument("--tq-infer-q", dest="tq_infer_q", type=int, default=16)
    p.add_argument("--tq-aux", dest="tq_aux", type=float, default=0.0)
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
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", dest="split_seed", type=int, default=0)
    p.add_argument("--val-frac", dest="val_frac", type=float, default=0.2)
    p.add_argument("--full", action="store_true")
    p.add_argument("--no-eval", dest="eval", action="store_false",
                   help="fixed --epochs, no holdout evaluation / early stopping (extra splits)")
    p.add_argument("--user-frac", dest="user_frac", type=float, default=1.0,
                   help="scaling curve: train on this share of users (eval on all)")
    return vars(p.parse_args())


if __name__ == "__main__":
    run(parse_args())
