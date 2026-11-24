from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from src.data import N_ITEMS, N_USERS, Histories, load_item_meta, load_test_users, load_train, split
from src.ensemble import zscore_unseen
from src.models.cgease import ContentGramEASE, cosine_gram, group_gram
from src.models.episode import EpisodeKNN
from src.models.textknn import TextKNN
from src.predict import build_scorer
from src.train import ARTIFACTS, pick_device

VAL_ATTN = [f"runs/a20_base_random{s}/model.pt" for s in ("", *(f"_s{i}" for i in range(1, 10)))]
FULL_ATTN = [f"runs/abase_full_s{i}/model.pt" for i in range(10)]
BLEND = {"ease": 0.25, "attn": 2.0, "bge": 0.25, "review": 0.1, "episode": 0.25}
FEATS = ["z_ease", "z_attn", "z_bge", "z_review", "z_minilm", "z_blend", "blend_rank",
         "item_logpop", "item_mean_rating", "meta_avg_rating", "meta_log_nrating", "price",
         "user_len", "user_mean_rating", "bge_max", "bge_mean", "store_share", "time_overlap", "month_gap"]
FEATS_V2 = FEATS + ["z_episode", "rank_ease", "rank_attn", "rank_bge", "rank_review", "rank_episode", "n_src", "attn_std",
                     "ease_max", "ease_top3", "ease_neg", "ease_npos", "ease_share",
                     "leaf_share", "cat3_share", "price_rel"]
EXTRA_ATTN = {"mask4": ([f"runs/a20_mask4{s}/model.pt" for s in ("", "_s1", "_s2")],
                       [f"runs/m4_full_s{i}/model.pt" for i in range(3)], 0.5)}
EP_VARIANTS = {"ep30": {"window_days": 30.0}, "ep365": {"window_days": 365.0},
               "epdecay": {"window_days": 365.0, "decay_days": 60.0}}
FEATS_V3 = FEATS_V2 + [f"z_{k}" for k in EP_VARIANTS]
CONTENT_FEATS = ["launch_after_last", "launch_after_first", "launch_age_med", "dept_share", "z_bgerich", "bgerich_max"]
EXPERTS = ("ease", "attn", "bge", "review", "episode")
CG = {"lam": 500.0, "rho": 1.0, "text": (8.4, 2.0), "review": (3.0, 4.0), "store": 2.0, "cat": 3.0}
CG_VARIANTS = {"cgtext": {**CG, "review": (0.0, 4.0), "store": 0.0, "cat": 0.0},
               "cgreview": {**CG, "text": (0.0, 2.0), "store": 0.0, "cat": 0.0}}
CG_FEATS = {"base": ["z_cg", "rank_cg"]}
CG_FEATS["ev"] = CG_FEATS["base"] + ["cg_max", "cg_top3", "cg_neg", "cg_npos", "cg_share"]
CG_FEATS["full"] = CG_FEATS["ev"] + [f"z_{k}" for k in CG_VARIANTS]
N_MONTHS = (2023 - 2006) * 12 + 6


def renorm(z: np.ndarray, seen_rows: np.ndarray, seen_cols: np.ndarray) -> np.ndarray:
    z = z.copy()
    z[seen_rows, seen_cols] = np.nan
    z = (z - np.nanmean(z, 1, keepdims=True)) / (np.nanstd(z, 1, keepdims=True) + 1e-6)
    z[seen_rows, seen_cols] = 0.0
    return z


class Components:
    def __init__(self, hist: Histories, attn: list[str], review_emb: str, device,
                 extra: dict[str, tuple[list[str], float]] | None = None, with_cg: bool = False):
        self.X = hist.csr()
        self.cg = fit_cg(hist, review_emb) if with_cg else None
        self.extra = {k: ([build_scorer(f"attn:{c}", hist, self.X, device) for c in ck], w)
                      for k, (ck, w) in (extra or {}).items()}
        self.episode = EpisodeKNN(90.0, 100).fit(hist)
        self.hist = hist
        self.ease = build_scorer("ease:500", hist, self.X, device)
        self.attn = [build_scorer(f"attn:{c}", hist, self.X, device) for c in attn]
        self.bge_emb = np.load(ARTIFACTS / "item_bge.npy").astype(np.float32)
        self.bge = TextKNN(self.bge_emb, 100, 6.0).fit(self.X)
        self.review = TextKNN(np.load(ARTIFACTS / review_emb), 100, 12.0).fit(self.X)
        self.minilm = TextKNN(np.load(ARTIFACTS / "item_text.npy"), 100, 6.0).fit(self.X)
        self.bge_emb /= np.linalg.norm(self.bge_emb, axis=1, keepdims=True) + 1e-8

    def zscores(self, users: np.ndarray) -> dict[str, np.ndarray]:
        seen = self.X[users]
        rows, cols = np.repeat(np.arange(len(users)), np.diff(seen.indptr)), seen.indices
        z = {k: zscore_unseen(getattr(self, k).score(users), seen) for k in ("ease", "bge", "review", "minilm", "episode")}
        per_seed = np.stack([zscore_unseen(a.score(users), seen) for a in self.attn])
        z["attn"] = renorm(per_seed.sum(0), rows, cols)
        if self.cg is not None:
            z["cg"] = zscore_unseen(self.cg.score(users), seen)
        z["attn_std"] = per_seed.std(0)
        del per_seed
        for k, (scorers, _) in self.extra.items():
            z[k] = renorm(sum(zscore_unseen(s.score(users), seen) for s in scorers), rows, cols)
        blend = sum(w * z[k] for k, w in BLEND.items()) + sum(w * z[k] for k, (_, w) in self.extra.items())
        blend[rows, cols] = -np.inf
        z["blend"] = blend
        return z


def item_stats(tr: pd.DataFrame) -> dict[str, np.ndarray]:
    meta = load_item_meta()
    cnt = np.bincount(tr.item_id, minlength=N_ITEMS)
    rsum = np.bincount(tr.item_id, weights=tr.rating, minlength=N_ITEMS)
    price = np.array([r["price"] if isinstance(r.get("price"), (int, float)) else np.nan for r in meta], dtype=np.float32)
    stores = pd.factorize(pd.Series([(r.get("store") or "").strip().lower() or None for r in meta]))[0]
    cats = [r.get("categories") or [] for r in meta]
    leaf = pd.factorize(pd.Series([c[-1] if c else None for c in cats]))[0]
    cat3 = pd.factorize(pd.Series([" > ".join(c[:3]) if c else None for c in cats]))[0]
    return {
        "item_logpop": np.log1p(cnt).astype(np.float32),
        "item_mean_rating": (rsum / np.maximum(cnt, 1)).astype(np.float32),
        "meta_avg_rating": np.array([r.get("average_rating") or np.nan for r in meta], dtype=np.float32),
        "meta_log_nrating": np.log1p(np.array([r.get("rating_number") or 0 for r in meta], dtype=np.float32)),
        "price": price,
        "store": stores,
        "leaf": leaf,
        "cat3": cat3,
        "logprice": np.log(price),
    }


def share_of(codes: np.ndarray, hist_items: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Share of the user's history with the candidate's code; code -1 (missing) never matches."""
    h = codes[hist_items]
    h = h[h >= 0]
    counts = np.bincount(h, minlength=codes.max() + 1)
    c = codes[cand]
    return np.where(c >= 0, counts[np.maximum(c, 0)], 0) / len(hist_items)


def ranks_of(score: np.ndarray) -> np.ndarray:
    order = np.argsort(-score, axis=1)
    rk = np.empty_like(order)
    np.put_along_axis(rk, order, np.arange(score.shape[1])[None, :].repeat(len(score), 0), axis=1)
    return rk


def candidate_frame(comp: Components, stats: dict, users: np.ndarray, n_cand: int, extra_k: int = 0,
                    batch: int = 512, cg_k: int = 0,
                    proposals: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    for name, values in (proposals or {}).items():
        if (not name.isidentifier() or values.ndim != 2 or values.shape[0] != comp.X.shape[0]
                or not np.issubdtype(values.dtype, np.integer)
                or np.any((values < -1) | (values >= comp.X.shape[1]))):
            raise ValueError(f"invalid per-user proposals: {name}")
    parts = []
    for s in range(0, len(users), batch):
        ub = users[s : s + batch]
        z = comp.zscores(ub)
        seen = comp.X[ub]
        srows, scols = np.repeat(np.arange(len(ub)), np.diff(seen.indptr)), seen.indices
        rk = {"blend": ranks_of(z["blend"])}
        for k in EXPERTS:
            m = z[k].copy()
            m[srows, scols] = -np.inf
            rk[k] = ranks_of(m)
        pick = rk["blend"] < n_cand
        for k in EXPERTS:
            pick |= rk[k] < extra_k
        if cg_k:
            m = z["cg"].copy()
            m[srows, scols] = -np.inf
            rk["cg"] = ranks_of(m)
            pick |= rk["cg"] < cg_k
        base_pick = pick.copy() if proposals else None
        sources = {}
        for name, values in (proposals or {}).items():
            selected = values[ub]
            source = np.zeros_like(pick)
            pr, pc = np.nonzero(selected >= 0)
            source[pr, selected[pr, pc]] = True
            source[srows, scols] = False
            pick |= source
            sources[name] = source
        pick[srows, scols] = False
        r, c = np.nonzero(pick)
        f = {"user": ub[r], "item": c, "blend_rank": rk["blend"][r, c]}
        if proposals:
            f["candidate_new"] = (~base_pick[r, c]).astype(np.float32)
            for name, source in sources.items():
                f[f"candidate_from_{name}"] = source[r, c].astype(np.float32)
        if cg_k:
            f["z_cg"], f["rank_cg"] = z["cg"][r, c], rk["cg"][r, c]
        for k in ("ease", "attn", "bge", "review", "minilm", "blend", "episode", *comp.extra):
            f[f"z_{k}"] = z[k][r, c]
        f["attn_std"] = z["attn_std"][r, c]
        for k in EXPERTS:
            f[f"rank_{k}"] = rk[k][r, c]
        f["n_src"] = sum((rk[k][r, c] < 50).astype(np.int8) for k in EXPERTS)
        for k in ("item_logpop", "item_mean_rating", "meta_avg_rating", "meta_log_nrating", "price"):
            f[k] = stats[k][c]
        names = ("bge_max", "bge_mean", "store_share", "user_len", "user_mean_rating", "ease_max", "ease_top3",
                 "ease_neg", "ease_npos", "ease_share", "leaf_share", "cat3_share", "price_rel")
        out = {n: np.full(len(c), np.nan, np.float32) for n in names}
        bounds = np.searchsorted(r, np.arange(len(ub) + 1))
        for j, u in enumerate(ub):
            sl = slice(bounds[j], bounds[j + 1])
            cj, h = c[sl], comp.hist.items[u]
            S = comp.bge_emb[cj] @ comp.bge_emb[h].T
            out["bge_max"][sl], out["bge_mean"][sl] = S.max(1), S.mean(1)
            out["store_share"][sl] = share_of(stats["store"], h, cj)
            out["leaf_share"][sl] = share_of(stats["leaf"], h, cj)
            out["cat3_share"][sl] = share_of(stats["cat3"], h, cj)
            out["user_len"][sl], out["user_mean_rating"][sl] = len(h), comp.hist.ratings[u].mean()
            B = comp.ease.B[np.ix_(h, cj)]
            pos = np.maximum(B, 0)
            out["ease_max"][sl] = B.max(0)
            out["ease_top3"][sl] = -np.sort(-B, axis=0)[:3].sum(0)
            out["ease_neg"][sl] = np.minimum(B, 0).sum(0)
            out["ease_npos"][sl] = (B > 1e-3).sum(0)
            out["ease_share"][sl] = pos.max(0) / (pos.sum(0) + 1e-9)
            lp = stats["logprice"][h]
            lp = lp[~np.isnan(lp)]
            if len(lp):
                out["price_rel"][sl] = stats["logprice"][cj] - np.median(lp)
        f.update(out)
        parts.append(pd.DataFrame(f))
    return pd.concat(parts, ignore_index=True)


def add_time_feats(df: pd.DataFrame, train: pd.DataFrame, sigma: float = 1.0) -> None:
    """Overlap of the user's and the item's smoothed monthly activity histograms, plus their median-month gap."""
    d = pd.to_datetime(train.timestamp, unit="ms")
    m = ((d.dt.year - 2006) * 12 + d.dt.month - 1).to_numpy()
    U = np.zeros((N_USERS, N_MONTHS), np.float32)
    H = np.zeros((N_ITEMS, N_MONTHS), np.float32)
    np.add.at(U, (train.user_id.to_numpy(), m), 1)
    np.add.at(H, (train.item_id.to_numpy(), m), 1)
    med = lambda A: (np.cumsum(A, 1) >= A.sum(1, keepdims=True) / 2).argmax(1)
    u, i = df["user"].to_numpy(), df["item"].to_numpy()
    df["month_gap"] = np.abs(med(U)[u] - med(H)[i]).astype(np.float32)
    U = gaussian_filter1d(U, sigma, axis=1)
    H = gaussian_filter1d(H, sigma, axis=1)
    U /= U.sum(1, keepdims=True) + 1e-9
    H /= H.sum(1, keepdims=True) + 1e-9
    df["time_overlap"] = np.concatenate([np.einsum("ij,ij->i", U[u[s:s + 500_000]], H[i[s:s + 500_000]])
                                         for s in range(0, len(u), 500_000)])


def add_episode_feats(df: pd.DataFrame, hist: Histories, variants: dict = EP_VARIANTS, batch: int = 2048) -> None:
    """Z-scored (over unseen items) episode-graph scores for each frame row, one column per graph variant."""
    X = hist.csr()
    u, i = df["user"].to_numpy(), df["item"].to_numpy()
    for name, kw in variants.items():
        m = EpisodeKNN(k=100, **kw).fit(hist)
        out = np.full(len(df), np.nan, np.float32)
        for lo in range(0, int(u.max()) + 1, batch):
            users = np.arange(lo, min(lo + batch, int(u.max()) + 1))
            sel = np.flatnonzero((u >= lo) & (u < lo + batch))
            z = zscore_unseen(m.score(users), X[users])
            out[sel] = z[u[sel] - lo, i[sel]]
        df[f"z_{name}"] = out


def fit_cg(hist: Histories, review_emb: str, cfg: dict = CG) -> ContentGramEASE:
    """Content-Gram EASE with the grams and weights in cfg (cosine grams: (weight, power) per embedding file)."""
    G = np.zeros((N_ITEMS, N_ITEMS), np.float32)
    for path, (w, p) in (("item_bge.npy", cfg["text"]), (review_emb, cfg["review"])):
        if w:
            C = cosine_gram(np.load(ARTIFACTS / path), p)
            C *= w
            G += C
            del C
    if cfg["store"] or cfg["cat"]:
        meta = load_item_meta()
        stores = pd.factorize(pd.Series([(r.get("store") or "").strip().lower() or None for r in meta]))[0]
        paths = pd.factorize(pd.Series([" > ".join(r.get("categories") or []) or None for r in meta]))[0]
        G += (cfg["store"] * group_gram(stores) + cfg["cat"] * group_gram(paths)).toarray()
    return ContentGramEASE(cfg["lam"], cfg["rho"]).fit(hist.csr(), G)


def cg_z_rank(m: ContentGramEASE, X, u: np.ndarray, i: np.ndarray, batch: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Per frame row: the model's z-score and rank, both over the user's unseen items."""
    z_out, r_out = np.full(len(u), np.nan, np.float32), np.zeros(len(u), np.int32)
    n = int(u.max()) + 1
    for lo in range(0, n, batch):
        users = np.arange(lo, min(lo + batch, n))
        sel = np.flatnonzero((u >= lo) & (u < lo + batch))
        seen = X[users]
        z = zscore_unseen(m.score(users), seen)
        z_out[sel] = z[u[sel] - lo, i[sel]]
        z[np.repeat(np.arange(len(users)), np.diff(seen.indptr)), seen.indices] = -np.inf
        r_out[sel] = ranks_of(z)[u[sel] - lo, i[sel]]
    return z_out, r_out


def add_cg_feats(df: pd.DataFrame, hist: Histories, review_emb: str, level: str,
                 m: ContentGramEASE | None = None) -> None:
    """Content-Gram EASE features: z-score and rank (base), per-history-item weight evidence (ev), single-gram variants (full)."""
    X = hist.csr()
    u, i = df["user"].to_numpy(), df["item"].to_numpy()
    m = m or fit_cg(hist, review_emb)
    if "z_cg" not in df:
        df["z_cg"], df["rank_cg"] = cg_z_rank(m, X, u, i)
    if level == "base":
        return
    assert (np.diff(u) >= 0).all(), "add_cg_feats needs a user-sorted frame"
    out = {k: np.zeros(len(df), np.float32) for k in CG_FEATS["ev"][2:]}
    bounds = np.searchsorted(u, np.arange(int(u.max()) + 2))
    for user in range(int(u.max()) + 1):
        sl = slice(bounds[user], bounds[user + 1])
        if sl.start == sl.stop:
            continue
        B = m.B[np.ix_(hist.items[user], i[sl])]
        pos = np.maximum(B, 0)
        out["cg_max"][sl] = B.max(0)
        out["cg_top3"][sl] = -np.sort(-B, axis=0)[:3].sum(0)
        out["cg_neg"][sl] = np.minimum(B, 0).sum(0)
        out["cg_npos"][sl] = (B > 1e-3).sum(0)
        out["cg_share"][sl] = pos.max(0) / (pos.sum(0) + 1e-9)
    for k, v in out.items():
        df[k] = v
    if level == "ev":
        return
    for name, cfg in CG_VARIANTS.items():
        del m
        m = fit_cg(hist, review_emb, cfg)
        df[f"z_{name}"] = cg_z_rank(m, X, u, i)[0]


def add_attn_feats(df: pd.DataFrame, hist: Histories, variants: dict[str, list[str]], device, batch: int = 512) -> None:
    """Per-variant seed-summed, renormalized attention z-score for each frame row (like z_attn, for extra checkpoints)."""
    X = hist.csr()
    u, i = df["user"].to_numpy(), df["item"].to_numpy()
    n = int(u.max()) + 1
    for name, ckpts in variants.items():
        scorers = [build_scorer(f"attn:{c}", hist, X, device) for c in ckpts]
        out = np.full(len(df), np.nan, np.float32)
        for lo in range(0, n, batch):
            users = np.arange(lo, min(lo + batch, n))
            sel = np.flatnonzero((u >= lo) & (u < lo + batch))
            seen = X[users]
            rows, cols = np.repeat(np.arange(len(users)), np.diff(seen.indptr)), seen.indices
            z = renorm(sum(zscore_unseen(s.score(users), seen) for s in scorers), rows, cols)
            out[sel] = z[u[sel] - lo, i[sel]]
        df[f"z_{name}"] = out


def add_content_feats(df: pd.DataFrame, hist: Histories, batch: int = 2048) -> None:
    """Item launch date (details 'Date First Available') vs the user's activity span, department share, and rich-text BGE similarity."""
    meta = load_item_meta()
    launch = pd.to_datetime(pd.Series([(r.get("details") or {}).get("Date First Available") for r in meta]),
                            format="%B %d, %Y", errors="coerce")
    launch_day = (launch.astype("int64") // 86_400_000_000_000).where(launch.notna()).to_numpy(np.float64)
    dept = pd.factorize(pd.Series([(r.get("details") or {}).get("Department") for r in meta]))[0]
    day = lambda f: np.array([f(t) / 86_400_000 if len(t) else np.nan for t in hist.times])
    first, last, med = day(np.min), day(np.max), day(np.median)
    u, i = df["user"].to_numpy(), df["item"].to_numpy()
    df["launch_after_last"] = (launch_day[i] - last[u]).astype(np.float32)
    df["launch_after_first"] = (launch_day[i] - first[u]).astype(np.float32)
    df["launch_age_med"] = (med[u] - launch_day[i]).astype(np.float32)
    emb = np.load(ARTIFACTS / "item_bge_rich.npy").astype(np.float32)
    X = hist.csr()
    knn = TextKNN(emb, 100, 6.0).fit(X)
    z = np.full(len(df), np.nan, np.float32)
    n = int(u.max()) + 1
    for lo in range(0, n, batch):
        users = np.arange(lo, min(lo + batch, n))
        sel = np.flatnonzero((u >= lo) & (u < lo + batch))
        z[sel] = zscore_unseen(knn.score(users), X[users])[u[sel] - lo, i[sel]]
    df["z_bgerich"] = z
    ds, mx = np.zeros(len(df), np.float32), np.zeros(len(df), np.float32)
    assert (np.diff(u) >= 0).all(), "add_content_feats needs a user-sorted frame"
    bounds = np.searchsorted(u, np.arange(n + 1))
    for user in range(n):
        sl = slice(bounds[user], bounds[user + 1])
        if sl.start == sl.stop:
            continue
        h, cj = hist.items[user], i[sl]
        ds[sl] = share_of(dept, h, cj)
        mx[sl] = (emb[cj] @ emb[h].T).max(1)
    df["dept_share"], df["bgerich_max"] = ds, mx


def edge_ratio(full: pd.DataFrame, tr_local: pd.DataFrame, va_local: pd.DataFrame, core: int = 15,
               keep: float = 0.8) -> np.ndarray:
    """Per-item factor E_test[hidden | t] / E_local[hold | fit count = t], t = full-train count.

    Assumes items were filtered to >= `core` raw interactions before a random `1 - keep` per-user holdout, so
    low-count items hide more than the reranker learned on the local split. Prior over raw counts fitted by EM.
    """
    from scipy.stats import binom

    t = np.bincount(full.item_id, minlength=N_ITEMS)
    ht = np.bincount(t)
    ts = np.flatnonzero(ht)
    M = np.arange(core, 6000)
    L = binom.pmf(ts[:, None], M[None, :], keep)
    pi = np.full(len(M), 1 / len(M))
    for _ in range(300):
        post = L * pi
        post /= post.sum(1, keepdims=True) + 1e-300
        pi = (ht[ts][:, None] * post).sum(0)
        pi /= pi.sum()
    post = L * pi
    post /= post.sum(1, keepdims=True)
    e_test = dict(zip(ts, (post * (M[None, :] - ts[:, None])).sum(1)))
    fit_c = np.bincount(tr_local.item_id, minlength=N_ITEMS)
    hold_c = np.bincount(va_local.item_id, minlength=N_ITEMS)
    e_local = pd.Series(hold_c).groupby(fit_c).mean()
    ratio = np.ones(t.max() + 1)
    for c in range(t.min(), core):
        if c in e_test and c in e_local.index:
            ratio[c] = np.clip(e_test[c] / e_local[c], 1.0, 3.0)
    return ratio[t]


def calibrate(p: np.ndarray, items: np.ndarray, expected: np.ndarray, gamma: float) -> np.ndarray:
    """Scale each item's scores toward its expected hidden mass, rescaled to the candidate pool's total score."""
    col = np.bincount(items, weights=p, minlength=N_ITEMS)
    present = np.unique(items)
    s = col.sum() / expected[present].sum()
    return p * ((s * expected / np.maximum(col, 1e-9)) ** gamma)[items]


def recall_from_frame(df: pd.DataFrame, score: str, gt: list[np.ndarray]) -> float:
    top = df.sort_values(["user", score], ascending=[True, False]).groupby("user").head(20)
    hits = top["label"].groupby(top["user"]).sum()
    users = df["user"].unique()
    return float(hits.reindex(users, fill_value=0).sum() / sum(min(len(gt[u]), 20) for u in users))


def fit_ranker(df: pd.DataFrame, rounds: int, feats: list[str], seed: int = 0) -> lgb.Booster:
    params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 1000,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "seed": seed}
    return lgb.train(params, lgb.Dataset(df[feats], df["label"]), rounds)


def build_val_frame(n_cand: int, extra_k: int, device, extra: list[str] = (),
                    cg_k: int = 0) -> tuple[pd.DataFrame, list[np.ndarray]]:
    tr, va = split(load_train(), "random", 0.2, 0)
    hist, gt = Histories.from_df(tr), Histories.from_df(va).items
    comp = Components(hist, VAL_ATTN, "item_review_val20.npy", device,
                      {k: (EXTRA_ATTN[k][0], EXTRA_ATTN[k][2]) for k in extra}, with_cg=cg_k > 0)
    df = candidate_frame(comp, item_stats(tr), np.arange(N_USERS), n_cand, extra_k, cg_k=cg_k)
    gset = pd.DataFrame({"user": va.user_id, "item": va.item_id, "label": 1})
    df = df.merge(gset, on=["user", "item"], how="left").fillna({"label": 0})
    df["label"] = df["label"].astype(np.int32)
    return df, gt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["cv", "test"], required=True)
    p.add_argument("--n-cand", dest="n_cand", type=int, default=100)
    p.add_argument("--extra-k", dest="extra_k", type=int, default=0, help="also take each expert's top-k items as candidates")
    p.add_argument("--feats", choices=["base", "v2", "v3"], default="base")
    p.add_argument("--extra-attn", dest="extra_attn", nargs="*", default=[], choices=list(EXTRA_ATTN),
                   help="extra attention checkpoint groups added to the blend and as features")
    p.add_argument("--content", action="store_true", help="add launch-date, department and rich-text BGE features")
    p.add_argument("--cg", choices=list(CG_FEATS), default=None, help="Content-Gram EASE feature set")
    p.add_argument("--cg-cand", dest="cg_cand", type=int, default=0,
                   help="also take the Content-Gram EASE top-k items as candidates (needs its own --cache)")
    p.add_argument("--bag", type=int, default=1, help="average within-fold percentile ranks of this many LightGBM seeds")
    p.add_argument("--calib-gamma", dest="calib_gamma", type=float, default=0.0,
                   help="item-marginal calibration strength (uses mean-probability bagging)")
    p.add_argument("--edge-boost", dest="edge_boost", type=float, default=0.0,
                   help="exponent on the k-core edge ratio for low-count items, test mode only")
    p.add_argument("--dump-test", dest="dump_test", default=None,
                   help="save test candidates and bagged scores (before calibration/boost) to this .npz")
    p.add_argument("--rounds", type=int, default=600)
    p.add_argument("--cache", default="runs/rerank_val_frame.pkl")
    p.add_argument("--out", default="submissions/rerank.csv")
    a = p.parse_args()
    device = pick_device()
    feats = {"base": FEATS, "v2": FEATS_V2, "v3": FEATS_V3}[a.feats] + [f"z_{k}" for k in a.extra_attn]
    feats += CONTENT_FEATS if a.content else []
    feats += CG_FEATS[a.cg] if a.cg else []
    prob = a.calib_gamma > 0 or a.edge_boost > 0
    bagged = (lambda models, X: np.mean([m.predict(X) for m in models], 0)) if prob else \
        (lambda models, X: sum(pd.Series(m.predict(X)).rank(pct=True).to_numpy() for m in models))
    cache = Path(a.cache)
    spec = {"n_cand": a.n_cand, "extra_k": a.extra_k, "val_attn": VAL_ATTN, "blend": BLEND}
    if a.extra_attn:
        spec["extra_attn"] = {k: EXTRA_ATTN[k] for k in a.extra_attn}
    if a.cg_cand:
        spec["cg_cand"], spec["cg"] = a.cg_cand, json.loads(json.dumps(CG))
    side = cache.with_suffix(".json")
    tr, va = split(load_train(), "random", 0.2, 0)
    gt = Histories.from_df(va).items
    if cache.exists():
        if json.loads(side.read_text()) != spec:
            raise SystemExit(f"cache {cache} was built with {side.read_text()}, not {spec}")
        df = pd.read_pickle(cache)
    else:
        df, gt = build_val_frame(a.n_cand, a.extra_k, device, a.extra_attn, a.cg_cand)
        df.to_pickle(cache)
        side.write_text(json.dumps(spec))
    add_time_feats(df, tr)
    if a.feats == "v3":
        add_episode_feats(df, Histories.from_df(tr))
    if a.content:
        add_content_feats(df, Histories.from_df(tr))
    if a.cg:
        add_cg_feats(df, Histories.from_df(tr), "item_review_val20.npy", a.cg)
    if a.mode == "cv":
        print(json.dumps({"cand_recall": float(df.label.sum() / sum(min(len(g), 20) for g in gt)),
                          "linear_blend": recall_from_frame(df, "z_blend", gt)}), flush=True)
        fold = (df["user"].to_numpy() % 2)
        scores = np.empty(len(df))
        for k in (0, 1):
            ms = [fit_ranker(df[fold != k], a.rounds, feats, sd) for sd in range(a.bag)]
            scores[fold == k] = bagged(ms, df.loc[fold == k, feats])
            if k == 0:
                imp = dict(zip(feats, ms[0].feature_importance("gain").round().tolist()))
        if a.calib_gamma > 0:
            scores = calibrate(scores, df["item"].to_numpy(), 0.25 * np.bincount(tr.item_id, minlength=N_ITEMS),
                               a.calib_gamma)
        df["rr"] = scores
        print(json.dumps({"rerank_cv": recall_from_frame(df, "rr", gt), "importance": imp}), flush=True)
        return
    models = [fit_ranker(df, a.rounds, feats, sd) for sd in range(a.bag)]
    del df
    full = load_train()
    comp = Components(Histories.from_df(full), FULL_ATTN, "item_review_full.npy", device,
                      {k: (EXTRA_ATTN[k][1], EXTRA_ATTN[k][2]) for k in a.extra_attn}, with_cg=a.cg_cand > 0)
    users = load_test_users()
    tf = candidate_frame(comp, item_stats(full), users, a.n_cand, a.extra_k, cg_k=a.cg_cand)
    add_time_feats(tf, full)
    if a.feats == "v3":
        add_episode_feats(tf, comp.hist)
    if a.content:
        add_content_feats(tf, comp.hist)
    if a.cg:
        add_cg_feats(tf, comp.hist, "item_review_full.npy", a.cg, comp.cg)
    tf["rr"] = bagged(models, tf[feats])
    ti = tf["item"].to_numpy()
    if a.dump_test:
        np.savez(a.dump_test, user=tf["user"].to_numpy(), item=ti, score=tf["rr"].to_numpy())
    if a.calib_gamma > 0:
        tf["rr"] = calibrate(tf["rr"].to_numpy(), ti, 0.25 * np.bincount(full.item_id, minlength=N_ITEMS), a.calib_gamma)
    if a.edge_boost > 0:
        boost = edge_ratio(full, tr, va) ** a.edge_boost
        tf["rr"] = tf["rr"].to_numpy() * boost[ti]
        print(json.dumps({"edge_boosted_rows": float((boost[ti] > 1).mean())}), flush=True)
    top = tf.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
    rec = top.groupby("user")["item"].apply(lambda s: " ".join(map(str, s)))
    pd.DataFrame({"user_id": users, "item_id": rec.reindex(users).to_numpy()}).to_csv(a.out, index=False)
    print(json.dumps({"wrote": a.out}), flush=True)


if __name__ == "__main__":
    main()
