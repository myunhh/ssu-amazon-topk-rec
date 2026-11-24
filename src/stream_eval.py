"""Time-ordered prequential evaluation that starts from an empty state.

Every event is predicted before it is revealed. Global state (popularity, item counts,
item-item co-occurrence, the known-item set) refreshes at each UTC day boundary; a user's
history and seen set update after each of their events.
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

from src.data import data_dir

ROOT = Path(__file__).resolve().parents[1]
DAY_MS = 86_400_000
WINDOW = 50
TOP_R = 50
USER_EDGES, USER_NAMES = (1, 2, 3, 5, 10, 20), ("0", "1", "2", "3-4", "5-9", "10-19", "20+")
ITEM_EDGES, ITEM_NAMES = (1, 3, 10, 50), ("0", "1-2", "3-9", "10-49", "50+")
SAMPLE_SIZES = {"test": 20000, "train_pool": 80000}


@dataclass(frozen=True)
class Config:
    name: str
    tau: float  # popularity half-life in days; math.inf disables decay
    lam: float = 1.0  # popularity weight
    gamma: float = 0.0  # content weight
    decay: float = 1.0  # weight decay**r for the user's r-th most recent item
    personal: bool = True  # False ranks by popularity alone

    def as_json(self) -> dict:
        return {
            "name": self.name,
            "tau": None if math.isinf(self.tau) else self.tau,
            "lam": self.lam,
            "gamma": self.gamma,
            "decay": self.decay,
            "personal": self.personal,
        }


@dataclass
class Events:
    user: np.ndarray
    item: np.ndarray
    rating: np.ndarray
    ts: np.ndarray

    def __len__(self) -> int:
        return len(self.ts)


@dataclass
class StreamResult:
    ranks: np.ndarray  # (configs, events): rank of the true item in the top TOP_R, -1 outside, -2 unscored
    user_prior: np.ndarray  # the user's events before this one
    item_prior: np.ndarray  # the item's events on earlier days; 0 means unknown to the system
    lists: dict[int, np.ndarray]  # exported event -> top TOP_R items of the export config, -1 pads
    histories: dict[int, list[int]]  # exported event -> the user's earlier event indices, oldest first


def load_events() -> Events:
    df = pd.read_csv(data_dir() / "train.csv")
    df = df.iloc[np.lexsort((np.arange(len(df)), df["timestamp"].to_numpy()))]
    return Events(*(df[c].to_numpy() for c in ("user_id", "item_id", "rating", "timestamp")))


def _minmax(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    lo = torch.where(valid, x, torch.inf).amin(1, keepdim=True)
    hi = torch.where(valid, x, -torch.inf).amax(1, keepdim=True)
    span = hi - lo
    return torch.where(span > 0, (x - lo) / span.clamp_min(1e-12), torch.zeros_like(x))


def run_stream(
    ev: Events,
    n_items: int,
    configs: list[Config],
    emb: np.ndarray | None,
    score: np.ndarray,
    export: np.ndarray | None = None,
    export_config: int = 0,
    device: str = "cuda",
    chunk: int = 256,
) -> StreamResult:
    if np.any(np.diff(ev.ts) < 0):
        raise ValueError("events must be sorted by timestamp")
    dev = torch.device(device)
    n = len(ev)
    taus = sorted({c.tau for c in configs})
    decays = sorted({c.decay for c in configs if c.personal})
    need_cf = bool(decays)
    need_content = any(c.personal and c.gamma > 0 for c in configs)
    item_emb = torch.as_tensor(emb, device=dev) if need_content else None
    pop = {t: torch.zeros(n_items, dtype=torch.float64, device=dev) for t in taus}
    count = torch.zeros(n_items, dtype=torch.float32, device=dev)
    count_np = np.zeros(n_items, dtype=np.int64)
    co = torch.zeros((n_items, n_items), dtype=torch.float32, device=dev) if need_cf else None
    user_events: list[list[int]] = [[] for _ in range(int(ev.user.max()) + 1)]
    ranks = np.full((len(configs), n), -2, dtype=np.int16)
    user_prior = np.zeros(n, dtype=np.int32)
    item_prior = np.zeros(n, dtype=np.int32)
    export = np.zeros(n, dtype=bool) if export is None else export
    lists: dict[int, np.ndarray] = {}
    histories: dict[int, list[int]] = {}
    day = ev.ts // DAY_MS
    starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    ends = np.r_[starts[1:], n]
    last_day = None

    def score_chunk(batch: list[tuple[int, np.ndarray, np.ndarray]]) -> None:
        rows = len(batch)
        js = np.array([b[0] for b in batch])
        gt = torch.as_tensor(ev.item[js], device=dev)
        valid = (count > 0).expand(rows, -1).clone()
        seen_r = np.concatenate([np.full(len(b[2]), i) for i, b in enumerate(batch)])
        seen_c = np.concatenate([b[2] for b in batch])
        valid[torch.as_tensor(seen_r, device=dev), torch.as_tensor(seen_c, device=dev)] = False
        pop_n = {t: _minmax(pop[t].float().expand(rows, -1), valid) for t in taus}
        cf_n, cont_n = {}, {}
        if need_cf:
            inv = torch.where(count > 0, count.rsqrt(), torch.zeros_like(count))
            rec_idx = np.zeros((rows, WINDOW), dtype=np.int64)
            rec_len = np.array([len(b[1]) for b in batch])
            for i, b in enumerate(batch):
                rec_idx[i, : len(b[1])] = b[1]
            idx = torch.as_tensor(rec_idx, device=dev)
            filled = torch.as_tensor(np.arange(WINDOW)[None, :] < rec_len[:, None], device=dev)
            for d in decays:
                w = (d ** torch.arange(WINDOW, device=dev, dtype=torch.float32))[None, :] * filled
                a = torch.zeros((rows, n_items), device=dev).scatter_add_(1, idx, w * inv[idx])
                cf_n[d] = _minmax((a @ co) * inv, valid)
                if need_content:
                    prof = (w[..., None] * item_emb[idx]).sum(1)
                    prof = prof / prof.norm(dim=1, keepdim=True).clamp_min(1e-12)
                    cont_n[d] = _minmax(prof @ item_emb.T, valid)
        for ci, c in enumerate(configs):
            if c.personal:
                s = cf_n[c.decay] + c.lam * pop_n[c.tau]
                if c.gamma > 0:
                    s = s + c.gamma * cont_n[c.decay]
            else:
                s = pop_n[c.tau]
            val, top = s.masked_fill(~valid, -torch.inf).topk(min(TOP_R, n_items), dim=1)
            top = torch.where(torch.isfinite(val), top, -1)
            hit = top == gt[:, None]
            ranks[ci, js] = torch.where(hit.any(1), hit.int().argmax(1), -1).cpu().numpy()
            if ci == export_config:
                keep = np.flatnonzero(export[js])
                if len(keep):
                    top_np = top[torch.as_tensor(keep, device=dev)].cpu().numpy()
                    for i, row in zip(keep, top_np):
                        lists[int(js[i])] = row

    for s, e in zip(starts, ends):
        d = int(day[s])
        if last_day is not None:
            for t in taus:
                if math.isfinite(t):
                    pop[t] *= 0.5 ** ((d - last_day) / t)
        last_day = d
        item_prior[s:e] = count_np[ev.item[s:e]]
        pair_r, pair_c, batch = [], [], []
        for j in range(s, e):
            prev = user_events[int(ev.user[j])]
            prev_items = ev.item[prev]
            user_prior[j] = len(prev)
            if score[j]:
                batch.append((j, prev_items[::-1][:WINDOW], prev_items))
            if export[j]:
                histories[j] = list(prev)
            if need_cf and len(prev):
                pair_r.append(np.full(len(prev), ev.item[j]))
                pair_c.append(prev_items)
            prev.append(j)
        for b in range(0, len(batch), chunk):
            score_chunk(batch[b : b + chunk])
        today = np.bincount(ev.item[s:e], minlength=n_items)
        count_np += today
        today_t = torch.as_tensor(today, device=dev)
        count += today_t
        for t in taus:
            pop[t] += today_t
        if pair_r:
            r = torch.as_tensor(np.concatenate(pair_r), device=dev)
            c = torch.as_tensor(np.concatenate(pair_c), device=dev)
            ones = torch.ones(len(r), device=dev)
            co.index_put_((r, c), ones, accumulate=True)
            co.index_put_((c, r), ones, accumulate=True)
    return StreamResult(ranks, user_prior, item_prior, lists, histories)


def grid() -> list[Config]:
    out = [Config(f"pop_tau{t}", t, personal=False) for t in (1.0, 7.0, 30.0, 180.0, math.inf)]
    for t in (7.0, 30.0, 180.0):
        for d in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
            for lam in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
                for g in (0.0, 0.3, 1.0, 3.0, 10.0):
                    out.append(Config(f"cf_tau{t}_d{d}_lam{lam}_g{g}", t, lam, g, d))
    return out


def cluster_bootstrap(diff: np.ndarray, cluster: np.ndarray, reps: int = 2000, seed: int = 0) -> list[float]:
    """Mean of diff and a 95% interval from resampling clusters (users) with replacement."""
    _, inv = np.unique(cluster, return_inverse=True)
    sums = np.bincount(inv, weights=diff.astype(np.float64))
    cnts = np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    est = np.empty(reps)
    for r0 in range(0, reps, 100):
        idx = rng.integers(0, len(sums), (min(100, reps - r0), len(sums)))
        est[r0 : r0 + len(idx)] = sums[idx].sum(1) / cnts[idx].sum(1)
    return [float(diff.mean()), float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]


def _hits(r: np.ndarray, k: int) -> np.ndarray:
    return (r >= 0) & (r < k)


def _recall_table(ranks: np.ndarray, names: list[str], mask: np.ndarray) -> dict:
    return {
        name: {
            "n": int(mask.sum()),
            "recall20": float(_hits(ranks[i, mask], 20).mean()) if mask.any() else None,
            "recall50": float(_hits(ranks[i, mask], 50).mean()) if mask.any() else None,
        }
        for i, name in enumerate(names)
    }


def draw_samples(n: int, user_prior: np.ndarray, test_lo: int) -> dict[str, np.ndarray]:
    """Fixed LLM samples; `test_low` is every test-period event with 1-4 earlier user events."""
    rng = np.random.default_rng(0)
    idx = np.arange(n)
    test = rng.choice(idx[test_lo:], SAMPLE_SIZES["test"], replace=False)
    test_low = np.flatnonzero((idx >= test_lo) & (user_prior >= 1) & (user_prior <= 4))
    pool = rng.choice(idx[int(0.4 * n) : test_lo], SAMPLE_SIZES["train_pool"], replace=False)
    return {"test": np.sort(test), "test_low": test_low, "train_pool": np.sort(pool)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/stream_llm/stream")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ev = load_events()
    n, n_items = len(ev), int(ev.item.max()) + 1
    emb = np.load(ROOT / "artifacts/item_bge.npy").astype(np.float32)
    dev_lo, test_lo = int(0.6 * n), int(0.8 * n)
    period = np.zeros(n, dtype=np.int8)
    period[dev_lo:test_lo] = 1
    period[test_lo:] = 2

    configs = grid()
    p1 = run_stream(ev, n_items, configs, emb, score=period == 1, device=args.device)
    dev_recall = {c.name: float(_hits(p1.ranks[i, dev_lo:test_lo], 20).mean()) for i, c in enumerate(configs)}
    print(f"pass 1 done {time.time() - t0:.0f}s", flush=True)

    def best(pred) -> Config:
        return max((c for c in configs if pred(c)), key=lambda c: dev_recall[c.name])

    picks = {
        "B0": next(c for c in configs if not c.personal and math.isinf(c.tau)),
        "B1": best(lambda c: not c.personal),
        "B2": best(lambda c: c.personal and c.gamma == 0),
        "B3": best(lambda c: c.personal and c.gamma > 0),
    }
    labels = list(picks)
    selected = [picks[k] for k in labels]
    generator = max(range(len(selected)), key=lambda i: dev_recall[selected[i].name])
    samples = draw_samples(n, p1.user_prior, test_lo)
    export = np.zeros(n, dtype=bool)
    for v in samples.values():
        export[v] = True

    p2 = run_stream(ev, n_items, selected, emb, score=np.ones(n, dtype=bool), export=export,
                    export_config=generator, device=args.device)
    print(f"pass 2 done {time.time() - t0:.0f}s", flush=True)
    assert np.array_equal(p1.user_prior, p2.user_prior) and np.array_equal(p1.item_prior, p2.item_prior)

    ub = np.digitize(p2.user_prior, USER_EDGES)
    ib = np.digitize(p2.item_prior, ITEM_EDGES)
    years = pd.to_datetime(ev.ts, unit="ms", utc=True).year.to_numpy()
    scopes = {"warmup": period == 0, "dev": period == 1, "test": period == 2}
    test = period == 2
    pairs = [("B1", "B0"), ("B2", "B1"), ("B3", "B2"), ("B3", "B1")]
    results = {
        "periods": {
            "n_events": n,
            "dev_start_ts": int(ev.ts[dev_lo]),
            "test_start_ts": int(ev.ts[test_lo]),
            "counts": {"warmup": int((period == 0).sum()), "dev": int((period == 1).sum()), "test": int(test.sum())},
        },
        "selected": {k: picks[k].as_json() | {"dev_recall20": dev_recall[picks[k].name]} for k in labels},
        "generator": labels[generator],
        "dev_grid": {c.name: c.as_json() | {"dev_recall20": dev_recall[c.name]} for c in configs},
        "dev": _recall_table(p2.ranks, labels, period == 1),
        "test": _recall_table(p2.ranks, labels, test),
        "by_user_bucket": {
            s: {USER_NAMES[b]: _recall_table(p2.ranks, labels, m & (ub == b)) for b in range(len(USER_NAMES))}
            for s, m in scopes.items()
        },
        "by_item_bucket": {
            s: {ITEM_NAMES[b]: _recall_table(p2.ranks, labels, m & (ib == b)) for b in range(len(ITEM_NAMES))}
            for s, m in scopes.items()
        },
        "by_year": {int(y): _recall_table(p2.ranks, labels, years == y) for y in np.unique(years)},
        "hindsight": {
            "labels": ["B1", "B2", "B3"],
            "applies_to": ["by_user_bucket.warmup", "by_item_bucket.warmup", "by_year"],
            "reason": "settings were chosen on the dev period, which comes after warm-up",
        },
        "test_ci": {
            f"{a}-{b}": cluster_bootstrap(
                _hits(p2.ranks[labels.index(a), test], 20).astype(np.float64)
                - _hits(p2.ranks[labels.index(b), test], 20),
                ev.user[test],
            )
            for a, b in pairs
        },
        "samples": {k: len(v) for k, v in samples.items()},
        "train_pool_written": int(sum(p2.ranks[generator, j] >= 0 for j in samples["train_pool"])),
        "seconds": round(time.time() - t0, 1),
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(args.out / "ranks.npz", ranks=p2.ranks, labels=np.array(labels), user_prior=p2.user_prior,
                        item_prior=p2.item_prior, period=period)
    with open(args.out / "llm_samples.jsonl", "w") as f:
        for split, idx in samples.items():
            for j in idx:
                j = int(j)
                if split == "train_pool" and p2.ranks[generator, j] < 0:
                    continue
                f.write(json.dumps({
                    "event": j, "split": split, "user": int(ev.user[j]), "item": int(ev.item[j]),
                    "ts": int(ev.ts[j]), "hist_n": int(p2.user_prior[j]),
                    "cands": p2.lists[j].tolist(), "gt_rank": int(p2.ranks[generator, j]),
                    "history": [[int(ev.item[h]), float(ev.rating[h]), int(ev.ts[h])] for h in p2.histories[j]],
                }) + "\n")
    for k in labels:
        print(k, picks[k].name, "dev", round(results["dev"][k]["recall20"], 5), "test", round(results["test"][k]["recall20"], 5))
    print(f"generator {labels[generator]}; wrote {args.out}; {results['seconds']}s")


if __name__ == "__main__":
    main()
