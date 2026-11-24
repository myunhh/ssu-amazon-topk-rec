from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from src.data import load_item_meta
from src.train import ARTIFACTS


def item_text(row: dict, max_features: int = 5) -> str:
    cats = " > ".join(row.get("categories") or [])
    feats = " ; ".join((row.get("features") or [])[:max_features])
    parts = [row.get("title") or "", cats, f"store: {row.get('store') or ''}", feats]
    return " | ".join(p for p in parts if p)


def build_text(model_name: str, batch: int) -> None:
    from sentence_transformers import SentenceTransformer

    meta = load_item_meta()
    texts = [item_text(r) for r in meta]
    enc = SentenceTransformer(model_name)
    emb = enc.encode(texts, batch_size=batch, show_progress_bar=True, normalize_embeddings=True)
    np.save(ARTIFACTS / "item_text.npy", emb.astype(np.float32))
    print("item_text.npy", emb.shape)


def build_cat_tokens(min_count: int = 5, n_price_bins: int = 10) -> None:
    meta = load_item_meta()
    per_item: list[list[str]] = []
    for r in meta:
        cats = r.get("categories") or []
        toks = ["cat:" + " > ".join(cats[: k + 1]) for k in range(len(cats))]
        if r.get("store"):
            toks.append("store:" + r["store"].strip().lower())
        if r.get("main_category"):
            toks.append("main:" + r["main_category"])
        per_item.append(toks)
    prices = np.array([r["price"] if isinstance(r.get("price"), (int, float)) else np.nan for r in meta])
    edges = np.nanquantile(prices, np.linspace(0, 1, n_price_bins + 1)[1:-1])
    for toks, p in zip(per_item, prices):
        toks.append("price:na" if np.isnan(p) else f"price:{int(np.searchsorted(edges, p))}")
    counts = Counter(t for toks in per_item for t in toks)
    vocab = {t: i + 1 for i, t in enumerate(sorted(t for t, c in counts.items() if c >= min_count))}
    T = max(len(toks) for toks in per_item)
    arr = np.zeros((len(meta), T), dtype=np.int64)
    for i, toks in enumerate(per_item):
        ids = [vocab[t] for t in toks if t in vocab]
        arr[i, : len(ids)] = ids
    np.save(ARTIFACTS / "item_cat_tokens.npy", arr)
    print("item_cat_tokens.npy", arr.shape, "vocab", len(vocab))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--what", choices=["text", "cats", "all"], default="all")
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--batch", type=int, default=128)
    a = p.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    if a.what in ("cats", "all"):
        build_cat_tokens()
    if a.what in ("text", "all"):
        build_text(a.model, a.batch)
