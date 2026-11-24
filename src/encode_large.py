"""Encode item rich text (same text as src/encode_rich.py) with a larger sentence encoder -> artifacts/item_<name>.npy."""
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

from src.data import load_item_meta
from src.train import ARTIFACTS, pick_device

KEYS = ("Department", "Material", "Fabric Type", "Style", "Color", "Pattern", "Closure Type", "Sole Material", "Shaft Height",
        "Age Range (Description)", "Special Feature", "Shape", "Item model number")


def rich_text(r):
    cats = " > ".join(r.get("categories") or [])
    det = r.get("details") or {}
    dets = " ; ".join(f"{k}: {det[k]}" for k in KEYS if det.get(k))
    feats = " ; ".join(r.get("features") or [])
    desc = " ".join(r.get("description") or [])[:800]
    parts = [r.get("title") or "", cats, f"store: {r.get('store') or ''}", dets, feats, desc]
    return " | ".join(p for p in parts if p)


if __name__ == "__main__":
    model, name = sys.argv[1], sys.argv[2]
    meta = load_item_meta()
    enc = SentenceTransformer(model, device=pick_device().type)
    enc.max_seq_length = 512
    texts = [rich_text(r) for r in meta]
    order = np.argsort([len(t) for t in texts])  # length-sorted batches are much faster
    emb = enc.encode([texts[i] for i in order], batch_size=16, show_progress_bar=False, normalize_embeddings=True)
    out = np.empty_like(emb)
    out[order] = emb
    np.save(ARTIFACTS / f"item_{name}.npy", out.astype(np.float32))
    print(f"item_{name}.npy", out.shape, flush=True)
