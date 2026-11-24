import numpy as np
from sentence_transformers import SentenceTransformer
from src.data import load_item_meta
from src.train import ARTIFACTS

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

meta = load_item_meta()
enc = SentenceTransformer("BAAI/bge-base-en-v1.5", device="mps")
enc.max_seq_length = 512
emb = enc.encode([rich_text(r) for r in meta], batch_size=32, show_progress_bar=False, normalize_embeddings=True)
np.save(ARTIFACTS / "item_bge_rich.npy", emb.astype(np.float32))
print("item_bge_rich.npy", emb.shape, flush=True)
