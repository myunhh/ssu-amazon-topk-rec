from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

from src import features
from src.context_cache import digest
from src.data import N_ITEMS, data_dir, load_item_meta, load_train
from src.fashion_encoder import REPOSITORY, REVISION
from src.fashion_images import OUT
from src.gpu import worlds
from src.train import ARTIFACTS

ENCODERS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "bge": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"),
    "large": ("BAAI/bge-large-en-v1.5", "d4aa6901d3a41ba39fb536a557fa166f842b0e09"),
    "clip": ("sentence-transformers/clip-ViT-B-32", "327ab6726d33c0e22f920c83f2ff9e4bd38ca37f"),
}


def identity(name: str, source: Path, recipe: str) -> dict:
    return {"encoder": ENCODERS.get(name), "input_sha256": digest(source), "recipe": recipe,
            "device": "cuda", "packages": {package: importlib.metadata.version(package) for package in
                                             ("numpy", "torch", "sentence-transformers", "transformers")}}


def receipt(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".prepare.json")


def ready(path: Path, spec: dict) -> bool:
    record = receipt(path)
    if not path.exists() and not record.exists():
        return False
    if not path.is_file() or not record.is_file():
        raise ValueError(f"Incomplete or untracked input: {path}; preserve it and resolve its provenance before proceeding")
    saved = json.loads(record.read_text())
    if saved["identity"] != json.loads(json.dumps(spec)) or saved["sha256"] != digest(path):
        raise ValueError(f"Input identity or bytes changed: {path}")
    print(json.dumps({"prepared": str(path), "cached": True}), flush=True)
    return True


def record(path: Path, spec: dict, **details) -> None:
    payload = {"identity": spec, "sha256": digest(path), "bytes": path.stat().st_size,
               "producer_sha256": digest(Path(__file__)), **details}
    target = receipt(path)
    temporary = target.with_suffix(".partial.json")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(target)
    print(json.dumps({"prepared": str(path), "bytes": payload["bytes"], **details}), flush=True)


def save_matrix(path: Path, values: np.ndarray, spec: dict) -> None:
    if values.ndim != 2 or len(values) != N_ITEMS or not np.isfinite(values).all():
        raise ValueError(f"Invalid catalog features: {path}, {values.shape}")
    temporary = path.with_suffix(".partial.npy")
    np.save(temporary, values.astype(np.float32, copy=False))
    temporary.replace(path)
    record(path, spec, shape=list(values.shape))


def encoder(name: str) -> SentenceTransformer:
    model, revision = ENCODERS[name]
    return SentenceTransformer(model, revision=revision, device="cuda", trust_remote_code=False)


def release() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def download_data() -> None:
    import kagglehub

    required = ("train.csv", "test.csv", "item_meta.jsonl", "train_reviews.jsonl")
    if not all((data_dir() / name).is_file() for name in required):
        downloaded = Path(kagglehub.competition_download("ssu-data-science-amazon-top-k-recommendation"))
        if downloaded.resolve() != data_dir().resolve():
            raise ValueError(f"Competition downloaded to {downloaded}, but REC_DATA_DIR selects {data_dir()}")
    for world in worlds.WORLDS:
        print(json.dumps({"world": world, **worlds.verify(world)}), flush=True)
    subprocess.run([sys.executable, "-m", "src.gpu.ordering", "verify"], check=True)


def text_features() -> None:
    catalog = data_dir() / "item_meta.jsonl"
    categories = ARTIFACTS / "item_cat_tokens.npy"
    spec = identity("categories", catalog, "features.build_cat_tokens: min_count=5, price_bins=10")
    spec["source_sha256"] = digest(Path(features.__file__))
    if not ready(categories, spec):
        features.build_cat_tokens()
        values = np.load(categories)
        if values.ndim != 2 or len(values) != N_ITEMS or values.dtype.kind != "i" or np.any(values < 0):
            raise ValueError("Invalid category tokens")
        record(categories, spec, shape=list(values.shape))
    texts = [features.item_text(row) for row in load_item_meta()]
    for name, target in (("minilm", "item_text.npy"), ("bge", "item_bge.npy")):
        path = ARTIFACTS / target
        spec = identity(name, catalog, "features.item_text; model context length; batch128; L2 normalized float32")
        spec["source_sha256"] = digest(Path(features.__file__))
        if ready(path, spec):
            continue
        model = encoder(name)
        values = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True)
        save_matrix(path, values, spec)
        del model, values
        release()
    path = ARTIFACTS / "item_bge_large_rich.npy"
    spec = identity("large", catalog, "encode_large.rich_text; max_length512; length-sorted batch16; L2 float32")
    spec["source_sha256"] = digest(Path("src/encode_large.py"))
    if not ready(path, spec):
        from src.encode_large import rich_text

        model = encoder("large")
        model.max_seq_length = 512
        texts = [rich_text(row) for row in load_item_meta()]
        order = np.argsort([len(text) for text in texts])
        encoded = model.encode([texts[index] for index in order], batch_size=16,
                               normalize_embeddings=True, show_progress_bar=True)
        values = np.empty_like(encoded)
        values[order] = encoded
        save_matrix(path, values, spec)
        del model, encoded, values
        release()


def review_features() -> None:
    source = data_dir() / "train_reviews.jsonl"
    path = ARTIFACTS / "review_minilm.npz"
    spec = identity("minilm", source, "nonempty title/text joined by newline; max_length256; L2 normalized float16")
    spec["train_sha256"] = digest(data_dir() / "train.csv")
    if ready(path, spec):
        return
    with source.open() as stream:
        rows = [json.loads(line) for line in stream]
    users = np.array([row["user_id"] for row in rows], dtype=np.int32)
    items = np.array([row["item_id"] for row in rows], dtype=np.int32)
    train = load_train()
    expected = train.user_id.to_numpy(np.int64) * N_ITEMS + train.item_id.to_numpy(np.int64)
    found = users.astype(np.int64) * N_ITEMS + items
    if len(found) != len(expected) or len(np.unique(found)) != len(found) or not np.array_equal(np.sort(found), np.sort(expected)):
        raise ValueError("Review keys must match the supplied train interactions exactly once")
    texts = ["\n".join(str(row.get(key) or "").strip() for key in ("title", "text")
                        if str(row.get(key) or "").strip()) for row in rows]
    del rows
    model = encoder("minilm")
    model.max_seq_length = 256
    values = np.empty((len(texts), 384), np.float16)
    for start in range(0, len(texts), 4096):
        stop = min(start + 4096, len(texts))
        values[start:stop] = model.encode(texts[start:stop], batch_size=256, normalize_embeddings=True,
                                         show_progress_bar=False)
        print(json.dumps({"reviews_encoded": stop, "total": len(texts)}), flush=True)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite review embeddings")
    temporary = path.with_suffix(".partial.npz")
    np.savez(temporary, user=users, item=items, emb=values)
    temporary.replace(path)
    record(path, spec, shape=list(values.shape), reconstructed_preprocessing=True)
    del model, values, texts
    release()


def image_features() -> None:
    from huggingface_hub import snapshot_download

    from src.fashion_encoder import encode as encode_images
    from src.fashion_images import fetch
    from src.fashion_text import encode as encode_text

    manifest_path = OUT / "images_manifest.json"
    if not manifest_path.exists():
        fetch(12)
    manifest = json.loads(manifest_path.read_text())
    if manifest["identity"]["metadata"] != digest(data_dir() / "item_meta.jsonl"):
        raise ValueError("Image catalog identity changed")
    records = manifest["items"]
    if [row["item"] for row in records] != list(range(N_ITEMS)):
        raise ValueError("Image manifest must cover the complete ordered catalog")
    path = ARTIFACTS / "item_clip.npy"
    spec = identity("clip", manifest_path, "provided MAIN images; standard CLIP preprocess; normalized; missing=unrenormalized mean")
    if not ready(path, spec):
        available = [row for row in records if row["status"] == "ok"]
        if not available:
            raise ValueError("No supplied product images are available")
        model = encoder("clip")
        values = np.empty((N_ITEMS, 512), np.float32)
        for start in range(0, len(available), 64):
            selected = available[start:start + 64]
            images = []
            try:
                for row in selected:
                    image_path = OUT / "images" / f"{row['item']}.image"
                    if digest(image_path) != row["sha256"]:
                        raise ValueError(f"Changed image: {image_path}")
                    with Image.open(image_path) as image:
                        images.append(image.convert("RGB"))
                encoded = model.encode(images, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
                values[[row["item"] for row in selected]] = encoded
            finally:
                for image in images:
                    image.close()
            if start % 1024 == 0:
                print(json.dumps({"clip_encoded": min(start + 64, len(available)), "total": len(available)}), flush=True)
        present = np.array([row["status"] == "ok" for row in records])
        values[~present] = values[present].mean(axis=0)
        save_matrix(path, values, spec)
        del model, values
        release()
    snapshot_download(REPOSITORY, revision=REVISION, local_dir=OUT / "model",
                      allow_patterns=["open_clip_model.safetensors", "open_clip_config.json"])
    encode_images("cuda", 16, None)
    release()
    encode_text("cuda", 64, None)
    release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", choices=["data", "text", "reviews", "images", "all"], default="all")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for server input preparation")
    torch.set_num_threads(4)
    ARTIFACTS.mkdir(exist_ok=True)
    if args.stage in ("data", "all"):
        download_data()
    for name, action in (("text", text_features), ("reviews", review_features), ("images", image_features)):
        if args.stage in (name, "all"):
            action()


if __name__ == "__main__":
    main()
