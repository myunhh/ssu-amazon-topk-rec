from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

from src.data import N_ITEMS, data_dir
from src.fashion_images import OUT, digest

REPOSITORY = "Marqo/marqo-fashionSigLIP"
REVISION = "c56244cc94f92419e8369fa71efdaf403b124ce8"


def encode(device: str, batch: int, limit: int | None) -> None:
    torch.set_num_threads(2)
    model_dir = OUT / "model"
    if not (model_dir / "open_clip_model.safetensors").exists():
        raise ValueError("download the pinned model snapshot first")
    image_manifest = OUT / "images_manifest.json"
    if image_manifest.exists():
        image_record = json.loads(image_manifest.read_text())
        if image_record["identity"]["metadata"] != digest(data_dir() / "item_meta.jsonl"):
            raise ValueError("provided catalog changed")
        records = image_record["items"]
    elif limit is not None:
        records = [json.loads((OUT / "images" / f"{item}.json").read_text()) for item in range(limit)]
    else:
        raise ValueError("full image download manifest required")
    n_items = limit or N_ITEMS
    records = records[:n_items]
    if [record["item"] for record in records] != list(range(n_items)):
        raise ValueError("image item order mismatch")
    model_paths = [model_dir / "open_clip_model.safetensors", model_dir / "open_clip_config.json"]
    receipts = [model_dir / ".cache/huggingface/download" / f"{path.name}.metadata" for path in model_paths]
    if any(path.read_text().splitlines()[0] != REVISION for path in receipts):
        raise ValueError("download receipt does not match the pinned model revision")
    identity = {"repository": REPOSITORY, "revision": REVISION, "device": device, "batch": batch,
                "items": n_items, "precision": "fp32", "output": "L2-normalized visual embedding; zeros for missing images",
                "model_files": {str(path): digest(path) for path in model_paths},
                "download_receipts": {str(path): digest(path) for path in receipts},
                "metadata_sha256": digest(data_dir() / "item_meta.jsonl"),
                "image_records_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
                "sources": {str(path): digest(path) for path in (Path(__file__), Path("src/fashion_images.py"))},
                "packages": {name: importlib.metadata.version(name) for name in
                             ("torch", "torchvision", "open_clip_torch", "timm", "Pillow", "numpy", "safetensors")}}
    label = f"smoke{n_items}_{device}" if limit is not None else "item_fashion_siglip"
    target, manifest = OUT / f"{label}.npy", OUT / f"{label}.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["identity"] != identity or previous["sha256"] != digest(target):
            raise ValueError("changed image embedding identity")
        return
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    started = time.monotonic()
    model, _, preprocess = open_clip.create_model_and_transforms(
        f"local-dir:{model_dir.resolve()}", device="cpu", precision="fp32", pretrained_text=False)
    visual = model.visual.eval().requires_grad_(False).to(device)
    del model
    gc.collect()

    def load(record):
        if record["status"] != "ok":
            return None
        content = (OUT / "images" / f"{record['item']}.image").read_bytes()
        if hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise ValueError("downloaded image changed")
        with Image.open(io.BytesIO(content)) as image:
            return preprocess(image.convert("RGB"))

    result = np.zeros((n_items, 768), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=4) as pool, torch.inference_mode():
        for start in range(0, n_items, batch):
            stop = min(start + batch, n_items)
            loaded = list(pool.map(load, records[start:stop]))
            good = [offset for offset, value in enumerate(loaded) if value is not None]
            if good:
                pixels = torch.stack([loaded[offset] for offset in good]).to(device)
                encoded = visual(pixels).float()
                encoded = torch.nn.functional.normalize(encoded, dim=1)
                values = encoded.cpu().numpy()
                if values.shape != (len(good), 768) or not np.isfinite(values).all():
                    raise ValueError("invalid visual encoder output")
                result[start + np.array(good)] = values
            if start == 0 or stop % (batch * 50) == 0 or stop == n_items:
                print(json.dumps({"encoded": stop, "total": n_items, "device": device,
                                  "seconds": round(time.monotonic() - started)}), flush=True)
    available = np.array([record["status"] == "ok" for record in records])
    if not np.allclose(np.linalg.norm(result[available], axis=1), 1, atol=1e-5) or np.any(result[~available]):
        raise ValueError("embedding normalization or missing mask mismatch")
    if any(digest(Path(path)) != sha for path, sha in identity["model_files"].items()):
        raise ValueError("model weights changed while encoding")
    partial = target.with_suffix(".partial.npy")
    np.save(partial, result)
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "sha256": digest(target),
                                   "missing_items": np.flatnonzero(~available).tolist(),
                                   "seconds": time.monotonic() - started}, indent=2))
    print(json.dumps({"image_embeddings_complete": str(target), "missing": int((~available).sum())}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    encode(args.device, args.batch, args.limit)
