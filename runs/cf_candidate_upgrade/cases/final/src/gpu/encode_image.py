"""Frozen image-encoder item embeddings for ladder rung E2 -> artifacts/gpu/item_image_<name>.npy (+ .json receipt).

Reads the same pinned catalog images as src/fashion_encoder.py (manifest + per-image sha256) but encodes them with a
transformers checkpoint instead of open_clip. Items without an `ok` image keep exact-zero rows and are listed in the receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from src.data import N_ITEMS, data_dir
from src.fashion_images import OUT as IMAGES
from src.gpu.encode_text import (
    DTYPES,
    Computed,
    normalize,
    output_path,
    package_versions,
    produce,
    reporter,
    resolve_device,
    select_items,
)
from src.gpu.worlds import digest


def pooled(output: object) -> torch.Tensor:
    """transformers >= 5 returns a ModelOutput from get_image_features, earlier versions the embedding tensor."""
    value = output if isinstance(output, torch.Tensor) else output.pooler_output
    if value is None or value.ndim != 2:
        raise ValueError("image encoder returned no pooled embedding")
    return value


def embed_records(records: Sequence[dict], load: Callable[[dict], object | None],
                  embed: Callable[[list], np.ndarray], batch: int, report: Callable[[int], None]) -> np.ndarray:
    """Unit-norm rows for records whose `load` is not None; every other row stays exact zeros."""
    result = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(records), batch):
            loaded = list(pool.map(load, records[start:start + batch]))
            good = np.array([offset for offset, value in enumerate(loaded) if value is not None], dtype=np.int64)
            if len(good):
                values = normalize(embed([loaded[offset] for offset in good]))
                if len(values) != len(good):
                    raise ValueError("image encoder returned an unexpected shape")
                if result is None:
                    result = np.zeros((len(records), values.shape[1]), dtype=np.float32)
                result[start + good] = values
            report(start + len(loaded))
    if result is None:
        raise ValueError("no encodable images")
    return result


def encode(model: str, revision: str, name: str, batch: int, dtype: str, device: str | None, limit: int | None) -> None:
    device = resolve_device(device)
    manifest = json.loads((IMAGES / "images_manifest.json").read_text())
    metadata_sha256 = digest(data_dir() / "item_meta.jsonl")
    if manifest["identity"]["metadata"] != metadata_sha256:
        raise ValueError("provided catalog changed")
    n_items = select_items(N_ITEMS, limit)
    records = manifest["items"][:n_items]
    if [record["item"] for record in records] != list(range(n_items)):
        raise ValueError("image item order mismatch")
    target = output_path("image", name, limit)
    identity = {"model": model, "revision": revision, "dtype": dtype, "items": n_items, "metadata_sha256": metadata_sha256,
                "image_records_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
                "source_sha256": digest(Path(__file__))}
    started = time.monotonic()

    def compute() -> Computed:
        processor = AutoImageProcessor.from_pretrained(model, revision=revision)
        encoder = AutoModel.from_pretrained(model, revision=revision, dtype=DTYPES[dtype]).to(device).eval()
        encoder.requires_grad_(False)

        def load(record: dict) -> dict | None:
            if record["status"] != "ok":
                return None
            content = (IMAGES / "images" / f"{record['item']}.image").read_bytes()
            if hashlib.sha256(content).hexdigest() != record["sha256"]:
                raise ValueError("downloaded image changed")
            with Image.open(io.BytesIO(content)) as image:
                return dict(processor(images=image.convert("RGB"), return_tensors="pt"))

        def embed(items: list[dict]) -> np.ndarray:
            inputs = {key: torch.cat([item[key] for item in items]) for key in items[0]}
            inputs = {key: value.to(device, dtype=DTYPES[dtype] if value.is_floating_point() else None)
                      for key, value in inputs.items()}
            with torch.inference_mode():
                return pooled(encoder.get_image_features(**inputs)).float().cpu().numpy()

        result = embed_records(records, load, embed, batch, reporter(n_items, batch, device, started))
        missing = [record["item"] for record in records if record["status"] != "ok"]
        extra = {"model": model, "revision": revision, "dim": int(result.shape[1]), "device": device,
                 "packages": package_versions("torch", "transformers", "Pillow")}
        return result, missing, extra

    done = produce(target, identity, compute)
    print(json.dumps({"image_embeddings_complete" if done else "image_embeddings_cached": str(target)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True, help="pinned commit hash; floating revisions are not allowed")
    parser.add_argument("--name", required=True)
    parser.add_argument("--batch", type=int, default=64, help="batch size; on CUDA out-of-memory, rerun with a smaller --batch")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default=None)
    parser.add_argument("--limit", type=int, default=None, help="encode only the first N items (smoke run; output name gets _limitN)")
    args = parser.parse_args()
    encode(args.model, args.revision, args.name, args.batch, args.dtype, args.device, args.limit)
