from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import open_clip
import torch
from huggingface_hub import HfApi, snapshot_download
from open_clip.tokenizer import HFTokenizer

from src.context_cache import digest
from src.data import N_ITEMS, data_dir, load_item_meta
from src.fashion_encoder import REPOSITORY, REVISION
from src.fashion_features import ROOT

TOKENIZER_REPO = "timm/ViT-B-16-SigLIP"
OUT = ROOT / "text"


def item_text(row: dict) -> str:
    parts = [row.get("title") or "", " > ".join(row.get("categories") or []), row.get("store") or ""]
    return " ; ".join(str(part).strip() for part in parts if part) or "clothing accessory"


def tokenizer_snapshot() -> Path:
    directory = OUT / "tokenizer"
    receipt = OUT / "tokenizer_download.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["repository"] != TOKENIZER_REPO:
            raise ValueError("changed tokenizer repository")
        for path, checksum in saved["files"].items():
            if digest(Path(path)) != checksum:
                raise ValueError("changed tokenizer file")
        return directory
    revision = HfApi().model_info(TOKENIZER_REPO).sha
    snapshot_download(TOKENIZER_REPO, revision=revision, local_dir=directory,
                      allow_patterns=["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "spiece.model"])
    paths = [path for path in directory.iterdir() if path.is_file()]
    if not (directory / "tokenizer_config.json").exists() or not paths:
        raise ValueError("missing tokenizer artifacts")
    receipt.write_text(json.dumps({"repository": TOKENIZER_REPO, "revision": revision,
                                   "files": {str(path): digest(path) for path in paths}}, indent=2))
    return directory


def encode(device: str, batch: int, limit: int | None) -> None:
    torch.set_num_threads(2)
    tokenizer_dir = tokenizer_snapshot()
    model_dir = ROOT / "model"
    paths = [model_dir / "open_clip_config.json", model_dir / "open_clip_model.safetensors"]
    for path in paths:
        receipt = model_dir / ".cache/huggingface/download" / (path.name + ".metadata")
        if receipt.read_text().splitlines()[0] != REVISION:
            raise ValueError("changed pretrained model revision")
    rows = load_item_meta()[:limit]
    texts = [item_text(row) for row in rows]
    identity = {"repository": REPOSITORY, "revision": REVISION, "device": device, "batch": batch,
                "items": len(texts), "context_length": 64, "clean": "canonicalize", "precision": "fp32",
                "text_recipe": "title; category path; store; 64-token truncation",
                "text_sha256": hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest(),
                "inputs": {str(path): digest(path) for path in [*paths, OUT / "tokenizer_download.json",
                           data_dir() / "item_meta.jsonl", Path(__file__), Path("src/data.py")]},
                "packages": {name: importlib.metadata.version(name) for name in
                             ("open_clip_torch", "torch", "transformers", "tokenizers")}}
    label = f"smoke{len(texts)}_{device}" if limit is not None else "item_fashion_text"
    target, manifest = OUT / f"{label}.npy", OUT / f"{label}.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["sha256"] != digest(target):
            raise ValueError("changed text embeddings")
        return
    tokenizer = HFTokenizer(str(tokenizer_dir.resolve()), context_length=64, clean="canonicalize", local_files_only=True)
    tokens = tokenizer(texts)
    if tokens.shape != (len(texts), 64) or tokens.min() < 0 or tokens.max() >= 32000:
        raise ValueError("invalid SigLIP text tokens")
    started = time.monotonic()
    model, _, _ = open_clip.create_model_and_transforms(
        f"local-dir:{model_dir.resolve()}", device="cpu", precision="fp32", pretrained_text=False)
    text_encoder = model.text.eval().requires_grad_(False).to(device)
    del model
    gc.collect()
    result = np.empty((len(texts), 768), np.float32)
    with torch.inference_mode():
        for start in range(0, len(texts), batch):
            stop = min(start + batch, len(texts))
            output = torch.nn.functional.normalize(text_encoder(tokens[start:stop].to(device)).float(), dim=1)
            result[start:stop] = output.cpu().numpy()
            if start == 0 or stop % (batch * 50) == 0 or stop == len(texts):
                print(json.dumps({"text_encoded": stop, "total": len(texts),
                                  "seconds": round(time.monotonic() - started)}), flush=True)
    if not np.isfinite(result).all() or not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-5):
        raise ValueError("invalid normalized text embeddings")
    if limit is None and len(result) != N_ITEMS:
        raise ValueError("incomplete catalog")
    if any(digest(Path(path)) != checksum for path, checksum in identity["inputs"].items()):
        raise ValueError("text encoder inputs changed")
    partial = target.with_suffix(".partial.npy")
    np.save(partial, result)
    partial.replace(target)
    manifest.write_text(json.dumps({"identity": identity, "sha256": digest(target),
                                   "seconds": time.monotonic() - started}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    if args.download_only:
        tokenizer_snapshot()
    else:
        encode(args.device, args.batch, args.limit)
