"""Frozen text-encoder item embeddings for ladder rung E2 -> artifacts/gpu/item_text_<name>.npy (+ .json receipt).

The helpers below (device, output paths, batching, validation, atomic receipt) are shared with src/gpu/encode_image.py.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.data import N_ITEMS, load_item_meta
from src.encode_large import rich_text
from src.gpu.worlds import digest
from src.train import pick_device

OUT = Path("artifacts/gpu")
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
Computed = tuple[np.ndarray, list[int], dict]


def resolve_device(name: str | None) -> str:
    device = name or pick_device().type
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    return device


def select_items(total: int, limit: int | None) -> int:
    if limit is not None and not 0 < limit <= total:
        raise ValueError(f"--limit must be within 1..{total}")
    return total if limit is None else limit


def output_path(kind: str, name: str, limit: int | None) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError("--name must match [A-Za-z0-9_]+")
    return OUT / f"item_{kind}_{name}{'' if limit is None else f'_limit{limit}'}.npy"


def package_versions(*names: str) -> dict[str, str]:
    return {name: importlib.metadata.version(name) for name in names}


def reporter(total: int, batch: int, device: str, started: float) -> Callable[[int], None]:
    def report(done: int) -> None:
        if done <= batch or done % (batch * 50) == 0 or done == total:
            print(json.dumps({"encoded": done, "total": total, "device": device,
                              "seconds": round(time.monotonic() - started)}), flush=True)
    return report


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or not (norms > 0).all():
        raise ValueError("embeddings must be finite with non-zero rows")
    return values / norms


def encode_sorted(texts: Sequence[str], batch: int, encode_batch: Callable[[list[str]], np.ndarray],
                  report: Callable[[int], None]) -> np.ndarray:
    """Encode length-sorted batches (much faster for padded transformers) and restore the original row order."""
    order = np.argsort([len(text) for text in texts], kind="stable")
    result = None
    for start in range(0, len(texts), batch):
        index = order[start:start + batch]
        values = np.asarray(encode_batch([texts[i] for i in index]), dtype=np.float32)
        if values.ndim != 2 or len(values) != len(index):
            raise ValueError("encoder returned an unexpected shape")
        if result is None:
            result = np.empty((len(texts), values.shape[1]), dtype=np.float32)
        result[index] = values
        report(start + len(index))
    if result is None:
        raise ValueError("no items to encode")
    return result


def validate(result: np.ndarray, missing: list[int]) -> None:
    available = np.ones(len(result), dtype=bool)
    available[missing] = False
    if result.ndim != 2 or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError("embeddings must be a finite float32 matrix")
    if not np.allclose(np.linalg.norm(result[available], axis=1), 1, atol=1e-4) or np.any(result[~available]):
        raise ValueError("embedding normalization or missing mask mismatch")


def cached(target: Path, identity: dict) -> bool:
    receipt = target.with_suffix(".json")
    if not receipt.exists():
        return False
    previous = json.loads(receipt.read_text())
    if previous["identity"] != identity or previous["sha256"] != digest(target):
        raise ValueError(f"changed embedding identity for {target}")
    return True


def produce(target: Path, identity: dict, compute: Callable[[], Computed]) -> bool:
    """Run `compute` unless an identical receipt exists; write npy then receipt atomically. Returns whether it computed."""
    if cached(target, identity):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result, missing, extra = compute()
    validate(result, missing)
    partial = target.with_name(target.name + ".partial")
    with partial.open("wb") as handle:
        np.save(handle, result)
    receipt = {"identity": identity, "sha256": digest(partial), **extra, "missing_items": missing,
               "seconds": round(time.monotonic() - started, 1)}
    partial.replace(target)
    receipt_path = target.with_suffix(".json")
    receipt_partial = receipt_path.with_name(receipt_path.name + ".partial")
    receipt_partial.write_text(json.dumps(receipt, indent=2))
    receipt_partial.replace(receipt_path)
    return True


def encode(model: str, revision: str, name: str, dim: int | None, batch: int, max_tokens: int, dtype: str,
           device: str | None, limit: int | None) -> None:
    device = resolve_device(device)
    meta = load_item_meta()
    if len(meta) != N_ITEMS:
        raise ValueError("catalog item count mismatch")
    n_items = select_items(N_ITEMS, limit)
    texts = [rich_text(row) for row in meta[:n_items]]
    target = output_path("text", name, limit)
    identity = {"model": model, "revision": revision, "dim": dim, "max_tokens": max_tokens, "dtype": dtype,
                "items": n_items, "text_recipe": "src.encode_large.rich_text",
                "text_sha256": hashlib.sha256("\n".join(texts).encode()).hexdigest(),
                "source_sha256": digest(Path(__file__))}
    started = time.monotonic()

    def compute() -> Computed:
        encoder = SentenceTransformer(model, revision=revision, device=device, truncate_dim=dim,
                                      model_kwargs={"dtype": DTYPES[dtype]})
        encoder.max_seq_length = max_tokens
        width = encoder.get_embedding_dimension()
        if dim is not None and width != dim:
            raise ValueError(f"--dim {dim} exceeds the model dimension {width}")
        # item texts are the document side: no query prompt or instruction
        values = encode_sorted(texts, batch, lambda chunk: encoder.encode_document(
            chunk, batch_size=len(chunk), show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True),
            reporter(n_items, batch, device, started))
        result = normalize(values)  # re-normalise in float32 after fp16 compute / MRL truncation
        extra = {"model": model, "revision": revision, "dim": int(result.shape[1]), "device": device,
                 "packages": package_versions("torch", "transformers", "sentence-transformers")}
        return result, [], extra

    done = produce(target, identity, compute)
    print(json.dumps({"text_embeddings_complete" if done else "text_embeddings_cached": str(target)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True, help="pinned commit hash; floating revisions are not allowed")
    parser.add_argument("--name", required=True)
    parser.add_argument("--dim", type=int, default=None, help="Matryoshka truncation dimension (default: full width)")
    parser.add_argument("--batch", type=int, default=8, help="batch size; on CUDA out-of-memory, rerun with a smaller --batch or --max-tokens")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default=None)
    parser.add_argument("--limit", type=int, default=None, help="encode only the first N items (smoke run; output name gets _limitN)")
    args = parser.parse_args()
    encode(args.model, args.revision, args.name, args.dim, args.batch, args.max_tokens, args.dtype, args.device, args.limit)
