"""Token cache for ladder rung E3: the FashionSigLIP visual tower split into a frozen trunk and a trainable head.

`trunk` runs patch embedding and all but the last TRAINABLE_BLOCKS transformer blocks; its float16 output
(`[N_ITEMS, T, C]`, exact zeros for items without an `ok` image) is cached once. `Head` holds deep copies of the remaining
blocks, the final norm and the attention pooling, so `head.parameters()` is exactly the fine-tuned set. The cache build
proves the split: normalised head outputs over cached tokens must reproduce the shipped item_fashion_siglip.npy rows.
"""
from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import importlib.metadata
import io
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.data import N_ITEMS
from src.gpu import inputs
from src.gpu.factors import ROOT, atomic_write, partial
from src.gpu.worlds import digest
from src.train import pick_device

REPOSITORY = "Marqo/marqo-fashionSigLIP"
REVISION = "c56244cc94f92419e8369fa71efdaf403b124ce8"
TRAINABLE_BLOCKS = 2
CACHE = ROOT / "_cache"
MODEL_FILES = [inputs.MODEL / "open_clip_model.safetensors", inputs.MODEL / "open_clip_config.json"]
PACKAGES = ("torch", "torchvision", "open_clip_torch", "timm", "Pillow", "numpy", "safetensors")
MIN_COSINE = 0.999


class Head(nn.Module):
    """Trainable tail of the visual tower; maps cached tokens to the (not normalised) image embedding."""

    def __init__(self, tower: nn.Module) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(copy.deepcopy(list(tower.blocks)[-TRAINABLE_BLOCKS:]))
        self.norm = copy.deepcopy(tower.norm)
        self.attn_pool = copy.deepcopy(tower.attn_pool)
        self.requires_grad_(True)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            tokens = block(tokens)
        return self.attn_pool(self.norm(tokens))


def split(visual: nn.Module) -> tuple[Callable[[torch.Tensor], torch.Tensor], Head]:
    """(frozen trunk callable pixels -> tokens, trainable Head tokens -> embedding) of an open_clip timm visual tower."""
    tower = visual.trunk
    plain = tower.num_prefix_tokens == 0 and tower.attn_pool is not None and len(tower.blocks) > TRAINABLE_BLOCKS
    if not plain or not all(isinstance(m, nn.Identity) for m in (tower.fc_norm, tower.head)) or len(visual.head):
        raise ValueError("unexpected visual tower layout: expected prefix-free tokens, attention pooling and no projection")
    return functools.partial(trunk, visual), Head(tower)


@torch.no_grad()
def trunk(visual: nn.Module, pixels: torch.Tensor) -> torch.Tensor:
    """Tokens entering the first trainable block."""
    tower = visual.trunk
    tokens = tower.norm_pre(tower.patch_drop(tower._pos_embed(tower.patch_embed(pixels))))
    return tower.blocks[:-TRAINABLE_BLOCKS](tokens)


def head(module: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Image embedding of cached tokens (not L2-normalised)."""
    return module(tokens)


def load_model() -> tuple[nn.Module, Callable]:
    """Pinned snapshot exactly as src/fashion_encoder.py loads it: (visual tower in eval mode on CPU, preprocess)."""
    import open_clip  # vendored on the Mac (PYTHONPATH), pip-installed on the GPU box; the pure split helpers do not need it

    receipts = [inputs.MODEL / ".cache/huggingface/download" / f"{path.name}.metadata" for path in MODEL_FILES]
    if any(path.read_text().splitlines()[0] != REVISION for path in receipts):
        raise ValueError("download receipt does not match the pinned model revision")
    model, _, preprocess = open_clip.create_model_and_transforms(
        f"local-dir:{inputs.MODEL.resolve()}", device="cpu", precision="fp32", pretrained_text=False)
    return model.visual.eval().requires_grad_(False), preprocess


def manifest_records(limit: int | None) -> list[dict]:
    records = json.loads(inputs.IMAGES_MANIFEST.read_text())["items"][:limit or N_ITEMS]
    if [record["item"] for record in records] != list(range(limit or N_ITEMS)):
        raise ValueError("image item order mismatch")
    return records


def load_pixels(record: dict, preprocess: Callable) -> torch.Tensor | None:
    """Preprocessed pixels of an `ok` record after checking the image bytes against the manifest; None otherwise."""
    if record["status"] != "ok":
        return None
    content = (inputs.FASHION / "images" / f"{record['item']}.image").read_bytes()
    if hashlib.sha256(content).hexdigest() != record["sha256"]:
        raise ValueError("downloaded image changed")
    with Image.open(io.BytesIO(content)) as image:
        return preprocess(image.convert("RGB"))


@torch.no_grad()
def verify_cache(tokens: np.ndarray, module: nn.Module, device: torch.device, count: int = 256) -> float:
    """Minimum cosine between normalised head(cached tokens) and the shipped embeddings over an even sample of available items."""
    reference = np.load(inputs.IMAGE, mmap_mode="r")[:len(tokens)]
    present = np.linalg.norm(reference, axis=1) > 0
    missing = np.flatnonzero(~present)
    if len(missing) and np.asarray(tokens[missing]).any():
        raise ValueError("cached tokens of items without an image must be exact zeros")
    available = np.flatnonzero(present)
    sample = available if len(available) <= count else available[np.linspace(0, len(available) - 1, count).astype(np.int64)]
    module.eval()
    lowest = 1.0
    for start in range(0, len(sample), 64):
        rows = sample[start:start + 64]
        encoded = torch.nn.functional.normalize(head(module, torch.from_numpy(np.asarray(tokens[rows])).to(device).float()), dim=1)
        shipped = torch.from_numpy(np.ascontiguousarray(reference[rows])).to(device)
        lowest = min(lowest, float((encoded * shipped).sum(1).min()))
    if not lowest > MIN_COSINE:
        raise ValueError(f"token cache does not reproduce the shipped embeddings (min cosine {lowest:.6f})")
    return lowest


def cache_paths(limit: int | None) -> tuple[Path, Path]:
    label = "fashion_tokens" if limit is None else f"fashion_tokens_limit{limit}"
    return CACHE / f"{label}.npy", CACHE / f"{label}.json"


def cached() -> tuple[Path, dict]:
    """The full cache and its receipt, after checking shape and sha256."""
    target, receipt_path = cache_paths(None)
    if not target.exists() or not receipt_path.exists():
        raise ValueError(f"full token cache missing; run python -m src.gpu.token_cache ({target})")
    receipt = json.loads(receipt_path.read_text())
    if receipt["shape"][0] != N_ITEMS or digest(target) != receipt["sha256"]:
        raise ValueError(f"{target} does not match its receipt")
    return target, receipt


def build(device: str, batch: int, limit: int | None) -> None:
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    records = manifest_records(limit)
    target, receipt_path = cache_paths(limit)
    started = time.monotonic()
    visual, preprocess = load_model()
    identity = {"repository": REPOSITORY, "revision": REVISION, "items": len(records), "precision": "fp32 trunk, float16 cache",
                "split_block": len(visual.trunk.blocks) - TRAINABLE_BLOCKS, "trainable_blocks": TRAINABLE_BLOCKS,
                "model_files": {str(path): digest(path) for path in MODEL_FILES},
                "image_manifest_sha256": digest(inputs.IMAGES_MANIFEST),
                "image_records_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
                "packages": {name: importlib.metadata.version(name) for name in PACKAGES}}
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        if previous["identity"] != identity or previous["sha256"] != digest(target):
            raise ValueError("changed token cache identity")
        print(json.dumps({"token_cache_cached": str(target)}), flush=True)
        return
    visual = visual.to(device)
    frozen, module = split(visual)
    shape = (len(records), visual.trunk.patch_embed.num_patches, visual.trunk.embed_dim)
    CACHE.mkdir(parents=True, exist_ok=True)
    temporary = partial(target)
    cache = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=shape)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(records), batch):
            loaded = list(pool.map(functools.partial(load_pixels, preprocess=preprocess), records[start:start + batch]))
            good = [offset for offset, value in enumerate(loaded) if value is not None]
            if good:
                pixels = torch.stack([loaded[offset] for offset in good]).to(device)
                values = frozen(pixels).to(torch.float16).cpu().numpy()
                if values.shape[1:] != shape[1:] or not np.isfinite(values).all():
                    raise ValueError("invalid trunk output (shape or float16 range)")
                cache[start + np.array(good)] = values
            stop = min(start + batch, len(records))
            if start == 0 or stop % (batch * 50) == 0 or stop == len(records):
                print(json.dumps({"tokens": stop, "total": len(records), "device": device,
                                  "seconds": round(time.monotonic() - started)}), flush=True)
    cache.flush()
    del cache
    if {str(path): digest(path) for path in MODEL_FILES} != identity["model_files"]:
        raise ValueError("model weights changed while caching")
    cosine = verify_cache(np.load(temporary, mmap_mode="r"), module, torch.device(device))
    temporary.replace(target)
    missing = [record["item"] for record in records if record["status"] != "ok"]
    atomic_write(receipt_path, json.dumps({"identity": identity, "sha256": digest(target), "shape": list(shape), "dtype": "float16",
                                           "split_block": identity["split_block"], "missing_items": missing,
                                           "parity_min_cosine": cosine, "source_sha256": digest(Path(__file__)), "seconds": round(time.monotonic() - started)}, indent=2))
    print(json.dumps({"token_cache_complete": str(target), "shape": list(shape), "missing": len(missing), "min_cosine": cosine}),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch < 1 or (args.limit is not None and not 0 < args.limit <= N_ITEMS):
        raise ValueError("positive --batch and --limit within the catalog required")
    build(args.device or pick_device().type, args.batch, args.limit)
