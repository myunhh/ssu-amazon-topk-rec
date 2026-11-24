from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src import fashion_attention as A
from src import fashion_noid as F
from src.context_cache import digest


def run(worlds: list[str], epochs: int, seed: int, device: torch.device) -> None:
    root = A.ROOT / "attention_domain_mi4"
    root.mkdir(parents=True, exist_ok=True)
    text = A.ROOT / "text/item_fashion_text.npy"
    text_receipt = json.loads(text.with_suffix(".json").read_text())
    if text_receipt["sha256"] != digest(text) or text_receipt["identity"]["items"] != A.N_ITEMS:
        raise ValueError("changed or incomplete Fashion text embeddings")
    method = {"interests": 4, "use_id": True, "feature_sources": "FashionSigLIP text and image",
              "text_receipt_sha256": digest(text.with_suffix(".json")),
              "sources": {str(path): digest(path) for path in
                          (Path(__file__), Path(A.__file__), Path(F.__file__), Path("src/models/multi_interest.py"))},
              "scope": "same masked-set objective; selected s0 epoch fixed for remaining worlds"}
    method_path = root / "method.json"
    if method_path.exists() and json.loads(method_path.read_text()) != method:
        raise ValueError("changed domain-attention method")
    method_path.write_text(json.dumps(method, indent=2))
    original = A.OUT, A.TEXT, A.NAMES, A.model_from_features
    try:
        A.OUT, A.TEXT = root, text
        A.NAMES = ["domain_mi4_" + part for part in ("z", "rank", "logit", "probability")]
        A.model_from_features = lambda features: F.semantic_model(features, 4, True)
        for world in worlds:
            directory = A.train(world, epochs, device, seed)
            path = A.features(directory, world, device, seed)
            feature_manifest = path.parent / "manifest.json"
            saved = json.loads(feature_manifest.read_text())
            if saved["sha256"] != digest(path) or saved["top100_sha256"] != digest(path.parent / "top100.npy"):
                raise ValueError("changed domain-attention predictions")
            (path.parent / "domain_method.json").write_text(json.dumps({
                "method_sha256": digest(method_path), "feature_manifest_sha256": digest(feature_manifest),
                "checkpoint_sha256": digest(directory / "selected.pt"),
                "model_manifest_sha256": digest(directory / "manifest.json")}, indent=2))
    finally:
        A.OUT, A.TEXT, A.NAMES, A.model_from_features = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("positive epoch budget required")
    torch.set_num_threads(2)
    run(args.worlds, args.epochs, args.seed, torch.device(args.device))
