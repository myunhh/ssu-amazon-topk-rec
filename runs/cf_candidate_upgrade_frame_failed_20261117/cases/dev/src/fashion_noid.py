from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import fashion_attention as A
from src.context_cache import digest
from src.models.multi_interest import MultiInterestRec


def semantic_model(features: np.ndarray, interests: int = 1, use_id: bool = False):
    if interests == 1:
        model = ORIGINAL_FACTORY(features)
    else:
        model = MultiInterestRec(A.N_ITEMS, num_interests=interests, readout="tokens", tau=0.5, learn_tau=True,
                                 d=128, n_layers=2, n_heads=4, dropout=0.2, item_feat=torch.from_numpy(features),
                                 item_tokens=torch.from_numpy(np.load(A.CATEGORIES)), use_rating=True,
                                 pos="none", max_len=64, use_id=use_id)
    model.use_id = use_id
    model.item_emb.weight.requires_grad_(use_id)
    return model


ORIGINAL_FACTORY = A.model_from_features


def run(worlds: list[str], epochs: int, seed: int, device: torch.device, interests: int = 1, use_id: bool = False) -> None:
    variant = ("mi" + str(interests) + "_" if interests != 1 else "") + ("id" if use_id else "noid")
    root = A.ROOT / ("attention_" + variant)
    root.mkdir(parents=True, exist_ok=True)
    method = {"use_id": use_id, "id_parameter_frozen": not use_id, "interests": interests,
              "feature_sources": "BGE-large-rich and FashionSigLIP",
              "base_trainer_sha256": digest(Path(A.__file__)), "wrapper_sha256": digest(Path(__file__)),
              "multi_interest_sha256": digest(Path("src/models/multi_interest.py")),
              "motivation": "test semantic-only item representation or multiple interest-token readout",
              "scope": "same masked-set objective; s0-selected epoch reused for fixed-world fitting"}
    method_path = root / "method.json"
    if method_path.exists() and json.loads(method_path.read_text()) != method:
        raise ValueError("changed semantic-only Transformer method")
    method_path.write_text(json.dumps(method, indent=2))
    original_out, original_names = A.OUT, A.NAMES
    try:
        A.OUT = root
        A.model_from_features = lambda features: semantic_model(features, interests, use_id)
        A.NAMES = [f"semantic_{variant}_{part}" for part in ("z", "rank", "logit", "probability")]
        for world in worlds:
            model_dir = A.train(world, epochs, device, seed)
            path = A.features(model_dir, world, device, seed)
            saved = json.loads((path.parent / "manifest.json").read_text())
            if saved["sha256"] != digest(path) or saved["top100_sha256"] != digest(path.parent / "top100.npy"):
                raise ValueError("changed semantic-only feature artifacts")
            receipt = {"method_sha256": digest(method_path), "feature_manifest_sha256": digest(path.parent / "manifest.json"),
                       "checkpoint_sha256": digest(model_dir / "selected.pt"), "model_manifest_sha256": digest(model_dir / "manifest.json")}
            (path.parent / "semantic_method.json").write_text(json.dumps(receipt, indent=2))
    finally:
        A.OUT, A.NAMES, A.model_from_features = original_out, original_names, ORIGINAL_FACTORY


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--interests", choices=[1, 4], type=int, default=1)
    parser.add_argument("--use-id", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("positive epoch budget required")
    torch.set_num_threads(2)
    run(args.worlds, args.epochs, args.seed, torch.device(args.device), args.interests, args.use_id)
