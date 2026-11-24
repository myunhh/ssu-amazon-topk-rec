from __future__ import annotations

import argparse
import json
from pathlib import Path

from src import fashion_gram as G
from src.context_cache import digest


def run(worlds: list[str], image_weight: float, fashion_text: bool) -> None:
    if image_weight <= 0:
        raise ValueError("positive image weight required")
    tag = "w" + format(image_weight, "g").replace(".", "p") + ("_fashiontext" if fashion_text else "")
    original_out, original_names, original_weight, original_text = G.OUT, G.NAMES, G.IMAGE_WEIGHT, G.TEXT
    directory = G.ROOT / ("gram_" + tag)
    directory.mkdir(parents=True, exist_ok=True)
    text = G.ROOT / "text/item_fashion_text.npy" if fashion_text else G.TEXT
    if fashion_text:
        saved = json.loads(text.with_suffix(".json").read_text())
        if saved["sha256"] != digest(text):
            raise ValueError("changed FashionSigLIP text embeddings")
    method = {"image_weight": image_weight, "text": str(text), "image_power": G.IMAGE_POWER,
              "base_fit_sha256": digest(Path(G.__file__)), "wrapper_sha256": digest(Path(__file__)),
              "text_sha256": digest(text), "ridge_and_other_weights": G.R.CG,
              "text_receipt_sha256": digest(text.with_suffix(".json")) if fashion_text else None}
    method = json.loads(json.dumps(method))
    receipt = directory / "method.json"
    if receipt.exists() and json.loads(receipt.read_text()) != method:
        raise ValueError("changed Gram variant")
    receipt.write_text(json.dumps(method, indent=2))
    try:
        G.OUT, G.IMAGE_WEIGHT, G.TEXT = directory, image_weight, text
        G.NAMES = [name.replace("fashiongram", "fashiongram_" + tag) for name in original_names]
        for world in worlds:
            output = G.build(world)
            (output.parent / "variant_method.json").write_text(json.dumps({
                "method_sha256": digest(receipt), "feature_manifest_sha256": digest(output.parent / "manifest.json"),
                "feature_sha256": digest(output)}, indent=2))
    finally:
        G.OUT, G.NAMES, G.IMAGE_WEIGHT, G.TEXT = original_out, original_names, original_weight, original_text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", nargs="+", default=["s0", "g1", "g2", "g3"])
    parser.add_argument("--image-weight", type=float, default=32.0)
    parser.add_argument("--fashion-text", action="store_true")
    args = parser.parse_args()
    run(args.worlds, args.image_weight, args.fashion_text)
