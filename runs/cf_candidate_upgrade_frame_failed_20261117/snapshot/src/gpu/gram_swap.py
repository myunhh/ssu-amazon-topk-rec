from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from src import fashion_gram as G
from src.context_cache import digest
from src.data import N_ITEMS
from src.gpu.factors import ROOT

DERIVED = ("gram_mean_reference", "gram_mean_new", "image_weight")


def load_image(path: Path, items: int = N_ITEMS) -> tuple[np.ndarray, np.ndarray]:
    receipt = json.loads(path.with_suffix(".json").read_text())
    if receipt["sha256"] != digest(path):
        raise ValueError("image embeddings changed")
    values = np.load(path)
    if values.ndim != 2 or values.shape[0] != items or values.shape[1] < 1 or values.dtype != np.float32:
        raise ValueError(f"image embeddings must be float32 [{items}, D], got {values.dtype} {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("nonfinite image embeddings")
    missing = receipt["missing_items"]
    if len(set(missing)) != len(missing) or any(not 0 <= item < items for item in missing):
        raise ValueError("invalid missing_items")
    available = np.ones(items, dtype=bool)
    available[missing] = False
    if not np.allclose(np.linalg.norm(values[available], axis=1), 1, atol=1e-5) or np.any(values[~available]):
        raise ValueError("invalid image normalization or missing mask")
    return values, available


def gram_mean(values: np.ndarray, available: np.ndarray) -> float:
    gram = G.image_gram(values, available, G.IMAGE_POWER)
    return float(gram.mean(dtype=np.float64))


def weight(reference_mean: float, candidate_mean: float) -> float:
    return G.IMAGE_WEIGHT * (reference_mean / candidate_mean)


def rescale(reference: tuple[np.ndarray, np.ndarray], candidate: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    reference_mean = gram_mean(*reference)
    candidate_mean = gram_mean(*candidate)
    if not reference_mean > 0 or not candidate_mean > 0:
        raise ValueError("image Gram must have positive mean")
    return {"gram_mean_reference": reference_mean, "gram_mean_new": candidate_mean,
            "image_weight": weight(reference_mean, candidate_mean)}


def check_tag(tag: str) -> list[str]:
    if not tag.isidentifier():
        raise ValueError("identifier tag required")
    names = [name.replace("fashiongram", "fashiongram_" + tag) for name in G.NAMES]
    own = ROOT / ("gram_" + tag)
    taken = set(G.NAMES)
    for root in (G.ROOT, ROOT):
        for manifest in root.glob("gram_*/*/manifest.json"):
            if own not in manifest.parents:
                taken.update(json.loads(manifest.read_text())["names"])
    if taken.intersection(names):
        raise ValueError("tag collides with existing feature names")
    return names


@contextmanager
def patched(**changes: object) -> Iterator[None]:
    saved = {key: getattr(G, key) for key in changes}
    try:
        for key, value in changes.items():
            setattr(G, key, value)
        yield
    finally:
        for key, value in saved.items():
            setattr(G, key, value)


def run(image: Path, tag: str, worlds: list[str]) -> None:
    if image.is_absolute():
        raise ValueError("relative embedding path required")
    names = check_tag(tag)
    candidate = load_image(image)
    directory = ROOT / ("gram_" + tag)
    directory.mkdir(parents=True, exist_ok=True)
    fixed = {"image": str(image), "image_sha256": digest(image),
             "image_receipt_sha256": digest(image.with_suffix(".json")),
             "reference_image": str(G.EMBEDDING), "reference_image_sha256": digest(G.EMBEDDING),
             "reference_weight": G.IMAGE_WEIGHT, "image_power": G.IMAGE_POWER, "text": str(G.TEXT),
             "text_sha256": digest(G.TEXT), "base_fit_sha256": digest(Path(G.__file__)),
             "wrapper_sha256": digest(Path(__file__)), "ridge_and_other_weights": G.R.CG}
    fixed = json.loads(json.dumps(fixed))
    receipt = directory / "method.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if {key: value for key, value in saved.items() if key not in DERIVED} != fixed:
            raise ValueError("changed Gram swap")
        derived = {key: saved[key] for key in DERIVED}
        if derived["image_weight"] != weight(derived["gram_mean_reference"], derived["gram_mean_new"]):
            raise ValueError("changed Gram swap")
    else:
        derived = rescale(G.embeddings(), candidate)
    receipt.write_text(json.dumps({**fixed, **derived}, indent=2))
    print(json.dumps({"gram_swap": tag, **derived}), flush=True)
    with patched(OUT=directory, NAMES=names, EMBEDDING=image, embeddings=lambda: candidate,
                 IMAGE_WEIGHT=derived["image_weight"]):
        for world in worlds:
            output = G.build(world)
            (output.parent / "variant_method.json").write_text(json.dumps({
                "method_sha256": digest(receipt), "feature_manifest_sha256": digest(output.parent / "manifest.json"),
                "feature_sha256": digest(output)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--worlds", nargs="+", required=True)
    args = parser.parse_args()
    run(args.image, args.tag, args.worlds)
