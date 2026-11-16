from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src import fashion_gram as G
from src.gpu import gram_swap as W

ITEMS = 8


def unit(rng: np.random.Generator, dim: int = 5, missing: tuple[int, ...] = (3,)) -> tuple[np.ndarray, np.ndarray]:
    values = rng.normal(size=(ITEMS, dim)).astype(np.float32)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    available = np.ones(ITEMS, dtype=bool)
    available[list(missing)] = False
    values[~available] = 0
    return values, available


def save(path: Path, values: np.ndarray, missing: list[int], sha256: str | None = None) -> Path:
    np.save(path, values)
    sha = sha256 or hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(json.dumps({"sha256": sha, "missing_items": missing}))
    return path


def test_identical_embedding_keeps_reference_weight():
    pair = unit(np.random.default_rng(0))
    result = W.rescale(pair, pair)
    assert result["gram_mean_reference"] == result["gram_mean_new"] > 0
    assert result["image_weight"] == G.IMAGE_WEIGHT == 8.4


def test_weight_matches_mean_mass_ratio():
    rng = np.random.default_rng(1)
    reference, candidate = unit(rng, 5), unit(rng, 3, missing=(1, 6))
    result = W.rescale(reference, candidate)

    def mean(pair: tuple[np.ndarray, np.ndarray]) -> float:
        return float(G.image_gram(*pair, G.IMAGE_POWER).astype(np.float64).mean())

    np.testing.assert_allclose(result["gram_mean_reference"], mean(reference))
    np.testing.assert_allclose(result["gram_mean_new"], mean(candidate))
    np.testing.assert_allclose(result["image_weight"] * mean(candidate), G.IMAGE_WEIGHT * mean(reference))


def test_degenerate_gram_is_rejected():
    values, available = unit(np.random.default_rng(2))
    with pytest.raises(ValueError, match="positive mean"):
        W.rescale((values, available), (values, np.zeros(ITEMS, dtype=bool)))


def test_load_image_accepts_valid_embedding(tmp_path):
    values, available = unit(np.random.default_rng(3))
    loaded, mask = W.load_image(save(tmp_path / "ok.npy", values, [3]), ITEMS)
    np.testing.assert_array_equal(loaded, values)
    np.testing.assert_array_equal(mask, available)


def test_load_image_rejects_invalid_inputs(tmp_path):
    values, _ = unit(np.random.default_rng(4))
    with pytest.raises(ValueError, match="changed"):
        W.load_image(save(tmp_path / "sha.npy", values, [3], sha256="0" * 64), ITEMS)
    with pytest.raises(ValueError, match="float32"):
        W.load_image(save(tmp_path / "shape.npy", values[:-1], [3]), ITEMS)
    with pytest.raises(ValueError, match="float32"):
        W.load_image(save(tmp_path / "dtype.npy", values.astype(np.float64), [3]), ITEMS)
    with pytest.raises(ValueError, match="normalization"):
        W.load_image(save(tmp_path / "norm.npy", values * 2, [3]), ITEMS)
    with pytest.raises(ValueError, match="normalization"):
        W.load_image(save(tmp_path / "mask.npy", values, [3, 4]), ITEMS)
    with pytest.raises(ValueError, match="normalization"):
        W.load_image(save(tmp_path / "zero.npy", values, []), ITEMS)
    with pytest.raises(ValueError, match="missing_items"):
        W.load_image(save(tmp_path / "range.npy", values, [3, ITEMS]), ITEMS)
    broken = values.copy()
    broken[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        W.load_image(save(tmp_path / "nan.npy", broken, [3]), ITEMS)


def test_patched_globals_are_restored_after_failure(monkeypatch):
    def fail(world: str) -> Path:
        assert G.OUT == Path("patched") and G.IMAGE_WEIGHT == 1.5 and G.NAMES == ["x"]
        raise RuntimeError(world)

    monkeypatch.setattr(G, "build", fail)
    before = {key: getattr(G, key) for key in ("OUT", "NAMES", "EMBEDDING", "embeddings", "IMAGE_WEIGHT")}
    patch = W.patched(OUT=Path("patched"), NAMES=["x"], EMBEDDING=Path("new.npy"), embeddings=lambda: None,
                      IMAGE_WEIGHT=1.5)
    with pytest.raises(RuntimeError, match="g1"), patch:
        G.build("g1")
    assert {key: getattr(G, key) for key in before} == before


def test_tag_must_be_identifier_and_not_collide(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="identifier"):
        W.check_tag("not-valid")
    manifest = tmp_path / "gram_other" / "g1" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"names": ["fashiongram_taken_z"]}))
    with pytest.raises(ValueError, match="collides"):
        W.check_tag("taken")
    assert W.check_tag("other") == [name.replace("fashiongram", "fashiongram_other") for name in G.NAMES]
    assert W.check_tag("fresh") == [name.replace("fashiongram", "fashiongram_fresh") for name in G.NAMES]
