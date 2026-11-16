import hashlib
import json

import numpy as np
import pytest

from src.gpu import encode_image, encode_text


def quiet(_: int) -> None:
    return None


def test_truncated_rows_are_renormalised_in_float32():
    rng = np.random.default_rng(0)
    full = rng.normal(size=(5, 16)).astype(np.float32)
    full /= np.linalg.norm(full, axis=1, keepdims=True)
    cut = encode_text.normalize(full[:, :4])
    assert cut.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(cut, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(cut, full[:, :4] / np.linalg.norm(full[:, :4], axis=1, keepdims=True), atol=1e-6)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0])
def test_normalize_refuses_non_finite_and_zero_rows(bad):
    values = np.ones((2, 3), dtype=np.float32)
    values[1] = bad
    with pytest.raises(ValueError):
        encode_text.normalize(values)


def test_length_sorted_batches_restore_original_order():
    texts = ["x" * n for n in (9, 1, 5, 3, 7, 2, 8)]
    seen: list[list[int]] = []

    def stub(chunk: list[str]) -> np.ndarray:
        seen.append([len(text) for text in chunk])
        return np.array([[len(text), len(text) ** 2] for text in chunk], dtype=np.float32)

    result = encode_text.encode_sorted(texts, 3, stub, quiet)
    assert [len(chunk) for chunk in seen] == [3, 3, 1]
    flat = [length for chunk in seen for length in chunk]
    assert flat == sorted(flat)
    np.testing.assert_array_equal(result[:, 0], [len(text) for text in texts])
    np.testing.assert_array_equal(result[:, 1], [len(text) ** 2 for text in texts])


def test_sorted_batches_reject_wrong_encoder_shapes():
    with pytest.raises(ValueError):
        encode_text.encode_sorted(["a", "bb"], 2, lambda chunk: np.ones((1, 2), dtype=np.float32), quiet)


def test_missing_image_rows_stay_zero_and_available_rows_are_unit_norm():
    records = [{"item": i, "status": "ok" if i not in (1, 4) else "missing"} for i in range(6)]
    vectors = np.random.default_rng(1).normal(size=(6, 5)).astype(np.float32) * 7
    calls: list[int] = []

    def embed(items: list[int]) -> np.ndarray:
        calls.append(len(items))
        return vectors[items]

    result = encode_image.embed_records(records, lambda r: r["item"] if r["status"] == "ok" else None, embed, 4, quiet)
    missing = [1, 4]
    encode_text.validate(result, missing)
    assert calls == [3, 1]
    np.testing.assert_array_equal(result[missing], 0)
    keep = [0, 2, 3, 5]
    np.testing.assert_allclose(result[keep], vectors[keep] / np.linalg.norm(vectors[keep], axis=1, keepdims=True), atol=1e-6)


def test_embed_records_requires_at_least_one_image():
    with pytest.raises(ValueError):
        encode_image.embed_records([{"item": 0}], lambda r: None, lambda items: np.ones((0, 2)), 4, quiet)


def test_validate_catches_bad_matrices():
    unit = np.eye(3, dtype=np.float32)
    encode_text.validate(unit, [])
    with pytest.raises(ValueError):
        encode_text.validate(unit * 2, [])
    with pytest.raises(ValueError):
        encode_text.validate(unit, [0])  # a "missing" row must be exact zeros
    with pytest.raises(ValueError):
        encode_text.validate(unit.astype(np.float64), [])


def test_output_name_marks_limited_runs_and_rejects_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(encode_text, "OUT", tmp_path)
    assert encode_text.output_path("text", "q", None) == tmp_path / "item_text_q.npy"
    assert encode_text.output_path("image", "s", 16) == tmp_path / "item_image_s_limit16.npy"
    with pytest.raises(ValueError):
        encode_text.output_path("text", "../q", None)
    with pytest.raises(ValueError):
        encode_text.select_items(10, 0)
    with pytest.raises(ValueError):
        encode_text.select_items(10, 11)
    assert encode_text.select_items(10, None) == 10


def test_receipt_is_idempotent_and_refuses_identity_changes(monkeypatch, tmp_path):
    monkeypatch.setattr(encode_text, "OUT", tmp_path)
    target = encode_text.output_path("text", "stub", 3)
    identity = {"model": "m", "revision": "r", "items": 3}
    computed = []

    def compute():
        computed.append(1)
        return np.eye(3, dtype=np.float32), [], {"model": "m", "revision": "r", "dim": 3, "device": "cpu", "packages": {}}

    assert encode_text.produce(target, identity, compute) is True
    receipt = json.loads(target.with_suffix(".json").read_text())
    assert receipt["identity"] == identity and receipt["missing_items"] == [] and receipt["dim"] == 3
    assert receipt["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert not list(tmp_path.glob("*.partial"))

    assert encode_text.produce(target, identity, compute) is False
    assert computed == [1]
    with pytest.raises(ValueError):
        encode_text.produce(target, {**identity, "revision": "other"}, compute)
    assert computed == [1]

    np.save(target, np.eye(3, dtype=np.float32)[::-1].copy())
    with pytest.raises(ValueError):
        encode_text.produce(target, identity, compute)
