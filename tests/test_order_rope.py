from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from src.data import Histories, split_random
from src.new_baselines.common import frame_digest
from src.new_baselines.order_rope import (
    OrderConfig,
    OrderContext,
    OrderRec,
    fit_order_rec,
    load_review_keys,
    rotate_pairs,
)


@pytest.fixture(autouse=True)
def preserve_rng():
    torch_state = torch.random.get_rng_state()
    numpy_state = np.random.get_state()
    yield
    torch.random.set_rng_state(torch_state)
    np.random.set_state(numpy_state)


def frame_for(sequences):
    return pd.DataFrame([
        (user, item, 5, position + 100)
        for user, items in enumerate(sequences) for position, item in enumerate(items)
    ], columns=["user_id", "item_id", "rating", "timestamp"])


def write_reviews(path: Path, pairs, n_users: int, n_items: int):
    path.write_text("".join(json.dumps({"user_id": int(user), "item_id": int(item)}) + "\n" for user, item in pairs))
    return load_review_keys(path, n_users, n_items)


def small_config(**kwargs):
    return replace(OrderConfig(hidden_dim=8, blocks=1, heads=2, dropout=0, epochs=1, batch_size=4,
                               radius=1, own_items=2, neighbor_items=2), **kwargs)


def test_observed_order_and_predictions_ignore_hidden_review_content_and_positions(tmp_path):
    observed = frame_for([[0, 1], [2, 3], [4, 5], []])
    pairs = [(2, 4), (0, 0), (1, 2), (2, 5), (0, 1), (1, 3)]
    left_reviews = write_reviews(tmp_path / "left.jsonl", [(3, 9), *pairs, (1, 10)], 4, 12)
    right_reviews = write_reviews(tmp_path / "right.jsonl", [(1, 11), *pairs[:2], (3, 8), *pairs[2:], (1, 11)], 4, 12)
    config = small_config(own_items=1)
    left = OrderContext.from_frame(observed, left_reviews, config)
    right = OrderContext.from_frame(observed, right_reviews, config)
    np.testing.assert_array_equal(left.ranks, [1, 2, 0, -1])
    np.testing.assert_array_equal(left.tokens[0], [2, 6, 4])
    np.testing.assert_array_equal(left.roles[0], [1, 2, 2])
    np.testing.assert_array_equal(left.positions[0], [0, -1, 1])
    assert left.provenance == right.provenance
    assert left_reviews.sha256 != right_reviews.sha256
    torch.manual_seed(9)
    model = OrderRec(12, config)
    users = np.arange(4)
    np.testing.assert_array_equal(model.score(left, users), model.score(right, users))
    recommendations = model.recommend(left, users, 3)
    for user, row in enumerate(recommendations):
        assert len(set(row)) == 3
        assert not set(row) & set(left.histories.items[user])
    np.testing.assert_array_equal(recommendations[3], [0, 1, 2])


@pytest.mark.parametrize("fault", ["missing", "duplicate"])
def test_missing_or_duplicate_observed_review_pairs_are_rejected(tmp_path, fault):
    observed = frame_for([[0, 1], [2, 3]])
    pairs = list(observed[["user_id", "item_id"]].itertuples(index=False, name=None))
    pairs = pairs[:-1] if fault == "missing" else pairs + pairs[:1]
    reviews = write_reviews(tmp_path / "reviews.jsonl", pairs, 2, 6)
    with pytest.raises(ValueError, match="missing or duplicated"):
        OrderContext.from_frame(observed, reviews, small_config())


@pytest.mark.parametrize("row", [
    {"user_id": True, "item_id": 0}, {"user_id": 0, "item_id": 6}, {"user_id": "0", "item_id": 1},
])
def test_invalid_review_ids_are_rejected(tmp_path, row):
    path = tmp_path / "reviews.jsonl"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="invalid user/item IDs"):
        load_review_keys(path, 2, 6)


def test_shuffle_rebuilds_neighborhoods_and_signed_distances(tmp_path):
    observed = frame_for([[2 * user, 2 * user + 1] for user in range(6)])
    reviews = write_reviews(tmp_path / "reviews.jsonl", observed[["user_id", "item_id"]].itertuples(index=False, name=None), 6, 16)
    config = small_config(own_items=1)
    original = OrderContext.from_frame(observed, reviews, config)
    shuffled = OrderContext.from_frame(observed, reviews, replace(config, order_mode="shuffled"))
    assert not np.array_equal(original.tokens, shuffled.tokens)
    np.testing.assert_array_equal(np.sort(shuffled.ranks), np.arange(6))
    for user in range(6):
        support = shuffled.roles[user] == 2
        owners = (shuffled.tokens[user, support] - 1) // 2
        distances = shuffled.ranks[owners] - shuffled.ranks[user]
        np.testing.assert_array_equal(shuffled.positions[user, support], distances)
        assert np.all(np.abs(distances) == 1)
        assert user not in owners


def test_rotary_attention_has_relative_positions_not_absolute_origin():
    torch.manual_seed(13)
    q, k, v = (torch.randn(2, 2, 3, 4) for _ in range(3))
    positions = torch.tensor([[0.0, -1.0, 2.0], [0.0, 3.0, -2.0]])
    frequencies = torch.tensor([1.0, 0.01])

    def attend(coordinates):
        angles = coordinates[:, None, :, None] * frequencies
        qr = rotate_pairs(q, angles.cos(), angles.sin())
        kr = rotate_pairs(k, angles.cos(), angles.sin())
        return F.scaled_dot_product_attention(qr, kr, v)

    torch.testing.assert_close(attend(positions), attend(positions + 17), atol=1e-5, rtol=1e-5)
    unit = torch.tensor([1.0, 0.0, 0.0, 0.0])
    rotated = rotate_pairs(unit, frequencies.cos(), frequencies.sin())
    assert float(unit @ rotated) == pytest.approx(math.cos(1), abs=1e-6)
    assert not torch.allclose(attend(positions), attend(positions * 2))


@pytest.mark.parametrize("position", ["none", "learned", "rope"])
def test_padding_does_not_change_user_representation(position):
    torch.manual_seed(7)
    model = OrderRec(12, small_config(position=position)).eval()
    tokens = torch.tensor([[1, 3, 5]])
    roles = torch.tensor([[1, 2, 2]])
    positions = torch.tensor([[0, -1, 1]])
    padding = torch.zeros((1, 2), dtype=torch.long)
    with torch.inference_mode():
        first = model(tokens, roles, positions)
        padded = model(*(torch.cat((value, padding), dim=1) for value in (tokens, roles, positions)))
    assert bool(torch.isfinite(padded).all())
    torch.testing.assert_close(first, padded, atol=1e-6, rtol=1e-6)


def test_relative_distances_affect_rope_but_not_positionless_representation():
    tokens, roles = torch.tensor([[1, 3, 5]]), torch.tensor([[1, 2, 2]])
    positions = torch.tensor([[0, -1, 1]])
    for position in ("none", "rope"):
        torch.manual_seed(7)
        model = OrderRec(12, small_config(position=position, radius=4)).eval()
        with torch.inference_mode():
            original = model(tokens, roles, positions)
            changed = model(tokens, roles, positions * 3)
        if position == "none":
            torch.testing.assert_close(original, changed, atol=0, rtol=0)
        else:
            assert float((original - changed).abs().max()) > 1e-5


@pytest.mark.parametrize("position", ["none", "learned", "rope"])
def test_model_learns_and_checkpoint_restores_scores(tmp_path, position):
    observed = frame_for([[0, 1, 2], [3, 4, 5], [2, 6, 7], []])
    reviews = write_reviews(tmp_path / "reviews.jsonl", observed[["user_id", "item_id"]].itertuples(index=False, name=None), 4, 12)
    config = small_config(position=position)
    context = OrderContext.from_frame(observed, reviews, config)
    torch.manual_seed(7)
    model = OrderRec(12, config)
    batch = context.batch(np.array([0]), torch.device("cpu"))
    positive, negative = torch.tensor([[9]]), torch.tensor([[12]])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    initial = float(model.loss(*batch, positive, negative).detach())
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(*batch, positive, negative)
        loss.backward()
        optimizer.step()
    assert float(model.loss(*batch, positive, negative).detach()) < initial * 0.5
    users = np.arange(4)
    scores = model.score(context, users)
    predictions = model.recommend(context, users, 3)
    path = tmp_path / "model.pt"
    model.save(path)
    restored = OrderRec.load(path)
    np.testing.assert_array_equal(scores, restored.score(context, users))
    np.testing.assert_array_equal(predictions, restored.recommend(context, users, 3))
    for user, row in enumerate(predictions):
        assert len(set(row)) == 3
        assert not set(row) & set(context.histories.items[user])
    with pytest.raises(RuntimeError):
        OrderRec.load(path, device="not_a_torch_device")


def test_training_filters_supervision_before_building_order_and_context(tmp_path):
    observed = frame_for([[(user * 3 + index) % 24 for index in range(7)] for user in range(6)])
    reviews = write_reviews(tmp_path / "reviews.jsonl", observed[["user_id", "item_id"]].itertuples(index=False, name=None), 6, 24)
    config = small_config()
    _, record = fit_order_rec(observed, reviews, 6, 24, config, "cpu")
    inputs, supervision = split_random(observed, config.inner_fraction, config.inner_seed)
    assert record["training_context"]["observed_sha256"] == frame_digest(inputs)
    assert record["training_context"]["observed_sha256"] != frame_digest(observed)
    assert record["supervision_sha256"] == frame_digest(supervision)
    context = OrderContext.from_frame(inputs, reviews, config)
    for user, item in supervision[["user_id", "item_id"]].itertuples(index=False, name=None):
        own = context.tokens[user, context.roles[user] == 1] - 1
        assert item not in own
    sparse = observed.groupby("user_id", sort=False).head(1)
    with pytest.raises(ValueError, match="needs observed context"):
        fit_order_rec(sparse, reviews, 6, 24, config, "cpu")


@pytest.mark.parametrize("values", [
    {"hidden_dim": 6, "heads": 2}, {"radius": -1}, {"own_items": 0}, {"inner_fraction": 1},
])
def test_invalid_model_contract_is_rejected(values):
    with pytest.raises(ValueError):
        small_config(**values)


@pytest.fixture
def cli_inputs(tmp_path):
    frame = frame_for([[(user * 3 + index) % 24 for index in range(7)] for user in range(6)])
    train = tmp_path / "train.csv"
    frame.to_csv(train, index=False)
    users = tmp_path / "test.csv"
    pd.DataFrame({"user_id": [4, 0, 5]}).to_csv(users, index=False)
    review_path = tmp_path / "reviews.jsonl"
    pairs = [
        (user, int(item)) for user in [3, 0, 5, 1, 4, 2]
        for item in frame.loc[frame.user_id == user, "item_id"]
    ]
    write_reviews(review_path, pairs, 6, 24)
    arguments = [
        "--train", str(train), "--users", str(users), "--reviews", str(review_path),
        "--n-users", "6", "--n-items", "24", "--top-k", "3", "--candidate-k", "5",
        "--device", "cpu", "--hidden-dim", "8", "--blocks", "1", "--heads", "2", "--dropout", "0",
        "--epochs", "1", "--batch-size", "4", "--order-radius", "1", "--order-own-items", "2",
        "--order-neighbor-items", "2", "--models", "order_none", "order_learned", "order_rope", "order_rope_shuffled",
    ]
    return frame, arguments


def execute_cli(command, destination, arguments):
    return subprocess.run(
        [sys.executable, "-m", "src.new_baselines", command, "--out", str(destination), *arguments],
        check=False, capture_output=True, text=True, timeout=60,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        cwd=Path(__file__).resolve().parents[1],
    )


def test_cli_compares_real_models_exports_unseen_items_and_ignores_hidden_reviews(cli_inputs, tmp_path):
    frame, arguments = cli_inputs
    observed, held_out = split_random(frame, 0.2, 0)
    histories = Histories.from_df(observed, 6)
    truth = Histories.from_df(held_out, 6).items
    destination = tmp_path / "evaluation"
    completed = execute_cli("evaluate", destination, arguments)
    assert completed.returncode == 0, completed.stderr
    report = json.loads((destination / "comparison.json").read_text())
    manifest = json.loads((destination / "manifest.json").read_text())
    for name, record in report["results"].items():
        with np.load(destination / name / "predictions.npz") as archive:
            topk, candidates = archive["topk"], archive["candidates"]
        hits, oracle, ndcg = 0, 0, 0.0
        for user, (row, candidate) in enumerate(zip(topk, candidates, strict=True)):
            assert len(set(row)) == 3 and len(set(candidate)) == 5
            assert not set(candidate) & set(histories.items[user])
            hits += len(set(row) & set(truth[user]))
            oracle += min(3, len(set(candidate) & set(truth[user])))
            gain = sum(1 / math.log2(rank + 2) for rank, item in enumerate(row) if item in truth[user])
            ideal = sum(1 / math.log2(rank + 2) for rank in range(min(3, len(truth[user]))))
            ndcg += gain / ideal
        assert record["hits"] == hits
        assert record["capped_micro_recall"] == pytest.approx(hits / sum(min(3, len(items)) for items in truth))
        assert record["candidate_oracle_capped_recall"] == pytest.approx(oracle / sum(min(3, len(items)) for items in truth))
        assert record["ndcg"] == pytest.approx(ndcg / 6)
        model = OrderRec.load(destination / name / "model.pt")
        reviews = load_review_keys(Path(arguments[arguments.index("--reviews") + 1]), 6, 24)
        context = OrderContext.from_frame(observed, reviews, model.config)
        np.testing.assert_array_equal(candidates, model.recommend(context, np.arange(6), 5))
    assert report["results"].keys() == {"order_none", "order_learned", "order_rope", "order_rope_shuffled"}
    modified_reviews = tmp_path / "hidden_changed.jsonl"
    original_pairs = [tuple(json.loads(line)[key] for key in ("user_id", "item_id"))
                      for line in Path(arguments[arguments.index("--reviews") + 1]).read_text().splitlines()]
    observed_keys = set(observed[["user_id", "item_id"]].itertuples(index=False, name=None))
    write_reviews(modified_reviews, [(5, 23), (5, 23), *(pair for pair in original_pairs if pair in observed_keys)], 6, 24)
    altered = list(arguments)
    altered[altered.index("--reviews") + 1] = str(modified_reviews)
    other = tmp_path / "other_evaluation"
    repeated = execute_cli("evaluate", other, altered)
    assert repeated.returncode == 0, repeated.stderr
    other_manifest = json.loads((other / "manifest.json").read_text())
    assert manifest["ordering"]["reviews"]["sha256"] != other_manifest["ordering"]["reviews"]["sha256"]
    for name in report["results"]:
        with np.load(destination / name / "predictions.npz") as left, np.load(other / name / "predictions.npz") as right:
            np.testing.assert_array_equal(left["topk"], right["topk"])
            np.testing.assert_array_equal(left["candidates"], right["candidates"])
    protected = (destination / "comparison.json").read_bytes()
    refused = execute_cli("evaluate", destination, arguments)
    assert refused.returncode != 0
    assert (destination / "comparison.json").read_bytes() == protected
    deployment = tmp_path / "export"
    exported = execute_cli("export", deployment, arguments)
    assert exported.returncode == 0, exported.stderr
    for name in report["results"]:
        csv = pd.read_csv(deployment / name / "submission.csv")
        assert csv.user_id.tolist() == [4, 0, 5]
        for user, text in csv.itertuples(index=False, name=None):
            items = list(map(int, text.split()))
            seen = set(frame.loc[frame.user_id == user, "item_id"])
            assert len(items) == len(set(items)) == 3
            assert all(0 <= item < 24 and item not in seen for item in items)
    assert json.loads((deployment / "status.json").read_text())["status"] == "complete"


def test_cli_missing_review_pair_fails_before_creating_output(cli_inputs, tmp_path):
    _, arguments = cli_inputs
    path = Path(arguments[arguments.index("--reviews") + 1])
    path.write_text(json.dumps({"user_id": 0, "item_id": 0}) + "\n")
    destination = tmp_path / "invalid"
    completed = execute_cli("evaluate", destination, arguments)
    assert completed.returncode != 0
    assert "missing or duplicated" in completed.stderr
    assert not destination.exists()
