from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import Histories, split
from src.new_baselines.__main__ import parser, run
from src.new_baselines.common import evaluate_predictions, rank_unseen, validate_frame
from src.new_baselines.graph import TGH, ItemKNN, quotas
from src.new_baselines.sasrec import (
    SASRec,
    SASRecConfig,
    sample_negatives,
    training_arrays,
)


@pytest.fixture(autouse=True)
def preserve_rng():
    torch_state = torch.random.get_rng_state()
    numpy_state = np.random.get_state()
    yield
    torch.random.set_rng_state(torch_state)
    np.random.set_state(numpy_state)


def frame_for(sequences: list[list[int]]) -> pd.DataFrame:
    return pd.DataFrame([
        (user, item, 5, 100 + position)
        for user, items in enumerate(sequences) for position, item in enumerate(items)
    ], columns=["user_id", "item_id", "rating", "timestamp"])


def histories_for(sequences: list[list[int]]) -> Histories:
    return Histories.from_df(frame_for(sequences), len(sequences))


def test_ranking_excludes_seen_and_resolves_cutoff_ties():
    scores = np.array([1.0, 2.0, 2.0, 2.0, -3.0])
    np.testing.assert_array_equal(rank_unseen(scores, np.array([1]), 2), [2, 3])
    np.testing.assert_array_equal(scores, [1, 2, 2, 2, -3])
    with pytest.raises(ValueError, match="unseen"):
        rank_unseen(scores, np.array([0, 1, 2, 3]), 2)
    with pytest.raises(ValueError, match="finite"):
        rank_unseen(np.array([np.nan, 1.0]), np.array([], dtype=int), 1)


@pytest.mark.parametrize("case", ["duplicate", "range", "timestamp", "fractional_id"])
def test_invalid_training_input_rejected(case):
    frame = frame_for([[0, 1], [1, 2]])
    if case == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]], ignore_index=True)
    elif case == "range":
        frame.loc[0, "item_id"] = 4
    elif case == "timestamp":
        frame["timestamp"] = frame["timestamp"].astype(float)
        frame.loc[0, "timestamp"] = np.nan
    else:
        frame["item_id"] = frame["item_id"].astype(float)
    with pytest.raises(ValueError):
        validate_frame(frame, 2, 4)


def test_itemknn_matches_dense_cosine_and_preserves_cold_users():
    histories = histories_for([[0, 1], [0, 2], [1, 2, 3], []])
    model = ItemKNN(histories, 6)
    matrix = histories.csr(6).toarray()
    gram = matrix.T @ matrix
    norm = np.sqrt(np.diag(gram))
    denominator = norm[:, None] * norm[None, :]
    similarity = np.divide(gram, denominator, out=np.zeros_like(gram), where=denominator > 0)
    np.fill_diagonal(similarity, 0)
    np.testing.assert_allclose(model.score(np.array([0, 1, 2])), (matrix @ similarity)[:3], atol=1e-6)
    np.testing.assert_array_equal(model.recommend(np.array([0, 3]), 3), [[2, 3, 4], [0, 1, 2]])
    sparse_model = ItemKNN(histories, 6, neighbors=1, shrink=2)
    assert np.all(np.diff(sparse_model.S.indptr) <= 1)
    assert sparse_model.S[1, 3] == pytest.approx(1 / (np.sqrt(2) + 2))


def test_tgh_directed_exact_rings_and_cutoff_specific_quotas():
    histories = histories_for([[0], [0, 1, 2, 3], [0, 4, 5], [2, 0, 6]])
    embeddings = np.array([[1, 0], [.2, 1], [.5, 1], [.9, 1], [.3, 1], [.8, 1], [.4, 1], [1, 0]])
    model = TGH(histories, embeddings, variant=1, alpha=0)
    rings = model.rings(0)
    for actual, expected in zip(rings, ([1, 4, 6], [2, 5], [3]), strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert all(0 not in ring for ring in rings)
    np.testing.assert_array_equal(model.rings(4)[0], [5])
    np.testing.assert_array_equal(model.recommend(np.array([0]), 3), [[6, 4, 5]])
    np.testing.assert_array_equal(model.recommend(np.array([0]), 5), [[6, 4, 1, 5, 2]])
    np.testing.assert_array_equal(model.recommend(np.array([0]), 7), [[6, 4, 1, 5, 3, 2, 7]])
    np.testing.assert_array_equal(quotas(20, (7, 2, 1)), [14, 4, 2])
    np.testing.assert_array_equal(quotas(20, (5, 1, 3, 1)), [10, 2, 6, 2])


def test_tgh_first_ring_edge_bonus_changes_recommendation():
    histories = histories_for([[0], [0, 1], [0, 1], [0, 2]])
    embeddings = np.array([[1., 0.], [.8, .6], [.9, np.sqrt(.19)], [0., 1.]])
    semantic = TGH(histories, embeddings, variant=1, alpha=0)
    weighted = TGH(histories, embeddings, variant=1, alpha=.5)
    assert semantic.recommend(np.array([0]), 1)[0, 0] == 2
    assert weighted.recommend(np.array([0]), 1)[0, 0] == 1


def test_tgh_two_sources_deduplicate_and_handle_short_histories():
    histories = histories_for([[0, 1], [1, 2, 3], [0, 2, 4], [], [0]])
    embeddings = np.array([[1., 0.], [1., 0.], [.9, .1], [.8, .2], [.7, .3], [0., 1.]])
    model = TGH(histories, embeddings, variant=2, alpha=0)
    predictions = model.recommend(np.array([0, 3, 4]), 3)
    np.testing.assert_array_equal(predictions[0], [2, 3, 4])
    for user, row in zip([0, 3, 4], predictions, strict=True):
        assert len(set(row)) == 3
        assert not set(row).intersection(histories.items[user])
    np.testing.assert_array_equal(predictions[1], [0, 1, 2])


def test_sasrec_padding_and_future_tokens_do_not_change_prefix():
    torch.manual_seed(3)
    config = SASRecConfig(hidden_dim=8, blocks=1, heads=2, maxlen=5, dropout=0)
    model = SASRec(9, config).eval()
    left = torch.tensor([[0, 0, 1, 2, 3], [0, 0, 0, 0, 0]])
    right = left.clone()
    right[0, 4] = 8
    with torch.no_grad():
        first, second = model(left), model(right)
    torch.testing.assert_close(first[:, :4], second[:, :4], rtol=0, atol=0)
    assert torch.isfinite(first).all()
    torch.testing.assert_close(first[left == 0], torch.zeros_like(first[left == 0]))


def test_sasrec_targets_and_negatives_only_use_observed_history():
    histories = histories_for([[0, 1, 3, 5], [6], []])
    users, tokens, positive = training_arrays(histories, 7, 5)
    np.testing.assert_array_equal(users, [0])
    np.testing.assert_array_equal(tokens, [[0, 0, 1, 2, 4]])
    np.testing.assert_array_equal(positive, [[0, 0, 2, 4, 6]])
    repeated = np.ones((1, 128), dtype=np.int64)
    negative = sample_negatives(histories, users, repeated, 7, np.random.default_rng(4))
    assert set(negative[0]) == {3, 5, 7}
    zero_padded = sample_negatives(histories, users, positive, 7, np.random.default_rng(4))
    assert np.all(zero_padded[positive == 0] == 0)
    with pytest.raises(ValueError, match="two observed"):
        training_arrays(histories_for([[0], []]), 7, 5)


def test_sasrec_learns_next_item_and_checkpoint_restores_scores(tmp_path):
    torch.manual_seed(7)
    histories = histories_for([[0, 1, 2], [0, 1, 2]])
    config = SASRecConfig(hidden_dim=8, blocks=1, heads=2, maxlen=4, dropout=0)
    model = SASRec(8, config)
    users, tokens, positive = training_arrays(histories, 8, 4)
    negative = np.where(positive > 0, 4, 0)
    batch = tuple(torch.from_numpy(array) for array in (tokens, positive, negative))
    initial = model.loss(*batch).item()
    optimizer = torch.optim.Adam(model.parameters(), lr=.02)
    for _ in range(30):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(*batch)
        loss.backward()
        optimizer.step()
    assert model.loss(*batch).item() < initial * .5
    query = histories_for([[0, 1], [0]])
    scores = model.score(query, users)
    assert scores[0, 2] > scores[0, 3]
    path = tmp_path / "sasrec.pt"
    model.save(path)
    restored = SASRec.load(path)
    np.testing.assert_array_equal(restored.score(query, users), scores)
    np.testing.assert_array_equal(restored.recommend(query, users, 3), model.recommend(query, users, 3))
    with pytest.raises(ValueError, match="divisible"):
        replace(config, heads=3)


def test_capped_metrics_do_not_confuse_candidate_oracle_with_recall():
    topk = np.array([[1, 2], [4, 6]])
    candidates = np.array([[1, 2, 3], [4, 5, 6]])
    truth = [np.array([1, 2, 3, 7]), np.array([5])]
    result = evaluate_predictions(topk, candidates, truth)
    assert result["denominator"] == 3
    assert result["hits"] == 2
    assert result["capped_micro_recall"] == pytest.approx(2 / 3)
    assert result["candidate_oracle_capped_recall"] == 1
    assert result["ndcg"] == .5


@pytest.fixture
def cli_data(tmp_path):
    frame = frame_for([[(user * 3 + position) % 22 for position in range(7)] for user in range(6)])
    train = tmp_path / "train.csv"
    frame.to_csv(train, index=False)
    users = tmp_path / "test.csv"
    pd.DataFrame({"user_id": [5, 0, 6]}).to_csv(users, index=False)
    embeddings = tmp_path / "embeddings.npy"
    np.save(embeddings, np.random.default_rng(8).normal(size=(32, 8)).astype(np.float32))
    arguments = [
        "--train", str(train), "--users", str(users), "--embeddings", str(embeddings),
        "--n-users", "7", "--n-items", "32", "--top-k", "3", "--candidate-k", "5",
        "--device", "cpu", "--epochs", "1", "--hidden-dim", "8", "--blocks", "1",
        "--heads", "2", "--maxlen", "6", "--batch-size", "4", "--dropout", "0",
    ]
    return frame, arguments


def execute_cli(command: str, output: Path, arguments: list[str]) -> subprocess.CompletedProcess:
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    return subprocess.run(
        [sys.executable, "-m", "src.new_baselines", command, "--out", str(output), *arguments],
        cwd=Path(__file__).resolve().parents[1], env=environment, capture_output=True, text=True, timeout=90,
    )


def test_cli_evaluate_and_export_use_real_models_and_preserve_outputs(cli_data, tmp_path):
    frame, arguments = cli_data
    validation = tmp_path / "validation"
    result = execute_cli("evaluate", validation, arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    observed, hidden = split(frame, "random", .2, 0)
    histories = Histories.from_df(observed, 7)
    truth = Histories.from_df(hidden, 7).items
    report = json.loads((validation / "comparison.json").read_text())
    for name in ("itemknn", "tgh1", "tgh2", "sasrec"):
        with np.load(validation / name / "predictions.npz") as predictions:
            users, topk, candidates = (predictions[key] for key in ("users", "topk", "candidates"))
        np.testing.assert_array_equal(users, np.arange(7))
        expected_hits = 0
        for user, row in zip(users, topk, strict=True):
            assert len(set(row)) == 3
            assert not set(row).intersection(histories.items[user])
            expected_hits += len(set(row).intersection(truth[user]))
        expected_denominator = sum(min(3, len(items)) for items in truth)
        assert report["results"][name]["hits"] == expected_hits
        assert report["results"][name]["capped_micro_recall"] == pytest.approx(expected_hits / expected_denominator)
        assert candidates.shape == (7, 5)
    deployment = tmp_path / "deployment"
    result = execute_cli("export", deployment, arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    all_histories = Histories.from_df(frame, 7)
    exported = json.loads((deployment / "export.json").read_text())
    for name in ("itemknn", "tgh1", "tgh2", "sasrec"):
        submission = pd.read_csv(deployment / name / "submission.csv")
        assert submission.user_id.tolist() == [5, 0, 6]
        for user, values in zip(submission.user_id, submission.item_id, strict=True):
            items = [int(value) for value in values.split()]
            assert len(set(items)) == 3
            assert all(0 <= item < 32 for item in items)
            assert not set(items).intersection(all_histories.items[user])
        assert "capped_micro_recall" not in exported["results"][name]
    saved = (deployment / "sasrec" / "predictions.npz").read_bytes()
    duplicate = execute_cli("export", deployment, arguments)
    assert duplicate.returncode != 0 and "output already exists" in duplicate.stderr
    assert (deployment / "sasrec" / "predictions.npz").read_bytes() == saved
    assert json.loads((deployment / "status.json").read_text())["status"] == "complete"


def test_cli_held_out_changes_do_not_change_fit_or_predictions(cli_data, tmp_path):
    frame, arguments = cli_data
    parsed = parser().parse_args(["evaluate", "--out", str(tmp_path / "first"), *arguments, "--models", "itemknn"])
    first = run(parsed)
    _, hidden = split(frame, "random", .2, 0)
    changed = frame.copy()
    keys = set(zip(hidden.user_id, hidden.item_id, strict=True))
    for index, row in changed.iterrows():
        if (row.user_id, row.item_id) in keys:
            changed.loc[index, "item_id"] = 30
    changed.to_csv(parsed.train, index=False)
    parsed.out = tmp_path / "second"
    second = run(parsed)
    assert first["observed_sha256"] == second["observed_sha256"]
    assert first["held_out_sha256"] != second["held_out_sha256"]
    with np.load(tmp_path / "first/itemknn/predictions.npz") as left, np.load(tmp_path / "second/itemknn/predictions.npz") as right:
        np.testing.assert_array_equal(left["topk"], right["topk"])
        np.testing.assert_array_equal(left["candidates"], right["candidates"])


def test_cli_embedding_shape_error_does_not_create_output(cli_data, tmp_path):
    _, arguments = cli_data
    parsed = parser().parse_args(["evaluate", "--out", str(tmp_path / "invalid"), *arguments, "--models", "tgh1"])
    np.save(parsed.embeddings, np.ones((3, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="32 rows"):
        run(parsed)
    assert not parsed.out.exists()
