import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.gpu import ordering as O
from src.gpu import worlds


def columns(pairs):
    return np.asarray(pairs, dtype=np.int32).reshape(-1, 2).T


def index_for(sequence, observed, mode="observed", reference_rows=None, n_users=41, n_items=16):
    return O.make_index(*columns(sequence), *columns(observed), mode,
                        len(sequence) if reference_rows is None else reference_rows, n_users, n_items)


@pytest.mark.parametrize("mode", O.MODES)
def test_features_match_brute_force_with_edges_and_missing_users(mode):
    rng = np.random.default_rng(5)
    sequence = [(int(u), int(i)) for u in rng.permutation(40) for i in rng.choice(15, 3, replace=False)]
    observed = [pair for j, pair in enumerate(sequence) if j % 4 != 0 and pair[0] != 39]
    index = index_for(sequence, observed, mode)
    queries = [(u, i) for u in range(41) for i in range(16) if (u, i) not in set(observed)]
    actual = O.feature_values(index, *columns(queries))
    expected = []
    for user, item in queries:
        rank = int(index.rank[user])
        if rank == -1:
            expected.append([0.0] * len(O.NAMES))
            continue
        distances = [abs(rank - int(index.rank[other])) for other, held_item in observed if held_item == item and other != user]
        row = []
        for radius in O.RADII:
            neighbors = sum(other != user and abs(int(other_rank) - rank) <= radius
                            for other, other_rank in enumerate(index.rank) if other_rank >= 0)
            row.append(sum(distance <= radius for distance in distances) / (neighbors * index.density) if neighbors else 0.0)
        row.append(1 / min(distances) if distances else 0.0)
        expected.append(row)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=0)
    assert np.all(actual[np.asarray([u >= 39 for u, _ in queries])] == 0)
    assert np.all(actual[np.asarray([i == 15 for _, i in queries])] == 0)


def test_hidden_rows_cannot_affect_rank_or_features():
    observed = [(2, 0), (0, 1), (1, 0), (2, 2)]
    hidden = [(0, 3), (3, 1), (2, 3)]
    a = hidden[:1] + observed[:2] + hidden[1:] + observed[2:]
    b = hidden[::-1] + observed
    queries = columns([(0, 0), (1, 1), (2, 1), (3, 0)])
    reference_rows = len(observed) + len(hidden)
    outputs = []
    for sequence in (a, b, observed):
        index = index_for(sequence, observed, reference_rows=reference_rows)
        assert index.rank[:4].tolist() == [1, 2, 0, -1]
        outputs.append(O.feature_values(index, *queries))
    assert np.array_equal(outputs[0], outputs[1]) and np.array_equal(outputs[0], outputs[2])


def test_first_observed_block_controls_split_user_rank():
    sequence = [(2, 0), (0, 0), (1, 1), (2, 2)]
    observed = sequence[1:]
    index = index_for(sequence, observed)
    assert index.rank[:3].tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="observed user/item"):
        O.feature_values(index, *columns([(2, 2)]))
    assert O.feature_values(index, *columns([(2, 1)]))[0, -1] == 1.0


def test_shuffle_is_independent_of_file_order_and_stable_when_users_are_missing():
    sequence = [(u, 0) for u in range(30)]
    first = index_for(sequence, sequence, "shuffled")
    second = index_for(sequence[::-1], sequence, "shuffled")
    assert np.array_equal(first.rank, second.rank)
    assert not np.array_equal(first.rank, index_for(sequence, sequence).rank)
    fewer = sequence[:15]
    subset = index_for(sequence, fewer, "shuffled")
    expected = sorted(range(15), key=lambda u: first.rank[u])
    assert sorted(range(15), key=lambda u: subset.rank[u]) == expected


def test_no_neighbors_and_empty_observations_return_zero():
    sequence = [(0, 0), (0, 1)]
    for observed in (sequence, []):
        index = index_for(sequence, observed)
        assert np.array_equal(O.feature_values(index, *columns([(0, 3), (1, 0)])), np.zeros((2, len(O.NAMES))))


@pytest.mark.parametrize("observed", [[(0, 0), (0, 0)], [(0, 2)]])
def test_inconsistent_observed_pairs_are_rejected(observed):
    with pytest.raises(ValueError, match="duplicate|missing"):
        index_for([(0, 0), (1, 1)], observed)


def test_candidate_boundary_validation():
    index = index_for([(0, 0)], [(0, 0)])
    for users, items in ((np.array([41]), np.array([0])), (np.array([0]), np.array([-1])),
                         (np.array([0.5]), np.array([0])), (np.array([0]), np.array([1, 2]))):
        with pytest.raises(ValueError, match="candidate"):
            O.feature_values(index, users, items)


@pytest.fixture
def fixture_world(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = Path("data")
    data.mkdir()
    sequence = [(4, 0), (4, 1), (1, 0), (1, 2), (3, 3), (3, 0), (0, 4), (0, 1), (2, 2), (2, 0)]
    observed, truth = sequence[::2], sequence[1::2]
    review_path = data / "train_reviews.jsonl"
    review_path.write_text("".join(json.dumps({"user_id": u, "item_id": i, "text": "unused"}) + "\n" for u, i in sequence))
    full = pd.DataFrame(sequence, columns=["user_id", "item_id"])
    full.to_csv(data / "train.csv", index=False)
    train_sha = worlds.digest(data / "train.csv")
    pair_sha = hashlib.sha256(np.sort(worlds.keys(*columns(sequence))).astype("<i8").tobytes()).hexdigest()
    world_id = {"train_csv_sha256": train_sha, "observed_keys_sha256": pair_sha, "world": "synthetic"}
    lock = Path("ordering.lock.json")
    lock.write_text(json.dumps({"file": review_path.name, "sha256": worlds.digest(review_path), "bytes": review_path.stat().st_size,
                                "rows": len(sequence), "users": 5}))
    monkeypatch.setattr(O, "LOCK", lock)
    monkeypatch.setattr(O, "data_dir", lambda: data)
    monkeypatch.setattr(worlds, "verify", lambda world: world_id)
    frames = {"s0": Path("frames/s0"), "test": Path("frames/test")}
    monkeypatch.setattr(O, "FRAMES", frames)
    monkeypatch.setattr(O, "CHUNK", 2)
    observed_df, truth_df = (pd.DataFrame(pairs, columns=full.columns) for pairs in (observed, truth))
    monkeypatch.setattr(worlds, "data_world", lambda world: (observed_df, truth_df) if world == "s0" else (full, None))
    candidates = [(0, 0), (0, 1), (1, 2), (2, 0), (3, 0)]
    frame = frames["s0"]
    frame.mkdir(parents=True)
    for name, values in zip(("user", "item"), columns(candidates)):
        np.save(frame / f"{name}.npy", values)
    return review_path, frame, candidates


def test_verify_rejects_reordered_identical_pair_set(fixture_world):
    path, _, _ = fixture_world
    reviews = O.verify_reviews()
    assert reviews.user.tolist() == [4, 4, 1, 1, 3, 3, 0, 0, 2, 2]
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[2:] + lines[:2]))
    with pytest.raises(ValueError, match="byte order"):
        O.verify_reviews()


def test_verify_rejects_another_train_pair_population(fixture_world, monkeypatch):
    monkeypatch.setattr(worlds, "verify", lambda world: {"observed_keys_sha256": "wrong"})
    with pytest.raises(ValueError, match="review pairs differ"):
        O.verify_reviews()


@pytest.mark.parametrize("mode", O.MODES)
def test_build_publishes_aligned_features_and_reuses_intact_cache(fixture_world, mode):
    _, frame, candidates = fixture_world
    reviews = O.verify_reviews()
    target = O.build(reviews, "s0", mode)
    saved = json.loads((target.parent / "manifest.json").read_text())
    expected = O.feature_values(O.world_index(reviews, "s0", mode), *columns(candidates))
    assert np.array_equal(np.load(target), expected)
    assert saved["identity"]["inputs"] == {str(frame / f"{name}.npy"): worlds.digest(frame / f"{name}.npy") for name in ("user", "item")}
    assert saved["sha256"] == worlds.digest(target)
    before = target.stat().st_mtime_ns
    O.build(reviews, "s0", mode)
    assert target.stat().st_mtime_ns == before
    changed = np.load(target)
    changed[0, 0] += 1
    np.save(target, changed)
    with pytest.raises(ValueError, match="changed ordering"):
        O.build(reviews, "s0", mode)


def test_changed_candidate_alignment_is_rejected(fixture_world):
    _, frame, _ = fixture_world
    reviews = O.verify_reviews()
    O.build(reviews, "s0", "observed")
    path = frame / "item.npy"
    np.save(path, np.load(path)[::-1])
    with pytest.raises(ValueError, match="changed ordering"):
        O.build(reviews, "s0", "observed")


def test_probe_separates_coverage_from_candidate_precision(fixture_world):
    report = O.probe(O.verify_reviews(), "s0", "observed")
    assert report["buckets"]["2"] == {"candidate_rows": 1, "candidate_positives": 0, "precision": 0.0,
                                       "heldout_pairs": 0, "outside_candidates": 0}
    assert report["buckets"]["none"] == {"candidate_rows": 1, "candidate_positives": 1, "precision": 1.0,
                                          "heldout_pairs": 2, "outside_candidates": 1}
    assert report["buckets"]["1"]["candidate_positives"] == 1
    assert report["buckets"]["3-8"]["candidate_positives"] == 2
    with pytest.raises(ValueError, match="no held-out"):
        O.probe(O.verify_reviews(), "test", "observed")
