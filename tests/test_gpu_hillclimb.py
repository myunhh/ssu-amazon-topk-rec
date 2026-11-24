from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import xgboost as xgb

from src.gpu import hillclimb as H


class Frame:
    def __init__(self, world, users, values, labels):
        self.world = world
        self.user = np.asarray(users, dtype=np.int32)
        self.X = np.asarray(values, dtype=np.float32)
        self.label = np.asarray(labels, dtype=np.float32)

    def values(self, rows, metadata, count_fix):
        return self.X[rows]


def test_complete_queries_remain_separate_across_worlds_and_batches():
    users = np.repeat(np.arange(4), 8)
    values = np.column_stack((np.tile(np.arange(8), 4), users)).astype(np.float32)
    labels = (values[:, 0] == 7).astype(np.float32)
    frames = [Frame(name, users, values, labels) for name in ("g1", "g2")]
    iterator = H.GroupedIterator(frames, np.empty((0, 2)), ["quality", "context"], chunk=5)
    batches = []
    while iterator.next(lambda **data: batches.append(data)):
        pass
    assert len(batches) == 8
    assert all(len(np.unique(batch["qid"])) == 1 and len(batch["label"]) == 8 for batch in batches)
    assert len(np.unique(np.concatenate([batch["qid"] for batch in batches]))) == 8
    assert np.array_equal(np.concatenate([batch["label"] for batch in batches]), np.tile(labels, 2))
    iterator.reset()
    matrix = xgb.QuantileDMatrix(iterator, max_bin=16, nthread=1)
    assert np.array_equal(matrix.get_uint_info("group_ptr"), np.arange(0, 65, 8))
    model = xgb.train({"objective": "rank:pairwise", "tree_method": "hist", "max_bin": 16,
                       "max_depth": 2, "eta": 0.3, "nthread": 1,
                       "lambdarank_pair_method": "topk", "lambdarank_num_pair_per_sample": 4},
                      matrix, num_boost_round=20)
    predictions = model.inplace_predict(values).reshape(4, 8)
    assert np.array_equal(predictions.argmax(axis=1), np.full(4, 7))


@pytest.mark.parametrize("users,labels", [([1, 0], [0, 1]), ([0, 1], [0, 2]), ([], [])])
def test_invalid_query_data_is_rejected(users, labels):
    frame = Frame("g1", users, np.zeros((len(users), 2)), labels)
    with pytest.raises(ValueError):
        H.GroupedIterator([frame], np.empty((0, 2)), ["a", "b"])


def test_rank_blend_preserves_each_users_probability_values_and_ignores_score_units():
    users = np.array([0, 0, 0, 1, 1, 1])
    values = np.array([0.1, 0.4, 0.9, 0.05, 0.3, 0.8])
    scores = np.array([3.0, 2.0, 1.0, -1.0, -1.0, -3.0])
    anchor = H.RankAnchor(values, users)
    assert np.array_equal(anchor.blend(anchor.ranks(scores), 0), values)
    blended = anchor.blend(anchor.ranks(scores), 0.75)
    assert not np.array_equal(blended, values)
    assert np.array_equal(blended, anchor.blend(anchor.ranks(scores * 3 + 19), 0.75))
    for user in (0, 1):
        assert np.array_equal(np.sort(blended[users == user]), np.sort(values[users == user]))
    assert np.array_equal(anchor.blend(anchor.ranks(np.zeros(6)), 0.5), values)
    with pytest.raises(ValueError, match="relevance"):
        anchor.ranks(np.array([np.nan] * 6))


def test_order_blocks_never_cross_tuning_and_confirmation():
    rank = np.random.default_rng(3).permutation(1024)
    tune, blocks = H.partitions(rank)
    assert tune.any() and (~tune).any()
    assert np.array_equal(tune, H.partitions(rank)[0])
    for block in np.unique(blocks):
        assert len(np.unique(tune[blocks == block])) == 1
    with pytest.raises(ValueError, match="rank every user"):
        H.partitions(np.zeros(1024, dtype=int))


def test_metric_keeps_out_of_candidate_positives_in_denominator():
    hits = np.array([2, 0, 1])
    den = np.array([20, 4, 3])
    assert H.metric(hits, den) == {"hits": 3, "denominator": 27, "recall": 3 / 27}
    assert H.metric(hits, den, np.array([True, True, False]))["denominator"] == 24
    with pytest.raises(ValueError, match="hit counts"):
        H.metric(np.array([21, 0, 1]), den)


def test_tuning_evaluation_never_reads_confirmation_labels(monkeypatch):
    monkeypatch.setattr(H.B, "N_USERS", 4)
    monkeypatch.setattr(H.R, "N_ITEMS", 2)
    monkeypatch.setattr(H.stack, "outer_eval", lambda: {"expected": np.ones(2)})
    frame = SimpleNamespace(user=np.repeat(np.arange(4), 2), item=np.tile([0, 1], 4),
                            label=np.tile([0.0, 1.0], 4))
    tune = np.array([True, False, True, False])
    raw = np.tile([0.2, 0.8], 4)
    first = H.evaluate(raw, frame, tune)
    frame.label[~tune[frame.user]] = 10000
    second = H.evaluate(raw, frame, tune)
    assert np.array_equal(first, second)
    assert np.array_equal(first, [1, 0, 1, 0])


def test_selection_uses_fixed_margin_and_tie_breaks():
    cats = [{"cat_fraction": c, "metric": {"hits": 100}} for c in H.CAT_FRACTIONS]
    assert H.choose_cat(cats) == 0.5
    rows = [{"arm": arm, "alpha": alpha, "metric": {"hits": 110}, "confirmation_hits": 999999}
            for arm in H.ARMS for alpha in H.ALPHAS]
    assert H.choose_ranking(rows, 100, 0.5) == {"arm": "pair", "alpha": 0.1, "cat_fraction": 0.5}
    assert H.choose_ranking(rows, 101, 0.5) == {"arm": "anchor", "alpha": 0.0, "cat_fraction": 0.5}


def test_promotion_requires_total_confirmation_parity_and_seed_gains():
    base = np.full(200, 4)
    confirm = np.arange(200) < 80
    candidate = base.copy()
    candidate[:60] += 1
    assert H.promotion_gates(candidate, base, confirm, [candidate] * 3)["promote"]
    insufficient = base.copy()
    insufficient[:49] += 1
    assert not H.promotion_gates(insufficient, base, confirm, [insufficient] * 3)["passed"]["total"]
    insufficient = base.copy()
    insufficient[:14] += 1
    insufficient[80:140] += 1
    assert not H.promotion_gates(insufficient, base, confirm, [insufficient] * 3)["passed"]["confirmation"]
    negative_odd = base.copy()
    negative_odd[:80:2] += 2
    negative_odd[1] -= 1
    assert not H.promotion_gates(negative_odd, base, confirm, [negative_odd] * 3)["passed"]["confirmation_parity"]
    bad_seed = base.copy()
    bad_seed[:11] -= 1
    assert not H.promotion_gates(candidate, base, confirm, [candidate, bad_seed, candidate])["passed"]["seeds"]


def test_receipts_reject_tampered_predictions_and_existing_different_output(tmp_path):
    values = np.array([0.1, 0.2])
    path = tmp_path / "predictions.npy"
    checksum = H.array_once(path, values)
    assert H.array_once(path, values) == checksum
    with pytest.raises(ValueError, match="immutable predictions"):
        H.array_once(path, values + 0.1)
    H.seal(tmp_path, (path.name,))
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="sealed artifact"):
        H.verify_receipt(tmp_path)
    setting = tmp_path / "spec.json"
    H.write_once(setting, {"rounds": 10})
    with pytest.raises(ValueError, match="immutable artifact"):
        H.write_once(setting, {"rounds": 20})


def test_export_permission_requires_passed_and_unchanged_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "ROOT", tmp_path)
    H.write_once(tmp_path / "protocol.json", {"fixture": "protocol"})
    H.write_once(tmp_path / "source.json", {"fixture": "source"})
    frozen = {"selection": {"arm": "anchor", "alpha": 0, "cat_fraction": 0.25},
              "protocol_sha256": H.worlds.digest(tmp_path / "protocol.json"),
              "source_sha256": H.worlds.digest(tmp_path / "source.json")}
    H.write_once(tmp_path / "selection_frozen.json", frozen)
    directory = tmp_path / "confirmation"
    H.write_once(directory / "comparison.json", {"promote": False, "passed": {"total": False}})
    H.seal(directory, ("comparison.json",), selection_frozen_sha256=H.worlds.digest(tmp_path / "selection_frozen.json"))
    with pytest.raises(ValueError, match="not_promoted"):
        H.require_promotion()
    (directory / "comparison.json").write_text('{"promote": true, "passed": {"total": true}}')
    with pytest.raises(ValueError, match="sealed artifact"):
        H.require_promotion()
