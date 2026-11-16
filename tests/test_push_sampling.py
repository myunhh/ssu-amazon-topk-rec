import numpy as np

from src.push_sampling import hard_sample


def test_hard_sampling_keeps_positives_and_boundary_competitors_with_inverse_weights():
    labels = np.zeros(1000, dtype=np.uint8)
    labels[[5, 400, 950]] = 1
    rank = np.arange(1000, dtype=np.float32)
    rows, weights = hard_sample(labels, rank, 7)
    assert set(np.flatnonzero(labels)).issubset(rows)
    assert set(range(61)).issubset(rows)
    forced = (labels[rows] > 0) | (rank[rows] <= 60)
    np.testing.assert_array_equal(weights[forced], 1)
    np.testing.assert_array_equal(weights[~forced], 10)
    assert 40 < np.count_nonzero(~forced) < 150
    assert (np.diff(rows) > 0).all()
