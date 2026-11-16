import numpy as np

from src.context_sampling import sample_rows


def test_sampling_keeps_all_positives_and_corrects_negative_inclusion_probability():
    labels = np.zeros(100_000, dtype=np.float32)
    labels[::997] = 1
    rows, weights = sample_rows(labels, 42)
    repeated_rows, repeated_weights = sample_rows(labels, 42)
    np.testing.assert_array_equal(rows, repeated_rows)
    np.testing.assert_array_equal(weights, repeated_weights)
    assert np.isin(np.flatnonzero(labels), rows).all()
    np.testing.assert_array_equal(weights[labels[rows] > 0], 1)
    np.testing.assert_array_equal(weights[labels[rows] == 0], 5)
    assert abs(float(weights.sum()) / len(labels) - 1) < 0.03
    assert np.all(np.diff(rows) > 0)
