import numpy as np
import pytest

from src.context_features import DAY_MS, DailyActivity
from src.temporal_support import weighted_activity


def test_temporal_support_uses_candidate_weights_and_inclusive_windows():
    activity = DailyActivity.build(
        np.array([2, 2, 2, 3, 3, 4]),
        np.array([0, 7, 8, 100, 107, 50]) * DAY_MS,
        5,
    )
    candidates = np.array([2, 3, 2, 4])
    times = np.array([0, 100]) * DAY_MS
    support = np.array([[3, -1], [0, 2], [-1, 0], [1, 1]], dtype=np.float32)
    actual = weighted_activity(activity, candidates, times, support)
    first = np.log1p((2 + 10 / 3) / 13 / (1 / 3))
    second = np.log1p((2 + 10 / 3) / 12 / (1 / 3))
    prior_only = np.log1p(10 / 11)
    np.testing.assert_allclose(actual[:, :2], [
        [first, first], [second, second], [0, 0], [prior_only, prior_only / 2],
    ], rtol=1e-6)
    np.testing.assert_array_equal(actual[2], np.zeros(6))
    np.testing.assert_allclose(
        weighted_activity(activity, candidates, times[::-1], support[:, ::-1]), actual,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        weighted_activity(activity, candidates, times, 7 * support), actual, rtol=1e-6,
    )


def test_temporal_support_rejects_misaligned_history_weights():
    activity = DailyActivity.build(np.array([0]), np.array([0]), 1)
    with pytest.raises(ValueError, match="align"):
        weighted_activity(activity, np.array([0]), np.array([0]), np.ones((1, 2)))
