import numpy as np

from src.launch_features import parse_day, user_features


def test_date_units_and_missing():
    assert parse_day("January 1, 1970") == (0.0, True)
    assert parse_day("\u200e January 2, 1970") == (1.0, True)
    assert parse_day("February 29, 2020")[1]
    assert parse_day("February 29, 2021") == (0.0, False)
    assert parse_day(None) == (0.0, False)


def test_activity_boundaries_and_missing_listing():
    actual = user_features(np.array([9., 20., 31., 0.]), np.array([True, True, True, False]),
                           np.array([10., 20., 30.]), np.array([10., 25., np.inf, 15.]), np.array([0., .25, 1., .5]))
    expected = np.array([[1, -1, -21, -11, 1, 1, 1, 0],
                         [1, 10, -10, 0, 0, 2 / 3, 5, .25],
                         [1, 21, 1, 11, 1, 0, 0, 1],
                         [0, 0, 0, 0, 0, 0, 0, 0]])
    np.testing.assert_allclose(actual, expected, atol=1e-7)
