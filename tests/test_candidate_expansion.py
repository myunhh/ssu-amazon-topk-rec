import numpy as np

from src.candidate_expansion import keys, membership


def test_membership_handles_catalog_boundaries_and_empty_truth():
    query = np.array([[0, 4, 5], [7, 12, 13]])
    truth = np.array([4, 7, 12])
    np.testing.assert_array_equal(membership(truth, query), [[False, True, False], [True, True, False]])
    assert not membership(np.array([], dtype=np.int64), query).any()


def test_candidate_identity_distinguishes_users_and_broadcasts():
    users = np.array([0, 36042], dtype=np.int32)[:, None]
    items = np.array([[0, 19546], [0, 19546]], dtype=np.int32)
    encoded = keys(users, items)
    assert encoded.dtype == np.int64
    assert len(np.unique(encoded)) == 4
    np.testing.assert_array_equal(membership(np.sort(encoded.ravel()), encoded), np.ones((2, 2), dtype=bool))
