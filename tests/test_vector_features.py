import numpy as np
import scipy.sparse as sp

from src.vector_features import unseen_ranks


def test_rank_excludes_observed_items_and_breaks_ties_by_item_order():
    scores = np.array([[100, 3, 3, 2], [3, 8, 1, 3]], dtype=np.float32)
    original = scores.copy()
    seen = sp.csr_matrix(([1, 1], ([0, 1], [0, 1])), shape=scores.shape)
    np.testing.assert_array_equal(unseen_ranks(scores, seen), [[3, 0, 1, 2], [0, 3, 2, 1]])
    np.testing.assert_array_equal(scores, original)
