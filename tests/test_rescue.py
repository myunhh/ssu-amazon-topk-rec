import numpy as np
import scipy.sparse as sp

from src.push_rescue import transformed
from src.rescue_features import NAMES, choose_unseen, summarize


def test_retrieval_seen_mask_and_stable_ties():
    scores = np.array([[4, 3, 3, 2], [0, 7, 6, 5]], dtype=np.float32)
    seen = sp.csr_matrix(([1, 1], ([0, 1], [0, 1])), shape=scores.shape)
    np.testing.assert_array_equal(choose_unseen(scores, seen, 2), [[1, 2], [2, 3]])
    np.testing.assert_array_equal(scores, [[4, 3, 3, 2], [0, 7, 6, 5]])


def test_history_summary_and_runtime_root_metadata():
    similarity = np.array([[0.2, 0.8], [0.4, 0.6]], dtype=np.float32)
    summary = summarize(similarity, np.array([1, 5]))
    np.testing.assert_allclose(summary, [[0.8, 0.5, 0.5, 0.8], [0.6, 0.5, 0.5, 0.6]])
    values = np.ones((2, len(NAMES)), dtype=np.float32)
    values[:, NAMES.index("item_logpop")] = np.log1p([10, 20])
    values[:, NAMES.index("user_len")] = [15, 30]
    values[:, NAMES.index("meta_avg_rating")] = np.nan
    metadata = np.array([[2, 3], [4, 5]], dtype=np.float32)
    result = transformed(values, np.array([1, 0]), metadata, True)
    np.testing.assert_allclose(result[:, NAMES.index("meta_avg_rating")], [4, 2])
    np.testing.assert_allclose(result[:, NAMES.index("meta_log_nrating")], [5, 3])
    np.testing.assert_allclose(result[:, NAMES.index("item_logpop")], np.log1p([8, 16]))
    np.testing.assert_allclose(result[:, NAMES.index("user_len")], [12, 24])
    assert np.isnan(values[:, NAMES.index("meta_avg_rating")]).all()
