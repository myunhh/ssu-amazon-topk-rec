import numpy as np
import scipy.sparse as sp

from src.neighbor_features import neighborhood, truncate


def test_neighbor_weights_match_dense_idf_cosine_with_overlap_shrinkage():
    matrix = sp.csr_matrix([[1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=np.float32)
    dense = matrix.toarray()
    weighted = dense * np.sqrt(np.log(5 / (dense.sum(0) + 1)))
    weighted /= np.maximum(np.linalg.norm(weighted, axis=1, keepdims=True), 1e-8)
    common = dense @ dense.T
    expected = (weighted @ weighted.T) * common / (common + 5)
    np.fill_diagonal(expected, 0)
    graph = neighborhood(matrix, maximum=3)
    np.testing.assert_allclose(graph.toarray(), expected, atol=1e-7)
    nearest = truncate(graph, 1).toarray()
    assert np.count_nonzero(nearest[3]) == 0
    for user in range(3):
        chosen = expected[user].argmax()
        np.testing.assert_allclose(nearest[user, chosen], expected[user, chosen] ** 2, atol=1e-7)
        assert np.count_nonzero(nearest[user]) == 1
