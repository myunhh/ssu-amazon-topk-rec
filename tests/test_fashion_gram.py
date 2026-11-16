import numpy as np

from src.fashion_gram import image_gram


def test_missing_image_cannot_gain_a_mean_centering_edge():
    vectors = np.array([[1, 0], [0, 1], [0, 0]], dtype=np.float32)
    available = np.array([True, True, False])
    result = image_gram(vectors, available, 2)
    np.testing.assert_allclose(result, np.diag([1, 1, 0]), atol=1e-6)
    np.testing.assert_array_equal(image_gram(vectors, np.zeros(3, dtype=bool), 2), np.zeros((3, 3)))
    perm = np.array([2, 0, 1])
    np.testing.assert_allclose(image_gram(vectors[perm], available[perm], 2), result[np.ix_(perm, perm)])
