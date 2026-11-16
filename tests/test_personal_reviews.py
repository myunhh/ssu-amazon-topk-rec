import numpy as np
import pytest

from src.personal_reviews import review_indices, similarity_features


def test_review_alignment_excludes_unobserved_rows():
    keys = np.array([17, 6, 24, 11])
    observed = np.array([11, 6])
    index = review_indices(observed, keys)
    embeddings = np.arange(8).reshape(4, 2).astype(float)
    selected = embeddings[index].copy()
    embeddings[[0, 2]] = 10000
    np.testing.assert_array_equal(embeddings[index], selected)
    np.testing.assert_array_equal(keys[index], observed)
    with pytest.raises(ValueError, match="missing"):
        review_indices(np.array([40]), keys)
    with pytest.raises(ValueError, match="duplicate"):
        review_indices(observed, np.array([6, 6, 11]))


def test_personal_similarity_uses_only_high_ratings_for_positive_mean():
    candidates = np.array([[1, 0], [0, 1]], dtype=np.float32)
    reviews = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    result = similarity_features(candidates, reviews, np.array([5, 2, 1]))
    np.testing.assert_allclose(result[:, 0], [1, 1])
    np.testing.assert_allclose(result[:, 1], [0, 1 / 3])
    np.testing.assert_allclose(result[:, 2], result[:, 1])
    np.testing.assert_allclose(result[:, 3], [1, 0])
