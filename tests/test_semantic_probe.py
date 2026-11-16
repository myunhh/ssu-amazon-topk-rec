import numpy as np
import scipy.sparse as sp

from src.semantic_probe import unseen_moments


def test_analytic_unseen_moments_match_full_catalog_scores():
    random = np.random.default_rng(4)
    users, items = random.normal(size=(3, 5)), random.normal(size=(7, 5))
    observed = sp.csr_matrix(([1, 1, 1], ([0, 0, 1], [2, 5, 0])), shape=(3, 7))
    mean, deviation = unseen_moments(users, items, observed)
    scores = users @ items.T
    scores[observed.toarray().astype(bool)] = np.nan
    np.testing.assert_allclose(mean, np.nanmean(scores, axis=1))
    np.testing.assert_allclose(deviation, np.nanstd(scores, axis=1) + 1e-6)
