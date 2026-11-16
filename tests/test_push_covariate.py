import numpy as np
import pytest

from src.push_covariate import bounded_weights


def test_density_weights_preserve_mass_and_bound_relative_ratios():
    original = np.array([1., 5., 1., 5.], dtype=np.float32)
    actual = bounded_weights(np.array([0., 1., .5, .5]), original)
    np.testing.assert_allclose(actual.sum(), original.sum(), rtol=1e-6)
    multiplier = actual / original
    np.testing.assert_allclose(multiplier / multiplier[2], [.5, 2., 1., 1.], rtol=1e-6)
    assert np.isfinite(actual).all() and (actual > 0).all()


def test_density_weights_reject_invalid_input():
    with pytest.raises(ValueError):
        bounded_weights(np.array([np.nan]), np.array([1.]))
