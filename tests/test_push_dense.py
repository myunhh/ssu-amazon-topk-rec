import numpy as np
import pytest

from src.push_dense import MISSING, impute


def test_imputation_preserves_finite_values_and_source():
    values = np.array([[np.nan, -2, 0], [1, 5, np.nan]], dtype=np.float32)
    result = impute(values)
    np.testing.assert_array_equal(result, [[MISSING, -2, 0], [1, 5, MISSING]])
    assert np.isnan(values[0, 0]) and np.isnan(values[1, 2])
    assert result.dtype == np.float32
    with pytest.raises(ValueError, match="infinite"):
        impute(np.array([[np.inf]], dtype=np.float32))
