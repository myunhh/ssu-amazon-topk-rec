import numpy as np
import pandas as pd

from src import world_rerank as module


def test_root_metadata_uses_only_supplied_rows(monkeypatch):
    monkeypatch.setattr(module, "N_ITEMS", 3)
    observed = pd.DataFrame({"item_id": [0, 0, 1], "rating": [1, 5, 4]})
    metadata = module.root_metadata(observed)
    np.testing.assert_allclose(metadata[:2, 0], [3, 4])
    np.testing.assert_allclose(metadata[:, 1], np.log1p([2, 1, 0]))
    assert np.isnan(metadata[2, 0])


def test_metadata_override_preserves_other_features_and_input():
    values = np.arange(2 * len(module.S.FEATS), dtype=np.float32).reshape(2, -1)
    before = values.copy()
    metadata = np.array([[2.5, 1.1], [4.5, 2.1]], dtype=np.float32)
    actual = module.apply_metadata(values, np.array([1, 0]), metadata)
    columns = [module.S.FEATS.index(name) for name in ("meta_avg_rating", "meta_log_nrating")]
    np.testing.assert_array_equal(actual[:, columns], metadata[[1, 0]])
    keep = np.ones(values.shape[1], dtype=bool)
    keep[columns] = False
    np.testing.assert_array_equal(actual[:, keep], before[:, keep])
    np.testing.assert_array_equal(values, before)
