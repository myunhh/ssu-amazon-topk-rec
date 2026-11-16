import numpy as np
import scipy.sparse as sp

from src import slim_rerank as module


def test_cached_slim_ranks_exclude_seen_items(tmp_path, monkeypatch):
    root = tmp_path / "experiment"
    base = tmp_path / "base"
    base.mkdir()
    user = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    item = np.array([1, 2, 3, 0, 2, 3], dtype=np.int32)
    np.save(base / "user.npy", user)
    np.save(base / "item.npy", item)
    X = sp.csr_matrix([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    W = sp.csr_matrix([[0, 0, 10, 5], [5, 0, 0, 10], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
    weights = root / "g1" / module.CONFIG / "weights.npz"
    weights.parent.mkdir(parents=True)
    sp.save_npz(weights, W)
    monkeypatch.setattr(module, "OUT", root)
    monkeypatch.setattr(module, "N_USERS", 2)
    monkeypatch.setattr(module, "fit", lambda world, config: (X, W))
    monkeypatch.setattr(module.S, "fpath", lambda world: base)
    actual = np.load(module.features("g1"))
    np.testing.assert_array_equal(actual[:, 1], [2, 0, 1, 1, 2, 0])
    np.testing.assert_array_equal(actual[:, 2], [0, 10, 5, 5, 0, 10])
    assert np.isfinite(actual).all()
