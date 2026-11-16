import numpy as np
import pytest

from src import push_runner as module


def test_changed_root_metadata_is_rejected_before_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(module.W, "OUT", tmp_path)
    path = tmp_path / "root_fixed_none" / "validation" / "root_metadata.npy"
    path.parent.mkdir(parents=True)
    old = np.array([[3.0, 1.0]], dtype=np.float32)
    np.save(path, old)
    monkeypatch.setattr(module.B, "split0", lambda: (None, None))
    monkeypatch.setattr(module.W, "root_metadata", lambda frame: np.array([[4.0, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="refusing to overwrite"):
        module.safe_run("none", False, "root", [0], False)
    np.testing.assert_array_equal(np.load(path), old)
