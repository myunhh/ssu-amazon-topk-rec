from pathlib import Path

import numpy as np
import pytest
import torch

from src.data import Histories, data_dir
from src.gpu import worlds
from src.gpu.emit import blocks
from src.gpu.factors import Factors, load_seed, save_seed
from src.gpu.train_frozen import export

NOID = Path("runs/leaderboard_push_20261114/fashion/attention_noid")
CHECKPOINT = NOID / "seed0/g1/selected.pt"
REFERENCE = NOID / "features_seed0/g1/X.npy"
USERS = 512
CPU = torch.device("cpu")

pytestmark = pytest.mark.skipif(
    not (CHECKPOINT.exists() and REFERENCE.exists() and (data_dir() / "train.csv").exists()),
    reason="reference NoID artifacts or competition data absent")


@pytest.fixture(scope="module")
def reference():
    sim_deploy = pytest.importorskip("src.sim_deploy")
    noid = pytest.importorskip("src.fashion_noid")
    attention = pytest.importorskip("src.fashion_attention")
    frame = sim_deploy.fpath("g1")
    if not ((frame / "user.npy").exists() and (frame / "item.npy").exists()):
        pytest.skip("g1 candidate frame absent")
    users, items = (np.load(frame / f"{part}.npy", mmap_mode="r") for part in ("user", "item"))
    model = noid.semantic_model(attention.normalized_features())
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["model"])
    observed, _ = worlds.data_world("g1")
    history = Histories.from_df(observed)
    arrays = export(model, history, np.arange(USERS))
    rows = int(np.searchsorted(users, USERS))
    return {"arrays": arrays, "matrix": history.csr(), "users": users, "items": items,
            "expected": np.asarray(np.load(REFERENCE, mmap_mode="r")[:rows])}


def emitted(reference, factors: list[Factors]) -> np.ndarray:
    values = [block for *_, block, _ in blocks(factors, reference["matrix"], reference["users"], reference["items"], 0, USERS)]
    return np.concatenate(values)


def test_float16_factors_reproduce_the_original_features(reference, tmp_path):
    save_seed(tmp_path / "seed0.npz", *reference["arrays"])
    got, want = emitted(reference, [load_seed(tmp_path / "seed0.npz", CPU)]), reference["expected"]
    assert got.shape == want.shape
    assert np.abs(got[:, 0] - want[:, 0]).max() < 2e-2
    assert np.abs(got[:, 2] - want[:, 2]).max() < 2e-2
    positive = want[:, 3] > 1e-6
    assert (np.abs(got[positive, 3] - want[positive, 3]) / want[positive, 3]).max() < 5e-2
    displacement = np.abs(got[:, 1] - want[:, 1])
    assert np.median(displacement) == 0 and np.percentile(displacement, 99) <= 3


def test_float32_factors_reproduce_the_original_features(reference):
    got, want = emitted(reference, [Factors.from_arrays(*reference["arrays"], CPU)]), reference["expected"]
    assert np.abs(got[:, 0] - want[:, 0]).max() < 1e-4
    assert np.abs(got[:, 2] - want[:, 2]).max() < 1e-4
    assert np.abs(got[:, 3] - want[:, 3]).max() < 1e-6
    assert np.abs(got[:, 1] - want[:, 1]).max() <= 1
