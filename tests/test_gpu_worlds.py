import json

import pandas as pd
import pytest

from src.data import data_dir
from src.gpu import worlds

needs_data = pytest.mark.skipif(not (data_dir() / "train.csv").exists(), reason="competition data absent")
OBSERVED_ROWS = {"g1": 394462, "g2": 394462, "g3": 394462, "s0": 492171, "s1": 492171, "s2": 492171, "test": 615942}


def ordered(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["user_id", "item_id"]).reset_index(drop=True)


def test_unknown_world_is_rejected():
    with pytest.raises(ValueError):
        worlds.data_world("s9")


@needs_data
@pytest.mark.parametrize("world", worlds.WORLDS)
def test_world_matches_candidate_expansion(world):
    expansion = pytest.importorskip("src.candidate_expansion")
    observed, heldout = worlds.data_world(world)
    expected_observed, expected_heldout = expansion.data_world(world)
    pd.testing.assert_frame_equal(ordered(observed), ordered(expected_observed))
    if expected_heldout is None:
        assert heldout is None
    else:
        pd.testing.assert_frame_equal(ordered(heldout), ordered(expected_heldout))


@needs_data
@pytest.mark.parametrize("world", worlds.WORLDS)
def test_identity_is_stable_and_matches_the_lock(world):
    found = worlds.identity(world)
    assert found == worlds.identity(world)
    assert found["observed_rows"] == OBSERVED_ROWS[world]
    assert (found["heldout_rows"] is None) == (world == "test")
    if worlds.LOCK.exists():
        assert json.loads(worlds.LOCK.read_text())[world] == found
        assert worlds.verify(world) == found
