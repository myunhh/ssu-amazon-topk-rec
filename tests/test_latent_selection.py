from pathlib import Path

import pytest

from src.latent_cv import ExperimentMismatch, choose_depth
from src.latent_submission import compare_submissions


@pytest.mark.parametrize(("scores", "expected"), [
    ({"baseline": 0.07, "latent2": 0.069, "latent4": 0.068}, None),
    ({"baseline": 0.07, "latent2": 0.07, "latent4": 0.07}, None),
    ({"baseline": 0.07, "latent2": 0.07000001, "latent4": 0.069}, 2),
    ({"baseline": 0.07, "latent2": 0.071, "latent4": 0.072}, 4),
    ({"baseline": 0.07, "latent2": 0.071, "latent4": 0.071}, 2),
])
def test_selection_requires_strict_improvement_without_rounding(scores: dict[str, float], expected: int | None) -> None:
    assert choose_depth(scores) == expected


@pytest.mark.parametrize("scores", [
    {"baseline": 0.07, "latent2": 0.071},
    {"baseline": 0.07, "latent2": float("nan"), "latent4": 0.072},
    {"baseline": 0.07, "latent2": 0.071, "latent4": float("inf")},
])
def test_incomplete_or_nonfinite_comparison_cannot_select_a_submission(scores: dict[str, float]) -> None:
    with pytest.raises(ExperimentMismatch):
        choose_depth(scores)


@pytest.mark.parametrize(("items", "same_hash", "changed_order", "changed_set", "overlap"), [
    (tuple(range(20)), True, 0, 0, 1.0),
    (tuple(reversed(range(20))), False, 1, 0, 1.0),
    (tuple(range(1, 21)), False, 1, 1, 0.95),
])
def test_duplicate_detection_distinguishes_item_sets_from_order(
    tmp_path: Path, items: tuple[int, ...], same_hash: bool, changed_order: int, changed_set: int, overlap: float,
) -> None:
    previous, candidate = tmp_path / "previous.csv", tmp_path / "candidate.csv"
    previous.write_text("user_id,item_id\n0," + " ".join(map(str, range(20))) + "\n")
    candidate.write_text("user_id,item_id\n0," + " ".join(map(str, items)) + "\n")

    difference = compare_submissions(candidate, previous)

    assert difference.same_sha256 == same_hash
    assert difference.changed_order_users == changed_order
    assert difference.changed_set_users == changed_set
    assert difference.mean_top20_overlap == overlap
