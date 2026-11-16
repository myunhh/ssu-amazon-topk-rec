import numpy as np
import pytest

from src.context_features import (
    DAY_MS,
    DailyActivity,
    Preferences,
    department_code,
    material_vector,
)


def test_day_windows_include_boundaries_and_exclude_outside_observations():
    activity = DailyActivity.build(np.array([0, 0, 1]), np.array([10, 13, 20]) * DAY_MS, 2)
    features = activity.features(np.array([0, 1]), np.array([10]) * DAY_MS)
    assert features[0, 0] == pytest.approx((1 + 10 / 3) / 12)
    assert features[0, 2] == pytest.approx((2 + 20 / 3) / 12)
    assert features[1, 2] == pytest.approx((20 / 3) / 11)
    assert np.all(activity.features(np.array([0]), np.array([1000]) * DAY_MS) == 0)


def test_preference_uses_only_supplied_history_and_handles_missing_images():
    clip = np.eye(4, dtype=np.float32)
    clip[3] = 0
    materials = np.stack([material_vector(s) for s in ("cotton", "cotton", "gold", "")])
    model = Preferences.build(clip, np.array([1, 1, 2, 0]), materials)
    values = model.features(np.array([1, 2, 3]), np.array([0]), np.array([5]))
    np.testing.assert_array_equal(values[:, 0], [0, 0, 0])
    np.testing.assert_array_equal(values[:, 4], [1, 0, 0])
    np.testing.assert_array_equal(values[:, 5], [1, 0, 0])
    np.testing.assert_array_equal(values[:, 7], [1, 1, 0])
    assert model.features(np.array([2]), np.array([0]), np.array([5]))[0, 0] == 0
    assert model.features(np.array([2]), np.array([2]), np.array([5]))[0, 0] == 1


def test_department_and_material_parsing_avoid_substring_false_matches():
    assert department_code("Women's") == 1
    assert department_code("Mens") == 2
    assert department_code("unisex-adult") == 5
    assert material_vector("golden color").sum() == 0
    assert material_vector("95% Cotton, 5% Spandex").sum() == 2
