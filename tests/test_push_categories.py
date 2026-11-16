import numpy as np
import pandas as pd
import xgboost as xgb

from src.push_categories import NAMES, TypedIterator, encode_catalog, user_modes


def test_catalog_unknown_and_observed_user_modes():
    meta = [{"store": "BRAND", "categories": ["Fashion", "Women", "Shoes"]}] * 5
    meta += [{"store": "Other", "categories": ["Fashion", "Men", "Shoes"]}] * 5
    meta += [{"store": "Rare", "categories": ["Fashion", "Girls", "Shoes"]}]
    catalog, vocabularies = encode_catalog(meta)
    assert catalog[10].tolist() == [0, 0, 0, 0]
    assert vocabularies[0]["brand"] == catalog[0, 0]
    observed = pd.DataFrame({"user_id": [0, 0, 0, 1], "item_id": [0, 1, 5, 10]})
    modes = user_modes(observed, catalog)
    assert modes[0] == catalog[0, 1]
    assert modes[1] == modes[2] == 0


def test_iterator_categorical_training_and_roundtrip(tmp_path):
    class ToyFrame:
        world, novel = "toy", False
        label = np.tile(np.array([0, 1], dtype=np.float32), 100)

        def values(self, rows, metadata, count_fix):
            del metadata, count_fix
            categories = np.repeat(self.label[rows, None], len(NAMES), axis=1)
            return np.concatenate([np.ones((len(rows), 1), dtype=np.float32), categories], axis=1)

    frame = ToyFrame()
    iterator = TypedIterator([frame], None, 0, ["numeric"] + NAMES)
    data = xgb.QuantileDMatrix(iterator, max_bin=255, nthread=2)
    model = xgb.train({"tree_method": "hist", "max_depth": 1, "max_bin": 255,
                       "objective": "binary:logistic", "nthread": 2}, data, 10)
    values = frame.values(np.arange(len(frame.label)), None, False)
    predictions = model.inplace_predict(values)
    assert np.array_equal(predictions > 0.5, frame.label.astype(bool))
    assert model.feature_types == ["q"] + ["c"] * len(NAMES)
    target = tmp_path / "model.ubj"
    model.save_model(target)
    restored = xgb.Booster(model_file=target)
    np.testing.assert_array_equal(restored.inplace_predict(values), predictions)
