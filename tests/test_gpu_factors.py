import math

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import N_ITEMS, N_USERS, Histories
from src.gpu.factors import Factors, load_seed, save_seed, scores, top_hits
from src.gpu.train_frozen import export
from src.models.attention_rec import HistoryAttentionRec
from src.models.multi_interest import MultiInterestRec
from src.train import pad_batch

CPU = torch.device("cpu")


def tiny_model(arch: str) -> HistoryAttentionRec:
    common = {"d": 16, "n_layers": 1, "n_heads": 2, "dropout": 0.2, "item_feat": torch.randn(N_ITEMS, 12),
              "item_tokens": torch.randint(1, 5, (N_ITEMS, 3)), "use_rating": True, "pos": "none", "max_len": 64, "use_id": True}
    if arch == "noid":
        model = HistoryAttentionRec(N_ITEMS, pooling="attention", **common)
        model.use_id = False
    else:
        model = MultiInterestRec(N_ITEMS, num_interests=4, readout="tokens", tau=0.5, learn_tau=True, **common)
        model.log_tau.data.fill_(math.log(0.7))
    model.bias.data.normal_(0, 0.5)
    return model.eval()


def synthetic_history(seed: int) -> Histories:
    rng = np.random.default_rng(seed)
    counts = rng.integers(2, 9, N_USERS)
    users = np.repeat(np.arange(N_USERS), counts)
    frame = pd.DataFrame({"user_id": users, "item_id": rng.integers(0, N_ITEMS, len(users)),
                          "rating": rng.integers(1, 6, len(users)), "timestamp": np.arange(len(users))})
    return Histories.from_df(frame)


@pytest.mark.parametrize("arch", ["noid", "mi4"])
def test_saved_factors_reproduce_model_logits(arch, tmp_path):
    torch.manual_seed(0)
    model, history = tiny_model(arch), synthetic_history(0)
    H, E, b, tau = export(model, history, np.arange(N_USERS))
    assert H.shape == (N_USERS, 1 if arch == "noid" else 4, 16)
    assert (tau is None) == (arch == "noid")
    save_seed(tmp_path / "seed0.npz", H, E, b, tau)
    assert [path.name for path in tmp_path.iterdir()] == ["seed0.npz"]
    saved = load_seed(tmp_path / "seed0.npz", CPU)
    assert saved.H.dtype == torch.float32 and (saved.tau is None) == (arch == "noid")
    users = np.arange(64)
    items, ratings = pad_batch([history.items[u][-64:] for u in users], [history.ratings[u][-64:] for u in users])
    with torch.no_grad():
        expected = model(torch.from_numpy(items), torch.from_numpy(ratings))
    torch.testing.assert_close(scores([saved], slice(0, 64)), expected, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(scores([saved, saved], slice(0, 64)), scores([saved], slice(0, 64)))


def test_ensemble_is_the_mean_of_seed_scores():
    rng = np.random.default_rng(1)
    seeds = [Factors.from_arrays(rng.normal(size=(5, 1, 4)), rng.normal(size=(N_ITEMS, 4)), rng.normal(size=N_ITEMS), None, CPU)
             for _ in range(3)]
    mean = sum(scores([f], slice(0, 5)) for f in seeds) / 3
    torch.testing.assert_close(scores(seeds, slice(0, 5)), mean)


def test_top_hits_masks_seen_items_and_caps_the_denominator():
    rng = np.random.default_rng(2)
    factors = Factors.from_arrays(rng.normal(size=(N_USERS, 1, 8)), rng.normal(size=(N_ITEMS, 8)), rng.normal(size=N_ITEMS), None, CPU)
    users = np.arange(N_USERS)

    def table(user, item):
        return pd.DataFrame({"user_id": user, "item_id": item, "rating": 5, "timestamp": 0})

    top0, hits, denominator = top_hits([factors], table(users[:0], users[:0]), None)
    assert top0.shape == (N_USERS, 100) and top0.dtype == np.int32 and hits is None and denominator is None
    # every user has already seen its best item, which therefore drops out and shifts the ranking by one
    observed = table(users, top0[:, 0])
    # user 0 holds 30 heldout items (capped at 20), everyone else 3: two inside the top 20 and one beyond
    heldout = table(np.concatenate([np.zeros(30, dtype=int), np.repeat(users[1:], 3)]),
                    np.concatenate([top0[0, 1:31], top0[1:][:, [1, 6, 26]].ravel()]))
    top, hits, denominator = top_hits([factors], observed, heldout)
    np.testing.assert_array_equal(top[:, :99], top0[:, 1:])
    assert not (top == top0[:, :1]).any()
    assert hits == 20 + 2 * (N_USERS - 1)
    assert denominator == 20 + 3 * (N_USERS - 1)
