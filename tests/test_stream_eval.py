import math

import numpy as np
import pytest

from src.stream_eval import DAY_MS, Config, Events, run_stream

N_USERS, N_ITEMS = 8, 12
CONFIGS = [Config("pop", math.inf, personal=False), Config("mix", 7.0, lam=0.3, gamma=0.5, decay=0.9)]
EMB = np.random.default_rng(1).normal(size=(N_ITEMS, 4)).astype(np.float32)
EMB /= np.linalg.norm(EMB, axis=1, keepdims=True)


def synthetic(seed: int, n_events: int = 60, n_days: int = 10) -> Events:
    rng = np.random.default_rng(seed)
    ts = np.sort(rng.integers(0, n_days * DAY_MS, n_events))
    return Events(rng.integers(0, N_USERS, n_events), rng.integers(0, N_ITEMS, n_events),
                  np.ones(n_events, dtype=np.float32), ts)


def stream(ev: Events, config: int):
    every = np.ones(len(ev), dtype=bool)
    return run_stream(ev, N_ITEMS, CONFIGS, EMB, score=every, export=every, export_config=config, device="cpu")


@pytest.mark.parametrize("config", range(len(CONFIGS)))
def test_future_events_do_not_change_earlier_lists(config):
    ev = synthetic(0)
    base = stream(ev, config)
    for k in (5, 20, 40):
        rng = np.random.default_rng(k)
        m = len(ev) - k - 1
        future_ts = np.sort(rng.integers(ev.ts[k], ev.ts[k] + 5 * DAY_MS, m))
        alt = Events(np.r_[ev.user[: k + 1], rng.integers(0, N_USERS, m)],
                     np.r_[ev.item[: k + 1], rng.integers(0, N_ITEMS, m)],
                     ev.rating.copy(), np.r_[ev.ts[: k + 1], future_ts])
        out = stream(alt, config)
        for j in range(k + 1):
            np.testing.assert_array_equal(base.lists[j], out.lists[j])
        np.testing.assert_array_equal(base.ranks[:, : k + 1], out.ranks[:, : k + 1])


@pytest.mark.parametrize("config", range(len(CONFIGS)))
def test_candidates_are_known_unseen_items(config):
    ev = synthetic(3)
    res = stream(ev, config)
    day = ev.ts // DAY_MS
    for j in range(len(ev)):
        known = set(ev.item[day < day[j]].tolist())
        seen = set(ev.item[:j][ev.user[:j] == ev.user[j]].tolist())
        listed = res.lists[j][res.lists[j] >= 0].tolist()
        assert len(listed) == len(set(listed))
        assert set(listed) == known - seen
