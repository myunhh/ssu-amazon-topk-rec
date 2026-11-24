from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

DEFAULT_DATA_DIR = Path.home() / ".cache/kagglehub/competitions/ssu-data-science-amazon-top-k-recommendation"
N_USERS = 36043
N_ITEMS = 19547


def data_dir() -> Path:
    return Path(os.environ.get("REC_DATA_DIR", DEFAULT_DATA_DIR))


def load_train() -> pd.DataFrame:
    return pd.read_csv(data_dir() / "train.csv")


def load_test_users() -> np.ndarray:
    return pd.read_csv(data_dir() / "test.csv")["user_id"].to_numpy()


def load_item_meta() -> list[dict]:
    with open(data_dir() / "item_meta.jsonl") as f:
        rows = [json.loads(line) for line in f]
    rows.sort(key=lambda r: r["item_id"])
    return rows


@dataclass
class Histories:
    items: list[np.ndarray]
    ratings: list[np.ndarray]
    times: list[np.ndarray]

    @classmethod
    def from_df(cls, df: pd.DataFrame, n_users: int = N_USERS) -> "Histories":
        df = df.sort_values(["user_id", "timestamp"], kind="stable")
        uid = df["user_id"].to_numpy()
        bounds = np.searchsorted(uid, np.arange(n_users + 1))
        it, rt, ts = (df[c].to_numpy() for c in ("item_id", "rating", "timestamp"))
        sl = [slice(bounds[u], bounds[u + 1]) for u in range(n_users)]
        return cls([it[s] for s in sl], [rt[s].astype(np.int64) for s in sl], [ts[s] for s in sl])

    def csr(self, n_items: int = N_ITEMS, decay: float = 1.0) -> sp.csr_matrix:
        """decay < 1 weights each interaction by decay ** (its rank from the user's latest one)."""
        lens = np.fromiter((len(x) for x in self.items), dtype=np.int64, count=len(self.items))
        indptr = np.concatenate([[0], np.cumsum(lens)])
        indices = np.concatenate(self.items) if lens.sum() else np.zeros(0, dtype=np.int64)
        rank_from_end = np.concatenate([np.arange(n)[::-1] for n in lens]) if lens.sum() else np.zeros(0)
        data = (decay ** rank_from_end).astype(np.float32)
        return sp.csr_matrix((data, indices, indptr), shape=(len(self.items), n_items))


def split_random(df: pd.DataFrame, frac: float = 0.1, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-user random hold-out: max(1, round(frac * n_u)) interactions per user go to validation."""
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    r = rng.random(len(df))
    rank = pd.Series(r).groupby(df["user_id"]).rank(method="first").to_numpy()
    n_u = df.groupby("user_id")["item_id"].transform("size").to_numpy()
    n_val = np.maximum(1, np.round(frac * n_u))
    is_val = rank <= n_val
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def split_temporal(df: pd.DataFrame, frac: float = 0.1, latest: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-user time hold-out: each user's latest (or earliest) max(1, round(frac * n_u)) interactions go to validation."""
    df = df.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)
    rank = df.groupby("user_id").cumcount(ascending=not latest).to_numpy()
    n_u = df.groupby("user_id")["item_id"].transform("size").to_numpy()
    is_val = rank < np.maximum(1, np.round(frac * n_u))
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def split(df: pd.DataFrame, kind: str, frac: float = 0.1, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    if kind == "random":
        return split_random(df, frac, seed)
    if kind == "temporal":
        return split_temporal(df, frac)
    if kind == "earliest":
        return split_temporal(df, frac, latest=False)
    raise ValueError(f"unknown split {kind}")
