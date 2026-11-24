from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import Histories
from src.metrics import ndcg_at_k, recall_at_k

COLUMNS = ("user_id", "item_id", "rating", "timestamp")


def validate_frame(frame: pd.DataFrame, n_users: int, n_items: int) -> None:
    if n_users < 1 or n_items < 1:
        raise ValueError("n_users and n_items must be positive")
    if not set(COLUMNS).issubset(frame.columns) or frame.empty:
        raise ValueError(f"nonempty train CSV requires columns {COLUMNS}")
    for column, size in (("user_id", n_users), ("item_id", n_items)):
        values = frame[column].to_numpy()
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{column} must contain integer IDs")
        if np.any(values < 0) or np.any(values >= size):
            raise ValueError(f"{column} outside [0, {size})")
    for column in ("rating", "timestamp"):
        values = frame[column].to_numpy()
        if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
            raise ValueError(f"{column} must contain finite numbers")
    if frame.duplicated(["user_id", "item_id"]).any():
        raise ValueError("duplicate user-item interaction")


def validate_users(users: np.ndarray, n_users: int) -> None:
    if users.ndim != 1 or not np.issubdtype(users.dtype, np.integer) or not len(users):
        raise ValueError("test users must be a nonempty integer vector")
    if np.any(users < 0) or np.any(users >= n_users) or len(np.unique(users)) != len(users):
        raise ValueError("test users must be unique and inside the user ID range")


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frame_digest(frame: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(frame.loc[:, list(COLUMNS)], index=False).to_numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def popularity(histories: Histories, n_items: int) -> np.ndarray:
    counts = np.zeros(n_items, dtype=np.float32)
    for items in histories.items:
        np.add.at(counts, items, 1)
    return counts


def ranked(ids: np.ndarray, scores: np.ndarray, k: int) -> np.ndarray:
    """Score descending, item ID ascending, including ties at the cutoff."""
    if k <= 0 or not len(ids):
        return np.empty(0, dtype=np.int64)
    k = min(k, len(ids))
    if k < len(ids):
        selected = np.argpartition(-scores, k - 1)[:k]
        cutoff = scores[selected].min()
        higher = np.flatnonzero(scores > cutoff)
        tied = np.flatnonzero(scores == cutoff)
        tied = tied[np.argsort(ids[tied])[: k - len(higher)]]
        selected = np.concatenate((higher, tied))
    else:
        selected = np.arange(len(ids))
    order = np.lexsort((ids[selected], -scores[selected]))
    return ids[selected[order]].astype(np.int64, copy=False)


def rank_unseen(scores: np.ndarray, seen: np.ndarray, k: int) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("scores must be a finite vector")
    if k < 1:
        raise ValueError("k must be positive")
    available = np.ones(len(scores), dtype=bool)
    available[seen] = False
    ids = np.flatnonzero(available)
    if len(ids) < k:
        raise ValueError(f"need {k} unseen items, only {len(ids)} available")
    return ranked(ids, scores[ids], k)


def validate_recommendations(
    predictions: np.ndarray, users: np.ndarray, histories: Histories, n_items: int,
) -> None:
    if predictions.ndim != 2 or predictions.shape[0] != len(users):
        raise ValueError("recommendation rows must align with users")
    if not np.issubdtype(predictions.dtype, np.integer):
        raise ValueError("recommendations must be integer item IDs")
    if np.any(predictions < 0) or np.any(predictions >= n_items):
        raise ValueError("recommendation item outside catalog")
    for user, row in zip(users, predictions, strict=True):
        if len(np.unique(row)) != len(row) or np.intersect1d(row, histories.items[user]).size:
            raise ValueError(f"duplicate or observed recommendation for user {user}")


def evaluate_predictions(
    topk: np.ndarray, candidates: np.ndarray, truth: list[np.ndarray],
) -> dict:
    if topk.ndim != 2 or candidates.ndim != 2 or len(topk) != len(truth) or len(candidates) != len(truth):
        raise ValueError("prediction and ground-truth rows must align")
    k = topk.shape[1]
    denominator = sum(min(len(items), k) for items in truth)
    if not denominator:
        raise ValueError("evaluation has no held-out positives")
    hits = sum(len(np.intersect1d(row, items)) for row, items in zip(topk, truth, strict=True))
    oracle_hits = sum(
        min(len(np.intersect1d(row, items)), k)
        for row, items in zip(candidates, truth, strict=True)
    )
    return {
        "k": k,
        "hits": hits,
        "denominator": denominator,
        "capped_micro_recall": recall_at_k(topk, truth, k),
        "ndcg": ndcg_at_k(topk, truth, k),
        "candidate_k": candidates.shape[1],
        "candidate_oracle_hits": oracle_hits,
        "candidate_oracle_capped_recall": oracle_hits / denominator,
    }
