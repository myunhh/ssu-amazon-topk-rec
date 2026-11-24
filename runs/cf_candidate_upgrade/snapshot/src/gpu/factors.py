from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import N_ITEMS, N_USERS, Histories
from src.gpu.worlds import keys

ROOT = Path("runs/gpu_ladder")


@dataclass(frozen=True)
class Factors:
    H: torch.Tensor  # [users, K, d] user (K == 1) or interest vectors
    E: torch.Tensor  # [N_ITEMS, d]
    b: torch.Tensor  # [N_ITEMS]
    tau: float | None  # None iff K == 1

    @classmethod
    def from_arrays(cls, H: np.ndarray, E: np.ndarray, b: np.ndarray, tau: float | None, device: torch.device) -> Factors:
        H, E, b = (torch.from_numpy(np.ascontiguousarray(array)).to(device).float() for array in (H, E, b))
        return cls(H, E, b, tau)


def partial(path: Path) -> Path:
    """Process-unique temporary sibling, so parallel writers never share a half-written file."""
    return path.with_name(f"{path.name}.{os.getpid()}.partial")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = partial(path)
    temporary.write_text(text)
    temporary.replace(path)


def _check(H: np.ndarray, E: np.ndarray, b: np.ndarray, tau: float | None) -> None:
    if (H.dtype, E.dtype, b.dtype) != (np.float16, np.float16, np.float32):
        raise ValueError("factors must be float16 H, float16 E, float32 b")
    if H.ndim != 3 or E.ndim != 2 or H.shape[2] != E.shape[1] or b.shape != (len(E),) or len(E) != N_ITEMS:
        raise ValueError(f"invalid factor shapes {H.shape} {E.shape} {b.shape}")
    if (H.shape[1] == 1) != (tau is None) or (tau is not None and not tau > 0):
        raise ValueError("tau is required exactly when there are several interests")
    if not (np.isfinite(H).all() and np.isfinite(E).all() and np.isfinite(b).all()):
        raise ValueError("nonfinite factors")


def save_seed(path: Path, H: np.ndarray, E: np.ndarray, b: np.ndarray, tau: float | None) -> None:
    H, E, b = H.astype(np.float16), E.astype(np.float16), b.astype(np.float32)
    _check(H, E, b, tau)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = partial(path)
    with temporary.open("wb") as handle:
        np.savez(handle, H=H, E=E, b=b, tau=np.float32(np.nan if tau is None else tau))
    temporary.replace(path)


def load_seed(path: Path, device: torch.device) -> Factors:
    with np.load(path) as saved:
        H, E, b, tau = saved["H"], saved["E"], saved["b"], float(saved["tau"])
    tau = None if np.isnan(tau) else tau
    _check(H, E, b, tau)
    return Factors.from_arrays(H, E, b, tau, device)


def _seed_scores(f: Factors, users: slice) -> torch.Tensor:
    h = f.H[users]
    if f.tau is None:
        return h[:, 0] @ f.E.T + f.b
    return f.tau * torch.logsumexp(torch.einsum("bkd,nd->bkn", h, f.E) / f.tau, dim=1) + f.b


def scores(factors: list[Factors], users: slice) -> torch.Tensor:
    """Ensemble mean over seeds of the per-seed logits, [len(users), N_ITEMS] float32; seen items are NOT masked."""
    if not factors:
        raise ValueError("at least one seed required")
    total = _seed_scores(factors[0], users)
    for f in factors[1:]:
        total += _seed_scores(f, users)
    return total / len(factors)


def membership(sorted_keys: np.ndarray, query: np.ndarray) -> np.ndarray:
    position = np.searchsorted(sorted_keys, query)
    return (position < len(sorted_keys)) & (sorted_keys[np.minimum(position, len(sorted_keys) - 1)] == query)


def hits_at_20(top: np.ndarray, heldout: pd.DataFrame) -> tuple[int, int]:
    """Micro hits of the first 20 columns of top and the denominator sum_u min(|GT_u|, 20)."""
    users, items = heldout["user_id"].to_numpy(), heldout["item_id"].to_numpy()
    selected = keys(np.arange(N_USERS)[:, None], top[:, :20])
    return int(membership(np.sort(keys(users, items)), selected).sum()), int(np.minimum(np.bincount(users, minlength=N_USERS), 20).sum())


@torch.no_grad()
def top_hits(factors: list[Factors], observed: pd.DataFrame, heldout: pd.DataFrame | None, k: int = 100
             ) -> tuple[np.ndarray, int | None, int | None]:
    """Top-k unseen items per user (stable, descending) and the hits@20 / denominator against heldout (None for the test world)."""
    if any(len(f.H) != N_USERS for f in factors):
        raise ValueError("factors must cover every user")
    device = factors[0].H.device
    matrix = Histories.from_df(observed).csr()
    top = np.empty((N_USERS, k), dtype=np.int32)
    for lo in range(0, N_USERS, 256):
        hi = min(lo + 256, N_USERS)
        score = scores(factors, slice(lo, hi))
        seen = matrix[lo:hi]
        rows = torch.from_numpy(np.repeat(np.arange(hi - lo), np.diff(seen.indptr))).to(device)
        score[rows, torch.from_numpy(seen.indices.astype(np.int64)).to(device)] = float("-inf")
        top[lo:hi] = torch.sort(score, dim=1, descending=True, stable=True).indices[:, :k].cpu().numpy()
    if heldout is None:
        return top, None, None
    hits, denominator = hits_at_20(top, heldout)
    return top, hits, denominator
