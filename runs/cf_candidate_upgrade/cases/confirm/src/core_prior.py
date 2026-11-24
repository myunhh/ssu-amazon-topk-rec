"""Binomial-mixture item priors and bounded-memory candidate postprocessing.

The prior is over original counts N, not counts in a previously thinned world.
At depth d, observed counts have retention p**d. The immediately preceding
holdout is a fraction p**(d-1)*(1-p)/(1-p**d) of the unobserved original count.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom

from src.data import N_ITEMS, N_USERS

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
KEEP: Final = 0.8


@dataclass(frozen=True, slots=True)
class InvalidCounts(ValueError):
    """Counts cannot be represented by the original-count support."""

    maximum: int

    def __str__(self) -> str:
        return f"Counts must be finite, nonnegative integers below {self.maximum}"


@dataclass(frozen=True, slots=True)
class CountPrior:
    """A population distribution over original item counts."""

    support: FloatArray
    probability: FloatArray

    @classmethod
    def fit(cls, counts: IntArray, retention: float, core: int = 15) -> CountPrior:
        """Fit 300 EM steps, with a negligible floor for unseen-item tail support."""
        if np.any(~np.isfinite(counts)) or np.any(counts < 0) or np.any(counts >= 6000):
            raise InvalidCounts(6000)
        if np.any(counts != np.floor(counts)):
            raise InvalidCounts(6000)
        support = np.arange(core, 6000, dtype=np.float64)
        values, frequency = np.unique(counts, return_counts=True)
        likelihood = binom.pmf(values[:, None], support[None, :], retention)
        probability = np.full(len(support), 1 / len(support))
        for _ in range(300):
            mass = likelihood @ probability
            probability = probability * (likelihood.T @ (frequency / np.maximum(mass, 1e-300)))
            probability = np.maximum(probability, 1e-12)
            probability /= probability.sum()
        return cls(support, probability)

    def log_likelihood(self, counts: IntArray, retention: float) -> float:
        """Average log probability of held-out item counts."""
        values, frequency = np.unique(counts, return_counts=True)
        likelihood = binom.pmf(values[:, None], self.support[None, :], retention)
        return float(frequency @ np.log(np.maximum(likelihood @ self.probability, 1e-300)) / len(counts))

    def hidden_mass(self, counts: FloatArray, depth: int) -> FloatArray:
        """Predict the latest holdout; interpolate between integer counts."""
        values = np.unique(np.concatenate((np.floor(counts), np.ceil(counts))))
        likelihood = binom.pmf(values[:, None], self.support[None, :], KEEP**depth)
        posterior = likelihood * self.probability
        posterior /= np.maximum(posterior.sum(axis=1, keepdims=True), 1e-300)
        unseen = posterior @ self.support - values
        hidden = unseen * KEEP ** (depth - 1) * (1 - KEEP) / (1 - KEEP**depth)
        return np.interp(counts, values, hidden)


@dataclass(frozen=True, slots=True)
class CandidateFrame:
    """Candidate identities in user order, with deterministic score ties."""

    user: IntArray
    item: IntArray

    def top20(self, scores: FloatArray) -> IntArray:
        """Return row indices; stable ordering matches the existing frame evaluator."""
        bounds = np.searchsorted(self.user, np.arange(N_USERS + 1))
        result = np.empty((N_USERS, 20), dtype=np.int64)
        for user in range(N_USERS):
            lo, hi = bounds[user : user + 2]
            result[user] = lo + np.argsort(-scores[lo:hi], kind="stable")[:20]
        return result

    def calibrate(self, raw: FloatArray, target_gamma: tuple[FloatArray, float]) -> FloatArray:
        """Calibrate candidate-score column mass toward the supplied item prior."""
        target, gamma = target_gamma
        column = np.bincount(self.item, weights=raw, minlength=N_ITEMS)
        present = column > 0
        scale = column.sum() / target[present].sum()
        factor = (scale * target / np.maximum(column, 1e-300)) ** gamma
        return raw * factor[self.item]


def empirical_hidden(counts: IntArray, hidden: IntArray) -> tuple[FloatArray, FloatArray]:
    """Estimate source-world mean hidden count at each observed count."""
    frequency = np.bincount(counts)
    sums = np.bincount(counts, weights=hidden)
    present = frequency > 0
    return np.flatnonzero(present).astype(np.float64), sums[present] / frequency[present]


def legacy_edge(target_counts: IntArray, target: FloatArray,
                source: tuple[FloatArray, FloatArray, float]) -> FloatArray:
    """Count-consistent legacy edge: cutoff 15, clip [1,3], power 1.5.

    A count factor of 0.8 includes submission 30's division by 1.25;
    factor 1.0 reproduces the unrescaled recipe's normalization.
    """
    x, y, factor = source
    learned = np.interp(factor * target_counts, x, y)
    ratio = np.where(target_counts < 15, np.clip(factor * target / learned, 1, 3), 1)
    return ratio**1.5


def posterior_ratio(prior: CountPrior, counts: IntArray,
                    depth_factor: tuple[int, float]) -> FloatArray:
    """Label-prior ratio at the reranker's effective input-count scale."""
    depth, factor = depth_factor
    target = prior.hidden_mass(counts.astype(np.float64), depth)
    learned = prior.hidden_mass(factor * counts, depth + 1)
    return target / np.maximum(learned, 1e-300)
