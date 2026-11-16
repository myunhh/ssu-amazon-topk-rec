from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]
WINDOWS: Final = (0, 3, 14, 60)
DAY_MS: Final = 86_400_000
TIME_NAMES: Final = tuple(f"day{r}_{s}" for r in WINDOWS for s in ("max", "mean"))
PREF_NAMES: Final = ("clip_max", "clip_mean", "clip_top3", "clip_positive_mean",
                    "department_share", "material_max", "material_mean", "clip_available")
MATERIALS: Final = ("cotton", "polyester", "spandex", "leather", "nylon", "wool",
                   "silk", "linen", "rayon", "denim", "fleece", "rubber", "suede",
                   "silver", "gold", "stainless steel")


@dataclass(frozen=True, slots=True)
class DailyActivity:
    prefix: NDArray[np.uint32]
    global_prefix: NDArray[np.uint64]
    origin: int
    totals: FloatArray

    @classmethod
    def build(cls, items: IntArray, timestamps: IntArray, n_items: int) -> DailyActivity:
        if not len(items) or len(items) != len(timestamps):
            raise ValueError("nonempty aligned item/timestamp arrays required")
        days = timestamps // DAY_MS
        origin = int(days.min())
        day = days - origin
        counts = np.zeros((n_items, int(day.max()) + 2), dtype=np.uint32)
        np.add.at(counts, (items, day + 1), 1)
        np.cumsum(counts, axis=1, dtype=np.uint32, out=counts)
        global_prefix = counts.sum(axis=0, dtype=np.uint64)
        return cls(counts, global_prefix, origin, counts[:, -1].astype(np.float32))

    def features(self, candidates: IntArray, timestamps: IntArray) -> FloatArray:
        days = np.unique(timestamps // DAY_MS) - self.origin
        out = np.zeros((len(candidates), len(TIME_NAMES)), dtype=np.float32)
        if not len(days):
            return out
        end = self.prefix.shape[1] - 1
        for k, radius in enumerate(WINDOWS):
            lo = np.clip(days - radius, 0, end)
            hi = np.clip(days + radius + 1, 0, end)
            count = (self.prefix[candidates[:, None], hi] -
                     self.prefix[candidates[:, None], lo]).astype(np.float32)
            prior = ((self.global_prefix[hi] - self.global_prefix[lo]) /
                     self.global_prefix[-1]).astype(np.float32)
            density = (count + 10 * prior) / (self.totals[candidates, None] + 10)
            out[:, 2 * k] = density.max(axis=1)
            out[:, 2 * k + 1] = density.mean(axis=1)
        return out


def department_code(value: str) -> int:
    value = value.lower().replace("'", "").replace("\u2019", "")
    if "unisex" in value:
        return 5
    for token, code in (("women", 1), ("men", 2), ("girl", 3), ("boy", 4)):
        if token in value:
            return code
    return 0


def material_vector(text: str) -> FloatArray:
    text = text.lower()
    return np.array([bool(re.search(r"\b" + token + r"\b", text)) for token in MATERIALS],
                    dtype=np.float32)


@dataclass(frozen=True, slots=True)
class Preferences:
    clip: FloatArray
    available: NDArray[np.bool_]
    department: IntArray
    material: FloatArray

    @classmethod
    def build(cls, clip: FloatArray, department: IntArray, material: FloatArray) -> Preferences:
        if not np.isfinite(clip).all() or len(clip) != len(department) or len(clip) != len(material):
            raise ValueError("invalid or unaligned fixed item features")
        norm = np.linalg.norm(clip, axis=1)
        available = norm > 0.99
        normalized = clip / np.maximum(norm[:, None], 1e-8)
        normalized[~available] = 0
        return cls(normalized.astype(np.float32), available, department, material)

    def features(self, candidates: IntArray, history: IntArray, ratings: IntArray) -> FloatArray:
        out = np.zeros((len(candidates), len(PREF_NAMES)), dtype=np.float32)
        out[:, 7] = self.available[candidates]
        if not len(history):
            return out
        known = self.available[history]
        if known.any():
            sim = self.clip[candidates] @ self.clip[history[known]].T
            out[:, 0], out[:, 1] = sim.max(axis=1), sim.mean(axis=1)
            k = min(3, sim.shape[1])
            out[:, 2] = np.partition(sim, -k, axis=1)[:, -k:].mean(axis=1)
            positive = ratings[known] >= 4
            out[:, 3] = sim[:, positive].mean(axis=1) if positive.any() else out[:, 1]
        dep = self.department[history]
        known_dep = dep != 0
        if known_dep.any():
            out[:, 4] = (self.department[candidates, None] == dep[known_dep]).mean(axis=1)
            out[self.department[candidates] == 0, 4] = 0
        a, b = self.material[candidates], self.material[history]
        intersection = a @ b.T
        union = a.sum(axis=1)[:, None] + b.sum(axis=1) - intersection
        similarity = intersection / np.maximum(union, 1)
        out[:, 5], out[:, 6] = similarity.max(axis=1), similarity.mean(axis=1)
        return out
