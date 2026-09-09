"""Numerically explicit shoulder-aware triangular membership functions."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from task2.contracts import FuzzySet


def _validated_universe(universe: tuple[float, float]) -> tuple[float, float]:
    if len(universe) != 2:
        raise ValueError("universe must contain exactly two bounds")
    lower, upper = float(universe[0]), float(universe[1])
    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError("universe bounds must be finite")
    if lower >= upper:
        raise ValueError("universe lower bound must be smaller than upper bound")
    return lower, upper


def triangular_membership(
    values: np.ndarray,
    fuzzy_set: FuzzySet,
    universe: tuple[float, float],
) -> np.ndarray:
    """Evaluate a triangular or shoulder set without mutating the caller's input."""

    lower, upper = _validated_universe(universe)
    if not isinstance(fuzzy_set, FuzzySet):
        raise TypeError("fuzzy_set must be a FuzzySet")
    if not lower <= fuzzy_set.centre <= upper:
        raise ValueError("fuzzy-set centre must lie inside the universe")
    samples = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(samples)):
        raise ValueError("membership values must be finite")

    if fuzzy_set.left_shoulder:
        memberships = np.where(
            samples <= fuzzy_set.centre,
            1.0,
            1.0 - (samples - fuzzy_set.centre) / fuzzy_set.width,
        )
    elif fuzzy_set.right_shoulder:
        memberships = np.where(
            samples >= fuzzy_set.centre,
            1.0,
            1.0 - (fuzzy_set.centre - samples) / fuzzy_set.width,
        )
    else:
        memberships = 1.0 - np.abs(samples - fuzzy_set.centre) / fuzzy_set.width
    return np.clip(memberships, 0.0, 1.0).astype(np.float64, copy=False)


def membership_matrix(
    values: np.ndarray,
    fuzzy_sets: Sequence[FuzzySet],
    universe: tuple[float, float],
) -> np.ndarray:
    """Stack one membership column per fuzzy set along the last axis."""

    partitions = tuple(fuzzy_sets)
    if not partitions:
        raise ValueError("fuzzy_sets must be non-empty")
    return np.stack(
        [triangular_membership(values, item, universe) for item in partitions],
        axis=-1,
    )
