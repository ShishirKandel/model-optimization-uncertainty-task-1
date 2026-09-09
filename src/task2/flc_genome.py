"""Thirty-gene Mamdani membership codec and deterministic feasibility repair."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import operator
from typing import Any

import numpy as np

from task2.config import manual_parameters
from task2.contracts import FLCParameters


GENOME_LENGTH = 30
HARD_COVERAGE_LEVEL = 0.25
MINIMUM_CENTRE_SPACING_FRACTION = 0.02
MINIMUM_WIDTH_FRACTION = 0.08
MAXIMUM_WIDTH_FRACTION = 0.75


@lru_cache(maxsize=1)
def _manual_template() -> FLCParameters:
    return manual_parameters()


def _template_or_manual(template: FLCParameters | None) -> FLCParameters:
    if template is None:
        return _manual_template()
    if not isinstance(template, FLCParameters):
        raise TypeError("template must be an FLCParameters instance")
    return template


def _coerce_genome(genome: np.ndarray) -> np.ndarray:
    values = np.asarray(genome, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("genome must be a one-dimensional array")
    if values.shape != (GENOME_LENGTH,):
        raise ValueError("Mamdani genome must contain exactly 30 genes")
    if not np.isfinite(values).all():
        raise ValueError("genome values must be finite")
    return values.copy()


def encode_parameters(parameters: FLCParameters) -> np.ndarray:
    """Interleave centre then width for the fixed five/three/seven partitions."""

    if not isinstance(parameters, FLCParameters):
        raise TypeError("parameters must be an FLCParameters instance")
    genome = np.empty(GENOME_LENGTH, dtype=np.float64)
    for index, fuzzy_set in enumerate(parameters.all_sets):
        genome[2 * index] = fuzzy_set.centre
        genome[2 * index + 1] = fuzzy_set.width
    return genome


def decode_genome(
    genome: np.ndarray, *, template: FLCParameters | None = None
) -> FLCParameters:
    """Decode memberships while retaining names, shoulders, rules, and grid settings."""

    values = _coerce_genome(genome)
    structure = _template_or_manual(template)
    decoded_sets = tuple(
        replace(
            fuzzy_set,
            centre=float(values[2 * index]),
            width=float(values[2 * index + 1]),
        )
        for index, fuzzy_set in enumerate(structure.all_sets)
    )
    return FLCParameters(
        error_universe=structure.error_universe,
        outdoor_universe=structure.outdoor_universe,
        output_universe=structure.output_universe,
        error_sets=decoded_sets[:5],
        outdoor_sets=decoded_sets[5:8],
        output_sets=decoded_sets[8:],
        rule_table=structure.rule_table,
        output_grid_points=structure.output_grid_points,
    )


def _isotonic_non_decreasing(values: np.ndarray) -> np.ndarray:
    means: list[float] = []
    weights: list[int] = []
    for raw_value in values:
        means.append(float(raw_value))
        weights.append(1)
        while len(means) >= 2 and means[-2] > means[-1] + 1e-12:
            combined_weight = weights[-2] + weights[-1]
            combined_mean = (
                means[-2] * weights[-2] + means[-1] * weights[-1]
            ) / combined_weight
            means[-2:] = [combined_mean]
            weights[-2:] = [combined_weight]
    return np.concatenate(
        [
            np.full(weight, mean, dtype=np.float64)
            for mean, weight in zip(means, weights, strict=True)
        ]
    )


def _repair_partition(
    centres: np.ndarray,
    widths: np.ndarray,
    universe: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = universe
    span = upper - lower
    spacing = MINIMUM_CENTRE_SPACING_FRACTION * span
    minimum_width = MINIMUM_WIDTH_FRACTION * span
    maximum_width = MAXIMUM_WIDTH_FRACTION * span

    ordered = np.sort(np.clip(centres, lower, upper))
    indices = np.arange(len(ordered), dtype=np.float64)
    transformed = ordered - spacing * indices
    transformed = np.clip(
        transformed,
        lower,
        upper - spacing * (len(ordered) - 1),
    )
    repaired_centres = _isotonic_non_decreasing(transformed) + spacing * indices
    repaired_centres[0] = min(repaired_centres[0], lower + maximum_width)
    repaired_centres[-1] = max(repaired_centres[-1], upper - maximum_width)

    repaired_widths = np.clip(widths, minimum_width, maximum_width)
    repaired_widths[0] = max(
        repaired_widths[0], repaired_centres[0] - lower
    )
    repaired_widths[-1] = max(
        repaired_widths[-1], upper - repaired_centres[-1]
    )
    support_factor = 1.0 - HARD_COVERAGE_LEVEL
    for index, gap in enumerate(np.diff(repaired_centres)):
        required_sum = gap / support_factor
        deficit = required_sum - (
            repaired_widths[index] + repaired_widths[index + 1]
        )
        if deficit <= 1e-12:
            continue
        left_capacity = maximum_width - repaired_widths[index]
        right_capacity = maximum_width - repaired_widths[index + 1]
        if left_capacity + right_capacity + 1e-12 < deficit:
            raise ValueError("partition cannot satisfy the hard adjacent support constraint")
        left_growth = min(0.5 * deficit, left_capacity)
        right_growth = min(deficit - left_growth, right_capacity)
        remainder = deficit - left_growth - right_growth
        if remainder > 0.0:
            extra_left = min(remainder, left_capacity - left_growth)
            left_growth += extra_left
            remainder -= extra_left
        if remainder > 1e-12:
            raise ValueError("partition cannot satisfy the hard adjacent support constraint")
        repaired_widths[index] += left_growth
        repaired_widths[index + 1] += right_growth
    return repaired_centres, repaired_widths


def repair_genome(
    genome: np.ndarray, *, template: FLCParameters | None = None
) -> np.ndarray:
    """Project any finite 30-vector onto the frozen membership constraints."""

    values = _coerce_genome(genome)
    structure = _template_or_manual(template)
    partitions = (
        (0, 5, structure.error_universe),
        (5, 8, structure.outdoor_universe),
        (8, 15, structure.output_universe),
    )
    for start, stop, universe in partitions:
        set_indices = np.arange(start, stop)
        centre_indices = 2 * set_indices
        width_indices = centre_indices + 1
        centres, widths = _repair_partition(
            values[centre_indices],
            values[width_indices],
            universe,
        )
        values[centre_indices] = centres
        values[width_indices] = widths
    return values


def genome_bounds(parameters: FLCParameters | None = None) -> np.ndarray:
    """Return independent box bounds; repair additionally enforces partition coupling."""

    structure = _template_or_manual(parameters)
    bounds = np.empty((GENOME_LENGTH, 2), dtype=np.float64)
    definitions = (
        (structure.error_sets, structure.error_universe),
        (structure.outdoor_sets, structure.outdoor_universe),
        (structure.output_sets, structure.output_universe),
    )
    set_index = 0
    for fuzzy_sets, universe in definitions:
        span = universe[1] - universe[0]
        for _ in fuzzy_sets:
            bounds[2 * set_index] = universe
            bounds[2 * set_index + 1] = (
                MINIMUM_WIDTH_FRACTION * span,
                MAXIMUM_WIDTH_FRACTION * span,
            )
            set_index += 1
    return bounds


def rule_table_sha256(parameters: FLCParameters) -> str:
    if not isinstance(parameters, FLCParameters):
        raise TypeError("parameters must be an FLCParameters instance")
    payload = json.dumps(
        parameters.rule_table, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _positive_integer(value: int, label: str) -> int:
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{label} must be an integer") from exc
    if isinstance(value, bool) or result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def zero_order_sugeno_gene_count(*, input_memberships: int, rules: int) -> int:
    memberships = _positive_integer(input_memberships, "input_memberships")
    rule_count = _positive_integer(rules, "rules")
    return 2 * memberships + rule_count


def first_order_sugeno_gene_count(
    *, input_memberships: int, rules: int, inputs: int
) -> int:
    memberships = _positive_integer(input_memberships, "input_memberships")
    rule_count = _positive_integer(rules, "rules")
    input_count = _positive_integer(inputs, "inputs")
    return 2 * memberships + rule_count * (input_count + 1)


def monotonicity_diagnostics(
    surface: np.ndarray,
    error_grid: np.ndarray,
    outdoor_grid: np.ndarray,
) -> dict[str, Any]:
    """Return resolution-normalized thermal-direction slopes and feasibility."""

    values = np.asarray(surface, dtype=np.float64)
    errors = np.asarray(error_grid, dtype=np.float64)
    outdoors = np.asarray(outdoor_grid, dtype=np.float64)
    if errors.ndim != 1 or outdoors.ndim != 1 or len(errors) < 2 or len(outdoors) < 2:
        raise ValueError("diagnostic grids must be one-dimensional with at least two points")
    if values.shape != (len(errors), len(outdoors)):
        raise ValueError("surface shape must match error and outdoor grids")
    if (
        not np.isfinite(values).all()
        or not np.isfinite(errors).all()
        or not np.isfinite(outdoors).all()
    ):
        raise ValueError("surface and diagnostic grids must be finite")
    if np.any(np.diff(errors) <= 0.0) or np.any(np.diff(outdoors) <= 0.0):
        raise ValueError("diagnostic grids must be strictly increasing")
    error_slope = np.diff(values, axis=0) / np.diff(errors)[:, None]
    outdoor_slope = np.diff(values, axis=1) / np.diff(outdoors)[None, :]
    minimum_error_slope = float(np.min(error_slope))
    maximum_outdoor_slope = float(np.max(outdoor_slope))
    feasible = (
        minimum_error_slope >= -2.0 and maximum_outdoor_slope <= 1.25
    )
    return {
        "minimum_error_slope": minimum_error_slope,
        "maximum_outdoor_slope": maximum_outdoor_slope,
        "error_slope_min": minimum_error_slope,
        "outdoor_slope_max": maximum_outdoor_slope,
        "feasible": bool(feasible),
        "units": "HVAC percentage points per degree Celsius",
    }


__all__ = [
    "GENOME_LENGTH",
    "decode_genome",
    "encode_parameters",
    "first_order_sugeno_gene_count",
    "genome_bounds",
    "monotonicity_diagnostics",
    "repair_genome",
    "rule_table_sha256",
    "zero_order_sugeno_gene_count",
]
