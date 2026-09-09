"""Immutable public contracts shared by the Task 2 implementation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

import numpy as np


class ControlStatus(str, Enum):
    """Operational state returned alongside every HVAC command."""

    AUTOMATIC = "automatic"
    INPUT_CLIPPED = "input_clipped"
    MANUAL_OVERRIDE = "manual_override"
    SENSOR_FAULT = "sensor_fault"
    INVALID_MANUAL_OVERRIDE = "invalid_manual_override"
    NO_RULE_ACTIVATION = "no_rule_activation"


def _finite_number(value: float, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _universe(value: tuple[float, float], label: str) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"{label} must contain exactly two bounds")
    lower = _finite_number(value[0], f"{label} lower bound")
    upper = _finite_number(value[1], f"{label} upper bound")
    if lower >= upper:
        raise ValueError(f"{label} lower bound must be smaller than its upper bound")
    return (lower, upper)


@dataclass(frozen=True, slots=True)
class FuzzySet:
    """Shoulder-aware triangular fuzzy set parameterised by centre and half-width."""

    name: str
    centre: float
    width: float
    left_shoulder: bool = False
    right_shoulder: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("fuzzy-set name must be a non-empty string")
        centre = _finite_number(self.centre, f"{self.name} centre")
        width = _finite_number(self.width, f"{self.name} width")
        if width <= 0.0:
            raise ValueError(f"{self.name} width must be positive")
        if not isinstance(self.left_shoulder, bool) or not isinstance(self.right_shoulder, bool):
            raise ValueError("shoulder flags must be booleans")
        if self.left_shoulder and self.right_shoulder:
            raise ValueError(f"{self.name} cannot be both a left and right shoulder")
        object.__setattr__(self, "centre", centre)
        object.__setattr__(self, "width", width)


@dataclass(frozen=True, slots=True)
class FuzzyRule:
    index: int
    error_set: int
    outdoor_set: int
    consequent: int


@dataclass(frozen=True, slots=True)
class FLCParameters:
    """Complete immutable numerical definition of the Mamdani controller."""

    error_universe: tuple[float, float]
    outdoor_universe: tuple[float, float]
    output_universe: tuple[float, float]
    error_sets: tuple[FuzzySet, ...]
    outdoor_sets: tuple[FuzzySet, ...]
    output_sets: tuple[FuzzySet, ...]
    rule_table: tuple[tuple[int, ...], ...]
    output_grid_points: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "error_universe", _universe(self.error_universe, "error universe"))
        object.__setattr__(
            self,
            "outdoor_universe",
            _universe(self.outdoor_universe, "outdoor universe"),
        )
        object.__setattr__(self, "output_universe", _universe(self.output_universe, "output universe"))
        object.__setattr__(self, "error_sets", tuple(self.error_sets))
        object.__setattr__(self, "outdoor_sets", tuple(self.outdoor_sets))
        object.__setattr__(self, "output_sets", tuple(self.output_sets))
        object.__setattr__(self, "rule_table", tuple(tuple(row) for row in self.rule_table))

        expected_counts = (("error", self.error_sets, 5), ("outdoor", self.outdoor_sets, 3), ("output", self.output_sets, 7))
        for label, fuzzy_sets, expected in expected_counts:
            names = tuple(item.name for item in fuzzy_sets)
            if len(set(names)) != len(names):
                raise ValueError(f'{label} fuzzy-set partition must use unique names')
            if len(fuzzy_sets) != expected:
                raise ValueError(f"{label} partition must contain exactly {expected} fuzzy sets")
            if not all(isinstance(item, FuzzySet) for item in fuzzy_sets):
                raise ValueError(f"{label} partition must contain only FuzzySet values")
            centres = tuple(item.centre for item in fuzzy_sets)
            if any(left >= right for left, right in zip(centres, centres[1:])):
                raise ValueError(f"{label} fuzzy-set centres must be strictly ordered")
            if not fuzzy_sets[0].left_shoulder or fuzzy_sets[0].right_shoulder:
                raise ValueError(f"{label} first fuzzy set must be only a left shoulder")
            if not fuzzy_sets[-1].right_shoulder or fuzzy_sets[-1].left_shoulder:
                raise ValueError(f"{label} last fuzzy set must be only a right shoulder")
            if any(item.left_shoulder or item.right_shoulder for item in fuzzy_sets[1:-1]):
                raise ValueError(f"{label} interior fuzzy sets cannot be shoulders")

        for label, universe, fuzzy_sets in (
            ("error", self.error_universe, self.error_sets),
            ("outdoor", self.outdoor_universe, self.outdoor_sets),
            ("output", self.output_universe, self.output_sets),
        ):
            if any(not universe[0] <= item.centre <= universe[1] for item in fuzzy_sets):
                raise ValueError(f"{label} fuzzy-set centres must lie inside the universe")

        if len(self.rule_table) != 5:
            raise ValueError("rule table must contain exactly 5 rows")
        if any(len(row) != 3 for row in self.rule_table):
            raise ValueError("each rule-table row must contain exactly 3 consequents")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 7
            for row in self.rule_table
            for value in row
        ):
            raise ValueError("rule-table consequents must be integer indices from 0 through 6")
        if isinstance(self.output_grid_points, bool) or not isinstance(self.output_grid_points, int):
            raise ValueError("output_grid_points must be an integer")
        if self.output_grid_points < 3 or self.output_grid_points % 2 == 0:
            raise ValueError("output_grid_points must be an odd integer of at least 3")

    @property
    def all_sets(self) -> tuple[FuzzySet, ...]:
        return self.error_sets + self.outdoor_sets + self.output_sets

    @property
    def all_widths(self) -> tuple[float, ...]:
        return tuple(item.width for item in self.all_sets)


@dataclass(frozen=True, slots=True)
class ControlBatch:
    command: np.ndarray
    status: np.ndarray
    rule_strengths: np.ndarray


@dataclass(frozen=True, slots=True)
class RuleActivation:
    index: int
    error_set: str
    outdoor_set: str
    consequent: str
    strength: float


@dataclass(frozen=True, slots=True)
class ControlExplanation:
    command: float
    status: ControlStatus
    rule_activations: tuple[RuleActivation, ...]
    consequent_strengths: np.ndarray
    output_grid: np.ndarray
    aggregated_membership: np.ndarray


@dataclass(frozen=True, slots=True)
class SafeControlResult:
    command: float
    status: ControlStatus
    clipped: bool
    explanation: ControlExplanation | None = None


@dataclass(frozen=True, slots=True)
class DiagnosticSettings:
    numerical_reference_points: int
    coverage_grid_points: int
    curvature_grid_points: int
    safety_grid_points: int
    minimum_error_slope: float
    maximum_outdoor_slope: float

    def __post_init__(self) -> None:
        for name in (
            "numerical_reference_points",
            "coverage_grid_points",
            "curvature_grid_points",
            "safety_grid_points",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 3 or value % 2 == 0:
                raise ValueError(f"{name} must be an odd integer of at least 3")
        _finite_number(self.minimum_error_slope, "minimum_error_slope")
        _finite_number(self.maximum_outdoor_slope, "maximum_outdoor_slope")


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    preferred_temperature: float
    time_step_minutes: float
    duration_hours: float
    thermal_time_constant_hours: float
    hvac_gain_celsius_per_hour: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "preferred_temperature", _finite_number(self.preferred_temperature, "preferred_temperature"))
        for name in (
            "time_step_minutes",
            "duration_hours",
            "thermal_time_constant_hours",
            "hvac_gain_celsius_per_hour",
        ):
            value = _finite_number(getattr(self, name), name)
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class ReferenceSettings:
    count: int
    train_count: int
    validation_count: int
    test_count: int
    source_type: str
    policy_error_gain: float
    policy_outdoor_gain: float

    def __post_init__(self) -> None:
        counts = (self.count, self.train_count, self.validation_count, self.test_count)
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in counts):
            raise ValueError("reference-data counts must be positive integers")
        if self.train_count + self.validation_count + self.test_count != self.count:
            raise ValueError("reference-data split counts must sum to count")
        if self.source_type != "synthetic_expert_policy":
            raise ValueError("reference-data source_type must be synthetic_expert_policy")
        _finite_number(self.policy_error_gain, "policy_error_gain")
        _finite_number(self.policy_outdoor_gain, "policy_outdoor_gain")


@dataclass(frozen=True, slots=True)
class GASettings:
    population: int
    generations: int
    tournament_size: int
    crossover_probability: float
    crossover_distribution_index: float
    mutation_probability: float
    mutation_distribution_index: float
    elite_count: int

    def __post_init__(self) -> None:
        integer_fields = ("population", "generations", "tournament_size", "elite_count")
        if any(isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), int) for name in integer_fields):
            raise ValueError("GA count settings must be integers")
        if self.population < 2 or self.generations < 1 or self.tournament_size < 2:
            raise ValueError("GA population, generations, and tournament size are too small")
        if self.tournament_size > self.population:
            raise ValueError('tournament_size cannot exceed population')
        if not 0 <= self.elite_count < self.population:
            raise ValueError("elite_count must be between zero and population minus one")
        for name in ("crossover_probability", "mutation_probability"):
            value = _finite_number(getattr(self, name), name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        for name in ("crossover_distribution_index", "mutation_distribution_index"):
            if _finite_number(getattr(self, name), name) <= 0.0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class CECSettings:
    functions: tuple[str, ...]
    dimensions: tuple[int, ...]
    runs: int
    evaluations_per_dimension: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "functions", tuple(self.functions))
        object.__setattr__(self, "dimensions", tuple(self.dimensions))
        if self.functions != ("f6", "f9"):
            raise ValueError("CEC functions must be exactly ('f6', 'f9')")
        if self.dimensions != (2, 10):
            raise ValueError("CEC dimensions must be exactly (2, 10)")
        if self.runs != 15 or self.evaluations_per_dimension != 10_000:
            raise ValueError("CEC settings must use 15 runs and 10,000 evaluations per dimension")


@dataclass(frozen=True, slots=True)
class SeedSettings:
    lhs_stream: tuple[int, int]
    split_stream: tuple[int, int]
    flc_ga: tuple[int, ...]
    cec: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "lhs_stream", tuple(self.lhs_stream))
        object.__setattr__(self, "split_stream", tuple(self.split_stream))
        object.__setattr__(self, "flc_ga", tuple(self.flc_ga))
        object.__setattr__(self, "cec", tuple(self.cec))
        values = self.lhs_stream + self.split_stream + self.flc_ga + self.cec
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
            raise ValueError("all seeds must be non-negative integers")
        if len(self.lhs_stream) != 2 or len(self.split_stream) != 2:
            raise ValueError("LHS and split streams must each contain two integers")
        if len(self.flc_ga) != 5 or len(set(self.flc_ga)) != 5:
            raise ValueError("flc_ga must contain five unique seeds")
        if self.cec != tuple(range(7085, 7100)):
            raise ValueError("cec seeds must be exactly 7085 through 7099")


@dataclass(frozen=True, slots=True)
class Task2Config:
    version: int
    flc: FLCParameters
    diagnostics: DiagnosticSettings
    simulation: SimulationConfig
    reference_data: ReferenceSettings
    ga: GASettings
    cec: CECSettings
    seeds: SeedSettings

    def __post_init__(self) -> None:
        if self.version != 1:
            raise ValueError("Task 2 config version must be 1")
