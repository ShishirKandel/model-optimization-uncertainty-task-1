"""Frozen fitness contract for the 30-gene Mamdani controller."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
import math
import platform
from pathlib import Path
import re
import sys
import time
import tracemalloc
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import scipy

from task2.artifacts import (
    ArtifactConflictError,
    ArtifactRun,
    canonical_json_bytes,
    canonical_json_sha256,
    publish_json_once,
    sha256_bytes,
    sha256_file,
)
from task2.cec2005 import CEC_SUPPORT_SHA256, cec_source_audit
from task2.config import canonical_config_hash, load_task2_config, manual_parameters
from task2.contracts import DiagnosticSettings, FLCParameters, Task2Config
from task2.flc import MamdaniFLC
from task2.flc_genome import (
    GENOME_LENGTH,
    decode_genome,
    encode_parameters,
    genome_bounds,
    monotonicity_diagnostics,
    repair_genome,
    rule_table_sha256,
)
from task2.genetic import GAConfig, real_coded_ga
from task2.membership import membership_matrix
from task2.reference_data import (
    SOURCE_TYPE,
    expert_policy,
    generate_optimisation_reference_split,
    optimisation_reference_identity,
)


TRAINING_ROWS = 720
SOFT_COVERAGE_LEVEL = 0.50
RMSE_WEIGHT = 1.0 / 200.0
COVERAGE_WEIGHT = 0.05
CURVATURE_WEIGHT = 0.01
MONOTONICITY_UNITS = "HVAC percentage points per degree Celsius"
FLC_OPTIMISATION_SOURCE_PATHS = (
    'src/task2/artifacts.py',
    'src/task2/cec2005.py',
    'src/task2/config.py',
    'src/task2/contracts.py',
    'src/task2/flc.py',
    'src/task2/flc_genome.py',
    'src/task2/flc_optimisation.py',
    'src/task2/genetic.py',
    'src/task2/membership.py',
    'src/task2/reference_data.py',
)
SEED_REQUIRED_PATHS = ('seed_result.json', 'source_manifest.json')


@dataclass(frozen=True, slots=True)
class FLCFitness:
    """Auditable scalar objective and its unweighted diagnostic components."""

    total: float
    rmse: float
    normalized_rmse: float
    coverage_penalty: float
    curvature_penalty: float
    minimum_error_slope: float
    maximum_outdoor_slope: float
    feasible: bool
    monotonicity_units: str
    rule_table_sha256: str


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class FLCValidationCheckpoint:
    '''One generation-best genome evaluated on validation exactly once.'''

    seed: int
    generation: int
    training_fitness: float
    validation_rmse: float
    genome: np.ndarray

    def __post_init__(self) -> None:
        for name in ('seed', 'generation'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'{name} must be a non-negative integer')
        for name in ('training_fitness', 'validation_rmse'):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f'{name} must be finite and non-negative')
            object.__setattr__(self, name, value)
        genome = np.asarray(self.genome, dtype=np.float64)
        if genome.shape != (GENOME_LENGTH,) or not np.isfinite(genome).all():
            raise ValueError('checkpoint genome must contain exactly 30 finite genes')
        if not np.array_equal(genome, repair_genome(genome)):
            raise ValueError('checkpoint genome must already satisfy repair_genome')
        object.__setattr__(self, 'genome', _readonly(genome))


@dataclass(frozen=True, slots=True)
class FLCSeedResult:
    seed: int
    generations: int
    evaluations: int
    manual_seeded: bool
    initial_population_sha256: str
    training_history: np.ndarray
    checkpoints: tuple[FLCValidationCheckpoint, ...]

    def __post_init__(self) -> None:
        for name in ('seed', 'generations', 'evaluations'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'{name} must be a non-negative integer')
        if not isinstance(self.manual_seeded, bool):
            raise TypeError('manual_seeded must be a boolean')
        if not isinstance(self.initial_population_sha256, str) or len(
            self.initial_population_sha256
        ) != 64:
            raise ValueError('initial_population_sha256 must be a SHA-256 digest')
        history = _readonly(self.training_history)
        checkpoints = tuple(self.checkpoints)
        if history.shape != (self.generations + 1,):
            raise ValueError('training history must contain initial plus every generation')
        if len(checkpoints) != self.generations + 1:
            raise ValueError('validation checkpoints must contain initial plus every generation')
        if tuple(item.generation for item in checkpoints) != tuple(
            range(self.generations + 1)
        ):
            raise ValueError('validation checkpoint generations must be complete and ordered')
        if any(item.seed != self.seed for item in checkpoints):
            raise ValueError('validation checkpoint seed disagrees with seed result')
        if not np.array_equal(
            history,
            np.asarray([item.training_fitness for item in checkpoints], dtype=np.float64),
        ):
            raise ValueError('training history and validation checkpoint fitness disagree')
        object.__setattr__(self, 'training_history', history)
        object.__setattr__(self, 'checkpoints', checkpoints)


@dataclass(frozen=True, slots=True)
class SurfaceFeasibility:
    grid_points: int
    minimum_error_slope: float
    maximum_outdoor_slope: float
    feasible: bool


@dataclass(frozen=True, slots=True)
class FLCRejectedCandidate:
    seed: int
    generation: int
    validation_rmse: float
    reason: str
    minimum_error_slope: float
    maximum_outdoor_slope: float


@dataclass(frozen=True, slots=True)
class FLCSelection:
    selected: FLCValidationCheckpoint
    selected_feasibility: SurfaceFeasibility
    rejections: tuple[FLCRejectedCandidate, ...]
    candidate_count: int
    high_resolution_points: int


@dataclass(frozen=True, slots=True)
class FLCOptimisationRun:
    created: bool
    selection_manifest_path: Path
    selection_manifest_sha256: str
    seed_paths: tuple[Path, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.created, bool):
            raise TypeError('created must be a boolean')
        object.__setattr__(self, 'selection_manifest_path', Path(self.selection_manifest_path))
        if not isinstance(self.selection_manifest_sha256, str) or len(
            self.selection_manifest_sha256
        ) != 64:
            raise ValueError('selection_manifest_sha256 must be a SHA-256 digest')
        object.__setattr__(self, 'seed_paths', tuple(Path(path) for path in self.seed_paths))


class OptimisationPartitions:
    '''Defensive train/validation-only view of the frozen reference split.'''

    __slots__ = ('_training', '_validation', '_manifest')

    def __init__(
        self,
        training: pd.DataFrame,
        validation: pd.DataFrame,
        manifest: Mapping[str, Any],
    ) -> None:
        self._training = training.copy(deep=True)
        self._validation = validation.copy(deep=True)
        self._manifest = MappingProxyType(dict(manifest))

    @property
    def training(self) -> pd.DataFrame:
        return self._training.copy(deep=True)

    @property
    def validation(self) -> pd.DataFrame:
        return self._validation.copy(deep=True)

    @property
    def manifest(self) -> Mapping[str, Any]:
        return self._manifest


def _positive_odd_integer(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 3 or value % 2 == 0:
        raise ValueError(f"{label} must be an odd integer of at least three")
    return value


def _validate_template(template: FLCParameters) -> FLCParameters:
    if not isinstance(template, FLCParameters):
        raise TypeError("template must be an FLCParameters instance")
    frozen = manual_parameters()
    structural_pairs = (
        (template.error_universe, frozen.error_universe, "error universe"),
        (template.outdoor_universe, frozen.outdoor_universe, "outdoor universe"),
        (template.output_universe, frozen.output_universe, "output universe"),
        (template.rule_table, frozen.rule_table, "rule table"),
        (template.output_grid_points, frozen.output_grid_points, "output grid"),
        (
            tuple(item.name for item in template.all_sets),
            tuple(item.name for item in frozen.all_sets),
            "fuzzy-set names",
        ),
        (
            tuple(
                (item.left_shoulder, item.right_shoulder)
                for item in template.all_sets
            ),
            tuple(
                (item.left_shoulder, item.right_shoulder)
                for item in frozen.all_sets
            ),
            "shoulder semantics",
        ),
    )
    for actual, expected, label in structural_pairs:
        if actual != expected:
            raise ValueError(f"template {label} differs from the frozen FLC contract")
    return template


def _validate_diagnostics(settings: DiagnosticSettings) -> DiagnosticSettings:
    if not isinstance(settings, DiagnosticSettings):
        raise TypeError("diagnostics must be a DiagnosticSettings instance")
    expected = {
        "coverage_grid_points": 1001,
        "curvature_grid_points": 41,
        "minimum_error_slope": -2.0,
        "maximum_outdoor_slope": 1.25,
    }
    for name, frozen_value in expected.items():
        if getattr(settings, name) != frozen_value:
            raise ValueError(f"diagnostics {name} differs from frozen {name}")
    return settings


def _training_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("training data must be a pandas DataFrame")
    required = (
        "sample_id",
        "error",
        "outdoor",
        "target_command",
        "source_type",
        "split",
    )
    if tuple(frame.columns) != required:
        raise ValueError("training data columns must exactly match the frozen split schema")
    if len(frame) != TRAINING_ROWS:
        raise ValueError("training fitness requires exactly 720 rows")

    sample_ids = frame["sample_id"]
    if sample_ids.isna().any() or not sample_ids.is_unique:
        raise ValueError("training sample_id values must be non-null and unique")
    identity = sample_ids.astype(str)
    if (identity.str.len() == 0).any() or (identity != identity.str.strip()).any():
        raise ValueError("training sample_id values must be nonblank canonical strings")
    if frame["split"].isna().any() or set(frame["split"].astype(str)) != {"train"}:
        raise ValueError("training fitness accepts only train split rows")
    if frame["source_type"].isna().any() or set(
        frame["source_type"].astype(str)
    ) != {SOURCE_TYPE}:
        raise ValueError(f"training source_type must be {SOURCE_TYPE!r}")

    ordered = frame.sort_values("sample_id", kind="stable")
    numeric = ordered[["error", "outdoor", "target_command"]].to_numpy(
        dtype=np.float64,
        copy=True,
    )
    if not np.isfinite(numeric).all():
        raise ValueError("training inputs and targets must be finite")
    if np.any((numeric[:, 0] < -8.0) | (numeric[:, 0] > 8.0)):
        raise ValueError("training error values exceed [-8, 8]")
    if np.any((numeric[:, 1] < -10.0) | (numeric[:, 1] > 40.0)):
        raise ValueError("training outdoor values exceed [-10, 40]")
    expected_targets = expert_policy(numeric[:, 0], numeric[:, 1])
    if not np.allclose(
        numeric[:, 2],
        expected_targets,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("training targets do not match the documented expert policy")
    return numeric[:, 0], numeric[:, 1], numeric[:, 2]


def _validated_repaired_genome(genome: np.ndarray) -> np.ndarray:
    values = np.asarray(genome, dtype=np.float64)
    if values.shape != (GENOME_LENGTH,):
        raise ValueError("fitness genome must contain exactly 30 genes")
    if not np.isfinite(values).all():
        raise ValueError("fitness genome must contain only finite values")
    repaired = repair_genome(values)
    if not np.array_equal(values, repaired):
        raise ValueError("fitness accepts only genomes already projected by repair_genome")
    return values.copy()


def coverage_penalty(
    parameters: FLCParameters,
    *,
    grid_points: int = 1001,
    tau: float = SOFT_COVERAGE_LEVEL,
) -> float:
    """Average relative membership deficit below tau over all three variables."""

    if not isinstance(parameters, FLCParameters):
        raise TypeError("parameters must be an FLCParameters instance")
    points = _positive_odd_integer(grid_points, "grid_points")
    threshold = float(tau)
    if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError("tau must be finite and lie in (0, 1]")

    penalties: list[float] = []
    for universe, fuzzy_sets in (
        (parameters.error_universe, parameters.error_sets),
        (parameters.outdoor_universe, parameters.outdoor_sets),
        (parameters.output_universe, parameters.output_sets),
    ):
        grid = np.linspace(*universe, points, dtype=np.float64)
        maxima = np.max(membership_matrix(grid, fuzzy_sets, universe), axis=1)
        penalties.append(
            float(np.mean(np.maximum(0.0, threshold - maxima) / threshold))
        )
    return float(np.mean(np.asarray(penalties, dtype=np.float64)))


def surface_curvature_penalty(
    surface: np.ndarray,
    *,
    output_range: float,
) -> float:
    """Mean absolute second difference across both axes after output scaling."""

    values = np.asarray(surface, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 3:
        raise ValueError("surface must be a two-dimensional array with both axes >= 3")
    if not np.isfinite(values).all():
        raise ValueError("surface must contain only finite values")
    scale = float(output_range)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("output_range must be finite and positive")
    normalized = values / scale
    second_differences = np.concatenate(
        (
            np.abs(np.diff(normalized, n=2, axis=0)).ravel(),
            np.abs(np.diff(normalized, n=2, axis=1)).ravel(),
        )
    )
    return float(np.mean(second_differences))


def _control_surface(
    parameters: FLCParameters,
    *,
    grid_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = _positive_odd_integer(grid_points, "grid_points")
    error_grid = np.linspace(*parameters.error_universe, points, dtype=np.float64)
    outdoor_grid = np.linspace(
        *parameters.outdoor_universe,
        points,
        dtype=np.float64,
    )
    error_mesh, outdoor_mesh = np.meshgrid(
        error_grid,
        outdoor_grid,
        indexing="ij",
    )
    command = MamdaniFLC(parameters).predict(
        error_mesh.ravel(),
        outdoor_mesh.ravel(),
    ).command
    return error_grid, outdoor_grid, command.reshape(points, points)


def flc_fitness(
    genome: np.ndarray,
    training_data: pd.DataFrame,
    *,
    template: FLCParameters,
    diagnostics: DiagnosticSettings,
) -> FLCFitness:
    """Evaluate one repaired genome on the frozen training-only objective."""

    structure = _validate_template(template)
    diagnostic_settings = _validate_diagnostics(diagnostics)
    values = _validated_repaired_genome(genome)
    error, outdoor, target = _training_arrays(training_data)
    parameters = decode_genome(values, template=structure)
    controller = MamdaniFLC(parameters)
    predicted = controller.predict(error, outdoor).command
    rmse = float(np.sqrt(np.mean(np.square(predicted - target), dtype=np.float64)))
    normalized_rmse = rmse * RMSE_WEIGHT

    coverage = coverage_penalty(
        parameters,
        grid_points=diagnostic_settings.coverage_grid_points,
        tau=SOFT_COVERAGE_LEVEL,
    )
    error_grid, outdoor_grid, surface = _control_surface(
        parameters,
        grid_points=diagnostic_settings.curvature_grid_points,
    )
    curvature = surface_curvature_penalty(
        surface,
        output_range=parameters.output_universe[1] - parameters.output_universe[0],
    )
    monotonicity = monotonicity_diagnostics(surface, error_grid, outdoor_grid)
    minimum_error_slope = float(monotonicity["minimum_error_slope"])
    maximum_outdoor_slope = float(monotonicity["maximum_outdoor_slope"])
    feasible = bool(
        minimum_error_slope >= diagnostic_settings.minimum_error_slope
        and maximum_outdoor_slope <= diagnostic_settings.maximum_outdoor_slope
    )
    finite_total = (
        normalized_rmse
        + COVERAGE_WEIGHT * coverage
        + CURVATURE_WEIGHT * curvature
    )
    return FLCFitness(
        total=float(finite_total if feasible else np.inf),
        rmse=rmse,
        normalized_rmse=normalized_rmse,
        coverage_penalty=coverage,
        curvature_penalty=curvature,
        minimum_error_slope=minimum_error_slope,
        maximum_outdoor_slope=maximum_outdoor_slope,
        feasible=feasible,
        monotonicity_units=MONOTONICITY_UNITS,
        rule_table_sha256=rule_table_sha256(parameters),
    )


def population_fitness(
    population: np.ndarray,
    training_data: pd.DataFrame,
    *,
    template: FLCParameters,
    diagnostics: DiagnosticSettings,
) -> np.ndarray:
    """Evaluate a two-dimensional population with deterministic duplicate reuse."""

    values = np.asarray(population, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != GENOME_LENGTH or len(values) == 0:
        raise ValueError("population must be a non-empty (n, 30) array")
    if not np.isfinite(values).all():
        raise ValueError("population must contain only finite values")
    cache: dict[bytes, float] = {}
    result = np.empty(len(values), dtype=np.float64)
    for index, genome in enumerate(values):
        key = genome.tobytes(order="C")
        if key not in cache:
            cache[key] = flc_fitness(
                genome,
                training_data,
                template=template,
                diagnostics=diagnostics,
            ).total
        result[index] = cache[key]
    return result


def _validation_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('validation data must be a pandas DataFrame')
    required = (
        'sample_id',
        'error',
        'outdoor',
        'target_command',
        'source_type',
        'split',
    )
    if tuple(frame.columns) != required:
        raise ValueError('validation data columns must exactly match the frozen split schema')
    sample_ids = frame['sample_id']
    if sample_ids.isna().any() or not sample_ids.is_unique:
        raise ValueError('validation sample_id values must be non-null and unique')
    identity = sample_ids.astype(str)
    if (identity.str.len() == 0).any() or (identity != identity.str.strip()).any():
        raise ValueError('validation sample_id values must be nonblank canonical strings')
    if frame['split'].isna().any() or set(frame['split'].astype(str)) != {'validation'}:
        raise ValueError('validation metric accepts only validation split rows')
    if len(frame) != 240:
        raise ValueError('validation metric requires exactly 240 rows')
    if frame['source_type'].isna().any() or set(frame['source_type'].astype(str)) != {
        SOURCE_TYPE
    }:
        raise ValueError(f'validation source_type must be {SOURCE_TYPE!r}')
    ordered = frame.sort_values('sample_id', kind='stable')
    numeric = ordered[['error', 'outdoor', 'target_command']].to_numpy(
        dtype=np.float64,
        copy=True,
    )
    if not np.isfinite(numeric).all():
        raise ValueError('validation inputs and targets must be finite')
    if np.any((numeric[:, 0] < -8.0) | (numeric[:, 0] > 8.0)):
        raise ValueError('validation error values exceed [-8, 8]')
    if np.any((numeric[:, 1] < -10.0) | (numeric[:, 1] > 40.0)):
        raise ValueError('validation outdoor values exceed [-10, 40]')
    expected_targets = expert_policy(numeric[:, 0], numeric[:, 1])
    if not np.allclose(numeric[:, 2], expected_targets, rtol=0.0, atol=1e-12):
        raise ValueError('validation targets do not match the documented expert policy')
    return numeric[:, 0], numeric[:, 1], numeric[:, 2]


def validation_rmse(
    genome: np.ndarray,
    validation_data: pd.DataFrame,
    *,
    template: FLCParameters,
) -> float:
    '''Evaluate one repaired genome on validation without any fitness penalties.'''

    structure = _validate_template(template)
    values = _validated_repaired_genome(genome)
    error, outdoor, target = _validation_arrays(validation_data)
    predicted = MamdaniFLC(decode_genome(values, template=structure)).predict(
        error,
        outdoor,
    ).command
    return float(np.sqrt(np.mean(np.square(predicted - target), dtype=np.float64)))


def load_optimisation_partitions(config: Task2Config) -> OptimisationPartitions:
    '''Generate labelled train/validation rows without constructing held targets.'''

    if not isinstance(config, Task2Config):
        raise TypeError('config must be a Task2Config instance')
    training, validation, manifest = generate_optimisation_reference_split(
        config.reference_data.count,
        config.seeds.lhs_stream[0],
        config.seeds.split_stream[0],
    )
    return OptimisationPartitions(training, validation, manifest)


def build_flc_ga_config(
    config: Task2Config,
    *,
    generations: int | None = None,
) -> GAConfig:
    if not isinstance(config, Task2Config):
        raise TypeError('config must be a Task2Config instance')
    generation_count = config.ga.generations if generations is None else generations
    return GAConfig(
        population_size=config.ga.population,
        generations=generation_count,
        elite_count=config.ga.elite_count,
        tournament_size=config.ga.tournament_size,
        crossover_probability=config.ga.crossover_probability,
        crossover_eta=config.ga.crossover_distribution_index,
        mutation_probability=config.ga.mutation_probability,
        mutation_eta=config.ga.mutation_distribution_index,
    )


def optimise_flc_seed(
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    *,
    config: Task2Config,
    seed: int,
    ga_config: GAConfig | None = None,
) -> FLCSeedResult:
    '''Optimise training fitness and checkpoint generation-best validation RMSE.'''

    if not isinstance(config, Task2Config):
        raise TypeError('config must be a Task2Config instance')
    if isinstance(seed, bool) or not isinstance(seed, int) or seed not in config.seeds.flc_ga:
        raise ValueError('seed must be one of the five frozen FLC GA seeds')
    settings = build_flc_ga_config(config) if ga_config is None else ga_config
    if not isinstance(settings, GAConfig):
        raise TypeError('ga_config must be a GAConfig instance')
    _training_arrays(training_data)
    _validation_arrays(validation_data)
    manual = repair_genome(encode_parameters(config.flc), template=config.flc)

    def objective(population: np.ndarray) -> np.ndarray:
        return population_fitness(
            population,
            training_data,
            template=config.flc,
            diagnostics=config.diagnostics,
        )

    result = real_coded_ga(
        objective,
        genome_bounds(config.flc),
        settings,
        np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed))),
        repair=lambda genome: repair_genome(genome, template=config.flc),
        initial_genomes=manual,
    )
    checkpoints = tuple(
        FLCValidationCheckpoint(
            seed=seed,
            generation=generation,
            training_fitness=float(result.history[generation]),
            validation_rmse=validation_rmse(
                genome,
                validation_data,
                template=config.flc,
            ),
            genome=genome,
        )
        for generation, genome in enumerate(result.generation_best_genomes)
    )
    return FLCSeedResult(
        seed=seed,
        generations=settings.generations,
        evaluations=result.evaluations,
        manual_seeded=any(
            np.array_equal(row, manual) for row in result.initial_population
        ),
        initial_population_sha256=hashlib.sha256(
            np.ascontiguousarray(result.initial_population).tobytes()
        ).hexdigest(),
        training_history=result.history,
        checkpoints=checkpoints,
    )


def high_resolution_feasibility(
    genome: np.ndarray,
    *,
    template: FLCParameters,
    diagnostics: DiagnosticSettings,
) -> SurfaceFeasibility:
    structure = _validate_template(template)
    settings = _validate_diagnostics(diagnostics)
    values = _validated_repaired_genome(genome)
    points = settings.safety_grid_points
    if points != 101:
        raise ValueError('final selection requires the frozen 101x101 safety grid')
    error_grid, outdoor_grid, surface = _control_surface(
        decode_genome(values, template=structure),
        grid_points=points,
    )
    observed = monotonicity_diagnostics(surface, error_grid, outdoor_grid)
    minimum_error_slope = float(observed['minimum_error_slope'])
    maximum_outdoor_slope = float(observed['maximum_outdoor_slope'])
    feasible = bool(
        minimum_error_slope >= settings.minimum_error_slope
        and maximum_outdoor_slope <= settings.maximum_outdoor_slope
    )
    return SurfaceFeasibility(
        grid_points=points,
        minimum_error_slope=minimum_error_slope,
        maximum_outdoor_slope=maximum_outdoor_slope,
        feasible=feasible,
    )


def select_by_validation(
    checkpoints: Sequence[FLCValidationCheckpoint],
    *,
    template: FLCParameters,
    diagnostics: DiagnosticSettings,
) -> FLCSelection:
    '''Select lexicographically across all checkpoints, archiving unsafe candidates.'''

    candidates = tuple(checkpoints)
    if not candidates or any(
        not isinstance(item, FLCValidationCheckpoint) for item in candidates
    ):
        raise ValueError('selection requires non-empty FLC validation checkpoints')
    keys = [(item.seed, item.generation) for item in candidates]
    if len(keys) != len(set(keys)):
        raise ValueError('selection checkpoints must have unique seed/generation keys')
    ordered = sorted(
        candidates,
        key=lambda item: (item.validation_rmse, item.seed, item.generation),
    )
    rejections: list[FLCRejectedCandidate] = []
    for candidate in ordered:
        safety = high_resolution_feasibility(
            candidate.genome,
            template=template,
            diagnostics=diagnostics,
        )
        if safety.feasible:
            return FLCSelection(
                selected=candidate,
                selected_feasibility=safety,
                rejections=tuple(rejections),
                candidate_count=len(candidates),
                high_resolution_points=safety.grid_points,
            )
        rejections.append(
            FLCRejectedCandidate(
                seed=candidate.seed,
                generation=candidate.generation,
                validation_rmse=candidate.validation_rmse,
                reason='101x101_monotonicity_violation',
                minimum_error_slope=safety.minimum_error_slope,
                maximum_outdoor_slope=safety.maximum_outdoor_slope,
            )
        )
    raise ValueError('no validation candidate passes the 101x101 monotonicity gate')


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_json(item) for item in value]
    return value


def _source_manifest(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    files: dict[str, dict[str, int | str]] = {}
    for relative in FLC_OPTIMISATION_SOURCE_PATHS:
        path = root / Path(relative)
        if not path.is_file():
            raise FileNotFoundError(f'FLC optimisation source file is missing: {relative}')
        files[relative] = {'sha256': sha256_file(path), 'size': path.stat().st_size}
    inventory = {
        'schema_version': 1,
        'inventory': 'task2-flc-optimisation-source',
        'paths': list(FLC_OPTIMISATION_SOURCE_PATHS),
        'files': files,
    }
    return {**inventory, 'source_sha256': canonical_json_sha256(inventory)}


def _current_reference_manifest(config: Task2Config) -> dict[str, Any]:
    if not isinstance(config, Task2Config):
        raise TypeError('config must be a Task2Config instance')
    return optimisation_reference_identity(
        config.reference_data.count,
        config.seeds.lhs_stream[0],
        config.seeds.split_stream[0],
    )


def _current_support_manifest(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    base = {
        'schema_version': 1,
        'cec_support_sha256': CEC_SUPPORT_SHA256,
        'audit': _plain_json(
            cec_source_audit(data_dir=root / 'data' / 'raw' / 'cec2005')
        ),
    }
    return {**base, 'support_manifest_sha256': canonical_json_sha256(base)}


def _locked_requirement_version(lock_text: str, package: str) -> str:
    match = re.search(rf'(?mi)^{re.escape(package)}==([^\s]+)$', lock_text)
    if match is None:
        raise ArtifactConflictError(
            f'current execution identity lock omits required package {package}'
        )
    return match.group(1)


def _identity_file(root: Path, path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ArtifactConflictError(
            f'current execution identity file is missing: {resolved}'
        )
    try:
        label = resolved.relative_to(root).as_posix()
    except ValueError:
        label = str(resolved)
    return {
        'path': label,
        'size': resolved.stat().st_size,
        'sha256': sha256_file(resolved),
    }


def _execution_environment(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    lock_path = root / 'requirements.lock.txt'
    try:
        lock_bytes = lock_path.read_bytes()
        lock_text = lock_bytes.decode('utf-16' if lock_bytes.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')
        lock_text = lock_text.replace('\r\n', '\n').replace('\r', '\n')
    except (OSError, UnicodeError) as exc:
        raise ArtifactConflictError(
            'current execution identity requirements lock is absent or invalid'
        ) from exc
    locked_versions = {
        package: _locked_requirement_version(lock_text, package)
        for package in ('numpy', 'pandas', 'scipy')
    }
    runtime_versions = {
        'python': platform.python_version(),
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'scipy': scipy.__version__,
    }
    mismatches = {
        package: {'live': runtime_versions[package], 'locked': locked}
        for package, locked in locked_versions.items()
        if runtime_versions[package] != locked
    }
    if mismatches:
        raise ArtifactConflictError(
            'current execution identity disagrees with requirements lock'
        )
    entry_points = sorted(
        entry.value
        for entry in metadata.entry_points(group='console_scripts')
        if entry.name == 'aml-task2'
    )
    if entry_points != ['task2.cli:main']:
        raise ArtifactConflictError(
            'current execution identity CLI entry point is absent or drifted'
        )
    interpreter = Path(sys.executable).resolve()
    launcher_name = 'aml-task2.exe' if sys.platform == 'win32' else 'aml-task2'
    launcher = interpreter.with_name(launcher_name)
    base = {
        'schema_version': 1,
        'python': runtime_versions['python'],
        'numpy': runtime_versions['numpy'],
        'pandas': runtime_versions['pandas'],
        'scipy': runtime_versions['scipy'],
        'locked_versions': locked_versions,
        'requirements_lock_sha256': sha256_file(lock_path),
        'cli_entry_point': 'aml-task2=task2.cli:main',
        'route': {
            'cli': _identity_file(root, root / 'src' / 'task2' / 'cli.py'),
            'pyproject': _identity_file(root, root / 'pyproject.toml'),
            'launcher': _identity_file(root, launcher),
            'interpreter': _identity_file(root, interpreter),
        },
    }
    return {**base, 'environment_sha256': canonical_json_sha256(base)}


def _current_flc_context(
    config: Task2Config,
    repo_root: str | Path,
) -> dict[str, Any]:
    source = _source_manifest(repo_root)
    reference = _current_reference_manifest(config)
    support = _current_support_manifest(repo_root)
    environment = _execution_environment(repo_root)
    identity = {
        'config_sha256': canonical_config_hash(config),
        'source_sha256': source['source_sha256'],
        'input_sha256': reference['dataset_sha256'],
        'cec_support_sha256': support['cec_support_sha256'],
    }
    execution_contract = {
        'schema_version': 1,
        'config_sha256': identity['config_sha256'],
        'source_sha256': identity['source_sha256'],
        'reference_identity_sha256': reference['reference_identity_sha256'],
        'cec_support_sha256': identity['cec_support_sha256'],
        'support_manifest_sha256': support['support_manifest_sha256'],
        'environment_sha256': environment['environment_sha256'],
    }
    return {
        'identity': identity,
        'source_manifest': source,
        'reference_manifest': reference,
        'support_manifest': support,
        'environment': environment,
        'execution_contract': execution_contract,
        'execution_contract_sha256': canonical_json_sha256(execution_contract),
    }


def _assert_current_identity(
    manifest: Mapping[str, Any],
    context: Mapping[str, Any],
) -> None:
    if (
        manifest.get('identity') != context['identity']
        or manifest.get('execution_contract') != context['execution_contract']
        or manifest.get('execution_contract_sha256')
        != context['execution_contract_sha256']
        or manifest.get('support') != context['support_manifest']
        or manifest.get('environment') != context['environment']
        or not isinstance(manifest.get('data'), Mapping)
        or manifest['data'].get('reference_identity')
        != context['reference_manifest']
    ):
        raise ArtifactConflictError(
            'frozen FLC selection disagrees with current execution identity'
        )


def _optimisation_data_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    raw = _plain_json(manifest)
    if not isinstance(raw, dict) or not isinstance(raw.get('partitions'), dict):
        raise ValueError('reference split manifest is invalid')
    partitions = raw['partitions']
    reference_identity = raw.get('reference_identity')
    if set(partitions) != {'train', 'validation'}:
        raise ValueError('reference split manifest must contain train and validation only')
    base = {
        'schema_version': 2,
        'source_type': raw.get('source_type'),
        'dataset_sha256': raw.get('dataset_sha256'),
        'reference_identity': reference_identity,
        'seed_sequence': raw.get('seed_sequence'),
        'split_sha256': raw.get('split_sha256'),
        'partitions': {
            'train': partitions['train'],
            'validation': partitions['validation'],
        },
    }
    if (
        base['source_type'] != SOURCE_TYPE
        or not isinstance(reference_identity, dict)
        or base['dataset_sha256'] != reference_identity.get('dataset_sha256')
        or reference_identity.get('reference_identity_sha256')
        != base['dataset_sha256']
        or not isinstance(base['dataset_sha256'], str)
        or len(base['dataset_sha256']) != 64
        or base['seed_sequence'] != reference_identity.get('split_seed_sequence')
        or not isinstance(base['split_sha256'], str)
        or len(base['split_sha256']) != 64
        or base['partitions']['train'].get('count') != 720
        or base['partitions']['validation'].get('count') != 240
    ):
        raise ValueError('reference split manifest disagrees with optimisation contract')
    return {**base, 'optimisation_manifest_sha256': canonical_json_sha256(base)}


def _ga_payload(settings: GAConfig) -> dict[str, Any]:
    return {
        'population_size': settings.population_size,
        'generations': settings.generations,
        'elite_count': settings.elite_count,
        'tournament_size': settings.tournament_size,
        'crossover_probability': settings.crossover_probability,
        'crossover_eta': settings.crossover_eta,
        'mutation_probability': settings.mutation_probability,
        'mutation_eta': settings.mutation_eta,
        'evaluation_formula': 'population + generations * (population - elites)',
    }


def _checkpoint_payload(checkpoint: FLCValidationCheckpoint) -> dict[str, Any]:
    return {
        'seed': checkpoint.seed,
        'generation': checkpoint.generation,
        'training_fitness': checkpoint.training_fitness,
        'validation_rmse': checkpoint.validation_rmse,
        'genome': checkpoint.genome.tolist(),
    }


def _seed_result_payload(
    result: FLCSeedResult,
    *,
    settings: GAConfig,
    identity: Mapping[str, str],
    execution_contract_sha256: str,
) -> dict[str, Any]:
    return {
        'schema_version': 2,
        'stage': 'task2-flc-validation-selection-seed',
        'identity': dict(identity),
        'identity_sha256': canonical_json_sha256(identity),
        'execution_contract_sha256': execution_contract_sha256,
        'seed': result.seed,
        'ga': _ga_payload(settings),
        'evaluations': result.evaluations,
        'manual_seeded': result.manual_seeded,
        'initial_population_sha256': result.initial_population_sha256,
        'training_history': result.training_history.tolist(),
        'validation_checkpoints': [
            _checkpoint_payload(item) for item in result.checkpoints
        ],
    }


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = path.read_bytes()
        value = json.loads(payload.decode('utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactConflictError(f'{label} is absent or invalid') from exc
    if not isinstance(value, dict):
        raise ArtifactConflictError(f'{label} must contain a JSON object')
    return value


def _load_seed_result(
    path: Path,
    *,
    expected_seed: int,
    settings: GAConfig,
    identity: Mapping[str, str],
    execution_contract_sha256: str,
) -> FLCSeedResult:
    payload = _load_json_object(path, 'seed result')
    expected_keys = {
        'schema_version',
        'stage',
        'identity',
        'identity_sha256',
        'execution_contract_sha256',
        'seed',
        'ga',
        'evaluations',
        'manual_seeded',
        'initial_population_sha256',
        'training_history',
        'validation_checkpoints',
    }
    if set(payload) != expected_keys:
        raise ArtifactConflictError('seed result schema is invalid')
    if (
        payload['schema_version'] != 2
        or payload['stage'] != 'task2-flc-validation-selection-seed'
        or payload['identity'] != dict(identity)
        or payload['identity_sha256'] != canonical_json_sha256(identity)
        or payload['execution_contract_sha256'] != execution_contract_sha256
        or payload['seed'] != expected_seed
        or payload['ga'] != _ga_payload(settings)
    ):
        raise ArtifactConflictError('seed result contract identity disagrees')
    try:
        checkpoints = tuple(
            FLCValidationCheckpoint(
                seed=item['seed'],
                generation=item['generation'],
                training_fitness=item['training_fitness'],
                validation_rmse=item['validation_rmse'],
                genome=np.asarray(item['genome'], dtype=np.float64),
            )
            for item in payload['validation_checkpoints']
        )
        result = FLCSeedResult(
            seed=payload['seed'],
            generations=settings.generations,
            evaluations=payload['evaluations'],
            manual_seeded=payload['manual_seeded'],
            initial_population_sha256=payload['initial_population_sha256'],
            training_history=np.asarray(payload['training_history'], dtype=np.float64),
            checkpoints=checkpoints,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ArtifactConflictError('seed result values violate the frozen contract') from exc
    expected_evaluations = settings.population_size + settings.generations * (
        settings.population_size - settings.elite_count
    )
    if result.evaluations != expected_evaluations or not result.manual_seeded:
        raise ArtifactConflictError('seed result evaluation or manual-seed evidence disagrees')
    return result


def _surface_payload(surface: SurfaceFeasibility) -> dict[str, Any]:
    return {
        'grid_points': surface.grid_points,
        'minimum_error_slope': surface.minimum_error_slope,
        'maximum_outdoor_slope': surface.maximum_outdoor_slope,
        'feasible': surface.feasible,
        'units': MONOTONICITY_UNITS,
    }


def _selection_payload(selection: FLCSelection) -> dict[str, Any]:
    return {
        **_checkpoint_payload(selection.selected),
        'surface_101': _surface_payload(selection.selected_feasibility),
    }


def _rejection_payload(rejection: FLCRejectedCandidate) -> dict[str, Any]:
    return {
        'seed': rejection.seed,
        'generation': rejection.generation,
        'validation_rmse': rejection.validation_rmse,
        'reason': rejection.reason,
        'surface_101': {
            'grid_points': 101,
            'minimum_error_slope': rejection.minimum_error_slope,
            'maximum_outdoor_slope': rejection.maximum_outdoor_slope,
            'feasible': False,
            'units': MONOTONICITY_UNITS,
        },
    }


def _seed_run_id(
    seed: int,
    *,
    identity: Mapping[str, str],
    execution_contract_sha256: str,
    settings: GAConfig,
) -> str:
    contract_sha256 = canonical_json_sha256(
        {
            'identity': dict(identity),
            'execution_contract_sha256': execution_contract_sha256,
            'ga': _ga_payload(settings),
            'seed': seed,
        }
    )
    return f'flc-ga-seed-{seed}-{contract_sha256[:16]}'


def _load_or_create_seed_run(
    *,
    seed_root: Path,
    seed: int,
    identity: Mapping[str, str],
    execution_contract_sha256: str,
    source_manifest: Mapping[str, Any],
    settings: GAConfig,
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    config: Task2Config,
) -> tuple[Path, FLCSeedResult]:
    run_id = _seed_run_id(
        seed,
        identity=identity,
        execution_contract_sha256=execution_contract_sha256,
        settings=settings,
    )
    run = ArtifactRun.open(seed_root, run_id, identity)
    try:
        finalized = run.finalize(required_paths=SEED_REQUIRED_PATHS)
    except ValueError:
        finalized = None
    if finalized is None:
        result = optimise_flc_seed(
            training_data,
            validation_data,
            config=config,
            seed=seed,
            ga_config=settings,
        )
        try:
            run.write_json(
                'seed_result.json',
                _seed_result_payload(
                    result,
                    settings=settings,
                    identity=identity,
                    execution_contract_sha256=execution_contract_sha256,
                ),
            )
            run.write_json('source_manifest.json', source_manifest)
        except ArtifactConflictError:
            if not run.final_path.is_dir():
                raise
        finalized = run.finalize(required_paths=SEED_REQUIRED_PATHS)
    stored_source = _load_json_object(
        finalized.path / 'source_manifest.json', 'seed source manifest'
    )
    if stored_source != dict(source_manifest):
        raise ArtifactConflictError('seed source manifest disagrees with run identity')
    result = _load_seed_result(
        finalized.path / 'seed_result.json',
        expected_seed=seed,
        settings=settings,
        identity=identity,
        execution_contract_sha256=execution_contract_sha256,
    )
    return finalized.path, result


def _validated_seeds(seeds: Sequence[int], config: Task2Config) -> tuple[int, ...]:
    values = tuple(seeds)
    if (
        not values
        or len(values) != len(set(values))
        or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in values)
        or any(seed not in config.seeds.flc_ga for seed in values)
    ):
        raise ValueError('seeds must be a non-empty unique subset of frozen FLC GA seeds')
    return values


def run_flc_probe(
    *,
    config: Task2Config,
    seed: int = 7085,
    generations: int = 5,
) -> dict[str, Any]:
    '''Measure one real short GA run without writing artifacts or opening held test.'''

    if not isinstance(config, Task2Config):
        raise TypeError('config must be a Task2Config instance')
    if isinstance(generations, bool) or not isinstance(generations, int) or generations < 1:
        raise ValueError('probe generations must be a positive integer')
    if isinstance(seed, bool) or not isinstance(seed, int) or seed not in config.seeds.flc_ga:
        raise ValueError('probe seed must be one of the frozen FLC GA seeds')
    partitions = load_optimisation_partitions(config)
    settings = build_flc_ga_config(config, generations=generations)
    started_tracing = not tracemalloc.is_tracing()
    if started_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    started = time.perf_counter()
    try:
        result = optimise_flc_seed(
            partitions.training,
            partitions.validation,
            config=config,
            seed=seed,
            ga_config=settings,
        )
        elapsed = time.perf_counter() - started
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if started_tracing:
            tracemalloc.stop()
    full_evaluations = len(config.seeds.flc_ga) * (
        config.ga.population
        + config.ga.generations * (config.ga.population - config.ga.elite_count)
    )
    projected_seconds = elapsed * full_evaluations / result.evaluations
    return {
        'mode': 'probe',
        'seed': seed,
        'generations': generations,
        'population_size': settings.population_size,
        'training_evaluations': result.evaluations,
        'validation_checkpoints': len(result.checkpoints),
        'manual_seeded': result.manual_seeded,
        'initial_population_sha256': result.initial_population_sha256,
        'best_training_fitness': float(np.min(result.training_history)),
        'best_validation_rmse': min(
            checkpoint.validation_rmse for checkpoint in result.checkpoints
        ),
        'elapsed_seconds': elapsed,
        'peak_traced_memory_mib': peak_bytes / (1024.0 * 1024.0),
        'projected_full_training_evaluations': full_evaluations,
        'projected_full_seconds': projected_seconds,
        'projected_full_hours': projected_seconds / 3600.0,
        'held_test_status': 'sealed_not_accessed',
    }


def _read_selection_manifest(path: Path) -> dict[str, Any]:
    payload = _load_json_object(path, 'FLC selection manifest')
    if canonical_json_bytes(payload) != path.read_bytes():
        raise ArtifactConflictError('FLC selection manifest is not canonical JSON')
    return payload


def _selection_checkpoint_path(artifact_root: str | Path) -> Path:
    return Path(artifact_root).resolve() / 'checkpoints' / 'flc-validation-selection.json'


def _publish_selection_checkpoint(
    *,
    artifact_root: str | Path,
    manifest_path: Path,
    identity_sha256: str,
    execution_contract_sha256: str,
) -> bool:
    root = Path(artifact_root).resolve()
    try:
        relative = manifest_path.resolve().relative_to(root).as_posix()
    except ValueError as exc:
        raise ArtifactConflictError('selection manifest must remain inside artifact root') from exc
    return publish_json_once(
        _selection_checkpoint_path(root),
        {
            'schema_version': 2,
            'stage': 'task2-flc-validation-selection',
            'identity_sha256': identity_sha256,
            'execution_contract_sha256': execution_contract_sha256,
            'selection_manifest_path': relative,
            'selection_manifest_sha256': sha256_file(manifest_path),
        },
    )


def run_flc_optimisation(
    *,
    config: Task2Config,
    repo_root: str | Path,
    artifact_root: str | Path,
    seeds: Sequence[int] | None = None,
    ga_config: GAConfig | None = None,
) -> FLCOptimisationRun:
    '''Run or resume training-only GA seeds, then atomically freeze validation selection.'''

    if not isinstance(config, Task2Config):
        raise TypeError('config must be a Task2Config instance')
    settings = build_flc_ga_config(config) if ga_config is None else ga_config
    if not isinstance(settings, GAConfig):
        raise TypeError('ga_config must be a GAConfig instance')
    requested_seeds = _validated_seeds(
        config.seeds.flc_ga if seeds is None else seeds,
        config,
    )
    context = _current_flc_context(config, repo_root)
    experiment_root = Path(artifact_root).resolve() / 'flc-optimisation'
    manifest_path = experiment_root / 'flc_selection_manifest.json'
    if manifest_path.is_file():
        manifest = _read_selection_manifest(manifest_path)
        _assert_current_identity(manifest, context)
        if (
            manifest.get('seeds') != list(requested_seeds)
            or manifest.get('ga') != _ga_payload(settings)
        ):
            raise ArtifactConflictError(
                'frozen FLC selection differs from requested seeds or GA contract'
            )
        _verify_flc_selection_manifest(artifact_root=artifact_root)
        _publish_selection_checkpoint(
            artifact_root=artifact_root,
            manifest_path=manifest_path,
            identity_sha256=manifest['identity_sha256'],
            execution_contract_sha256=manifest['execution_contract_sha256'],
        )
        verification = verify_flc_selection(
            artifact_root=artifact_root,
            config=config,
            repo_root=repo_root,
        )
        return FLCOptimisationRun(
            created=False,
            selection_manifest_path=manifest_path,
            selection_manifest_sha256=verification['selection_manifest_sha256'],
            seed_paths=tuple(
                experiment_root / item['path'] for item in manifest['seed_runs']
            ),
        )

    partitions = load_optimisation_partitions(config)
    data_manifest = _optimisation_data_manifest(partitions.manifest)
    if data_manifest['reference_identity'] != context['reference_manifest']:
        raise ArtifactConflictError(
            'loaded FLC data disagrees with current reference identity'
        )
    identity = context['identity']
    source_manifest = context['source_manifest']
    seed_root = experiment_root / 'seeds'
    seed_paths: list[Path] = []
    seed_results: list[FLCSeedResult] = []
    seed_entries: list[dict[str, Any]] = []
    for seed in requested_seeds:
        path, result = _load_or_create_seed_run(
            seed_root=seed_root,
            seed=seed,
            identity=identity,
            execution_contract_sha256=context['execution_contract_sha256'],
            source_manifest=source_manifest,
            settings=settings,
            training_data=partitions.training,
            validation_data=partitions.validation,
            config=config,
        )
        seed_paths.append(path)
        seed_results.append(result)
        seed_entries.append(
            {
                'seed': seed,
                'run_id': path.name,
                'path': f'seeds/{path.name}',
                'evaluations': result.evaluations,
                'validation_checkpoints': len(result.checkpoints),
                'seed_result_sha256': sha256_file(path / 'seed_result.json'),
                'source_manifest_sha256': sha256_file(path / 'source_manifest.json'),
                'artifact_state_sha256': sha256_file(path / '.artifact-state.json'),
            }
        )

    checkpoints = tuple(
        checkpoint for result in seed_results for checkpoint in result.checkpoints
    )
    selection = select_by_validation(
        checkpoints,
        template=config.flc,
        diagnostics=config.diagnostics,
    )
    if _current_flc_context(config, repo_root) != context:
        raise ArtifactConflictError(
            'current FLC execution identity changed before publication'
        )
    manifest = {
        'schema_version': 2,
        'stage': 'task2-flc-validation-selection',
        'identity': identity,
        'identity_sha256': canonical_json_sha256(identity),
        'execution_contract': context['execution_contract'],
        'execution_contract_sha256': context['execution_contract_sha256'],
        'source_manifest_sha256': sha256_bytes(canonical_json_bytes(source_manifest)),
        'support': context['support_manifest'],
        'environment': context['environment'],
        'data': data_manifest,
        'ga': _ga_payload(settings),
        'seeds': list(requested_seeds),
        'seed_runs': seed_entries,
        'training_evaluations_total': sum(item.evaluations for item in seed_results),
        'validation_checkpoints_total': len(checkpoints),
        'candidate_count': selection.candidate_count,
        'selection_gate': {
            'grid_points': 101,
            'minimum_error_slope': config.diagnostics.minimum_error_slope,
            'maximum_outdoor_slope': config.diagnostics.maximum_outdoor_slope,
            'units': MONOTONICITY_UNITS,
        },
        'selection': _selection_payload(selection),
        'rejections': [_rejection_payload(item) for item in selection.rejections],
        'held_test_status': 'sealed_not_accessed',
    }
    created = publish_json_once(manifest_path, manifest)
    _verify_flc_selection_manifest(artifact_root=artifact_root)
    _publish_selection_checkpoint(
        artifact_root=artifact_root,
        manifest_path=manifest_path,
        identity_sha256=manifest['identity_sha256'],
        execution_contract_sha256=manifest['execution_contract_sha256'],
    )
    verification = verify_flc_selection(
        artifact_root=artifact_root,
        config=config,
        repo_root=repo_root,
    )
    return FLCOptimisationRun(
        created=created,
        selection_manifest_path=manifest_path,
        selection_manifest_sha256=verification['selection_manifest_sha256'],
        seed_paths=tuple(seed_paths),
    )

def _settings_from_payload(payload: Mapping[str, Any]) -> GAConfig:
    expected = {
        'population_size',
        'generations',
        'elite_count',
        'tournament_size',
        'crossover_probability',
        'crossover_eta',
        'mutation_probability',
        'mutation_eta',
        'evaluation_formula',
    }
    if set(payload) != expected or payload.get(
        'evaluation_formula'
    ) != 'population + generations * (population - elites)':
        raise ArtifactConflictError('selection GA contract schema is invalid')
    try:
        return GAConfig(
            population_size=payload['population_size'],
            generations=payload['generations'],
            elite_count=payload['elite_count'],
            tournament_size=payload['tournament_size'],
            crossover_probability=payload['crossover_probability'],
            crossover_eta=payload['crossover_eta'],
            mutation_probability=payload['mutation_probability'],
            mutation_eta=payload['mutation_eta'],
        )
    except (TypeError, ValueError) as exc:
        raise ArtifactConflictError('selection GA contract values are invalid') from exc


def _verify_flc_selection_manifest(*, artifact_root: str | Path) -> dict[str, Any]:
    '''Verify frozen selection and seed artifacts internally, without current-tree checks.'''

    experiment_root = Path(artifact_root).resolve() / 'flc-optimisation'
    manifest_path = experiment_root / 'flc_selection_manifest.json'
    manifest = _read_selection_manifest(manifest_path)
    expected_keys = {
        'schema_version',
        'stage',
        'identity',
        'identity_sha256',
        'execution_contract',
        'execution_contract_sha256',
        'source_manifest_sha256',
        'support',
        'environment',
        'data',
        'ga',
        'seeds',
        'seed_runs',
        'training_evaluations_total',
        'validation_checkpoints_total',
        'candidate_count',
        'selection_gate',
        'selection',
        'rejections',
        'held_test_status',
    }
    if set(manifest) != expected_keys:
        raise ArtifactConflictError('FLC selection manifest schema is invalid')
    if (
        manifest['schema_version'] != 2
        or manifest['stage'] != 'task2-flc-validation-selection'
        or manifest['held_test_status'] != 'sealed_not_accessed'
        or manifest['identity_sha256'] != canonical_json_sha256(manifest['identity'])
        or manifest['execution_contract_sha256']
        != canonical_json_sha256(manifest['execution_contract'])
    ):
        raise ArtifactConflictError('FLC selection manifest contract is invalid')
    identity = manifest['identity']
    try:
        ArtifactRun(experiment_root / 'seeds', 'identity-check', identity)
    except (TypeError, ValueError) as exc:
        raise ArtifactConflictError('FLC selection identity is invalid') from exc
    data = manifest['data']
    support = manifest['support']
    environment = manifest['environment']
    execution_contract = manifest['execution_contract']
    if (
        not isinstance(data, dict)
        or data.get('schema_version') != 2
        or set(data.get('partitions', {})) != {'train', 'validation'}
        or data.get('dataset_sha256') != identity['input_sha256']
        or not isinstance(data.get('reference_identity'), dict)
        or data['reference_identity'].get('reference_identity_sha256')
        != identity['input_sha256']
        or data.get('optimisation_manifest_sha256')
        != canonical_json_sha256(
            {key: value for key, value in data.items() if key != 'optimisation_manifest_sha256'}
        )
    ):
        raise ArtifactConflictError('FLC optimisation data manifest is invalid')
    if (
        not isinstance(support, dict)
        or support.get('cec_support_sha256') != identity['cec_support_sha256']
        or support.get('support_manifest_sha256')
        != canonical_json_sha256(
            {key: value for key, value in support.items() if key != 'support_manifest_sha256'}
        )
    ):
        raise ArtifactConflictError('FLC support manifest is invalid')
    if (
        not isinstance(environment, dict)
        or environment.get('environment_sha256')
        != canonical_json_sha256(
            {key: value for key, value in environment.items() if key != 'environment_sha256'}
        )
    ):
        raise ArtifactConflictError('FLC execution environment is invalid')
    expected_execution_contract = {
        'schema_version': 1,
        'config_sha256': identity['config_sha256'],
        'source_sha256': identity['source_sha256'],
        'reference_identity_sha256': identity['input_sha256'],
        'cec_support_sha256': identity['cec_support_sha256'],
        'support_manifest_sha256': support['support_manifest_sha256'],
        'environment_sha256': environment['environment_sha256'],
    }
    if execution_contract != expected_execution_contract:
        raise ArtifactConflictError('FLC execution contract is invalid')
    settings = _settings_from_payload(manifest['ga'])
    seeds = manifest['seeds']
    entries = manifest['seed_runs']
    if (
        not isinstance(seeds, list)
        or not seeds
        or len(seeds) != len(set(seeds))
        or not isinstance(entries, list)
        or len(entries) != len(seeds)
    ):
        raise ArtifactConflictError('FLC seed inventory is invalid')

    all_checkpoints: list[FLCValidationCheckpoint] = []
    verified_paths: list[Path] = []
    source_payload: bytes | None = None
    evaluations_total = 0
    for seed, entry in zip(seeds, entries, strict=True):
        if not isinstance(entry, dict) or entry.get('seed') != seed:
            raise ArtifactConflictError('FLC seed inventory order or schema is invalid')
        run_id = entry.get('run_id')
        if entry.get('path') != f'seeds/{run_id}':
            raise ArtifactConflictError('FLC seed artifact path is invalid')
        run = ArtifactRun(experiment_root / 'seeds', run_id, identity)
        finalized = run.finalize(required_paths=SEED_REQUIRED_PATHS)
        path = finalized.path
        expected_hashes = {
            'seed_result_sha256': sha256_file(path / 'seed_result.json'),
            'source_manifest_sha256': sha256_file(path / 'source_manifest.json'),
            'artifact_state_sha256': sha256_file(path / '.artifact-state.json'),
        }
        if any(entry.get(key) != value for key, value in expected_hashes.items()):
            raise ArtifactConflictError('FLC seed inventory hashes disagree')
        current_source_payload = (path / 'source_manifest.json').read_bytes()
        if source_payload is None:
            source_payload = current_source_payload
        elif source_payload != current_source_payload:
            raise ArtifactConflictError('FLC seed source manifests disagree')
        source_manifest = _load_json_object(path / 'source_manifest.json', 'source manifest')
        source_inventory = {
            key: value for key, value in source_manifest.items() if key != 'source_sha256'
        }
        if (
            source_manifest.get('source_sha256') != canonical_json_sha256(source_inventory)
            or source_manifest.get('source_sha256') != identity['source_sha256']
        ):
            raise ArtifactConflictError('FLC seed source manifest hash is invalid')
        result = _load_seed_result(
            path / 'seed_result.json',
            expected_seed=seed,
            settings=settings,
            identity=identity,
            execution_contract_sha256=manifest['execution_contract_sha256'],
        )
        if (
            entry.get('evaluations') != result.evaluations
            or entry.get('validation_checkpoints') != len(result.checkpoints)
        ):
            raise ArtifactConflictError('FLC seed inventory counts disagree')
        evaluations_total += result.evaluations
        all_checkpoints.extend(result.checkpoints)
        verified_paths.append(path)
    if source_payload is None or manifest['source_manifest_sha256'] != sha256_bytes(
        source_payload
    ):
        raise ArtifactConflictError('FLC source-manifest binding is invalid')
    if (
        evaluations_total != manifest['training_evaluations_total']
        or len(all_checkpoints) != manifest['validation_checkpoints_total']
        or len(all_checkpoints) != manifest['candidate_count']
        or not all_checkpoints
    ):
        raise ArtifactConflictError('FLC aggregate evaluation evidence is incomplete')

    ordered = sorted(
        all_checkpoints,
        key=lambda item: (item.validation_rmse, item.seed, item.generation),
    )
    selected = manifest['selection']
    selected_keys = [
        index
        for index, item in enumerate(ordered)
        if (item.seed, item.generation)
        == (selected.get('seed'), selected.get('generation'))
    ]
    if len(selected_keys) != 1:
        raise ArtifactConflictError('selected validation checkpoint is absent or ambiguous')
    selected_index = selected_keys[0]
    checkpoint = ordered[selected_index]
    expected_selected = _checkpoint_payload(checkpoint)
    if any(selected.get(key) != value for key, value in expected_selected.items()):
        raise ArtifactConflictError('selected validation checkpoint values disagree')
    gate = manifest['selection_gate']
    surface = selected.get('surface_101')
    if (
        not isinstance(gate, dict)
        or gate.get('grid_points') != 101
        or not isinstance(surface, dict)
        or surface.get('grid_points') != 101
        or surface.get('units') != MONOTONICITY_UNITS
        or surface.get('feasible') is not True
        or surface.get('minimum_error_slope') < gate.get('minimum_error_slope')
        or surface.get('maximum_outdoor_slope') > gate.get('maximum_outdoor_slope')
    ):
        raise ArtifactConflictError('selected 101x101 feasibility evidence is invalid')
    rejections = manifest['rejections']
    if not isinstance(rejections, list) or len(rejections) != selected_index:
        raise ArtifactConflictError('unsafe validation rejection archive is incomplete')
    for candidate, rejection in zip(ordered[:selected_index], rejections, strict=True):
        rejected_surface = rejection.get('surface_101', {})
        if (
            rejection.get('seed') != candidate.seed
            or rejection.get('generation') != candidate.generation
            or rejection.get('validation_rmse') != candidate.validation_rmse
            or rejection.get('reason') != '101x101_monotonicity_violation'
            or rejected_surface.get('grid_points') != 101
            or rejected_surface.get('feasible') is not False
            or rejected_surface.get('units') != MONOTONICITY_UNITS
            or (
                rejected_surface.get('minimum_error_slope')
                >= gate.get('minimum_error_slope')
                and rejected_surface.get('maximum_outdoor_slope')
                <= gate.get('maximum_outdoor_slope')
            )
        ):
            raise ArtifactConflictError('unsafe validation rejection evidence is invalid')
    return {
        'valid': True,
        'selection_manifest_path': str(manifest_path),
        'selection_manifest_sha256': sha256_file(manifest_path),
        'seed_paths': [str(path) for path in verified_paths],
        'training_evaluations_total': evaluations_total,
        'validation_checkpoints_total': len(all_checkpoints),
        'held_test_status': manifest['held_test_status'],
    }


def verify_flc_selection(
    *,
    artifact_root: str | Path,
    config: Task2Config | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    '''Verify current identity before trusting the checkpoint or finalized seed runs.'''

    current_config = load_task2_config() if config is None else config
    if not isinstance(current_config, Task2Config):
        raise TypeError('config must be a Task2Config instance')
    current_repo_root = (
        Path(__file__).resolve().parents[2]
        if repo_root is None
        else Path(repo_root).resolve()
    )
    root = Path(artifact_root).resolve()
    manifest_path = root / 'flc-optimisation' / 'flc_selection_manifest.json'
    manifest = _read_selection_manifest(manifest_path)
    context = _current_flc_context(current_config, current_repo_root)
    _assert_current_identity(manifest, context)

    checkpoint_path = _selection_checkpoint_path(root)
    checkpoint = _load_json_object(checkpoint_path, 'FLC selection hash checkpoint')
    expected_keys = {
        'schema_version',
        'stage',
        'identity_sha256',
        'execution_contract_sha256',
        'selection_manifest_path',
        'selection_manifest_sha256',
    }
    if (
        set(checkpoint) != expected_keys
        or checkpoint['schema_version'] != 2
        or checkpoint['stage'] != 'task2-flc-validation-selection'
        or checkpoint['selection_manifest_path']
        != 'flc-optimisation/flc_selection_manifest.json'
    ):
        raise ArtifactConflictError('FLC selection hash checkpoint schema is invalid')
    if checkpoint['selection_manifest_sha256'] != sha256_file(manifest_path):
        raise ArtifactConflictError('FLC selection manifest hash disagrees with checkpoint')
    if (
        checkpoint['identity_sha256'] != manifest.get('identity_sha256')
        or checkpoint['execution_contract_sha256']
        != manifest.get('execution_contract_sha256')
    ):
        raise ArtifactConflictError('FLC selection identity disagrees with checkpoint')
    verified = _verify_flc_selection_manifest(artifact_root=root)
    return {
        **verified,
        'checkpoint_path': str(checkpoint_path),
        'checkpoint_sha256': sha256_file(checkpoint_path),
    }

__all__ = [
    "COVERAGE_WEIGHT",
    "CURVATURE_WEIGHT",
    "FLCFitness",
    'FLCOptimisationRun',
    'FLCRejectedCandidate',
    'FLCSeedResult',
    'FLCSelection',
    'FLCValidationCheckpoint',
    "MONOTONICITY_UNITS",
    'OptimisationPartitions',
    "RMSE_WEIGHT",
    'SurfaceFeasibility',
    'build_flc_ga_config',
    "coverage_penalty",
    "flc_fitness",
    'high_resolution_feasibility',
    'load_optimisation_partitions',
    'optimise_flc_seed',
    "population_fitness",
    'select_by_validation',
    "surface_curvature_penalty",
    'validation_rmse',
    'run_flc_optimisation',
    'run_flc_probe',
    'verify_flc_selection',
]
