"""Deterministic, budget-exact optimisers for the frozen CEC-2005 study.

Both algorithms start from the same caller-supplied population.  That makes the
initial-condition comparison auditable and prevents an optimiser from receiving
an accidental sampling advantage.  Objective calls are vectorised, and no
candidate is counted unless it has actually been evaluated.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import operator

import numpy as np


Objective = Callable[[np.ndarray], np.ndarray]

@dataclass(frozen=True, slots=True)
class CECGASettings:
    population: int = 100
    elite_count: int = 1
    tournament_size: int = 3
    crossover_probability: float = 0.90
    crossover_eta: float = 15.0
    mutation_eta: float = 20.0


@dataclass(frozen=True, slots=True)
class CECPSOSettings:
    swarm: int = 100
    inertia_start: float = 0.90
    inertia_end: float = 0.40
    cognitive: float = 1.49618
    social: float = 1.49618
    velocity_domain_fraction: float = 0.20


@dataclass(frozen=True, slots=True)
class PSOUpdate:
    index: int
    evaluations_before: int
    batch_size: int
    fraction: float
    inertia: float


CEC_GA_SETTINGS = CECGASettings()
CEC_PSO_SETTINGS = CECPSOSettings()
CEC_GA_POPULATION = CEC_GA_SETTINGS.population
CEC_PSO_SWARM = CEC_PSO_SETTINGS.swarm


def pso_update_schedule(budget: int) -> tuple[PSOUpdate, ...]:
    '''Return the endpoint-inclusive schedule for every executed PSO update.'''

    budget_value = _budget_integer(budget)
    if budget_value < CEC_PSO_SETTINGS.swarm:
        raise ValueError('budget must include the initial PSO swarm')
    remaining = budget_value - CEC_PSO_SETTINGS.swarm
    if remaining == 0:
        return ()
    update_count = (
        remaining + CEC_PSO_SETTINGS.swarm - 1
    ) // CEC_PSO_SETTINGS.swarm
    points = []
    for index in range(update_count):
        evaluations_before = CEC_PSO_SETTINGS.swarm * (index + 1)
        batch_size = min(
            CEC_PSO_SETTINGS.swarm,
            budget_value - evaluations_before,
        )
        fraction = 1.0 if update_count == 1 else index / (update_count - 1)
        inertia = CEC_PSO_SETTINGS.inertia_start + fraction * (
            CEC_PSO_SETTINGS.inertia_end - CEC_PSO_SETTINGS.inertia_start
        )
        points.append(
            PSOUpdate(
                index=index,
                evaluations_before=evaluations_before,
                batch_size=batch_size,
                fraction=float(fraction),
                inertia=float(inertia),
            )
        )
    return tuple(points)


def cec_algorithm_parameters(
    algorithm: str,
    dimension: int,
    budget: int,
) -> dict[str, object]:
    '''Return the exact settings object consumed by execution and provenance.'''

    if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)):
        raise TypeError('dimension must be an integer')
    dimension_value = int(dimension)
    if dimension_value < 1:
        raise ValueError('dimension must be positive')
    budget_value = _budget_integer(budget)
    if algorithm == 'ga':
        return {
            'population': CEC_GA_SETTINGS.population,
            'elite_count': CEC_GA_SETTINGS.elite_count,
            'tournament_size': CEC_GA_SETTINGS.tournament_size,
            'crossover_probability': CEC_GA_SETTINGS.crossover_probability,
            'crossover_eta': CEC_GA_SETTINGS.crossover_eta,
            'mutation_probability': 1.0 / dimension_value,
            'mutation_eta': CEC_GA_SETTINGS.mutation_eta,
        }
    if algorithm != 'pso':
        raise ValueError('algorithm must be ga or pso')
    schedule = pso_update_schedule(budget_value)
    if not schedule:
        raise ValueError('PSO provenance requires at least one executed update')
    middle = schedule[len(schedule) // 2]
    final = schedule[-1]
    return {
        'swarm': CEC_PSO_SETTINGS.swarm,
        'inertia_start': CEC_PSO_SETTINGS.inertia_start,
        'inertia_end': CEC_PSO_SETTINGS.inertia_end,
        'cognitive': CEC_PSO_SETTINGS.cognitive,
        'social': CEC_PSO_SETTINGS.social,
        'velocity_domain_fraction': CEC_PSO_SETTINGS.velocity_domain_fraction,
        'initial_velocity': 'uniform_within_velocity_clamp',
        'bounds': 'absorbing',
        'inertia_schedule': 'linear_executed_updates_endpoints_inclusive',
        'update_count': len(schedule),
        'middle_update_index': middle.index,
        'middle_preupdate_evaluations': middle.evaluations_before,
        'middle_batch_size': middle.batch_size,
        'middle_consumed_update_fraction': middle.fraction,
        'middle_inertia': middle.inertia,
        'final_update_index': final.index,
        'final_preupdate_evaluations': final.evaluations_before,
        'final_batch_size': final.batch_size,
        'final_consumed_update_fraction': final.fraction,
        'final_inertia': final.inertia,
    }


def _budget_integer(value: object) -> int:
    if isinstance(value, bool):
        raise TypeError('budget must be an integer')
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError('budget must be an integer') from exc


def _readonly(values: np.ndarray, *, dtype: np.dtype | type) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class OptimisationResult:
    """Immutable evidence returned by one CEC optimisation run."""

    algorithm: str
    best_point: np.ndarray
    best_value: float
    evaluations: int
    initial_best_value: float
    initial_population_sha256: str
    checkpoint_evaluations: np.ndarray
    checkpoint_best: np.ndarray
    final_population: np.ndarray

    def __post_init__(self) -> None:
        if self.algorithm not in {"ga", "pso"}:
            raise ValueError("algorithm must be 'ga' or 'pso'")
        if isinstance(self.evaluations, bool):
            raise TypeError("evaluations must be an integer")
        try:
            evaluations = operator.index(self.evaluations)
        except TypeError as exc:
            raise TypeError("evaluations must be an integer") from exc
        if evaluations < CEC_GA_POPULATION:
            raise ValueError("evaluations must include the initial population")
        if not np.isfinite(self.best_value) or not np.isfinite(
            self.initial_best_value
        ):
            raise ValueError("best values must be finite")
        if (
            not isinstance(self.initial_population_sha256, str)
            or len(self.initial_population_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.initial_population_sha256
            )
        ):
            raise ValueError("initial_population_sha256 must be lowercase SHA-256")

        best_point = _readonly(self.best_point, dtype=np.float64)
        checkpoint_evaluations = _readonly(
            self.checkpoint_evaluations, dtype=np.int64
        )
        checkpoint_best = _readonly(self.checkpoint_best, dtype=np.float64)
        final_population = _readonly(self.final_population, dtype=np.float64)
        if best_point.ndim != 1 or not np.isfinite(best_point).all():
            raise ValueError("best_point must be a finite vector")
        if (
            final_population.ndim != 2
            or final_population.shape[1:] != best_point.shape
            or not np.isfinite(final_population).all()
        ):
            raise ValueError("final_population must contain finite matching points")
        if (
            checkpoint_evaluations.ndim != 1
            or checkpoint_best.shape != checkpoint_evaluations.shape
            or len(checkpoint_evaluations) == 0
            or checkpoint_evaluations[-1] != evaluations
            or np.any(np.diff(checkpoint_evaluations) <= 0)
            or not np.isfinite(checkpoint_best).all()
            or np.any(np.diff(checkpoint_best) > 0.0)
            or checkpoint_best[-1] != self.best_value
        ):
            raise ValueError("checkpoint history is inconsistent")

        object.__setattr__(self, "evaluations", evaluations)
        object.__setattr__(self, "best_value", float(self.best_value))
        object.__setattr__(
            self, "initial_best_value", float(self.initial_best_value)
        )
        object.__setattr__(self, "best_point", best_point)
        object.__setattr__(
            self, "checkpoint_evaluations", checkpoint_evaluations
        )
        object.__setattr__(self, "checkpoint_best", checkpoint_best)
        object.__setattr__(self, "final_population", final_population)


def initial_population_sha256(population: np.ndarray) -> str:
    """Hash a finite two-dimensional population in a canonical float64 form."""

    values = np.asarray(population, dtype=np.float64)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("initial population must be a non-empty finite 2D array")
    canonical = np.ascontiguousarray(values, dtype="<f8")
    digest = hashlib.sha256()
    digest.update(b"cec-initial-population-v1\0")
    digest.update(np.asarray(canonical.shape, dtype="<i8").tobytes(order="C"))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _validate_inputs(
    objective: Objective,
    bounds: np.ndarray,
    budget: int,
    initial_population: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, int, str]:
    if not callable(objective):
        raise TypeError("objective must be callable")
    if isinstance(budget, bool):
        raise TypeError("budget must be an integer")
    try:
        budget_value = operator.index(budget)
    except TypeError as exc:
        raise TypeError("budget must be an integer") from exc
    if budget_value < CEC_GA_POPULATION:
        raise ValueError("budget must be at least 100 evaluations")
    if not isinstance(rng, np.random.Generator) or not isinstance(
        rng.bit_generator, np.random.PCG64
    ):
        raise TypeError("rng must be an explicit Generator backed by PCG64")

    bound_values = np.asarray(bounds, dtype=np.float64)
    if (
        bound_values.ndim != 2
        or bound_values.shape[0] < 1
        or bound_values.shape[1] != 2
        or not np.isfinite(bound_values).all()
        or np.any(bound_values[:, 0] >= bound_values[:, 1])
    ):
        raise ValueError("bounds must be a finite (dimension, 2) array with lower < upper")
    population = np.asarray(initial_population, dtype=np.float64)
    expected_shape = (CEC_GA_POPULATION, len(bound_values))
    if population.shape != expected_shape:
        raise ValueError(
            f"initial_population must contain exactly 100 points with shape {expected_shape}"
        )
    if not np.isfinite(population).all():
        raise ValueError("initial_population must contain only finite values")
    lower = bound_values[:, 0]
    upper = bound_values[:, 1]
    if np.any(population < lower) or np.any(population > upper):
        raise ValueError("initial_population must lie within bounds")
    population_hash = initial_population_sha256(population)
    return bound_values.copy(), population.copy(), budget_value, population_hash


def _evaluate(objective: Objective, candidates: np.ndarray) -> np.ndarray:
    objective_input = np.array(candidates, dtype=np.float64, copy=True, order="C")
    objective_input.setflags(write=False)
    raw_values = objective(objective_input)
    values = np.asarray(raw_values, dtype=np.float64)
    if values.shape != (len(candidates),) or not np.isfinite(values).all():
        raise ValueError("objective must return one finite value per candidate")
    return values.copy()


def _next_checkpoint(evaluations: int, budget: int) -> int:
    next_hundred = ((evaluations // 100) + 1) * 100
    return min(next_hundred, budget)


def _tournament(fitness: np.ndarray, rng: np.random.Generator) -> int:
    competitors = rng.integers(
        0,
        len(fitness),
        size=CEC_GA_SETTINGS.tournament_size,
    )
    return int(competitors[np.argmin(fitness[competitors])])


def _sbx_pair(
    first: np.ndarray,
    second: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    child_a = first.copy()
    child_b = second.copy()
    if rng.random() > CEC_GA_SETTINGS.crossover_probability:
        return child_a, child_b
    for gene in range(len(first)):
        if rng.random() > 0.5 or abs(first[gene] - second[gene]) <= 1e-14:
            continue
        low_parent = min(first[gene], second[gene])
        high_parent = max(first[gene], second[gene])
        distance = high_parent - low_parent
        random_value = rng.random()

        beta = 1.0 + 2.0 * (low_parent - lower[gene]) / distance
        alpha = 2.0 - beta ** (-(CEC_GA_SETTINGS.crossover_eta + 1.0))
        if random_value <= 1.0 / alpha:
            beta_q = (random_value * alpha) ** (
                1.0 / (CEC_GA_SETTINGS.crossover_eta + 1.0)
            )
        else:
            beta_q = (1.0 / (2.0 - random_value * alpha)) ** (
                1.0 / (CEC_GA_SETTINGS.crossover_eta + 1.0)
            )
        candidate_a = 0.5 * (
            low_parent + high_parent - beta_q * (high_parent - low_parent)
        )

        beta = 1.0 + 2.0 * (upper[gene] - high_parent) / distance
        alpha = 2.0 - beta ** (-(CEC_GA_SETTINGS.crossover_eta + 1.0))
        if random_value <= 1.0 / alpha:
            beta_q = (random_value * alpha) ** (
                1.0 / (CEC_GA_SETTINGS.crossover_eta + 1.0)
            )
        else:
            beta_q = (1.0 / (2.0 - random_value * alpha)) ** (
                1.0 / (CEC_GA_SETTINGS.crossover_eta + 1.0)
            )
        candidate_b = 0.5 * (
            low_parent + high_parent + beta_q * (high_parent - low_parent)
        )
        candidate_a = float(np.clip(candidate_a, lower[gene], upper[gene]))
        candidate_b = float(np.clip(candidate_b, lower[gene], upper[gene]))
        if rng.random() <= 0.5:
            child_a[gene], child_b[gene] = candidate_b, candidate_a
        else:
            child_a[gene], child_b[gene] = candidate_a, candidate_b
    return child_a, child_b


def _polynomial_mutation(
    genome: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    child = genome.copy()
    probability = 1.0 / len(child)
    for gene in range(len(child)):
        if rng.random() > probability:
            continue
        span = upper[gene] - lower[gene]
        delta_lower = (child[gene] - lower[gene]) / span
        delta_upper = (upper[gene] - child[gene]) / span
        random_value = rng.random()
        mutation_power = 1.0 / (CEC_GA_SETTINGS.mutation_eta + 1.0)
        if random_value <= 0.5:
            value = 2.0 * random_value + (1.0 - 2.0 * random_value) * (
                1.0 - delta_lower
            ) ** (CEC_GA_SETTINGS.mutation_eta + 1.0)
            delta = value**mutation_power - 1.0
        else:
            value = 2.0 * (1.0 - random_value) + 2.0 * (
                random_value - 0.5
            ) * (1.0 - delta_upper) ** (CEC_GA_SETTINGS.mutation_eta + 1.0)
            delta = 1.0 - value**mutation_power
        child[gene] = np.clip(child[gene] + delta * span, lower[gene], upper[gene])
    return child


def _ga_children(
    population: np.ndarray,
    fitness: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rng: np.random.Generator,
    required: int,
) -> np.ndarray:
    children: list[np.ndarray] = []
    while len(children) < required:
        first = population[_tournament(fitness, rng)]
        second = population[_tournament(fitness, rng)]
        child_a, child_b = _sbx_pair(first, second, lower, upper, rng)
        for child in (child_a, child_b):
            children.append(
                _polynomial_mutation(child, lower, upper, rng)
            )
            if len(children) == required:
                break
    return np.clip(np.stack(children, axis=0), lower, upper)


def optimise_cec_ga(
    objective: Objective,
    bounds: np.ndarray,
    *,
    budget: int,
    initial_population: np.ndarray,
    rng: np.random.Generator,
) -> OptimisationResult:
    """Minimise a CEC function with one-elite SBX/polynomial-mutation GA."""

    bound_values, population, budget_value, population_hash = _validate_inputs(
        objective, bounds, budget, initial_population, rng
    )
    lower = bound_values[:, 0]
    upper = bound_values[:, 1]
    fitness = _evaluate(objective, population)
    evaluations = CEC_GA_POPULATION
    initial_best = float(np.min(fitness))
    best_index = int(np.argmin(fitness))
    best_value = float(fitness[best_index])
    best_point = population[best_index].copy()
    checkpoint_evaluations = [evaluations]
    checkpoint_best = [best_value]

    while evaluations < budget_value:
        elite_index = int(np.argmin(fitness))
        elite = population[elite_index].copy()
        elite_fitness = float(fitness[elite_index])
        take = min(
            CEC_GA_SETTINGS.population - CEC_GA_SETTINGS.elite_count,
            budget_value - evaluations,
        )
        selected_children = _ga_children(
            population, fitness, lower, upper, rng, take
        )
        child_fitness_parts: list[np.ndarray] = []
        offset = 0
        while offset < take:
            checkpoint = _next_checkpoint(evaluations, budget_value)
            chunk_size = min(take - offset, checkpoint - evaluations)
            chunk = selected_children[offset : offset + chunk_size]
            values = _evaluate(objective, chunk)
            child_fitness_parts.append(values)
            local_index = int(np.argmin(values))
            if float(values[local_index]) < best_value:
                best_value = float(values[local_index])
                best_point = chunk[local_index].copy()
            evaluations += chunk_size
            offset += chunk_size
            if evaluations == checkpoint:
                checkpoint_evaluations.append(evaluations)
                checkpoint_best.append(best_value)

        child_fitness = np.concatenate(child_fitness_parts)
        if take == CEC_GA_SETTINGS.population - CEC_GA_SETTINGS.elite_count:
            population = np.concatenate((elite[None, :], selected_children), axis=0)
            fitness = np.concatenate(
                (np.asarray([elite_fitness], dtype=np.float64), child_fitness)
            )
        else:
            candidates = np.concatenate((population, selected_children), axis=0)
            candidate_fitness = np.concatenate((fitness, child_fitness))
            survivor_indices = np.argsort(candidate_fitness, kind="stable")[
                :CEC_GA_SETTINGS.population
            ]
            population = candidates[survivor_indices].copy()
            fitness = candidate_fitness[survivor_indices].copy()

    return OptimisationResult(
        algorithm="ga",
        best_point=best_point,
        best_value=best_value,
        evaluations=evaluations,
        initial_best_value=initial_best,
        initial_population_sha256=population_hash,
        checkpoint_evaluations=np.asarray(checkpoint_evaluations, dtype=np.int64),
        checkpoint_best=np.asarray(checkpoint_best, dtype=np.float64),
        final_population=population,
    )


def _pso_velocity_update(
    positions: np.ndarray,
    velocities: np.ndarray,
    personal_best_positions: np.ndarray,
    best_point: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    velocity_limit: np.ndarray,
    rng: np.random.Generator,
    *,
    update: PSOUpdate,
) -> tuple[np.ndarray, np.ndarray]:
    random_cognitive = rng.random(positions.shape)
    random_social = rng.random(positions.shape)
    proposed_velocities = (
        update.inertia * velocities
        + CEC_PSO_SETTINGS.cognitive
        * random_cognitive
        * (personal_best_positions - positions)
        + CEC_PSO_SETTINGS.social
        * random_social
        * (best_point - positions)
    )
    proposed_velocities = np.clip(
        proposed_velocities,
        -velocity_limit,
        velocity_limit,
    )
    raw_positions = positions + proposed_velocities
    proposed_positions = np.clip(raw_positions, lower, upper)
    clipped = raw_positions != proposed_positions
    proposed_velocities[clipped] = 0.0
    return proposed_positions, proposed_velocities


def optimise_cec_pso(
    objective: Objective,
    bounds: np.ndarray,
    *,
    budget: int,
    initial_population: np.ndarray,
    rng: np.random.Generator,
) -> OptimisationResult:
    """Minimise a CEC function with synchronous PSO and absorbing bounds."""

    bound_values, positions, budget_value, population_hash = _validate_inputs(
        objective, bounds, budget, initial_population, rng
    )
    lower = bound_values[:, 0]
    upper = bound_values[:, 1]
    span = upper - lower
    velocity_limit = CEC_PSO_SETTINGS.velocity_domain_fraction * span
    velocities = rng.uniform(
        -velocity_limit, velocity_limit, size=positions.shape
    )
    fitness = _evaluate(objective, positions)
    evaluations = CEC_PSO_SWARM
    personal_best_positions = positions.copy()
    personal_best_values = fitness.copy()
    best_index = int(np.argmin(personal_best_values))
    initial_best = float(personal_best_values[best_index])
    best_value = initial_best
    best_point = personal_best_positions[best_index].copy()
    checkpoint_evaluations = [evaluations]
    checkpoint_best = [best_value]

    for update in pso_update_schedule(budget_value):
        if evaluations != update.evaluations_before:
            raise RuntimeError('PSO update schedule drifted from objective accounting')
        proposed_positions, proposed_velocities = _pso_velocity_update(
            positions,
            velocities,
            personal_best_positions,
            best_point,
            lower,
            upper,
            velocity_limit,
            rng,
            update=update,
        )
        take = update.batch_size
        values = _evaluate(objective, proposed_positions[:take])
        positions[:take] = proposed_positions[:take]
        velocities[:take] = proposed_velocities[:take]
        fitness[:take] = values
        improved = values < personal_best_values[:take]
        improved_indices = np.flatnonzero(improved)
        if len(improved_indices):
            personal_best_positions[improved_indices] = positions[improved_indices]
            personal_best_values[improved_indices] = values[improved_indices]
        candidate_index = int(np.argmin(personal_best_values))
        candidate_value = float(personal_best_values[candidate_index])
        if candidate_value < best_value:
            best_value = candidate_value
            best_point = personal_best_positions[candidate_index].copy()
        evaluations += take
        checkpoint_evaluations.append(evaluations)
        checkpoint_best.append(best_value)

    return OptimisationResult(
        algorithm="pso",
        best_point=best_point,
        best_value=best_value,
        evaluations=evaluations,
        initial_best_value=initial_best,
        initial_population_sha256=population_hash,
        checkpoint_evaluations=np.asarray(checkpoint_evaluations, dtype=np.int64),
        checkpoint_best=np.asarray(checkpoint_best, dtype=np.float64),
        final_population=positions,
    )


__all__ = [
    "CECGASettings",
    "CECPSOSettings",
    "CEC_GA_SETTINGS",
    "CEC_GA_POPULATION",
    "CEC_PSO_SETTINGS",
    "CEC_PSO_SWARM",
    "OptimisationResult",
    "PSOUpdate",
    "cec_algorithm_parameters",
    "initial_population_sha256",
    "optimise_cec_ga",
    "optimise_cec_pso",
    "pso_update_schedule",
]
