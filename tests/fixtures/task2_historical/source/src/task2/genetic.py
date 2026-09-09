"""A deterministic bounded real-coded genetic algorithm."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import operator

import numpy as np


Objective = Callable[[np.ndarray], np.ndarray]
Repair = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 80
    generations: int = 120
    elite_count: int = 2
    tournament_size: int = 3
    crossover_probability: float = 0.90
    crossover_eta: float = 15.0
    mutation_probability: float | None = None
    mutation_eta: float = 20.0

    def __post_init__(self) -> None:
        integer_fields = {
            "population_size": self.population_size,
            "generations": self.generations,
            "elite_count": self.elite_count,
            "tournament_size": self.tournament_size,
        }
        for name, value in integer_fields.items():
            try:
                converted = operator.index(value)
            except TypeError as exc:
                raise TypeError(f"{name} must be an integer") from exc
            if isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            object.__setattr__(self, name, converted)
        if self.population_size < 2:
            raise ValueError("population_size must be at least two")
        if self.generations < 0:
            raise ValueError("generations must be non-negative")
        if not 1 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be in [1, population_size)")
        if not 2 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be in [2, population_size]")
        if not 0.0 <= self.crossover_probability <= 1.0:
            raise ValueError("crossover_probability must be in [0, 1]")
        if self.crossover_eta <= 0.0:
            raise ValueError("crossover_eta must be positive")
        if self.mutation_probability is not None and not (
            0.0 <= self.mutation_probability <= 1.0
        ):
            raise ValueError("mutation_probability must be in [0, 1]")
        if self.mutation_eta <= 0.0:
            raise ValueError("mutation_eta must be positive")


@dataclass(frozen=True)
class GAResult:
    best_genome: np.ndarray
    best_fitness: float
    history: np.ndarray
    generation_best_genomes: np.ndarray
    evaluations: int
    initial_best_fitness: float
    initial_population: np.ndarray
    final_population: np.ndarray
    final_fitness: np.ndarray


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def _validate_bounds(bounds: np.ndarray) -> np.ndarray:
    values = np.asarray(bounds, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != 2
        or values.shape[0] < 1
        or not np.isfinite(values).all()
        or np.any(values[:, 0] >= values[:, 1])
    ):
        raise ValueError("bounds must be a finite (genes, 2) array with lower < upper")
    return values.copy()


def _evaluate(objective: Objective, population: np.ndarray) -> np.ndarray:
    raw = objective(population.copy())
    values = np.asarray(raw, dtype=np.float64)
    if values.shape != (len(population),):
        raise ValueError("objective must return one fitness value per genome")
    return np.where(np.isfinite(values), values, np.inf)


def _repair_one(
    genome: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    repair: Repair | None,
) -> np.ndarray:
    candidate = np.asarray(genome, dtype=np.float64).copy()
    if candidate.shape != lower.shape:
        raise ValueError("genome has the wrong number of genes")
    if repair is not None:
        candidate = np.asarray(repair(candidate.copy()), dtype=np.float64)
        if candidate.shape != lower.shape:
            raise ValueError("repair must return one genome with unchanged shape")
    if not np.isfinite(candidate).all():
        raise ValueError("genomes and repaired genomes must be finite")
    return np.clip(candidate, lower, upper)


def _tournament(
    fitness: np.ndarray, tournament_size: int, rng: np.random.Generator
) -> int:
    competitors = rng.integers(0, len(fitness), size=tournament_size)
    return int(competitors[np.argmin(fitness[competitors])])


def _sbx_pair(
    first: np.ndarray,
    second: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    probability: float,
    eta: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    child_a = first.copy()
    child_b = second.copy()
    if rng.random() > probability:
        return child_a, child_b
    for gene in range(len(first)):
        if rng.random() > 0.5 or abs(first[gene] - second[gene]) <= 1e-14:
            continue
        low_parent = min(first[gene], second[gene])
        high_parent = max(first[gene], second[gene])
        distance = high_parent - low_parent
        random_value = rng.random()

        beta = 1.0 + 2.0 * (low_parent - lower[gene]) / distance
        alpha = 2.0 - beta ** (-(eta + 1.0))
        if random_value <= 1.0 / alpha:
            beta_q = (random_value * alpha) ** (1.0 / (eta + 1.0))
        else:
            beta_q = (1.0 / (2.0 - random_value * alpha)) ** (
                1.0 / (eta + 1.0)
            )
        candidate_a = 0.5 * (
            low_parent + high_parent - beta_q * (high_parent - low_parent)
        )

        beta = 1.0 + 2.0 * (upper[gene] - high_parent) / distance
        alpha = 2.0 - beta ** (-(eta + 1.0))
        if random_value <= 1.0 / alpha:
            beta_q = (random_value * alpha) ** (1.0 / (eta + 1.0))
        else:
            beta_q = (1.0 / (2.0 - random_value * alpha)) ** (
                1.0 / (eta + 1.0)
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
    probability: float,
    eta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    child = genome.copy()
    for gene in range(len(child)):
        if rng.random() > probability:
            continue
        span = upper[gene] - lower[gene]
        delta_lower = (child[gene] - lower[gene]) / span
        delta_upper = (upper[gene] - child[gene]) / span
        random_value = rng.random()
        mutation_power = 1.0 / (eta + 1.0)
        if random_value <= 0.5:
            value = 2.0 * random_value + (1.0 - 2.0 * random_value) * (
                1.0 - delta_lower
            ) ** (eta + 1.0)
            delta = value**mutation_power - 1.0
        else:
            value = 2.0 * (1.0 - random_value) + 2.0 * (
                random_value - 0.5
            ) * (1.0 - delta_upper) ** (eta + 1.0)
            delta = 1.0 - value**mutation_power
        child[gene] = np.clip(child[gene] + delta * span, lower[gene], upper[gene])
    return child


def real_coded_ga(
    objective: Objective,
    bounds: np.ndarray,
    config: GAConfig,
    rng: np.random.Generator,
    repair: Repair | None = None,
    initial_genomes: np.ndarray | None = None,
) -> GAResult:
    """Minimize a vectorized objective with SBX, polynomial mutation, and elitism."""

    if not callable(objective):
        raise TypeError("objective must be callable")
    if not isinstance(config, GAConfig):
        raise TypeError("config must be a GAConfig")
    if not isinstance(rng, np.random.Generator) or not isinstance(
        rng.bit_generator, np.random.PCG64
    ):
        raise TypeError("rng must be an explicit Generator backed by PCG64")
    if repair is not None and not callable(repair):
        raise TypeError("repair must be callable")

    bound_values = _validate_bounds(bounds)
    lower = bound_values[:, 0]
    upper = bound_values[:, 1]
    gene_count = len(lower)
    mutation_probability = (
        1.0 / gene_count
        if config.mutation_probability is None
        else config.mutation_probability
    )
    population = rng.uniform(
        lower, upper, size=(config.population_size, gene_count)
    ).astype(np.float64, copy=False)

    if initial_genomes is not None:
        supplied = np.asarray(initial_genomes, dtype=np.float64)
        if supplied.ndim == 1:
            supplied = supplied[None, :]
        if supplied.ndim != 2 or supplied.shape[1] != gene_count:
            raise ValueError("initial_genomes has the wrong shape")
        if len(supplied) > config.population_size:
            raise ValueError("initial_genomes exceeds population_size")
        if not np.isfinite(supplied).all():
            raise ValueError("initial_genomes must be finite")
        population[: len(supplied)] = supplied

    population = np.stack(
        [_repair_one(row, lower, upper, repair) for row in population],
        axis=0,
    )
    initial_population = population.copy()
    fitness = _evaluate(objective, population)
    evaluations = config.population_size
    if not np.isfinite(fitness).any():
        raise ValueError("all initial population fitness values are invalid")
    initial_best_fitness = float(np.min(fitness))
    history = [initial_best_fitness]
    generation_best_genomes = [population[int(np.argmin(fitness))].copy()]

    offspring_count = config.population_size - config.elite_count
    for _ in range(config.generations):
        elite_indices = np.argsort(fitness, kind="stable")[: config.elite_count]
        elites = population[elite_indices].copy()
        elite_fitness = fitness[elite_indices].copy()
        children: list[np.ndarray] = []
        while len(children) < offspring_count:
            first = population[
                _tournament(fitness, config.tournament_size, rng)
            ]
            second = population[
                _tournament(fitness, config.tournament_size, rng)
            ]
            child_a, child_b = _sbx_pair(
                first,
                second,
                lower,
                upper,
                config.crossover_probability,
                config.crossover_eta,
                rng,
            )
            for child in (child_a, child_b):
                child = _polynomial_mutation(
                    child,
                    lower,
                    upper,
                    mutation_probability,
                    config.mutation_eta,
                    rng,
                )
                children.append(_repair_one(child, lower, upper, repair))
                if len(children) == offspring_count:
                    break
        offspring = np.stack(children, axis=0)
        offspring_fitness = _evaluate(objective, offspring)
        evaluations += offspring_count
        population = np.concatenate((elites, offspring), axis=0)
        fitness = np.concatenate((elite_fitness, offspring_fitness), axis=0)
        history.append(float(np.min(fitness)))
        generation_best_genomes.append(population[int(np.argmin(fitness))].copy())

    best_index = int(np.argmin(fitness))
    return GAResult(
        best_genome=_readonly(population[best_index]),
        best_fitness=float(fitness[best_index]),
        history=_readonly(np.asarray(history, dtype=np.float64)),
        generation_best_genomes=_readonly(
            np.stack(generation_best_genomes, axis=0)
        ),
        evaluations=evaluations,
        initial_best_fitness=initial_best_fitness,
        initial_population=_readonly(initial_population),
        final_population=_readonly(population),
        final_fitness=_readonly(fitness),
    )


__all__ = ["GAConfig", "GAResult", "real_coded_ga"]
