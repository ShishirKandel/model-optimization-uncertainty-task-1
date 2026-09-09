from __future__ import annotations

import numpy as np
import pytest

from task2.genetic import GAConfig, real_coded_ga


def _pcg64(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


def _sphere(population: np.ndarray) -> np.ndarray:
    return np.sum(np.square(population), axis=1)


def test_same_seed_repeats_and_different_seed_changes_result() -> None:
    bounds = np.array([[-5.0, 5.0], [-5.0, 5.0]], dtype=np.float64)
    config = GAConfig(population_size=24, generations=20, elite_count=2)
    first = real_coded_ga(_sphere, bounds, config, _pcg64(7085))
    repeat = real_coded_ga(_sphere, bounds, config, _pcg64(7085))
    changed = real_coded_ga(_sphere, bounds, config, _pcg64(7086))

    np.testing.assert_array_equal(first.best_genome, repeat.best_genome)
    np.testing.assert_array_equal(first.history, repeat.history)
    assert first.best_fitness == repeat.best_fitness
    assert not np.array_equal(first.history, changed.history)


def test_elites_are_not_reevaluated_and_accounting_is_exact() -> None:
    call_sizes: list[int] = []

    def counted_sphere(population: np.ndarray) -> np.ndarray:
        call_sizes.append(len(population))
        return _sphere(population)

    config = GAConfig(population_size=12, generations=7, elite_count=2)
    result = real_coded_ga(
        counted_sphere,
        np.array([[-3.0, 3.0], [-3.0, 3.0]], dtype=np.float64),
        config,
        _pcg64(10),
    )
    assert call_sizes == [12] + [10] * 7
    assert result.evaluations == 12 + 7 * 10
    assert result.history.shape == (8,)
    assert np.all(np.diff(result.history) <= 0.0)


def test_generation_best_genomes_bind_every_history_value_and_initial_seed() -> None:
    bounds = np.array([[-5.0, 5.0], [-5.0, 5.0]], dtype=np.float64)
    supplied = np.array([0.25, -0.50], dtype=np.float64)
    original = supplied.copy()
    result = real_coded_ga(
        _sphere,
        bounds,
        GAConfig(population_size=10, generations=4, elite_count=2),
        _pcg64(7085),
        initial_genomes=supplied,
    )

    assert result.initial_population.shape == (10, 2)
    assert any(np.array_equal(row, supplied) for row in result.initial_population)
    assert result.generation_best_genomes.shape == (5, 2)
    np.testing.assert_allclose(
        np.sum(np.square(result.generation_best_genomes), axis=1),
        result.history,
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_array_equal(supplied, original)
    assert result.initial_population.flags.writeable is False
    assert result.generation_best_genomes.flags.writeable is False


def test_nan_and_infinite_fitness_are_invalid_but_finite_candidates_continue() -> None:
    def partly_invalid(population: np.ndarray) -> np.ndarray:
        result = _sphere(population)
        result[population[:, 0] > 0.0] = np.nan
        result[population[:, 1] > 1.0] = np.inf
        return result

    result = real_coded_ga(
        partly_invalid,
        np.array([[-2.0, 2.0], [-2.0, 2.0]], dtype=np.float64),
        GAConfig(population_size=20, generations=8, elite_count=2),
        _pcg64(22),
    )
    assert np.isfinite(result.best_fitness)
    assert not np.isnan(result.final_fitness).any()
    assert result.best_genome[0] <= 0.0


def test_all_invalid_initial_population_fails_explicitly() -> None:
    def invalid(population: np.ndarray) -> np.ndarray:
        return np.full(len(population), np.nan, dtype=np.float64)

    with pytest.raises(ValueError, match="all.*invalid"):
        real_coded_ga(
            invalid,
            np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float64),
            GAConfig(population_size=8, generations=3, elite_count=1),
            _pcg64(1),
        )


def test_fixed_seed_sphere_improves_over_initial_best_and_respects_bounds() -> None:
    bounds = np.array([[-5.0, 5.0], [-2.0, 3.0]], dtype=np.float64)
    result = real_coded_ga(
        _sphere,
        bounds,
        GAConfig(population_size=30, generations=40, elite_count=2),
        _pcg64(7085),
    )
    assert result.best_fitness < result.initial_best_fitness
    assert np.all(result.final_population >= bounds[:, 0])
    assert np.all(result.final_population <= bounds[:, 1])
    assert result.best_genome.dtype == np.float64


def test_explicit_initial_genomes_and_repair_are_used_without_mutating_inputs() -> None:
    bounds = np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
    initial = np.array([[2.0, -2.0], [0.5, 0.5]], dtype=np.float64)
    original = initial.copy()
    repaired_inputs: list[np.ndarray] = []

    def repair(genome: np.ndarray) -> np.ndarray:
        repaired_inputs.append(genome.copy())
        return np.clip(genome, -0.75, 0.75)

    result = real_coded_ga(
        _sphere,
        bounds,
        GAConfig(population_size=8, generations=2, elite_count=1),
        _pcg64(5),
        repair=repair,
        initial_genomes=initial,
    )
    np.testing.assert_array_equal(initial, original)
    assert len(repaired_inputs) >= 8
    assert np.max(np.abs(result.final_population)) <= 0.75


def test_legacy_global_numpy_rng_is_never_used(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("legacy global NumPy RNG was used")

    for name in ("seed", "random", "rand", "randn", "uniform", "choice", "permutation"):
        monkeypatch.setattr(np.random, name, forbidden, raising=False)
    result = real_coded_ga(
        _sphere,
        np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float64),
        GAConfig(population_size=10, generations=3, elite_count=1),
        _pcg64(9),
    )
    assert np.isfinite(result.best_fitness)


def test_non_pcg64_generator_is_rejected() -> None:
    with pytest.raises(TypeError, match="PCG64"):
        real_coded_ga(
            _sphere,
            np.array([[-1.0, 1.0]], dtype=np.float64),
            GAConfig(population_size=6, generations=1, elite_count=1),
            np.random.Generator(np.random.Philox(1)),
        )


@pytest.mark.parametrize(
    "bounds",
    [
        np.array([[-1.0, -1.0]], dtype=np.float64),
        np.array([[1.0, -1.0]], dtype=np.float64),
        np.array([[np.nan, 1.0]], dtype=np.float64),
        np.array([-1.0, 1.0], dtype=np.float64),
    ],
)
def test_invalid_bounds_are_rejected(bounds: np.ndarray) -> None:
    with pytest.raises(ValueError, match="bounds"):
        real_coded_ga(
            _sphere,
            bounds,
            GAConfig(population_size=6, generations=1, elite_count=1),
            _pcg64(1),
        )


def test_objective_shape_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="one fitness"):
        real_coded_ga(
            lambda population: np.array([0.0]),
            np.array([[-1.0, 1.0], [-1.0, 1.0]], dtype=np.float64),
            GAConfig(population_size=6, generations=1, elite_count=1),
            _pcg64(1),
        )
