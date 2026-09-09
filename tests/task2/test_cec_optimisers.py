from __future__ import annotations

import numpy as np
import pytest

from task2.cec_optimisers import (
    CEC_GA_POPULATION,
    CEC_PSO_SWARM,
    OptimisationResult,
    initial_population_sha256,
    optimise_cec_ga,
    optimise_cec_pso,
)


def _pcg64(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


def _initial(dimension: int, seed: int = 7085) -> np.ndarray:
    return _pcg64(seed).uniform(-4.0, 4.0, size=(100, dimension))


@pytest.mark.parametrize("optimiser", [optimise_cec_ga, optimise_cec_pso])
def test_nonround_budget_is_exact_and_checkpoints_hit_exact_counts(optimiser) -> None:
    calls: list[int] = []
    seen: list[np.ndarray] = []

    def counted_sphere(population: np.ndarray) -> np.ndarray:
        calls.append(len(population))
        seen.append(population.copy())
        assert np.all(population >= -5.0)
        assert np.all(population <= 5.0)
        return np.sum(np.square(population), axis=1)

    result = optimiser(
        counted_sphere,
        np.tile(np.array([[-5.0, 5.0]]), (3, 1)),
        budget=237,
        initial_population=_initial(3),
        rng=_pcg64(91),
    )

    assert isinstance(result, OptimisationResult)
    assert sum(calls) == 237
    assert result.evaluations == 237
    np.testing.assert_array_equal(result.checkpoint_evaluations, [100, 200, 237])
    assert np.all(np.diff(result.checkpoint_best) <= 0.0)
    assert result.best_value == result.checkpoint_best[-1]
    assert np.isfinite(np.concatenate(seen)).all()


@pytest.mark.parametrize("optimiser", [optimise_cec_ga, optimise_cec_pso])
def test_same_stream_repeats_and_changed_stream_changes_trajectory(optimiser) -> None:
    bounds = np.tile(np.array([[-5.0, 5.0]]), (2, 1))
    initial = _initial(2)

    def sphere(population: np.ndarray) -> np.ndarray:
        return np.sum(np.square(population), axis=1)

    first = optimiser(
        sphere,
        bounds,
        budget=401,
        initial_population=initial,
        rng=_pcg64(7),
    )
    repeat = optimiser(
        sphere,
        bounds,
        budget=401,
        initial_population=initial,
        rng=_pcg64(7),
    )
    changed = optimiser(
        sphere,
        bounds,
        budget=401,
        initial_population=initial,
        rng=_pcg64(8),
    )

    np.testing.assert_array_equal(first.best_point, repeat.best_point)
    np.testing.assert_array_equal(first.checkpoint_best, repeat.checkpoint_best)
    assert first.best_value == repeat.best_value
    assert not np.array_equal(first.checkpoint_best, changed.checkpoint_best)


def test_algorithms_share_initial_population_without_mutating_it() -> None:
    bounds = np.tile(np.array([[-5.0, 5.0]]), (4, 1))
    initial = _initial(4)
    original = initial.copy()

    def sphere(population: np.ndarray) -> np.ndarray:
        return np.sum(np.square(population), axis=1)

    ga = optimise_cec_ga(
        sphere,
        bounds,
        budget=317,
        initial_population=initial.copy(),
        rng=_pcg64(100),
    )
    pso = optimise_cec_pso(
        sphere,
        bounds,
        budget=317,
        initial_population=initial.copy(),
        rng=_pcg64(200),
    )

    np.testing.assert_array_equal(initial, original)
    expected_hash = initial_population_sha256(initial)
    assert ga.initial_population_sha256 == expected_hash
    assert pso.initial_population_sha256 == expected_hash
    assert ga.initial_best_value == pso.initial_best_value
    assert ga.algorithm == "ga"
    assert pso.algorithm == "pso"


@pytest.mark.parametrize("optimiser", [optimise_cec_ga, optimise_cec_pso])
def test_results_are_defensive_readonly_copies(optimiser) -> None:
    initial = _initial(2)
    result = optimiser(
        lambda population: np.sum(np.square(population), axis=1),
        np.tile(np.array([[-5.0, 5.0]]), (2, 1)),
        budget=211,
        initial_population=initial,
        rng=_pcg64(42),
    )
    for values in (
        result.best_point,
        result.checkpoint_evaluations,
        result.checkpoint_best,
        result.final_population,
    ):
        assert values.flags.writeable is False
        with pytest.raises(ValueError):
            values.flat[0] = 999.0


def test_frozen_population_sizes_and_algorithm_settings_are_exposed() -> None:
    assert CEC_GA_POPULATION == 100
    assert CEC_PSO_SWARM == 100


@pytest.mark.parametrize("optimiser", [optimise_cec_ga, optimise_cec_pso])
def test_legacy_global_numpy_random_is_never_used(
    optimiser,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("legacy global NumPy RNG was used")

    for name in ("seed", "random", "rand", "randn", "uniform", "choice"):
        monkeypatch.setattr(np.random, name, forbidden, raising=False)
    result = optimiser(
        lambda population: np.sum(np.square(population), axis=1),
        np.tile(np.array([[-5.0, 5.0]]), (2, 1)),
        budget=205,
        initial_population=_initial(2),
        rng=_pcg64(4),
    )
    assert result.evaluations == 205


@pytest.mark.parametrize("optimiser", [optimise_cec_ga, optimise_cec_pso])
@pytest.mark.parametrize(
    "budget,initial,rng,match",
    [
        (99, _initial(2), _pcg64(1), "budget"),
        (True, _initial(2), _pcg64(1), "budget"),
        (200, np.zeros((99, 2)), _pcg64(1), "100"),
        (200, np.full((100, 2), np.nan), _pcg64(1), "finite"),
        (200, _initial(2), np.random.Generator(np.random.Philox(1)), "PCG64"),
    ],
)
def test_invalid_budget_population_and_rng_fail_closed(
    optimiser,
    budget,
    initial,
    rng,
    match: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        optimiser(
            lambda population: np.sum(np.square(population), axis=1),
            np.tile(np.array([[-5.0, 5.0]]), (2, 1)),
            budget=budget,
            initial_population=initial,
            rng=rng,
        )


@pytest.mark.parametrize("optimiser", [optimise_cec_ga, optimise_cec_pso])
def test_invalid_bounds_and_objective_outputs_fail_closed(optimiser) -> None:
    with pytest.raises(ValueError, match="bounds"):
        optimiser(
            lambda population: np.sum(np.square(population), axis=1),
            np.array([[-1.0, -1.0], [-2.0, 2.0]]),
            budget=200,
            initial_population=_initial(2),
            rng=_pcg64(1),
        )
    with pytest.raises(ValueError, match="one finite"):
        optimiser(
            lambda population: np.array([0.0]),
            np.tile(np.array([[-5.0, 5.0]]), (2, 1)),
            budget=200,
            initial_population=_initial(2),
            rng=_pcg64(1),
        )


@pytest.mark.parametrize(
    (
        'dimension',
        'budget',
        'expected_updates',
        'middle_index',
        'middle_evaluations',
        'final_index',
        'final_evaluations',
    ),
    [
        (2, 20_000, 199, 99, 10_000, 198, 19_900),
        (10, 100_000, 999, 499, 50_000, 998, 99_900),
    ],
)
def test_pso_executes_endpoint_inertia_schedule_from_one_runtime_contract(
    monkeypatch: pytest.MonkeyPatch,
    dimension: int,
    budget: int,
    expected_updates: int,
    middle_index: int,
    middle_evaluations: int,
    final_index: int,
    final_evaluations: int,
) -> None:
    import task2.cec_optimisers as optimisers

    observed = []
    original = optimisers._pso_velocity_update

    def observed_update(*args, **kwargs):
        observed.append(kwargs['update'])
        return original(*args, **kwargs)

    monkeypatch.setattr(optimisers, '_pso_velocity_update', observed_update)
    result = optimisers.optimise_cec_pso(
        lambda population: np.sum(np.square(population), axis=1),
        np.tile(np.array([[-5.0, 5.0]]), (dimension, 1)),
        budget=budget,
        initial_population=_initial(dimension),
        rng=_pcg64(704),
    )

    assert result.evaluations == budget
    assert len(observed) == expected_updates
    assert (
        observed[0].index,
        observed[0].evaluations_before,
        observed[0].batch_size,
        observed[0].fraction,
        observed[0].inertia,
    ) == (0, 100, 100, 0.0, 0.9)
    assert observed[middle_index].index == middle_index
    assert observed[middle_index].evaluations_before == middle_evaluations
    assert observed[middle_index].fraction == pytest.approx(0.5)
    assert observed[middle_index].inertia == pytest.approx(0.65)
    assert (
        observed[-1].index,
        observed[-1].evaluations_before,
        observed[-1].batch_size,
        observed[-1].fraction,
        observed[-1].inertia,
    ) == (final_index, final_evaluations, 100, 1.0, 0.4)

    parameters = optimisers.cec_algorithm_parameters('pso', dimension, budget)
    assert parameters['update_count'] == expected_updates
    assert parameters['middle_update_index'] == middle_index
    assert parameters['middle_preupdate_evaluations'] == middle_evaluations
    assert parameters['middle_inertia'] == pytest.approx(0.65)
    assert parameters['final_update_index'] == final_index
    assert parameters['final_preupdate_evaluations'] == final_evaluations
    assert parameters['final_inertia'] == 0.4


def test_pso_truncated_final_update_uses_terminal_inertia_and_exact_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import task2.cec_optimisers as optimisers

    observed = []
    original = optimisers._pso_velocity_update

    def observed_update(*args, **kwargs):
        observed.append(kwargs['update'])
        return original(*args, **kwargs)

    monkeypatch.setattr(optimisers, '_pso_velocity_update', observed_update)
    calls = []

    def sphere(population: np.ndarray) -> np.ndarray:
        calls.append(len(population))
        return np.sum(np.square(population), axis=1)

    result = optimisers.optimise_cec_pso(
        sphere,
        np.tile(np.array([[-5.0, 5.0]]), (2, 1)),
        budget=237,
        initial_population=_initial(2),
        rng=_pcg64(705),
    )

    assert sum(calls) == result.evaluations == 237
    assert observed[-1].evaluations_before == 200
    assert observed[-1].batch_size == 37
    assert observed[-1].fraction == 1.0
    assert observed[-1].inertia == 0.4


def test_pso_absorbing_bounds_never_expose_out_of_domain_points() -> None:
    initial = np.full((100, 2), 0.999999, dtype=np.float64)
    observed: list[np.ndarray] = []

    def objective(population: np.ndarray) -> np.ndarray:
        observed.append(population.copy())
        if np.any(population < -1.0) or np.any(population > 1.0):
            raise AssertionError("PSO evaluated an out-of-domain point")
        return -np.sum(population, axis=1)

    result = optimise_cec_pso(
        objective,
        np.array([[-1.0, 1.0], [-1.0, 1.0]]),
        budget=500,
        initial_population=initial,
        rng=_pcg64(999),
    )
    assert len(observed) >= 5
    assert np.all(result.final_population >= -1.0)
    assert np.all(result.final_population <= 1.0)
