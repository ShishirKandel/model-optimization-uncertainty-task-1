from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from task2.config import load_task2_config, manual_parameters
from task2.flc_genome import encode_parameters, repair_genome, rule_table_sha256
from task2.flc_optimisation import (
    FLCFitness,
    coverage_penalty,
    flc_fitness,
    population_fitness,
    surface_curvature_penalty,
)
from task2.reference_data import generate_reference_data, split_reference_data


@pytest.fixture(scope="module")
def training_frame() -> pd.DataFrame:
    frame = generate_reference_data(1200, seed=7085)
    return split_reference_data(frame, seed=7085).train


def test_manual_fitness_has_exact_frozen_decomposition(
    training_frame: pd.DataFrame,
) -> None:
    config = load_task2_config()
    genome = encode_parameters(config.flc)
    original_genome = genome.copy()
    original_frame = training_frame.copy(deep=True)

    result = flc_fitness(
        genome,
        training_frame,
        template=config.flc,
        diagnostics=config.diagnostics,
    )

    assert isinstance(result, FLCFitness)
    assert result.feasible is True
    assert np.isfinite(result.total)
    assert result.rmse >= 0.0
    assert result.normalized_rmse == pytest.approx(result.rmse / 200.0)
    assert result.total == pytest.approx(
        result.normalized_rmse
        + 0.05 * result.coverage_penalty
        + 0.01 * result.curvature_penalty
    )
    assert result.rule_table_sha256 == rule_table_sha256(config.flc)
    assert result.monotonicity_units == "HVAC percentage points per degree Celsius"
    np.testing.assert_array_equal(genome, original_genome)
    pd.testing.assert_frame_equal(training_frame, original_frame)


def test_coverage_penalty_uses_exact_three_partition_soft_deficit() -> None:
    parameters = manual_parameters()
    penalty = coverage_penalty(parameters, grid_points=1001, tau=0.50)

    expected_parts: list[float] = []
    for universe, fuzzy_sets in (
        (parameters.error_universe, parameters.error_sets),
        (parameters.outdoor_universe, parameters.outdoor_sets),
        (parameters.output_universe, parameters.output_sets),
    ):
        grid = np.linspace(*universe, 1001, dtype=np.float64)
        maxima = np.max(
            np.stack(
                [
                    _independent_membership(grid, item)
                    for item in fuzzy_sets
                ],
                axis=1,
            ),
            axis=1,
        )
        expected_parts.append(
            float(np.mean(np.maximum(0.0, 0.50 - maxima) / 0.50))
        )

    assert penalty == pytest.approx(float(np.mean(expected_parts)), abs=1e-15)
    assert 0.0 <= penalty <= 1.0


def _independent_membership(values, fuzzy_set):
    if fuzzy_set.left_shoulder:
        raw = np.where(
            values <= fuzzy_set.centre,
            1.0,
            1.0 - (values - fuzzy_set.centre) / fuzzy_set.width,
        )
    elif fuzzy_set.right_shoulder:
        raw = np.where(
            values >= fuzzy_set.centre,
            1.0,
            1.0 - (fuzzy_set.centre - values) / fuzzy_set.width,
        )
    else:
        raw = 1.0 - np.abs(values - fuzzy_set.centre) / fuzzy_set.width
    return np.clip(raw, 0.0, 1.0)


def test_curvature_is_mean_axis_second_difference_after_output_normalisation() -> None:
    surface = np.array(
        [
            [-100.0, -50.0, 50.0, 100.0],
            [-80.0, -20.0, 60.0, 100.0],
            [-40.0, 10.0, 80.0, 100.0],
        ],
        dtype=np.float64,
    )
    normalized = surface / 200.0
    expected = float(
        np.mean(
            np.concatenate(
                (
                    np.abs(np.diff(normalized, n=2, axis=0)).ravel(),
                    np.abs(np.diff(normalized, n=2, axis=1)).ravel(),
                )
            )
        )
    )
    assert surface_curvature_penalty(surface, output_range=200.0) == pytest.approx(
        expected,
        abs=1e-15,
    )


def test_population_fitness_is_rowwise_deterministic_and_manual_seeded(
    training_frame: pd.DataFrame,
) -> None:
    config = load_task2_config()
    manual = encode_parameters(config.flc)
    changed = manual.copy()
    changed[1::2] *= 1.01
    population = np.stack((manual, repair_genome(changed)), axis=0)
    original = population.copy()

    first = population_fitness(
        population,
        training_frame,
        template=config.flc,
        diagnostics=config.diagnostics,
    )
    second = population_fitness(
        population[::-1],
        training_frame.sample(frac=1.0, random_state=43),
        template=config.flc,
        diagnostics=config.diagnostics,
    )

    assert first.shape == (2,)
    assert first.dtype == np.float64
    np.testing.assert_array_equal(first, second[::-1])
    np.testing.assert_array_equal(population, original)


@pytest.mark.parametrize("bad_split", ["validation", "test"])
def test_training_fitness_rejects_nontraining_rows(
    training_frame: pd.DataFrame,
    bad_split: str,
) -> None:
    config = load_task2_config()
    changed = training_frame.copy(deep=True)
    changed.loc[0, "split"] = bad_split
    with pytest.raises(ValueError, match="only train"):
        flc_fitness(
            encode_parameters(config.flc),
            changed,
            template=config.flc,
            diagnostics=config.diagnostics,
        )


def test_training_fitness_rejects_wrong_or_duplicated_reference_identity(
    training_frame: pd.DataFrame,
) -> None:
    config = load_task2_config()
    genome = encode_parameters(config.flc)

    changed_target = training_frame.copy(deep=True)
    changed_target.loc[0, "target_command"] += 1.0
    with pytest.raises(ValueError, match="expert policy"):
        flc_fitness(
            genome,
            changed_target,
            template=config.flc,
            diagnostics=config.diagnostics,
        )

    duplicated = training_frame.copy(deep=True)
    duplicated.loc[1, "sample_id"] = duplicated.loc[0, "sample_id"]
    with pytest.raises(ValueError, match="sample_id"):
        flc_fitness(
            genome,
            duplicated,
            template=config.flc,
            diagnostics=config.diagnostics,
        )


def test_hard_monotonicity_gate_returns_infinite_total(
    training_frame: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = load_task2_config()

    def reversed_surface(parameters, *, grid_points):
        del parameters
        error_grid = np.linspace(-8.0, 8.0, grid_points)
        outdoor_grid = np.linspace(-10.0, 40.0, grid_points)
        surface = -3.0 * error_grid[:, None] + 2.0 * outdoor_grid[None, :]
        return error_grid, outdoor_grid, surface

    monkeypatch.setattr(
        "task2.flc_optimisation._control_surface",
        reversed_surface,
    )
    result = flc_fitness(
        encode_parameters(config.flc),
        training_frame,
        template=config.flc,
        diagnostics=config.diagnostics,
    )
    assert result.feasible is False
    assert np.isinf(result.total)
    assert result.minimum_error_slope == pytest.approx(-3.0)
    assert result.maximum_outdoor_slope == pytest.approx(2.0)
    assert np.isfinite(result.rmse)
    assert np.isfinite(result.coverage_penalty)
    assert np.isfinite(result.curvature_penalty)


@pytest.mark.parametrize(
    "change,match",
    [
        ({"minimum_error_slope": -1.5}, "frozen minimum_error_slope"),
        ({"maximum_outdoor_slope": 1.0}, "frozen maximum_outdoor_slope"),
        ({"curvature_grid_points": 43}, "frozen curvature_grid_points"),
    ],
)
def test_fitness_rejects_diagnostic_contract_drift(
    training_frame: pd.DataFrame,
    change: dict[str, float | int],
    match: str,
) -> None:
    config = load_task2_config()
    diagnostics = replace(config.diagnostics, **change)
    with pytest.raises(ValueError, match=match):
        flc_fitness(
            encode_parameters(config.flc),
            training_frame,
            template=config.flc,
            diagnostics=diagnostics,
        )
