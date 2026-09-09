from __future__ import annotations

import numpy as np
import pytest

from task2.config import manual_parameters
from task2.flc_genome import (
    decode_genome,
    encode_parameters,
    first_order_sugeno_gene_count,
    genome_bounds,
    monotonicity_diagnostics,
    repair_genome,
    rule_table_sha256,
    zero_order_sugeno_gene_count,
)


def test_mamdani_genome_is_exactly_30_interleaved_float64_genes() -> None:
    parameters = manual_parameters()
    genome = encode_parameters(parameters)
    assert genome.shape == (30,)
    assert genome.dtype == np.float64
    np.testing.assert_array_equal(
        genome[:6],
        np.array(
            [
                parameters.error_sets[0].centre,
                parameters.error_sets[0].width,
                parameters.error_sets[1].centre,
                parameters.error_sets[1].width,
                parameters.error_sets[2].centre,
                parameters.error_sets[2].width,
            ],
            dtype=np.float64,
        ),
    )


def test_manual_parameters_round_trip_exactly_without_genome_mutation() -> None:
    parameters = manual_parameters()
    genome = encode_parameters(parameters)
    original = genome.copy()
    decoded = decode_genome(genome)
    assert decoded == parameters
    np.testing.assert_array_equal(genome, original)


def test_repair_is_idempotent_and_produces_ordered_supported_partitions() -> None:
    raw = np.linspace(500.0, -500.0, 30, dtype=np.float64)
    original = raw.copy()
    repaired = repair_genome(raw)
    repeated = repair_genome(repaired)
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_array_equal(repaired, repeated)
    decoded = decode_genome(repaired)

    for universe, fuzzy_sets in (
        (decoded.error_universe, decoded.error_sets),
        (decoded.outdoor_universe, decoded.outdoor_sets),
        (decoded.output_universe, decoded.output_sets),
    ):
        span = universe[1] - universe[0]
        centres = np.array([item.centre for item in fuzzy_sets])
        widths = np.array([item.width for item in fuzzy_sets])
        assert np.all(np.diff(centres) >= 0.02 * span - 1e-12)
        assert np.all(widths >= 0.08 * span)
        assert np.all(widths <= 0.75 * span)
        assert fuzzy_sets[0].centre - fuzzy_sets[0].width <= universe[0]
        assert fuzzy_sets[-1].centre + fuzzy_sets[-1].width >= universe[1]
        required = np.diff(centres)
        available = 0.75 * (widths[:-1] + widths[1:])
        assert np.all(available >= required - 1e-12)


def test_repair_is_bitwise_idempotent_at_floating_point_block_boundary() -> None:
    rng = np.random.Generator(np.random.PCG64(123))
    raw = np.empty(30, dtype=np.float64)
    for _ in range(1494):
        raw = rng.normal(0.0, 300.0, 30)
    repaired = repair_genome(raw)
    np.testing.assert_array_equal(repair_genome(repaired), repaired)


def test_decode_preserves_names_shoulders_grid_and_immutable_rule_hash() -> None:
    manual = manual_parameters()
    raw = encode_parameters(manual)
    raw[::2] = raw[::-2]
    decoded = decode_genome(repair_genome(raw))

    assert tuple(item.name for item in decoded.all_sets) == tuple(
        item.name for item in manual.all_sets
    )
    assert tuple((item.left_shoulder, item.right_shoulder) for item in decoded.all_sets) == tuple(
        (item.left_shoulder, item.right_shoulder) for item in manual.all_sets
    )
    assert decoded.output_grid_points == manual.output_grid_points
    assert decoded.rule_table == manual.rule_table
    assert rule_table_sha256(decoded) == rule_table_sha256(manual)


def test_reported_sugeno_alternative_gene_counts_are_exact() -> None:
    assert zero_order_sugeno_gene_count(input_memberships=8, rules=15) == 31
    assert (
        first_order_sugeno_gene_count(input_memberships=8, rules=15, inputs=2)
        == 61
    )


def test_genome_bounds_match_each_partition_universe_and_width_limits() -> None:
    parameters = manual_parameters()
    bounds = genome_bounds(parameters)
    assert bounds.shape == (30, 2)
    for set_index, fuzzy_set in enumerate(parameters.all_sets):
        if set_index < 5:
            universe = parameters.error_universe
        elif set_index < 8:
            universe = parameters.outdoor_universe
        else:
            universe = parameters.output_universe
        span = universe[1] - universe[0]
        np.testing.assert_array_equal(bounds[2 * set_index], universe)
        np.testing.assert_allclose(
            bounds[2 * set_index + 1], [0.08 * span, 0.75 * span]
        )


@pytest.mark.parametrize(
    "genome,match",
    [
        (np.zeros(29, dtype=np.float64), "30"),
        (np.zeros(31, dtype=np.float64), "30"),
        (np.full(30, np.nan, dtype=np.float64), "finite"),
        (np.zeros((15, 2), dtype=np.float64), "one-dimensional"),
    ],
)
def test_invalid_genomes_fail_closed(genome: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        repair_genome(genome)
    with pytest.raises(ValueError, match=match):
        decode_genome(genome)


def test_monotonicity_diagnostics_are_resolution_normalized_slopes() -> None:
    for points in (41, 101):
        error_grid = np.linspace(-8.0, 8.0, points)
        outdoor_grid = np.linspace(-10.0, 40.0, points)
        surface = 3.0 * error_grid[:, None] - 0.5 * outdoor_grid[None, :]
        diagnostics = monotonicity_diagnostics(surface, error_grid, outdoor_grid)
        assert diagnostics["minimum_error_slope"] == pytest.approx(3.0)
        assert diagnostics["maximum_outdoor_slope"] == pytest.approx(-0.5)
        assert diagnostics["feasible"] is True
        assert diagnostics["units"] == "HVAC percentage points per degree Celsius"

    reversed_surface = (
        -3.0 * error_grid[:, None] + 2.0 * outdoor_grid[None, :]
    )
    reversed_diagnostics = monotonicity_diagnostics(
        reversed_surface, error_grid, outdoor_grid
    )
    assert reversed_diagnostics["feasible"] is False
