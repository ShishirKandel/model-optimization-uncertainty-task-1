from __future__ import annotations

import numpy as np
import pytest

from task2.config import load_task2_config, manual_parameters
from task2.contracts import FuzzySet
from task2.membership import membership_matrix, triangular_membership


def test_triangle_has_hand_derived_support_and_peak_values() -> None:
    fuzzy_set = FuzzySet("middle", centre=0.0, width=2.0)
    values = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])

    actual = triangular_membership(values, fuzzy_set, (-4.0, 4.0))

    np.testing.assert_allclose(actual, [0.0, 0.0, 0.5, 1.0, 0.5, 0.0, 0.0])


def test_shoulders_cover_their_respective_universe_boundaries() -> None:
    left = FuzzySet("left", centre=-8.0, width=4.0, left_shoulder=True)
    right = FuzzySet("right", centre=8.0, width=4.0, right_shoulder=True)
    values = np.array([-8.0, -6.0, 0.0, 6.0, 8.0])

    np.testing.assert_allclose(
        triangular_membership(values, left, (-8.0, 8.0)),
        [1.0, 0.5, 0.0, 0.0, 0.0],
    )
    np.testing.assert_allclose(
        triangular_membership(values, right, (-8.0, 8.0)),
        [0.0, 0.0, 0.0, 0.5, 1.0],
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "zero", "centre": 0.0, "width": 0.0},
        {"name": "negative", "centre": 0.0, "width": -1.0},
        {
            "name": "both",
            "centre": 0.0,
            "width": 1.0,
            "left_shoulder": True,
            "right_shoulder": True,
        },
    ],
)
def test_invalid_fuzzy_sets_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        FuzzySet(**kwargs)


def test_manual_partitions_have_no_low_coverage_holes() -> None:
    config = load_task2_config("configs/task2.yaml")
    parameters = manual_parameters(config)

    for universe, sets in (
        (parameters.error_universe, parameters.error_sets),
        (parameters.outdoor_universe, parameters.outdoor_sets),
        (parameters.output_universe, parameters.output_sets),
    ):
        grid = np.linspace(*universe, 1001, dtype=np.float64)
        matrix = membership_matrix(grid, sets, universe)
        assert matrix.shape == (1001, len(sets))
        assert float(matrix.max(axis=1).min()) >= 0.25


def test_membership_does_not_mutate_inputs_and_rejects_nonfinite_values() -> None:
    fuzzy_set = FuzzySet("middle", centre=0.0, width=1.0)
    values = np.array([-1.0, 0.0, 1.0])
    original = values.copy()

    triangular_membership(values, fuzzy_set, (-1.0, 1.0))
    np.testing.assert_array_equal(values, original)

    with pytest.raises(ValueError, match="finite"):
        triangular_membership(np.array([np.nan]), fuzzy_set, (-1.0, 1.0))

