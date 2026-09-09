from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from task2.config import load_task2_config, manual_parameters
from task2.contracts import ControlStatus
from task2.flc import MamdaniFLC


def _manual_membership(value: float, centre: float, width: float, shoulder: str | None) -> float:
    if shoulder == "left" and value <= centre:
        return 1.0
    if shoulder == "right" and value >= centre:
        return 1.0
    return max(0.0, 1.0 - abs(value - centre) / width)


def _independent_reference_command(controller: MamdaniFLC, error: float, outdoor: float) -> float:
    parameters = controller.parameters
    error_strength = [
        _manual_membership(
            error,
            item.centre,
            item.width,
            "left" if item.left_shoulder else "right" if item.right_shoulder else None,
        )
        for item in parameters.error_sets
    ]
    outdoor_strength = [
        _manual_membership(
            outdoor,
            item.centre,
            item.width,
            "left" if item.left_shoulder else "right" if item.right_shoulder else None,
        )
        for item in parameters.outdoor_sets
    ]
    activations = [0.0] * 7
    for error_index in range(5):
        for outdoor_index in range(3):
            consequent = parameters.rule_table[error_index][outdoor_index]
            activations[consequent] = max(
                activations[consequent],
                min(error_strength[error_index], outdoor_strength[outdoor_index]),
            )
    output_grid = np.linspace(-100.0, 100.0, 1001)
    aggregate = np.zeros_like(output_grid)
    for activation, item in zip(activations, parameters.output_sets, strict=True):
        membership = np.array(
            [
                _manual_membership(
                    value,
                    item.centre,
                    item.width,
                    "left" if item.left_shoulder else "right" if item.right_shoulder else None,
                )
                for value in output_grid
            ]
        )
        aggregate = np.maximum(aggregate, np.minimum(activation, membership))
    denominator = np.trapezoid(aggregate, output_grid)
    return 0.0 if denominator == 0.0 else float(
        np.trapezoid(output_grid * aggregate, output_grid) / denominator
    )


@pytest.fixture
def controller() -> MamdaniFLC:
    return MamdaniFLC(manual_parameters(load_task2_config("configs/task2.yaml")))


def test_rule_base_contains_every_antecedent_pair_once(controller: MamdaniFLC) -> None:
    assert len(controller.rules) == 15
    assert len({(rule.error_set, rule.outdoor_set) for rule in controller.rules}) == 15
    assert {rule.consequent for rule in controller.rules} <= set(range(7))


def test_symmetric_single_consequent_has_analytic_centroid() -> None:
    parameters = manual_parameters(load_task2_config("configs/task2.yaml"))
    one_consequent = replace(parameters, rule_table=tuple((4, 4, 4) for _ in range(5)))
    controller = MamdaniFLC(one_consequent)

    result = controller.predict(np.array([0.0]), np.array([15.0]))

    assert result.command[0] == pytest.approx(33.3333, abs=0.02)


def test_zero_aggregate_is_reported_instead_of_masked_by_a_fallback() -> None:
    parameters = manual_parameters(load_task2_config("configs/task2.yaml"))
    gapped = replace(
        parameters,
        error_sets=tuple(replace(item, width=0.01) for item in parameters.error_sets),
    )
    controller = MamdaniFLC(gapped)

    result = controller.predict(np.array([2.0]), np.array([15.0]))

    assert result.command[0] == pytest.approx(0.0, abs=0.0)
    assert result.status[0] is ControlStatus.NO_RULE_ACTIVATION


def test_201_point_centroid_agrees_with_independent_1001_point_reference(
    controller: MamdaniFLC,
) -> None:
    inputs = [(-7.0, 35.0), (-2.5, -4.0), (0.0, 15.0), (3.0, 28.0), (7.0, -5.0)]
    error = np.array([item[0] for item in inputs])
    outdoor = np.array([item[1] for item in inputs])

    actual = controller.predict(error, outdoor).command
    expected = np.array([_independent_reference_command(controller, e, o) for e, o in inputs])

    residual = actual - expected
    assert float(np.sqrt(np.mean(residual**2))) <= 0.25
    assert float(np.max(np.abs(residual))) <= 1.0


def test_two_row_batch_matches_independent_single_row_predictions(controller: MamdaniFLC) -> None:
    error = np.array([-7.0, 7.0])
    outdoor = np.array([35.0, -5.0])

    batch = controller.predict(error, outdoor)
    first = controller.predict(error[:1], outdoor[:1])
    second = controller.predict(error[1:], outdoor[1:])

    np.testing.assert_allclose(batch.command, [first.command[0], second.command[0]])
    np.testing.assert_allclose(batch.rule_strengths[0], first.rule_strengths[0])
    np.testing.assert_allclose(batch.rule_strengths[1], second.rule_strengths[0])
    assert batch.rule_strengths.shape == (2, 15)


@pytest.mark.parametrize(
    "error,outdoor,match",
    [
        (np.array([]), np.array([]), "non-empty"),
        (np.array([0.0, 1.0]), np.array([0.0]), "same shape"),
        (np.array([[0.0]]), np.array([[0.0]]), "one-dimensional"),
        (np.array([np.nan]), np.array([0.0]), "finite"),
        (np.array([0.0]), np.array([np.inf]), "finite"),
        (np.array([8.01]), np.array([0.0]), "error"),
        (np.array([0.0]), np.array([40.01]), "outdoor"),
    ],
)
def test_invalid_prediction_batches_fail_explicitly(
    controller: MamdaniFLC,
    error: np.ndarray,
    outdoor: np.ndarray,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        controller.predict(error, outdoor)


def test_manual_controller_anchor_behaviours(controller: MamdaniFLC) -> None:
    result = controller.predict(
        np.array([-8.0, 8.0, 0.0, 0.0, 0.0]),
        np.array([40.0, -10.0, 15.0, -10.0, 40.0]),
    )

    assert result.command[0] < -70.0
    assert result.command[1] > 70.0
    assert result.command[2] == pytest.approx(0.0, abs=1e-12)
    assert result.command[3] > 10.0
    assert result.command[4] < -10.0
    assert all(status is ControlStatus.AUTOMATIC for status in result.status)


def test_explanation_contains_real_rule_strengths_and_aggregated_output(
    controller: MamdaniFLC,
) -> None:
    explanation = controller.explain(error=0.0, outdoor=15.0)

    assert explanation.command == pytest.approx(0.0, abs=1e-12)
    assert len(explanation.rule_activations) == 15
    assert sum(item.strength > 0.0 for item in explanation.rule_activations) == 1
    assert explanation.rule_activations[7].strength == pytest.approx(1.0)
    assert explanation.output_grid.shape == explanation.aggregated_membership.shape == (201,)
    assert float(explanation.aggregated_membership.max()) == pytest.approx(1.0)
