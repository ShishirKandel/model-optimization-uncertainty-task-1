from __future__ import annotations

import math

import numpy as np
import pytest

from task2.config import load_task2_config, manual_parameters
from task2.contracts import ControlStatus
from task2.flc import MamdaniFLC
from task2.safety import safe_control


@pytest.fixture
def controller() -> MamdaniFLC:
    return MamdaniFLC(manual_parameters(load_task2_config("configs/task2.yaml")))


@pytest.mark.parametrize(
    ("error", "outdoor"),
    [
        (np.nan, 10.0),
        (2.0, np.inf),
    ],
)
def test_invalid_sensor_input_fails_safe(
    controller: MamdaniFLC,
    error: float,
    outdoor: float,
) -> None:
    result = safe_control(controller, error, outdoor)

    assert result.command == 0.0
    assert result.status is ControlStatus.SENSOR_FAULT
    assert result.clipped is False
    assert result.explanation is None


def test_finite_manual_override_has_priority_even_with_faulty_sensors(
    controller: MamdaniFLC,
) -> None:
    result = safe_control(controller, error=np.nan, outdoor=np.inf, manual_override=25.0)

    assert result.command == 25.0
    assert result.status is ControlStatus.MANUAL_OVERRIDE
    assert result.clipped is False


@pytest.mark.parametrize(
    ("override", "expected", "clipped"),
    [(125.0, 100.0, True), (-140.0, -100.0, True), (100.0, 100.0, False)],
)
def test_manual_override_is_saturated_with_an_explicit_flag(
    controller: MamdaniFLC,
    override: float,
    expected: float,
    clipped: bool,
) -> None:
    result = safe_control(controller, error=0.0, outdoor=15.0, manual_override=override)

    assert result.command == expected
    assert result.status is ControlStatus.MANUAL_OVERRIDE
    assert result.clipped is clipped


@pytest.mark.parametrize("override", [np.nan, np.inf, -np.inf])
def test_nonfinite_supplied_override_precedes_sensor_validation_and_fails_safe(
    controller: MamdaniFLC,
    override: float,
) -> None:
    result = safe_control(controller, error=np.nan, outdoor=np.inf, manual_override=override)

    assert result.command == 0.0
    assert result.status is ControlStatus.INVALID_MANUAL_OVERRIDE
    assert result.clipped is False
    assert result.explanation is None


def test_valid_automatic_decision_carries_the_real_explanation(controller: MamdaniFLC) -> None:
    result = safe_control(controller, error=4.0, outdoor=15.0)

    assert math.isfinite(result.command)
    assert result.command > 40.0
    assert result.status is ControlStatus.AUTOMATIC
    assert result.explanation is not None
    assert result.explanation.command == pytest.approx(result.command)
    assert any(rule.strength > 0.0 for rule in result.explanation.rule_activations)


def test_two_successive_calls_do_not_leak_override_state(controller: MamdaniFLC) -> None:
    overridden = safe_control(controller, error=-8.0, outdoor=40.0, manual_override=60.0)
    automatic = safe_control(controller, error=-8.0, outdoor=40.0)

    assert overridden.status is ControlStatus.MANUAL_OVERRIDE
    assert overridden.command == 60.0
    assert automatic.status is ControlStatus.AUTOMATIC
    assert automatic.command < -70.0
