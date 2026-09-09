"""Regression of plausible readings outside the FLC operating universe."""
import numpy as np
import pytest

from task2.config import manual_parameters
from task2.flc import MamdaniFLC
from task2.safety import safe_control
from task2.simulation import SimulationScenario, simulate_room


@pytest.mark.parametrize("error,outdoor,clipped_error,clipped_outdoor", [
    (8.1, 0.0, 8.0, 0.0), (-8.1, 0.0, -8.0, 0.0),
    (2.0, -10.01, 2.0, -10.0), (2.0, 40.01, 2.0, 40.0),
    (12.0, 45.0, 8.0, 40.0),
])
def test_finite_reading_outside_domain_uses_boundary_with_explicit_status(
    error, outdoor, clipped_error, clipped_outdoor
):
    controller = MamdaniFLC(manual_parameters())
    actual = safe_control(controller, error, outdoor)
    expected = controller.explain(clipped_error, clipped_outdoor)
    assert actual.command == pytest.approx(expected.command)
    assert actual.status.value == "input_clipped"
    assert actual.clipped is True
    assert actual.explanation is not None


def test_clipping_does_not_latch_between_two_controllers_or_calls():
    first, second = (MamdaniFLC(manual_parameters()) for _ in range(2))
    clipped = safe_control(first, 8.1, 0.0)
    normal = safe_control(second, 2.0, 15.0)
    repeated = safe_control(first, 2.0, 15.0)
    assert clipped.status.value == "input_clipped"
    assert normal.status.value == repeated.status.value == "automatic"
    assert not normal.clipped and not repeated.clipped
    assert normal.command == repeated.command


def test_invalid_measurement_and_manual_override_still_precede_domain_clipping():
    controller = MamdaniFLC(manual_parameters())
    for invalid in (np.nan, np.inf, -np.inf, True, "8.1"):
        fault = safe_control(controller, invalid, 15.0)
        assert fault.command == 0.0 and fault.status.value == "sensor_fault"
    override = safe_control(controller, 8.1, np.nan, manual_override=25.0)
    assert override.command == 25.0 and override.status.value == "manual_override"
    bad_override = safe_control(controller, 8.1, 0.0, manual_override=np.nan)
    assert bad_override.command == 0.0 and bad_override.status.value == "invalid_manual_override"


def test_cold_room_outside_domain_heats_and_reenters_automatic_operation():
    controller = MamdaniFLC(manual_parameters())
    scenario = SimulationScenario("outside-domain-cold-room", 13.9, 0.0, 22.0)
    trace = simulate_room(controller, scenario)
    assert trace.command[0] > 70.0
    assert trace.status[0].value == "input_clipped"
    assert trace.room_temperature[-1] > trace.room_temperature[0]
    assert any(status.value == "automatic" for status in trace.status)
    assert all(status.value != "sensor_fault" for status in trace.status)
