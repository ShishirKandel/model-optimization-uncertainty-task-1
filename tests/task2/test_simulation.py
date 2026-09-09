from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from task2.config import load_task2_config, manual_parameters
from task2.contracts import ControlStatus
from task2.flc import MamdaniFLC
from task2.simulation import SimulationScenario, room_step, scenario_catalogue, simulate_room


@pytest.fixture
def setup() -> tuple[MamdaniFLC, object]:
    config = load_task2_config("configs/task2.yaml")
    return MamdaniFLC(manual_parameters(config)), config.simulation


def test_room_step_matches_the_documented_thermal_balance() -> None:
    actual = room_step(room=15.0, outdoor=0.0, command=50.0, dt_hours=1.0 / 12.0)
    expected = 15.0 + (1.0 / 12.0) * ((0.0 - 15.0) / 8.0 + 4.0 * 0.5)

    assert actual == pytest.approx(expected)


def test_cold_start_controller_improves_final_comfort_against_no_control(setup) -> None:
    controller, config = setup
    scenario = scenario_catalogue(config)["cold-start"]

    controlled = simulate_room(controller, scenario, config, controlled=True)
    uncontrolled = simulate_room(controller, scenario, config, controlled=False)

    controlled_error = abs(controlled.preferred_temperature[-1] - controlled.room_temperature[-1])
    uncontrolled_error = abs(
        uncontrolled.preferred_temperature[-1] - uncontrolled.room_temperature[-1]
    )
    assert controlled_error < uncontrolled_error
    assert np.all((-100.0 <= controlled.command) & (controlled.command <= 100.0))


def test_catalogue_contains_and_executes_all_six_operational_scenarios(setup) -> None:
    controller, config = setup
    catalogue = scenario_catalogue(config)

    assert tuple(catalogue) == (
        "cold-start",
        "comfortable",
        "hot-outdoor",
        "setpoint-change",
        "sensor-fault",
        "manual-override",
    )
    for name, scenario in catalogue.items():
        trace = simulate_room(controller, scenario, config)
        assert trace.scenario_name == name
        assert trace.time_hours.shape == trace.room_temperature.shape
        assert trace.command.shape == trace.status.shape == trace.error.shape
        assert trace.time_hours.size == trace.command.size + 1
        assert np.all(np.isfinite(trace.room_temperature))
        assert np.all((-100.0 <= trace.command) & (trace.command <= 100.0))


def test_setpoint_fault_and_override_scenarios_exercise_real_state_paths(setup) -> None:
    controller, config = setup
    catalogue = scenario_catalogue(config)

    setpoint = simulate_room(controller, catalogue["setpoint-change"], config)
    fault = simulate_room(controller, catalogue["sensor-fault"], config)
    override = simulate_room(controller, catalogue["manual-override"], config)

    assert len(np.unique(setpoint.preferred_temperature)) == 2
    assert sum(status is ControlStatus.SENSOR_FAULT for status in fault.status) == 1
    assert sum(status is ControlStatus.MANUAL_OVERRIDE for status in override.status) > 1
    manual_commands = override.command[
        np.asarray([status is ControlStatus.MANUAL_OVERRIDE for status in override.status])
    ]
    np.testing.assert_allclose(manual_commands, 20.0)


def test_two_simulations_are_independent_and_exactly_reproducible(setup) -> None:
    controller, config = setup
    scenario = scenario_catalogue(config)["cold-start"]

    first = simulate_room(controller, scenario, config)
    second = simulate_room(controller, scenario, config)

    np.testing.assert_array_equal(first.time_hours, second.time_hours)
    np.testing.assert_array_equal(first.room_temperature, second.room_temperature)
    np.testing.assert_array_equal(first.command, second.command)
    np.testing.assert_array_equal(first.status, second.status)


@pytest.mark.parametrize(
    'kwargs',
    [
        {'sensor_fault_step': 1.5},
        {'sensor_fault_step': True},
        {'manual_override': 20.0, 'manual_override_start_step': 1.5},
        {'manual_override': 20.0, 'manual_override_start_step': False},
    ],
)
def test_scenario_event_steps_require_non_negative_non_boolean_integers(kwargs):
    with pytest.raises(ValueError, match='non-negative integer'):
        SimulationScenario('invalid-step', 20.0, 10.0, 22.0, **kwargs)


def test_setpoint_change_beyond_duration_is_rejected(setup):
    controller, config = setup
    scenario = scenario_catalogue(config)['setpoint-change']
    unreachable = replace(scenario, setpoint_change_hour=config.duration_hours + 0.1)

    with pytest.raises(ValueError, match='duration'):
        simulate_room(controller, unreachable, config)
