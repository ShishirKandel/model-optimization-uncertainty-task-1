"""Deterministic closed-loop room model and six operational scenarios."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from task2.config import load_task2_config
from task2.contracts import ControlStatus, SimulationConfig
from task2.flc import MamdaniFLC
from task2.safety import safe_control


@dataclass(frozen=True, slots=True)
class RoomState:
    time_hours: float
    room_temperature: float
    outdoor_temperature: float
    preferred_temperature: float


@dataclass(frozen=True, slots=True)
class SimulationScenario:
    name: str
    initial_room_temperature: float
    outdoor_temperature: float
    preferred_temperature: float
    changed_preferred_temperature: float | None = None
    setpoint_change_hour: float | None = None
    sensor_fault_step: int | None = None
    manual_override: float | None = None
    manual_override_start_step: int | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("scenario name must be non-empty")
        for name in (
            "initial_room_temperature",
            "outdoor_temperature",
            "preferred_temperature",
        ):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        paired_setpoint = (
            self.changed_preferred_temperature is None,
            self.setpoint_change_hour is None,
        )
        if paired_setpoint[0] != paired_setpoint[1]:
            raise ValueError("changed setpoint and its change hour must be supplied together")
        if self.changed_preferred_temperature is not None and not math.isfinite(
            float(self.changed_preferred_temperature)
        ):
            raise ValueError("changed_preferred_temperature must be finite")
        if self.setpoint_change_hour is not None and self.setpoint_change_hour <= 0.0:
            raise ValueError("setpoint_change_hour must be positive")
        if self.sensor_fault_step is not None and (
            isinstance(self.sensor_fault_step, bool)
            or not isinstance(self.sensor_fault_step, int)
        ):
            raise ValueError('sensor_fault_step must be a non-negative integer')
        if self.sensor_fault_step is not None and (
            isinstance(self.sensor_fault_step, bool)
            or not isinstance(self.sensor_fault_step, int)
            or self.sensor_fault_step < 0
        ):
            raise ValueError("sensor_fault_step cannot be negative")
        paired_override = (
            self.manual_override is None,
            self.manual_override_start_step is None,
        )
        if paired_override[0] != paired_override[1]:
            raise ValueError("manual override and its start step must be supplied together")
        if self.manual_override is not None and not math.isfinite(float(self.manual_override)):
            raise ValueError("manual_override must be finite")
        if self.manual_override_start_step is not None and (
            isinstance(self.manual_override_start_step, bool)
            or not isinstance(self.manual_override_start_step, int)
        ):
            raise ValueError('manual_override_start_step must be a non-negative integer')
        if self.manual_override_start_step is not None and (
            isinstance(self.manual_override_start_step, bool)
            or not isinstance(self.manual_override_start_step, int)
            or self.manual_override_start_step < 0
        ):
            raise ValueError("manual_override_start_step cannot be negative")


@dataclass(frozen=True, slots=True)
class SimulationTrace:
    scenario_name: str
    time_hours: np.ndarray
    room_temperature: np.ndarray
    outdoor_temperature: np.ndarray
    preferred_temperature: np.ndarray
    error: np.ndarray
    command: np.ndarray
    status: np.ndarray


def room_step(
    room: float,
    outdoor: float,
    command: float,
    dt_hours: float,
    *,
    thermal_time_constant_hours: float = 8.0,
    hvac_gain_celsius_per_hour: float = 4.0,
) -> float:
    """Advance the documented first-order room thermal balance by one Euler step."""

    values = (room, outdoor, command, dt_hours, thermal_time_constant_hours, hvac_gain_celsius_per_hour)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("room-step inputs must be finite")
    if dt_hours <= 0.0 or thermal_time_constant_hours <= 0.0:
        raise ValueError("time step and thermal time constant must be positive")
    if hvac_gain_celsius_per_hour <= 0.0:
        raise ValueError("HVAC gain must be positive")
    if not -100.0 <= command <= 100.0:
        raise ValueError("command must lie in [-100, 100]")
    return float(
        room
        + dt_hours
        * (
            (outdoor - room) / thermal_time_constant_hours
            + hvac_gain_celsius_per_hour * command / 100.0
        )
    )


def scenario_catalogue(config: SimulationConfig | None = None) -> dict[str, SimulationScenario]:
    """Return the ordered, fresh six-scenario catalogue required by the coursework."""

    settings = config or load_task2_config().simulation
    midpoint_hour = settings.duration_hours / 2.0
    midpoint_step = int(round(midpoint_hour * 60.0 / settings.time_step_minutes))
    scenarios = (
        SimulationScenario("cold-start", 15.0, 0.0, 22.0),
        SimulationScenario("comfortable", 22.0, 15.0, 22.0),
        SimulationScenario("hot-outdoor", 30.0, 40.0, 22.0),
        SimulationScenario(
            "setpoint-change",
            20.0,
            10.0,
            20.0,
            changed_preferred_temperature=24.0,
            setpoint_change_hour=midpoint_hour,
        ),
        SimulationScenario(
            "sensor-fault",
            20.0,
            10.0,
            22.0,
            sensor_fault_step=midpoint_step,
        ),
        SimulationScenario(
            "manual-override",
            20.0,
            10.0,
            22.0,
            manual_override=20.0,
            manual_override_start_step=midpoint_step,
        ),
    )
    return {scenario.name: scenario for scenario in scenarios}


def simulate_room(
    controller: MamdaniFLC,
    scenario: SimulationScenario,
    config: SimulationConfig | None = None,
    *,
    controlled: bool = True,
) -> SimulationTrace:
    """Run one deterministic closed-loop or zero-command counterfactual simulation."""

    if not isinstance(controller, MamdaniFLC):
        raise TypeError("controller must be a MamdaniFLC")
    if not isinstance(scenario, SimulationScenario):
        raise TypeError("scenario must be a SimulationScenario")
    if not isinstance(controlled, bool):
        raise TypeError("controlled must be a boolean")
    settings = config or load_task2_config().simulation
    steps_exact = settings.duration_hours * 60.0 / settings.time_step_minutes
    steps = int(round(steps_exact))
    if not math.isclose(steps_exact, steps, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("simulation duration must contain an integer number of time steps")
    if (
        scenario.setpoint_change_hour is not None
        and scenario.setpoint_change_hour > settings.duration_hours
    ):
        raise ValueError('setpoint_change_hour lies beyond the simulation duration')
    if scenario.sensor_fault_step is not None and scenario.sensor_fault_step >= steps:
        raise ValueError("sensor_fault_step lies beyond the simulation")
    if (
        scenario.manual_override_start_step is not None
        and scenario.manual_override_start_step >= steps
    ):
        raise ValueError("manual_override_start_step lies beyond the simulation")

    dt_hours = settings.time_step_minutes / 60.0
    time_hours = np.arange(steps + 1, dtype=np.float64) * dt_hours
    outdoor = np.full(steps + 1, scenario.outdoor_temperature, dtype=np.float64)
    preferred = np.full(steps + 1, scenario.preferred_temperature, dtype=np.float64)
    if scenario.setpoint_change_hour is not None:
        preferred[time_hours >= scenario.setpoint_change_hour] = float(
            scenario.changed_preferred_temperature
        )
    room = np.empty(steps + 1, dtype=np.float64)
    room[0] = scenario.initial_room_temperature
    errors = np.empty(steps, dtype=np.float64)
    commands = np.empty(steps, dtype=np.float64)
    statuses = np.empty(steps, dtype=object)

    for step in range(steps):
        true_error = preferred[step] - room[step]
        errors[step] = true_error
        if controlled:
            sensed_error = np.nan if step == scenario.sensor_fault_step else true_error
            override = (
                scenario.manual_override
                if scenario.manual_override_start_step is not None
                and step >= scenario.manual_override_start_step
                else None
            )
            result = safe_control(
                controller,
                error=sensed_error,
                outdoor=outdoor[step],
                manual_override=override,
            )
            command = result.command
            status = result.status
        else:
            command = 0.0
            status = ControlStatus.AUTOMATIC
        commands[step] = command
        statuses[step] = status
        room[step + 1] = room_step(
            room=room[step],
            outdoor=outdoor[step],
            command=command,
            dt_hours=dt_hours,
            thermal_time_constant_hours=settings.thermal_time_constant_hours,
            hvac_gain_celsius_per_hour=settings.hvac_gain_celsius_per_hour,
        )

    return SimulationTrace(
        scenario_name=scenario.name,
        time_hours=time_hours,
        room_temperature=room,
        outdoor_temperature=outdoor,
        preferred_temperature=preferred,
        error=errors,
        command=commands,
        status=statuses,
    )


__all__ = [
    "RoomState",
    "SimulationScenario",
    "SimulationTrace",
    "room_step",
    "scenario_catalogue",
    "simulate_room",
]
