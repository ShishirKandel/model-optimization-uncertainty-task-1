"""Bounded scalar control, explicit domain fallback and manual-override precedence."""

from __future__ import annotations

import math
from numbers import Real

import numpy as np

from task2.contracts import ControlStatus, SafeControlResult
from task2.flc import MamdaniFLC


def _real_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def safe_control(
    controller: MamdaniFLC,
    error: float,
    outdoor: float,
    manual_override: float | None = None,
) -> SafeControlResult:
    """Apply override, sensor validation, then inference with finite-input domain clipping.

    A finite value beyond the design universe is not evidence of sensor failure.
    Domain clipping is explicitly reported; this is not a sensor plausibility check
    or a guarantee of occupant safety. Historical pre-audit experiments retain their
    original source snapshot and did not use this operational fallback.
    """

    if not isinstance(controller, MamdaniFLC):
        raise TypeError("controller must be a MamdaniFLC")

    if manual_override is not None:
        override = _real_number(manual_override)
        if override is None:
            return SafeControlResult(
                command=0.0,
                status=ControlStatus.INVALID_MANUAL_OVERRIDE,
                clipped=False,
            )
        lower, upper = controller.parameters.output_universe
        command = float(np.clip(override, lower, upper))
        return SafeControlResult(
            command=command,
            status=ControlStatus.MANUAL_OVERRIDE,
            clipped=command != override,
        )

    error_value = _real_number(error)
    outdoor_value = _real_number(outdoor)
    if error_value is None or outdoor_value is None:
        return SafeControlResult(
            command=0.0,
            status=ControlStatus.SENSOR_FAULT,
            clipped=False,
        )
    error_lower, error_upper = controller.parameters.error_universe
    outdoor_lower, outdoor_upper = controller.parameters.outdoor_universe
    bounded_error = float(np.clip(error_value, error_lower, error_upper))
    bounded_outdoor = float(np.clip(outdoor_value, outdoor_lower, outdoor_upper))
    inputs_clipped = bounded_error != error_value or bounded_outdoor != outdoor_value
    explanation = controller.explain(bounded_error, bounded_outdoor)
    output_lower, output_upper = controller.parameters.output_universe
    command = float(np.clip(explanation.command, output_lower, output_upper))
    return SafeControlResult(
        command=command,
        status=(ControlStatus.INPUT_CLIPPED
                if inputs_clipped and explanation.status is ControlStatus.AUTOMATIC
                else explanation.status),
        clipped=inputs_clipped or command != explanation.command,
        explanation=explanation,
    )
