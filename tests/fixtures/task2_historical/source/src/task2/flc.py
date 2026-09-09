"""Vectorised two-input Mamdani fuzzy controller."""

from __future__ import annotations

import numpy as np

from task2.contracts import (
    ControlBatch,
    ControlExplanation,
    ControlStatus,
    FLCParameters,
    FuzzyRule,
    RuleActivation,
)
from task2.membership import membership_matrix


class MamdaniFLC:
    """Fixed-rule Mamdani inference with min/max operators and centroid output."""

    def __init__(self, parameters: FLCParameters):
        if not isinstance(parameters, FLCParameters):
            raise TypeError("parameters must be an FLCParameters instance")
        self.parameters = parameters
        self.rules = tuple(
            FuzzyRule(
                index=error_index * len(parameters.outdoor_sets) + outdoor_index,
                error_set=error_index,
                outdoor_set=outdoor_index,
                consequent=parameters.rule_table[error_index][outdoor_index],
            )
            for error_index in range(len(parameters.error_sets))
            for outdoor_index in range(len(parameters.outdoor_sets))
        )
        self.output_grid = np.linspace(
            parameters.output_universe[0],
            parameters.output_universe[1],
            parameters.output_grid_points,
            dtype=np.float64,
        )
        self._output_memberships = membership_matrix(
            self.output_grid,
            parameters.output_sets,
            parameters.output_universe,
        ).T
        self._consequent_indices = np.asarray(
            [rule.consequent for rule in self.rules],
            dtype=np.int64,
        )

    def _validated_inputs(
        self,
        error: np.ndarray,
        outdoor: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        error_values = np.asarray(error, dtype=np.float64)
        outdoor_values = np.asarray(outdoor, dtype=np.float64)
        if error_values.ndim != 1 or outdoor_values.ndim != 1:
            raise ValueError("error and outdoor batches must be one-dimensional")
        if error_values.shape != outdoor_values.shape:
            raise ValueError("error and outdoor batches must have the same shape")
        if error_values.size == 0:
            raise ValueError("prediction batches must be non-empty")
        if not np.all(np.isfinite(error_values)) or not np.all(np.isfinite(outdoor_values)):
            raise ValueError("error and outdoor batches must contain only finite values")
        error_lower, error_upper = self.parameters.error_universe
        if np.any((error_values < error_lower) | (error_values > error_upper)):
            raise ValueError(f"error values must lie in [{error_lower}, {error_upper}]")
        outdoor_lower, outdoor_upper = self.parameters.outdoor_universe
        if np.any((outdoor_values < outdoor_lower) | (outdoor_values > outdoor_upper)):
            raise ValueError(f"outdoor values must lie in [{outdoor_lower}, {outdoor_upper}]")
        return error_values, outdoor_values

    def _infer(
        self,
        error: np.ndarray,
        outdoor: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        error_values, outdoor_values = self._validated_inputs(error, outdoor)
        error_memberships = membership_matrix(
            error_values,
            self.parameters.error_sets,
            self.parameters.error_universe,
        )
        outdoor_memberships = membership_matrix(
            outdoor_values,
            self.parameters.outdoor_sets,
            self.parameters.outdoor_universe,
        )
        rule_strengths = np.minimum(
            error_memberships[:, :, None],
            outdoor_memberships[:, None, :],
        ).reshape(error_values.size, len(self.rules))

        consequent_strengths = np.zeros(
            (error_values.size, len(self.parameters.output_sets)),
            dtype=np.float64,
        )
        for consequent in range(len(self.parameters.output_sets)):
            mask = self._consequent_indices == consequent
            if np.any(mask):
                consequent_strengths[:, consequent] = np.max(rule_strengths[:, mask], axis=1)

        aggregated = np.zeros(
            (error_values.size, self.output_grid.size),
            dtype=np.float64,
        )
        for consequent, output_membership in enumerate(self._output_memberships):
            implied = np.minimum(
                consequent_strengths[:, consequent, None],
                output_membership[None, :],
            )
            np.maximum(aggregated, implied, out=aggregated)

        denominator = np.trapezoid(aggregated, self.output_grid, axis=1)
        numerator = np.trapezoid(
            aggregated * self.output_grid[None, :],
            self.output_grid,
            axis=1,
        )
        active = denominator > np.finfo(np.float64).eps
        command = np.zeros(error_values.size, dtype=np.float64)
        command[active] = numerator[active] / denominator[active]
        command = np.clip(command, *self.parameters.output_universe)
        status = np.asarray(
            [
                ControlStatus.AUTOMATIC if is_active else ControlStatus.NO_RULE_ACTIVATION
                for is_active in active
            ],
            dtype=object,
        )
        return command, status, rule_strengths, consequent_strengths, aggregated

    def predict(self, error: np.ndarray, outdoor: np.ndarray) -> ControlBatch:
        """Return independent crisp commands for an equal-shaped one-dimensional batch."""

        command, status, rule_strengths, _, _ = self._infer(error, outdoor)
        return ControlBatch(command=command, status=status, rule_strengths=rule_strengths)

    def explain(self, error: float, outdoor: float) -> ControlExplanation:
        """Expose the real rule strengths and aggregated output for one decision."""

        command, status, rule_strengths, consequent_strengths, aggregated = self._infer(
            np.asarray([error], dtype=np.float64),
            np.asarray([outdoor], dtype=np.float64),
        )
        activations = tuple(
            RuleActivation(
                index=rule.index,
                error_set=self.parameters.error_sets[rule.error_set].name,
                outdoor_set=self.parameters.outdoor_sets[rule.outdoor_set].name,
                consequent=self.parameters.output_sets[rule.consequent].name,
                strength=float(rule_strengths[0, rule.index]),
            )
            for rule in self.rules
        )
        return ControlExplanation(
            command=float(command[0]),
            status=status[0],
            rule_activations=activations,
            consequent_strengths=consequent_strengths[0].copy(),
            output_grid=self.output_grid.copy(),
            aggregated_membership=aggregated[0].copy(),
        )
