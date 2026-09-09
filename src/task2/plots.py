"""Task 2 control diagnostics and report-grade plotting helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from task2.contracts import ControlExplanation, FLCParameters
from task2.flc import MamdaniFLC
from task2.membership import membership_matrix
from task2.simulation import SimulationTrace


def _strict_grid(values: np.ndarray, label: str) -> np.ndarray:
    grid = np.asarray(values, dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError(f"{label} must be a one-dimensional grid with at least two points")
    if not np.all(np.isfinite(grid)):
        raise ValueError(f"{label} must contain only finite values")
    if np.any(np.diff(grid) <= 0.0):
        raise ValueError(f"{label} must be strictly increasing")
    return grid


def control_surface(
    controller: MamdaniFLC,
    error_grid: np.ndarray,
    outdoor_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate the controller on a Cartesian grid using row-major error/outdoor axes."""

    if not isinstance(controller, MamdaniFLC):
        raise TypeError("controller must be a MamdaniFLC")
    errors = _strict_grid(error_grid, "error_grid")
    outdoors = _strict_grid(outdoor_grid, "outdoor_grid")
    error_mesh, outdoor_mesh = np.meshgrid(errors, outdoors, indexing="ij")
    command = controller.predict(error_mesh.ravel(), outdoor_mesh.ravel()).command
    return command.reshape(error_mesh.shape)


def monotonicity_diagnostics(
    surface: np.ndarray,
    error_grid: np.ndarray,
    outdoor_grid: np.ndarray,
    *,
    minimum_error_slope: float = -2.0,
    maximum_outdoor_slope: float = 1.25,
) -> dict[str, float | bool]:
    """Measure physical slopes in command percentage points per degree Celsius."""

    errors = _strict_grid(error_grid, "error_grid")
    outdoors = _strict_grid(outdoor_grid, "outdoor_grid")
    values = np.asarray(surface, dtype=np.float64)
    if values.shape != (errors.size, outdoors.size):
        raise ValueError("surface shape must equal (len(error_grid), len(outdoor_grid))")
    if not np.all(np.isfinite(values)):
        raise ValueError("surface must contain only finite values")
    if not np.isfinite(minimum_error_slope) or not np.isfinite(maximum_outdoor_slope):
        raise ValueError("monotonicity thresholds must be finite")

    error_slope = np.diff(values, axis=0) / np.diff(errors)[:, None]
    outdoor_slope = np.diff(values, axis=1) / np.diff(outdoors)[None, :]
    minimum_observed_error_slope = float(np.min(error_slope))
    maximum_observed_outdoor_slope = float(np.max(outdoor_slope))
    feasible = (
        minimum_observed_error_slope >= minimum_error_slope
        and maximum_observed_outdoor_slope <= maximum_outdoor_slope
    )

    error_gradient = np.gradient(values, errors, axis=0, edge_order=1)
    outdoor_gradient = np.gradient(values, outdoors, axis=1, edge_order=1)
    error_curvature = np.gradient(error_gradient, errors, axis=0, edge_order=1)
    outdoor_curvature = np.gradient(outdoor_gradient, outdoors, axis=1, edge_order=1)
    root_mean_square_curvature = float(
        np.sqrt(np.mean(error_curvature**2 + outdoor_curvature**2))
    )
    return {
        "minimum_error_slope": minimum_observed_error_slope,
        "maximum_outdoor_slope": maximum_observed_outdoor_slope,
        "root_mean_square_curvature": root_mean_square_curvature,
        "feasible": bool(feasible),
    }


def plot_memberships(parameters: FLCParameters) -> plt.Figure:
    """Plot all three fuzzy partitions with semantic labels."""

    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    specifications = (
        (parameters.error_universe, parameters.error_sets, "Temperature error (°C)"),
        (parameters.outdoor_universe, parameters.outdoor_sets, "Outdoor temperature (°C)"),
        (parameters.output_universe, parameters.output_sets, "HVAC command (%)"),
    )
    for axis, (universe, fuzzy_sets, xlabel) in zip(axes, specifications, strict=True):
        grid = np.linspace(*universe, 1001, dtype=np.float64)
        memberships = membership_matrix(grid, fuzzy_sets, universe)
        for index, fuzzy_set in enumerate(fuzzy_sets):
            axis.plot(grid, memberships[:, index], label=fuzzy_set.name.replace("_", " "))
        axis.set(xlabel=xlabel, ylabel="Membership", ylim=(-0.02, 1.05))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    return figure


def plot_control_surface(
    surface: np.ndarray,
    error_grid: np.ndarray,
    outdoor_grid: np.ndarray,
) -> plt.Figure:
    errors = _strict_grid(error_grid, "error_grid")
    outdoors = _strict_grid(outdoor_grid, "outdoor_grid")
    values = np.asarray(surface, dtype=np.float64)
    if values.shape != (errors.size, outdoors.size):
        raise ValueError("surface shape must equal the two diagnostic grids")
    error_mesh, outdoor_mesh = np.meshgrid(errors, outdoors, indexing="ij")
    figure = plt.figure(figsize=(8, 6), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    plotted = axis.plot_surface(error_mesh, outdoor_mesh, values, cmap="coolwarm")
    axis.set(
        xlabel="Temperature error (°C)",
        ylabel="Outdoor temperature (°C)",
        zlabel="HVAC command (%)",
    )
    figure.colorbar(plotted, ax=axis, shrink=0.65, label="Command (%)")
    return figure


def plot_rule_activations(explanation: ControlExplanation) -> plt.Figure:
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    strengths = np.asarray([item.strength for item in explanation.rule_activations])
    axes[0].bar(np.arange(1, strengths.size + 1), strengths, color="#375a7f")
    axes[0].set(xlabel="Rule index", ylabel="Firing strength", ylim=(0.0, 1.05))
    axes[1].plot(
        explanation.output_grid,
        explanation.aggregated_membership,
        color="#d95f02",
    )
    axes[1].axvline(explanation.command, color="black", linestyle="--", label="Centroid")
    axes[1].set(xlabel="HVAC command (%)", ylabel="Aggregated membership", ylim=(0.0, 1.05))
    axes[1].legend()
    return figure


def plot_simulation_trace(trace: SimulationTrace) -> plt.Figure:
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    axes[0].plot(trace.time_hours, trace.room_temperature, label="Room")
    axes[0].plot(trace.time_hours, trace.preferred_temperature, linestyle="--", label="Preferred")
    axes[0].plot(trace.time_hours, trace.outdoor_temperature, alpha=0.7, label="Outdoor")
    axes[0].set(ylabel="Temperature (°C)")
    axes[0].legend()
    axes[1].step(trace.time_hours[:-1], trace.command, where="post")
    axes[1].set(xlabel="Time (hours)", ylabel="HVAC command (%)", ylim=(-105.0, 105.0))
    return figure


def plot_flc_architecture() -> plt.Figure:
    '''Render the two-input Mamdani inference pipeline as an evidence diagram.'''

    figure, axis = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
    axis.set_xlim(0.0, 12.0)
    axis.set_ylim(0.0, 5.0)
    axis.axis('off')
    nodes = (
        (1.2, 3.6, 'Temperature error\n5 fuzzy sets', '#d9edf7'),
        (1.2, 1.4, 'Outdoor temperature\n3 fuzzy sets', '#d9edf7'),
        (4.2, 2.5, '15 complete rules\nmin conjunction', '#fcf8e3'),
        (7.0, 2.5, 'Mamdani implication\nmin then max aggregate', '#f2dede'),
        (9.8, 2.5, 'Centroid\n201-point grid', '#dff0d8'),
        (11.3, 2.5, 'HVAC command\n[-100, 100] %', '#d9d2e9'),
    )
    for x_value, y_value, label, colour in nodes:
        axis.text(
            x_value,
            y_value,
            label,
            ha='center',
            va='center',
            fontsize=10,
            bbox={'boxstyle': 'round,pad=0.55', 'facecolor': colour, 'edgecolor': '#333333'},
        )
    arrows = (
        ((2.25, 3.55), (3.35, 2.85)),
        ((2.25, 1.45), (3.35, 2.15)),
        ((5.25, 2.5), (5.95, 2.5)),
        ((8.1, 2.5), (8.85, 2.5)),
        ((10.75, 2.5), (10.95, 2.5)),
    )
    for start, stop in arrows:
        axis.annotate('', xy=stop, xytext=start, arrowprops={'arrowstyle': '->', 'lw': 1.8})
    axis.text(
        6.0,
        4.65,
        'Assistive-bedroom Mamdani fuzzy controller architecture',
        ha='center',
        fontsize=15,
        fontweight='bold',
    )
    axis.text(
        6.0,
        0.25,
        'Safety boundary: manual override first; invalid override or sensors produce safe zero',
        ha='center',
        fontsize=10,
    )
    return figure


def plot_cec_convergence(
    rows: Sequence[Mapping[str, object]],
) -> plt.Figure:
    """Plot median log-error and interquartile bands for all CEC settings."""

    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("CEC convergence rows must be a sequence")
    if len(rows) != 8:
        raise ValueError("CEC convergence plot requires exactly eight rows")
    expected_fields = {
        "function",
        "dimension",
        "algorithm",
        "evaluations",
        "q1_log10_error",
        "median_log10_error",
        "q3_log10_error",
    }
    parsed: dict[tuple[str, int, str], tuple[np.ndarray, ...]] = {}
    for index, raw_row in enumerate(rows):
        if not isinstance(raw_row, Mapping):
            raise TypeError(f"CEC convergence row {index} must be a mapping")
        row = dict(raw_row)
        if set(row) != expected_fields:
            raise ValueError(f"CEC convergence row {index} has invalid fields")
        function = row["function"]
        algorithm = row["algorithm"]
        dimension = row["dimension"]
        if function not in {"f6", "f9"}:
            raise ValueError("CEC convergence function must be f6 or f9")
        if algorithm not in {"ga", "pso"}:
            raise ValueError("CEC convergence algorithm must be ga or pso")
        if isinstance(dimension, bool) or not isinstance(
            dimension, (int, np.integer)
        ) or int(dimension) not in {2, 10}:
            raise ValueError("CEC convergence dimension must be 2 or 10")
        key = (str(function), int(dimension), str(algorithm))
        if key in parsed:
            raise ValueError("CEC convergence rows contain a duplicate setting")

        raw_evaluations = np.asarray(row["evaluations"], dtype=object)
        if raw_evaluations.ndim != 1 or len(raw_evaluations) < 2:
            raise ValueError("CEC evaluation checkpoints must be a one-dimensional grid")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, np.integer))
            for value in raw_evaluations
        ):
            raise TypeError("CEC evaluation checkpoints must be integers")
        evaluations = np.asarray(raw_evaluations, dtype=np.int64)
        q1 = np.asarray(row["q1_log10_error"], dtype=np.float64)
        median = np.asarray(row["median_log10_error"], dtype=np.float64)
        q3 = np.asarray(row["q3_log10_error"], dtype=np.float64)
        if (
            q1.shape != evaluations.shape
            or median.shape != evaluations.shape
            or q3.shape != evaluations.shape
            or np.any(np.diff(evaluations) <= 0)
            or not np.isfinite(q1).all()
            or not np.isfinite(median).all()
            or not np.isfinite(q3).all()
            or np.any(q1 > median)
            or np.any(median > q3)
        ):
            raise ValueError("CEC convergence grids or quantile bands are invalid")
        parsed[key] = (evaluations, q1, median, q3)

    expected_keys = {
        (function, dimension, algorithm)
        for function in ("f6", "f9")
        for dimension in (2, 10)
        for algorithm in ("ga", "pso")
    }
    if set(parsed) != expected_keys:
        raise ValueError("CEC convergence rows do not cover all eight settings")

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    colours = {"ga": "#2166ac", "pso": "#b2182b"}
    for row_index, function in enumerate(("f6", "f9")):
        for column_index, dimension in enumerate((2, 10)):
            axis = axes[row_index, column_index]
            for algorithm in ("ga", "pso"):
                evaluations, q1, median, q3 = parsed[
                    (function, dimension, algorithm)
                ]
                colour = colours[algorithm]
                axis.plot(
                    evaluations,
                    median,
                    color=colour,
                    linewidth=1.8,
                    label=algorithm.upper(),
                )
                axis.fill_between(
                    evaluations,
                    q1,
                    q3,
                    color=colour,
                    alpha=0.18,
                )
            axis.set(
                title=f"{function.upper()}, D={dimension}",
                xlabel="Function evaluations",
                ylabel="log10 error from optimum",
            )
            axis.grid(alpha=0.25)
            axis.legend()
    figure.suptitle(
        "CEC-2005 convergence: median and interquartile range",
        fontsize=14,
        fontweight="bold",
    )
    return figure


def plot_rule_activation_cases(
    cases: Mapping[str, ControlExplanation],
) -> plt.Figure:
    '''Plot all 15 firing strengths for each named behavioral anchor.'''

    if not cases:
        raise ValueError('rule activation cases must be non-empty')
    figure, axes = plt.subplots(3, 2, figsize=(13, 10), constrained_layout=True)
    flattened = axes.ravel()
    for axis, (name, explanation) in zip(flattened, cases.items(), strict=False):
        strengths = np.asarray(
            [activation.strength for activation in explanation.rule_activations],
            dtype=np.float64,
        )
        colours = np.where(strengths > 0.0, '#b2182b', '#bdbdbd')
        label = name.replace('_', ' ')
        axis.bar(np.arange(1, 16), strengths, color=colours)
        axis.set(
            title=f'{label} | command={explanation.command:+.2f}%',
            xlabel='Rule index',
            ylabel='Firing strength',
            xlim=(0.25, 15.75),
            ylim=(0.0, 1.05),
        )
        axis.set_xticks((1, 3, 5, 7, 9, 11, 13, 15))
        axis.grid(axis='y', alpha=0.2)
    for axis in flattened[len(cases) :]:
        axis.axis('off')
    figure.suptitle('Named manual-controller rule activations', fontsize=15, fontweight='bold')
    return figure


def figure_png_bytes(figure: plt.Figure, *, dpi: int = 160) -> bytes:
    '''Render deterministic PNG bytes with fixed metadata.'''

    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError('dpi must be a positive integer')
    stream = BytesIO()
    figure.canvas.draw()
    figure.savefig(
        stream,
        format='png',
        dpi=dpi,
        facecolor=figure.get_facecolor(),
        metadata={'Software': 'Task 2 Stage 01 deterministic evidence'},
    )
    return stream.getvalue()


def save_figure(figure: plt.Figure, path: str | Path, *, dpi: int = 180) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        destination,
        dpi=dpi,
        metadata={"Software": "Task 2 reproducible coursework"},
    )
    return destination


__all__ = [
    'figure_png_bytes',
    'plot_flc_architecture',
    'plot_rule_activation_cases',
    "plot_cec_convergence",
    "control_surface",
    "monotonicity_diagnostics",
    "plot_control_surface",
    "plot_memberships",
    "plot_rule_activations",
    "plot_simulation_trace",
    "save_figure",
]
