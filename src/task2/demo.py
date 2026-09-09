"""Executable Matplotlib demonstrator with live control callbacks and snapshot mode."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.widgets import CheckButtons, Slider

from task2.config import DEFAULT_CONFIG_PATH, load_task2_config, manual_parameters
from task2.contracts import RuleActivation, SafeControlResult
from task2.flc import MamdaniFLC
from task2.safety import safe_control


@dataclass(frozen=True, slots=True)
class DemoState:
    revision: int
    error: float
    outdoor: float
    manual_override: float | None
    result: SafeControlResult
    active_rules: tuple[RuleActivation, ...]


class DemoPresenter:
    """Own live demonstrator state; widget events always recompute the real controller."""

    def __init__(self, controller: MamdaniFLC):
        if not isinstance(controller, MamdaniFLC):
            raise TypeError("controller must be a MamdaniFLC")
        self.controller = controller
        self._manual_enabled = False
        self._manual_value = 0.0
        self._figure: plt.Figure | None = None
        self._display_axes: dict[str, plt.Axes] = {}
        self.widgets: dict[str, Any] = {}
        self.state = self._evaluate(0, error=0.0, outdoor=15.0, manual_override=None)

    def _evaluate(
        self,
        revision: int,
        *,
        error: float,
        outdoor: float,
        manual_override: float | None,
    ) -> DemoState:
        result = safe_control(
            self.controller,
            error=error,
            outdoor=outdoor,
            manual_override=manual_override,
        )
        active_rules = (
            tuple(
                activation
                for activation in result.explanation.rule_activations
                if activation.strength > 0.0
            )
            if result.explanation is not None
            else ()
        )
        return DemoState(
            revision=revision,
            error=float(error),
            outdoor=float(outdoor),
            manual_override=manual_override,
            result=result,
            active_rules=active_rules,
        )

    def set_inputs(
        self,
        *,
        error: float,
        outdoor: float,
        manual_override: float | None = None,
    ) -> DemoState:
        self._manual_enabled = manual_override is not None
        if manual_override is not None:
            self._manual_value = float(manual_override)
        self.state = self._evaluate(
            self.state.revision + 1,
            error=float(error),
            outdoor=float(outdoor),
            manual_override=manual_override,
        )
        self._draw_state()
        return self.state

    def _recompute_from_widgets(self) -> None:
        override = self._manual_value if self._manual_enabled else None
        self.state = self._evaluate(
            self.state.revision + 1,
            error=self.state.error,
            outdoor=self.state.outdoor,
            manual_override=override,
        )
        self._draw_state()

    def _on_error_changed(self, value: float) -> None:
        self.state = self._evaluate(
            self.state.revision + 1,
            error=float(value),
            outdoor=self.state.outdoor,
            manual_override=self._manual_value if self._manual_enabled else None,
        )
        self._draw_state()

    def _on_outdoor_changed(self, value: float) -> None:
        self.state = self._evaluate(
            self.state.revision + 1,
            error=self.state.error,
            outdoor=float(value),
            manual_override=self._manual_value if self._manual_enabled else None,
        )
        self._draw_state()

    def _on_manual_value_changed(self, value: float) -> None:
        self._manual_value = float(value)
        self._recompute_from_widgets()

    def _on_manual_enabled_toggled(self, _label: str) -> None:
        self._manual_enabled = not self._manual_enabled
        self._recompute_from_widgets()

    def _draw_state(self) -> None:
        if self._figure is None or not self._display_axes:
            return
        info = self._display_axes["info"]
        gauge = self._display_axes["gauge"]
        aggregate = self._display_axes["aggregate"]
        rules = self._display_axes["rules"]
        for axis in (info, gauge, aggregate, rules):
            axis.clear()

        result = self.state.result
        override_label = (
            f"{self.state.manual_override:.1f}%"
            if self.state.manual_override is not None
            else "disabled"
        )
        info.axis("off")
        info.text(
            0.0,
            0.98,
            'Assistive Bedroom HVAC \N{EM DASH} Mamdani Controller',
            va="top",
            fontsize=15,
            fontweight="bold",
        )
        info.text(
            0.0,
            0.70,
            (
                f'Temperature error: {self.state.error:+.2f} \N{DEGREE SIGN}C\n'
                f'Outdoor temperature: {self.state.outdoor:.2f} \N{DEGREE SIGN}C\n'
                f"HVAC command: {result.command:+.2f} %\n"
                f"Status: {result.status.value.upper()}\n"
                f"Manual override: {override_label}"
            ),
            va="top",
            fontsize=11,
            linespacing=1.45,
        )

        colour = "#b2182b" if result.command > 0.0 else "#2166ac" if result.command < 0.0 else "#666666"
        gauge.axvline(0.0, color="black", linewidth=0.8)
        gauge.barh([0], [result.command], color=colour, height=0.5)
        gauge.set(xlim=(-100.0, 100.0), yticks=[], xlabel="Signed HVAC command (%)")
        gauge.grid(axis="x", alpha=0.25)

        if result.explanation is not None:
            aggregate.plot(
                result.explanation.output_grid,
                result.explanation.aggregated_membership,
                color="#d95f02",
                linewidth=2.0,
            )
            aggregate.axvline(result.command, color="black", linestyle="--", linewidth=1.0)
        else:
            aggregate.text(0.5, 0.5, "Automatic aggregate unavailable in override/fault state", ha="center")
        aggregate.set(
            xlim=self.controller.parameters.output_universe,
            ylim=(0.0, 1.05),
            xlabel="Output universe: HVAC command (%)",
            ylabel="Aggregated membership",
        )
        aggregate.grid(alpha=0.2)

        rules.axis("off")
        rules.text(0.0, 0.98, "Active rules", va="top", fontsize=12, fontweight="bold")
        if self.state.active_rules:
            lines = [
                (
                    f"R{activation.index + 1:02d}: "
                    f"{activation.error_set.replace('_', ' ')} AND "
                    f"{activation.outdoor_set.replace('_', ' ')} -> "
                    f"{activation.consequent.replace('_', ' ')} "
                    f"(strength={activation.strength:.3f})"
                )
                for activation in self.state.active_rules
            ]
            rules.text(0.0, 0.86, "\n".join(lines), va="top", fontsize=9, linespacing=1.35)
        else:
            rules.text(0.0, 0.82, "No fuzzy rule is active in the current safety state.", va="top")
        self._figure.canvas.draw_idle()

    def create_figure(self, *, interactive: bool = True) -> plt.Figure:
        """Build the real widget interface; slider events call the live presenter callbacks."""

        figure = plt.figure(figsize=(12, 8), dpi=120)
        figure.patch.set_facecolor("#f7f7f7")
        self._figure = figure
        self._display_axes = {
            "info": figure.add_axes((0.06, 0.48, 0.38, 0.45)),
            "gauge": figure.add_axes((0.08, 0.39, 0.34, 0.08)),
            "aggregate": figure.add_axes((0.52, 0.55, 0.43, 0.35)),
            "rules": figure.add_axes((0.52, 0.20, 0.43, 0.29)),
        }
        self.widgets = {}
        if interactive:
            error_axis = figure.add_axes((0.09, 0.26, 0.34, 0.035))
            outdoor_axis = figure.add_axes((0.09, 0.20, 0.34, 0.035))
            manual_axis = figure.add_axes((0.09, 0.14, 0.34, 0.035))
            check_axis = figure.add_axes((0.09, 0.055, 0.22, 0.055))
            error_slider = Slider(
                error_axis,
                'Error (\N{DEGREE SIGN}C)',
                *self.controller.parameters.error_universe,
                valinit=self.state.error,
            )
            outdoor_slider = Slider(
                outdoor_axis,
                'Outdoor (\N{DEGREE SIGN}C)',
                *self.controller.parameters.outdoor_universe,
                valinit=self.state.outdoor,
            )
            manual_slider = Slider(
                manual_axis,
                "Override (%)",
                *self.controller.parameters.output_universe,
                valinit=self._manual_value,
            )
            manual_check = CheckButtons(check_axis, ["Enable manual override"], [self._manual_enabled])
            error_slider.on_changed(self._on_error_changed)
            outdoor_slider.on_changed(self._on_outdoor_changed)
            manual_slider.on_changed(self._on_manual_value_changed)
            manual_check.on_clicked(self._on_manual_enabled_toggled)
            self.widgets = {
                "error": error_slider,
                "outdoor": outdoor_slider,
                "manual_value": manual_slider,
                "manual_enabled": manual_check,
            }
        self._draw_state()
        return figure

    def save_snapshot(
        self,
        path: str | Path,
        *,
        error: float = -7.0,
        outdoor: float = 35.0,
        manual_override: float | None = None,
    ) -> Path:
        """Save a deterministic, non-interactive rendering of the executable interface."""

        self.set_inputs(error=error, outdoor=outdoor, manual_override=manual_override)
        figure = self.create_figure(interactive=True)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.canvas.draw()
        figure.savefig(
            destination,
            dpi=120,
            facecolor=figure.get_facecolor(),
            metadata={"Software": "Task 2 deterministic demonstrator"},
        )
        plt.close(figure)
        self._figure = None
        self._display_axes = {}
        self.widgets = {}
        return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Task 2 Mamdani HVAC demonstrator")
    parser.add_argument('--config', default=str(DEFAULT_CONFIG_PATH), help='strict Task 2 YAML config')
    parser.add_argument("--snapshot", type=Path, help="write a deterministic PNG instead of opening a window")
    parser.add_argument("--error", type=float, default=-7.0, help="temperature error in degrees Celsius")
    parser.add_argument("--outdoor", type=float, default=35.0, help="outdoor temperature in degrees Celsius")
    parser.add_argument("--manual-override", type=float, default=None, help="optional signed HVAC percentage")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    config = load_task2_config(arguments.config)
    presenter = DemoPresenter(MamdaniFLC(manual_parameters(config)))
    if arguments.snapshot is not None:
        destination = presenter.save_snapshot(
            arguments.snapshot,
            error=arguments.error,
            outdoor=arguments.outdoor,
            manual_override=arguments.manual_override,
        )
        print(destination)
        return 0
    presenter.set_inputs(
        error=arguments.error,
        outdoor=arguments.outdoor,
        manual_override=arguments.manual_override,
    )
    presenter.create_figure(interactive=True)
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
