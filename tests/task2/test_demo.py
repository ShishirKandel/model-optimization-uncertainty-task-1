from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pytest

from task2.config import load_task2_config, manual_parameters
from task2.cli import main as cli_main
from task2.contracts import ControlStatus
from task2.demo import DemoPresenter
from task2.flc import MamdaniFLC
from task2.plots import control_surface, monotonicity_diagnostics


@pytest.fixture
def controller() -> MamdaniFLC:
    return MamdaniFLC(manual_parameters(load_task2_config("configs/task2.yaml")))


def _figure_text(figure) -> str:
    return "\n".join(text.get_text() for axis in figure.axes for text in axis.texts)


def test_real_widget_callbacks_mutate_presenter_state_and_recompute_control(
    controller: MamdaniFLC,
) -> None:
    presenter = DemoPresenter(controller)
    figure = presenter.create_figure(interactive=True)
    initial_revision = presenter.state.revision

    presenter.widgets["error"].set_val(-7.0)
    presenter.widgets["outdoor"].set_val(35.0)
    automatic_command = presenter.state.result.command
    presenter.widgets["manual_value"].set_val(25.0)
    presenter.widgets["manual_enabled"].set_active(0)

    assert presenter.state.revision > initial_revision
    assert presenter.state.error == -7.0
    assert presenter.state.outdoor == 35.0
    assert automatic_command < -40.0
    assert presenter.state.result.status is ControlStatus.MANUAL_OVERRIDE
    assert presenter.state.result.command == 25.0

    presenter.widgets["manual_enabled"].set_active(0)
    assert presenter.state.result.status is ControlStatus.AUTOMATIC
    assert presenter.state.result.command == pytest.approx(automatic_command)
    plt.close(figure)


def test_deterministic_snapshot_is_nonblank_and_exposes_required_decision_evidence(
    controller: MamdaniFLC,
    tmp_path: Path,
) -> None:
    first_path = tmp_path / "demo-first.png"
    second_path = tmp_path / "demo-second.png"
    first = DemoPresenter(controller)
    second = DemoPresenter(controller)

    first.save_snapshot(first_path, error=-7.0, outdoor=35.0)
    second.save_snapshot(second_path, error=-7.0, outdoor=35.0)

    assert first_path.stat().st_size > 20_000
    assert hashlib.sha256(first_path.read_bytes()).digest() == hashlib.sha256(
        second_path.read_bytes()
    ).digest()
    pixels = mpimg.imread(first_path)
    assert float(np.std(pixels)) > 0.05

    figure = first.create_figure(interactive=True)
    content = _figure_text(figure)
    assert 'Temperature error' in content and '\N{DEGREE SIGN}C' in content
    assert 'Assistive Bedroom HVAC \N{EM DASH} Mamdani Controller' in content
    assert "Outdoor temperature" in content
    assert "HVAC command" in content and "%" in content
    assert "Status: AUTOMATIC" in content
    assert "Active rules" in content
    for activation in first.state.active_rules:
        assert activation.error_set.replace("_", " ") in content
        assert activation.outdoor_set.replace("_", " ") in content
        assert activation.consequent.replace("_", " ") in content
    plt.close(figure)


@pytest.mark.parametrize("points", [41, 101])
def test_manual_surface_passes_resolution_normalized_monotonicity(
    controller: MamdaniFLC,
    points: int,
) -> None:
    error_grid = np.linspace(*controller.parameters.error_universe, points)
    outdoor_grid = np.linspace(*controller.parameters.outdoor_universe, points)
    surface = control_surface(controller, error_grid, outdoor_grid)

    diagnostics = monotonicity_diagnostics(surface, error_grid, outdoor_grid)

    assert surface.shape == (points, points)
    assert diagnostics["minimum_error_slope"] >= -2.0
    assert diagnostics["maximum_outdoor_slope"] <= 1.25
    assert diagnostics["feasible"] is True


@pytest.mark.parametrize("points", [41, 101])
def test_resolution_normalization_is_stable_and_reversed_surface_fails(points: int) -> None:
    error_grid = np.linspace(-8.0, 8.0, points)
    outdoor_grid = np.linspace(-10.0, 40.0, points)
    error_mesh, outdoor_mesh = np.meshgrid(error_grid, outdoor_grid, indexing="ij")
    deliberately_reversed = -20.0 * error_mesh + 3.0 * outdoor_mesh

    diagnostics = monotonicity_diagnostics(deliberately_reversed, error_grid, outdoor_grid)

    assert diagnostics["minimum_error_slope"] == pytest.approx(-20.0)
    assert diagnostics["maximum_outdoor_slope"] == pytest.approx(3.0)
    assert diagnostics["feasible"] is False


def test_cli_help_and_surface_audit_are_nonvacuous_and_repeatable(capsys):
    with pytest.raises(SystemExit) as help_exit:
        cli_main(['--help'])
    assert help_exit.value.code == 0
    help_text = capsys.readouterr().out
    assert 'surface-audit' in help_text
    assert 'simulate' in help_text
    assert 'demo' in help_text

    arguments = ['surface-audit', '--config', 'configs/task2.yaml', '--points', '41']
    assert cli_main(arguments) == 0
    first = json.loads(capsys.readouterr().out)
    assert cli_main(arguments) == 0
    second = json.loads(capsys.readouterr().out)

    assert first == second
    assert first['grid_points'] == 41
    assert first['diagnostics']['feasible'] is True


def test_cli_default_config_is_independent_of_the_calling_directory(
    tmp_path,
    monkeypatch,
    capsys,
):
    monkeypatch.chdir(tmp_path)

    assert cli_main(['config-hash']) == 0
    payload = json.loads(capsys.readouterr().out)

    assert len(payload['config_sha256']) == 64
