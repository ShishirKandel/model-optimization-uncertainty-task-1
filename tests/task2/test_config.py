from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from task2.config import canonical_config_hash, load_task2_config


CONFIG_PATH = Path("configs/task2.yaml")


def test_frozen_config_loads_the_complete_manual_controller_contract() -> None:
    config = load_task2_config(CONFIG_PATH)

    assert config.flc.error_universe == (-8.0, 8.0)
    assert config.flc.outdoor_universe == (-10.0, 40.0)
    assert config.flc.output_universe == (-100.0, 100.0)
    assert tuple(item.centre for item in config.flc.error_sets) == (-8.0, -4.0, 0.0, 4.0, 8.0)
    assert tuple(item.centre for item in config.flc.outdoor_sets) == (-10.0, 15.0, 40.0)
    assert len(config.flc.output_sets) == 7
    assert config.flc.rule_table == (
        (1, 0, 0),
        (2, 1, 1),
        (4, 3, 2),
        (5, 5, 4),
        (6, 6, 5),
    )
    assert config.flc.output_grid_points == 201
    assert config.diagnostics.curvature_grid_points == 41
    assert config.diagnostics.safety_grid_points == 101
    assert config.seeds.flc_ga == (7085, 7086, 7087, 7088, 7089)
    assert config.seeds.cec == tuple(range(7085, 7100))


def test_config_rejects_unknown_keys_instead_of_silently_ignoring_them(tmp_path: Path) -> None:
    payload = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    payload["flc"]["unexpected_setting"] = True
    path = tmp_path / "unknown.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected_setting"):
        load_task2_config(path)


@pytest.mark.parametrize(
    ("section", "key"),
    [
        (None, "unexpected_root_setting"),
        ("simulation", "unexpected_simulation_setting"),
    ],
)
def test_config_strictness_applies_beyond_the_flc_section(
    tmp_path: Path,
    section: str | None,
    key: str,
) -> None:
    payload = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    target = payload if section is None else payload[section]
    target[key] = True
    path = tmp_path / f"unknown-{section or 'root'}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match=key):
        load_task2_config(path)


def test_config_rejects_an_incomplete_rule_table(tmp_path: Path) -> None:
    payload = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    payload["flc"]["rule_table"] = payload["flc"]["rule_table"][:-1]
    path = tmp_path / "bad-rules.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="5 rows"):
        load_task2_config(path)


def test_canonical_hash_is_stable_and_changes_with_semantics() -> None:
    config = load_task2_config(CONFIG_PATH)
    same = replace(config)
    changed = replace(config, flc=replace(config.flc, output_grid_points=203))

    assert canonical_config_hash(config) == canonical_config_hash(same)
    assert canonical_config_hash(config) != canonical_config_hash(changed)


def test_ga_tournament_cannot_exceed_the_population():
    config = load_task2_config(CONFIG_PATH)

    with pytest.raises(ValueError, match='tournament_size'):
        replace(config.ga, tournament_size=config.ga.population + 1)


def test_each_fuzzy_partition_requires_unique_semantic_names():
    parameters = load_task2_config(CONFIG_PATH).flc
    duplicated = replace(parameters.error_sets[1], name=parameters.error_sets[0].name)
    duplicate_partition = (
        parameters.error_sets[0],
        duplicated,
        parameters.error_sets[2],
        parameters.error_sets[3],
        parameters.error_sets[4],
    )

    with pytest.raises(ValueError, match='unique names'):
        replace(parameters, error_sets=duplicate_partition)
