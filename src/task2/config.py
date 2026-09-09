"""Strict loading and canonical hashing for the frozen Task 2 configuration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml

from task2.contracts import (
    CECSettings,
    DiagnosticSettings,
    FLCParameters,
    FuzzySet,
    GASettings,
    ReferenceSettings,
    SeedSettings,
    SimulationConfig,
    Task2Config,
)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "task2.yaml"


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} keys must be strings")
    return dict(value)


def _expect_keys(
    value: Mapping[str, Any],
    label: str,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    allowed = required | (optional or set())
    missing = sorted(required - set(value))
    unexpected = sorted(set(value) - allowed)
    if missing:
        raise ValueError(f"{label} is missing required keys: {', '.join(missing)}")
    if unexpected:
        raise ValueError(f"{label} contains unexpected keys: {', '.join(unexpected)}")


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _boolean(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _sequence(value: object, label: str) -> list[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be a sequence")
    return list(value)


def _number_pair(value: object, label: str) -> tuple[float, float]:
    items = _sequence(value, label)
    if len(items) != 2:
        raise ValueError(f"{label} must contain exactly two values")
    return (_number(items[0], f"{label}[0]"), _number(items[1], f"{label}[1]"))


def _integer_tuple(value: object, label: str) -> tuple[int, ...]:
    return tuple(_integer(item, f"{label}[{index}]") for index, item in enumerate(_sequence(value, label)))


def _fuzzy_sets(value: object, label: str) -> tuple[FuzzySet, ...]:
    result: list[FuzzySet] = []
    for index, raw_item in enumerate(_sequence(value, label)):
        item_label = f"{label}[{index}]"
        item = _mapping(raw_item, item_label)
        _expect_keys(
            item,
            item_label,
            {"name", "centre", "width"},
            {"left_shoulder", "right_shoulder"},
        )
        result.append(
            FuzzySet(
                name=_string(item["name"], f"{item_label}.name"),
                centre=_number(item["centre"], f"{item_label}.centre"),
                width=_number(item["width"], f"{item_label}.width"),
                left_shoulder=_boolean(
                    item.get("left_shoulder", False),
                    f"{item_label}.left_shoulder",
                ),
                right_shoulder=_boolean(
                    item.get("right_shoulder", False),
                    f"{item_label}.right_shoulder",
                ),
            )
        )
    return tuple(result)


def _flc_parameters(value: object) -> FLCParameters:
    flc = _mapping(value, "flc")
    _expect_keys(flc, "flc", {"universes", "sets", "rule_table", "output_grid_points"})

    universes = _mapping(flc["universes"], "flc.universes")
    _expect_keys(universes, "flc.universes", {"error", "outdoor", "output"})
    fuzzy_sets = _mapping(flc["sets"], "flc.sets")
    _expect_keys(fuzzy_sets, "flc.sets", {"error", "outdoor", "output"})

    raw_rule_table = _sequence(flc["rule_table"], "flc.rule_table")
    if len(raw_rule_table) != 5:
        raise ValueError("flc.rule_table must contain exactly 5 rows")
    rule_table = tuple(
        _integer_tuple(row, f"flc.rule_table[{index}]")
        for index, row in enumerate(raw_rule_table)
    )

    return FLCParameters(
        error_universe=_number_pair(universes["error"], "flc.universes.error"),
        outdoor_universe=_number_pair(universes["outdoor"], "flc.universes.outdoor"),
        output_universe=_number_pair(universes["output"], "flc.universes.output"),
        error_sets=_fuzzy_sets(fuzzy_sets["error"], "flc.sets.error"),
        outdoor_sets=_fuzzy_sets(fuzzy_sets["outdoor"], "flc.sets.outdoor"),
        output_sets=_fuzzy_sets(fuzzy_sets["output"], "flc.sets.output"),
        rule_table=rule_table,
        output_grid_points=_integer(flc["output_grid_points"], "flc.output_grid_points"),
    )


def load_task2_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Task2Config:
    """Load a Task 2 YAML document, rejecting every missing or unknown key."""

    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Task 2 config not found: {config_path}") from error
    root = _mapping(payload, "root")
    _expect_keys(
        root,
        "root",
        {"version", "flc", "diagnostics", "simulation", "reference_data", "ga", "cec", "seeds"},
    )

    diagnostics = _mapping(root["diagnostics"], "diagnostics")
    diagnostic_keys = {
        "numerical_reference_points",
        "coverage_grid_points",
        "curvature_grid_points",
        "safety_grid_points",
        "minimum_error_slope",
        "maximum_outdoor_slope",
    }
    _expect_keys(diagnostics, "diagnostics", diagnostic_keys)

    simulation = _mapping(root["simulation"], "simulation")
    simulation_keys = {
        "preferred_temperature",
        "time_step_minutes",
        "duration_hours",
        "thermal_time_constant_hours",
        "hvac_gain_celsius_per_hour",
    }
    _expect_keys(simulation, "simulation", simulation_keys)

    reference = _mapping(root["reference_data"], "reference_data")
    reference_keys = {
        "count",
        "train_count",
        "validation_count",
        "test_count",
        "source_type",
        "policy_error_gain",
        "policy_outdoor_gain",
    }
    _expect_keys(reference, "reference_data", reference_keys)

    ga = _mapping(root["ga"], "ga")
    ga_keys = {
        "population",
        "generations",
        "tournament_size",
        "crossover_probability",
        "crossover_distribution_index",
        "mutation_probability",
        "mutation_distribution_index",
        "elite_count",
    }
    _expect_keys(ga, "ga", ga_keys)

    cec = _mapping(root["cec"], "cec")
    _expect_keys(cec, "cec", {"functions", "dimensions", "runs", "evaluations_per_dimension"})

    seeds = _mapping(root["seeds"], "seeds")
    _expect_keys(seeds, "seeds", {"lhs_stream", "split_stream", "flc_ga", "cec"})

    return Task2Config(
        version=_integer(root["version"], "version"),
        flc=_flc_parameters(root["flc"]),
        diagnostics=DiagnosticSettings(
            numerical_reference_points=_integer(diagnostics["numerical_reference_points"], "diagnostics.numerical_reference_points"),
            coverage_grid_points=_integer(diagnostics["coverage_grid_points"], "diagnostics.coverage_grid_points"),
            curvature_grid_points=_integer(diagnostics["curvature_grid_points"], "diagnostics.curvature_grid_points"),
            safety_grid_points=_integer(diagnostics["safety_grid_points"], "diagnostics.safety_grid_points"),
            minimum_error_slope=_number(diagnostics["minimum_error_slope"], "diagnostics.minimum_error_slope"),
            maximum_outdoor_slope=_number(diagnostics["maximum_outdoor_slope"], "diagnostics.maximum_outdoor_slope"),
        ),
        simulation=SimulationConfig(
            preferred_temperature=_number(simulation["preferred_temperature"], "simulation.preferred_temperature"),
            time_step_minutes=_number(simulation["time_step_minutes"], "simulation.time_step_minutes"),
            duration_hours=_number(simulation["duration_hours"], "simulation.duration_hours"),
            thermal_time_constant_hours=_number(simulation["thermal_time_constant_hours"], "simulation.thermal_time_constant_hours"),
            hvac_gain_celsius_per_hour=_number(simulation["hvac_gain_celsius_per_hour"], "simulation.hvac_gain_celsius_per_hour"),
        ),
        reference_data=ReferenceSettings(
            count=_integer(reference["count"], "reference_data.count"),
            train_count=_integer(reference["train_count"], "reference_data.train_count"),
            validation_count=_integer(reference["validation_count"], "reference_data.validation_count"),
            test_count=_integer(reference["test_count"], "reference_data.test_count"),
            source_type=_string(reference["source_type"], "reference_data.source_type"),
            policy_error_gain=_number(reference["policy_error_gain"], "reference_data.policy_error_gain"),
            policy_outdoor_gain=_number(reference["policy_outdoor_gain"], "reference_data.policy_outdoor_gain"),
        ),
        ga=GASettings(
            population=_integer(ga["population"], "ga.population"),
            generations=_integer(ga["generations"], "ga.generations"),
            tournament_size=_integer(ga["tournament_size"], "ga.tournament_size"),
            crossover_probability=_number(ga["crossover_probability"], "ga.crossover_probability"),
            crossover_distribution_index=_number(ga["crossover_distribution_index"], "ga.crossover_distribution_index"),
            mutation_probability=_number(ga["mutation_probability"], "ga.mutation_probability"),
            mutation_distribution_index=_number(ga["mutation_distribution_index"], "ga.mutation_distribution_index"),
            elite_count=_integer(ga["elite_count"], "ga.elite_count"),
        ),
        cec=CECSettings(
            functions=tuple(_string(item, f"cec.functions[{index}]") for index, item in enumerate(_sequence(cec["functions"], "cec.functions"))),
            dimensions=_integer_tuple(cec["dimensions"], "cec.dimensions"),
            runs=_integer(cec["runs"], "cec.runs"),
            evaluations_per_dimension=_integer(cec["evaluations_per_dimension"], "cec.evaluations_per_dimension"),
        ),
        seeds=SeedSettings(
            lhs_stream=_integer_tuple(seeds["lhs_stream"], "seeds.lhs_stream"),
            split_stream=_integer_tuple(seeds["split_stream"], "seeds.split_stream"),
            flc_ga=_integer_tuple(seeds["flc_ga"], "seeds.flc_ga"),
            cec=_integer_tuple(seeds["cec"], "seeds.cec"),
        ),
    )


def manual_parameters(config: Task2Config | None = None) -> FLCParameters:
    """Return the immutable manual-controller parameters from the frozen config."""

    return (config or load_task2_config()).flc


def canonical_config_hash(config: Task2Config) -> str:
    """Hash semantic config content independently of YAML formatting or key order."""

    canonical = json.dumps(
        asdict(config),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
