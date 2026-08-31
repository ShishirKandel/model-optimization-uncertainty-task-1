from __future__ import annotations

from dataclasses import asdict, fields, is_dataclass, replace
from pathlib import Path
import sqlite3

import pandas as pd
import pytest
import yaml

from src.task1 import cli
from src.task1.config import config_sha256, load_config
from src.task1.source import (
    REQUIRED_COLUMNS,
    DataInvariantError,
    load_glo_attributes,
    validate_glo_source,
)


@pytest.fixture
def raw_gpkg() -> Path:
    return Path("data/raw/S2_20172024_NTB_GLOID_v1.02.gpkg")


def test_verified_source_reproduces_nepal_contract(raw_gpkg: Path) -> None:
    frame = load_glo_attributes(raw_gpkg)
    audit = validate_glo_source(frame)

    assert tuple(frame.columns) == REQUIRED_COLUMNS
    assert audit == {
        "total_rows": 22294,
        "nepal_rows": 12045,
        "nepal_lakes": 2347,
        "duplicate_lake_years": 0,
        "missing_required_nepal_values": 0,
        "non_positive_nepal_areas": 0,
    }


def test_validation_rejects_missing_columns() -> None:
    import pandas as pd

    with pytest.raises(DataInvariantError, match="missing source columns"):
        validate_glo_source(pd.DataFrame({"GLO_ID": [1]}))


@pytest.mark.parametrize(
    ("original", "changed"),
    [
        ("path: data/raw/S2_20172024_NTB_GLOID_v1.02.gpkg", "path: data/raw/other.gpkg"),
        ("expected_md5: 3646ea7aa3c9c61b0cd84a2c7e586692", "expected_md5: 00000000000000000000000000000000"),
        ("table: s2_20172024_ntb_gloid_v1.02", "table: another_table"),
        ("seed: 7085", "seed: 7086"),
        ("target_year: 2024", "target_year: 2025"),
        ("selection_validation_years: [2020, 2021, 2022]", "selection_validation_years: [2020, 2021]"),
        ("frozen_calibration_year: 2023", "frozen_calibration_year: 2024"),
        ("primary_minimum_area: 0.028", "primary_minimum_area: 0.029"),
        ("kernels: [matern32, rbf]", "kernels: [rbf, matern32]"),
        ("kernels: [matern32, rbf]", "kernels: [matern32, matern32, rbf]"),
        ("inducing_count: 256", "inducing_count: 255"),
        ("lake_cluster_bootstrap_replicates: 2000", "lake_cluster_bootstrap_replicates: 1999"),
        ("model: era5_land", "model: another_model"),
        ("model: era5", "model: another_model"),
        ("batch_size: 25", "batch_size: 26"),
        ("start_date: 2016-12-01", "start_date: 2017-01-01"),
        ("end_date: 2023-11-30", "end_date: 2024-11-30"),
    ],
)
def test_load_config_rejects_any_materially_changed_frozen_value(
    tmp_path: Path, original: str, changed: str
) -> None:
    source = Path("configs/task1.yaml").read_text(encoding="utf-8")
    mutated = tmp_path / "mutated.yaml"
    mutated.write_text(source.replace(original, changed), encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(mutated)


def test_cli_does_not_silently_read_default_table_for_configured_table(
    raw_gpkg: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configured = replace(load_config(Path("configs/task1.yaml")), source_table="not_a_real_table")
    monkeypatch.setattr(cli, "load_config", lambda _: configured)
    monkeypatch.setattr(cli, "file_md5", lambda _: configured.source_expected_md5)

    with pytest.raises((pd.errors.DatabaseError, sqlite3.OperationalError), match="not_a_real_table"):
        cli.source_audit(type("Args", (), {"config": "ignored.yaml"})())


def test_frozen_composite_source_directories_and_resolutions_are_exact() -> None:
    config = load_config(Path("configs/task1.yaml"))
    assert config.climate_temperature_cache_directory == "data/raw/era5_land"
    assert config.climate_temperature_resolution == 0.1
    assert config.climate_hydro_cache_directory == "data/raw/era5"
    assert config.climate_hydro_resolution == 0.25


def test_frozen_baseline_xgboost_and_experiment_settings_are_exact() -> None:
    config = load_config(Path("configs/task1.yaml"))

    assert asdict(config.ridge) == {
        "alpha": 1.0,
        "fit_intercept": True,
        "solver": "cholesky",
        "copy_X": True,
        "positive": False,
    }
    assert asdict(config.logistic) == {
        "C": 1.0,
        "l1_ratio": 0.0,
        "solver": "newton-cholesky",
        "fit_intercept": True,
        "class_weight": None,
        "dual": False,
        "max_iter": 200,
        "tol": 1.0e-8,
        "warm_start": False,
        "random_state": 7085,
    }
    assert asdict(config.xgboost.fixed) == {
        "booster": "gbtree",
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "device": "cpu",
        "n_estimators_cap": 1500,
        "min_child_weight": 5.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_alpha": 0.0,
        "reg_lambda": 10.0,
        "gamma": 0.0,
        "max_bin": 256,
        "base_score": None,
        "enable_categorical": False,
        "n_jobs": 1,
        "random_state": 7085,
        "verbosity": 0,
    }
    assert [asdict(candidate) for candidate in config.xgboost.candidates] == [
        {"id": "d2_lr003", "max_depth": 2, "learning_rate": 0.03},
        {"id": "d2_lr008", "max_depth": 2, "learning_rate": 0.08},
        {"id": "d3_lr003", "max_depth": 3, "learning_rate": 0.03},
        {"id": "d3_lr008", "max_depth": 3, "learning_rate": 0.08},
    ]
    assert asdict(config.xgboost.early_stopping) == {
        "rounds": 50,
        "min_delta": 1.0e-6,
        "metric_name": "rmse",
        "data_name": "validation_0",
    }
    assert asdict(config.experiments) == {
        "feature_group_order": ("history", "history_physical", "complete"),
        "primary_gp_kernel": "matern32",
        "gp_kernel_ablation": "rbf",
        "regression_selection_metrics": (
            "macro_proportional_mae",
            "macro_proportional_rmse",
        ),
        "classification_selection_metrics": ("macro_brier", "macro_log_loss"),
        "selection_tie_tolerance": 1.0e-12,
        "inner_stopping_rule": "latest_outer_training_target_year",
        "final_iteration_rule": "median_selection_fold_best_iteration_plus_one",
    }


def _insert_unknown_key(value: object, path: tuple[object, ...]) -> object:
    cursor = value
    for part in path:
        cursor = cursor[part]  # type: ignore[index]
    cursor["unexpected_setting"] = "forbidden"  # type: ignore[index]
    return value


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("source",),
        ("reproducibility",),
        ("selection",),
        ("model",),
        ("model", "ridge"),
        ("model", "logistic"),
        ("model", "xgboost"),
        ("model", "xgboost", "fixed"),
        ("model", "xgboost", "candidates", 0),
        ("model", "xgboost", "early_stopping"),
        ("uncertainty",),
        ("climate",),
        ("climate", "temperature"),
        ("climate", "hydro"),
        ("experiments",),
    ],
)
def test_load_config_rejects_unknown_keys_at_every_level(
    tmp_path: Path, path: tuple[object, ...]
) -> None:
    raw = yaml.safe_load(Path("configs/task1.yaml").read_text(encoding="utf-8"))
    mutated = _insert_unknown_key(raw, path)
    path_out = tmp_path / "unknown.yaml"
    path_out.write_text(yaml.safe_dump(mutated, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown configuration keys"):
        load_config(path_out)


def _different(value: object) -> object:
    if value is None:
        return 0.5
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 0.5
    if isinstance(value, str):
        return value + "_changed"
    if isinstance(value, tuple):
        return tuple(reversed(value)) + (("changed",) if len(value) < 2 else ())
    raise TypeError(type(value))


def test_every_new_parsed_setting_changes_the_canonical_config_hash() -> None:
    config = load_config(Path("configs/task1.yaml"))
    baseline = config_sha256(config)
    variants = []

    for section_name in ("ridge", "logistic", "experiments"):
        section = getattr(config, section_name)
        assert is_dataclass(section)
        for field in fields(section):
            changed = replace(
                section, **{field.name: _different(getattr(section, field.name))}
            )
            variants.append(replace(config, **{section_name: changed}))

    for section_name in ("fixed", "early_stopping"):
        section = getattr(config.xgboost, section_name)
        for field in fields(section):
            changed = replace(
                section, **{field.name: _different(getattr(section, field.name))}
            )
            variants.append(
                replace(
                    config,
                    xgboost=replace(config.xgboost, **{section_name: changed}),
                )
            )

    candidate = config.xgboost.candidates[0]
    for field in fields(candidate):
        changed_candidate = replace(
            candidate, **{field.name: _different(getattr(candidate, field.name))}
        )
        variants.append(
            replace(
                config,
                xgboost=replace(
                    config.xgboost,
                    candidates=(changed_candidate, *config.xgboost.candidates[1:]),
                ),
            )
        )

    assert variants
    assert all(config_sha256(variant) != baseline for variant in variants)
