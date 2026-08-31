"""Frozen, strictly parsed Task 1 configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RidgeConfig:
    alpha: float
    fit_intercept: bool
    solver: str
    copy_X: bool
    positive: bool


@dataclass(frozen=True)
class LogisticConfig:
    C: float
    l1_ratio: float
    solver: str
    fit_intercept: bool
    class_weight: str | None
    dual: bool
    max_iter: int
    tol: float
    warm_start: bool
    random_state: int


@dataclass(frozen=True)
class XGBoostFixedConfig:
    booster: str
    objective: str
    eval_metric: str
    tree_method: str
    device: str
    n_estimators_cap: int
    min_child_weight: float
    subsample: float
    colsample_bytree: float
    reg_alpha: float
    reg_lambda: float
    gamma: float
    max_bin: int
    base_score: float | None
    enable_categorical: bool
    n_jobs: int
    random_state: int
    verbosity: int


@dataclass(frozen=True)
class XGBoostCandidateConfig:
    id: str
    max_depth: int
    learning_rate: float


@dataclass(frozen=True)
class XGBoostEarlyStoppingConfig:
    rounds: int
    min_delta: float
    metric_name: str
    data_name: str


@dataclass(frozen=True)
class XGBoostConfig:
    fixed: XGBoostFixedConfig
    candidates: tuple[XGBoostCandidateConfig, ...]
    early_stopping: XGBoostEarlyStoppingConfig


@dataclass(frozen=True)
class ExperimentConfig:
    feature_group_order: tuple[str, ...]
    primary_gp_kernel: str
    gp_kernel_ablation: str
    regression_selection_metrics: tuple[str, ...]
    classification_selection_metrics: tuple[str, ...]
    selection_tie_tolerance: float
    inner_stopping_rule: str
    final_iteration_rule: str


@dataclass(frozen=True)
class Task1Config:
    source_path: Path
    source_expected_md5: str
    source_table: str
    seed: int
    target_year: int
    selection_validation_years: tuple[int, ...]
    frozen_calibration_year: int
    primary_minimum_area: float
    kernels: tuple[str, ...]
    inducing_count: int
    lake_cluster_bootstrap_replicates: int
    climate_endpoint: str
    climate_timezone: str
    climate_cell_selection: str
    climate_elevation: str
    climate_start_date: str
    climate_end_date: str
    climate_batch_size: int
    climate_temperature_model: str
    climate_temperature_daily_variables: tuple[str, ...]
    climate_temperature_cache_directory: str
    climate_temperature_resolution: float
    climate_hydro_model: str
    climate_hydro_daily_variables: tuple[str, ...]
    climate_hydro_cache_directory: str
    climate_hydro_resolution: float
    ridge: RidgeConfig
    logistic: LogisticConfig
    xgboost: XGBoostConfig
    experiments: ExperimentConfig


def _strict_mapping(
    value: object, required_keys: set[str], path: str
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"configuration section {path} must be a mapping")
    non_string = [key for key in value if not isinstance(key, str)]
    if non_string:
        raise ValueError(f"configuration keys at {path} must be strings")
    keys = set(value)
    unknown = sorted(keys - required_keys)
    if unknown:
        raise ValueError(f"unknown configuration keys at {path}: {unknown}")
    missing = sorted(required_keys - keys)
    if missing:
        raise ValueError(f"missing configuration keys at {path}: {missing}")
    return value


def _sequence(value: object, path: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"configuration value {path} must be a YAML sequence")
    return value


def _string(value: object, path: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"configuration value {path} must be a string")
    return value


def _date_string(value: object, path: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, date):
        return value.isoformat()
    raise ValueError(f"configuration value {path} must be an ISO date string")


def _integer(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"configuration value {path} must be an integer")
    return value


def _number(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"configuration value {path} must be numeric")
    return float(value)


def _boolean(value: object, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"configuration value {path} must be boolean")
    return value


def _strings(value: object, path: str) -> tuple[str, ...]:
    return tuple(
        _string(item, f"{path}[{index}]")
        for index, item in enumerate(_sequence(value, path))
    )


def _integers(value: object, path: str) -> tuple[int, ...]:
    return tuple(
        _integer(item, f"{path}[{index}]")
        for index, item in enumerate(_sequence(value, path))
    )


def _parse_ridge(value: object) -> RidgeConfig:
    path = "model.ridge"
    raw = _strict_mapping(
        value,
        {"alpha", "fit_intercept", "solver", "copy_X", "positive"},
        path,
    )
    return RidgeConfig(
        alpha=_number(raw["alpha"], f"{path}.alpha"),
        fit_intercept=_boolean(raw["fit_intercept"], f"{path}.fit_intercept"),
        solver=_string(raw["solver"], f"{path}.solver"),
        copy_X=_boolean(raw["copy_X"], f"{path}.copy_X"),
        positive=_boolean(raw["positive"], f"{path}.positive"),
    )


def _parse_logistic(value: object) -> LogisticConfig:
    path = "model.logistic"
    raw = _strict_mapping(
        value,
        {
            "C",
            "l1_ratio",
            "solver",
            "fit_intercept",
            "class_weight",
            "dual",
            "max_iter",
            "tol",
            "warm_start",
            "random_state",
        },
        path,
    )
    class_weight = raw["class_weight"]
    if class_weight is not None and not isinstance(class_weight, str):
        raise ValueError(f"configuration value {path}.class_weight must be null or string")
    return LogisticConfig(
        C=_number(raw["C"], f"{path}.C"),
        l1_ratio=_number(raw["l1_ratio"], f"{path}.l1_ratio"),
        solver=_string(raw["solver"], f"{path}.solver"),
        fit_intercept=_boolean(raw["fit_intercept"], f"{path}.fit_intercept"),
        class_weight=class_weight,
        dual=_boolean(raw["dual"], f"{path}.dual"),
        max_iter=_integer(raw["max_iter"], f"{path}.max_iter"),
        tol=_number(raw["tol"], f"{path}.tol"),
        warm_start=_boolean(raw["warm_start"], f"{path}.warm_start"),
        random_state=_integer(raw["random_state"], f"{path}.random_state"),
    )


def _parse_xgboost(value: object) -> XGBoostConfig:
    root = _strict_mapping(
        value, {"fixed", "candidates", "early_stopping"}, "model.xgboost"
    )
    fixed_path = "model.xgboost.fixed"
    fixed_raw = _strict_mapping(
        root["fixed"],
        {
            "booster",
            "objective",
            "eval_metric",
            "tree_method",
            "device",
            "n_estimators_cap",
            "min_child_weight",
            "subsample",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "gamma",
            "max_bin",
            "base_score",
            "enable_categorical",
            "n_jobs",
            "random_state",
            "verbosity",
        },
        fixed_path,
    )
    base_score_raw = fixed_raw["base_score"]
    base_score = (
        None
        if base_score_raw is None
        else _number(base_score_raw, f"{fixed_path}.base_score")
    )
    fixed = XGBoostFixedConfig(
        booster=_string(fixed_raw["booster"], f"{fixed_path}.booster"),
        objective=_string(fixed_raw["objective"], f"{fixed_path}.objective"),
        eval_metric=_string(fixed_raw["eval_metric"], f"{fixed_path}.eval_metric"),
        tree_method=_string(fixed_raw["tree_method"], f"{fixed_path}.tree_method"),
        device=_string(fixed_raw["device"], f"{fixed_path}.device"),
        n_estimators_cap=_integer(
            fixed_raw["n_estimators_cap"], f"{fixed_path}.n_estimators_cap"
        ),
        min_child_weight=_number(
            fixed_raw["min_child_weight"], f"{fixed_path}.min_child_weight"
        ),
        subsample=_number(fixed_raw["subsample"], f"{fixed_path}.subsample"),
        colsample_bytree=_number(
            fixed_raw["colsample_bytree"], f"{fixed_path}.colsample_bytree"
        ),
        reg_alpha=_number(fixed_raw["reg_alpha"], f"{fixed_path}.reg_alpha"),
        reg_lambda=_number(fixed_raw["reg_lambda"], f"{fixed_path}.reg_lambda"),
        gamma=_number(fixed_raw["gamma"], f"{fixed_path}.gamma"),
        max_bin=_integer(fixed_raw["max_bin"], f"{fixed_path}.max_bin"),
        base_score=base_score,
        enable_categorical=_boolean(
            fixed_raw["enable_categorical"], f"{fixed_path}.enable_categorical"
        ),
        n_jobs=_integer(fixed_raw["n_jobs"], f"{fixed_path}.n_jobs"),
        random_state=_integer(
            fixed_raw["random_state"], f"{fixed_path}.random_state"
        ),
        verbosity=_integer(fixed_raw["verbosity"], f"{fixed_path}.verbosity"),
    )

    candidates: list[XGBoostCandidateConfig] = []
    for index, candidate_value in enumerate(
        _sequence(root["candidates"], "model.xgboost.candidates")
    ):
        path = f"model.xgboost.candidates[{index}]"
        raw = _strict_mapping(
            candidate_value, {"id", "max_depth", "learning_rate"}, path
        )
        candidates.append(
            XGBoostCandidateConfig(
                id=_string(raw["id"], f"{path}.id"),
                max_depth=_integer(raw["max_depth"], f"{path}.max_depth"),
                learning_rate=_number(
                    raw["learning_rate"], f"{path}.learning_rate"
                ),
            )
        )

    early_path = "model.xgboost.early_stopping"
    early_raw = _strict_mapping(
        root["early_stopping"],
        {"rounds", "min_delta", "metric_name", "data_name"},
        early_path,
    )
    early = XGBoostEarlyStoppingConfig(
        rounds=_integer(early_raw["rounds"], f"{early_path}.rounds"),
        min_delta=_number(early_raw["min_delta"], f"{early_path}.min_delta"),
        metric_name=_string(
            early_raw["metric_name"], f"{early_path}.metric_name"
        ),
        data_name=_string(early_raw["data_name"], f"{early_path}.data_name"),
    )
    return XGBoostConfig(fixed=fixed, candidates=tuple(candidates), early_stopping=early)


def _parse_experiments(value: object) -> ExperimentConfig:
    path = "experiments"
    raw = _strict_mapping(
        value,
        {
            "feature_group_order",
            "primary_gp_kernel",
            "gp_kernel_ablation",
            "regression_selection_metrics",
            "classification_selection_metrics",
            "selection_tie_tolerance",
            "inner_stopping_rule",
            "final_iteration_rule",
        },
        path,
    )
    return ExperimentConfig(
        feature_group_order=_strings(
            raw["feature_group_order"], f"{path}.feature_group_order"
        ),
        primary_gp_kernel=_string(
            raw["primary_gp_kernel"], f"{path}.primary_gp_kernel"
        ),
        gp_kernel_ablation=_string(
            raw["gp_kernel_ablation"], f"{path}.gp_kernel_ablation"
        ),
        regression_selection_metrics=_strings(
            raw["regression_selection_metrics"],
            f"{path}.regression_selection_metrics",
        ),
        classification_selection_metrics=_strings(
            raw["classification_selection_metrics"],
            f"{path}.classification_selection_metrics",
        ),
        selection_tie_tolerance=_number(
            raw["selection_tie_tolerance"], f"{path}.selection_tie_tolerance"
        ),
        inner_stopping_rule=_string(
            raw["inner_stopping_rule"], f"{path}.inner_stopping_rule"
        ),
        final_iteration_rule=_string(
            raw["final_iteration_rule"], f"{path}.final_iteration_rule"
        ),
    )


def load_config(path: Path) -> Task1Config:
    with Path(path).open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    raw = _strict_mapping(
        loaded,
        {
            "source",
            "reproducibility",
            "selection",
            "model",
            "uncertainty",
            "climate",
            "experiments",
        },
        "root",
    )
    source = _strict_mapping(
        raw["source"], {"path", "expected_md5", "table"}, "source"
    )
    reproducibility = _strict_mapping(
        raw["reproducibility"],
        {
            "seed",
            "target_year",
            "selection_validation_years",
            "frozen_calibration_year",
        },
        "reproducibility",
    )
    selection = _strict_mapping(
        raw["selection"], {"primary_minimum_area"}, "selection"
    )
    model = _strict_mapping(
        raw["model"], {"kernels", "inducing_count", "ridge", "logistic", "xgboost"}, "model"
    )
    uncertainty = _strict_mapping(
        raw["uncertainty"], {"lake_cluster_bootstrap_replicates"}, "uncertainty"
    )
    climate = _strict_mapping(
        raw["climate"],
        {
            "endpoint",
            "timezone",
            "cell_selection",
            "elevation",
            "start_date",
            "end_date",
            "batch_size",
            "temperature",
            "hydro",
        },
        "climate",
    )
    temperature = _strict_mapping(
        climate["temperature"],
        {"model", "daily_variables", "cache_directory", "resolution"},
        "climate.temperature",
    )
    hydro = _strict_mapping(
        climate["hydro"],
        {"model", "daily_variables", "cache_directory", "resolution"},
        "climate.hydro",
    )

    config = Task1Config(
        source_path=Path(_string(source["path"], "source.path")),
        source_expected_md5=_string(
            source["expected_md5"], "source.expected_md5"
        ),
        source_table=_string(source["table"], "source.table"),
        seed=_integer(reproducibility["seed"], "reproducibility.seed"),
        target_year=_integer(
            reproducibility["target_year"], "reproducibility.target_year"
        ),
        selection_validation_years=_integers(
            reproducibility["selection_validation_years"],
            "reproducibility.selection_validation_years",
        ),
        frozen_calibration_year=_integer(
            reproducibility["frozen_calibration_year"],
            "reproducibility.frozen_calibration_year",
        ),
        primary_minimum_area=_number(
            selection["primary_minimum_area"], "selection.primary_minimum_area"
        ),
        kernels=_strings(model["kernels"], "model.kernels"),
        inducing_count=_integer(model["inducing_count"], "model.inducing_count"),
        lake_cluster_bootstrap_replicates=_integer(
            uncertainty["lake_cluster_bootstrap_replicates"],
            "uncertainty.lake_cluster_bootstrap_replicates",
        ),
        climate_endpoint=_string(climate["endpoint"], "climate.endpoint"),
        climate_timezone=_string(climate["timezone"], "climate.timezone"),
        climate_cell_selection=_string(
            climate["cell_selection"], "climate.cell_selection"
        ),
        climate_elevation=_string(climate["elevation"], "climate.elevation"),
        climate_start_date=_date_string(
            climate["start_date"], "climate.start_date"
        ),
        climate_end_date=_date_string(climate["end_date"], "climate.end_date"),
        climate_batch_size=_integer(climate["batch_size"], "climate.batch_size"),
        climate_temperature_model=_string(
            temperature["model"], "climate.temperature.model"
        ),
        climate_temperature_daily_variables=_strings(
            temperature["daily_variables"], "climate.temperature.daily_variables"
        ),
        climate_temperature_cache_directory=_string(
            temperature["cache_directory"],
            "climate.temperature.cache_directory",
        ),
        climate_temperature_resolution=_number(
            temperature["resolution"], "climate.temperature.resolution"
        ),
        climate_hydro_model=_string(hydro["model"], "climate.hydro.model"),
        climate_hydro_daily_variables=_strings(
            hydro["daily_variables"], "climate.hydro.daily_variables"
        ),
        climate_hydro_cache_directory=_string(
            hydro["cache_directory"], "climate.hydro.cache_directory"
        ),
        climate_hydro_resolution=_number(
            hydro["resolution"], "climate.hydro.resolution"
        ),
        ridge=_parse_ridge(model["ridge"]),
        logistic=_parse_logistic(model["logistic"]),
        xgboost=_parse_xgboost(model["xgboost"]),
        experiments=_parse_experiments(raw["experiments"]),
    )
    _validate_config(config)
    return config


_EXPECTED_RIDGE = RidgeConfig(1.0, True, "cholesky", True, False)
_EXPECTED_LOGISTIC = LogisticConfig(
    1.0,
    0.0,
    "newton-cholesky",
    True,
    None,
    False,
    200,
    1.0e-8,
    False,
    7085,
)
_EXPECTED_XGBOOST = XGBoostConfig(
    fixed=XGBoostFixedConfig(
        "gbtree",
        "reg:squarederror",
        "rmse",
        "hist",
        "cpu",
        1500,
        5.0,
        1.0,
        1.0,
        0.0,
        10.0,
        0.0,
        256,
        None,
        False,
        1,
        7085,
        0,
    ),
    candidates=(
        XGBoostCandidateConfig("d2_lr003", 2, 0.03),
        XGBoostCandidateConfig("d2_lr008", 2, 0.08),
        XGBoostCandidateConfig("d3_lr003", 3, 0.03),
        XGBoostCandidateConfig("d3_lr008", 3, 0.08),
    ),
    early_stopping=XGBoostEarlyStoppingConfig(50, 1.0e-6, "rmse", "validation_0"),
)
_EXPECTED_EXPERIMENTS = ExperimentConfig(
    ("history", "history_physical", "complete"),
    "matern32",
    "rbf",
    ("macro_proportional_mae", "macro_proportional_rmse"),
    ("macro_brier", "macro_log_loss"),
    1.0e-12,
    "latest_outer_training_target_year",
    "median_selection_fold_best_iteration_plus_one",
)


def _validate_config(config: Task1Config) -> None:
    if (
        config.source_path.as_posix()
        != "data/raw/S2_20172024_NTB_GLOID_v1.02.gpkg"
        or config.source_expected_md5 != "3646ea7aa3c9c61b0cd84a2c7e586692"
        or config.source_table != "s2_20172024_ntb_gloid_v1.02"
    ):
        raise ValueError("source settings must remain fixed")
    if (
        config.seed != 7085
        or config.target_year != 2024
        or config.selection_validation_years != (2020, 2021, 2022)
        or config.frozen_calibration_year != 2023
    ):
        raise ValueError("reproducibility settings must remain fixed")
    if (
        config.primary_minimum_area != 0.028
        or config.kernels != ("matern32", "rbf")
        or config.inducing_count != 256
        or config.lake_cluster_bootstrap_replicates != 2000
    ):
        raise ValueError("model settings must remain fixed")
    if (
        config.climate_endpoint
        != "https://archive-api.open-meteo.com/v1/archive"
        or config.climate_timezone != "GMT"
        or config.climate_cell_selection != "nearest"
        or config.climate_elevation != "nan"
        or config.climate_start_date != "2016-12-01"
        or config.climate_end_date != "2023-11-30"
        or config.climate_batch_size != 25
    ):
        raise ValueError("climate request settings must remain fixed")
    if (
        config.climate_temperature_model != "era5_land"
        or config.climate_temperature_daily_variables
        != ("temperature_2m_mean",)
        or config.climate_temperature_cache_directory != "data/raw/era5_land"
        or config.climate_temperature_resolution != 0.1
    ):
        raise ValueError("ERA5-Land temperature source must remain fixed")
    if (
        config.climate_hydro_model != "era5"
        or config.climate_hydro_daily_variables
        != ("precipitation_sum", "snowfall_sum")
        or config.climate_hydro_cache_directory != "data/raw/era5"
        or config.climate_hydro_resolution != 0.25
    ):
        raise ValueError("ERA5 hydro source must remain fixed")
    if config.ridge != _EXPECTED_RIDGE:
        raise ValueError("Ridge settings must remain fixed")
    if config.logistic != _EXPECTED_LOGISTIC:
        raise ValueError("Logistic Regression settings must remain fixed")
    if config.xgboost != _EXPECTED_XGBOOST:
        raise ValueError("XGBoost settings must remain fixed")
    if config.experiments != _EXPECTED_EXPERIMENTS:
        raise ValueError("experiment selection settings must remain fixed")


def validate_config(config: Task1Config) -> Task1Config:
    """Validate an already-constructed config against the frozen contract."""

    if not isinstance(config, Task1Config):
        raise TypeError("config must be a Task1Config")
    _validate_config(config)
    return config


def config_sha256(config: Task1Config) -> str:
    value = asdict(config)
    value["source_path"] = config.source_path.as_posix()
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
