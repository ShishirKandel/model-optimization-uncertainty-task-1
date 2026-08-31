"""Fixed classical baselines with fold-local preprocessing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBRegressor
from xgboost.callback import EarlyStopping

from ..config import (
    Task1Config,
    XGBoostCandidateConfig,
    XGBoostEarlyStoppingConfig,
    load_config,
    validate_config,
)
from ..preprocess import (
    FeatureSpec,
    StrictFeatureTransformer,
    build_transformer,
    feature_spec,
)


@dataclass(frozen=True)
class RegressionPrediction:
    name: str
    row_ids: tuple[str, ...]
    predictions: np.ndarray
    estimator: object | None
    transformer: StrictFeatureTransformer | object | None
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        row_ids = _validated_result_row_ids(self.row_ids)
        predictions = _immutable_prediction_vector(
            self.predictions, row_ids, "regression predictions"
        )
        object.__setattr__(self, "row_ids", row_ids)
        object.__setattr__(self, "predictions", predictions)
        object.__setattr__(
            self, "metadata", MappingProxyType(dict(self.metadata))
        )


@dataclass(frozen=True)
class ClassificationPrediction:
    name: str
    row_ids: tuple[str, ...]
    probabilities: np.ndarray
    estimator: object | None
    transformer: StrictFeatureTransformer | object | None
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        row_ids = _validated_result_row_ids(self.row_ids)
        probabilities = _immutable_prediction_vector(
            self.probabilities, row_ids, "classification probabilities"
        )
        if not np.all((0.0 <= probabilities) & (probabilities <= 1.0)):
            raise ValueError("classification probabilities must lie in [0, 1]")
        object.__setattr__(self, "row_ids", row_ids)
        object.__setattr__(self, "probabilities", probabilities)
        object.__setattr__(
            self, "metadata", MappingProxyType(dict(self.metadata))
        )


def _validated_result_row_ids(row_ids: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(row_ids, tuple) or not row_ids:
        raise ValueError("prediction row_ids must be a non-empty tuple")
    if any(not isinstance(value, str) for value in row_ids):
        raise ValueError("prediction row_ids must contain strings")
    if any(not value.strip() for value in row_ids):
        raise ValueError("prediction row_ids must be non-blank")
    if any(value != value.strip() for value in row_ids):
        raise ValueError("prediction row_ids cannot have surrounding whitespace")
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("prediction row_ids must be unique")
    return row_ids


def _immutable_prediction_vector(
    values: object, row_ids: tuple[str, ...], label: str
) -> np.ndarray:
    try:
        array = np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric") from error
    if array.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional")
    if len(array) != len(row_ids):
        raise ValueError(f"{label} length must equal row_ids length")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite")
    array.setflags(write=False)
    return array


def _resolved_config(config: Task1Config | None) -> Task1Config:
    resolved = (
        config if config is not None else load_config(Path("configs/task1.yaml"))
    )
    return validate_config(resolved)


def _validated_row_ids(frame: pd.DataFrame, label: str) -> tuple[str, ...]:
    if frame.empty:
        raise ValueError(f"{label} frame must be non-empty")
    if "row_id" not in frame:
        raise ValueError(f"{label} frame requires row_id")
    values = frame["row_id"]
    if values.isna().any():
        raise ValueError(f"{label} row_id values must be non-null")
    text = values.map(str)
    stripped = text.str.strip()
    if stripped.eq("").any():
        raise ValueError(f"{label} row_id values must be non-blank")
    if not text.eq(stripped).all():
        raise ValueError(
            f"{label} row_id values cannot have surrounding whitespace"
        )
    if text.duplicated().any():
        raise ValueError(f"{label} row_id values must be unique")
    return tuple(text)


def _validated_target_years(frame: pd.DataFrame, label: str) -> np.ndarray:
    if "target_year" not in frame:
        raise ValueError(f"{label} frame requires target_year")
    years = pd.to_numeric(frame["target_year"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(years).all() or not np.equal(years, np.floor(years)).all():
        raise ValueError(f"{label} target_year values must be finite integers")
    return years.astype(np.int64)


def _validate_learned_boundary(
    train: pd.DataFrame, evaluate: pd.DataFrame, protocol: str
) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray, np.ndarray]:
    train_ids = _validated_row_ids(train, "training")
    evaluation_ids = _validated_row_ids(evaluate, "evaluation")
    overlap = sorted(set(train_ids) & set(evaluation_ids))
    if overlap:
        raise ValueError(
            f"training and evaluation row_id values overlap: {overlap[:5]}"
        )
    train_years = _validated_target_years(train, "training")
    evaluation_years = _validated_target_years(evaluate, "evaluation")
    if protocol in {"rolling_origin", "final_temporal"}:
        unique_evaluation_years = np.unique(evaluation_years)
        if len(unique_evaluation_years) != 1:
            raise ValueError("evaluation frame must contain exactly one target year")
        evaluation_year = int(unique_evaluation_years[0])
        if not np.all(train_years < evaluation_year):
            raise ValueError(
                "all training target_year values must be strictly earlier than "
                "the evaluation target year"
            )
    elif protocol in {"unseen_lake", "leave_one_basin_out"}:
        group_column = "GLO_ID" if protocol == "unseen_lake" else "BASIN"
        train_groups = _validated_group_values(train, group_column, "training")
        evaluation_groups = _validated_group_values(
            evaluate, group_column, "evaluation"
        )
        group_overlap = sorted(train_groups & evaluation_groups)
        if group_overlap:
            raise ValueError(
                f"{group_column} values overlap across spatial boundary: "
                f"{group_overlap[:5]}"
            )
        if protocol == "leave_one_basin_out" and len(evaluation_groups) != 1:
            raise ValueError("LOBO evaluation must contain exactly one BASIN")
    else:
        raise ValueError(f"unknown evaluation protocol: {protocol}")
    return train_ids, evaluation_ids, train_years, evaluation_years


def _validated_group_values(
    frame: pd.DataFrame, column: str, label: str
) -> set[str]:
    if column not in frame:
        raise ValueError(f"{label} spatial frame requires {column}")
    values = frame[column]
    if values.isna().any():
        raise ValueError(f"{label} {column} values must be non-null")
    text = values.map(str)
    stripped = text.str.strip()
    if stripped.eq("").any() or not text.eq(stripped).all():
        raise ValueError(f"{label} {column} values must be canonical non-blank text")
    return set(text)


def _numeric_target(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame:
        raise ValueError(f"training frame lacks target column: {column}")
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"training target {column} must be finite")
    return values


def _binary_target(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = _numeric_target(frame, column)
    if not set(np.unique(values)).issubset({0.0, 1.0}):
        raise ValueError(f"training target {column} must be binary")
    if len(np.unique(values)) != 2:
        raise ValueError("classifier training fold must contain both classes")
    return values.astype(int)


def _require_spec(
    spec: FeatureSpec | None, name: str, protocol: str
) -> FeatureSpec:
    if spec is None:
        raise ValueError(f"{name} requires an explicit FeatureSpec")
    if not isinstance(spec, FeatureSpec) or spec.feature_group is None:
        raise ValueError(f"{name} requires an exact registered FeatureSpec")
    registered = feature_spec(
        spec.feature_group,
        lobo=spec.lobo,
        direct_coordinate_ablation=spec.direct_coordinate_ablation,
    )
    if spec != registered:
        raise ValueError(f"{name} requires an exact registered FeatureSpec")
    expected_lobo = protocol == "leave_one_basin_out"
    if spec.lobo != expected_lobo:
        raise ValueError(
            "FeatureSpec lobo modifier must match the evaluation protocol"
        )
    return spec


def _selected_features(frame: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    missing = sorted(set(spec.columns) - set(frame.columns))
    if missing:
        raise ValueError(f"model frame lacks selected predictors: {missing}")
    return frame.loc[:, list(spec.columns)].copy()


def _fit_transformer(
    train: pd.DataFrame, evaluate: pd.DataFrame, spec: FeatureSpec
) -> tuple[StrictFeatureTransformer | object, np.ndarray, np.ndarray]:
    transformer = build_transformer(spec)
    train_values = transformer.fit_transform(_selected_features(train, spec))
    evaluate_values = transformer.transform(_selected_features(evaluate, spec))
    return transformer, np.asarray(train_values), np.asarray(evaluate_values)


def _previous_change_prediction(frame: pd.DataFrame) -> np.ndarray:
    required = {"previous_log_change", "missing_previous_change"}
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"previous-change frame lacks columns: {missing}")
    flags = pd.to_numeric(
        frame["missing_previous_change"], errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(flags).all() or not set(np.unique(flags)).issubset(
        {0.0, 1.0}
    ):
        raise ValueError("missing_previous_change must be binary")
    previous = pd.to_numeric(
        frame["previous_log_change"], errors="coerce"
    ).to_numpy(dtype=float)
    if (~flags.astype(bool) & ~np.isfinite(previous)).any():
        raise ValueError("previous_log_change has an unflagged missing value")
    return np.where(flags.astype(bool), 0.0, previous)


def _candidate(
    config: Task1Config, candidate_id: str | None
) -> XGBoostCandidateConfig:
    if candidate_id is None:
        raise ValueError("xgboost requires one frozen candidate_id")
    matches = [
        candidate for candidate in config.xgboost.candidates if candidate.id == candidate_id
    ]
    if len(matches) != 1:
        raise ValueError(f"unknown XGBoost candidate_id: {candidate_id}")
    return matches[0]


def _new_early_stopping_callback(
    settings: XGBoostEarlyStoppingConfig,
) -> EarlyStopping:
    return EarlyStopping(
        rounds=settings.rounds,
        metric_name=settings.metric_name,
        data_name=settings.data_name,
        min_delta=settings.min_delta,
        save_best=False,
    )


def _xgboost_parameters(
    config: Task1Config,
    candidate: XGBoostCandidateConfig,
    *,
    n_estimators: int,
) -> dict[str, object]:
    fixed = asdict(config.xgboost.fixed)
    fixed.pop("n_estimators_cap")
    return {
        **fixed,
        "max_depth": candidate.max_depth,
        "learning_rate": candidate.learning_rate,
        "n_estimators": n_estimators,
    }


def _fit_xgboost(
    train: pd.DataFrame,
    evaluate: pd.DataFrame,
    spec: FeatureSpec,
    config: Task1Config,
    candidate_id: str | None,
    target_column: str,
    protocol: str,
    frozen_iteration_count: int | None,
) -> RegressionPrediction:
    _, evaluation_ids, train_years, evaluation_years = _validate_learned_boundary(
        train, evaluate, protocol
    )
    candidate = _candidate(config, candidate_id)
    cap = config.xgboost.fixed.n_estimators_cap
    if protocol != "rolling_origin":
        if (
            isinstance(frozen_iteration_count, bool)
            or not isinstance(frozen_iteration_count, int)
            or not 1 <= frozen_iteration_count <= cap
        ):
            raise ValueError(
                "non-selection XGBoost protocols require frozen_iteration_count "
                f"as an integer in [1, {cap}]"
            )
        final_transformer = build_transformer(spec)
        outer_x = final_transformer.fit_transform(_selected_features(train, spec))
        evaluation_x = final_transformer.transform(
            _selected_features(evaluate, spec)
        )
        final_estimator = XGBRegressor(
            **_xgboost_parameters(
                config, candidate, n_estimators=frozen_iteration_count
            )
        )
        final_estimator.fit(
            outer_x, _numeric_target(train, target_column), verbose=False
        )
        predictions = np.asarray(
            final_estimator.predict(evaluation_x), dtype=float
        )
        return RegressionPrediction(
            name="xgboost",
            row_ids=evaluation_ids,
            predictions=predictions,
            estimator=final_estimator,
            transformer=final_transformer,
            metadata={
                "candidate_id": candidate.id,
                "inner_stopping_year": None,
                "outer_validation_year": (
                    int(evaluation_years[0])
                    if len(np.unique(evaluation_years)) == 1
                    else None
                ),
                "evaluation_target_years": tuple(
                    int(value) for value in np.unique(evaluation_years)
                ),
                "best_iteration_plus_one": frozen_iteration_count,
                "iteration_source": "caller_supplied",
            },
        )
    if frozen_iteration_count is not None:
        raise ValueError(
            "rolling_origin XGBoost cannot accept frozen_iteration_count"
        )
    inner_year = int(train_years.max())
    inner_fit = train.loc[train_years < inner_year].copy()
    inner_stop = train.loc[train_years == inner_year].copy()
    if inner_fit.empty or inner_stop.empty:
        raise ValueError("XGBoost requires earlier-inner and inner stopping rows")

    stopping_transformer = build_transformer(spec)
    inner_x = stopping_transformer.fit_transform(
        _selected_features(inner_fit, spec)
    )
    stopping_x = stopping_transformer.transform(
        _selected_features(inner_stop, spec)
    )
    callback = _new_early_stopping_callback(config.xgboost.early_stopping)
    stopping_estimator = XGBRegressor(
        **_xgboost_parameters(
            config, candidate, n_estimators=cap
        ),
        callbacks=[callback],
    )
    stopping_estimator.fit(
        inner_x,
        _numeric_target(inner_fit, target_column),
        eval_set=[(stopping_x, _numeric_target(inner_stop, target_column))],
        verbose=False,
    )
    best_iteration_plus_one = int(stopping_estimator.best_iteration) + 1
    if not 1 <= best_iteration_plus_one <= cap:
        raise RuntimeError("XGBoost returned an invalid best iteration")

    final_transformer = build_transformer(spec)
    outer_x = final_transformer.fit_transform(_selected_features(train, spec))
    evaluation_x = final_transformer.transform(
        _selected_features(evaluate, spec)
    )
    final_estimator = XGBRegressor(
        **_xgboost_parameters(
            config, candidate, n_estimators=best_iteration_plus_one
        )
    )
    final_estimator.fit(outer_x, _numeric_target(train, target_column), verbose=False)
    predictions = np.asarray(final_estimator.predict(evaluation_x), dtype=float)
    return RegressionPrediction(
        name="xgboost",
        row_ids=evaluation_ids,
        predictions=predictions,
        estimator=final_estimator,
        transformer=final_transformer,
        metadata={
            "candidate_id": candidate.id,
            "inner_stopping_year": inner_year,
            "outer_validation_year": (
                int(evaluation_years[0])
                if len(np.unique(evaluation_years)) == 1
                else None
            ),
            "evaluation_target_years": tuple(
                int(value) for value in np.unique(evaluation_years)
            ),
            "best_iteration_plus_one": best_iteration_plus_one,
            "iteration_source": "inner_early_stopping",
        },
    )


def fit_regression_baseline(
    name: str,
    train: pd.DataFrame,
    evaluate: pd.DataFrame,
    *,
    spec: FeatureSpec | None = None,
    config: Task1Config | None = None,
    candidate_id: str | None = None,
    target_column: str = "log_ratio",
    protocol: str = "rolling_origin",
    frozen_iteration_count: int | None = None,
) -> RegressionPrediction:
    """Fit one approved regression baseline and predict untouched rows."""

    if target_column != "log_ratio":
        raise ValueError("regression target must be log_ratio")
    if name != "xgboost" and frozen_iteration_count is not None:
        raise ValueError("frozen_iteration_count is only valid for xgboost")
    if name == "persistence":
        evaluation_ids = _validated_row_ids(evaluate, "evaluation")
        return RegressionPrediction(
            name=name,
            row_ids=evaluation_ids,
            predictions=np.zeros(len(evaluate), dtype=float),
            estimator=None,
            transformer=None,
            metadata={},
        )
    if name == "previous_change":
        evaluation_ids = _validated_row_ids(evaluate, "evaluation")
        return RegressionPrediction(
            name=name,
            row_ids=evaluation_ids,
            predictions=_previous_change_prediction(evaluate),
            estimator=None,
            transformer=None,
            metadata={},
        )
    if name == "ridge":
        _, evaluation_ids, _, _ = _validate_learned_boundary(
            train, evaluate, protocol
        )
        resolved = _resolved_config(config)
        selected = _require_spec(spec, name, protocol)
        transformer, train_x, evaluate_x = _fit_transformer(
            train, evaluate, selected
        )
        estimator = Ridge(**asdict(resolved.ridge))
        estimator.fit(train_x, _numeric_target(train, target_column))
        return RegressionPrediction(
            name=name,
            row_ids=evaluation_ids,
            predictions=np.asarray(estimator.predict(evaluate_x), dtype=float),
            estimator=estimator,
            transformer=transformer,
            metadata={},
        )
    if name == "xgboost":
        return _fit_xgboost(
            train,
            evaluate,
            _require_spec(spec, name, protocol),
            _resolved_config(config),
            candidate_id,
            target_column,
            protocol,
            frozen_iteration_count,
        )
    raise ValueError(f"unknown regression baseline: {name}")


def fit_classifier_baseline(
    name: str,
    train: pd.DataFrame,
    evaluate: pd.DataFrame,
    *,
    spec: FeatureSpec | None = None,
    config: Task1Config | None = None,
    target_column: str = "expansion",
    protocol: str = "rolling_origin",
) -> ClassificationPrediction:
    """Fit one approved classification baseline and return class-1 probability."""

    if name not in {"prevalence", "logistic"}:
        raise ValueError(f"unknown classifier baseline: {name}")
    if target_column != "expansion":
        raise ValueError("classifier target must be expansion")
    _, evaluation_ids, _, _ = _validate_learned_boundary(train, evaluate, protocol)
    target = _binary_target(train, target_column)
    if name == "prevalence":
        probabilities = np.full(len(evaluate), target.mean(), dtype=float)
        return ClassificationPrediction(
            name=name,
            row_ids=evaluation_ids,
            probabilities=probabilities,
            estimator=None,
            transformer=None,
            metadata={"training_prevalence": float(target.mean())},
        )

    resolved = _resolved_config(config)
    selected = _require_spec(spec, name, protocol)
    transformer, train_x, evaluate_x = _fit_transformer(
        train, evaluate, selected
    )
    estimator = LogisticRegression(**asdict(resolved.logistic))
    estimator.fit(train_x, target)
    class_one = int(np.flatnonzero(estimator.classes_ == 1)[0])
    probabilities = np.asarray(
        estimator.predict_proba(evaluate_x)[:, class_one], dtype=float
    )
    if not np.all((0.0 <= probabilities) & (probabilities <= 1.0)):
        raise RuntimeError("classifier returned probability outside [0, 1]")
    return ClassificationPrediction(
        name=name,
        row_ids=evaluation_ids,
        probabilities=probabilities,
        estimator=estimator,
        transformer=transformer,
        metadata={},
    )
