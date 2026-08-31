"""Development-only interval, probability, and threshold calibration."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from .metrics import (
    _binary_vector,
    _float_vector,
    _f1,
    _open_unit_interval,
    _probability_vector,
    _same_shape,
    _validated_row_ids,
)


_FINAL_CALIBRATION_TARGET_YEAR = 2023
_SEALED_TARGET_YEAR = 2024
_LOGIT_CLIP_EPSILON = 1.0e-6
_XGBOOST_SELECTION_SCHEMA = "task1-xgboost-fixed-count-selection-v1"
_XGBOOST_ITERATION_RULE = "median_selection_fold_best_iteration_plus_one"
_XGBOOST_SELECTION_YEARS = (2020, 2021, 2022)
_XGBOOST_MAX_ITERATIONS = 1500
_XGBOOST_CANDIDATES = {
    "d2_lr003": (2, 0.03),
    "d2_lr008": (2, 0.08),
    "d3_lr003": (3, 0.03),
    "d3_lr008": (3, 0.08),
}
_XGBOOST_ROOT_FIELDS = {
    "schema_version",
    "final_iteration_rule",
    "winning_candidate_id",
    "candidate_registry",
    "fold_results",
    "fixed_iteration_count",
    "config_sha256",
    "source_tree_sha256",
}
_SIGMOID_LOGISTIC_SETTINGS = {
    "C": 1.0,
    "l1_ratio": 0.0,
    "solver": "lbfgs",
    "fit_intercept": True,
    "class_weight": None,
    "dual": False,
    "max_iter": 1000,
    "tol": 1.0e-10,
    "warm_start": False,
    "random_state": 7085,
}


@dataclass(frozen=True)
class IntervalScaleCalibration:
    """Finite-sample conformal multiplier for a nominal normal scale."""

    scale_factor: float
    standardised_residual_quantile: float
    nominal_normal_quantile: float
    rank: int
    n: int
    alpha: float
    calibration_target_years: tuple[int, ...]


@dataclass(frozen=True)
class SigmoidCalibrator:
    """Immutable one-dimensional Platt/sigmoid calibration parameters."""

    coefficient: float
    intercept: float
    clip_epsilon: float
    training_rows: int
    calibration_target_years: tuple[int, ...]

    def __post_init__(self) -> None:
        if not np.isfinite([self.coefficient, self.intercept]).all():
            raise ValueError("sigmoid parameters must be finite")
        if self.clip_epsilon != _LOGIT_CLIP_EPSILON:
            raise ValueError("sigmoid clip_epsilon does not match the fixed contract")
        if type(self.training_rows) is not int or self.training_rows < 1:
            raise ValueError("sigmoid training_rows must be a positive integer")

    def predict(self, raw_probabilities: object) -> np.ndarray:
        probabilities = _probability_vector(
            raw_probabilities, "raw probabilities"
        )
        clipped = np.clip(
            probabilities, self.clip_epsilon, 1.0 - self.clip_epsilon
        )
        log_odds = np.log(clipped) - np.log1p(-clipped)
        calibrated = np.asarray(
            expit(self.coefficient * log_odds + self.intercept),
            dtype=np.float64,
        )
        if not np.isfinite(calibrated).all():
            raise RuntimeError("sigmoid calibration returned a non-finite probability")
        calibrated.setflags(write=False)
        return calibrated


@dataclass(frozen=True)
class F1ThresholdSelection:
    threshold: float
    f1: float
    tie_count: int
    candidate_count: int
    calibration_target_years: tuple[int, ...]


@dataclass(frozen=True)
class XGBoostFixedCountSelection:
    """Hash-bound, development-only fixed-iteration selection identity."""

    candidate_id: str
    fixed_iteration_count: int
    fold_counts: tuple[tuple[int, int], ...]
    selection_artifact_sha256: str
    config_sha256: str
    source_tree_sha256: str
    final_iteration_rule: str


def _exact_object_fields(
    value: object, expected: set[str], label: str
) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} fields must be exactly {sorted(expected)}")
    return value


def _validated_sha256(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase 64-hex SHA-256")
    return value


def _json_object_without_duplicate_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"selection JSON contains duplicate field {key!r}")
        result[key] = value
    return result


def _strict_iteration_count(value: object) -> int:
    if type(value) is not int or not 1 <= value <= _XGBOOST_MAX_ITERATIONS:
        raise ValueError(
            "XGBoost iteration count must be an integer from 1 through 1500"
        )
    return value


def median_iteration_count(counts: object) -> int:
    """Return the lower order statistic for an even-length integer sequence.

    Task 1 has exactly three selection folds, so its median is unique.  Defining
    the even case as the lower middle observation avoids inventing a fractional
    tree count and keeps the rule deterministic for validation helpers.
    """

    if isinstance(counts, (str, bytes, dict)):
        raise ValueError("iteration counts must be a non-empty sequence")
    try:
        values = list(counts)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError("iteration counts must be a non-empty sequence") from error
    if not values:
        raise ValueError("iteration counts must be a non-empty sequence")
    validated = sorted(_strict_iteration_count(value) for value in values)
    return validated[(len(validated) - 1) // 2]


def bind_xgboost_fixed_count(
    selection_artifact: str | Path,
    *,
    expected_artifact_sha256: str,
    expected_config_sha256: str,
    expected_source_tree_sha256: str,
) -> XGBoostFixedCountSelection:
    """Validate and bind a frozen 2020--2022 XGBoost selection artifact.

    The artifact is read once; both its SHA-256 and parsed manifest therefore
    describe the same byte snapshot.  This function does not fit a model or
    inspect any evaluation outcome.
    """

    expected_artifact = _validated_sha256(
        expected_artifact_sha256, "expected artifact SHA-256"
    )
    expected_config = _validated_sha256(
        expected_config_sha256, "expected config SHA-256"
    )
    expected_source = _validated_sha256(
        expected_source_tree_sha256, "expected source-tree SHA-256"
    )
    payload = Path(selection_artifact).read_bytes()
    artifact_sha256 = hashlib.sha256(payload).hexdigest()
    if artifact_sha256 != expected_artifact:
        raise ValueError("XGBoost selection artifact SHA-256 mismatch")
    try:
        manifest = json.loads(
            payload,
            object_pairs_hook=_json_object_without_duplicate_fields,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("XGBoost selection artifact is not valid JSON") from error
    root = _exact_object_fields(manifest, _XGBOOST_ROOT_FIELDS, "root")
    if root["schema_version"] != _XGBOOST_SELECTION_SCHEMA:
        raise ValueError("XGBoost selection schema version is not recognised")
    if root["final_iteration_rule"] != _XGBOOST_ITERATION_RULE:
        raise ValueError("XGBoost final iteration rule does not match the contract")

    registry = root["candidate_registry"]
    if not isinstance(registry, list) or len(registry) != len(_XGBOOST_CANDIDATES):
        raise ValueError("XGBoost candidate registry must contain four candidates")
    registered: set[str] = set()
    for raw_entry in registry:
        entry = _exact_object_fields(
            raw_entry,
            {"id", "max_depth", "learning_rate"},
            "candidate registry entry",
        )
        candidate_id = entry["id"]
        if not isinstance(candidate_id, str) or candidate_id in registered:
            raise ValueError("XGBoost candidate registry IDs must be unique")
        registered.add(candidate_id)
        expected_parameters = _XGBOOST_CANDIDATES.get(candidate_id)
        depth = entry["max_depth"]
        learning_rate = entry["learning_rate"]
        if (
            expected_parameters is None
            or type(depth) is not int
            or type(learning_rate) not in (int, float)
            or not math.isfinite(learning_rate)
            or (depth, float(learning_rate)) != expected_parameters
        ):
            raise ValueError("XGBoost candidate registry differs from the fixed grid")
    if registered != set(_XGBOOST_CANDIDATES):
        raise ValueError("XGBoost candidate registry differs from the fixed grid")

    winner = root["winning_candidate_id"]
    if not isinstance(winner, str) or winner not in registered:
        raise ValueError("XGBoost winning candidate is not in the candidate registry")
    raw_folds = root["fold_results"]
    if not isinstance(raw_folds, list) or len(raw_folds) != 3:
        raise ValueError("XGBoost fold years must be exactly 2020, 2021, 2022")
    fold_counts: list[tuple[int, int]] = []
    for raw_fold in raw_folds:
        fold = _exact_object_fields(
            raw_fold,
            {"target_year", "candidate_id", "best_iteration_plus_one"},
            "fold result",
        )
        year = fold["target_year"]
        if type(year) is not int:
            raise ValueError("XGBoost fold years must be exactly 2020, 2021, 2022")
        if fold["candidate_id"] != winner:
            raise ValueError("every XGBoost fold must identify the winning candidate")
        count = _strict_iteration_count(fold["best_iteration_plus_one"])
        fold_counts.append((year, count))
    fold_counts.sort(key=lambda value: value[0])
    if tuple(year for year, _ in fold_counts) != _XGBOOST_SELECTION_YEARS:
        raise ValueError("XGBoost fold years must be exactly 2020, 2021, 2022")

    fixed_count = _strict_iteration_count(root["fixed_iteration_count"])
    recomputed_median = median_iteration_count(
        [count for _, count in fold_counts]
    )
    if fixed_count != recomputed_median:
        raise ValueError(
            "XGBoost fixed iteration count does not equal the recomputed median"
        )
    config_sha256 = _validated_sha256(
        root["config_sha256"], "selection config SHA-256"
    )
    source_sha256 = _validated_sha256(
        root["source_tree_sha256"], "selection source-tree SHA-256"
    )
    if config_sha256 != expected_config:
        raise ValueError("XGBoost selection config SHA-256 mismatch")
    if source_sha256 != expected_source:
        raise ValueError("XGBoost selection source-tree SHA-256 mismatch")
    return XGBoostFixedCountSelection(
        candidate_id=winner,
        fixed_iteration_count=fixed_count,
        fold_counts=tuple(fold_counts),
        selection_artifact_sha256=artifact_sha256,
        config_sha256=config_sha256,
        source_tree_sha256=source_sha256,
        final_iteration_rule=_XGBOOST_ITERATION_RULE,
    )


def _calibration_identity(
    target_years: object,
    row_ids: object,
    *,
    expected_target_year: int = _FINAL_CALIBRATION_TARGET_YEAR,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Validate partition identity before touching any outcome/prediction value."""

    if (
        isinstance(expected_target_year, (bool, np.bool_))
        or not isinstance(expected_target_year, (int, np.integer))
        or int(expected_target_year) >= _SEALED_TARGET_YEAR
    ):
        raise ValueError("expected_target_year must be an integer before 2024")
    expected_year = int(expected_target_year)
    raw_years = np.asarray(target_years, dtype=object)
    if raw_years.ndim != 1:
        raise ValueError("target_years must be one-dimensional finite integers")
    if raw_years.size == 0:
        raise ValueError("target_years and row_ids must be non-empty")
    if any(isinstance(value, (bool, np.bool_)) for value in raw_years):
        raise ValueError("target_years must be finite integers")
    try:
        numeric_years = raw_years.astype(np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("target_years must be finite integers") from error
    if not np.isfinite(numeric_years).all() or not np.equal(
        numeric_years, np.floor(numeric_years)
    ).all():
        raise ValueError("target_years must be finite integers")
    years = numeric_years.astype(np.int64)
    if np.any(years >= _SEALED_TARGET_YEAR):
        raise ValueError("calibration fitting rejects target_year 2024 or later")
    if np.any(years != expected_year):
        raise ValueError(
            f"calibration fitting requires exact expected target year {expected_year}"
        )
    ids = _validated_row_ids(row_ids, len(years))
    return years, tuple(ids.tolist())


def _year_identity(years: np.ndarray) -> tuple[int, ...]:
    return tuple(int(value) for value in np.unique(years))


def fit_interval_scale(
    actual_log_ratio: object,
    location_log_ratio: object,
    scale_log_ratio: object,
    *,
    target_years: object,
    row_ids: object,
    expected_target_year: int = _FINAL_CALIBRATION_TARGET_YEAR,
    alpha: float = 0.10,
) -> IntervalScaleCalibration:
    """Fit the finite-sample conformal rescaling of a nominal normal interval."""

    years, _ = _calibration_identity(
        target_years,
        row_ids,
        expected_target_year=expected_target_year,
    )
    actual = _float_vector(actual_log_ratio, "actual log ratios")
    location = _float_vector(location_log_ratio, "location log ratios")
    scale = _float_vector(scale_log_ratio, "log-ratio scales")
    _same_shape(actual, location, scale, years)
    if np.any(scale <= 0.0):
        raise ValueError("log-ratio scales must be strictly positive")
    alpha_value = _open_unit_interval(alpha, "alpha")
    standardised = np.abs(actual - location) / scale
    n = len(standardised)
    rank = min(n, math.ceil((n + 1) * (1.0 - alpha_value)))
    quantile = float(np.sort(standardised, kind="stable")[rank - 1])
    nominal = float(norm.ppf(1.0 - alpha_value / 2.0))
    if not np.isfinite(nominal) or nominal <= 0.0:
        raise ValueError("alpha does not define a positive nominal normal quantile")
    return IntervalScaleCalibration(
        scale_factor=quantile / nominal,
        standardised_residual_quantile=quantile,
        nominal_normal_quantile=nominal,
        rank=rank,
        n=n,
        alpha=alpha_value,
        calibration_target_years=_year_identity(years),
    )


def fit_sigmoid_calibrator(
    targets: object,
    raw_probabilities: object,
    *,
    target_years: object,
    row_ids: object,
    expected_target_year: int = _FINAL_CALIBRATION_TARGET_YEAR,
) -> SigmoidCalibrator:
    """Fit fixed LogisticRegression on clipped one-dimensional raw log-odds."""

    years, _ = _calibration_identity(
        target_years,
        row_ids,
        expected_target_year=expected_target_year,
    )
    target_values = _binary_vector(targets, "calibration targets")
    probabilities = _probability_vector(raw_probabilities, "raw probabilities")
    _same_shape(target_values, probabilities, years)
    if len(np.unique(target_values)) != 2:
        raise ValueError("sigmoid calibration requires both classes")
    clipped = np.clip(
        probabilities,
        _LOGIT_CLIP_EPSILON,
        1.0 - _LOGIT_CLIP_EPSILON,
    )
    design = (np.log(clipped) - np.log1p(-clipped)).reshape(-1, 1)
    estimator = LogisticRegression(**_SIGMOID_LOGISTIC_SETTINGS)
    estimator.fit(design, target_values.astype(np.int64))
    if not np.array_equal(estimator.classes_, np.array([0, 1])):
        raise RuntimeError("sigmoid estimator class identity is invalid")
    coefficient = np.asarray(estimator.coef_, dtype=np.float64)
    intercept = np.asarray(estimator.intercept_, dtype=np.float64)
    if coefficient.shape != (1, 1) or intercept.shape != (1,):
        raise RuntimeError("sigmoid estimator is not one-dimensional")
    return SigmoidCalibrator(
        coefficient=float(coefficient[0, 0]),
        intercept=float(intercept[0]),
        clip_epsilon=_LOGIT_CLIP_EPSILON,
        training_rows=len(target_values),
        calibration_target_years=_year_identity(years),
    )


def select_f1_threshold(
    targets: object,
    probabilities: object,
    *,
    target_years: object,
    row_ids: object,
    expected_target_year: int = _FINAL_CALIBRATION_TARGET_YEAR,
) -> F1ThresholdSelection:
    """Select maximum F1, resolving exact ties toward probability 0.5."""

    years, _ = _calibration_identity(
        target_years,
        row_ids,
        expected_target_year=expected_target_year,
    )
    target_values = _binary_vector(targets, "threshold targets")
    probability_values = _probability_vector(
        probabilities, "threshold probabilities"
    )
    _same_shape(target_values, probability_values, years)
    candidates = np.unique(np.append(probability_values, np.float64(0.5)))
    scores = np.asarray(
        [_f1(target_values, probability_values, float(value)) for value in candidates],
        dtype=np.float64,
    )
    maximum = float(np.max(scores))
    tied = candidates[np.isclose(scores, maximum, rtol=0.0, atol=1.0e-15)]
    selected = min((float(value) for value in tied), key=lambda value: (abs(value - 0.5), value))
    return F1ThresholdSelection(
        threshold=selected,
        f1=maximum,
        tie_count=len(tied),
        candidate_count=len(candidates),
        calibration_target_years=_year_identity(years),
    )
