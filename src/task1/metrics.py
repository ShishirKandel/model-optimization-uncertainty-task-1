"""Pure, deterministic metrics and paired whole-lake uncertainty."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score


def _float_vector(value: object, label: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric") from error
    if array.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{label} must be non-empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite")
    return array


def _same_shape(*arrays: np.ndarray) -> None:
    if any(array.shape != arrays[0].shape for array in arrays[1:]):
        raise ValueError("metric inputs must have the same shape")


def _probability_vector(value: object, label: str) -> np.ndarray:
    probabilities = _float_vector(value, label)
    if not np.all((0.0 <= probabilities) & (probabilities <= 1.0)):
        raise ValueError(f"{label} must lie in [0, 1]")
    return probabilities


def _binary_vector(value: object, label: str) -> np.ndarray:
    targets = _float_vector(value, label)
    if not set(np.unique(targets)).issubset({0.0, 1.0}):
        raise ValueError(f"{label} must be binary")
    return targets


def _open_unit_interval(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must lie strictly between zero and one")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must lie strictly between zero and one") from error
    if not np.isfinite(number) or not 0.0 < number < 1.0:
        raise ValueError(f"{label} must lie strictly between zero and one")
    return number


def _closed_unit_interval(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must lie in [0, 1]")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must lie in [0, 1]") from error
    if not np.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{label} must lie in [0, 1]")
    return number


def interval_score(
    actual: object, lower: object, upper: object, *, alpha: float = 0.10
) -> np.ndarray:
    """Return the proper central prediction-interval score row by row."""

    actual_values = _float_vector(actual, "actual values")
    lower_values = _float_vector(lower, "lower endpoints")
    upper_values = _float_vector(upper, "upper endpoints")
    _same_shape(actual_values, lower_values, upper_values)
    alpha_value = _open_unit_interval(alpha, "alpha")
    if np.any(lower_values > upper_values):
        raise ValueError("lower endpoint cannot exceed upper endpoint")
    scores = upper_values - lower_values
    scores = scores + (2.0 / alpha_value) * np.where(
        actual_values < lower_values, lower_values - actual_values, 0.0
    )
    scores = scores + (2.0 / alpha_value) * np.where(
        actual_values > upper_values, actual_values - upper_values, 0.0
    )
    return np.asarray(scores, dtype=np.float64)


def _expm1_finite(values: np.ndarray, label: str) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        transformed = np.expm1(values).astype(np.float64, copy=False)
    if not np.isfinite(transformed).all():
        raise ValueError(f"{label} is non-finite after expm1 transformation")
    return transformed


def regression_metrics(
    actual_log_ratio: object,
    predicted_log_ratio: object,
    *,
    lower_log_ratio: object | None = None,
    upper_log_ratio: object | None = None,
    alpha: float = 0.10,
) -> dict[str, float]:
    """Score log-ratio predictions on proportional-change scale."""

    actual_log = _float_vector(actual_log_ratio, "actual log ratios")
    predicted_log = _float_vector(predicted_log_ratio, "predicted log ratios")
    _same_shape(actual_log, predicted_log)
    actual = _expm1_finite(actual_log, "actual proportional change")
    predicted = _expm1_finite(predicted_log, "predicted proportional change")
    error = predicted - actual
    result = {
        "proportional_mae": float(np.mean(np.abs(error))),
        "proportional_rmse": float(np.sqrt(np.mean(np.square(error)))),
    }
    if (lower_log_ratio is None) != (upper_log_ratio is None):
        raise ValueError(
            "both lower_log_ratio and upper_log_ratio must be supplied together"
        )
    if lower_log_ratio is None:
        return result
    lower_log = _float_vector(lower_log_ratio, "lower log-ratio endpoints")
    upper_log = _float_vector(upper_log_ratio, "upper log-ratio endpoints")
    _same_shape(actual_log, lower_log, upper_log)
    alpha_value = _open_unit_interval(alpha, "alpha")
    lower = _expm1_finite(lower_log, "lower proportional endpoint")
    upper = _expm1_finite(upper_log, "upper proportional endpoint")
    scores = interval_score(actual, lower, upper, alpha=alpha_value)
    result.update(
        {
            "interval_alpha": alpha_value,
            "interval_coverage": float(np.mean((lower <= actual) & (actual <= upper))),
            "mean_interval_width": float(np.mean(upper - lower)),
            "mean_interval_score": float(np.mean(scores)),
        }
    )
    return result


def _f1(targets: np.ndarray, probabilities: np.ndarray, threshold: float) -> float:
    return float(
        f1_score(
            targets.astype(np.int64),
            (probabilities >= threshold).astype(np.int64),
            zero_division=0,
        )
    )


def classification_metrics(
    targets: object,
    probabilities: object,
    *,
    development_threshold: float,
) -> dict[str, float]:
    """Return fixed probability and decision metrics with explicit edges."""

    target_values = _binary_vector(targets, "classification targets")
    probability_values = _probability_vector(
        probabilities, "classification probabilities"
    )
    _same_shape(target_values, probability_values)
    threshold = _closed_unit_interval(
        development_threshold, "development threshold"
    )
    clipped = np.clip(
        probability_values,
        np.finfo(np.float64).eps,
        1.0 - np.finfo(np.float64).eps,
    )
    log_loss = -np.mean(
        target_values * np.log(clipped)
        + (1.0 - target_values) * np.log1p(-clipped)
    )
    unique_targets = np.unique(target_values)
    if np.array_equal(unique_targets, np.array([0.0])):
        pr_auc = 0.0
    elif np.array_equal(unique_targets, np.array([1.0])):
        pr_auc = 1.0
    else:
        pr_auc = float(average_precision_score(target_values, probability_values))
    return {
        "brier": float(np.mean(np.square(probability_values - target_values))),
        "log_loss": float(log_loss),
        "f1_at_0_5": _f1(target_values, probability_values, 0.5),
        "f1_at_development_threshold": _f1(
            target_values, probability_values, threshold
        ),
        "development_threshold": threshold,
        "pr_auc": pr_auc,
    }


def _validated_row_ids(value: object, expected_length: int) -> np.ndarray:
    row_ids = np.asarray(value, dtype=object)
    if row_ids.ndim != 1:
        raise ValueError("row_ids must be one-dimensional")
    if len(row_ids) != expected_length:
        raise ValueError("row_ids must have the same shape as metric inputs")
    if any(bool(pd.isna(item)) for item in row_ids):
        raise ValueError("row_ids must be non-missing")
    if any(not isinstance(item, str) for item in row_ids):
        raise ValueError("row_ids must contain strings")
    text = np.asarray(row_ids, dtype=object)
    if any(not item.strip() or item != item.strip() for item in text):
        raise ValueError("row_ids must be canonical non-blank text")
    if len(set(text.tolist())) != len(text):
        raise ValueError("row_ids must be unique")
    return text


def reliability_table(
    targets: object,
    probabilities: object,
    *,
    row_ids: object,
    bins: int = 10,
) -> pd.DataFrame:
    """Build deterministic equal-frequency reliability bins."""

    target_values = _binary_vector(targets, "classification targets")
    probability_values = _probability_vector(
        probabilities, "classification probabilities"
    )
    _same_shape(target_values, probability_values)
    ids = _validated_row_ids(row_ids, len(target_values))
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    if len(target_values) < bins:
        raise ValueError("reliability table requires at least as many rows as bins")
    order = np.lexsort((ids, probability_values))
    records: list[dict[str, Any]] = []
    for bin_index, indices in enumerate(np.array_split(order, bins), start=1):
        bin_probabilities = probability_values[indices]
        bin_targets = target_values[indices]
        mean_probability = float(np.mean(bin_probabilities))
        observed_frequency = float(np.mean(bin_targets))
        records.append(
            {
                "bin": bin_index,
                "count": len(indices),
                "mean_probability": mean_probability,
                "observed_frequency": observed_frequency,
                "probability_min": float(np.min(bin_probabilities)),
                "probability_max": float(np.max(bin_probabilities)),
                "absolute_gap": abs(mean_probability - observed_frequency),
            }
        )
    return pd.DataFrame.from_records(records)


def _positive_integer(value: object, label: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be an integer of at least {minimum}")
    number = int(value)
    if number < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}")
    return number


def cluster_bootstrap_difference(
    frame: pd.DataFrame,
    cluster_column: str,
    replicates: int,
    *,
    seed: int,
    confidence: float = 0.95,
    value_a_column: str = "value_a",
    value_b_column: str = "value_b",
) -> dict[str, Any]:
    """Paired cluster bootstrap, resampling complete lake blocks only."""

    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("bootstrap frame must be non-empty")
    replicate_count = _positive_integer(replicates, "replicates", minimum=2)
    seed_value = _positive_integer(seed, "seed", minimum=0)
    confidence_value = _open_unit_interval(confidence, "confidence")
    required = {"row_id", cluster_column, value_a_column, value_b_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"bootstrap frame lacks required columns: {missing}")
    row_ids = _validated_row_ids(
        frame["row_id"].to_numpy(dtype=object), len(frame)
    )
    clusters = frame[cluster_column]
    if clusters.isna().any():
        raise ValueError(f"{cluster_column} values must be non-missing")
    cluster_text = clusters.map(str)
    if cluster_text.str.strip().eq("").any() or not cluster_text.eq(cluster_text.str.strip()).all():
        raise ValueError(f"{cluster_column} values must be canonical non-blank text")
    values_a = _float_vector(frame[value_a_column].to_numpy(), value_a_column)
    values_b = _float_vector(frame[value_b_column].to_numpy(), value_b_column)
    _same_shape(values_a, values_b)
    cluster_values = cluster_text.to_numpy(dtype=object)
    canonical_order = np.lexsort((row_ids, cluster_values))
    canonical_clusters = cluster_values[canonical_order]
    differences = values_a[canonical_order] - values_b[canonical_order]
    labels = sorted(np.unique(canonical_clusters).tolist())
    if len(labels) < 2:
        raise ValueError("cluster bootstrap requires at least two clusters")
    blocks = [
        differences[canonical_clusters == label].astype(np.float64, copy=True)
        for label in labels
    ]
    generator = np.random.Generator(np.random.PCG64(seed_value))
    draws = generator.integers(
        0, len(blocks), size=(replicate_count, len(blocks))
    )
    replicate_values = np.empty(replicate_count, dtype=np.float64)
    for index, sampled_blocks in enumerate(draws):
        replicate_values[index] = float(
            np.mean(np.concatenate([blocks[item] for item in sampled_blocks]))
        )
    tail = (1.0 - confidence_value) / 2.0
    lower, upper = np.quantile(
        replicate_values, [tail, 1.0 - tail], method="linear"
    )
    return {
        "estimate": float(np.mean(differences)),
        "replicates": replicate_count,
        "seed": seed_value,
        "confidence": confidence_value,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "n_clusters": len(labels),
        "n_rows": len(frame),
        "difference": f"{value_a_column} - {value_b_column}",
        "resampling_unit": cluster_column,
        "replicate_differences": replicate_values.tolist(),
    }
