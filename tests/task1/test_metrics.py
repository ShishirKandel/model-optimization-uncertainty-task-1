from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.task1.metrics import (
    classification_metrics,
    cluster_bootstrap_difference,
    interval_score,
    regression_metrics,
    reliability_table,
)


def test_regression_metrics_transform_log_ratios_and_both_interval_endpoints() -> None:
    result = regression_metrics(
        np.log1p(np.array([0.0, 3.0])),
        np.log1p(np.array([1.0, 1.0])),
        lower_log_ratio=np.log1p(np.array([-0.5, 0.0])),
        upper_log_ratio=np.log1p(np.array([0.5, 2.0])),
        alpha=0.10,
    )

    assert result == pytest.approx(
        {
            "proportional_mae": 1.5,
            "proportional_rmse": math.sqrt(2.5),
            "interval_alpha": 0.10,
            "interval_coverage": 0.5,
            "mean_interval_width": 1.5,
            "mean_interval_score": 11.5,
        }
    )


def test_regression_metrics_without_intervals_returns_only_point_metrics() -> None:
    result = regression_metrics(np.array([0.0, 0.0]), np.array([0.0, math.log(2.0)]))

    assert result == pytest.approx(
        {"proportional_mae": 0.5, "proportional_rmse": math.sqrt(0.5)}
    )


def test_regression_metrics_requires_both_interval_endpoints() -> None:
    with pytest.raises(ValueError, match="both lower_log_ratio and upper_log_ratio"):
        regression_metrics(
            np.array([0.0]),
            np.array([0.0]),
            lower_log_ratio=np.array([-1.0]),
        )


def test_interval_score_penalises_misses_with_float64_output() -> None:
    inside = interval_score(
        np.array([0.0]), np.array([-1.0]), np.array([1.0]), alpha=0.10
    )
    outside = interval_score(
        np.array([2.0]), np.array([-1.0]), np.array([1.0]), alpha=0.10
    )

    assert inside.dtype == np.float64
    assert inside.tolist() == pytest.approx([2.0])
    assert outside.tolist() == pytest.approx([22.0])
    assert outside[0] > inside[0]


@pytest.mark.parametrize(
    ("actual", "lower", "upper", "alpha", "message"),
    [
        ([], [], [], 0.10, "non-empty"),
        ([0.0, 1.0], [0.0], [1.0], 0.10, "same shape"),
        ([[0.0]], [[-1.0]], [[1.0]], 0.10, "one-dimensional"),
        ([np.nan], [-1.0], [1.0], 0.10, "finite"),
        ([0.0], [1.0], [-1.0], 0.10, "lower endpoint"),
        ([0.0], [-1.0], [1.0], 0.0, "alpha"),
        ([0.0], [-1.0], [1.0], 1.0, "alpha"),
    ],
)
def test_interval_score_rejects_invalid_shape_values_and_alpha(
    actual: object, lower: object, upper: object, alpha: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        interval_score(actual, lower, upper, alpha=alpha)


def test_classification_metrics_match_hand_calculated_values() -> None:
    result = classification_metrics(
        np.array([0.0, 1.0, 1.0, 0.0]),
        np.array([0.1, 0.8, 0.4, 0.3]),
        development_threshold=0.4,
    )

    assert result == pytest.approx(
        {
            "brier": 0.125,
            "log_loss": -(math.log(0.9) + math.log(0.8) + math.log(0.4) + math.log(0.7)) / 4.0,
            "f1_at_0_5": 2.0 / 3.0,
            "f1_at_development_threshold": 1.0,
            "development_threshold": 0.4,
            "pr_auc": 1.0,
        }
    )


@pytest.mark.parametrize(
    ("targets", "probability", "threshold", "expected"),
    [
        (
            np.zeros(4),
            0.25,
            0.20,
            {
                "brier": 0.0625,
                "log_loss": -math.log(0.75),
                "f1_at_0_5": 0.0,
                "f1_at_development_threshold": 0.0,
                "development_threshold": 0.20,
                "pr_auc": 0.0,
            },
        ),
        (
            np.ones(4),
            0.25,
            0.20,
            {
                "brier": 0.5625,
                "log_loss": -math.log(0.25),
                "f1_at_0_5": 0.0,
                "f1_at_development_threshold": 1.0,
                "development_threshold": 0.20,
                "pr_auc": 1.0,
            },
        ),
    ],
)
def test_classification_metrics_define_constant_probability_single_class_edges(
    targets: np.ndarray,
    probability: float,
    threshold: float,
    expected: dict[str, float],
) -> None:
    result = classification_metrics(
        targets,
        np.full(len(targets), probability),
        development_threshold=threshold,
    )

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("targets", "probabilities", "threshold", "message"),
    [
        ([], [], 0.5, "non-empty"),
        ([0.0, 1.0], [0.5], 0.5, "same shape"),
        ([[0.0, 1.0]], [[0.5, 0.5]], 0.5, "one-dimensional"),
        ([0.0, 2.0], [0.2, 0.8], 0.5, "binary"),
        ([0.0, 1.0], [0.2, np.inf], 0.5, "finite"),
        ([0.0, 1.0], [-0.1, 0.8], 0.5, r"\[0, 1\]"),
        ([0.0, 1.0], [0.2, 0.8], np.nan, "threshold"),
    ],
)
def test_classification_metrics_reject_invalid_inputs(
    targets: object, probabilities: object, threshold: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        classification_metrics(
            targets, probabilities, development_threshold=threshold
        )


def test_reliability_table_is_ten_bin_equal_frequency_and_row_order_invariant() -> None:
    row_ids = np.array([f"lake-row-{index:02d}" for index in range(23)])
    probabilities = np.array(
        [0.10] * 5 + [0.25] * 4 + [0.50] * 6 + [0.80] * 5 + [0.95] * 3
    )
    targets = np.array(([0.0, 1.0, 0.0] * 8)[:23])
    permutation = np.array(
        [12, 4, 22, 0, 19, 7, 3, 17, 9, 1, 15, 21, 5, 11, 2, 20, 8, 13, 6, 18, 10, 14, 16]
    )

    first = reliability_table(targets, probabilities, row_ids=row_ids)
    shuffled = reliability_table(
        targets[permutation],
        probabilities[permutation],
        row_ids=row_ids[permutation],
    )

    pd.testing.assert_frame_equal(first, shuffled)
    assert first.columns.tolist() == [
        "bin",
        "count",
        "mean_probability",
        "observed_frequency",
        "probability_min",
        "probability_max",
        "absolute_gap",
    ]
    assert first["bin"].tolist() == list(range(1, 11))
    assert first["count"].tolist() == [3, 3, 3, 2, 2, 2, 2, 2, 2, 2]
    assert first["count"].sum() == 23
    assert all(first[column].dtype == np.float64 for column in first.columns[2:])


def test_reliability_constant_probabilities_use_row_ids_to_break_ties() -> None:
    row_ids = np.array([f"r{index:02d}" for index in reversed(range(20))])
    table = reliability_table(
        np.array([index % 2 for index in reversed(range(20))], dtype=float),
        np.full(20, 0.3),
        row_ids=row_ids,
    )

    assert table["count"].tolist() == [2] * 10
    assert table["mean_probability"].tolist() == pytest.approx([0.3] * 10)
    assert table["observed_frequency"].tolist() == pytest.approx([0.5] * 10)


@pytest.mark.parametrize(
    ("targets", "probabilities", "row_ids", "bins", "message"),
    [
        ([], [], [], 10, "non-empty"),
        ([0.0, 1.0], [0.2, 0.8], ["a", "b"], 3, "at least as many rows"),
        ([0.0, 1.0], [0.2, 0.8], ["same", "same"], 2, "unique"),
        ([0.0, 1.0], [0.2, 0.8], ["a", pd.NA], 2, "non-missing"),
        ([0.0, 1.0], [0.2, 0.8], ["a"], 2, "same shape"),
        ([0.0, 1.0], [0.2, 0.8], ["a", "b"], True, "bins"),
    ],
)
def test_reliability_table_rejects_ambiguous_or_invalid_rows(
    targets: object,
    probabilities: object,
    row_ids: object,
    bins: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        reliability_table(targets, probabilities, row_ids=row_ids, bins=bins)


def _paired_two_lakes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": ["a-1", "a-2", "b-1"],
            "GLO_ID": ["A", "A", "B"],
            "value_a": [1.0, 3.0, 10.0],
            "value_b": [0.0, 0.0, 0.0],
        }
    )


def test_cluster_bootstrap_uses_explicit_pcg64_and_resamples_whole_lake_blocks() -> None:
    result = cluster_bootstrap_difference(
        _paired_two_lakes(), "GLO_ID", 100, seed=7085
    )

    mixed_whole_lake_mean = 14.0 / 3.0
    assert result["estimate"] == pytest.approx(mixed_whole_lake_mean)
    assert result["replicates"] == 100
    assert result["seed"] == 7085
    assert result["n_clusters"] == 2
    assert result["n_rows"] == 3
    assert result["difference"] == "value_a - value_b"
    assert result["resampling_unit"] == "GLO_ID"
    assert result["replicate_differences"][:8] == pytest.approx(
        [2.0, 2.0, 2.0, mixed_whole_lake_mean, mixed_whole_lake_mean, 10.0, mixed_whole_lake_mean, mixed_whole_lake_mean]
    )
    assert set(np.round(result["replicate_differences"], 12)) == {
        2.0,
        round(mixed_whole_lake_mean, 12),
        10.0,
    }
    assert result["ci_lower"] <= result["estimate"] <= result["ci_upper"]


def test_cluster_bootstrap_is_invariant_to_input_row_order() -> None:
    frame = _paired_two_lakes()
    first = cluster_bootstrap_difference(frame, "GLO_ID", 25, seed=7085)
    second = cluster_bootstrap_difference(
        frame.iloc[[2, 0, 1]].reset_index(drop=True),
        "GLO_ID",
        25,
        seed=7085,
    )

    assert first == second


def test_cluster_bootstrap_canonicalises_rows_before_cancellation_reductions() -> None:
    frame = pd.DataFrame(
        {
            "row_id": ["a-1", "a-2", "a-3", "b-1"],
            "GLO_ID": ["A", "A", "A", "B"],
            "value_a": [1.0e16, 1.0, -1.0e16, 0.0],
            "value_b": [0.0, 0.0, 0.0, 0.0],
        }
    )
    reordered = frame.iloc[[0, 2, 1, 3]].reset_index(drop=True)

    first = cluster_bootstrap_difference(frame, "GLO_ID", 25, seed=7085)
    second = cluster_bootstrap_difference(reordered, "GLO_ID", 25, seed=7085)

    first_summary = np.asarray(
        [first["estimate"], first["ci_lower"], first["ci_upper"]],
        dtype=np.float64,
    )
    second_summary = np.asarray(
        [second["estimate"], second["ci_lower"], second["ci_upper"]],
        dtype=np.float64,
    )
    assert first_summary.tobytes() == second_summary.tobytes()
    assert np.asarray(first["replicate_differences"], dtype=np.float64).tobytes() == (
        np.asarray(second["replicate_differences"], dtype=np.float64).tobytes()
    )


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda frame: frame.iloc[0:0], "non-empty"),
        (lambda frame: frame.assign(row_id=["same", "same", "b-1"]), "unique"),
        (lambda frame: frame.assign(GLO_ID=["A", "A", "A"]), "at least two clusters"),
        (lambda frame: frame.assign(GLO_ID=["A", None, "B"]), "non-missing"),
        (lambda frame: frame.assign(value_a=[1.0, np.nan, 10.0]), "finite"),
    ],
)
def test_cluster_bootstrap_rejects_invalid_or_unpaired_rows(
    mutator: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        cluster_bootstrap_difference(
            mutator(_paired_two_lakes()), "GLO_ID", 10, seed=7085
        )


@pytest.mark.parametrize(
    ("replicates", "seed", "confidence", "message"),
    [
        (1, 7085, 0.95, "replicates"),
        (True, 7085, 0.95, "replicates"),
        (10, -1, 0.95, "seed"),
        (10, True, 0.95, "seed"),
        (10, 7085, 1.0, "confidence"),
    ],
)
def test_cluster_bootstrap_rejects_invalid_sampling_controls(
    replicates: int, seed: int, confidence: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        cluster_bootstrap_difference(
            _paired_two_lakes(),
            "GLO_ID",
            replicates,
            seed=seed,
            confidence=confidence,
        )


def test_classification_metrics_accepts_closed_unit_threshold_endpoints() -> None:
    targets = np.array([0.0, 1.0])
    probabilities = np.array([0.2, 0.8])

    at_zero = classification_metrics(
        targets, probabilities, development_threshold=0.0
    )
    at_one = classification_metrics(
        targets, probabilities, development_threshold=1.0
    )

    assert at_zero["f1_at_development_threshold"] == pytest.approx(2.0 / 3.0)
    assert at_one["f1_at_development_threshold"] == pytest.approx(0.0)
