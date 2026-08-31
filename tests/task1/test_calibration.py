from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import src.task1.calibration as calibration_module
from src.task1.calibration import (
    fit_interval_scale,
    fit_sigmoid_calibrator,
    select_f1_threshold,
)
from src.task1.metrics import classification_metrics


def _identity(n: int, year: int = 2023) -> dict[str, object]:
    return {
        "target_years": np.full(n, year),
        "row_ids": np.array([f"cal-{index}" for index in range(n)]),
    }


def test_interval_scale_uses_capped_finite_sample_conformal_rank() -> None:
    residuals = np.array([0.0, 1.0, 2.0, 3.0])
    scale = np.full(4, 2.0)

    fitted = fit_interval_scale(
        residuals * scale,
        np.zeros(4),
        scale,
        alpha=0.10,
        **_identity(4),
    )

    nominal_z = norm.ppf(0.95)
    assert fitted.n == 4
    assert fitted.rank == 4
    assert fitted.alpha == pytest.approx(0.10)
    assert fitted.standardised_residual_quantile == pytest.approx(3.0)
    assert fitted.nominal_normal_quantile == pytest.approx(nominal_z)
    assert fitted.scale_factor == pytest.approx(3.0 / nominal_z)


def test_interval_scale_n_two_uses_whole_upper_order_statistic() -> None:
    fitted = fit_interval_scale(
        np.array([0.25, 4.0]),
        np.zeros(2),
        np.ones(2),
        alpha=0.10,
        **_identity(2),
    )

    assert fitted.rank == 2
    assert fitted.standardised_residual_quantile == pytest.approx(4.0)


def test_underdispersed_interval_simulation_widens_and_improves_coverage() -> None:
    actual = np.linspace(-3.0, 3.0, 101)
    location = np.zeros_like(actual)
    raw_scale = np.full_like(actual, 0.5)
    fitted = fit_interval_scale(
        actual,
        location,
        raw_scale,
        alpha=0.10,
        **_identity(len(actual)),
    )
    nominal_half_width = norm.ppf(0.95) * raw_scale
    calibrated_half_width = nominal_half_width * fitted.scale_factor
    raw_coverage = np.mean(np.abs(actual - location) <= nominal_half_width)
    calibrated_coverage = np.mean(
        np.abs(actual - location) <= calibrated_half_width
    )

    assert fitted.scale_factor > 1.0
    assert np.all(calibrated_half_width > nominal_half_width)
    assert calibrated_coverage > raw_coverage
    assert calibrated_coverage >= 0.90


@pytest.mark.parametrize(
    ("actual", "location", "scale", "message"),
    [
        ([], [], [], "non-empty"),
        ([0.0, 1.0], [0.0], [1.0, 1.0], "same shape"),
        ([[0.0]], [[0.0]], [[1.0]], "one-dimensional"),
        ([0.0], [np.inf], [1.0], "finite"),
        ([0.0], [0.0], [0.0], "strictly positive"),
        ([0.0], [0.0], [-1.0], "strictly positive"),
    ],
)
def test_interval_scale_rejects_invalid_vectors_and_zero_scale(
    actual: object, location: object, scale: object, message: str
) -> None:
    n = len(actual)
    with pytest.raises(ValueError, match=message):
        fit_interval_scale(
            actual,
            location,
            scale,
            alpha=0.10,
            **_identity(n),
        )


def test_sigmoid_calibration_fits_only_clipped_raw_log_odds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[dict[str, object], np.ndarray]] = []
    real_logistic = calibration_module.LogisticRegression

    def recording_logistic(**kwargs):
        estimator = real_logistic(**kwargs)
        real_fit = estimator.fit

        def fit(X, y):
            captured.append((kwargs.copy(), np.asarray(X).copy()))
            return real_fit(X, y)

        estimator.fit = fit
        return estimator

    monkeypatch.setattr(calibration_module, "LogisticRegression", recording_logistic)
    probabilities = np.array([0.0, 0.2, 0.8, 1.0])
    fitted = fit_sigmoid_calibrator(
        np.array([0.0, 0.0, 1.0, 1.0]),
        probabilities,
        **_identity(4),
    )

    epsilon = fitted.clip_epsilon
    expected_design = np.log(
        np.clip(probabilities, epsilon, 1.0 - epsilon)
        / (1.0 - np.clip(probabilities, epsilon, 1.0 - epsilon))
    ).reshape(-1, 1)
    assert len(captured) == 1
    assert captured[0][1].shape == (4, 1)
    assert captured[0][1] == pytest.approx(expected_design)
    assert captured[0][0] == {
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


def test_sigmoid_calibrator_handles_constant_raw_probability_and_copies_output() -> None:
    fitted = fit_sigmoid_calibrator(
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.full(4, 0.25),
        **_identity(4),
    )

    calibrated = fitted.predict(np.array([0.0, 0.25, 1.0]))

    assert calibrated.dtype == np.float64
    assert calibrated.shape == (3,)
    assert np.isfinite(calibrated).all()
    assert np.all((0.0 <= calibrated) & (calibrated <= 1.0))
    assert calibrated.flags.writeable is False
    assert calibrated.tolist() == pytest.approx([0.5, 0.5, 0.5])


def test_sigmoid_calibration_rejects_single_class_fold() -> None:
    with pytest.raises(ValueError, match="both classes"):
        fit_sigmoid_calibrator(
            np.zeros(3), np.full(3, 0.25), **_identity(3)
        )


@pytest.mark.parametrize(
    ("targets", "probabilities", "row_ids", "message"),
    [
        ([], [], [], "non-empty"),
        ([0.0, 1.0], [0.2], ["a", "b"], "same shape"),
        ([0.0, 2.0], [0.2, 0.8], ["a", "b"], "binary"),
        ([0.0, 1.0], [-0.1, 0.8], ["a", "b"], r"\[0, 1\]"),
        ([0.0, 1.0], [0.2, 0.8], ["same", "same"], "unique"),
    ],
)
def test_sigmoid_calibration_rejects_invalid_or_duplicate_rows(
    targets: object,
    probabilities: object,
    row_ids: object,
    message: str,
) -> None:
    n = len(row_ids)
    with pytest.raises(ValueError, match=message):
        fit_sigmoid_calibrator(
            targets,
            probabilities,
            target_years=np.full(n, 2023),
            row_ids=row_ids,
        )


def test_f1_threshold_ties_choose_candidate_closest_to_point_five() -> None:
    selection = select_f1_threshold(
        np.ones(2),
        np.array([0.7, 0.8]),
        **_identity(2),
    )

    assert selection.threshold == pytest.approx(0.5)
    assert selection.f1 == pytest.approx(1.0)
    assert selection.tie_count == 2


def test_f1_threshold_equally_distant_ties_choose_smaller_candidate() -> None:
    selection = select_f1_threshold(
        np.array([1.0, 0.0, 0.0, 1.0]),
        np.array([0.6, 0.5, 0.5, 0.4]),
        **_identity(4),
    )

    assert selection.threshold == pytest.approx(0.4)
    assert selection.f1 == pytest.approx(2.0 / 3.0)
    assert selection.tie_count == 2
    assert selection.candidate_count == 3


def test_f1_threshold_search_is_deterministic_under_row_reordering() -> None:
    targets = np.array([0.0, 1.0, 1.0, 0.0])
    probabilities = np.array([0.1, 0.8, 0.4, 0.3])
    identity = _identity(4)
    permutation = np.array([2, 0, 3, 1])

    first = select_f1_threshold(targets, probabilities, **identity)
    second = select_f1_threshold(
        targets[permutation],
        probabilities[permutation],
        target_years=np.asarray(identity["target_years"])[permutation],
        row_ids=np.asarray(identity["row_ids"])[permutation],
    )

    assert first == second
    assert first.threshold == pytest.approx(0.4)
    assert first.f1 == pytest.approx(1.0)


def test_selected_boundary_threshold_is_consumable_by_classification_metrics() -> None:
    targets = np.ones(2)
    probabilities = np.zeros(2)
    selection = select_f1_threshold(
        targets, probabilities, **_identity(2)
    )

    metrics = classification_metrics(
        targets,
        probabilities,
        development_threshold=selection.threshold,
    )

    assert selection.threshold == pytest.approx(0.0)
    assert metrics["f1_at_development_threshold"] == pytest.approx(1.0)


@pytest.mark.parametrize("function_name", ["interval", "sigmoid", "threshold"])
@pytest.mark.parametrize("sealed_year", [2024, 2025])
def test_every_calibrator_rejects_sealed_year_before_outcome_validation(
    function_name: str, sealed_year: int
) -> None:
    identity = {"target_years": [sealed_year], "row_ids": ["sealed-row"]}
    with pytest.raises(ValueError, match="2024 or later"):
        if function_name == "interval":
            fit_interval_scale(
                ["not-an-outcome"], [0.0], [1.0], alpha=0.10, **identity
            )
        elif function_name == "sigmoid":
            fit_sigmoid_calibrator(["not-a-class"], [0.5], **identity)
        else:
            select_f1_threshold(["not-a-class"], [0.5], **identity)


def _invoke_calibrator(
    function_name: str,
    *,
    target_years: object,
    row_ids: object,
    expected_target_year: int | None = None,
) -> object:
    expected_year = (
        {} if expected_target_year is None else {"expected_target_year": expected_target_year}
    )
    identity = {"target_years": target_years, "row_ids": row_ids, **expected_year}
    if function_name == "interval":
        return fit_interval_scale([0.0, 1.0], [0.0, 0.0], [1.0, 1.0], **identity)
    if function_name == "sigmoid":
        return fit_sigmoid_calibrator([0.0, 1.0], [0.2, 0.8], **identity)
    return select_f1_threshold([0.0, 1.0], [0.2, 0.8], **identity)


@pytest.mark.parametrize("function_name", ["interval", "sigmoid", "threshold"])
@pytest.mark.parametrize("target_years", [[2022, 2022], [2022, 2023]])
def test_final_calibrators_require_exact_frozen_2023_partition(
    function_name: str, target_years: list[int]
) -> None:
    with pytest.raises(ValueError, match="expected target year 2023"):
        _invoke_calibrator(
            function_name,
            target_years=target_years,
            row_ids=["first", "second"],
        )


@pytest.mark.parametrize("function_name", ["interval", "sigmoid", "threshold"])
def test_development_calibration_requires_explicit_expected_year_contract(
    function_name: str,
) -> None:
    fitted = _invoke_calibrator(
        function_name,
        target_years=[2022, 2022],
        row_ids=["first", "second"],
        expected_target_year=2022,
    )

    assert fitted.calibration_target_years == (2022,)


@pytest.mark.parametrize(
    ("target_years", "row_ids", "message"),
    [
        ([2023.5], ["a"], "finite integers"),
        ([np.nan], ["a"], "finite integers"),
        ([2023, 2023], ["same", "same"], "unique"),
        ([2023, 2023], ["a", pd.NA], "non-missing"),
        ([2023, 2023], ["a"], "same shape"),
    ],
)
def test_calibration_identity_rejects_ambiguous_years_or_rows(
    target_years: object, row_ids: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        select_f1_threshold(
            np.zeros(len(target_years)),
            np.full(len(target_years), 0.5),
            target_years=target_years,
            row_ids=row_ids,
        )


def test_interval_scale_rejects_invalid_alpha() -> None:
    with pytest.raises(ValueError, match="alpha"):
        fit_interval_scale(
            [0.0], [0.0], [1.0], alpha=1.0, **_identity(1)
        )


def _xgboost_selection_manifest() -> dict[str, object]:
    return {
        "schema_version": "task1-xgboost-fixed-count-selection-v1",
        "final_iteration_rule": "median_selection_fold_best_iteration_plus_one",
        "winning_candidate_id": "d2_lr003",
        "candidate_registry": [
            {"id": "d2_lr003", "max_depth": 2, "learning_rate": 0.03},
            {"id": "d2_lr008", "max_depth": 2, "learning_rate": 0.08},
            {"id": "d3_lr003", "max_depth": 3, "learning_rate": 0.03},
            {"id": "d3_lr008", "max_depth": 3, "learning_rate": 0.08},
        ],
        "fold_results": [
            {
                "target_year": 2020,
                "candidate_id": "d2_lr003",
                "best_iteration_plus_one": 31,
            },
            {
                "target_year": 2021,
                "candidate_id": "d2_lr003",
                "best_iteration_plus_one": 47,
            },
            {
                "target_year": 2022,
                "candidate_id": "d2_lr003",
                "best_iteration_plus_one": 39,
            },
        ],
        "fixed_iteration_count": 39,
        "config_sha256": "a" * 64,
        "source_tree_sha256": "b" * 64,
    }


def _write_selection(path: Path, value: dict[str, object]) -> str:
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bind_selection(path: Path, digest: str):
    return calibration_module.bind_xgboost_fixed_count(
        path,
        expected_artifact_sha256=digest,
        expected_config_sha256="a" * 64,
        expected_source_tree_sha256="b" * 64,
    )


def test_xgboost_fixed_count_binding_recomputes_exact_three_fold_median(
    tmp_path: Path,
) -> None:
    path = tmp_path / "selection.json"
    digest = _write_selection(path, _xgboost_selection_manifest())

    selection = _bind_selection(path, digest)

    assert selection.candidate_id == "d2_lr003"
    assert selection.fixed_iteration_count == 39
    assert selection.fold_counts == ((2020, 31), (2021, 47), (2022, 39))
    assert selection.selection_artifact_sha256 == digest
    assert selection.config_sha256 == "a" * 64
    assert selection.source_tree_sha256 == "b" * 64


def test_iteration_count_even_policy_is_lower_order_statistic() -> None:
    assert calibration_module.median_iteration_count([10, 20, 30, 40]) == 20


@pytest.mark.parametrize("field", ["schema_version", "fold_results"])
def test_xgboost_selection_binding_rejects_missing_root_field(
    tmp_path: Path, field: str
) -> None:
    value = _xgboost_selection_manifest()
    value.pop(field)
    path = tmp_path / "selection.json"
    digest = _write_selection(path, value)

    with pytest.raises(ValueError, match="root fields"):
        _bind_selection(path, digest)


def test_xgboost_selection_binding_rejects_unknown_root_field(tmp_path: Path) -> None:
    value = _xgboost_selection_manifest()
    value["unexpected"] = "not-covered"
    path = tmp_path / "selection.json"
    digest = _write_selection(path, value)

    with pytest.raises(ValueError, match="root fields"):
        _bind_selection(path, digest)


@pytest.mark.parametrize(
    ("section", "mutation"),
    [
        ("candidate_registry", "missing"),
        ("candidate_registry", "extra"),
        ("fold_results", "missing"),
        ("fold_results", "extra"),
    ],
)
def test_xgboost_selection_binding_rejects_nested_missing_or_extra_fields(
    tmp_path: Path, section: str, mutation: str
) -> None:
    value = _xgboost_selection_manifest()
    entry = value[section][0]
    if mutation == "missing":
        entry.pop(next(iter(entry)))
    else:
        entry["unexpected"] = 1
    path = tmp_path / "selection.json"
    digest = _write_selection(path, value)

    with pytest.raises(ValueError, match="fields"):
        _bind_selection(path, digest)


def test_xgboost_selection_binding_rejects_duplicate_or_wrong_fold_years(
    tmp_path: Path,
) -> None:
    value = _xgboost_selection_manifest()
    value["fold_results"][1]["target_year"] = 2020
    path = tmp_path / "selection.json"
    digest = _write_selection(path, value)

    with pytest.raises(ValueError, match="exactly 2020, 2021, 2022"):
        _bind_selection(path, digest)


@pytest.mark.parametrize("year", [True, 2019, 2023])
def test_xgboost_selection_binding_rejects_nonexact_fold_year_identity(
    tmp_path: Path, year: object
) -> None:
    value = _xgboost_selection_manifest()
    value["fold_results"][0]["target_year"] = year
    path = tmp_path / "selection.json"
    digest = _write_selection(path, value)

    with pytest.raises(ValueError, match="exactly 2020, 2021, 2022"):
        _bind_selection(path, digest)


def test_xgboost_selection_binding_rejects_duplicate_candidate_registry_id(
    tmp_path: Path,
) -> None:
    value = _xgboost_selection_manifest()
    value["candidate_registry"][3]["id"] = "d2_lr003"
    path = tmp_path / "selection.json"
    digest = _write_selection(path, value)

    with pytest.raises(ValueError, match="candidate registry"):
        _bind_selection(path, digest)


@pytest.mark.parametrize(
    ("field", "value"),
    [("max_depth", True), ("max_depth", 4), ("learning_rate", float("nan"))],
)
def test_xgboost_selection_binding_rejects_changed_candidate_identity(
    tmp_path: Path, field: str, value: object
) -> None:
    manifest = _xgboost_selection_manifest()
    manifest["candidate_registry"][0][field] = value
    path = tmp_path / "selection.json"
    digest = _write_selection(path, manifest)

    with pytest.raises(ValueError, match="candidate registry"):
        _bind_selection(path, digest)


def test_xgboost_selection_binding_rejects_candidate_typo_or_fold_mismatch(
    tmp_path: Path,
) -> None:
    value = _xgboost_selection_manifest()
    value["fold_results"][2]["candidate_id"] = "d2_lr030"
    path = tmp_path / "selection.json"
    digest = _write_selection(path, value)

    with pytest.raises(ValueError, match="winning candidate"):
        _bind_selection(path, digest)


@pytest.mark.parametrize("count", [False, float("nan"), 0, 1501])
def test_xgboost_selection_binding_rejects_invalid_iteration_count(
    tmp_path: Path, count: object
) -> None:
    value = _xgboost_selection_manifest()
    value["fold_results"][0]["best_iteration_plus_one"] = count
    path = tmp_path / "selection.json"
    digest = _write_selection(path, value)

    with pytest.raises(ValueError, match="iteration count"):
        _bind_selection(path, digest)


def test_xgboost_selection_binding_rejects_recorded_median_mismatch(
    tmp_path: Path,
) -> None:
    value = _xgboost_selection_manifest()
    value["fixed_iteration_count"] = 38
    path = tmp_path / "selection.json"
    digest = _write_selection(path, value)

    with pytest.raises(ValueError, match="recomputed median"):
        _bind_selection(path, digest)


@pytest.mark.parametrize("count", [False, float("nan"), 0, 1501])
def test_xgboost_selection_binding_rejects_invalid_recorded_iteration_count(
    tmp_path: Path, count: object
) -> None:
    value = _xgboost_selection_manifest()
    value["fixed_iteration_count"] = count
    path = tmp_path / "selection.json"
    digest = _write_selection(path, value)

    with pytest.raises(ValueError, match="iteration count"):
        _bind_selection(path, digest)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", "task1-xgboost-fixed-count-selection-v2", "schema"),
        ("final_iteration_rule", "mean", "iteration rule"),
        ("config_sha256", "A" * 64, "config SHA-256"),
        ("source_tree_sha256", "short", "source-tree SHA-256"),
    ],
)
def test_xgboost_selection_binding_rejects_changed_contract_literals(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    manifest = _xgboost_selection_manifest()
    manifest[field] = value
    path = tmp_path / "selection.json"
    digest = _write_selection(path, manifest)

    with pytest.raises(ValueError, match=message):
        _bind_selection(path, digest)


@pytest.mark.parametrize(
    ("expected_field", "message"),
    [
        ("artifact", "artifact SHA-256 mismatch"),
        ("config", "config SHA-256 mismatch"),
        ("source", "source-tree SHA-256 mismatch"),
    ],
)
def test_xgboost_selection_binding_rejects_expected_identity_mismatch(
    tmp_path: Path, expected_field: str, message: str
) -> None:
    path = tmp_path / "selection.json"
    digest = _write_selection(path, _xgboost_selection_manifest())
    kwargs = {
        "expected_artifact_sha256": digest,
        "expected_config_sha256": "a" * 64,
        "expected_source_tree_sha256": "b" * 64,
    }
    key = {
        "artifact": "expected_artifact_sha256",
        "config": "expected_config_sha256",
        "source": "expected_source_tree_sha256",
    }[expected_field]
    kwargs[key] = "f" * 64

    with pytest.raises(ValueError, match=message):
        calibration_module.bind_xgboost_fixed_count(path, **kwargs)


def test_xgboost_selection_binding_rejects_artifact_changed_after_hash_capture(
    tmp_path: Path,
) -> None:
    path = tmp_path / "selection.json"
    value = _xgboost_selection_manifest()
    digest = _write_selection(path, value)
    value["fixed_iteration_count"] = 41
    _write_selection(path, value)

    with pytest.raises(ValueError, match="artifact SHA-256 mismatch"):
        _bind_selection(path, digest)
