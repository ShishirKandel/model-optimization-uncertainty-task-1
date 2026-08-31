from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

import src.task1.models.baselines as baseline_module
from src.task1 import cli
from src.task1.config import load_config
from src.task1.models.baselines import (
    ClassificationPrediction,
    RegressionPrediction,
    fit_classifier_baseline,
    fit_regression_baseline,
)
from src.task1.preprocess import FeatureSpec, feature_spec
from src.task1.provenance import SOURCE_TREE_CONTRACT


def _with_history_features(frame: pd.DataFrame) -> pd.DataFrame:
    value = frame.copy()
    signal = pd.to_numeric(value["x"], errors="raise").to_numpy(dtype=float)
    value["log_area"] = signal
    value["log_perimeter"] = 1.0
    value["compactness"] = 0.5
    value["previous_log_change"] = 0.0
    value["missing_previous_change"] = 0.0
    value["past_three_year_log_area_slope"] = 0.0
    value["missing_past_three_year_log_area_slope"] = 0.0
    value["relative_area_uncertainty"] = 0.1
    return value


def _frame(
    x: list[float],
    *,
    log_ratio: list[float] | None = None,
    expansion: list[int] | None = None,
    target_year: int = 2020,
    prefix: str = "row",
) -> pd.DataFrame:
    value = pd.DataFrame(
        {
            "row_id": [f"{prefix}-{index}" for index in range(len(x))],
            "x": x,
            "target_year": [target_year] * len(x),
        }
    )
    if log_ratio is not None:
        value["log_ratio"] = log_ratio
    if expansion is not None:
        value["expansion"] = expansion
    return _with_history_features(value)


def test_persistence_predicts_log_ratio_zero() -> None:
    train = _frame([1.0, 2.0], log_ratio=[0.2, -0.1], target_year=2019)
    valid = _frame([3.0, 4.0], target_year=2020, prefix="valid")

    result = fit_regression_baseline("persistence", train, valid)

    assert isinstance(result, RegressionPrediction)
    assert result.name == "persistence"
    assert result.row_ids == ("valid-0", "valid-1")
    assert np.array_equal(result.predictions, np.zeros(2))


def test_previous_change_uses_explicit_missing_flag_for_zero_fallback() -> None:
    train = _frame([1.0], log_ratio=[0.2], target_year=2019)
    valid = _frame([2.0, 3.0, 4.0], target_year=2020, prefix="valid")
    valid["previous_log_change"] = [np.nan, 0.25, 9.0]
    valid["missing_previous_change"] = [1, 0, 1]

    result = fit_regression_baseline("previous_change", train, valid)

    assert np.array_equal(result.predictions, np.array([0.0, 0.25, 0.0]))


def test_previous_change_rejects_unflagged_missing_value() -> None:
    train = _frame([1.0], log_ratio=[0.2], target_year=2019)
    valid = _frame([2.0], target_year=2020)
    valid["previous_log_change"] = [np.nan]
    valid["missing_previous_change"] = [0]

    with pytest.raises(ValueError, match="unflagged missing"):
        fit_regression_baseline("previous_change", train, valid)


def test_prevalence_uses_training_labels_only() -> None:
    train = _frame(
        [1.0, 2.0, 3.0, 4.0],
        expansion=[0, 1, 1, 1],
        target_year=2019,
    )
    valid = _frame(
        [5.0, 6.0],
        expansion=[0, 0],
        target_year=2020,
        prefix="valid",
    )

    result = fit_classifier_baseline("prevalence", train, valid)

    assert isinstance(result, ClassificationPrediction)
    assert result.row_ids == ("valid-0", "valid-1")
    assert np.array_equal(result.probabilities, np.array([0.75, 0.75]))


@pytest.mark.parametrize("name", ["prevalence", "logistic"])
def test_single_class_classifier_training_fold_fails(name: str) -> None:
    train = _frame(
        [1.0, 2.0, 3.0],
        expansion=[1, 1, 1],
        target_year=2019,
    )
    valid = _frame([4.0], target_year=2020, prefix="valid")

    with pytest.raises(ValueError, match="both classes"):
        fit_classifier_baseline(
            name,
            train,
            valid,
            spec=feature_spec("history"),
        )


def test_ridge_learns_synthetic_signal_with_fixed_settings() -> None:
    x_train = np.linspace(-3.0, 3.0, 31)
    train = _frame(
        x_train.tolist(),
        log_ratio=(1.5 + 2.25 * x_train).tolist(),
        target_year=2019,
    )
    valid = _frame([-2.0, 0.0, 2.0], target_year=2020, prefix="valid")

    result = fit_regression_baseline(
        "ridge",
        train,
        valid,
        spec=feature_spec("history"),
    )

    assert np.corrcoef(result.predictions, np.array([-3.0, 1.5, 6.0]))[0, 1] > 0.999
    assert result.estimator.get_params()["alpha"] == 1.0
    assert result.estimator.get_params()["solver"] == "cholesky"
    assert result.estimator.get_params()["copy_X"] is True
    assert result.estimator.get_params()["positive"] is False


def test_logistic_learns_signal_and_uses_non_deprecated_fixed_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, object]] = []
    real_logistic = baseline_module.LogisticRegression

    def recording_logistic(**kwargs):
        captured.append(kwargs.copy())
        return real_logistic(**kwargs)

    monkeypatch.setattr(baseline_module, "LogisticRegression", recording_logistic)
    train = _frame(
        [-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0],
        expansion=[0, 0, 0, 0, 1, 1, 1, 1],
        target_year=2019,
    )
    valid = _frame([-3.0, 0.0, 3.0], target_year=2020, prefix="valid")

    result = fit_classifier_baseline(
        "logistic",
        train,
        valid,
        spec=feature_spec("history"),
    )

    assert np.all((0.0 <= result.probabilities) & (result.probabilities <= 1.0))
    assert result.probabilities[0] < result.probabilities[1] < result.probabilities[2]
    assert len(captured) == 1
    assert "penalty" not in captured[0]
    assert captured[0] == {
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


def _xgboost_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for year in (2017, 2018, 2019):
        for index, x_value in enumerate(np.linspace(-2.0, 2.0, 24)):
            rows.append(
                {
                    "row_id": f"{year}-{index}",
                    "x": x_value,
                    "target_year": year,
                    "log_ratio": 0.6 * x_value + 0.25 * x_value**2,
                }
            )
    valid_x = np.linspace(-1.75, 1.75, 16)
    valid = pd.DataFrame(
        {
            "row_id": [f"2020-{index}" for index in range(len(valid_x))],
            "x": valid_x,
            "target_year": 2020,
        }
    )
    return _with_history_features(pd.DataFrame(rows)), _with_history_features(valid)


def test_xgboost_is_seed_reproducible_and_refits_exact_best_tree_count() -> None:
    train, valid = _xgboost_frames()
    spec = feature_spec("history")

    first = fit_regression_baseline(
        "xgboost",
        train,
        valid,
        spec=spec,
        candidate_id="d2_lr008",
    )
    second = fit_regression_baseline(
        "xgboost",
        train,
        valid,
        spec=spec,
        candidate_id="d2_lr008",
    )

    expected = 0.6 * valid["x"].to_numpy() + 0.25 * valid["x"].to_numpy() ** 2
    assert np.array_equal(first.predictions, second.predictions)
    assert np.corrcoef(first.predictions, expected)[0, 1] > 0.9
    assert first.metadata["candidate_id"] == "d2_lr008"
    assert first.metadata["inner_stopping_year"] == 2019
    assert first.metadata["outer_validation_year"] == 2020
    assert 1 <= first.metadata["best_iteration_plus_one"] <= 1500
    assert first.estimator.get_params()["n_estimators"] == first.metadata[
        "best_iteration_plus_one"
    ]


def test_xgboost_spy_keeps_outer_validation_out_of_fit_and_stopping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transformer_fits: list[tuple[float, ...]] = []
    transformer_transforms: list[tuple[float, ...]] = []
    model_instances = []
    callbacks = []

    class SpyTransformer:
        def fit_transform(self, frame, y=None):
            del y
            transformer_fits.append(tuple(frame["log_area"]))
            return frame[["log_area"]].to_numpy()

        def transform(self, frame):
            transformer_transforms.append(tuple(frame["log_area"]))
            return frame[["log_area"]].to_numpy()

    class SpyModel:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.best_iteration = 2
            self.fit_calls = []
            self.predict_calls = []
            model_instances.append(self)

        def fit(self, X, y, **kwargs):
            self.fit_calls.append((np.asarray(X).copy(), np.asarray(y).copy(), kwargs))
            return self

        def predict(self, X):
            self.predict_calls.append(np.asarray(X).copy())
            return np.zeros(len(X))

        def get_params(self):
            return self.kwargs

    def callback_factory(settings):
        callback = object()
        callbacks.append((settings, callback))
        return callback

    monkeypatch.setattr(baseline_module, "build_transformer", lambda spec: SpyTransformer())
    monkeypatch.setattr(baseline_module, "XGBRegressor", SpyModel)
    monkeypatch.setattr(
        baseline_module, "_new_early_stopping_callback", callback_factory
    )
    train = _with_history_features(pd.DataFrame(
        {
            "row_id": ["2017", "2018", "2019"],
            "x": [17.0, 18.0, 19.0],
            "target_year": [2017, 2018, 2019],
            "log_ratio": [1.0, 2.0, 3.0],
        }
    ))
    valid = _with_history_features(pd.DataFrame(
        {"row_id": ["2020"], "x": [999.0], "target_year": [2020]}
    ))

    fit_regression_baseline(
        "xgboost",
        train,
        valid,
        spec=feature_spec("history"),
        candidate_id="d2_lr003",
    )

    assert transformer_fits == [(17.0, 18.0), (17.0, 18.0, 19.0)]
    assert all(999.0 not in values for values in transformer_fits)
    assert transformer_transforms == [(19.0,), (999.0,)]
    assert len(model_instances) == 2
    assert model_instances[0].fit_calls[0][2]["eval_set"][0][0].tolist() == [[19.0]]
    assert model_instances[1].fit_calls[0][0].tolist() == [[17.0], [18.0], [19.0]]
    assert model_instances[1].predict_calls[0].tolist() == [[999.0]]
    assert len(callbacks) == 1
    assert model_instances[0].kwargs["callbacks"] == [callbacks[0][1]]
    assert "callbacks" not in model_instances[1].kwargs


def test_xgboost_final_temporal_uses_supplied_frozen_tree_count_without_stopping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_instances = []

    class SpyTransformer:
        def fit_transform(self, frame, y=None):
            del y
            return frame[["log_area"]].to_numpy()

        def transform(self, frame):
            return frame[["log_area"]].to_numpy()

    class SpyModel:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.fit_calls = []
            model_instances.append(self)

        def fit(self, X, y, **kwargs):
            self.fit_calls.append((np.asarray(X).copy(), np.asarray(y).copy(), kwargs))
            return self

        def predict(self, X):
            return np.zeros(len(X))

    monkeypatch.setattr(baseline_module, "build_transformer", lambda spec: SpyTransformer())
    monkeypatch.setattr(baseline_module, "XGBRegressor", SpyModel)
    train = _frame(
        [-2.0, -1.0, 1.0, 2.0],
        log_ratio=[-1.0, -0.5, 0.5, 1.0],
        target_year=2022,
    )
    train["target_year"] = [2020, 2021, 2021, 2022]
    valid = _frame([0.0], target_year=2023, prefix="valid")

    result = fit_regression_baseline(
        "xgboost",
        train,
        valid,
        spec=feature_spec("history"),
        candidate_id="d2_lr003",
        protocol="final_temporal",
        frozen_iteration_count=37,
    )

    assert len(model_instances) == 1
    assert model_instances[0].kwargs["n_estimators"] == 37
    assert "callbacks" not in model_instances[0].kwargs
    assert model_instances[0].fit_calls[0][2] == {"verbose": False}
    assert result.metadata["iteration_source"] == "caller_supplied"
    assert result.metadata["best_iteration_plus_one"] == 37
    assert result.metadata["inner_stopping_year"] is None


@pytest.mark.parametrize("protocol", ["final_temporal", "unseen_lake", "leave_one_basin_out"])
def test_xgboost_nonselection_protocol_requires_frozen_tree_count(protocol: str) -> None:
    train = _frame(
        [-2.0, -1.0, 1.0, 2.0],
        log_ratio=[-1.0, -0.5, 0.5, 1.0],
        target_year=2019,
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")
    kwargs: dict[str, object] = {}
    if protocol == "unseen_lake":
        train["GLO_ID"] = ["train"] * len(train)
        valid["GLO_ID"] = ["held"]
        kwargs["spec"] = feature_spec("history")
    elif protocol == "leave_one_basin_out":
        train["BASIN"] = ["Gandaki"] * len(train)
        valid["BASIN"] = ["Koshi"]
        kwargs["spec"] = feature_spec("history", lobo=True)
    else:
        kwargs["spec"] = feature_spec("history")

    with pytest.raises(ValueError, match="frozen_iteration_count"):
        fit_regression_baseline(
            "xgboost",
            train,
            valid,
            candidate_id="d2_lr003",
            protocol=protocol,
            **kwargs,
        )


def test_xgboost_rolling_origin_rejects_frozen_tree_count_override() -> None:
    train, valid = _xgboost_frames()

    with pytest.raises(ValueError, match="rolling_origin.*frozen_iteration_count"):
        fit_regression_baseline(
            "xgboost",
            train,
            valid,
            spec=feature_spec("history"),
            candidate_id="d2_lr003",
            frozen_iteration_count=12,
        )


@pytest.mark.parametrize(
    ("function", "name"),
    [
        (fit_regression_baseline, "not-a-regressor"),
        (fit_classifier_baseline, "not-a-classifier"),
    ],
)
def test_unknown_baseline_name_fails(function, name: str) -> None:
    train = _frame([1.0, 2.0], log_ratio=[0.0, 0.1], expansion=[0, 1])
    valid = _frame([3.0])

    with pytest.raises(ValueError, match="unknown .* baseline"):
        function(name, train, valid)


def _write_fourteen_row_climate_probe(tmp_path: Path) -> dict[str, Path]:
    paths = {
        'fetch_audit_path': tmp_path / 'climate_fetch_audit.json',
        'join_audit_path': tmp_path / 'climate_audit.json',
        'cohort_checkpoint_path': tmp_path / 'task1_cohort.json',
        'climate_checkpoint_path': tmp_path / 'task1_climate_checkpoint.json',
        'climate_path': tmp_path / 'task1_climate.csv',
        'all_cohort_path': tmp_path / 'task1_all_transitions.csv',
        'primary_path': tmp_path / 'task1_primary_cohort.csv',
        'all_joined_path': tmp_path / 'task1_all_transitions_climate.csv',
        'joined_path': tmp_path / 'task1_primary_cohort_climate.csv',
    }
    cell_index = np.repeat(np.arange(2), 7)
    pd.DataFrame(
        {
            'grid_lat': cell_index.astype(float),
            'grid_lon': cell_index.astype(float) + 0.25,
            'base_year': np.tile(np.arange(2017, 2024), 2),
            'temperature_response_lat': cell_index.astype(float),
            'temperature_response_lon': cell_index.astype(float) + 0.25,
            'hydro_response_lat': cell_index.astype(float),
            'hydro_response_lon': cell_index.astype(float) + 0.25,
            'climate_temp_mean': np.ones(14),
            'climate_temp_std': np.ones(14),
            'climate_precip_sum': np.ones(14),
            'climate_snowfall_sum': np.ones(14),
        }
    ).to_csv(paths['climate_path'], index=False)
    paths['fetch_audit_path'].write_text(
        json.dumps(
            {
                'config_sha256': 'a' * 64,
                'full_manifest_cell_count': 2,
                'fetched_cell_count': 2,
                'annual_climate_row_count': 14,
                'request_hashes': {
                    'temperature': ['1' * 64],
                    'hydro': ['2' * 64],
                },
                'output': paths['climate_path'].as_posix(),
                'output_sha256': hashlib.sha256(
                    paths['climate_path'].read_bytes()
                ).hexdigest(),
            }
        ),
        encoding='utf-8',
    )
    return paths


def test_baseline_smoke_refuses_explicit_fourteen_row_probe_before_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import src.task1.preprocess as preprocess_module

    probe_paths = _write_fourteen_row_climate_probe(tmp_path)
    real_climate_gate = preprocess_module.assert_complete_joined_climate
    gate_calls = 0
    learned_read_attempted = False

    def incomplete_climate_gate():
        nonlocal gate_calls
        gate_calls += 1
        return real_climate_gate(**probe_paths)

    def forbidden_read(*args, **kwargs):
        nonlocal learned_read_attempted
        learned_read_attempted = True
        raise AssertionError('learned table read happened before climate gate')

    monkeypatch.setattr(
        cli, "_load_baseline_smoke_rows", forbidden_read, raising=False
    )
    monkeypatch.setattr(
        preprocess_module,
        "assert_complete_joined_climate",
        incomplete_climate_gate,
    )
    args = type("Args", (), {"config": "configs/task1.yaml"})()

    with pytest.raises(
        RuntimeError,
        match="fetched_cell_count: expected 304, observed 2",
    ):
        cli.baseline_smoke(args)

    assert gate_calls == 1
    assert learned_read_attempted is False


def _write_synthetic_split_checkpoint(root: Path, manifest_path: Path) -> None:
    manifest = pd.read_csv(manifest_path)
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    input_hashes = {
        "cohort_sha256": "b" * 64,
        "config_file_sha256": "c" * 64,
        "config_semantic_sha256": "a" * 64,
    }
    audit_path = root / "artifacts" / "task1" / "split_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(
            {
                "cohort_row_count": len(manifest),
                "cohort_unique_row_id_count": manifest["row_id"].nunique(),
                "input_hashes": input_hashes,
                "manifest_sha256": digest,
            }
        ),
        encoding="utf-8",
    )
    checkpoint_path = root / "artifacts" / "checkpoints" / "task1_splits.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(
        json.dumps(
            {
                "config_sha256": "a" * 64,
                "input_hashes": input_hashes,
                "kind": "task1-split-artifact-identity",
                "observed_row_counts": {
                    "cohort_rows": len(manifest),
                    "cohort_unique_rows": manifest["row_id"].nunique(),
                    "manifest_rows": len(manifest),
                    "unique_referenced_rows": manifest["row_id"].nunique(),
                },
                "schema_version": 1,
                "sha256": {
                    "manifest_csv": digest,
                    "audit_json": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                },
                "source_tree_contract": SOURCE_TREE_CONTRACT,
                "src_tree_sha256": "f" * 64,
            }
        ),
        encoding="utf-8",
    )


def test_smoke_loader_extracts_only_assigned_rows_without_later_outcomes(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    manifest_path = processed / "task1_split_manifest.csv"
    pd.DataFrame(
        {
            "protocol": ["rolling_origin", "rolling_origin", "final_temporal"],
            "case": ["target_2020", "target_2020", "target_2024"],
            "row_id": ["fit-row", "validation-row", "sealed-row"],
            "role": ["fit", "validation", "final_test"],
            "target_year": [2019, 2020, 2024],
        }
    ).to_csv(manifest_path, index=False)
    _write_synthetic_split_checkpoint(tmp_path, manifest_path)
    feature_values = {
        "log_area": [1.0, 2.0, 3.0],
        "log_perimeter": [1.0, 2.0, 3.0],
        "compactness": [1.0, 2.0, 3.0],
        "previous_log_change": [0.1, 0.2, 0.3],
        "missing_previous_change": [0, 0, 0],
        "past_three_year_log_area_slope": [0.1, 0.2, 0.3],
        "missing_past_three_year_log_area_slope": [0, 0, 0],
        "relative_area_uncertainty": [0.1, 0.2, 0.3],
    }
    pd.DataFrame(
        {
            "row_id": ["fit-row", "validation-row", "sealed-row"],
            "target_year": [2019, 2020, 2024],
            **feature_values,
            "log_ratio": ["0.25", "VALIDATION_NOT_ACCESSED", "SEALED_NOT_ACCESSED"],
            "expansion": ["1", "VALIDATION_NOT_ACCESSED", "SEALED_NOT_ACCESSED"],
        }
    ).to_csv(processed / "task1_primary_cohort_climate.csv", index=False)
    monkeypatch.chdir(tmp_path)

    train, validation = cli._load_baseline_smoke_rows()

    assert train["row_id"].tolist() == ["fit-row"]
    assert train["log_ratio"].tolist() == [0.25]
    assert train["expansion"].tolist() == [1]
    assert validation["row_id"].tolist() == ["validation-row"]
    assert validation["log_ratio"].isna().all()
    assert validation["expansion"].isna().all()
    assert "sealed-row" not in set(train["row_id"]) | set(validation["row_id"])


def test_smoke_loader_rejects_manifest_changed_after_task4_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    manifest_path = processed / "task1_split_manifest.csv"
    manifest = pd.DataFrame(
        {
            "protocol": ["rolling_origin", "rolling_origin"],
            "case": ["target_2020", "target_2020"],
            "row_id": ["fit-row", "validation-row"],
            "role": ["fit", "validation"],
            "target_year": [2019, 2020],
        }
    )
    manifest.to_csv(manifest_path, index=False)
    _write_synthetic_split_checkpoint(tmp_path, manifest_path)
    manifest.iloc[:1].to_csv(manifest_path, index=False)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(RuntimeError, match="split manifest SHA-256 mismatch"):
        cli._load_baseline_smoke_rows()


def test_real_split_manifest_matches_frozen_task4_checkpoint() -> None:
    manifest = cli._load_verified_split_manifest()

    assert len(manifest) == 24908
    assert manifest["row_id"].nunique() == 3282


@pytest.mark.parametrize("unexpected_key", ["commands", "exit_codes", "verification"])
def test_split_consumer_rejects_out_of_band_checkpoint_claims(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unexpected_key: str,
) -> None:
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    manifest_path = processed / "task1_split_manifest.csv"
    pd.DataFrame(
        {
            "protocol": ["rolling_origin"],
            "case": ["target_2020"],
            "row_id": ["fit-row"],
            "role": ["fit"],
            "target_year": [2019],
        }
    ).to_csv(manifest_path, index=False)
    _write_synthetic_split_checkpoint(tmp_path, manifest_path)
    checkpoint_path = tmp_path / "artifacts" / "checkpoints" / "task1_splits.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint[unexpected_key] = {}
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(RuntimeError, match="split checkpoint schema is invalid"):
        cli._load_verified_split_manifest()


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda frame: frame.drop(columns="row_id"), "evaluation frame requires row_id"),
        (lambda frame: frame.assign(row_id=[None, "valid-1"]), "non-null"),
        (lambda frame: frame.assign(row_id=["   ", "valid-1"]), "non-blank"),
        (
            lambda frame: frame.assign(row_id=[" valid-0 ", "valid-1"]),
            "surrounding whitespace",
        ),
        (lambda frame: frame.assign(row_id=["duplicate", "duplicate"]), "unique"),
    ],
)
def test_prediction_paths_reject_missing_null_blank_or_duplicate_evaluation_ids(
    mutator, message: str
) -> None:
    train = _frame([1.0, 2.0], log_ratio=[0.1, 0.2], target_year=2019)
    valid = mutator(_frame([3.0, 4.0], target_year=2020, prefix="valid"))

    with pytest.raises(ValueError, match=message):
        fit_regression_baseline("persistence", train, valid)


@pytest.mark.parametrize("name", ["ridge", "prevalence", "logistic"])
@pytest.mark.parametrize("id_problem", ["missing", "duplicate"])
def test_learned_paths_require_unique_training_row_ids(
    name: str, id_problem: str
) -> None:
    train = _frame(
        [-1.0, 1.0],
        log_ratio=[-0.5, 0.5],
        expansion=[0, 1],
        target_year=2019,
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")
    if id_problem == "missing":
        train = train.drop(columns="row_id")
        message = "training frame requires row_id"
    else:
        train["row_id"] = ["same", "same"]
        message = "training row_id values must be unique"

    function = (
        fit_regression_baseline if name == "ridge" else fit_classifier_baseline
    )
    with pytest.raises(ValueError, match=message):
        function(
            name,
            train,
            valid,
            spec=feature_spec("history"),
        )


@pytest.mark.parametrize("name", ["ridge", "prevalence", "logistic"])
def test_learned_paths_reject_train_evaluation_row_id_overlap(name: str) -> None:
    train = _frame(
        [-1.0, 1.0],
        log_ratio=[-0.5, 0.5],
        expansion=[0, 1],
        target_year=2019,
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")
    valid["row_id"] = [train.loc[0, "row_id"]]
    function = (
        fit_regression_baseline if name == "ridge" else fit_classifier_baseline
    )

    with pytest.raises(ValueError, match="overlap"):
        function(
            name,
            train,
            valid,
            spec=feature_spec("history"),
        )


@pytest.mark.parametrize("name", ["ridge", "prevalence", "logistic"])
def test_learned_paths_reject_training_year_not_before_evaluation(name: str) -> None:
    train = _frame(
        [-1.0, 1.0],
        log_ratio=[-0.5, 0.5],
        expansion=[0, 1],
        target_year=2021,
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")
    function = (
        fit_regression_baseline if name == "ridge" else fit_classifier_baseline
    )

    with pytest.raises(ValueError, match="strictly earlier"):
        function(
            name,
            train,
            valid,
            spec=feature_spec("history"),
        )


def test_unseen_lake_protocol_accepts_group_isolated_multiyear_evaluation() -> None:
    train = _frame(
        [-2.0, -1.0, 1.0, 2.0],
        log_ratio=[-1.0, -0.5, 0.5, 1.0],
        target_year=2019,
    )
    train["target_year"] = [2018, 2019, 2020, 2021]
    train["GLO_ID"] = ["train-a", "train-a", "train-b", "train-b"]
    valid = _frame([-0.5, 0.5], target_year=2019, prefix="held")
    valid["target_year"] = [2018, 2019]
    valid["GLO_ID"] = ["held-lake", "held-lake"]

    result = fit_regression_baseline(
        "ridge",
        train,
        valid,
        spec=feature_spec("history"),
        protocol="unseen_lake",
    )

    assert result.row_ids == ("held-0", "held-1")


def test_lobo_protocol_accepts_contemporaneous_rows_only_when_basin_is_isolated() -> None:
    train = _frame(
        [-2.0, -1.0, 1.0, 2.0],
        expansion=[0, 0, 1, 1],
        target_year=2019,
    )
    train["target_year"] = [2018, 2019, 2020, 2021]
    train["BASIN"] = ["Gandaki", "Gandaki", "Karnali", "Karnali"]
    valid = _frame([-0.5, 0.5], target_year=2019, prefix="held")
    valid["target_year"] = [2018, 2019]
    valid["BASIN"] = ["Koshi", "Koshi"]

    result = fit_classifier_baseline(
        "prevalence",
        train,
        valid,
        protocol="leave_one_basin_out",
    )

    assert result.row_ids == ("held-0", "held-1")


@pytest.mark.parametrize("protocol", ["rolling_origin", "unseen_lake"])
def test_non_lobo_learned_protocol_rejects_lobo_feature_identity(
    protocol: str,
) -> None:
    train = _frame(
        [-1.0, 1.0], log_ratio=[-0.5, 0.5], target_year=2019
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")
    if protocol == "unseen_lake":
        train["GLO_ID"] = ["train-a", "train-b"]
        valid["GLO_ID"] = ["held"]

    with pytest.raises(ValueError, match="FeatureSpec lobo.*protocol"):
        fit_regression_baseline(
            "ridge",
            train,
            valid,
            spec=feature_spec("history", lobo=True),
            protocol=protocol,
        )


def test_lobo_learned_protocol_rejects_non_lobo_feature_identity() -> None:
    train = _frame(
        [-1.0, 1.0], log_ratio=[-0.5, 0.5], target_year=2019
    )
    train["BASIN"] = ["Gandaki", "Karnali"]
    valid = _frame([0.0], target_year=2020, prefix="held")
    valid["BASIN"] = ["Koshi"]

    with pytest.raises(ValueError, match="FeatureSpec lobo.*protocol"):
        fit_regression_baseline(
            "ridge",
            train,
            valid,
            spec=feature_spec("history", lobo=False),
            protocol="leave_one_basin_out",
        )


@pytest.mark.parametrize(
    ("protocol", "group_column"),
    [("unseen_lake", "GLO_ID"), ("leave_one_basin_out", "BASIN")],
)
def test_spatial_protocol_rejects_any_train_evaluation_group_overlap(
    protocol: str, group_column: str
) -> None:
    train = _frame(
        [-1.0, 1.0], log_ratio=[-0.5, 0.5], target_year=2019
    )
    train[group_column] = ["shared", "train-only"]
    valid = _frame([0.0], target_year=2019, prefix="held")
    valid[group_column] = ["shared"]

    with pytest.raises(ValueError, match=f"{group_column}.*overlap"):
        fit_regression_baseline(
            "ridge",
            train,
            valid,
            spec=feature_spec("history"),
            protocol=protocol,
        )


def test_learned_boundary_rejects_unknown_protocol() -> None:
    train = _frame(
        [-1.0, 1.0], log_ratio=[-0.5, 0.5], target_year=2019
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")

    with pytest.raises(ValueError, match="unknown evaluation protocol"):
        fit_regression_baseline(
            "ridge",
            train,
            valid,
            spec=feature_spec("history"),
            protocol="invented",
        )


@pytest.mark.parametrize(
    ("train_years", "evaluation_years", "message"),
    [
        ([2019.5, 2019.0], [2020.0], "finite integer"),
        ([2019.0, 2019.0], [2020.0, 2021.0], "exactly one target year"),
    ],
)
def test_learned_boundary_rejects_fractional_or_multi_year_chronology(
    train_years: list[float], evaluation_years: list[float], message: str
) -> None:
    train = _frame(
        [-1.0, 1.0],
        log_ratio=[-0.5, 0.5],
        target_year=2019,
    )
    train["target_year"] = train_years
    valid = _frame(
        [float(index) for index in range(len(evaluation_years))],
        target_year=2020,
        prefix="valid",
    )
    valid["target_year"] = evaluation_years

    with pytest.raises(ValueError, match=message):
        fit_regression_baseline(
            "ridge",
            train,
            valid,
            spec=feature_spec("history"),
        )


@pytest.mark.parametrize(
    ("name", "proxy_column"),
    [
        ("ridge", "log_ratio_proxy"),
        ("logistic", "expansion_label"),
        ("xgboost", "target_area_copy"),
    ],
)
def test_learned_models_reject_unregistered_target_proxy_feature_specs(
    name: str, proxy_column: str
) -> None:
    if name == "xgboost":
        train, valid = _xgboost_frames()
        train[proxy_column] = train["log_ratio"]
        valid[proxy_column] = 0.0
        with pytest.raises(ValueError, match="exact registered FeatureSpec"):
            fit_regression_baseline(
                name,
                train,
                valid,
                spec=FeatureSpec(numeric=(proxy_column,), categorical=()),
                candidate_id="d2_lr003",
            )
        return

    train = _frame(
        [-2.0, -1.0, 1.0, 2.0],
        log_ratio=[-1.0, -0.5, 0.5, 1.0],
        expansion=[0, 0, 1, 1],
        target_year=2019,
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")
    train[proxy_column] = (
        train["log_ratio"] if name == "ridge" else train["expansion"]
    )
    valid[proxy_column] = 0.0
    function = (
        fit_regression_baseline if name == "ridge" else fit_classifier_baseline
    )

    with pytest.raises(ValueError, match="exact registered FeatureSpec"):
        function(
            name,
            train,
            valid,
            spec=FeatureSpec(numeric=(proxy_column,), categorical=()),
        )


def test_regression_prediction_defensively_copies_and_freezes_values_and_metadata() -> None:
    source = np.array([1.0, 2.0])
    metadata = {"fold": "target_2020"}
    result = RegressionPrediction(
        name="ridge",
        row_ids=("row-1", "row-2"),
        predictions=source,
        estimator=None,
        transformer=None,
        metadata=metadata,
    )

    source[:] = [9.0, 8.0]
    metadata["fold"] = "changed"
    assert result.predictions.tolist() == [1.0, 2.0]
    assert result.predictions.dtype == np.float64
    assert result.metadata["fold"] == "target_2020"
    with pytest.raises(ValueError, match="read-only"):
        result.predictions[0] = -1.0
    with pytest.raises(TypeError):
        result.metadata["new"] = "value"


def test_classification_prediction_defensively_copies_and_freezes_probabilities() -> None:
    source = np.array([0.2, 0.8])
    result = ClassificationPrediction(
        name="logistic",
        row_ids=("row-1", "row-2"),
        probabilities=source,
        estimator=None,
        transformer=None,
        metadata={},
    )

    source[:] = [0.9, 0.1]
    assert result.probabilities.tolist() == [0.2, 0.8]
    assert result.probabilities.dtype == np.float64
    with pytest.raises(ValueError, match="read-only"):
        result.probabilities[:] = result.probabilities[::-1]


@pytest.mark.parametrize(
    ("values", "row_ids", "message"),
    [
        ([1.0], ("row-1", "row-2"), "length"),
        ([[1.0, 2.0]], ("row-1", "row-2"), "one-dimensional"),
        ([1.0, np.inf], ("row-1", "row-2"), "finite"),
        ([1.0, 2.0], ("same", "same"), "unique"),
    ],
)
def test_regression_prediction_rejects_misbinding_or_invalid_values(
    values: object, row_ids: tuple[str, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        RegressionPrediction(
            name="ridge",
            row_ids=row_ids,
            predictions=values,
            estimator=None,
            transformer=None,
            metadata={},
        )


@pytest.mark.parametrize("probabilities", [[-0.1, 0.5], [0.5, 1.1]])
def test_classification_prediction_rejects_probability_outside_unit_interval(
    probabilities: list[float],
) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ClassificationPrediction(
            name="logistic",
            row_ids=("row-1", "row-2"),
            probabilities=probabilities,
            estimator=None,
            transformer=None,
            metadata={},
        )


def test_supplied_config_object_must_still_match_frozen_model_contract() -> None:
    config = load_config(Path("configs/task1.yaml"))
    changed = replace(config, ridge=replace(config.ridge, alpha=999.0))
    train = _frame(
        [-1.0, 1.0], log_ratio=[-0.5, 0.5], target_year=2019
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")

    with pytest.raises(ValueError, match="Ridge settings must remain fixed"):
        fit_regression_baseline(
            "ridge",
            train,
            valid,
            spec=feature_spec("history"),
            config=changed,
        )


def test_learned_regression_rejects_noncanonical_target_column() -> None:
    train = _frame(
        [-1.0, 1.0], log_ratio=[-0.5, 0.5], target_year=2019
    )
    train["wrong_outcome"] = train["log_area"]
    valid = _frame([0.0], target_year=2020, prefix="valid")

    with pytest.raises(ValueError, match="target must be log_ratio"):
        fit_regression_baseline(
            "ridge",
            train,
            valid,
            spec=feature_spec("history"),
            target_column="wrong_outcome",
        )


def test_learned_classifier_rejects_noncanonical_target_column() -> None:
    train = _frame(
        [-1.0, 1.0], expansion=[0, 1], target_year=2019
    )
    train["wrong_outcome"] = (train["log_area"] > 0).astype(int)
    valid = _frame([0.0], target_year=2020, prefix="valid")

    with pytest.raises(ValueError, match="target must be expansion"):
        fit_classifier_baseline(
            "logistic",
            train,
            valid,
            spec=feature_spec("history"),
            target_column="wrong_outcome",
        )


def test_baseline_smoke_serialises_immutable_prediction_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.task1.preprocess as preprocess_module

    train = _frame(
        [-1.0, 1.0],
        log_ratio=[-0.5, 0.5],
        expansion=[0, 1],
        target_year=2019,
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")
    written: list[tuple[Path, dict[str, object]]] = []

    def fake_regression(name, train_frame, evaluate_frame, **kwargs):
        del train_frame, kwargs
        return RegressionPrediction(
            name=name,
            row_ids=tuple(evaluate_frame["row_id"]),
            predictions=np.zeros(len(evaluate_frame)),
            estimator=None,
            transformer=None,
            metadata={"best_iteration_plus_one": 7} if name == "xgboost" else {},
        )

    def fake_classifier(name, train_frame, evaluate_frame, **kwargs):
        del train_frame, kwargs
        return ClassificationPrediction(
            name=name,
            row_ids=tuple(evaluate_frame["row_id"]),
            probabilities=np.full(len(evaluate_frame), 0.5),
            estimator=None,
            transformer=None,
            metadata={},
        )

    def serialising_writer(path: Path, value: dict[str, object]) -> str:
        import json

        json.dumps(value)
        written.append((Path(path), value))
        return "created"

    monkeypatch.setattr(
        preprocess_module,
        "assert_complete_joined_climate",
        lambda: {"requested_cells": 304},
    )
    monkeypatch.setattr(cli, "_load_baseline_smoke_rows", lambda: (train, valid))
    monkeypatch.setattr(baseline_module, "fit_regression_baseline", fake_regression)
    monkeypatch.setattr(baseline_module, "fit_classifier_baseline", fake_classifier)
    monkeypatch.setattr(cli, "_write_frozen_json", serialising_writer)
    monkeypatch.setattr(cli, "_sha256", lambda path: "0" * 64)
    monkeypatch.setattr(cli, "source_tree_sha256", lambda root: "1" * 64)
    args = type("Args", (), {"config": "configs/task1.yaml"})()

    assert cli.baseline_smoke(args) == 0
    assert len(written) == 2
    assert written[0][1]["xgboost_metadata"] == {"best_iteration_plus_one": 7}


def test_baseline_smoke_refuses_upstream_mutation_during_fit_without_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.task1.preprocess as preprocess_module

    config_path = tmp_path / "task1.yaml"
    config_path.write_text("identity: test\n", encoding="utf-8")
    upstream_path = tmp_path / "joined.csv"
    upstream_path.write_bytes(b"version-a")
    train = _frame(
        [-1.0, 1.0],
        log_ratio=[-0.5, 0.5],
        expansion=[0, 1],
        target_year=2019,
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")
    writes: list[Path] = []
    mutated = False

    def fake_regression(name, train_frame, evaluate_frame, **kwargs):
        nonlocal mutated
        del train_frame, kwargs
        if not mutated:
            upstream_path.write_bytes(b"version-b")
            mutated = True
        return RegressionPrediction(
            name=name,
            row_ids=tuple(evaluate_frame["row_id"]),
            predictions=np.zeros(len(evaluate_frame)),
            estimator=None,
            transformer=None,
            metadata={},
        )

    def fake_classifier(name, train_frame, evaluate_frame, **kwargs):
        del train_frame, kwargs
        return ClassificationPrediction(
            name=name,
            row_ids=tuple(evaluate_frame["row_id"]),
            probabilities=np.full(len(evaluate_frame), 0.5),
            estimator=None,
            transformer=None,
            metadata={},
        )

    monkeypatch.setattr(cli, "load_config", lambda path: load_config(Path("configs/task1.yaml")))
    monkeypatch.setattr(
        cli, "_BASELINE_INPUT_PATHS", {"joined_primary_climate": upstream_path}
    )
    monkeypatch.setattr(
        preprocess_module,
        "assert_complete_joined_climate",
        lambda: {"requested_cells": 304},
    )
    monkeypatch.setattr(cli, "_load_baseline_smoke_rows", lambda: (train, valid))
    monkeypatch.setattr(baseline_module, "fit_regression_baseline", fake_regression)
    monkeypatch.setattr(baseline_module, "fit_classifier_baseline", fake_classifier)
    monkeypatch.setattr(
        cli,
        "_write_frozen_json",
        lambda path, value: writes.append(Path(path)) or "created",
    )
    args = type("Args", (), {"config": str(config_path)})()

    with pytest.raises(RuntimeError, match="upstream inputs changed.*model fitting"):
        cli.baseline_smoke(args)

    assert writes == []
    assert not (tmp_path / "task5_baseline_smoke.json").exists()
    assert not (tmp_path / "task1_baselines.json").exists()


def test_baseline_smoke_rejects_config_replacement_during_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.task1.preprocess as preprocess_module

    config_path = tmp_path / "task1.yaml"
    config_path.write_bytes(b"version-a")
    valid_config = load_config(Path("configs/task1.yaml"))

    def mutating_load(path: Path):
        Path(path).write_bytes(b"version-b")
        return valid_config

    monkeypatch.setattr(cli, "load_config", mutating_load)
    monkeypatch.setattr(cli, "_BASELINE_INPUT_PATHS", {})
    monkeypatch.setattr(
        preprocess_module, "assert_complete_joined_climate", lambda: {}
    )
    monkeypatch.setattr(
        cli,
        "_load_baseline_smoke_rows",
        lambda: (_ for _ in ()).throw(
            AssertionError("loader reached after replaced config")
        ),
    )
    args = type("Args", (), {"config": str(config_path)})()

    with pytest.raises(RuntimeError, match="config changed during config loading"):
        cli.baseline_smoke(args)


@pytest.mark.parametrize(
    ("mutation_write", "phase", "expected_writes"),
    [
        (1, "artifact promotion", [Path("artifacts/task1/task5_baseline_smoke.json")]),
        (
            2,
            "checkpoint publication",
            [
                Path("artifacts/task1/task5_baseline_smoke.json"),
                Path("artifacts/checkpoints/task1_baselines.json"),
            ],
        ),
    ],
)
def test_baseline_smoke_rechecks_inputs_at_both_output_promotions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation_write: int,
    phase: str,
    expected_writes: list[Path],
) -> None:
    import src.task1.preprocess as preprocess_module

    valid_config = load_config(Path("configs/task1.yaml"))
    config_path = tmp_path / "task1.yaml"
    config_path.write_bytes(b"stable-config")
    upstream_path = tmp_path / "joined.csv"
    upstream_path.write_bytes(b"version-a")
    train = _frame(
        [-1.0, 1.0],
        log_ratio=[-0.5, 0.5],
        expansion=[0, 1],
        target_year=2019,
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")
    writes: list[Path] = []
    real_write_frozen_json = cli._write_frozen_json

    def fake_regression(name, train_frame, evaluate_frame, **kwargs):
        del train_frame, kwargs
        return RegressionPrediction(
            name=name,
            row_ids=tuple(evaluate_frame["row_id"]),
            predictions=np.zeros(len(evaluate_frame)),
            estimator=None,
            transformer=None,
            metadata={},
        )

    def fake_classifier(name, train_frame, evaluate_frame, **kwargs):
        del train_frame, kwargs
        return ClassificationPrediction(
            name=name,
            row_ids=tuple(evaluate_frame["row_id"]),
            probabilities=np.full(len(evaluate_frame), 0.5),
            estimator=None,
            transformer=None,
            metadata={},
        )

    def mutating_writer(path: Path, value: dict[str, object]) -> str:
        destination = Path(path)
        status = real_write_frozen_json(destination, value)
        assert destination.exists()
        writes.append(destination)
        if len(writes) == mutation_write:
            upstream_path.write_bytes(b"version-b")
        return status

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "load_config", lambda path: valid_config)
    monkeypatch.setattr(
        cli, "_BASELINE_INPUT_PATHS", {"joined_primary_climate": upstream_path}
    )
    monkeypatch.setattr(
        preprocess_module,
        "assert_complete_joined_climate",
        lambda: {"requested_cells": 304},
    )
    monkeypatch.setattr(cli, "_load_baseline_smoke_rows", lambda: (train, valid))
    monkeypatch.setattr(baseline_module, "fit_regression_baseline", fake_regression)
    monkeypatch.setattr(baseline_module, "fit_classifier_baseline", fake_classifier)
    monkeypatch.setattr(cli, "_write_frozen_json", mutating_writer)
    monkeypatch.setattr(cli, "source_tree_sha256", lambda root: "1" * 64)
    args = type("Args", (), {"config": str(config_path)})()

    with pytest.raises(RuntimeError, match=f"upstream inputs changed.*{phase}"):
        cli.baseline_smoke(args)

    assert writes == expected_writes
    assert not Path("artifacts/checkpoints/task1_baselines.json").exists()


def _run_two_fresh_frozen_writers(
    tmp_path: Path, first_value: dict[str, object], second_value: dict[str, object]
) -> tuple[list[dict[str, object]], Path]:
    target = tmp_path / "frozen.json"
    go = tmp_path / "go"
    script = """
import json
import os
import sys
import time
from pathlib import Path
from src.task1.cli import _write_frozen_json

ready = Path(os.environ["TASK5_READY"])
go = Path(os.environ["TASK5_GO"])
target = Path(os.environ["TASK5_TARGET"])
value = json.loads(os.environ["TASK5_VALUE"])
ready.write_text("ready", encoding="utf-8")
deadline = time.monotonic() + 10.0
while not go.is_file():
    if time.monotonic() > deadline:
        raise TimeoutError("writer start barrier timed out")
    time.sleep(0.005)
try:
    status = _write_frozen_json(target, value)
    print(json.dumps({"status": status, "value": value}))
except BaseException as error:
    print(json.dumps({"error": type(error).__name__, "message": str(error)}))
    sys.exit(3)
"""
    processes: list[subprocess.Popen[str]] = []
    ready_paths: list[Path] = []
    for index, value in enumerate((first_value, second_value)):
        ready = tmp_path / f"ready-{index}"
        ready_paths.append(ready)
        environment = os.environ.copy()
        environment.update(
            {
                "TASK5_READY": str(ready),
                "TASK5_GO": str(go),
                "TASK5_TARGET": str(target),
                "TASK5_VALUE": json.dumps(value),
            }
        )
        processes.append(
            subprocess.Popen(
                [sys.executable, "-c", script],
                cwd=Path.cwd(),
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        )
    deadline = time.monotonic() + 15.0
    while not all(path.is_file() for path in ready_paths):
        if time.monotonic() > deadline:
            for process in processes:
                process.kill()
            raise TimeoutError("fresh writer processes did not reach barrier")
        time.sleep(0.01)
    go.write_text("go", encoding="utf-8")
    results: list[dict[str, object]] = []
    for process in processes:
        stdout, stderr = process.communicate(timeout=20)
        assert not stderr, stderr
        payload = json.loads(stdout.strip().splitlines()[-1])
        payload["exit_code"] = process.returncode
        results.append(payload)
    return results, target


def test_frozen_json_compare_and_create_is_cross_process_safe_for_identical_values(
    tmp_path: Path,
) -> None:
    value = {"identity": "same", "count": 1}
    results, target = _run_two_fresh_frozen_writers(tmp_path, value, value)

    assert sorted(result["status"] for result in results) == ["created", "unchanged"]
    assert [result["exit_code"] for result in results] == [0, 0]
    assert json.loads(target.read_text(encoding="utf-8")) == value


def test_frozen_json_compare_and_create_is_cross_process_safe_for_conflicts(
    tmp_path: Path,
) -> None:
    first = {"identity": "first"}
    second = {"identity": "second"}
    results, target = _run_two_fresh_frozen_writers(tmp_path, first, second)

    created = [result for result in results if result.get("status") == "created"]
    refused = [result for result in results if result.get("error") == "FrozenSplitError"]
    assert len(created) == 1
    assert len(refused) == 1
    assert sorted(result["exit_code"] for result in results) == [0, 3]
    assert json.loads(target.read_text(encoding="utf-8")) == created[0]["value"]


def test_frozen_artifact_without_checkpoint_is_resumable(tmp_path: Path) -> None:
    artifact_path = tmp_path / "artifact.json"
    checkpoint_path = tmp_path / "checkpoint.json"
    artifact = {"predictions": [0.1, 0.2]}
    checkpoint = {"output_sha256": "a" * 64}

    assert cli._write_frozen_json(artifact_path, artifact) == "created"
    assert not checkpoint_path.exists()
    assert cli._write_frozen_json(artifact_path, artifact) == "unchanged"
    assert cli._write_frozen_json(checkpoint_path, checkpoint) == "created"
    assert json.loads(artifact_path.read_text(encoding="utf-8")) == artifact
    assert json.loads(checkpoint_path.read_text(encoding="utf-8")) == checkpoint
