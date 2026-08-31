from __future__ import annotations

from dataclasses import replace
import hashlib
import math
import io
import json
import multiprocessing
from pathlib import Path
import threading
import time

import numpy as np
import pandas as pd
import pytest

from src.task1 import cli as task1_cli
from src.task1 import experiments as experiment_module
from src.task1.cli import COMMANDS, build_parser
from src.task1.config import load_config
from src.task1.experiments import (
    CALIBRATION_YEAR,
    FINAL_YEAR,
    SELECTION_YEARS,
    ExperimentEngine,
    ExperimentIdentity,
    FitRequest,
    ModelCandidate,
    ModelOutput,
    OutcomeRequest,
    PermutedTargets,
    RunPayload,
    build_final_authorization,
    calibration_partition,
    cluster_bootstrap_metric_difference,
    development_fold_plan,
    fit_development_calibration,
    geographic_case_plan,
    publish_run,
    run_ablations,
    run_development,
    run_final_2024,
    run_geographic_cases,
    select_development_candidates,
)


HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
HEX_D = "d" * 64
HEX_E = "e" * 64


def _identity(*, input_sha256: str = HEX_D) -> ExperimentIdentity:
    return ExperimentIdentity(
        run_kind="development",
        config_sha256=HEX_A,
        config_file_sha256=HEX_B,
        source_tree_sha256=HEX_C,
        input_sha256=input_sha256,
        split_sha256=HEX_E,
    )


def _split_manifest() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for validation_year in (*SELECTION_YEARS, CALIBRATION_YEAR):
        case = f"target_{validation_year}"
        for year in range(2018, validation_year):
            rows.append(
                {
                    "protocol": "rolling_origin",
                    "case": case,
                    "row_id": f"fit-{case}-{year}",
                    "role": "fit",
                    "target_year": year,
                    "GLO_ID": f"lake-fit-{year}",
                    "BASIN": "Koshi",
                    "excluded_features": "",
                }
            )
        rows.append(
            {
                "protocol": "rolling_origin",
                "case": case,
                "row_id": f"eval-{case}",
                "role": "calibration" if validation_year == CALIBRATION_YEAR else "validation",
                "target_year": validation_year,
                "GLO_ID": f"lake-eval-{validation_year}",
                "BASIN": "Koshi",
                "excluded_features": "",
            }
        )
    return pd.DataFrame(rows)


def test_development_fold_plan_is_strict_and_stops_before_calibration() -> None:
    plan = development_fold_plan(_split_manifest())

    assert tuple(fold.validation_year for fold in plan) == SELECTION_YEARS
    for fold in plan:
        assert fold.train_target_years
        assert max(fold.train_target_years) < fold.validation_year
        assert fold.validation_target_years == (fold.validation_year,)
        assert CALIBRATION_YEAR not in fold.train_target_years
        assert FINAL_YEAR not in fold.train_target_years


def test_calibration_partition_is_exactly_2023_after_selection() -> None:
    train_ids, calibration_ids = calibration_partition(_split_manifest())

    rows = _split_manifest().set_index("row_id")
    assert set(rows.loc[list(train_ids), "target_year"]) == {2018, 2019, 2020, 2021, 2022}
    assert set(rows.loc[list(calibration_ids), "target_year"]) == {CALIBRATION_YEAR}
    assert set(train_ids).isdisjoint(calibration_ids)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda frame: frame.assign(
            role=np.where(frame["target_year"].eq(2022), "calibration", frame["role"])
        ),
        lambda frame: pd.concat(
            [
                frame,
                pd.DataFrame(
                    [
                        {
                            "protocol": "rolling_origin",
                            "case": "target_2023",
                            "row_id": "sealed",
                            "role": "calibration",
                            "target_year": 2024,
                            "GLO_ID": "lake-sealed",
                            "BASIN": "Koshi",
                            "excluded_features": "",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        ),
    ],
)
def test_calibration_partition_rejects_non_exact_year_membership(mutation) -> None:
    with pytest.raises(ValueError, match="exact 2023"):
        calibration_partition(mutation(_split_manifest()))


class _MustNotConvert:
    def __float__(self) -> float:  # pragma: no cover - failure path is the assertion
        raise AssertionError("non-selection metric value was touched")


def test_selection_macro_averages_2020_2022_without_touching_later_values() -> None:
    records: list[dict[str, object]] = []
    for candidate, values in {
        "complete": (0.30, 0.10, 0.20),
        "history": (0.15, 0.15, 0.15),
    }.items():
        for year, value in zip(SELECTION_YEARS, values, strict=True):
            records.append(
                {
                    "candidate_id": candidate,
                    "family": "ridge",
                    "task": "regression",
                    "feature_group": candidate,
                    "kernel": "",
                    "target_year": year,
                    "proportional_mae": value,
                    "proportional_rmse": value + 0.01,
                }
            )
        for year in (CALIBRATION_YEAR, FINAL_YEAR):
            records.append(
                {
                    "candidate_id": candidate,
                    "family": "ridge",
                    "task": "regression",
                    "feature_group": candidate,
                    "kernel": "",
                    "target_year": year,
                    "proportional_mae": _MustNotConvert(),
                    "proportional_rmse": _MustNotConvert(),
                }
            )

    selection = select_development_candidates(
        pd.DataFrame(records),
        regression_metrics=("proportional_mae", "proportional_rmse"),
        classification_metrics=("brier", "log_loss"),
        feature_group_order=("history", "history_physical", "complete"),
        primary_kernel="matern32",
        tie_tolerance=1.0e-12,
    )

    assert selection["selection_years"] == [2020, 2021, 2022]
    assert selection["selected"][0]["candidate_id"] == "history"
    assert selection["selected"][0]["macro_metrics"] == {
        "proportional_mae": pytest.approx(0.15),
        "proportional_rmse": pytest.approx(0.16),
    }


def test_selection_requires_every_candidate_in_each_selection_year() -> None:
    incomplete = pd.DataFrame(
        {
            "candidate_id": ["ridge-history", "ridge-history"],
            "family": ["ridge", "ridge"],
            "task": ["regression", "regression"],
            "feature_group": ["history", "history"],
            "kernel": ["", ""],
            "target_year": [2020, 2022],
            "proportional_mae": [0.1, 0.1],
            "proportional_rmse": [0.2, 0.2],
        }
    )
    with pytest.raises(ValueError, match="exact selection years"):
        select_development_candidates(
            incomplete,
            regression_metrics=("proportional_mae", "proportional_rmse"),
            classification_metrics=("brier", "log_loss"),
            feature_group_order=("history", "history_physical", "complete"),
            primary_kernel="matern32",
            tie_tolerance=1.0e-12,
        )


def _geographic_manifest() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "protocol": "unseen_lake",
                "case": "seed_7085",
                "row_id": "u-fit",
                "role": "fit",
                "target_year": 2021,
                "GLO_ID": "lake-train",
                "BASIN": "Koshi",
                "excluded_features": "",
            },
            {
                "protocol": "unseen_lake",
                "case": "seed_7085",
                "row_id": "u-cal",
                "role": "calibration",
                "target_year": 2023,
                "GLO_ID": "lake-train",
                "BASIN": "Koshi",
                "excluded_features": "",
            },
            {
                "protocol": "unseen_lake",
                "case": "seed_7085",
                "row_id": "u-held",
                "role": "held_out",
                "target_year": 2022,
                "GLO_ID": "lake-held",
                "BASIN": "Koshi",
                "excluded_features": "",
            },
            {
                "protocol": "leave_one_basin_out",
                "case": "Karnali",
                "row_id": "l-fit-a",
                "role": "fit",
                "target_year": 2021,
                "GLO_ID": "lake-a",
                "BASIN": "Koshi",
                "excluded_features": "BASIN",
            },
            {
                "protocol": "leave_one_basin_out",
                "case": "Karnali",
                "row_id": "l-fit-b",
                "role": "calibration",
                "target_year": 2023,
                "GLO_ID": "lake-b",
                "BASIN": "Gandaki",
                "excluded_features": "BASIN",
            },
            {
                "protocol": "leave_one_basin_out",
                "case": "Karnali",
                "row_id": "l-held",
                "role": "held_out",
                "target_year": 2022,
                "GLO_ID": "lake-c",
                "BASIN": "Karnali",
                "excluded_features": "BASIN",
            },
        ]
    )


def test_geographic_plans_exclude_held_lakes_and_basin_from_every_fit_stage() -> None:
    unseen = geographic_case_plan(_geographic_manifest(), "unseen_lake", "seed_7085")
    assert set(unseen.training_groups) == {"lake-train"}
    assert set(unseen.held_groups) == {"lake-held"}
    assert set(unseen.training_groups).isdisjoint(unseen.held_groups)

    lobo = geographic_case_plan(
        _geographic_manifest(), "leave_one_basin_out", "Karnali"
    )
    assert set(lobo.training_groups) == {"Gandaki", "Koshi"}
    assert lobo.held_groups == ("Karnali",)
    assert lobo.excluded_features == ("BASIN",)
    assert "BASIN" not in lobo.feature_spec("complete").columns


def _payload(identity: ExperimentIdentity) -> RunPayload:
    predictions = pd.DataFrame(
        {
            "row_id": ["r1", "r2"],
            "target_year": [2020, 2020],
            "candidate_id": ["tiny", "tiny"],
            "prediction": [0.1, 0.2],
            "actual": [0.0, 1.0],
        }
    )
    history = pd.DataFrame(
        {
            "candidate_id": ["tiny"],
            "record_index": [0],
            "status": ["complete"],
        }
    )
    return RunPayload(
        predictions=predictions,
        metrics={"rows": 2, "score": 0.5},
        training_history=history,
        manifest={"identity": identity.as_dict(), "purpose": "synthetic"},
    )


def test_partial_publication_resumes_from_snapshot_without_refitting(tmp_path: Path) -> None:
    final = tmp_path / "run"
    calls = 0

    def produce() -> RunPayload:
        nonlocal calls
        calls += 1
        return _payload(_identity())

    with pytest.raises(RuntimeError, match="injected after predictions"):
        publish_run(
            final,
            _identity(),
            produce,
            failure_injector=lambda phase: (_ for _ in ()).throw(
                RuntimeError("injected after predictions")
            )
            if phase == "predictions"
            else None,
        )

    assert not final.exists()
    assert calls == 1

    result = publish_run(
        final,
        _identity(),
        lambda: (_ for _ in ()).throw(AssertionError("refit occurred")),
    )
    assert result.status == "resumed"
    assert calls == 1
    assert {path.name for path in final.iterdir()} == {
        "manifest.json",
        "metrics.json",
        "predictions.csv",
        "training_history.csv",
    }


def test_crash_after_recovery_unlink_promotes_exact_stage_without_refit(
    tmp_path: Path,
) -> None:
    final = tmp_path / "run"
    calls = 0

    def produce() -> RunPayload:
        nonlocal calls
        calls += 1
        return _payload(_identity())

    with pytest.raises(RuntimeError, match="crash after recovery unlink"):
        publish_run(
            final,
            _identity(),
            produce,
            failure_injector=lambda phase: (_ for _ in ()).throw(
                RuntimeError("crash after recovery unlink")
            )
            if phase == "recovery_removed"
            else None,
        )

    staging = tmp_path / ".run.staging"
    assert not final.exists()
    assert {path.name for path in staging.iterdir()} == {
        "manifest.json",
        "metrics.json",
        "predictions.csv",
        "training_history.csv",
    }
    assert calls == 1

    result = publish_run(
        final,
        _identity(),
        lambda: (_ for _ in ()).throw(AssertionError("refit occurred")),
    )
    assert result.status == "resumed"
    assert calls == 1


def test_incomplete_staging_is_never_treated_as_final(tmp_path: Path) -> None:
    final = tmp_path / "run"
    staging = tmp_path / ".run.staging"
    staging.mkdir()
    (staging / "predictions.csv").write_text("row_id\nr1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="unrecoverable staging"):
        publish_run(final, _identity(), lambda: _payload(_identity()))
    assert not final.exists()


def test_identical_concurrent_requests_execute_once_and_reuse(tmp_path: Path) -> None:
    final = tmp_path / "run"
    counter_lock = threading.Lock()
    calls = 0
    results = []
    errors = []

    def produce() -> RunPayload:
        nonlocal calls
        with counter_lock:
            calls += 1
        time.sleep(0.05)
        return _payload(_identity())

    def invoke() -> None:
        try:
            results.append(publish_run(final, _identity(), produce))
        except BaseException as error:  # pragma: no cover - assertion reports it
            errors.append(error)

    threads = [threading.Thread(target=invoke) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert errors == []
    assert calls == 1
    assert sorted(result.status for result in results) == ["created", "reused"]
    assert len({result.manifest_sha256 for result in results}) == 1


def test_changed_identity_cannot_adopt_or_overwrite_final_run(tmp_path: Path) -> None:
    final = tmp_path / "run"
    first = publish_run(final, _identity(), lambda: _payload(_identity()))
    changed = replace(_identity(), input_sha256="f" * 64)

    with pytest.raises(RuntimeError, match="identity mismatch"):
        publish_run(final, changed, lambda: _payload(changed))

    assert hashlib.sha256((final / "manifest.json").read_bytes()).hexdigest() == first.manifest_sha256


def test_nonlinear_bootstrap_recomputes_rmse_inside_whole_lake_replicate() -> None:
    frame = pd.DataFrame(
        {
            "row_id": ["a1", "a2", "b1"],
            "GLO_ID": ["A", "A", "B"],
            "actual": [0.0, 0.0, 0.0],
            "model_a": [0.0, 2.0, 4.0],
            "model_b": [1.0, 1.0, 1.0],
        }
    )

    result = cluster_bootstrap_metric_difference(
        frame,
        cluster_column="GLO_ID",
        actual_column="actual",
        prediction_a_column="model_a",
        prediction_b_column="model_b",
        metric=lambda actual, predicted: float(
            np.sqrt(np.mean(np.square(predicted - actual)))
        ),
        replicates=20,
        seed=7085,
    )

    # Whole-lake resampling can draw AA, AB/BA, or BB. Recomputing nonlinear
    # RMSE gives exactly these hand-derived differences, unlike averaging row
    # loss differences through the linear Task 6 helper.
    expected_support = {
        round(np.sqrt(2.0) - 1.0, 12),
        round(np.sqrt(20.0 / 3.0) - 1.0, 12),
        3.0,
    }
    assert set(round(value, 12) for value in result["replicate_differences"]) <= expected_support
    assert result["metric_recomputed_per_replicate"] is True


def test_run_payload_manifest_identity_is_not_forgeable_by_payload(tmp_path: Path) -> None:
    final = tmp_path / "run"
    forged = _payload(_identity())
    forged.manifest["identity"] = replace(
        _identity(), input_sha256="f" * 64
    ).as_dict()

    with pytest.raises(ValueError, match="payload identity"):
        publish_run(final, _identity(), lambda: forged)
    assert not final.exists()


def _runner_manifest_and_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = _split_manifest()
    second_calibration = manifest.loc[manifest["row_id"].eq("eval-target_2023")].assign(
        row_id="eval-target_2023-b", GLO_ID="lake-eval-2023-b"
    )
    manifest = pd.concat([manifest, second_calibration], ignore_index=True)
    geographic_rows: list[dict[str, object]] = []
    geographic_cases = (
        ("unseen_lake", "seed_7085", (("u-train-a", "Koshi"), ("u-train-b", "Gandaki")), (("u-held", "Karnali"),)),
        ("leave_one_basin_out", "Karnali", (("l-koshi", "Koshi"), ("l-gandaki", "Gandaki")), (("l-held", "Karnali"),)),
    )
    for protocol, case, training_groups, held_groups in geographic_cases:
        excluded = "BASIN" if protocol == "leave_one_basin_out" else ""
        for lake, basin in training_groups:
            for year in range(2018, CALIBRATION_YEAR + 1):
                geographic_rows.append({"protocol": protocol, "case": case, "row_id": f"{protocol}-{lake}-{year}", "role": "calibration" if year == CALIBRATION_YEAR else "fit", "target_year": year, "GLO_ID": lake, "BASIN": basin, "excluded_features": excluded})
        for lake, basin in held_groups:
            for year in range(2020, CALIBRATION_YEAR + 1):
                geographic_rows.append({"protocol": protocol, "case": case, "row_id": f"{protocol}-{lake}-{year}", "role": "held_out", "target_year": year, "GLO_ID": lake, "BASIN": basin, "excluded_features": excluded})
    manifest = pd.concat([manifest, pd.DataFrame(geographic_rows)], ignore_index=True)
    final_rows: list[dict[str, object]] = []
    for year in range(2018, FINAL_YEAR):
        final_rows.append(
            {
                "protocol": "final_temporal",
                "case": "target_2024",
                "row_id": f"final-fit-{year}",
                "role": "fit",
                "target_year": year,
                "GLO_ID": f"final-lake-{year % 3}",
                "BASIN": ("Koshi", "Gandaki", "Karnali")[year % 3],
                "excluded_features": "",
            }
        )
    final_rows.append(
        {
            "protocol": "final_temporal",
            "case": "target_2024",
            "row_id": "final-held-2024",
            "role": "held_out",
            "target_year": FINAL_YEAR,
            "GLO_ID": "final-held-lake",
            "BASIN": "Koshi",
            "excluded_features": "",
        }
    )
    manifest = pd.concat([manifest, pd.DataFrame(final_rows)], ignore_index=True)
    identities = manifest.loc[:, ["row_id", "target_year", "GLO_ID", "BASIN"]].drop_duplicates(
        "row_id", keep="first"
    )
    feature_rows: list[dict[str, object]] = []
    outcome_rows: list[dict[str, object]] = []
    for index, row in identities.reset_index(drop=True).iterrows():
        year = int(row["target_year"])
        feature_rows.append(
            {
                **row.to_dict(),
                "log_area": 0.1 + index / 20.0,
                "log_perimeter": 0.2 + index / 30.0,
                "compactness": 0.5,
                "previous_log_change": (index % 5 - 2) / 20.0,
                "missing_previous_change": 0.0,
                "past_three_year_log_area_slope": (index % 3 - 1) / 100.0,
                "missing_past_three_year_log_area_slope": 0.0,
                "relative_area_uncertainty": 0.05,
            }
        )
        outcome_rows.append(
            {
                "row_id": row["row_id"],
                "target_year": year,
                "log_ratio": (index % 7 - 3) / 25.0,
                "expansion": (1 if str(row["row_id"]).endswith(("u-train-b-2023", "l-gandaki-2023")) else 0 if str(row["row_id"]).endswith(("u-train-a-2023", "l-koshi-2023")) else int(index % 2 == 0)),
            }
        )
    outcome_frame = pd.DataFrame(outcome_rows)
    outcome_frame["clear_direction"] = outcome_frame["expansion"].astype(float)
    return manifest, pd.DataFrame(feature_rows), outcome_frame


class _RecordingOutcomeReader:
    def __init__(self, outcomes: pd.DataFrame) -> None:
        self.outcomes = outcomes.set_index("row_id", drop=False)
        self.final_open_count = 0
        source = outcomes.reset_index(drop=True)
        self._source_bytes = source.to_csv(index=False).encode("utf-8")
        self.store = experiment_module.OutcomeStore(
            source.loc[
                source["target_year"].lt(FINAL_YEAR)
            ].reset_index(drop=True),
            final_source_opener=self._open_final_source,
            expected_source_sha256=hashlib.sha256(
                self._source_bytes
            ).hexdigest(),
            source_rows=source,
        )
        self.requests = self.store.development_requests

    def _open_final_source(self):
        self.final_open_count += 1
        return io.BytesIO(self._source_bytes)

    def __call__(self, request: OutcomeRequest) -> pd.DataFrame:
        return self.store.read_development(request)


def _tiny_executor(request: FitRequest) -> ModelOutput:
    assert {"log_ratio", "expansion"}.isdisjoint(request.evaluation_features.columns)
    signal = request.evaluation_features["log_area"].to_numpy(dtype=float)
    if request.candidate.task == "regression":
        prediction = 0.02 * signal
        scale = np.full(len(signal), 0.25)
    else:
        prediction = np.clip(0.25 + 0.1 * signal, 0.05, 0.95)
        scale = None
    return ModelOutput(
        row_ids=tuple(request.evaluation_features["row_id"].astype(str)),
        predictions=tuple(float(value) for value in prediction),
        scales=None if scale is None else tuple(float(value) for value in scale),
        training_history=({"status": "complete", "rows": len(request.training_features)},),
        metadata={"executor": "synthetic"},
    )


def _runner_engine(
    reader: _RecordingOutcomeReader, *, contaminated: bool = False
) -> ExperimentEngine:
    manifest, features, _ = _runner_manifest_and_frames()
    if contaminated:
        features = features.assign(log_ratio=0.0)
    return ExperimentEngine(
        manifest=manifest,
        features=features,
        outcome_reader=reader.store.read_development,
        outcomes=reader.store,
        executor=_tiny_executor,
        candidates=(
            ModelCandidate("ridge-history", "regression", "ridge", "history"),
            ModelCandidate("logistic-history", "classification", "logistic", "history"),
        ),
        input_sha256=experiment_module._feature_projection_sha256(features),
        split_sha256=HEX_E,
        source_tree_sha256=HEX_C,
    )


def _engine_with_reader(
    engine: ExperimentEngine, reader: _RecordingOutcomeReader, **changes
) -> ExperimentEngine:
    return replace(
        engine, outcome_reader=reader.store.read_development,
        outcomes=reader.store, **changes
    )


def _runner_config():
    return load_config(Path("configs/task1.yaml"))


def _cross_process_publish_worker(
    final_path: str,
    role: str,
    ready,
    release,
    lock_attempted,
    result_queue,
) -> None:
    experiment_module._LOCK_TIMEOUT_SECONDS = 0.15
    real_process_lock = experiment_module._process_lock
    if lock_attempted is not None:
        def observed_process_lock(path, *args, **kwargs):
            lock_attempted.set()
            return real_process_lock(path, *args, **kwargs)

        experiment_module._process_lock = observed_process_lock
    calls = 0

    def produce() -> RunPayload:
        nonlocal calls
        calls += 1
        if role != "holder":
            raise AssertionError("waiting process executed a second producer")
        ready.set()
        if not release.wait(15):
            raise RuntimeError("test holder was not released")
        return _payload(_identity())

    try:
        result = publish_run(Path(final_path), _identity(), produce)
        result_queue.put((role, "ok", result.status, calls))
    except BaseException as error:
        result_queue.put(
            (role, "error", type(error).__name__, str(error), calls)
        )


def _cross_process_final_worker(
    workspace: str,
    calibration_dir: str,
    authorization_path: str,
    role: str,
    ready,
    release,
    lock_attempted,
    result_queue,
) -> None:
    experiment_module._LOCK_TIMEOUT_SECONDS = 0.15
    real_process_lock = experiment_module._process_lock
    if lock_attempted is not None:
        def observed_process_lock(path, *args, **kwargs):
            lock_attempted.set()
            return real_process_lock(path, *args, **kwargs)

        experiment_module._process_lock = observed_process_lock
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)

    def hold_after_claim(phase: str) -> None:
        if role == "holder" and phase == "after_final_outcome_claim":
            ready.set()
            if not release.wait(15):
                raise RuntimeError("test final holder was not released")

    try:
        result = run_final_2024(
            _runner_config(),
            Path(calibration_dir),
            engine=replace(
                _runner_engine(reader),
                source_tree_sha256=experiment_module.source_tree_sha256(
                    Path(workspace)
                ),
            ),
            workspace=Path(workspace),
            config_path=Path("configs/task1.yaml"),
            authorization_path=Path(authorization_path),
            failure_injector=hold_after_claim,
        )
        result_queue.put(
            (role, "ok", result.status, reader.final_open_count)
        )
    except BaseException as error:
        result_queue.put(
            (
                role,
                "error",
                type(error).__name__,
                str(error),
                reader.final_open_count,
            )
        )


def _hold_process_lock(lock_path: str, ready, release) -> None:
    with experiment_module._process_lock(Path(lock_path)):
        ready.set()
        if not release.wait(15):
            raise RuntimeError("test process lock holder was not released")


def _crash_with_process_lock(lock_path: str, ready) -> None:
    import os

    with experiment_module._process_lock(Path(lock_path)):
        ready.set()
        os._exit(23)


def _release_and_join_processes(release, *processes) -> None:
    release.set()
    for process in processes:
        process.join(timeout=15)
    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)


def test_publish_run_requests_unbounded_process_lock_for_producer_serialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[float | None | str] = []

    class RecordingLock:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    def recording_process_lock(
        path: Path, *, timeout_seconds: float | None | str = "omitted"
    ) -> RecordingLock:
        observed.append(timeout_seconds)
        return RecordingLock()

    monkeypatch.setattr(
        experiment_module, "_process_lock", recording_process_lock
    )
    result = publish_run(
        tmp_path / "unit-run", _identity(), lambda: _payload(_identity())
    )

    assert result.status == "created"
    assert observed == [None]


def test_identical_process_publishers_wait_past_bounded_default_and_reuse(
    tmp_path: Path,
) -> None:
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    attempted = context.Event()
    result_queue = context.Queue()
    final = tmp_path / "process-run"
    holder = context.Process(
        target=_cross_process_publish_worker,
        args=(str(final), "holder", ready, release, None, result_queue),
    )
    waiter = context.Process(
        target=_cross_process_publish_worker,
        args=(str(final), "waiter", ready, release, attempted, result_queue),
    )
    holder.start()
    assert ready.wait(15)
    waiter.start()
    assert attempted.wait(15)
    try:
        waiter.join(timeout=0.4)
        assert waiter.is_alive(), "waiter stopped before producer publication"
    finally:
        _release_and_join_processes(release, holder, waiter)

    assert holder.exitcode == 0
    assert waiter.exitcode == 0
    records = sorted(result_queue.get(timeout=5) for _ in range(2))
    assert records == [
        ("holder", "ok", "created", 1),
        ("waiter", "ok", "reused", 0),
    ]


def test_final_process_waiter_reuses_without_new_marker_or_claim(
    tmp_path: Path,
) -> None:
    engine, development_dir, calibration_dir, _ = _development_and_calibration(
        tmp_path
    )
    authorization = build_final_authorization(
        _runner_config(),
        development_dir,
        calibration_dir,
        engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic cross-process final",
    )
    authorization_path = tmp_path / "cross-process-authorization.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    attempted = context.Event()
    result_queue = context.Queue()
    common = (
        str(tmp_path),
        str(calibration_dir),
        str(authorization_path),
    )
    holder = context.Process(
        target=_cross_process_final_worker,
        args=(*common, "holder", ready, release, None, result_queue),
    )
    waiter = context.Process(
        target=_cross_process_final_worker,
        args=(*common, "waiter", ready, release, attempted, result_queue),
    )
    holder.start()
    assert ready.wait(15)
    root = tmp_path / "artifacts" / "task1"
    marker = root / "final_2024_outcome_open_attempt.json"
    claim = root / "final_2024_outcome_open_claim.json"
    before = {
        marker.name: hashlib.sha256(marker.read_bytes()).hexdigest(),
        claim.name: hashlib.sha256(claim.read_bytes()).hexdigest(),
    }
    waiter.start()
    assert attempted.wait(15)
    try:
        waiter.join(timeout=0.4)
        assert waiter.is_alive(), "final waiter timed out before publication"
    finally:
        _release_and_join_processes(release, holder, waiter)

    assert holder.exitcode == 0
    assert waiter.exitcode == 0
    records = sorted(result_queue.get(timeout=5) for _ in range(2))
    assert records == [
        ("holder", "ok", "created", 1),
        ("waiter", "ok", "reused", 0),
    ]
    after = {
        marker.name: hashlib.sha256(marker.read_bytes()).hexdigest(),
        claim.name: hashlib.sha256(claim.read_bytes()).hexdigest(),
    }
    assert after == before
    assert sorted(path.name for path in root.glob("final_2024_outcome_open_*")) == [
        "final_2024_outcome_open_attempt.json",
        "final_2024_outcome_open_claim.json",
    ]


def test_process_lock_retains_bounded_timeout_for_diagnostic_callers(
    tmp_path: Path,
) -> None:
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    lock_path = tmp_path / "bounded.lock"
    holder = context.Process(
        target=_hold_process_lock, args=(str(lock_path), ready, release)
    )
    holder.start()
    assert ready.wait(15)
    try:
        with pytest.raises(TimeoutError, match="timed out locking run target"):
            with experiment_module._process_lock(
                lock_path, timeout_seconds=0.05
            ):
                raise AssertionError("bounded contender acquired a held lock")
    finally:
        _release_and_join_processes(release, holder)
    assert holder.exitcode == 0


def test_process_death_releases_os_publication_lock(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    lock_path = tmp_path / "crash-release.lock"
    crasher = context.Process(
        target=_crash_with_process_lock, args=(str(lock_path), ready)
    )
    crasher.start()
    assert ready.wait(15)
    crasher.join(timeout=15)
    if crasher.is_alive():
        crasher.terminate()
        crasher.join(timeout=5)
    assert crasher.exitcode == 23

    with experiment_module._process_lock(lock_path, timeout_seconds=0.5):
        pass


def test_real_default_executor_runs_all_five_public_runners(
    tmp_path: Path,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    engine = replace(
        _runner_engine(reader),
        source_tree_sha256=experiment_module.source_tree_sha256(tmp_path),
        executor=experiment_module._default_execute,
        candidates=(
            ModelCandidate(
                "persistence-history", "regression", "persistence", "history"
            ),
            ModelCandidate(
                "prevalence-history", "classification", "prevalence", "history"
            ),
        ),
    )
    config = _runner_config()
    config_path = Path("configs/task1.yaml")
    development = run_development(
        config,
        engine=engine,
        workspace=tmp_path,
        config_path=config_path,
    )
    calibration = fit_development_calibration(
        development.directory,
        config=config,
        engine=engine,
        workspace=tmp_path,
        config_path=config_path,
    )
    geographic = run_geographic_cases(
        config,
        engine=engine,
        workspace=tmp_path,
        config_path=config_path,
    )
    ablations = run_ablations(
        config,
        engine=engine,
        workspace=tmp_path,
        config_path=config_path,
    )
    authorization = build_final_authorization(
        config,
        development.directory,
        calibration.directory,
        engine,
        config_path=config_path,
        approval_scope="synthetic real-executor entry test",
    )
    authorization_path = tmp_path / "real-executor-authorization.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    final = run_final_2024(
        config,
        calibration.directory,
        engine=engine,
        workspace=tmp_path,
        config_path=config_path,
        authorization_path=authorization_path,
    )
    expected_files = {
        "predictions.csv",
        "metrics.json",
        "manifest.json",
        "training_history.csv",
    }
    for result in (development, calibration, geographic, ablations, final):
        assert {path.name for path in result.directory.iterdir()} == expected_files
        assert result.status == "created"
    assert reader.final_open_count == 1


def test_experiment_engine_rejects_outcomes_embedded_in_feature_rows() -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    with pytest.raises(ValueError, match="feature table contains outcome"):
        _runner_engine(_RecordingOutcomeReader(outcomes), contaminated=True)


def test_engine_rejects_development_reader_divergent_from_bound_store() -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    engine = _runner_engine(reader)

    def divergent(request: OutcomeRequest) -> pd.DataFrame:
        frame = reader.store.read_development(request)
        frame = frame.copy()
        frame[request.columns[0]] = 0.0
        return frame

    with pytest.raises(ValueError, match="bound OutcomeStore"):
        replace(engine, outcome_reader=divergent)


def test_run_development_reads_only_2020_2022_outcomes_and_freezes_selection(
    tmp_path: Path,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    result = run_development(
        _runner_config(),
        engine=_runner_engine(reader),
        workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )
    assert result.status == "created"
    assert reader.requests
    assert max(year for request in reader.requests for year in request.target_years) <= 2022
    manifest = json.loads((result.directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["selection"]["selection_years"] == [2020, 2021, 2022]
    assert {item["family"] for item in manifest["selection"]["selected"]} == {
        "ridge",
        "logistic",
    }


def test_xgboost_iterations_freeze_at_median_and_reach_all_post_selection_fits(
    tmp_path: Path,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    observed_fixed: list[tuple[str, str, tuple[int, ...], int]] = []

    def executor(request: FitRequest) -> ModelOutput:
        output = _tiny_executor(request)
        if request.candidate.family != "xgboost":
            return output
        years = tuple(
            sorted(
                int(value)
                for value in request.evaluation_features["target_year"].unique()
            )
        )
        if request.frozen_iteration_count is not None:
            observed_fixed.append(
                (
                    request.protocol,
                    request.case,
                    years,
                    request.frozen_iteration_count,
                )
            )
            return output
        assert len(years) == 1 and years[0] in SELECTION_YEARS
        return replace(
            output,
            metadata={
                "best_iteration_plus_one": {2020: 3, 2021: 9, 2022: 6}[years[0]]
            },
        )

    engine = replace(
        _runner_engine(reader),
        source_tree_sha256=experiment_module.source_tree_sha256(tmp_path),
        executor=executor,
        candidates=(
            ModelCandidate(
                "xgb-history",
                "regression",
                "xgboost",
                "history",
                hyperparameter_id="depth2-learning_rate0.03",
            ),
            ModelCandidate(
                "logistic-history", "classification", "logistic", "history"
            ),
        ),
    )
    development = run_development(
        _runner_config(),
        engine=engine,
        workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )
    manifest = json.loads(
        (development.directory / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["selection"]["fixed_iteration_counts"] == {
        "xgb-history": 6
    }

    calibration = fit_development_calibration(
        development.directory,
        config=_runner_config(),
        engine=engine,
        workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )
    assert observed_fixed == [
        ("rolling_origin", "target_2023", (2023,), 6)
    ]

    authorization = build_final_authorization(
        _runner_config(),
        development.directory,
        calibration.directory,
        engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic fixed-iteration contract test",
    )
    authorization_path = tmp_path / "xgb-final-authorization.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    run_final_2024(
        _runner_config(),
        calibration.directory,
        engine=engine,
        workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
        authorization_path=authorization_path,
    )
    run_geographic_cases(
        _runner_config(),
        engine=engine,
        workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )
    assert observed_fixed == [
        ("rolling_origin", "target_2023", (2023,), 6),
        ("final_temporal", "target_2024", (2024,), 6),
        ("unseen_lake", "seed_7085", (2023,), 6),
        ("unseen_lake", "seed_7085", (2020, 2021, 2022, 2023), 6),
        ("leave_one_basin_out", "Karnali", (2023,), 6),
        (
            "leave_one_basin_out",
            "Karnali",
            (2020, 2021, 2022, 2023),
            6,
        ),
    ]


def test_calibration_reads_exact_2023_only_after_complete_development(
    tmp_path: Path,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    engine = _runner_engine(reader)
    development = run_development(
        _runner_config(), engine=engine, workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )
    reader.requests.clear()
    calibrated = fit_development_calibration(
        development.directory, config=_runner_config(), engine=engine,
        workspace=tmp_path, config_path=Path("configs/task1.yaml"),
    )
    calibration_requests = [
        request for request in reader.requests if CALIBRATION_YEAR in request.target_years
    ]
    assert calibration_requests
    assert max(year for request in reader.requests for year in request.target_years) <= 2023
    assert all(set(request.target_years) == {CALIBRATION_YEAR} for request in calibration_requests)
    manifest = json.loads((calibrated.directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["calibration"]["target_year"] == CALIBRATION_YEAR
    assert len(manifest["calibration"]["row_ids_sha256"]) == 64


def test_incomplete_development_refuses_calibration_before_outcome_access(
    tmp_path: Path,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    incomplete = tmp_path / "incomplete-development"
    incomplete.mkdir()
    (incomplete / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="complete development"):
        fit_development_calibration(
            incomplete, config=_runner_config(), engine=_runner_engine(reader),
            workspace=tmp_path, config_path=Path("configs/task1.yaml"),
        )
    assert reader.requests == []


def _development_and_calibration(
    tmp_path: Path,
) -> tuple[ExperimentEngine, Path, Path, pd.DataFrame]:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    engine = replace(
        _runner_engine(reader),
        source_tree_sha256=experiment_module.source_tree_sha256(tmp_path),
    )
    development = run_development(
        _runner_config(), engine=engine, workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )
    calibration = fit_development_calibration(
        development.directory, config=_runner_config(), engine=engine,
        workspace=tmp_path, config_path=Path("configs/task1.yaml"),
    )
    return engine, development.directory, calibration.directory, outcomes


def _assert_no_final_transition_side_effects(workspace: Path) -> None:
    root = workspace / "artifacts" / "task1"
    assert not (root / "final_2024_outcome_open_attempt.json").exists()
    assert not (root / "final_2024_outcome_open_claim.json").exists()
    assert not (root / ".final_2024.staging").exists()
    assert not (root / "final_2024").exists()


def test_public_final_rejects_stale_live_source_before_any_final_side_effect(
    tmp_path: Path,
) -> None:
    engine, development_dir, calibration_dir, outcomes = _development_and_calibration(
        tmp_path
    )
    authorization = build_final_authorization(
        _runner_config(), development_dir, calibration_dir, engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic stale public engine",
    )
    authorization_path = tmp_path / "stale-public-authorization.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    drift = tmp_path / "src/reporting/example.py"
    drift.parent.mkdir(parents=True)
    drift.write_text("VALUE = 1\n", encoding="utf-8")
    reader = _RecordingOutcomeReader(outcomes)
    fit_requests: list[FitRequest] = []

    def recording_executor(request: FitRequest) -> ModelOutput:
        fit_requests.append(request)
        return _tiny_executor(request)

    stale_engine = _engine_with_reader(engine, reader, executor=recording_executor)
    with pytest.raises(RuntimeError, match="authored source tree"):
        run_final_2024(
            _runner_config(), calibration_dir, engine=stale_engine,
            workspace=tmp_path, config_path=Path("configs/task1.yaml"),
            authorization_path=authorization_path,
        )

    assert fit_requests == []
    assert reader.requests == []
    assert reader.final_open_count == 0
    _assert_no_final_transition_side_effects(tmp_path)


@pytest.mark.parametrize(
    ("field", "replacement"),
    (("one_open", 1), ("target_year", 2024.0)),
)
def test_final_rejects_json_scalar_type_alias_before_any_side_effect(
    tmp_path: Path,
    field: str,
    replacement: object,
) -> None:
    engine, development_dir, calibration_dir, outcomes = _development_and_calibration(
        tmp_path
    )
    authorization = build_final_authorization(
        _runner_config(), development_dir, calibration_dir, engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic strict JSON final",
    )
    authorization[field] = replacement
    authorization_path = tmp_path / f"strict-json-{field}.json"
    original = json.dumps(authorization, separators=(",", ":")).encode("utf-8")
    authorization_path.write_bytes(original)
    reader = _RecordingOutcomeReader(outcomes)
    fit_requests: list[FitRequest] = []

    def recording_executor(request: FitRequest) -> ModelOutput:
        fit_requests.append(request)
        return _tiny_executor(request)

    strict_engine = _engine_with_reader(engine, reader, executor=recording_executor)
    with pytest.raises(RuntimeError, match="authorization identity or scope mismatch"):
        run_final_2024(
            _runner_config(), calibration_dir, engine=strict_engine,
            workspace=tmp_path, config_path=Path("configs/task1.yaml"),
            authorization_path=authorization_path,
        )

    assert authorization_path.read_bytes() == original
    assert fit_requests == []
    assert reader.requests == []
    assert reader.final_open_count == 0
    _assert_no_final_transition_side_effects(tmp_path)

def test_final_refuses_missing_authorization_without_opening_any_outcome(
    tmp_path: Path,
) -> None:
    engine, _, calibration_dir, outcomes = _development_and_calibration(tmp_path)
    reader = _RecordingOutcomeReader(outcomes)
    with pytest.raises(RuntimeError, match="authorization"):
        run_final_2024(
            _runner_config(), calibration_dir,
            engine=_engine_with_reader(engine, reader), workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
        )
    assert reader.requests == []


def test_final_opens_2024_once_and_exact_rerun_reuses_without_outcome_access(
    tmp_path: Path,
) -> None:
    engine, development_dir, calibration_dir, outcomes = _development_and_calibration(
        tmp_path
    )
    authorization = build_final_authorization(
        _runner_config(), development_dir, calibration_dir, engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic Task 8 contract test",
    )
    authorization_path = tmp_path / "final-authorization.json"
    authorization_path.write_text(json.dumps(authorization, sort_keys=True), encoding="utf-8")
    first_reader = _RecordingOutcomeReader(outcomes)
    first = run_final_2024(
        _runner_config(), calibration_dir,
        engine=_engine_with_reader(engine, first_reader), workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
        authorization_path=authorization_path,
    )
    assert first_reader.final_open_count == 1
    first_bytes = {
        path.name: path.read_bytes() for path in first.directory.iterdir() if path.is_file()
    }
    second_reader = _RecordingOutcomeReader(outcomes)
    second = run_final_2024(
        _runner_config(), calibration_dir,
        engine=_engine_with_reader(engine, second_reader), workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
        authorization_path=authorization_path,
    )
    assert second.status == "reused"
    assert second_reader.requests == []
    assert second_reader.final_open_count == 0
    assert {
        path.name: path.read_bytes() for path in second.directory.iterdir() if path.is_file()
    } == first_bytes


def test_final_crash_after_attempt_marker_fails_closed_without_second_attempt(
    tmp_path: Path,
) -> None:
    engine, development_dir, calibration_dir, outcomes = _development_and_calibration(
        tmp_path
    )
    authorization = build_final_authorization(
        _runner_config(), development_dir, calibration_dir, engine,
        config_path=Path("configs/task1.yaml"), approval_scope="synthetic crash seam",
    )
    authorization_path = tmp_path / "final-authorization.json"
    authorization_path.write_text(json.dumps(authorization, sort_keys=True), encoding="utf-8")
    first_reader = _RecordingOutcomeReader(outcomes)
    with pytest.raises(RuntimeError, match="crash before outcome read"):
        run_final_2024(
            _runner_config(), calibration_dir,
            engine=_engine_with_reader(engine, first_reader), workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
            authorization_path=authorization_path,
            failure_injector=lambda phase: (_ for _ in ()).throw(
                RuntimeError("crash before outcome read")
            ) if phase == "after_final_attempt_marker" else None,
        )
    assert first_reader.final_open_count == 0
    attempt_marker = tmp_path / "artifacts" / "task1" / "final_2024_outcome_open_attempt.json"
    assert attempt_marker.is_file()
    assert not (
        tmp_path / "artifacts" / "task1" / "final_2024_outcome_open_claim.json"
    ).exists()
    second_reader = _RecordingOutcomeReader(outcomes)
    with pytest.raises(RuntimeError, match="ambiguous prior outcome-open attempt"):
        run_final_2024(
            _runner_config(), calibration_dir,
            engine=_engine_with_reader(engine, second_reader), workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
            authorization_path=authorization_path,
        )
    assert second_reader.final_open_count == 0


def test_final_crash_after_claim_before_open_fails_closed(
    tmp_path: Path,
) -> None:
    engine, development_dir, calibration_dir, outcomes = (
        _development_and_calibration(tmp_path)
    )
    authorization = build_final_authorization(
        _runner_config(),
        development_dir,
        calibration_dir,
        engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic post-claim crash",
    )
    authorization_path = tmp_path / "final-authorization.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    first_reader = _RecordingOutcomeReader(outcomes)
    with pytest.raises(RuntimeError, match="crash after durable claim"):
        run_final_2024(
            _runner_config(),
            calibration_dir,
            engine=_engine_with_reader(engine, first_reader),
            workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
            authorization_path=authorization_path,
            failure_injector=lambda phase: (_ for _ in ()).throw(
                RuntimeError("crash after durable claim")
            )
            if phase == "after_final_outcome_claim"
            else None,
        )
    assert first_reader.final_open_count == 0
    root = tmp_path / "artifacts" / "task1"
    assert (root / "final_2024_outcome_open_attempt.json").is_file()
    assert (root / "final_2024_outcome_open_claim.json").is_file()

    second_reader = _RecordingOutcomeReader(outcomes)
    with pytest.raises(RuntimeError, match="ambiguous prior outcome-open attempt"):
        run_final_2024(
            _runner_config(),
            calibration_dir,
            engine=_engine_with_reader(engine, second_reader),
            workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
            authorization_path=authorization_path,
        )
    assert second_reader.final_open_count == 0

def test_final_crash_after_open_before_publish_fails_closed(
    tmp_path: Path,
) -> None:
    engine, development_dir, calibration_dir, outcomes = (
        _development_and_calibration(tmp_path)
    )
    authorization = build_final_authorization(
        _runner_config(),
        development_dir,
        calibration_dir,
        engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic post-open crash",
    )
    authorization_path = tmp_path / "final-authorization.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    first_reader = _RecordingOutcomeReader(outcomes)
    with pytest.raises(RuntimeError, match="crash after sealed open"):
        run_final_2024(
            _runner_config(),
            calibration_dir,
            engine=_engine_with_reader(engine, first_reader),
            workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
            authorization_path=authorization_path,
            failure_injector=lambda phase: (_ for _ in ()).throw(
                RuntimeError("crash after sealed open")
            )
            if phase == "after_final_outcome_open"
            else None,
        )
    assert first_reader.final_open_count == 1
    root = tmp_path / "artifacts" / "task1"
    assert (root / "final_2024_outcome_open_attempt.json").is_file()
    assert (root / "final_2024_outcome_open_claim.json").is_file()
    assert not (root / "final_2024").exists()

    second_reader = _RecordingOutcomeReader(outcomes)
    with pytest.raises(RuntimeError, match="ambiguous prior outcome-open attempt"):
        run_final_2024(
            _runner_config(),
            calibration_dir,
            engine=_engine_with_reader(engine, second_reader),
            workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
            authorization_path=authorization_path,
        )
    assert second_reader.final_open_count == 0

@pytest.mark.parametrize(
    "runner_name",
    ["development", "calibration", "final", "geographic", "ablations"],
)
@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("features", "primary feature identity changed"),
        ("manifest", "primary manifest identity changed"),
        ("outcomes", "development outcome identity changed"),
    ],
)
def test_all_public_runners_reject_mutated_primary_snapshots_before_side_effects(
    tmp_path: Path,
    runner_name: str,
    mutation: str,
    message: str,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    fit_requests: list[FitRequest] = []

    def recording_executor(request: FitRequest) -> ModelOutput:
        fit_requests.append(request)
        return _tiny_executor(request)

    engine = replace(
        _runner_engine(reader),
        executor=recording_executor,
        candidates=(
            ModelCandidate(
                "ridge-history", "regression", "ridge", "history"
            ),
        ),
    )
    config = _runner_config()
    development_dir: Path | None = None
    calibration_dir: Path | None = None
    authorization_path: Path | None = None
    if runner_name in {"calibration", "final"}:
        development = run_development(
            config,
            engine=engine,
            workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
        )
        development_dir = development.directory
    if runner_name == "final":
        assert development_dir is not None
        calibration = fit_development_calibration(
            development_dir,
            config=config,
            engine=engine,
            workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
        )
        calibration_dir = calibration.directory
        authorization = build_final_authorization(
            config,
            development_dir,
            calibration_dir,
            engine,
            config_path=Path("configs/task1.yaml"),
            approval_scope="synthetic central preflight",
        )
        authorization_path = tmp_path / "central-preflight-authorization.json"
        authorization_path.write_text(
            json.dumps(authorization, sort_keys=True), encoding="utf-8"
        )

    reader.requests.clear()
    fit_requests.clear()
    if mutation == "features":
        engine.features.loc[0, "log_area"] = (
            float(engine.features.loc[0, "log_area"]) + 100.0
        )
    elif mutation == "manifest":
        changed = engine.manifest.index[
            engine.manifest["protocol"].eq("rolling_origin")
            & engine.manifest["role"].eq("validation")
        ][0]
        engine.manifest.loc[changed, "BASIN"] = "ChangedBasin"
    else:
        engine.outcomes._development.loc[0, "log_ratio"] = (
            float(engine.outcomes._development.loc[0, "log_ratio"]) + 100.0
        )

    def workspace_state() -> tuple[tuple[str, bool, str | None], ...]:
        rows: list[tuple[str, bool, str | None]] = []
        for path in sorted(tmp_path.rglob("*"), key=lambda item: item.as_posix()):
            rows.append(
                (
                    path.relative_to(tmp_path).as_posix(),
                    path.is_dir(),
                    None
                    if path.is_dir()
                    else hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        return tuple(rows)

    before = workspace_state()
    with pytest.raises(RuntimeError, match=message):
        if runner_name == "development":
            run_development(
                config,
                engine=engine,
                workspace=tmp_path,
                config_path=Path("configs/task1.yaml"),
            )
        elif runner_name == "calibration":
            assert development_dir is not None
            fit_development_calibration(
                development_dir,
                config=config,
                engine=engine,
                workspace=tmp_path,
                config_path=Path("configs/task1.yaml"),
            )
        elif runner_name == "final":
            assert calibration_dir is not None
            assert authorization_path is not None
            run_final_2024(
                config,
                calibration_dir,
                engine=engine,
                workspace=tmp_path,
                config_path=Path("configs/task1.yaml"),
                authorization_path=authorization_path,
            )
        elif runner_name == "geographic":
            run_geographic_cases(
                config,
                engine=engine,
                workspace=tmp_path,
                config_path=Path("configs/task1.yaml"),
            )
        else:
            run_ablations(
                config,
                engine=engine,
                workspace=tmp_path,
                config_path=Path("configs/task1.yaml"),
            )
    assert reader.requests == []
    assert fit_requests == []
    assert workspace_state() == before

@pytest.mark.parametrize(
    "runner_name",
    ["development", "calibration", "final", "geographic", "ablations"],
)
def test_all_public_runners_consume_only_returned_preflight_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner_name: str,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    fit_requests: list[FitRequest] = []

    def recording_executor(request: FitRequest) -> ModelOutput:
        fit_requests.append(request)
        return _tiny_executor(request)

    engine = replace(
        _runner_engine(reader),
        source_tree_sha256=experiment_module.source_tree_sha256(tmp_path),
        executor=recording_executor,
        candidates=(
            ModelCandidate(
                "ridge-history", "regression", "ridge", "history"
            ),
        ),
    )
    config = _runner_config()
    config_path = Path("configs/task1.yaml")
    development_dir: Path | None = None
    calibration_dir: Path | None = None
    authorization_path: Path | None = None
    if runner_name in {"calibration", "final"}:
        development = run_development(
            config,
            engine=engine,
            workspace=tmp_path,
            config_path=config_path,
        )
        development_dir = development.directory
    if runner_name == "final":
        assert development_dir is not None
        calibration = fit_development_calibration(
            development_dir,
            config=config,
            engine=engine,
            workspace=tmp_path,
            config_path=config_path,
        )
        calibration_dir = calibration.directory
        authorization = build_final_authorization(
            config,
            development_dir,
            calibration_dir,
            engine,
            config_path=config_path,
            approval_scope="synthetic returned-snapshot contract",
        )
        authorization_path = tmp_path / "returned-snapshot-authorization.json"
        authorization_path.write_text(
            json.dumps(authorization, sort_keys=True), encoding="utf-8"
        )

    fit_requests.clear()
    reader.requests.clear()
    real_preflight = experiment_module._engine_or_fail
    returned_snapshots: list[ExperimentEngine] = []
    poisoned = False

    def snapshot_then_poison(
        candidate_engine: ExperimentEngine | None,
    ) -> ExperimentEngine:
        nonlocal poisoned
        snapshot = real_preflight(candidate_engine)
        returned_snapshots.append(snapshot)
        if candidate_engine is engine and not poisoned:
            poisoned = True
            engine.features["log_area"] = 999.0
            engine.manifest["role"] = "poisoned"
            engine.outcomes._development["log_ratio"] = 999.0
        return snapshot

    monkeypatch.setattr(experiment_module, "_engine_or_fail", snapshot_then_poison)
    if runner_name == "development":
        result = run_development(
            config, engine=engine, workspace=tmp_path, config_path=config_path
        )
    elif runner_name == "calibration":
        assert development_dir is not None
        result = fit_development_calibration(
            development_dir,
            config=config,
            engine=engine,
            workspace=tmp_path,
            config_path=config_path,
        )
    elif runner_name == "final":
        assert calibration_dir is not None
        assert authorization_path is not None
        result = run_final_2024(
            config,
            calibration_dir,
            engine=engine,
            workspace=tmp_path,
            config_path=config_path,
            authorization_path=authorization_path,
        )
    elif runner_name == "geographic":
        result = run_geographic_cases(
            config, engine=engine, workspace=tmp_path, config_path=config_path
        )
    else:
        result = run_ablations(
            config, engine=engine, workspace=tmp_path, config_path=config_path
        )

    assert poisoned is True
    assert result.status == "created"
    assert returned_snapshots
    assert all(snapshot is not engine for snapshot in returned_snapshots)
    assert all(
        "poisoned" not in set(snapshot.manifest["role"])
        for snapshot in returned_snapshots
    )
    assert all(
        float(snapshot.features["log_area"].max()) < 999.0
        for snapshot in returned_snapshots
    )
    assert all(
        float(snapshot.outcomes._development["log_ratio"].abs().max()) < 999.0
        for snapshot in returned_snapshots
    )
    assert fit_requests
    assert all(
        float(request.training_features["log_area"].max()) < 999.0
        and float(request.evaluation_features["log_area"].max()) < 999.0
        and float(request.training_outcomes["log_ratio"].abs().max()) < 999.0
        for request in fit_requests
    )

def test_outcome_request_refuses_2024_without_a_minted_permit() -> None:
    with pytest.raises(RuntimeError, match="development-only"):
        OutcomeRequest(("sealed",), (FINAL_YEAR,), ("log_ratio",))


@pytest.mark.parametrize(
    ("identity_field", "message"),
    [
        ("source_tree_sha256", "config/source/input/split identity"),
        ("input_sha256", "primary feature identity changed"),
        ("split_sha256", "config/source/input/split identity"),
    ],
)
def test_calibration_refuses_changed_engine_identity_before_outcome_access(
    tmp_path: Path, identity_field: str, message: str
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    first_reader = _RecordingOutcomeReader(outcomes)
    engine = _runner_engine(first_reader)
    development = run_development(
        _runner_config(), engine=engine, workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )
    changed_reader = _RecordingOutcomeReader(outcomes)
    changed_engine = _engine_with_reader(
        engine, changed_reader, **{identity_field: "f" * 64}
    )
    with pytest.raises(RuntimeError, match=message):
        fit_development_calibration(
            development.directory, config=_runner_config(), engine=changed_engine,
            workspace=tmp_path, config_path=Path("configs/task1.yaml"),
        )
    assert changed_reader.requests == []


def test_calibration_refuses_changed_config_bytes_before_outcome_access(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "task1.yaml"
    config_path.write_bytes(Path("configs/task1.yaml").read_bytes())
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    engine = _runner_engine(reader)
    development = run_development(
        _runner_config(), engine=engine, workspace=tmp_path, config_path=config_path
    )
    reader.requests.clear()
    config_path.write_text(
        config_path.read_text(encoding="utf-8") + "\n# changed exact bytes\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="config/source/input/split identity"):
        fit_development_calibration(
            development.directory, config=_runner_config(), engine=engine,
            workspace=tmp_path, config_path=config_path,
        )
    assert reader.requests == []


def test_geographic_runner_keeps_held_groups_out_of_every_fit_stage(
    tmp_path: Path,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    fit_requests: list[FitRequest] = []

    def recording_executor(request: FitRequest) -> ModelOutput:
        fit_requests.append(request)
        return _tiny_executor(request)

    engine = replace(
        _runner_engine(reader), executor=recording_executor
    )
    result = run_geographic_cases(
        _runner_config(), engine=engine, workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )
    assert result.status == "created"
    assert fit_requests
    for request in fit_requests:
        plan = geographic_case_plan(engine.manifest, request.protocol, request.case)
        assert set(request.training_features["row_id"]).isdisjoint(plan.held_row_ids)
        if request.protocol == "leave_one_basin_out":
            assert "BASIN" not in request.feature_columns
            assert set(request.training_features["BASIN"]) <= set(plan.training_groups)
    assert max(year for item in reader.requests for year in item.target_years) <= 2023
    manifest = json.loads((result.directory / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["geographic_cases"]) == {
        "leave_one_basin_out:Karnali",
        "unseen_lake:seed_7085",
    }


def test_ablation_runner_permutes_inside_training_only_and_stops_at_2022(
    tmp_path: Path,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    original = outcomes.set_index("row_id")
    reader = _RecordingOutcomeReader(outcomes)
    requests: list[FitRequest] = []

    def recording_executor(request: FitRequest) -> ModelOutput:
        requests.append(request)
        return _tiny_executor(request)

    result = run_ablations(
        _runner_config(),
        engine=replace(_runner_engine(reader), executor=recording_executor),
        workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )
    negative = [request for request in requests if request.negative_control]
    assert negative
    assert any(
        not np.array_equal(
            request.training_outcomes[
                "log_ratio" if request.candidate.task == "regression" else "expansion"
            ].to_numpy(),
            original.loc[
                list(request.training_outcomes["row_id"]),
                "log_ratio" if request.candidate.task == "regression" else "expansion",
            ].to_numpy(),
        )
        for request in negative
    )
    assert max(year for item in reader.requests for year in item.target_years) <= 2022
    manifest = json.loads((result.directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["variants"] == [
        "negative_control",
        "primary",
        "uncertainty_clear_direction",
    ]


def test_ablation_refuses_publication_if_permutation_step_is_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()

    def deleted_permutation(
        training: pd.DataFrame,
        validation: pd.DataFrame,
        *,
        columns: tuple[str, ...],
        seed: int,
    ) -> PermutedTargets:
        del seed
        return PermutedTargets(
            training.copy(deep=True),
            validation.copy(deep=True),
            {name: tuple(range(len(training))) for name in columns},
        )

    monkeypatch.setattr(
        experiment_module, "permute_training_targets", deleted_permutation
    )
    with pytest.raises(RuntimeError, match="permutation did not change"):
        run_ablations(
            _runner_config(),
            engine=_runner_engine(_RecordingOutcomeReader(outcomes)),
            workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
        )


def _selection_manifest_for_dataset(features: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for validation_year in SELECTION_YEARS:
        selected = features.loc[features["target_year"].le(validation_year)]
        for row in selected.itertuples(index=False):
            rows.append(
                {
                    "protocol": "rolling_origin",
                    "case": f"target_{validation_year}",
                    "row_id": str(row.row_id),
                    "role": (
                        "validation"
                        if int(row.target_year) == validation_year
                        else "fit"
                    ),
                    "target_year": int(row.target_year),
                    "GLO_ID": str(row.GLO_ID),
                    "BASIN": str(row.BASIN),
                    "excluded_features": "",
                }
            )
    return pd.DataFrame(rows)


def _synthetic_sensitivity_dataset(
    engine: ExperimentEngine, outcomes: pd.DataFrame
):
    reader = _RecordingOutcomeReader(outcomes)
    return experiment_module.SensitivityDataset(
        name="all_lake",
        manifest=_selection_manifest_for_dataset(engine.features),
        features=engine.features,
        outcomes=reader.store,
        input_sha256=experiment_module._feature_projection_sha256(
            engine.features
        ),
    )


def test_ablation_identity_binds_manifest_but_other_runs_are_input_minimal() -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    base = _runner_engine(reader)
    dataset = _synthetic_sensitivity_dataset(base, outcomes)
    first = replace(base, sensitivity_datasets=(dataset,))
    changed_manifest = dataset.manifest.copy()
    removal = changed_manifest.index[
        changed_manifest["case"].eq("target_2022")
        & changed_manifest["role"].eq("fit")
    ][0]
    changed_manifest = changed_manifest.drop(index=removal).reset_index(drop=True)
    changed_dataset = replace(dataset, manifest=changed_manifest)
    second = replace(base, sensitivity_datasets=(changed_dataset,))

    first_ablation = experiment_module._make_identity(
        "ablations", _runner_config(), Path("configs/task1.yaml"), first
    )
    second_ablation = experiment_module._make_identity(
        "ablations", _runner_config(), Path("configs/task1.yaml"), second
    )
    assert first_ablation.sha256 != second_ablation.sha256
    first_development = experiment_module._make_identity(
        "development", _runner_config(), Path("configs/task1.yaml"), first
    )
    second_development = experiment_module._make_identity(
        "development", _runner_config(), Path("configs/task1.yaml"), second
    )
    assert first_development.sha256 == second_development.sha256


def test_ablation_refuses_mutated_sensitivity_features_before_publication(
    tmp_path: Path,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    base = _runner_engine(reader)
    dataset = _synthetic_sensitivity_dataset(base, outcomes)
    fit_requests: list[FitRequest] = []

    def recording_executor(request: FitRequest) -> ModelOutput:
        fit_requests.append(request)
        return _tiny_executor(request)

    engine = replace(
        base, executor=recording_executor, sensitivity_datasets=(dataset,)
    )
    dataset.features.loc[0, "log_area"] = (
        float(dataset.features.loc[0, "log_area"]) + 100.0
    )

    with pytest.raises(ValueError, match="sensitivity feature identity changed"):
        run_ablations(
            _runner_config(),
            engine=engine,
            workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
        )
    assert fit_requests == []
    assert reader.requests == []
    assert dataset.outcomes.development_requests == []
    assert not (tmp_path / "artifacts" / "task1" / "ablations").exists()


def test_cross_method_requires_one_exact_gpr_gpc_signature_pair(
    tmp_path: Path,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    base = _runner_engine(_RecordingOutcomeReader(outcomes))
    ambiguous = replace(
        base,
        candidates=(
            ModelCandidate(
                "gpr-a", "regression", "svgp_gpr", "history", "matern32"
            ),
            ModelCandidate(
                "gpr-b", "regression", "svgp_gpr", "history", "matern32"
            ),
            ModelCandidate(
                "gpc", "classification", "svgp_gpc", "history", "matern32"
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="ambiguous svgp_gpr key"):
        run_ablations(
            _runner_config(),
            engine=ambiguous,
            workspace=tmp_path / "ambiguous",
            config_path=Path("configs/task1.yaml"),
        )

    mismatched = replace(
        base,
        candidates=(
            ModelCandidate(
                "gpr", "regression", "svgp_gpr", "history", "matern32"
            ),
            ModelCandidate(
                "gpc", "classification", "svgp_gpc", "history", "rbf"
            ),
        ),
    )
    result = run_ablations(
        _runner_config(),
        engine=mismatched,
        workspace=tmp_path / "mismatched",
        config_path=Path("configs/task1.yaml"),
    )
    manifest = json.loads(
        (result.directory / "manifest.json").read_text(encoding="utf-8")
    )
    assert not {
        "cross_method_gpr_probability",
        "cross_method_gpc_probability",
    } & set(manifest["variants"])
    assert manifest["cross_method_pairs"] == []


def test_ablation_runner_executes_frozen_sensitivity_matrix(
    tmp_path: Path,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    outcomes = outcomes.copy()
    outcomes.loc[
        outcomes["row_id"].eq("eval-target_2020"), "clear_direction"
    ] = np.nan
    outcomes.loc[
        outcomes["row_id"].eq("eval-target_2021"), "clear_direction"
    ] = 1.0 - outcomes.loc[
        outcomes["row_id"].eq("eval-target_2021"), "expansion"
    ]
    primary_reader = _RecordingOutcomeReader(outcomes)
    base_engine = _runner_engine(primary_reader)

    extra_features: list[dict[str, object]] = []
    extra_outcomes: list[dict[str, object]] = []
    template = base_engine.features.iloc[0].to_dict()
    for offset, year in enumerate(range(2018, 2023)):
        row_id = f"all-extra-{year}"
        extra_features.append(
            {
                **template,
                "row_id": row_id,
                "target_year": year,
                "GLO_ID": "all-extra-lake",
                "BASIN": "Koshi",
                "log_area": 3.0 + offset / 10.0,
            }
        )
        extra_outcomes.append(
            {
                "row_id": row_id,
                "target_year": year,
                "log_ratio": 0.1,
                "expansion": 1,
                "clear_direction": 1.0,
            }
        )
    all_features = pd.concat(
        [base_engine.features, pd.DataFrame(extra_features)], ignore_index=True
    )
    all_outcomes = pd.concat(
        [outcomes, pd.DataFrame(extra_outcomes)], ignore_index=True
    )
    all_reader = _RecordingOutcomeReader(all_outcomes)
    all_lake = experiment_module.SensitivityDataset(
        name="all_lake",
        manifest=_selection_manifest_for_dataset(all_features),
        features=all_features,
        outcomes=all_reader.store,
        input_sha256=experiment_module._feature_projection_sha256(all_features),
    )
    requests: list[FitRequest] = []

    def recording_executor(request: FitRequest) -> ModelOutput:
        requests.append(request)
        return _tiny_executor(request)

    engine = replace(
        base_engine,
        executor=recording_executor,
        candidates=(
            ModelCandidate(
                "gpr-history", "regression", "svgp_gpr", "history", "matern32"
            ),
            ModelCandidate(
                "gpc-history", "classification", "svgp_gpc", "history", "matern32"
            ),
        ),
        sensitivity_datasets=(all_lake,),
        source_flagged_lake_ids=("lake-fit-2018",),
    )
    result = run_ablations(
        _runner_config(),
        engine=engine,
        workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )

    expected_variants = {
        "primary",
        "negative_control",
        "all_lake",
        "outlier_excluded_histories",
        "uncertainty_clear_direction",
        "cross_method_gpr_probability",
        "cross_method_gpc_probability",
    }
    manifest = json.loads(
        (result.directory / "manifest.json").read_text(encoding="utf-8")
    )
    assert set(manifest["variants"]) == expected_variants
    predictions = pd.read_csv(result.directory / "predictions.csv")
    assert set(predictions["variant"]) == expected_variants

    all_lake_requests = [
        item for item in requests if item.case.startswith("all_lake:")
    ]
    assert all_lake_requests
    assert any(
        item.training_features["row_id"].str.startswith("all-extra-").any()
        or item.evaluation_features["row_id"].str.startswith("all-extra-").any()
        for item in all_lake_requests
    )
    flagged_ids = set(
        base_engine.features.loc[
            base_engine.features["GLO_ID"].eq("lake-fit-2018"), "row_id"
        ].astype(str)
    )
    assert len(flagged_ids) > 1
    outlier_requests = [
        item
        for item in requests
        if item.case.startswith("outlier_excluded_histories:")
    ]
    assert outlier_requests
    for item in outlier_requests:
        observed_ids = set(item.training_features["row_id"].astype(str)) | set(
            item.evaluation_features["row_id"].astype(str)
        )
        assert observed_ids.isdisjoint(flagged_ids)
    assert not any(
        item.case.startswith(("uncertainty_", "cross_method_"))
        for item in requests
    )

    uncertainty = predictions.loc[
        predictions["variant"].eq("uncertainty_clear_direction")
    ]
    assert set(uncertainty["task"]) == {"classification"}
    clear = outcomes.set_index("row_id")["clear_direction"].dropna()
    assert set(uncertainty["row_id"]) <= set(clear.index)
    assert uncertainty.set_index("row_id")["actual"].eq(
        clear.loc[uncertainty["row_id"]].to_numpy(dtype=float)
    ).all()
    primary_gpc = predictions.loc[
        predictions["variant"].eq("primary")
        & predictions["candidate_id"].eq("gpc-history"),
        ["row_id", "prediction"],
    ].set_index("row_id")
    assert np.allclose(
        uncertainty["prediction"],
        primary_gpc.loc[uncertainty["row_id"], "prediction"],
    )

    cross_gpr = predictions.loc[
        predictions["variant"].eq("cross_method_gpr_probability")
    ]
    indexed_features = base_engine.features.set_index("row_id")
    expected_gpr = cross_gpr["row_id"].map(
        lambda row_id: 0.5
        * (
            1.0
            + math.erf(
                (0.02 * float(indexed_features.loc[row_id, "log_area"]))
                / (0.25 * math.sqrt(2.0))
            )
        )
    )
    assert np.allclose(cross_gpr["prediction"], expected_gpr)
    cross_gpc = predictions.loc[
        predictions["variant"].eq("cross_method_gpc_probability")
    ].set_index("row_id")
    assert np.allclose(
        cross_gpc["prediction"],
        primary_gpc.loc[cross_gpc.index, "prediction"],
    )


def test_final_snapshot_after_one_open_resumes_without_a_second_read(
    tmp_path: Path,
) -> None:
    engine, development_dir, calibration_dir, outcomes = _development_and_calibration(
        tmp_path
    )
    authorization = build_final_authorization(
        _runner_config(), development_dir, calibration_dir, engine,
        config_path=Path("configs/task1.yaml"), approval_scope="synthetic recovery",
    )
    authorization_path = tmp_path / "authorization-recovery.json"
    authorization_path.write_text(json.dumps(authorization, sort_keys=True), encoding="utf-8")
    first_reader = _RecordingOutcomeReader(outcomes)
    with pytest.raises(RuntimeError, match="crash after final predictions"):
        run_final_2024(
            _runner_config(), calibration_dir,
            engine=_engine_with_reader(engine, first_reader), workspace=tmp_path,
            config_path=Path("configs/task1.yaml"),
            authorization_path=authorization_path,
            failure_injector=lambda phase: (_ for _ in ()).throw(
                RuntimeError("crash after final predictions")
            ) if phase == "predictions" else None,
        )
    assert first_reader.final_open_count == 1
    second_reader = _RecordingOutcomeReader(outcomes)
    resumed = run_final_2024(
        _runner_config(), calibration_dir,
        engine=_engine_with_reader(engine, second_reader), workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
        authorization_path=authorization_path,
    )
    assert resumed.status == "resumed"
    assert second_reader.requests == []
    assert second_reader.final_open_count == 0


def test_final_durable_claim_cannot_be_reused_by_fresh_stores(
    tmp_path: Path,
) -> None:
    engine, development_dir, calibration_dir, outcomes = (
        _development_and_calibration(tmp_path)
    )
    authorization = build_final_authorization(
        _runner_config(),
        development_dir,
        calibration_dir,
        engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic fresh-store refusal",
    )
    authorization_path = tmp_path / "authorization-fresh-stores.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    first_reader = _RecordingOutcomeReader(outcomes)
    first_engine = _engine_with_reader(engine, first_reader)
    created = run_final_2024(
        _runner_config(),
        calibration_dir,
        engine=first_engine,
        workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
        authorization_path=authorization_path,
    )
    assert created.status == "created"
    assert first_reader.final_open_count == 1

    final_manifest = json.loads(
        (created.directory / "manifest.json").read_text(encoding="utf-8")
    )
    identity = experiment_module._identity_from_mapping(
        final_manifest["identity"]
    )
    _, final_ids = experiment_module._final_partition(first_engine.manifest)
    context = experiment_module.FinalOutcomeOpenContext(
        authorization_path=authorization_path,
        calibration_dir=calibration_dir,
        attempt_marker_path=(
            tmp_path
            / "artifacts"
            / "task1"
            / "final_2024_outcome_open_attempt.json"
        ),
        identity=identity,
        row_ids=final_ids,
        columns=("log_ratio", "expansion"),
    )
    fresh_readers = [_RecordingOutcomeReader(outcomes) for _ in range(2)]
    for fresh_reader in fresh_readers:
        with pytest.raises(RuntimeError, match="runner-owned durable claim"):
            fresh_reader.store.open_final(context)
    assert sum(item.final_open_count for item in fresh_readers) == 0

def test_concurrent_final_runners_share_one_durable_outcome_open(
    tmp_path: Path,
) -> None:
    engine, development_dir, calibration_dir, outcomes = (
        _development_and_calibration(tmp_path)
    )
    authorization = build_final_authorization(
        _runner_config(),
        development_dir,
        calibration_dir,
        engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic concurrent final",
    )
    authorization_path = tmp_path / "authorization-concurrent.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    readers = [_RecordingOutcomeReader(outcomes) for _ in range(2)]
    engines = [_engine_with_reader(engine, reader) for reader in readers]
    barrier = threading.Barrier(3)
    result_lock = threading.Lock()
    statuses: list[str] = []
    errors: list[BaseException] = []

    def worker(run_engine: ExperimentEngine) -> None:
        barrier.wait()
        try:
            result = run_final_2024(
                _runner_config(),
                calibration_dir,
                engine=run_engine,
                workspace=tmp_path,
                config_path=Path("configs/task1.yaml"),
                authorization_path=authorization_path,
            )
            with result_lock:
                statuses.append(result.status)
        except BaseException as error:
            with result_lock:
                errors.append(error)

    threads = [threading.Thread(target=worker, args=(item,)) for item in engines]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=30)

    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert sorted(statuses) == ["created", "reused"]
    assert sum(reader.final_open_count for reader in readers) == 1

@pytest.mark.parametrize(
    "field",
    ["input_sha256", "final_row_ids_sha256", "selection_sha256"],
)
def test_final_recomputes_authorization_before_any_side_effect(
    tmp_path: Path,
    field: str,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    fit_requests: list[FitRequest] = []

    def recording_executor(request: FitRequest) -> ModelOutput:
        fit_requests.append(request)
        return _tiny_executor(request)

    engine = replace(
        _runner_engine(reader),
        source_tree_sha256=experiment_module.source_tree_sha256(tmp_path),
        executor=recording_executor,
        candidates=(
            ModelCandidate(
                "ridge-history", "regression", "ridge", "history"
            ),
        ),
    )
    config = _runner_config()
    config_path = Path("configs/task1.yaml")
    development = run_development(
        config, engine=engine, workspace=tmp_path, config_path=config_path
    )
    calibration = fit_development_calibration(
        development.directory,
        config=config,
        engine=engine,
        workspace=tmp_path,
        config_path=config_path,
    )
    authorization = build_final_authorization(
        config,
        development.directory,
        calibration.directory,
        engine,
        config_path=config_path,
        approval_scope="synthetic authorization integrity",
    )
    authorization[field] = "f" * 64
    authorization_path = tmp_path / f"tampered-{field}-authorization.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    reader.requests.clear()
    fit_requests.clear()

    with pytest.raises(
        RuntimeError, match="final authorization identity or scope mismatch"
    ):
        run_final_2024(
            config,
            calibration.directory,
            engine=engine,
            workspace=tmp_path,
            config_path=config_path,
            authorization_path=authorization_path,
        )

    assert reader.requests == []
    assert reader.final_open_count == 0
    assert fit_requests == []
    root = tmp_path / "artifacts" / "task1"
    assert not (root / "final_2024_outcome_open_attempt.json").exists()
    assert not (root / "final_2024_outcome_open_claim.json").exists()
    assert not (root / "final_2024").exists()
    assert not (root / ".final_2024.staging").exists()


def test_final_rejects_tampered_marker_even_when_claim_hash_is_rebound(
    tmp_path: Path,
) -> None:
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    engine = replace(
        _runner_engine(reader),
        source_tree_sha256=experiment_module.source_tree_sha256(tmp_path),
        candidates=(
            ModelCandidate(
                "ridge-history", "regression", "ridge", "history"
            ),
        ),
    )
    config = _runner_config()
    config_path = Path("configs/task1.yaml")
    development = run_development(
        config, engine=engine, workspace=tmp_path, config_path=config_path
    )
    calibration = fit_development_calibration(
        development.directory,
        config=config,
        engine=engine,
        workspace=tmp_path,
        config_path=config_path,
    )
    authorization = build_final_authorization(
        config,
        development.directory,
        calibration.directory,
        engine,
        config_path=config_path,
        approval_scope="synthetic marker integrity",
    )
    authorization_path = tmp_path / "marker-integrity-authorization.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    root = tmp_path / "artifacts" / "task1"
    marker_path = root / "final_2024_outcome_open_attempt.json"
    claim_path = root / "final_2024_outcome_open_claim.json"
    tampered = False

    def tamper_marker_and_rebind_claim(phase: str) -> None:
        nonlocal tampered
        if phase != "after_final_outcome_claim":
            return
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        marker["selection_sha256"] = "f" * 64
        marker_bytes = experiment_module._canonical_json_bytes(marker)
        experiment_module._atomic_write_bytes(marker_path, marker_bytes)
        claim = json.loads(claim_path.read_text(encoding="utf-8"))
        claim["attempt_marker_sha256"] = hashlib.sha256(marker_bytes).hexdigest()
        experiment_module._atomic_write_bytes(
            claim_path, experiment_module._canonical_json_bytes(claim)
        )
        tampered = True

    with pytest.raises(RuntimeError, match="durable final attempt state is invalid"):
        run_final_2024(
            config,
            calibration.directory,
            engine=engine,
            workspace=tmp_path,
            config_path=config_path,
            authorization_path=authorization_path,
            failure_injector=tamper_marker_and_rebind_claim,
        )

    assert tampered is True
    assert reader.final_open_count == 0
    assert marker_path.is_file()
    assert claim_path.is_file()
    assert not (root / "final_2024").exists()
    fresh_reader = _RecordingOutcomeReader(outcomes)
    with pytest.raises(RuntimeError, match="ambiguous prior outcome-open attempt"):
        run_final_2024(
            config,
            calibration.directory,
            engine=_engine_with_reader(engine, fresh_reader),
            workspace=tmp_path,
            config_path=config_path,
            authorization_path=authorization_path,
        )
    assert fresh_reader.final_open_count == 0

def test_task8_cli_commands_are_registered_with_sealed_arguments() -> None:
    expected = {
        "run-development", "calibrate", "run-final",
        "run-geographic", "run-ablations",
    }
    assert expected <= set(COMMANDS)
    parser = build_parser()
    assert parser.parse_args(["run-development"]).command == "run-development"
    calibrated = parser.parse_args(["calibrate"])
    assert calibrated.run_dir is None
    final = parser.parse_args(
        [
            "run-final",
            "--calibration-dir", "calibration",
            "--authorization", "authorization.json",
        ]
    )
    assert final.calibration_dir == "calibration"
    assert final.authorization == "authorization.json"


def _write_default_engine_workspace(
    workspace: Path,
    *,
    final_log_ratio: object = 0.125,
    final_expansion: object | None = None,
) -> tuple[pd.DataFrame, Path, Path]:
    manifest, features, outcomes = _runner_manifest_and_frames()
    for column in experiment_module.feature_spec("complete").columns:
        if column not in features:
            features[column] = (
                "connected" if column == "CONNECTIVITY" else 0.0
            )
    outcomes = outcomes.copy()
    outcomes["log_ratio"] = outcomes["log_ratio"].astype(object)
    outcomes.loc[
        outcomes["target_year"].eq(FINAL_YEAR), "log_ratio"
    ] = final_log_ratio
    if final_expansion is not None:
        outcomes["expansion"] = outcomes["expansion"].astype(object)
        outcomes.loc[
            outcomes["target_year"].eq(FINAL_YEAR), "expansion"
        ] = final_expansion
    joined = features.merge(
        outcomes, on=["row_id", "target_year"], validate="one_to_one"
    )
    joined["base_ts_outlier"] = joined["GLO_ID"].eq(
        "final-held-lake"
    ).astype(int)
    template = joined.loc[joined["target_year"].lt(FINAL_YEAR)].iloc[0].to_dict()
    all_lake_rows: list[dict[str, object]] = []
    for offset, year in enumerate(range(2018, 2023)):
        all_lake_rows.append(
            {
                **template,
                "row_id": f"all-lake-extra-{year}",
                "target_year": year,
                "GLO_ID": "all-lake-extra",
                "log_area": 4.0 + offset / 10.0,
                "base_ts_outlier": 0,
            }
        )
    for index in range(17):
        year = 2018 + index % 5
        all_lake_rows.append(
            {
                **template,
                "row_id": f"flagged-extra-{index}-{year}",
                "target_year": year,
                "GLO_ID": f"flagged-extra-{index}",
                "base_ts_outlier": 1,
            }
        )
    all_joined = pd.concat(
        [joined, pd.DataFrame(all_lake_rows)], ignore_index=True
    )
    processed = workspace / "data" / "processed"
    processed.mkdir(parents=True)
    split_path = processed / "task1_split_manifest.csv"
    primary_path = processed / "task1_primary_cohort_climate.csv"
    all_lake_path = processed / "task1_all_transitions_climate.csv"
    manifest.to_csv(split_path, index=False)
    joined.to_csv(primary_path, index=False)
    all_joined.to_csv(all_lake_path, index=False)
    checkpoint = workspace / "artifacts" / "checkpoints" / "task1_climate.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(
        json.dumps(
            {
                "sha256": {
                    "primary_climate_csv": hashlib.sha256(
                        primary_path.read_bytes()
                    ).hexdigest(),
                    "all_climate_csv": hashlib.sha256(
                        all_lake_path.read_bytes()
                    ).hexdigest(),
                }
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return joined, primary_path, all_lake_path


def test_source_outlier_ids_accept_real_nullable_boolean_csv(
    tmp_path: Path,
) -> None:
    path = tmp_path / "outlier-metadata.csv"
    rows = [
        {"GLO_ID": f"source-flagged-{index:02d}", "base_ts_outlier": True}
        for index in range(18)
    ]
    rows.extend(
        [
            {"GLO_ID": "source-unflagged", "base_ts_outlier": False},
            {"GLO_ID": "source-unknown", "base_ts_outlier": None},
        ]
    )
    pd.DataFrame(rows).to_csv(path, index=False)

    assert experiment_module._source_outlier_lake_ids(path) == (
        "source-flagged-00",
        "source-flagged-01",
        "source-flagged-02",
        "source-flagged-03",
        "source-flagged-04",
        "source-flagged-05",
        "source-flagged-06",
        "source-flagged-07",
        "source-flagged-08",
        "source-flagged-09",
        "source-flagged-10",
        "source-flagged-11",
        "source-flagged-12",
        "source-flagged-13",
        "source-flagged-14",
        "source-flagged-15",
        "source-flagged-16",
        "source-flagged-17",
    )


def test_source_outlier_ids_reject_alien_nullable_boolean_token(
    tmp_path: Path,
) -> None:
    path = tmp_path / "outlier-metadata.csv"
    rows = [
        {"GLO_ID": f"source-flagged-{index:02d}", "base_ts_outlier": True}
        for index in range(18)
    ]
    rows.append({"GLO_ID": "source-alien", "base_ts_outlier": "unknown"})
    pd.DataFrame(rows).to_csv(path, index=False)

    with pytest.raises(RuntimeError, match="source outlier flags"):
        experiment_module._source_outlier_lake_ids(path)


@pytest.mark.parametrize(
    "alien_token",
    ("NA", "N/A", "NULL", "NaN", "null", "<NA>"),
)
def test_source_outlier_ids_reject_na_aliases_if_keep_default_na_false_is_deleted(
    tmp_path: Path,
    alien_token: str,
) -> None:
    path = tmp_path / "outlier-metadata.csv"
    rows = [
        {"GLO_ID": f"source-flagged-{index:02d}", "base_ts_outlier": True}
        for index in range(18)
    ]
    rows.append({"GLO_ID": "alien", "base_ts_outlier": alien_token})
    pd.DataFrame(rows).to_csv(path, index=False)

    with pytest.raises(RuntimeError, match="source outlier flags"):
        experiment_module._source_outlier_lake_ids(path)


def test_default_engine_identity_is_feature_only_and_never_hashes_joined_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _, first_primary, first_all = _write_default_engine_workspace(
        first, final_log_ratio=0.125
    )
    _, second_primary, second_all = _write_default_engine_workspace(
        second, final_log_ratio=9.875
    )
    forbidden = {
        path.resolve()
        for path in (first_primary, first_all, second_primary, second_all)
    }
    original_sha256_file = experiment_module._sha256_file

    def guarded_sha256_file(path: Path) -> str:
        if Path(path).resolve() in forbidden:
            raise AssertionError("joined outcome source was binary-hashed")
        return original_sha256_file(path)

    monkeypatch.setattr(
        experiment_module, "_sha256_file", guarded_sha256_file
    )
    first_engine = experiment_module.build_default_engine(
        _runner_config(), workspace=first
    )
    second_engine = experiment_module.build_default_engine(
        _runner_config(), workspace=second
    )

    assert first_engine.input_sha256 == second_engine.input_sha256


def test_default_engine_builds_all_lake_outliers_without_materializing_2024(
    tmp_path: Path,
) -> None:
    _, primary_path, all_lake_path = _write_default_engine_workspace(
        tmp_path,
        final_log_ratio="SEALED_LOG_RATIO_SENTINEL",
        final_expansion="SEALED_EXPANSION_SENTINEL",
    )
    assert b"SEALED_LOG_RATIO_SENTINEL" in primary_path.read_bytes()
    assert b"SEALED_EXPANSION_SENTINEL" in all_lake_path.read_bytes()

    engine = experiment_module.build_default_engine(
        _runner_config(), workspace=tmp_path
    )

    assert [item.name for item in engine.sensitivity_datasets] == ["all_lake"]
    all_lake = engine.sensitivity_datasets[0]
    assert set(all_lake.features["row_id"]) - set(engine.features["row_id"])
    assert all_lake.features["row_id"].str.startswith("all-lake-extra-").any()
    assert len(engine.source_flagged_lake_ids) == 18
    assert "final-held-lake" in engine.source_flagged_lake_ids
    assert all(
        int(year) < FINAL_YEAR
        for year in engine.outcomes._development["target_year"]
    )
    assert all(
        int(year) < FINAL_YEAR
        for year in all_lake.outcomes._development["target_year"]
    )
    assert engine.outcomes.development_requests == []
    assert all_lake.outcomes.development_requests == []
    ablation_engine = replace(
        engine,
        executor=_tiny_executor,
        candidates=(
            ModelCandidate(
                "ridge-history", "regression", "ridge", "history"
            ),
            ModelCandidate(
                "logistic-history", "classification", "logistic", "history"
            ),
        ),
    )
    result = run_ablations(
        _runner_config(),
        engine=ablation_engine,
        workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )
    manifest = json.loads(
        (result.directory / "manifest.json").read_text(encoding="utf-8")
    )
    assert set(manifest["variants"]) == {
        "primary",
        "negative_control",
        "all_lake",
        "outlier_excluded_histories",
        "uncertainty_clear_direction",
    }
    requests = (
        engine.outcomes.development_requests
        + all_lake.outcomes.development_requests
    )
    assert requests
    assert max(year for item in requests for year in item.target_years) <= 2022



def test_outlier_sensitivity_reports_source_flags_separately_from_exclusions(
    tmp_path: Path,
) -> None:
    _write_default_engine_workspace(tmp_path)
    engine = experiment_module.build_default_engine(
        _runner_config(), workspace=tmp_path
    )
    ablation_engine = replace(
        engine,
        executor=_tiny_executor,
        candidates=(
            ModelCandidate(
                "ridge-history", "regression", "ridge", "history"
            ),
        ),
    )

    result = run_ablations(
        _runner_config(),
        engine=ablation_engine,
        workspace=tmp_path,
        config_path=Path("configs/task1.yaml"),
    )
    manifest = json.loads(
        (result.directory / "manifest.json").read_text(encoding="utf-8")
    )
    metrics = json.loads(
        (result.directory / "metrics.json").read_text(encoding="utf-8")
    )
    expected = {
        "unit": "complete_lake_history",
        "source_flagged_lake_count": 18,
        "source_flagged_lake_ids_sha256": (
            "0eb9362097d6dfab1a7c0e87f96ff4b848f32b6520a3f3db020e12787050a319"
        ),
        "excluded_lake_count": 1,
        "excluded_lake_ids_sha256": (
            "5dd42e5618160c60dda926c4da5b0f5611866ba6f0b8ac711521ae98c984e990"
        ),
        "unmatched_source_flagged_count": 17,
        "unmatched_source_flagged_ids_sha256": (
            "f5ed13a191561dc05d6c34081b27bd63cd435dc56f9d193a8de51597cae676ce"
        ),
        "removed_row_count": 1,
    }
    assert manifest.get("outlier_sensitivity") == expected
    assert metrics.get("outlier_sensitivity") == expected

def test_direct_final_outcome_request_cannot_be_authorized_by_caller(
    tmp_path: Path,
) -> None:
    _, primary_path, _ = _write_default_engine_workspace(tmp_path)
    _, features, _ = _runner_manifest_and_frames()
    final = features.loc[features["target_year"].eq(FINAL_YEAR)].iloc[0]
    reader = experiment_module._guarded_csv_outcome_reader(
        primary_path, features
    )

    with pytest.raises((TypeError, RuntimeError)):
        request = OutcomeRequest(
            (str(final["row_id"]),),
            (FINAL_YEAR,),
            ("log_ratio",),
            final_permit=object(),
        )
        reader(request)


def test_final_store_refuses_direct_open_without_durable_state(
    tmp_path: Path,
) -> None:
    _, _, _ = _write_default_engine_workspace(tmp_path)
    engine = experiment_module.build_default_engine(
        _runner_config(), workspace=tmp_path
    )
    _, final_ids = experiment_module._final_partition(engine.manifest)
    identity = ExperimentIdentity(
        run_kind="final_2024",
        config_sha256=HEX_A,
        config_file_sha256=HEX_B,
        source_tree_sha256=engine.source_tree_sha256,
        input_sha256=engine.input_sha256,
        split_sha256=engine.split_sha256,
    )

    with pytest.raises(RuntimeError, match="runner-owned durable claim"):
        context = experiment_module.FinalOutcomeOpenContext(
            authorization_path=tmp_path / "missing-authorization.json",
            calibration_dir=tmp_path / "missing-calibration",
            attempt_marker_path=tmp_path / "missing-attempt.json",
            identity=identity,
            row_ids=final_ids,
            columns=("log_ratio",),
        )
        engine.outcomes.open_final(context)


def test_final_refuses_source_drift_after_authorization(
    tmp_path: Path,
) -> None:
    _, primary_path, _ = _write_default_engine_workspace(tmp_path)
    engine = experiment_module.build_default_engine(
        _runner_config(), workspace=tmp_path
    )
    engine = replace(
        engine,
        executor=_tiny_executor,
        candidates=(
            ModelCandidate(
                "ridge-history", "regression", "ridge", "history"
            ),
            ModelCandidate(
                "logistic-history",
                "classification",
                "logistic",
                "history",
            ),
        ),
    )
    config = _runner_config()
    development = run_development(
        config, engine=engine, workspace=tmp_path
    )
    calibration = fit_development_calibration(
        development.directory,
        config=config,
        engine=engine,
        workspace=tmp_path,
    )
    authorization = build_final_authorization(
        config,
        development.directory,
        calibration.directory,
        engine,
        approval_scope="synthetic drift refusal",
    )
    authorization_path = tmp_path / "authorization.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    changed = pd.read_csv(primary_path, dtype={"row_id": str})
    changed.loc[
        changed["target_year"].eq(FINAL_YEAR), "log_ratio"
    ] = 7.5
    changed.to_csv(primary_path, index=False)

    with pytest.raises(RuntimeError, match="sealed outcome source digest"):
        run_final_2024(
            config,
            calibration.directory,
            engine=engine,
            workspace=tmp_path,
            authorization_path=authorization_path,
        )


def test_cli_default_dispatch_constructs_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    joined, joined_path, _ = _write_default_engine_workspace(tmp_path)
    split_path = tmp_path / "data" / "processed" / "task1_split_manifest.csv"
    calls: list[str] = []

    class FakeResult:
        run_directory = tmp_path / "synthetic-run"
        status = "created"
        manifest_sha256 = "a" * 64
        identity_sha256 = "b" * 64

    def run(config, *, engine, workspace: Path, config_path: Path):
        del config
        assert isinstance(engine, ExperimentEngine)
        assert workspace == tmp_path
        assert config_path == Path("configs/task1.yaml")
        assert {"log_ratio", "expansion"}.isdisjoint(engine.features.columns)
        assert engine.input_sha256 == experiment_module._feature_projection_sha256(
            engine.features
        )
        assert engine.input_sha256 != hashlib.sha256(joined_path.read_bytes()).hexdigest()
        assert engine.split_sha256 == hashlib.sha256(
            split_path.read_bytes()
        ).hexdigest()
        assert {"ridge", "xgboost", "svgp_gpr", "svgp_gpc"} <= {
            item.family for item in engine.candidates
        }
        safe = joined.loc[joined["target_year"].eq(2020)].iloc[0]
        observed = engine.outcome_reader(
            OutcomeRequest(
                (str(safe["row_id"]),),
                (2020,),
                ("log_ratio",),
            )
        )
        assert observed["log_ratio"].tolist() == [safe["log_ratio"]]
        calls.append("run")
        return FakeResult()

    monkeypatch.setattr(experiment_module, "run_development", run)
    args = build_parser().parse_args(
        ["run-development", "--workspace", str(tmp_path)]
    )
    assert task1_cli.run_development_command(args) == 0
    assert calls == ["run"]


def test_cli_calibrate_discovers_one_development_run_and_refuses_n2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    fake_engine = object()
    run_dir = tmp_path / "artifacts" / "task1" / "development" / ("a" * 64)
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")

    class FakeResult:
        run_directory = tmp_path / "synthetic-calibration"
        status = "created"
        manifest_sha256 = "c" * 64
        identity_sha256 = "d" * 64

    def build(config, *, config_path: Path, workspace: Path):
        del config, config_path
        assert workspace == tmp_path
        calls.append("build")
        return fake_engine

    def calibrate(
        discovered: Path, *, config, engine, workspace: Path, config_path: Path
    ):
        del config, config_path
        assert discovered == run_dir
        assert engine is fake_engine
        assert workspace == tmp_path
        calls.append("calibrate")
        return FakeResult()

    monkeypatch.setattr(experiment_module, "build_default_engine", build)
    monkeypatch.setattr(
        experiment_module, "fit_development_calibration", calibrate
    )
    args = build_parser().parse_args(
        ["calibrate", "--workspace", str(tmp_path)]
    )
    assert task1_cli.calibrate_command(args) == 0
    assert calls == ["build", "calibrate"]

    second = tmp_path / "artifacts" / "task1" / "development" / ("b" * 64)
    second.mkdir()
    (second / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(
        RuntimeError, match="exactly one complete development run"
    ):
        task1_cli.calibrate_command(args)
    assert calls == ["build", "calibrate"]

@pytest.mark.parametrize(
    ("argv", "handler", "runner_name"),
    (
        (
            ["run-development"],
            task1_cli.run_development_command,
            "run_development",
        ),
        (
            ["calibrate", "--run-dir", "development"],
            task1_cli.calibrate_command,
            "fit_development_calibration",
        ),
        (
            [
                "run-final",
                "--calibration-dir",
                "calibration",
                "--authorization",
                "authorization.json",
            ],
            task1_cli.run_final_command,
            "_run_final_2024_locked",
        ),
        (
            ["run-geographic"],
            task1_cli.run_geographic_command,
            "run_geographic_cases",
        ),
        (
            ["run-ablations"],
            task1_cli.run_ablations_command,
            "run_ablations",
        ),
    ),
)
def test_task8_cli_dispatch_binds_one_config_snapshot(
    argv: list[str],
    handler,
    runner_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _runner_config()
    loaded: list[Path] = []
    engine = object()

    class FakeResult:
        run_directory = Path("synthetic-run")
        status = "created"
        manifest_sha256 = "e" * 64
        identity_sha256 = "f" * 64

    def load(path: Path):
        loaded.append(path)
        return config

    def run(*args, **kwargs):
        del args
        assert kwargs["engine"] is engine
        return FakeResult()

    monkeypatch.setattr(task1_cli, "load_config", load)
    monkeypatch.setattr(experiment_module, runner_name, run)
    parsed = build_parser().parse_args(argv)
    parsed.engine = engine
    assert handler(parsed) == 0
    assert loaded == [Path("configs/task1.yaml")]
