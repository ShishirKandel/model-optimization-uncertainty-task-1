from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time

import pytest

from src.task1 import cli as task1_cli
from src.task1 import experiments as experiment_module
from src.task1 import provenance as provenance_module
from src.task1.cli import build_parser
from src.task1.experiments import (
    build_final_authorization,
    fit_development_calibration,
    run_development,
    run_final_2024,
)
from src.task1.provenance import source_tree_sha256
from tests.task1.test_experiments import (
    _RecordingOutcomeReader,
    _runner_config,
    _runner_engine,
    _runner_manifest_and_frames,
)


@dataclass
class _SyntheticPreparation:
    workspace: Path
    development_dir: Path
    calibration_dir: Path
    engine: object
    reader: _RecordingOutcomeReader


def _make_synthetic_preparation(workspace: Path) -> _SyntheticPreparation:
    workspace.mkdir(parents=True, exist_ok=True)
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    engine = replace(
        _runner_engine(reader),
        source_tree_sha256=source_tree_sha256(workspace),
    )
    development = run_development(
        _runner_config(),
        engine=engine,
        workspace=workspace,
        config_path=Path("configs/task1.yaml"),
    )
    calibration = fit_development_calibration(
        development.directory,
        config=_runner_config(),
        engine=engine,
        workspace=workspace,
        config_path=Path("configs/task1.yaml"),
    )
    assert reader.final_open_count == 0
    return _SyntheticPreparation(
        workspace,
        development.directory,
        calibration.directory,
        engine,
        reader,
    )


def _args(state: _SyntheticPreparation, scope: str = "synthetic approval"):
    return build_parser().parse_args(
        [
            "prepare-final",
            "--workspace",
            str(state.workspace),
            "--development-dir",
            str(state.development_dir),
            "--calibration-dir",
            str(state.calibration_dir),
            "--approval-scope",
            scope,
        ]
    )


def _bind_engine(monkeypatch: pytest.MonkeyPatch, state: _SyntheticPreparation):
    monkeypatch.setattr(
        experiment_module,
        "build_default_engine",
        lambda config, *, config_path, workspace: state.engine,
    )


@pytest.fixture
def prepared(tmp_path: Path) -> _SyntheticPreparation:
    return _make_synthetic_preparation(tmp_path / "nested" / "workspace")


def test_prepare_final_is_registered_with_exact_required_and_default_arguments() -> None:
    args = build_parser().parse_args(
        [
            "prepare-final",
            "--development-dir",
            "development",
            "--calibration-dir",
            "calibration",
            "--approval-scope",
            "approved scope",
        ]
    )

    assert args.command == "prepare-final"
    assert args.config == "configs/task1.yaml"
    assert args.workspace == "."
    assert args.development_dir == "development"
    assert args.calibration_dir == "calibration"
    assert args.approval_scope == "approved scope"

    for omitted in ("--development-dir", "--calibration-dir", "--approval-scope"):
        argv = [
            "prepare-final",
            "--development-dir",
            "development",
            "--calibration-dir",
            "calibration",
            "--approval-scope",
            "approved scope",
        ]
        index = argv.index(omitted)
        del argv[index : index + 2]
        with pytest.raises(SystemExit):
            build_parser().parse_args(argv)


@pytest.mark.parametrize(
    "option",
    (
        "--output",
        "--force",
        "--overwrite",
        "--retry",
        "--engine",
        "--loader",
        "--reader",
        "--writer",
    ),
)
def test_prepare_final_parser_rejects_unapproved_options(option: str) -> None:
    argv = [
        "prepare-final",
        "--development-dir",
        "development",
        "--calibration-dir",
        "calibration",
        "--approval-scope",
        "approved scope",
        option,
        "value",
    ]
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_nested_workspace_publishes_only_fixed_authorization_path(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bind_engine(monkeypatch, prepared)

    assert task1_cli.prepare_final_command(_args(prepared)) == 0

    result = json.loads(capsys.readouterr().out)
    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    assert result == {
        "authorization_path": "artifacts/task1/final_2024_authorization.json",
        "authorization_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "status": "created",
    }
    assert target.is_file()
    assert prepared.reader.final_open_count == 0


def test_prepare_final_uses_one_unbounded_lifecycle_lock_through_print(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bind_engine(monkeypatch, prepared)
    active = False
    observed: list[tuple[Path, float | None]] = []
    real_print = print

    @contextmanager
    def recording_lock(path: Path, *, timeout_seconds=30.0):
        nonlocal active
        observed.append((Path(path), timeout_seconds))
        assert not active
        active = True
        try:
            yield
        finally:
            active = False

    def guarded_print(*values, **kwargs):
        assert active
        return real_print(*values, **kwargs)

    monkeypatch.setattr(experiment_module, "_process_lock", recording_lock)
    monkeypatch.setattr("builtins.print", guarded_print)

    assert task1_cli.prepare_final_command(_args(prepared)) == 0
    capsys.readouterr()
    assert observed == [
        (
            prepared.workspace / "artifacts/task1/.final_2024.publish.lock",
            None,
        )
    ]
    assert not active
    assert prepared.reader.final_open_count == 0


def test_prepare_final_binds_one_config_and_engine_snapshot(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = _runner_config()
    calls: list[str] = []
    real_build = build_final_authorization

    def load(path: Path):
        assert path == Path("configs/task1.yaml")
        calls.append("load")
        return config

    def engine_builder(observed_config, *, config_path: Path, workspace: Path):
        assert observed_config is config
        assert config_path == Path("configs/task1.yaml")
        assert workspace == prepared.workspace
        calls.append("engine")
        return prepared.engine

    def authorization_builder(
        observed_config,
        development_dir: Path,
        calibration_dir: Path,
        engine,
        *,
        config_path: Path,
        approval_scope: str,
    ):
        assert observed_config is config
        assert engine is prepared.engine
        assert development_dir == prepared.development_dir
        assert calibration_dir == prepared.calibration_dir
        assert config_path == Path("configs/task1.yaml")
        assert approval_scope == "synthetic approval"
        calls.append("authorization")
        return real_build(
            observed_config,
            development_dir,
            calibration_dir,
            engine,
            config_path=config_path,
            approval_scope=approval_scope,
        )

    monkeypatch.setattr(task1_cli, "load_config", load)
    monkeypatch.setattr(experiment_module, "build_default_engine", engine_builder)
    monkeypatch.setattr(
        experiment_module, "build_final_authorization", authorization_builder
    )

    assert task1_cli.prepare_final_command(_args(prepared)) == 0
    capsys.readouterr()
    assert calls == ["load", "engine", "authorization"]
    assert prepared.reader.final_open_count == 0


def test_prepare_final_document_matches_builder_and_final_preflight(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bind_engine(monkeypatch, prepared)
    expected = build_final_authorization(
        _runner_config(),
        prepared.development_dir,
        prepared.calibration_dir,
        prepared.engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic approval",
    )

    assert task1_cli.prepare_final_command(_args(prepared)) == 0
    capsys.readouterr()
    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    assert experiment_module._load_json_no_duplicates(target) == expected
    calibration, calibration_hash, identity = experiment_module._complete_run_manifest(
        prepared.calibration_dir, "synthetic preflight"
    )
    supplied, supplied_hash = experiment_module._load_final_authorization(
        target,
        _runner_config(),
        Path("configs/task1.yaml"),
        prepared.engine,
        calibration,
        calibration_hash,
        identity,
    )
    assert supplied == expected
    assert supplied_hash == hashlib.sha256(target.read_bytes()).hexdigest()
    assert prepared.reader.final_open_count == 0


def test_exact_rerun_is_unchanged_without_byte_or_mtime_change(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bind_engine(monkeypatch, prepared)
    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    assert task1_cli.prepare_final_command(_args(prepared)) == 0
    capsys.readouterr()
    before = (target.read_bytes(), target.stat().st_mtime_ns)

    assert task1_cli.prepare_final_command(_args(prepared)) == 0

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "unchanged"
    assert (target.read_bytes(), target.stat().st_mtime_ns) == before
    assert prepared.reader.final_open_count == 0


def test_changed_scope_conflicts_and_preserves_original_bytes(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bind_engine(monkeypatch, prepared)
    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    assert task1_cli.prepare_final_command(_args(prepared, "scope A")) == 0
    capsys.readouterr()
    before = target.read_bytes()

    with pytest.raises(provenance_module.FrozenJSONConflictError):
        task1_cli.prepare_final_command(_args(prepared, "scope B"))

    assert target.read_bytes() == before
    assert prepared.reader.final_open_count == 0


@pytest.mark.parametrize(
    ("run_name", "mutation"),
    (
        ("development", "missing"),
        ("calibration", "missing"),
        ("development", "incomplete"),
        ("calibration", "incomplete"),
        ("development", "tampered"),
        ("calibration", "tampered"),
        ("development", "unexpected"),
        ("calibration", "unexpected"),
    ),
)
def test_invalid_run_directories_refuse_before_authorization_creation(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    run_name: str,
    mutation: str,
) -> None:
    _bind_engine(monkeypatch, prepared)
    directory = (
        prepared.development_dir
        if run_name == "development"
        else prepared.calibration_dir
    )
    if mutation == "missing":
        directory = directory.with_name(f"missing-{run_name}")
    elif mutation == "incomplete":
        (directory / "metrics.json").unlink()
    elif mutation == "tampered":
        (directory / "metrics.json").write_bytes(b"{}\n")
    else:
        (directory / "unexpected.txt").write_text("unexpected", encoding="utf-8")
    state = replace(
        prepared,
        development_dir=(directory if run_name == "development" else prepared.development_dir),
        calibration_dir=(directory if run_name == "calibration" else prepared.calibration_dir),
    )
    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"

    with pytest.raises(RuntimeError, match="complete development run"):
        task1_cli.prepare_final_command(_args(state))

    assert not target.exists()
    assert prepared.reader.final_open_count == 0


@pytest.mark.parametrize("mutation", ("upstream", "selection"))
def test_mismatched_relationship_or_selection_refuses_before_creation(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    _bind_engine(monkeypatch, prepared)
    manifest_path = prepared.calibration_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if mutation == "upstream":
        manifest["development_manifest_sha256"] = "f" * 64
    else:
        manifest["selection"]["selected"][0]["candidate_id"] = "missing"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")

    with pytest.raises(RuntimeError):
        task1_cli.prepare_final_command(_args(prepared))

    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    assert not target.exists()
    assert prepared.reader.final_open_count == 0


def test_unrelated_authored_file_drift_refuses_before_creation(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bind_engine(monkeypatch, prepared)
    reporting = prepared.workspace / "src/reporting/example.py"
    reporting.parent.mkdir(parents=True)
    reporting.write_text("VALUE = 1\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="source"):
        task1_cli.prepare_final_command(_args(prepared))

    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    assert not target.exists()
    assert prepared.reader.final_open_count == 0


@pytest.mark.parametrize(
    ("field", "replacement"),
    (("one_open", 1), ("target_year", 2024.0)),
)
def test_prepare_rejects_json_scalar_type_alias_and_preserves_bytes(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    replacement: object,
) -> None:
    _bind_engine(monkeypatch, prepared)
    authorization = build_final_authorization(
        _runner_config(),
        prepared.development_dir,
        prepared.calibration_dir,
        prepared.engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic strict JSON prepare",
    )
    authorization[field] = replacement
    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    original = json.dumps(authorization, separators=(",", ":")).encode("utf-8")
    target.write_bytes(original)

    with pytest.raises(provenance_module.FrozenJSONConflictError):
        task1_cli.prepare_final_command(
            _args(prepared, "synthetic strict JSON prepare")
        )

    assert target.read_bytes() == original
    assert prepared.reader.final_open_count == 0


def test_baseline_checkpoint_false_invalidation_reports_surviving_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    import src.task1.models.baselines as baseline_module
    import src.task1.preprocess as preprocess_module
    from src.task1.models.baselines import ClassificationPrediction, RegressionPrediction
    from tests.task1.test_baselines import _frame

    valid_config = _runner_config()
    config_path = tmp_path / "task1.yaml"
    config_path.write_bytes(b"stable-config")
    upstream_path = tmp_path / "joined.csv"
    upstream_path.write_bytes(b"version-a")
    train = _frame(
        [-1.0, 1.0], log_ratio=[-0.5, 0.5], expansion=[0, 1], target_year=2019
    )
    valid = _frame([0.0], target_year=2020, prefix="valid")
    writes: list[Path] = []
    replacement: bytes | None = None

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

    def replacing_writer(path: Path, value: dict[str, object]) -> str:
        nonlocal replacement
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(value, separators=(",", ":")).encode("utf-8")
        destination.write_bytes(payload)
        writes.append(destination)
        if len(writes) == 2:
            replacement = payload
            upstream_path.write_bytes(b"version-b")
        return "created"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(task1_cli, "load_config", lambda path: valid_config)
    monkeypatch.setattr(
        task1_cli, "_BASELINE_INPUT_PATHS", {"joined_primary_climate": upstream_path}
    )
    monkeypatch.setattr(
        preprocess_module, "assert_complete_joined_climate", lambda: {}
    )
    monkeypatch.setattr(task1_cli, "_load_baseline_smoke_rows", lambda: (train, valid))
    monkeypatch.setattr(baseline_module, "fit_regression_baseline", fake_regression)
    monkeypatch.setattr(baseline_module, "fit_classifier_baseline", fake_classifier)
    monkeypatch.setattr(task1_cli, "_write_frozen_json", replacing_writer)
    args = type("Args", (), {"config": str(config_path)})()

    with pytest.raises(
        RuntimeError,
        match="unable to invalidate the just-created checkpoint.*target survives=True",
    ):
        task1_cli.baseline_smoke(args)

    checkpoint = Path("artifacts/checkpoints/task1_baselines.json")
    assert replacement is not None
    assert checkpoint.read_bytes() == replacement


@pytest.mark.parametrize("kind", ("malformed", "duplicate"))
def test_malformed_or_duplicate_existing_authorization_is_preserved(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    _bind_engine(monkeypatch, prepared)
    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = b"not json" if kind == "malformed" else b'{"scope":1,"scope":2}\n'
    target.write_bytes(payload)

    with pytest.raises((RuntimeError, provenance_module.FrozenJSONConflictError, json.JSONDecodeError)):
        task1_cli.prepare_final_command(_args(prepared))

    assert target.read_bytes() == payload
    assert prepared.reader.final_open_count == 0


def test_post_publication_drift_invalidates_only_created_equal_value_inside_lock(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bind_engine(monkeypatch, prepared)
    expected = prepared.engine.source_tree_sha256
    observations = iter((expected, "f" * 64))
    active = False
    removed: list[bool] = []
    real_remove = provenance_module.remove_frozen_json_if_equal

    @contextmanager
    def lock(path: Path, *, timeout_seconds=None):
        nonlocal active
        active = True
        try:
            yield
        finally:
            active = False

    def remove(path: Path, value: object) -> bool:
        assert active
        removed.append(True)
        return real_remove(path, value)

    monkeypatch.setattr(experiment_module, "_process_lock", lock)
    monkeypatch.setattr(task1_cli, "source_tree_sha256", lambda root: next(observations))
    monkeypatch.setattr(task1_cli, "remove_frozen_json_if_equal", remove)

    with pytest.raises(RuntimeError, match="source"):
        task1_cli.prepare_final_command(_args(prepared))

    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    assert removed == [True]
    assert not target.exists()
    assert prepared.reader.final_open_count == 0


def test_post_publication_drift_preserves_semantically_equal_replacement_bytes(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bind_engine(monkeypatch, prepared)
    expected = prepared.engine.source_tree_sha256
    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    replacement: bytes | None = None
    observations = 0

    def replace_before_drift_check(root: Path) -> str:
        nonlocal observations, replacement
        observations += 1
        if observations == 2:
            stored = json.loads(target.read_text(encoding="utf-8"))
            replacement = (
                json.dumps(stored, separators=(",", ":")).encode("utf-8") + b"\n"
            )
            assert replacement != target.read_bytes()
            target.write_bytes(replacement)
            return "f" * 64
        return expected

    monkeypatch.setattr(task1_cli, "source_tree_sha256", replace_before_drift_check)

    with pytest.raises(
        RuntimeError,
        match="unable to invalidate.*target survives=True",
    ):
        task1_cli.prepare_final_command(_args(prepared))

    assert replacement is not None
    assert target.read_bytes() == replacement
    assert prepared.reader.final_open_count == 0

@pytest.mark.parametrize(
    "state_name",
    (
        "final_2024_outcome_open_attempt.json",
        "final_2024_outcome_open_claim.json",
        ".final_2024.staging",
        "final_2024",
        ".final_2024_authorization.json.dead.part",
    ),
)
def test_incompatible_final_lifecycle_state_refuses_before_engine_construction(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    state_name: str,
) -> None:
    root = prepared.workspace / "artifacts/task1"
    path = root / state_name
    if state_name in {".final_2024.staging", "final_2024"}:
        path.mkdir()
    else:
        path.write_text("state", encoding="utf-8")
    calls: list[str] = []
    monkeypatch.setattr(
        experiment_module,
        "build_default_engine",
        lambda *args, **kwargs: calls.append("engine"),
    )

    with pytest.raises(RuntimeError, match="final state|residue"):
        task1_cli.prepare_final_command(_args(prepared))

    assert calls == []
    assert prepared.reader.final_open_count == 0


def _prepare_process_worker(
    workspace: str,
    development_dir: str,
    calibration_dir: str,
    scope: str,
    result_queue,
    *,
    ready=None,
    release=None,
    lock_attempted=None,
    drift_after_promotion: bool = False,
) -> None:
    import io
    from contextlib import redirect_stdout

    root = Path(workspace)
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    engine = replace(
        _runner_engine(reader),
        source_tree_sha256=source_tree_sha256(root),
    )
    experiment_module.build_default_engine = (
        lambda config, *, config_path, workspace: engine
    )
    if lock_attempted is not None:
        real_lock = experiment_module._process_lock

        def observed_lock(path: Path, *, timeout_seconds=None):
            lock_attempted.set()
            return real_lock(path, timeout_seconds=timeout_seconds)

        experiment_module._process_lock = observed_lock
    if ready is not None:
        actual_hash = engine.source_tree_sha256
        observations = 0

        def observed_source_tree(path: Path) -> str:
            nonlocal observations
            observations += 1
            if observations == 2:
                ready.set()
                if not release.wait(15):
                    raise RuntimeError("synthetic preparation holder was not released")
                if drift_after_promotion:
                    return "f" * 64
            return actual_hash

        task1_cli.source_tree_sha256 = observed_source_tree
    args = build_parser().parse_args(
        [
            "prepare-final",
            "--workspace",
            workspace,
            "--development-dir",
            development_dir,
            "--calibration-dir",
            calibration_dir,
            "--approval-scope",
            scope,
        ]
    )
    output = io.StringIO()
    try:
        with redirect_stdout(output):
            task1_cli.prepare_final_command(args)
        result_queue.put(
            ("prepare", "ok", json.loads(output.getvalue())["status"], reader.final_open_count)
        )
    except BaseException as error:
        result_queue.put(
            ("prepare", "error", type(error).__name__, str(error), reader.final_open_count)
        )


def _final_process_worker(
    workspace: str,
    calibration_dir: str,
    authorization_path: str,
    result_queue,
    *,
    ready=None,
    release=None,
    lock_attempted=None,
    fit_started=None,
) -> None:
    root = Path(workspace)
    _, _, outcomes = _runner_manifest_and_frames()
    reader = _RecordingOutcomeReader(outcomes)
    engine = replace(
        _runner_engine(reader),
        source_tree_sha256=source_tree_sha256(root),
    )
    if fit_started is not None:
        real_executor = engine.executor

        def observed_executor(request):
            fit_started.set()
            return real_executor(request)

        engine = replace(engine, executor=observed_executor)
    if lock_attempted is not None:
        real_lock = experiment_module._process_lock

        def observed_lock(path: Path, *, timeout_seconds=None):
            lock_attempted.set()
            return real_lock(path, timeout_seconds=timeout_seconds)

        experiment_module._process_lock = observed_lock

    def hold_after_claim(phase: str) -> None:
        if ready is not None and phase == "after_final_outcome_claim":
            ready.set()
            if not release.wait(15):
                raise RuntimeError("synthetic final holder was not released")

    try:
        result = run_final_2024(
            _runner_config(),
            Path(calibration_dir),
            engine=engine,
            workspace=root,
            config_path=Path("configs/task1.yaml"),
            authorization_path=Path(authorization_path),
            failure_injector=hold_after_claim,
        )
        result_queue.put(("final", "ok", result.status, reader.final_open_count))
    except BaseException as error:
        result_queue.put(
            ("final", "error", type(error).__name__, str(error), reader.final_open_count)
        )


def _crash_part_holder(workspace: str, ready) -> None:
    root = Path(workspace)
    target = root / "artifacts/task1/final_2024_authorization.json"
    with experiment_module._final_lifecycle_lock(root):
        provenance_module._write_json_temporary(target, {"synthetic": True})
        ready.set()
        time.sleep(60)


def _join_or_terminate(*processes) -> None:
    for process in processes:
        process.join(timeout=20)
    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)


def test_identical_and_conflicting_prepare_processes_serialize(
    prepared: _SyntheticPreparation,
) -> None:
    for scopes, expected in (
        (("same", "same"), {"created", "unchanged"}),
        (("scope A", "scope B"), {"created", "error"}),
    ):
        target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
        target.unlink(missing_ok=True)
        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        processes = [
            context.Process(
                target=_prepare_process_worker,
                args=(
                    str(prepared.workspace),
                    str(prepared.development_dir),
                    str(prepared.calibration_dir),
                    scope,
                    queue,
                ),
            )
            for scope in scopes
        ]
        for process in processes:
            process.start()
        _join_or_terminate(*processes)
        assert all(process.exitcode == 0 for process in processes)
        records = [queue.get(timeout=5) for _ in processes]
        statuses = {
            record[2] if record[1] == "ok" else record[1]
            for record in records
        }
        assert statuses == expected
        assert all(record[-1] == 0 for record in records)
        stored = experiment_module._load_json_no_duplicates(target)
        assert stored["approval_scope"] in scopes


def test_post_promotion_delete_blocks_unchanged_adopter_until_invalidation(
    prepared: _SyntheticPreparation,
) -> None:
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    attempted = context.Event()
    queue = context.Queue()
    common = (
        str(prepared.workspace),
        str(prepared.development_dir),
        str(prepared.calibration_dir),
    )
    creator = context.Process(
        target=_prepare_process_worker,
        args=(*common, "same", queue),
        kwargs={
            "ready": ready,
            "release": release,
            "drift_after_promotion": True,
        },
    )
    adopter = context.Process(
        target=_prepare_process_worker,
        args=(*common, "same", queue),
        kwargs={"lock_attempted": attempted},
    )
    creator.start()
    assert ready.wait(15)
    adopter.start()
    assert attempted.wait(15)
    adopter.join(timeout=0.4)
    assert adopter.is_alive(), "adopter escaped the lifecycle lock before invalidation"
    release.set()
    _join_or_terminate(creator, adopter)

    records = [queue.get(timeout=5) for _ in range(2)]
    assert any(record[1] == "error" and "after publication" in record[3] for record in records)
    assert any(record[1] == "ok" and record[2] == "created" for record in records)
    assert not any(record[1] == "ok" and record[2] == "unchanged" for record in records)
    assert all(record[-1] == 0 for record in records)


@pytest.mark.parametrize("order", ("prepare-first", "final-first"))
def test_prepare_and_final_processes_share_one_lifecycle_authority(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    order: str,
) -> None:
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    ready = context.Event()
    release = context.Event()
    attempted = context.Event()
    fit_started = context.Event()
    authorization = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    common_prepare = (
        str(prepared.workspace),
        str(prepared.development_dir),
        str(prepared.calibration_dir),
        "shared scope",
        queue,
    )
    common_final = (
        str(prepared.workspace),
        str(prepared.calibration_dir),
        str(authorization),
        queue,
    )

    if order == "prepare-first":
        holder = context.Process(
            target=_prepare_process_worker,
            args=common_prepare,
            kwargs={"ready": ready, "release": release},
        )
        waiter = context.Process(
            target=_final_process_worker,
            args=common_final,
            kwargs={
                "lock_attempted": attempted,
                "fit_started": fit_started,
            },
        )
        holder.start()
        assert ready.wait(15)
        waiter.start()
        assert attempted.wait(15)
        waiter.join(timeout=0.4)
        root = prepared.workspace / "artifacts/task1"
        assert waiter.is_alive()
        assert not fit_started.is_set()
        assert not (root / "final_2024_outcome_open_attempt.json").exists()
        assert not (root / "final_2024_outcome_open_claim.json").exists()
        release.set()
        _join_or_terminate(holder, waiter)
        records = [queue.get(timeout=5) for _ in range(2)]
        assert {record[:3] for record in records} == {
            ("prepare", "ok", "created"),
            ("final", "ok", "created"),
        }
    else:
        _bind_engine(monkeypatch, prepared)
        task1_cli.prepare_final_command(_args(prepared, "shared scope"))
        capsys.readouterr()
        holder = context.Process(
            target=_final_process_worker,
            args=common_final,
            kwargs={"ready": ready, "release": release},
        )
        waiter = context.Process(
            target=_prepare_process_worker,
            args=common_prepare,
            kwargs={"lock_attempted": attempted},
        )
        holder.start()
        assert ready.wait(15)
        waiter.start()
        assert attempted.wait(15)
        waiter.join(timeout=0.4)
        assert waiter.is_alive()
        release.set()
        _join_or_terminate(holder, waiter)
        records = [queue.get(timeout=5) for _ in range(2)]
        assert any(record[:3] == ("final", "ok", "created") for record in records)
        assert any(
            record[0:2] == ("prepare", "error") and "final state" in record[3]
            for record in records
        )
    assert all(record[-1] in {0, 1} for record in records)
    assert next(record for record in records if record[0] == "prepare")[-1] == 0


@pytest.mark.parametrize("phase", ("temporary-write", "promotion"))
def test_caught_writer_failures_remove_owned_part_and_open_no_final_outcome(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    _bind_engine(monkeypatch, prepared)
    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    if phase == "temporary-write":
        real_fdopen = provenance_module.os.fdopen

        class FailingWriter:
            def __init__(self, descriptor, *args, **kwargs):
                self.stream = real_fdopen(descriptor, *args, **kwargs)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self.stream.close()
                return False

            def write(self, payload):
                raise OSError("synthetic temporary write failure")

        monkeypatch.setattr(provenance_module.os, "fdopen", FailingWriter)
    else:
        monkeypatch.setattr(
            provenance_module,
            "_replace_with_permission_retry",
            lambda source, destination: (_ for _ in ()).throw(
                OSError("synthetic promotion failure")
            ),
        )

    with pytest.raises(OSError, match="synthetic"):
        task1_cli.prepare_final_command(_args(prepared))

    assert not target.exists()
    assert list(target.parent.glob(f".{target.name}.*.part")) == []
    assert prepared.reader.final_open_count == 0


def test_cleanup_failure_is_reported_with_surviving_residue(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _bind_engine(monkeypatch, prepared)
    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    real_unlink = provenance_module.Path.unlink

    monkeypatch.setattr(
        provenance_module,
        "_replace_with_permission_retry",
        lambda source, destination: (_ for _ in ()).throw(
            OSError("synthetic promotion failure")
        ),
    )

    def refuse_part_cleanup(path: Path, *args, **kwargs):
        if path.name.endswith(".part"):
            raise OSError("synthetic cleanup failure")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(provenance_module.Path, "unlink", refuse_part_cleanup)

    with pytest.raises(RuntimeError, match="temporary cleanup failed.*residue survives=True"):
        task1_cli.prepare_final_command(_args(prepared))

    residues = list(target.parent.glob(f".{target.name}.*.part"))
    assert len(residues) == 1
    assert not target.exists()
    assert prepared.reader.final_open_count == 0


def test_spawned_abrupt_death_leaves_part_and_later_preparation_refuses_it(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    child = context.Process(
        target=_crash_part_holder,
        args=(str(prepared.workspace), ready),
    )
    child.start()
    assert ready.wait(15)
    target = prepared.workspace / "artifacts/task1/final_2024_authorization.json"
    residues = list(target.parent.glob(f".{target.name}.*.part"))
    assert len(residues) == 1
    assert not target.exists()
    child.terminate()
    child.join(timeout=10)
    assert not child.is_alive()

    with experiment_module._final_lifecycle_lock(prepared.workspace):
        pass
    _bind_engine(monkeypatch, prepared)
    with pytest.raises(RuntimeError, match="temporary residue"):
        task1_cli.prepare_final_command(_args(prepared))
    assert residues[0].is_file()
    assert not target.exists()
    assert prepared.reader.final_open_count == 0
    residues[0].unlink()


def test_prepare_succeeds_when_sealed_source_opener_would_raise(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def forbidden_open():
        raise AssertionError("sealed source opener was invoked")

    prepared.reader.store._final_source_opener = forbidden_open
    _bind_engine(monkeypatch, prepared)

    assert task1_cli.prepare_final_command(_args(prepared)) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "created"
    assert prepared.reader.final_open_count == 0


def test_run_final_cli_holds_lifecycle_lock_through_result_printing(
    prepared: _SyntheticPreparation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    authorization = build_final_authorization(
        _runner_config(),
        prepared.development_dir,
        prepared.calibration_dir,
        prepared.engine,
        config_path=Path("configs/task1.yaml"),
        approval_scope="synthetic final CLI lock",
    )
    authorization_path = prepared.workspace / "synthetic-final-authorization.json"
    authorization_path.write_text(
        json.dumps(authorization, sort_keys=True), encoding="utf-8"
    )
    _bind_engine(monkeypatch, prepared)
    active = False
    observed: list[tuple[Path, float | None]] = []
    real_print = print

    @contextmanager
    def recording_lock(path: Path, *, timeout_seconds=None):
        nonlocal active
        observed.append((Path(path), timeout_seconds))
        assert not active
        active = True
        try:
            yield
        finally:
            active = False

    def guarded_print(*values, **kwargs):
        assert active
        return real_print(*values, **kwargs)

    monkeypatch.setattr(experiment_module, "_process_lock", recording_lock)
    monkeypatch.setattr("builtins.print", guarded_print)
    args = build_parser().parse_args(
        [
            "run-final",
            "--workspace",
            str(prepared.workspace),
            "--calibration-dir",
            str(prepared.calibration_dir),
            "--authorization",
            str(authorization_path),
        ]
    )

    assert task1_cli.run_final_command(args) == 0

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "created"
    assert observed == [
        (
            prepared.workspace / "artifacts/task1/.final_2024.publish.lock",
            None,
        )
    ]
    assert prepared.reader.final_open_count == 1
