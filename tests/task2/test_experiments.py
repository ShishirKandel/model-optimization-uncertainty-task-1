from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from task2.artifacts import (
    ArtifactConflictError,
    ArtifactRun,
    canonical_json_sha256,
    sha256_file,
)
from task2.cec2005 import CEC_SUPPORT_SHA256
from task2.cec_optimisers import (
    OptimisationResult,
    cec_algorithm_parameters,
    initial_population_sha256,
)
from task2.config import canonical_config_hash, load_task2_config
from task2.experiments import (
    CEC_ALGORITHMS,
    CEC_RUN_SCHEMA_VERSION,
    CECRunRecord,
    CECRunSpec,
    cec_experiment_source_manifest,
    cec_initial_population,
    cec_record_from_optimisation,
    cec_record_from_payload,
    cec_record_payload,
    execute_cec_spec,
    load_cec_record,
    planned_cec_runs,
    publish_cec_record,
    run_cec_matrix,
    summarise_cec_convergence,
    summarise_cec_runs,
)


CONFIG_SHA256 = canonical_config_hash(load_task2_config())
SOURCE_SHA256 = "b" * 64


def _identity(
    input_sha256: str,
    config_sha256: str = CONFIG_SHA256,
) -> dict[str, str]:
    return {
        "config_sha256": config_sha256,
        "source_sha256": SOURCE_SHA256,
        "input_sha256": input_sha256,
        "cec_support_sha256": CEC_SUPPORT_SHA256,
    }


def _readonly(values: np.ndarray, dtype=np.float64) -> np.ndarray:
    result = np.asarray(values, dtype=dtype).copy()
    result.setflags(write=False)
    return result


def _fake_record(spec: CECRunSpec) -> CECRunRecord:
    bias = 390.0 if spec.function == "f6" else -330.0
    algorithm_offset = 0.0 if spec.algorithm == "ga" else 0.25
    function_offset = 0.5 if spec.function == "f6" else 1.0
    error = function_offset + algorithm_offset + (spec.seed - 7085) / 100.0
    evaluations = np.arange(100, spec.budget + 1, 100, dtype=np.int64)
    errors = np.linspace(error + 10.0, error, len(evaluations))
    return CECRunRecord(
        schema_version=CEC_RUN_SCHEMA_VERSION,
        run_id=spec.run_id,
        function=spec.function,
        dimension=spec.dimension,
        algorithm=spec.algorithm,
        seed=spec.seed,
        budget=spec.budget,
        evaluations=spec.budget,
        best_point=_readonly(np.zeros(spec.dimension)),
        raw_objective=bias + error,
        bias=bias,
        final_error=error,
        negative_error_clamped=False,
        runtime_seconds=0.5,
        initial_population_sha256=initial_population_sha256(
            cec_initial_population(spec)
        ),
        initial_seed_sequence=(spec.seed, 0),
        optimiser_seed_sequence=(
            spec.seed,
            1 if spec.algorithm == "ga" else 2,
        ),
        parameters=cec_algorithm_parameters(
            spec.algorithm,
            spec.dimension,
            spec.budget,
        ),
        checkpoint_evaluations=_readonly(evaluations, np.int64),
        checkpoint_raw_best=_readonly(errors + bias),
        checkpoint_error=_readonly(errors),
        config_sha256=CONFIG_SHA256,
        source_sha256=SOURCE_SHA256,
        cec_support_sha256=CEC_SUPPORT_SHA256,
    )


def test_planned_matrix_is_unique_complete_and_budget_exact() -> None:
    config = load_task2_config()
    specs = planned_cec_runs(config)

    assert len(specs) == 2 * 2 * 2 * 15 == 120
    assert len({spec.run_id for spec in specs}) == 120
    assert CEC_ALGORITHMS == ("ga", "pso")
    assert {spec.function for spec in specs} == {"f6", "f9"}
    assert {spec.dimension for spec in specs} == {2, 10}
    assert {spec.seed for spec in specs} == set(range(7085, 7100))
    assert {spec.budget for spec in specs if spec.dimension == 2} == {20_000}
    assert {spec.budget for spec in specs if spec.dimension == 10} == {100_000}
    assert sum(spec.budget for spec in specs) == 7_200_000

    with pytest.raises(ValueError, match="7085"):
        replace(
            config,
            seeds=replace(config.seeds, cec=tuple(range(1, 16))),
        )
    bypassed = load_task2_config()
    object.__setattr__(bypassed.seeds, "cec", tuple(range(1, 16)))
    with pytest.raises(ValueError, match="7085"):
        planned_cec_runs(bypassed)


def test_initial_population_is_shared_by_algorithms_and_stream_is_frozen() -> None:
    ga = CECRunSpec("f6", 10, "ga", 7085, 100_000)
    pso = CECRunSpec("f6", 10, "pso", 7085, 100_000)
    changed = CECRunSpec("f6", 10, "ga", 7086, 100_000)

    ga_population = cec_initial_population(ga)
    pso_population = cec_initial_population(pso)
    repeated = cec_initial_population(ga)
    changed_population = cec_initial_population(changed)

    np.testing.assert_array_equal(ga_population, pso_population)
    np.testing.assert_array_equal(ga_population, repeated)
    assert initial_population_sha256(ga_population) == initial_population_sha256(
        pso_population
    )
    assert not np.array_equal(ga_population, changed_population)
    assert ga_population.flags.writeable is False
    assert np.all(ga_population >= -100.0)
    assert np.all(ga_population <= 100.0)


def test_one_real_full_budget_spec_has_auditable_result() -> None:
    spec = CECRunSpec("f9", 2, "pso", 7085, 20_000)
    record = execute_cec_spec(
        spec,
        config_sha256=CONFIG_SHA256,
        source_sha256=SOURCE_SHA256,
        cec_support_sha256=CEC_SUPPORT_SHA256,
    )

    assert record.run_id == spec.run_id
    assert record.evaluations == record.budget == 20_000
    assert record.checkpoint_evaluations[0] == 100
    assert record.checkpoint_evaluations[-1] == 20_000
    assert len(record.checkpoint_evaluations) == 200
    assert record.final_error >= 0.0
    assert record.raw_objective == record.bias + record.final_error
    assert record.initial_seed_sequence == (7085, 0)
    assert record.optimiser_seed_sequence == (7085, 2)
    assert record.parameters['inertia_schedule'] == (
        'linear_executed_updates_endpoints_inclusive'
    )
    assert record.parameters['update_count'] == 199
    assert record.parameters['middle_update_index'] == 99
    assert record.parameters['middle_preupdate_evaluations'] == 10_000
    assert record.parameters['middle_inertia'] == pytest.approx(0.65)
    assert record.parameters['final_update_index'] == 198
    assert record.parameters['final_preupdate_evaluations'] == 19_900
    assert record.parameters['final_batch_size'] == 100
    assert record.parameters['final_inertia'] == 0.4


def test_error_below_official_bias_fails_and_roundoff_is_flagged() -> None:
    spec = CECRunSpec("f9", 2, "ga", 7085, 20_000)
    initial = cec_initial_population(spec)
    checkpoints = np.arange(100, 20_001, 100, dtype=np.int64)
    below = OptimisationResult(
        algorithm="ga",
        best_point=np.zeros(2),
        best_value=-330.00001,
        evaluations=20_000,
        initial_best_value=-329.0,
        initial_population_sha256=initial_population_sha256(initial),
        checkpoint_evaluations=checkpoints,
        checkpoint_best=np.linspace(-329.0, -330.00001, len(checkpoints)),
        final_population=initial,
    )
    with pytest.raises(ValueError, match="below the official optimum"):
        cec_record_from_optimisation(
            spec,
            below,
            runtime_seconds=1.0,
            config_sha256=CONFIG_SHA256,
            source_sha256=SOURCE_SHA256,
            cec_support_sha256=CEC_SUPPORT_SHA256,
        )

    roundoff = replace(
        below,
        best_value=-330.00000000001,
        checkpoint_best=_readonly(
            np.linspace(-329.0, -330.00000000001, len(checkpoints))
        ),
    )
    record = cec_record_from_optimisation(
        spec,
        roundoff,
        runtime_seconds=1.0,
        config_sha256=CONFIG_SHA256,
        source_sha256=SOURCE_SHA256,
        cec_support_sha256=CEC_SUPPORT_SHA256,
    )
    assert record.final_error == 0.0
    assert record.negative_error_clamped is True


def test_record_payload_roundtrip_is_strict_and_defensive() -> None:
    record = _fake_record(CECRunSpec("f6", 2, "ga", 7085, 20_000))
    payload = cec_record_payload(record)
    restored = cec_record_from_payload(payload)

    assert restored == record
    assert restored.best_point.flags.writeable is False
    assert restored.checkpoint_error.flags.writeable is False
    payload["unexpected"] = 1
    with pytest.raises(ValueError, match="unexpected"):
        cec_record_from_payload(payload)

    fractional = cec_record_payload(record)
    fractional["checkpoint_evaluations"][0] = 100.5
    with pytest.raises(TypeError, match="integer"):
        cec_record_from_payload(fractional)

    boolean_parameter = cec_record_payload(record)
    boolean_parameter["parameters"]["population"] = True
    with pytest.raises(TypeError, match="integer"):
        cec_record_from_payload(boolean_parameter)


def test_persisted_record_rejects_function_out_of_bounds_best_point() -> None:
    record = _fake_record(CECRunSpec('f9', 2, 'ga', 7085, 20_000))
    payload = cec_record_payload(record)
    payload['best_point'] = [999.0, 999.0]

    with pytest.raises(ValueError, match='best_point.*bounds'):
        cec_record_from_payload(payload)


def test_objective_consistency_policy_has_no_hidden_budget_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import task2.experiments as experiments

    record = _fake_record(CECRunSpec('f9', 2, 'ga', 7085, 20_000))

    def forbidden_audit(*_args, **_kwargs):
        raise AssertionError('record parsing spent an unrecorded objective evaluation')

    monkeypatch.setattr(experiments, 'cec_function', forbidden_audit)
    assert experiments.CEC_OBJECTIVE_CONSISTENCY_POLICY == (
        'optimizer_return_bound_to_final_checkpoint; '
        'no post-budget objective re-evaluation'
    )
    assert cec_record_from_payload(cec_record_payload(record)) == record


def _literal_execution_attempt(
    spec: CECRunSpec,
    identity: dict[str, str],
) -> dict[str, object]:
    return {
        'schema_version': 1,
        'status': 'execution_attempt_may_have_started',
        'run_id': spec.run_id,
        'function': spec.function,
        'dimension': spec.dimension,
        'algorithm': spec.algorithm,
        'seed': spec.seed,
        'budget': spec.budget,
        'identity': dict(sorted(identity.items())),
        'recovery_policy': 'fail_closed_manual_new_experiment_identity',
    }


def test_publication_rejects_markerless_record_without_writing_result(
    tmp_path: Path,
) -> None:
    record = _fake_record(CECRunSpec("f6", 2, "ga", 7085, 20_000))
    root = tmp_path / "cec-runs"
    identity = _identity(record.initial_population_sha256)

    messages = []
    for _ in range(2):
        with pytest.raises(
            ArtifactConflictError,
            match='execution-attempt',
        ) as caught:
            publish_cec_record(root, record, identity)
        messages.append(str(caught.value))

    assert messages[0] == messages[1]
    assert not (root / record.run_id).exists()
    staging = list(root.glob('.*.staging'))
    assert len(staging) == 1
    assert (staging[0] / '.artifact-identity.json').is_file()
    assert not (staging[0] / 'execution-attempt.json').exists()
    assert not (staging[0] / 'result.json').exists()


def test_marker_bound_record_publication_reuses_exact_and_rejects_conflict(
    tmp_path: Path,
) -> None:
    spec = CECRunSpec("f6", 2, "ga", 7085, 20_000)
    record = _fake_record(spec)
    root = tmp_path / "cec-runs"
    identity = _identity(record.initial_population_sha256)
    staged = ArtifactRun.open(root, record.run_id, identity)
    staged.write_json(
        'execution-attempt.json',
        _literal_execution_attempt(spec, identity),
    )
    first = publish_cec_record(root, record, identity)
    repeated = publish_cec_record(root, record, identity)
    concurrent_equivalent = publish_cec_record(
        root,
        replace(record, runtime_seconds=record.runtime_seconds + 1.0),
        identity,
    )

    assert first.created is True
    assert repeated.created is False
    assert concurrent_equivalent.created is False
    assert load_cec_record(first.path) == record
    assert (first.path / 'execution-attempt.json').is_file()
    with pytest.raises(ArtifactConflictError):
        publish_cec_record(
            root,
            record,
            _identity(record.initial_population_sha256, "f" * 64),
        )


def test_publication_rejects_attempt_marker_with_wrong_identity(
    tmp_path: Path,
) -> None:
    spec = CECRunSpec('f9', 2, 'pso', 7085, 20_000)
    record = _fake_record(spec)
    root = tmp_path / 'cec-runs'
    identity = _identity(record.initial_population_sha256)
    wrong_attempt = _literal_execution_attempt(spec, identity)
    wrong_attempt['identity'] = {
        **identity,
        'source_sha256': 'f' * 64,
    }
    staged = ArtifactRun.open(root, record.run_id, identity)
    staged.write_json('execution-attempt.json', wrong_attempt)

    with pytest.raises(ArtifactConflictError, match='execution-attempt.*identity'):
        publish_cec_record(root, record, identity)

    assert not (root / record.run_id).exists()
    assert (staged.staging_path / 'execution-attempt.json').is_file()
    assert not (staged.staging_path / 'result.json').exists()


def test_publication_rejects_legacy_markerless_final(
    tmp_path: Path,
) -> None:
    spec = CECRunSpec('f9', 2, 'pso', 7085, 20_000)
    record = _fake_record(spec)
    root = tmp_path / 'cec-runs'
    identity = _identity(record.initial_population_sha256)
    staged = ArtifactRun.open(root, record.run_id, identity)
    staged.write_json('result.json', cec_record_payload(record))
    legacy = staged.finalize(required_paths=('result.json',))

    with pytest.raises(ArtifactConflictError, match='execution-attempt'):
        publish_cec_record(root, record, identity)

    assert legacy.path.is_dir()
    assert not (legacy.path / 'execution-attempt.json').exists()


def test_publication_rejects_final_attempt_marker_with_wrong_identity(
    tmp_path: Path,
) -> None:
    spec = CECRunSpec('f9', 2, 'pso', 7085, 20_000)
    record = _fake_record(spec)
    root = tmp_path / 'cec-runs'
    identity = _identity(record.initial_population_sha256)
    wrong_attempt = _literal_execution_attempt(spec, identity)
    wrong_attempt['identity'] = {
        **identity,
        'source_sha256': 'f' * 64,
    }
    staged = ArtifactRun.open(root, record.run_id, identity)
    staged.write_json('execution-attempt.json', wrong_attempt)
    staged.write_json('result.json', cec_record_payload(record))
    corrupt = staged.finalize(
        required_paths=('execution-attempt.json', 'result.json')
    )

    with pytest.raises(
        ArtifactConflictError,
        match='finalized.*execution-attempt.*identity',
    ):
        publish_cec_record(root, record, identity)

    assert corrupt.path.is_dir()
    assert (corrupt.path / 'execution-attempt.json').is_file()


def test_matrix_runner_resumes_exact_seed_artifact_without_reexecution(
    tmp_path: Path,
) -> None:
    config = load_task2_config()
    spec = next(
        item
        for item in planned_cec_runs(config)
        if item.function == "f9"
        and item.dimension == 2
        and item.algorithm == "pso"
        and item.seed == 7085
    )
    events: list[bool] = []
    first = run_cec_matrix(
        config,
        artifact_root=tmp_path / "runs",
        source_sha256=SOURCE_SHA256,
        specs=(spec,),
        progress=lambda _spec, _index, _total, reused: events.append(reused),
    )
    repeated = run_cec_matrix(
        config,
        artifact_root=tmp_path / "runs",
        source_sha256=SOURCE_SHA256,
        specs=(spec,),
        progress=lambda _spec, _index, _total, reused: events.append(reused),
    )

    assert first == repeated
    assert events == [False, True]
    assert len(list((tmp_path / "runs").glob("f9-d02-pso-s7085"))) == 1


def test_wrong_algorithm_staged_record_cannot_promote_any_final_run(
    tmp_path: Path,
) -> None:
    config = load_task2_config()
    specs = planned_cec_runs(config)
    ga_spec = next(
        item
        for item in specs
        if item.function == "f6"
        and item.dimension == 2
        and item.algorithm == "ga"
        and item.seed == 7085
    )
    pso_spec = replace(ga_spec, algorithm="pso")
    wrong_record = _fake_record(pso_spec)
    root = tmp_path / "runs"
    identity = _identity(wrong_record.initial_population_sha256)
    ga_staging = ArtifactRun.open(root, ga_spec.run_id, identity)
    ga_staging.write_json("result.json", cec_record_payload(wrong_record))

    with pytest.raises(ArtifactConflictError, match="staged"):
        run_cec_matrix(
            config,
            artifact_root=root,
            source_sha256=SOURCE_SHA256,
            specs=(ga_spec,),
        )
    final_directories = [
        path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")
    ]
    assert final_directories == []


def test_two_fresh_processes_execute_the_same_seed_only_once(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    artifact_root = tmp_path / "runs"
    counter = tmp_path / "execute-calls.txt"
    child = r"""
import sys
import time
from pathlib import Path

repo_root = Path(sys.argv[1])
artifact_root = Path(sys.argv[2])
counter = Path(sys.argv[3])
sys.path.insert(0, str(repo_root / 'src'))

import task2.experiments as experiments
from task2.config import load_task2_config

original = experiments.execute_cec_spec
def counted(*args, **kwargs):
    with counter.open('a', encoding='utf-8') as handle:
        handle.write('execute\n')
        handle.flush()
    time.sleep(0.75)
    return original(*args, **kwargs)

experiments.execute_cec_spec = counted
config = load_task2_config(repo_root / 'configs' / 'task2.yaml')
spec = next(
    item for item in experiments.planned_cec_runs(config)
    if item.function == 'f9'
    and item.dimension == 2
    and item.algorithm == 'pso'
    and item.seed == 7085
)
records = experiments.run_cec_matrix(
    config,
    artifact_root=artifact_root,
    source_sha256='b' * 64,
    specs=(spec,),
)
print(records[0].run_id)
"""
    command = [
        sys.executable,
        "-c",
        child,
        str(repo_root),
        str(artifact_root),
        str(counter),
    ]
    first = subprocess.Popen(
        command,
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    second = subprocess.Popen(
        command,
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    first_stdout, first_stderr = first.communicate(timeout=60)
    second_stdout, second_stderr = second.communicate(timeout=60)

    assert first.returncode == 0, first_stderr
    assert second.returncode == 0, second_stderr
    assert first_stdout.strip() == "f9-d02-pso-s7085"
    assert second_stdout.strip() == "f9-d02-pso-s7085"
    assert counter.read_text(encoding="utf-8").splitlines() == ["execute"]


def test_post_completion_owner_death_fails_closed_without_second_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import task2.experiments as experiments

    repo_root = Path(__file__).resolve().parents[2]
    artifact_root = tmp_path / 'runs'
    counter = tmp_path / 'completed-budgets.txt'
    child = r'''
import os
import runpy
import sys
from pathlib import Path

repo_root = Path(sys.argv[1])
artifact_root = Path(sys.argv[2])
counter = Path(sys.argv[3])
sys.path.insert(0, str(repo_root / 'src'))

import task2.experiments as experiments
from task2.config import load_task2_config

namespace = runpy.run_path(
    str(repo_root / 'tests' / 'task2' / 'test_experiments.py')
)
fake_record = namespace['_fake_record']

def completed(spec, **kwargs):
    with counter.open('a', encoding='utf-8') as handle:
        handle.write('20000\n')
        handle.flush()
    return fake_record(spec)

original_assert = experiments._assert_record_matches_requested_spec
def die_after_completed_return(record, spec, identity, *, state):
    original_assert(record, spec, identity, state=state)
    if state == 'computed':
        os._exit(73)

experiments.execute_cec_spec = completed
experiments._assert_record_matches_requested_spec = die_after_completed_return
config = load_task2_config(repo_root / 'configs' / 'task2.yaml')
spec = next(
    item for item in experiments.planned_cec_runs(config)
    if item.function == 'f9'
    and item.dimension == 2
    and item.algorithm == 'pso'
    and item.seed == 7085
)
experiments.run_cec_matrix(
    config,
    artifact_root=artifact_root,
    source_sha256='b' * 64,
    specs=(spec,),
)
'''
    crashed = subprocess.run(
        [sys.executable, '-c', child, str(repo_root), str(artifact_root), str(counter)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert crashed.returncode == 73
    assert counter.read_text(encoding='utf-8').splitlines() == ['20000']

    config = load_task2_config()
    spec = next(
        item for item in planned_cec_runs(config)
        if item.function == 'f9'
        and item.dimension == 2
        and item.algorithm == 'pso'
        and item.seed == 7085
    )

    def forbidden_second_execution(requested, **_kwargs):
        with counter.open('a', encoding='utf-8') as handle:
            handle.write(str(requested.budget) + '\n')
        return _fake_record(requested)

    monkeypatch.setattr(experiments, 'execute_cec_spec', forbidden_second_execution)
    messages = []
    for _attempt in range(2):
        with pytest.raises(ArtifactConflictError, match='ambiguous.*new experiment identity') as caught:
            run_cec_matrix(
                config,
                artifact_root=artifact_root,
                source_sha256=SOURCE_SHA256,
                specs=(spec,),
            )
        messages.append(str(caught.value))

    assert messages[0] == messages[1]
    assert counter.read_text(encoding='utf-8').splitlines() == ['20000']
    assert not (artifact_root / spec.run_id).exists()
    staging = list(artifact_root.glob('.*.staging'))
    assert len(staging) == 1
    attempt = json.loads((staging[0] / 'execution-attempt.json').read_text(encoding='utf-8'))
    assert attempt['status'] == 'execution_attempt_may_have_started'
    assert attempt['run_id'] == spec.run_id
    assert attempt['budget'] == 20_000
    assert attempt['recovery_policy'] == 'fail_closed_manual_new_experiment_identity'


def test_identity_only_state_proven_before_attempt_marker_can_recover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import task2.experiments as experiments

    config = load_task2_config()
    spec = next(
        item for item in planned_cec_runs(config)
        if item.function == 'f9'
        and item.dimension == 2
        and item.algorithm == 'pso'
        and item.seed == 7085
    )
    artifact_root = tmp_path / 'runs'
    identity = _identity(initial_population_sha256(cec_initial_population(spec)))
    identity_only = ArtifactRun.open(artifact_root, spec.run_id, identity)
    assert not (identity_only.staging_path / 'execution-attempt.json').exists()
    calls = []
    monkeypatch.setattr(
        experiments,
        'execute_cec_spec',
        lambda requested, **_kwargs: calls.append(requested.run_id)
        or _fake_record(requested),
    )

    recovered = run_cec_matrix(
        config,
        artifact_root=artifact_root,
        source_sha256=SOURCE_SHA256,
        specs=(spec,),
    )

    assert calls == [spec.run_id]
    assert recovered == (_fake_record(spec),)
    assert (artifact_root / spec.run_id / 'execution-attempt.json').is_file()
    assert (artifact_root / spec.run_id / 'result.json').is_file()
    assert list(artifact_root.glob('*.staging')) == []


def test_owner_death_inside_executor_after_attempt_marker_is_ambiguous(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import task2.experiments as experiments

    repo_root = Path(__file__).resolve().parents[2]
    artifact_root = tmp_path / 'runs'
    marker = tmp_path / 'owner-entered.txt'
    child = r'''
import os
import sys
from pathlib import Path

repo_root = Path(sys.argv[1])
artifact_root = Path(sys.argv[2])
marker = Path(sys.argv[3])
sys.path.insert(0, str(repo_root / 'src'))

import task2.experiments as experiments
from task2.config import load_task2_config

def crash(*args, **kwargs):
    marker.write_text('entered', encoding='utf-8')
    os._exit(73)

experiments.execute_cec_spec = crash
config = load_task2_config(repo_root / 'configs' / 'task2.yaml')
spec = next(
    item for item in experiments.planned_cec_runs(config)
    if item.function == 'f9'
    and item.dimension == 2
    and item.algorithm == 'pso'
    and item.seed == 7085
)
experiments.run_cec_matrix(
    config,
    artifact_root=artifact_root,
    source_sha256='b' * 64,
    specs=(spec,),
)
'''
    crashed = subprocess.run(
        [sys.executable, '-c', child, str(repo_root), str(artifact_root), str(marker)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert crashed.returncode == 73
    assert marker.read_text(encoding='utf-8') == 'entered'

    config = load_task2_config()
    spec = next(
        item for item in planned_cec_runs(config)
        if item.function == 'f9'
        and item.dimension == 2
        and item.algorithm == 'pso'
        and item.seed == 7085
    )
    monkeypatch.setattr(
        experiments,
        'execute_cec_spec',
        lambda requested, **_kwargs: pytest.fail(
            f'unexpected second execution for {requested.run_id}'
        ),
    )
    with pytest.raises(ArtifactConflictError, match='ambiguous.*new experiment identity'):
        run_cec_matrix(
            config,
            artifact_root=artifact_root,
            source_sha256=SOURCE_SHA256,
            specs=(spec,),
        )

    assert not (artifact_root / spec.run_id).exists()
    staging = list(artifact_root.glob('.*.staging'))
    assert len(staging) == 1
    assert (staging[0] / 'execution-attempt.json').is_file()
    assert not (staging[0] / 'result.json').exists()


def test_complete_valid_staging_after_attempt_promotes_without_reexecution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import task2.experiments as experiments

    config = load_task2_config()
    spec = next(
        item for item in planned_cec_runs(config)
        if item.function == 'f9'
        and item.dimension == 2
        and item.algorithm == 'pso'
        and item.seed == 7085
    )
    record = _fake_record(spec)
    identity = _identity(record.initial_population_sha256)
    artifact_root = tmp_path / 'runs'
    staged = ArtifactRun.open(artifact_root, spec.run_id, identity)
    staged.write_json(
        'execution-attempt.json',
        experiments._execution_attempt_payload(spec, identity),
    )
    staged.write_json('result.json', cec_record_payload(record))
    monkeypatch.setattr(
        experiments,
        'execute_cec_spec',
        lambda requested, **_kwargs: pytest.fail(
            f'unexpected execution for complete staged {requested.run_id}'
        ),
    )

    recovered = run_cec_matrix(
        config,
        artifact_root=artifact_root,
        source_sha256=SOURCE_SHA256,
        specs=(spec,),
    )

    assert recovered == (record,)
    assert (artifact_root / spec.run_id / 'execution-attempt.json').is_file()
    assert (artifact_root / spec.run_id / 'result.json').is_file()
    assert not staged.staging_path.exists()


def test_cec_source_manifest_covers_the_complete_experiment_seam() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    manifest = cec_experiment_source_manifest(repo_root)

    assert len(manifest["source_sha256"]) == 64
    assert set(manifest["files"]) == set(manifest["paths"])
    assert "src/task2/experiments.py" in manifest["files"]
    assert "tests/task2/test_experiments.py" in manifest["files"]
    assert {
        'src/task2/cli.py',
        'src/task2/plots.py',
        'tests/task2/test_cec_plots.py',
    } <= set(manifest['files'])


def test_convergence_quantiles_transform_each_seed_before_aggregation() -> None:
    config = load_task2_config()
    records = [_fake_record(spec) for spec in planned_cec_runs(config)]
    transformed_errors = [1.0] * 4 + [10_000.0] * 11
    replacement_by_seed = dict(zip(config.seeds.cec, transformed_errors, strict=True))
    changed = []
    for record in records:
        if (
            record.function == 'f6'
            and record.dimension == 2
            and record.algorithm == 'ga'
        ):
            error = replacement_by_seed[record.seed]
            changed.append(
                replace(
                    record,
                    raw_objective=record.bias + error,
                    final_error=error,
                    checkpoint_raw_best=np.full(
                        record.checkpoint_raw_best.shape,
                        record.bias + error,
                    ),
                    checkpoint_error=np.full(
                        record.checkpoint_error.shape,
                        error,
                    ),
                )
            )
        else:
            changed.append(record)

    rows = summarise_cec_convergence(changed, config)
    row = next(
        item
        for item in rows
        if item['function'] == 'f6'
        and item['dimension'] == 2
        and item['algorithm'] == 'ga'
    )

    assert set(row) == {
        'function',
        'dimension',
        'algorithm',
        'evaluations',
        'q1_log10_error',
        'median_log10_error',
        'q3_log10_error',
    }
    assert set(row['q1_log10_error']) == {2.0}
    assert set(row['median_log10_error']) == {4.0}
    assert set(row['q3_log10_error']) == {4.0}


def test_run_cec_cli_uses_and_publishes_computed_source_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json
    import task2.cli as cli

    source_hash = 'c' * 64
    manifest = {
        'schema_version': 1,
        'inventory': 'task2-cec-experiment-source',
        'paths': ['src/task2/cli.py'],
        'files': {
            'src/task2/cli.py': {
                'sha256': 'd' * 64,
                'size': 123,
            }
        },
        'source_sha256': source_hash,
    }
    observed = {}

    monkeypatch.setattr(
        cli,
        'cec_experiment_source_manifest',
        lambda root: manifest,
        raising=False,
    )

    def fake_run(config, **kwargs):
        observed.update(kwargs)
        return tuple(_fake_record(spec) for spec in planned_cec_runs(config))

    monkeypatch.setattr(cli, 'run_cec_matrix', fake_run, raising=False)
    artifact_root = tmp_path / 'cec'
    assert cli.main(
        ['run-cec', '--config', 'configs/task2.yaml', '--artifact-root', str(artifact_root)]
    ) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload['run_count'] == 120
    assert payload['source_sha256'] == source_hash
    assert observed['artifact_root'] == artifact_root
    assert observed['source_sha256'] == source_hash
    assert observed['data_dir'] == cli.REPO_ROOT / 'data' / 'raw' / 'cec2005'
    manifest_path = Path(payload['source_manifest_path'])
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text(encoding='utf-8')) == manifest


def test_probe_cec_cli_publishes_new_hash_named_v2_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import task2.cli as cli

    generated = {
        'schema_version': 2,
        'probe': 'focused-test-payload',
        'source_sha256': 'c' * 64,
        'runs': [],
    }
    observed = {}

    def fake_generate(config, **kwargs):
        observed['config'] = config
        observed.update(kwargs)
        return generated

    monkeypatch.setattr(cli, 'generate_cec_probe', fake_generate, raising=False)
    output_dir = tmp_path / 'probe-output'
    cec_root = tmp_path / 'cec-runs'
    assert cli.main(
        [
            'probe-cec',
            '--config',
            'configs/task2.yaml',
            '--output-dir',
            str(output_dir),
            '--cec-artifact-root',
            str(cec_root),
        ]
    ) == 0

    emitted = json.loads(capsys.readouterr().out)
    expected_sha = canonical_json_sha256(generated)
    path = Path(emitted['probe_path'])
    assert path.name == f'cec-10-percent-probe-v2-{expected_sha[:16]}.json'
    assert emitted['payload_sha256'] == expected_sha
    assert sha256_file(path) == expected_sha
    assert json.loads(path.read_text(encoding='utf-8')) == generated
    assert observed['repo_root'] == cli.REPO_ROOT
    assert observed['cec_artifact_root'] == cec_root


def test_probe_generator_reaches_source_audit_after_all_eight_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import task2.experiments as experiments

    class FakeFunction:
        def __init__(self, function_name: str) -> None:
            self.bounds = (-100.0, 100.0) if function_name == 'f6' else (-5.0, 5.0)
            self.bias = 390.0 if function_name == 'f6' else -330.0

        def __call__(self, points: np.ndarray) -> np.ndarray:
            return np.full(len(points), self.bias + 1.0, dtype=np.float64)

    def fake_optimiser(algorithm: str):
        def execute(objective, _bounds, *, budget, initial_population, rng):
            del rng
            checkpoint_values = []
            for _ in range(0, budget, 100):
                checkpoint_values.append(
                    float(objective(initial_population[:100])[0])
                )
            return OptimisationResult(
                algorithm=algorithm,
                best_point=np.zeros(initial_population.shape[1]),
                best_value=checkpoint_values[-1],
                evaluations=budget,
                initial_best_value=checkpoint_values[0],
                initial_population_sha256=initial_population_sha256(
                    initial_population
                ),
                checkpoint_evaluations=np.arange(
                    100,
                    budget + 1,
                    100,
                    dtype=np.int64,
                ),
                checkpoint_best=np.asarray(checkpoint_values),
                final_population=initial_population,
            )

        return execute

    monkeypatch.setattr(
        experiments,
        'cec_function',
        lambda function_name, _dimension, **_kwargs: FakeFunction(function_name),
    )
    monkeypatch.setattr(experiments, 'optimise_cec_ga', fake_optimiser('ga'))
    monkeypatch.setattr(experiments, 'optimise_cec_pso', fake_optimiser('pso'))

    payload = experiments.generate_cec_probe(
        load_task2_config(),
        repo_root=Path(__file__).resolve().parents[2],
        cec_artifact_root=tmp_path / 'cec-runs',
    )

    assert len(payload['runs']) == 8
    assert sum(
        row['objective_evaluations_observed'] for row in payload['runs']
    ) == 48_000
    assert payload['cec_support_sha256'] == CEC_SUPPORT_SHA256
    assert set(payload['cec_source_audit']['files']) == {'f6', 'f9'}


def test_summary_requires_all_120_unique_runs_and_reports_paired_statistics() -> None:
    config = load_task2_config()
    records = [_fake_record(spec) for spec in planned_cec_runs(config)]
    summary = summarise_cec_runs(records, config)

    assert len(summary["descriptive"]) == 8
    assert len(summary["paired_wilcoxon_holm"]) == 4
    for row in summary["descriptive"]:
        assert row["n"] == 15
        assert set(row) == {
            "function",
            "dimension",
            "algorithm",
            "n",
            "mean",
            "sample_sd",
            "median",
            "iqr",
            "best",
            "worst",
        }
    assert all(
        0.0 <= row["p_holm"] <= 1.0
        for row in summary["paired_wilcoxon_holm"]
    )
    anchored = next(
        row
        for row in summary['descriptive']
        if row['function'] == 'f6'
        and row['dimension'] == 2
        and row['algorithm'] == 'ga'
    )
    assert anchored['mean'] == pytest.approx(0.57)
    assert anchored['sample_sd'] == pytest.approx(0.044721359549995794)
    assert anchored['median'] == pytest.approx(0.57)
    assert anchored['iqr'] == pytest.approx(0.07)
    assert anchored['best'] == 0.5
    assert anchored['worst'] == 0.64
    paired_anchor = next(
        row
        for row in summary['paired_wilcoxon_holm']
        if row['function'] == 'f6' and row['dimension'] == 2
    )
    assert paired_anchor['median_paired_difference'] == -0.25
    assert paired_anchor['statistic'] == 0.0
    assert paired_anchor['p_raw'] == pytest.approx(0.00010751117672950055)
    assert paired_anchor['p_holm'] == pytest.approx(0.0004300447069180022)
    assert paired_anchor['reject_at_0_05'] is True

    with pytest.raises(ValueError, match="missing"):
        summarise_cec_runs(records[:-1], config)
    with pytest.raises(ValueError, match="duplicate"):
        summarise_cec_runs(records + [records[0]], config)
