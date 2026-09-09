from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from task2.config import load_task2_config
from task2.flc_genome import encode_parameters, repair_genome
from task2.flc_optimisation import (
    FLCValidationCheckpoint,
    build_flc_ga_config,
    load_optimisation_partitions,
    optimise_flc_seed,
    run_flc_optimisation,
    run_flc_probe,
    select_by_validation,
    validation_rmse,
    verify_flc_selection,
)
from task2.artifacts import ArtifactConflictError, canonical_json_bytes
from task2.genetic import GAConfig
from task2.reference_data import ReferenceSplit, generate_reference_data, split_reference_data


@pytest.fixture(scope='module')
def optimisation_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split = split_reference_data(generate_reference_data(1200, seed=7085), seed=7085)
    return split.train, split.validation, split.test


def test_optimisation_loader_never_opens_or_exposes_the_held_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_test_access(self):
        raise AssertionError('held test split was opened during optimisation')

    monkeypatch.setattr(ReferenceSplit, 'test', property(forbidden_test_access))
    partitions = load_optimisation_partitions(load_task2_config())

    assert len(partitions.training) == 720
    assert len(partitions.validation) == 240
    assert set(partitions.training['split'].astype(str)) == {'train'}
    assert set(partitions.validation['split'].astype(str)) == {'validation'}
    assert not hasattr(partitions, 'test')


def test_validation_metric_accepts_only_the_exact_validation_partition(
    optimisation_frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    training, validation, held_test = optimisation_frames
    config = load_task2_config()
    manual = encode_parameters(config.flc)

    assert validation_rmse(manual, validation, template=config.flc) >= 0.0
    with pytest.raises(ValueError, match='only validation'):
        validation_rmse(manual, training, template=config.flc)
    with pytest.raises(ValueError, match='only validation'):
        validation_rmse(manual, held_test, template=config.flc)


def test_seed_optimisation_records_one_validation_checkpoint_per_generation(
    optimisation_frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    training, validation, _ = optimisation_frames
    original_training = training.copy(deep=True)
    original_validation = validation.copy(deep=True)
    config = load_task2_config()
    ga_config = GAConfig(
        population_size=8,
        generations=2,
        elite_count=2,
        tournament_size=3,
        mutation_probability=1.0 / 30.0,
    )

    result = optimise_flc_seed(
        training,
        validation,
        config=config,
        seed=7085,
        ga_config=ga_config,
    )

    assert result.seed == 7085
    assert result.evaluations == 8 + 2 * 6
    assert result.manual_seeded is True
    assert [item.generation for item in result.checkpoints] == [0, 1, 2]
    assert len(result.checkpoints) == 3
    np.testing.assert_array_equal(
        result.training_history,
        [item.training_fitness for item in result.checkpoints],
    )
    assert all(np.isfinite(item.validation_rmse) for item in result.checkpoints)
    assert all(item.genome.flags.writeable is False for item in result.checkpoints)
    pd.testing.assert_frame_equal(training, original_training)
    pd.testing.assert_frame_equal(validation, original_validation)


def test_production_ga_contract_has_exact_budget_and_121_checkpoints() -> None:
    ga_config = build_flc_ga_config(load_task2_config())

    assert ga_config.population_size == 80
    assert ga_config.generations == 120
    assert ga_config.elite_count == 2
    assert ga_config.tournament_size == 3
    assert ga_config.mutation_probability == pytest.approx(1.0 / 30.0)
    assert ga_config.population_size + ga_config.generations * (
        ga_config.population_size - ga_config.elite_count
    ) == 9_440
    assert 5 * 9_440 == 47_200
    assert 5 * (ga_config.generations + 1) == 605


def test_global_selection_is_lexicographic_and_archives_real_101_grid_rejection() -> None:
    config = load_task2_config()
    manual = encode_parameters(config.flc)
    unsafe = repair_genome(np.linspace(-100.0, 100.0, 30, dtype=np.float64))
    checkpoints = (
        FLCValidationCheckpoint(7086, 0, 0.4, 1.0, manual),
        FLCValidationCheckpoint(7085, 2, 0.3, 1.0, manual),
        FLCValidationCheckpoint(7085, 1, 0.2, 1.0, unsafe),
    )

    selection = select_by_validation(
        checkpoints,
        template=config.flc,
        diagnostics=config.diagnostics,
    )

    assert selection.candidate_count == 3
    assert selection.selected.seed == 7085
    assert selection.selected.generation == 2
    assert selection.selected.validation_rmse == 1.0
    assert selection.high_resolution_points == 101
    assert [(item.seed, item.generation) for item in selection.rejections] == [(7085, 1)]
    assert selection.rejections[0].reason == '101x101_monotonicity_violation'


def test_n2_seed_runs_are_independent_and_repeatable(
    optimisation_frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    training, validation, _ = optimisation_frames
    config = load_task2_config()
    ga_config = GAConfig(
        population_size=6,
        generations=1,
        elite_count=2,
        tournament_size=3,
        mutation_probability=1.0 / 30.0,
    )
    first = optimise_flc_seed(
        training,
        validation,
        config=config,
        seed=7085,
        ga_config=ga_config,
    )
    repeat = optimise_flc_seed(
        training,
        validation,
        config=config,
        seed=7085,
        ga_config=ga_config,
    )
    second = optimise_flc_seed(
        training,
        validation,
        config=config,
        seed=7086,
        ga_config=ga_config,
    )

    np.testing.assert_array_equal(first.training_history, repeat.training_history)
    for left, right in zip(first.checkpoints, repeat.checkpoints, strict=True):
        np.testing.assert_array_equal(left.genome, right.genome)
        assert left.validation_rmse == right.validation_rmse
    assert first.initial_population_sha256 != second.initial_population_sha256


def test_seed_artifacts_and_atomic_selection_are_complete_idempotent_and_no_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_test_access(self):
        raise AssertionError('held test split was opened by the full optimisation workflow')

    monkeypatch.setattr(ReferenceSplit, 'test', property(forbidden_test_access))
    config = load_task2_config()
    ga_config = GAConfig(
        population_size=6,
        generations=1,
        elite_count=2,
        tournament_size=3,
        mutation_probability=1.0 / 30.0,
    )
    artifact_root = tmp_path / 'task2'

    first = run_flc_optimisation(
        config=config,
        repo_root=Path(__file__).resolve().parents[2],
        artifact_root=artifact_root,
        seeds=(7085, 7086),
        ga_config=ga_config,
    )
    before = first.selection_manifest_path.read_bytes()
    manifest = json.loads(before)
    repeated = run_flc_optimisation(
        config=config,
        repo_root=Path(__file__).resolve().parents[2],
        artifact_root=artifact_root,
        seeds=(7085, 7086),
        ga_config=ga_config,
    )
    verified = verify_flc_selection(artifact_root=artifact_root)

    assert first.created is True
    assert repeated.created is False
    assert first.selection_manifest_path.read_bytes() == before
    checkpoint_path = artifact_root / 'checkpoints' / 'flc-validation-selection.json'
    checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
    assert checkpoint['selection_manifest_sha256'] == first.selection_manifest_sha256
    assert len(first.seed_paths) == 2
    assert all(path.is_dir() for path in first.seed_paths)
    assert manifest['held_test_status'] == 'sealed_not_accessed'
    assert manifest['seeds'] == [7085, 7086]
    assert manifest['training_evaluations_total'] == 20
    assert manifest['validation_checkpoints_total'] == 4
    assert manifest['selection']['surface_101']['feasible'] is True
    assert set(manifest['data']['partitions']) == {'train', 'validation'}
    assert verified['valid'] is True
    assert verified['selection_manifest_sha256'] == first.selection_manifest_sha256


def test_partial_failure_after_seed_finalisation_resumes_without_reoptimising(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import task2.flc_optimisation as module

    config = load_task2_config()
    ga_config = GAConfig(
        population_size=6,
        generations=0,
        elite_count=2,
        tournament_size=3,
        mutation_probability=1.0 / 30.0,
    )
    artifact_root = tmp_path / 'task2'
    first = run_flc_optimisation(
        config=config,
        repo_root=Path(__file__).resolve().parents[2],
        artifact_root=artifact_root,
        seeds=(7085,),
        ga_config=ga_config,
    )
    first.selection_manifest_path.unlink()

    def forbidden_reoptimisation(*args, **kwargs):
        raise AssertionError('a finalised seed was recomputed after checkpoint failure')

    monkeypatch.setattr(module, 'optimise_flc_seed', forbidden_reoptimisation)
    resumed = run_flc_optimisation(
        config=config,
        repo_root=Path(__file__).resolve().parents[2],
        artifact_root=artifact_root,
        seeds=(7085,),
        ga_config=ga_config,
    )

    assert resumed.created is True
    assert resumed.seed_paths == first.seed_paths
    assert resumed.selection_manifest_path.is_file()


def test_seed_artifact_tampering_fails_selection_verification(tmp_path: Path) -> None:
    config = load_task2_config()
    artifact_root = tmp_path / 'task2'
    result = run_flc_optimisation(
        config=config,
        repo_root=Path(__file__).resolve().parents[2],
        artifact_root=artifact_root,
        seeds=(7085,),
        ga_config=GAConfig(
            population_size=6,
            generations=0,
            elite_count=2,
            tournament_size=3,
            mutation_probability=1.0 / 30.0,
        ),
    )
    (result.seed_paths[0] / 'seed_result.json').write_text('tampered', encoding='utf-8')

    with pytest.raises(ArtifactConflictError, match='integrity'):
        verify_flc_selection(artifact_root=artifact_root)


def test_selection_manifest_tampering_fails_hash_verification(tmp_path: Path) -> None:
    config = load_task2_config()
    artifact_root = tmp_path / 'task2'
    result = run_flc_optimisation(
        config=config,
        repo_root=Path(__file__).resolve().parents[2],
        artifact_root=artifact_root,
        seeds=(7085,),
        ga_config=GAConfig(
            population_size=6,
            generations=0,
            elite_count=2,
            tournament_size=3,
            mutation_probability=1.0 / 30.0,
        ),
    )
    manifest = json.loads(result.selection_manifest_path.read_text(encoding='utf-8'))
    manifest['training_evaluations_total'] += 1
    result.selection_manifest_path.write_bytes(canonical_json_bytes(manifest))

    with pytest.raises(ArtifactConflictError, match='hash disagrees'):
        verify_flc_selection(artifact_root=artifact_root)


def test_optimise_flc_probe_cli_is_explicit_and_does_not_publish(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import task2.cli as cli

    observed: dict[str, object] = {}

    def fake_probe(*, config, seed, generations):
        observed.update(seed=seed, generations=generations, config=config)
        return {
            'mode': 'probe',
            'seed': seed,
            'generations': generations,
            'training_evaluations': 470,
            'validation_checkpoints': 6,
            'elapsed_seconds': 1.0,
            'peak_traced_memory_mib': 2.0,
            'projected_full_seconds': 100.0,
            'projected_full_hours': 100.0 / 3600.0,
            'held_test_status': 'sealed_not_accessed',
        }

    monkeypatch.setattr(cli, 'run_flc_probe', fake_probe)
    assert cli.main(['optimise-flc', '--probe', '--generations', '5']) == 0
    payload = json.loads(capsys.readouterr().out)

    assert observed['seed'] == 7085
    assert observed['generations'] == 5
    assert payload['mode'] == 'probe'
    assert payload['held_test_status'] == 'sealed_not_accessed'
    assert payload['validation_checkpoints'] == 6


def test_probe_public_interface_is_reachable() -> None:
    assert callable(run_flc_probe)
