from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from task2.artifacts import ArtifactConflictError
from task2.config import load_task2_config, manual_parameters
from task2.flc_finalisation import (
    FLC_FINALISATION_SOURCE_PATHS,
    HELD_ROWS,
    finalise_flc,
    finaliser_source_manifest,
    generate_held_reference_partition,
    held_metrics,
)
from task2.flc_optimisation import load_optimisation_partitions
from task2.reference_data import SOURCE_TYPE, expert_policy

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "task2_historical"
SELECTION_MANIFEST = FIXTURE_ROOT / "flc_selection_manifest.json"


@pytest.fixture
def historical_finalisation_inputs(tmp_path):
    """Pair retained selection with its verified source, independently of live edits.

    Copying and publication both stay in the test directory. The production source
    identity check remains active; this fixture never changes the recorded identity.
    """
    from task2.flc_optimisation import FLC_OPTIMISATION_SOURCE_PATHS, _source_manifest

    original_repo = tmp_path / "historical-source"
    original_repo.mkdir()
    required = set(FLC_OPTIMISATION_SOURCE_PATHS) | set(FLC_FINALISATION_SOURCE_PATHS)
    required.add("configs/task2.yaml")
    inventory = json.loads((FIXTURE_ROOT / "source_manifest.json").read_text())
    assert set(inventory["files"]) == required
    for relative in sorted(required):
        target = (original_repo / relative).resolve()
        assert target.is_relative_to(original_repo.resolve())
        payload = (FIXTURE_ROOT / "source" / relative).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == inventory["files"][relative]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    selection_path = original_repo / "flc_selection_manifest.json"
    selection_path.write_bytes(SELECTION_MANIFEST.read_bytes())
    selected = json.loads(selection_path.read_text(encoding="utf-8"))
    assert _source_manifest(original_repo)["source_sha256"] == selected["identity"]["source_sha256"]
    config = load_task2_config(original_repo / "configs/task2.yaml")
    return original_repo, config, selection_path


def _config():
    return load_task2_config()


def _held(config):
    return generate_held_reference_partition(
        config.reference_data.count,
        config.seeds.lhs_stream[0],
        config.seeds.split_stream[0],
    )


def test_held_partition_has_the_frozen_shape() -> None:
    frame, manifest = _held(_config())
    assert len(frame) == HELD_ROWS == 240
    assert tuple(frame.columns) == (
        "sample_id",
        "error",
        "outdoor",
        "target_command",
        "source_type",
        "split",
    )
    assert set(frame["split"].astype(str)) == {"test"}
    assert set(frame["source_type"].astype(str)) == {SOURCE_TYPE}
    assert frame["sample_id"].is_unique
    assert manifest["count"] == 240


def test_held_partition_is_disjoint_from_train_and_validation() -> None:
    config = _config()
    frame, _ = _held(config)
    partitions = load_optimisation_partitions(config)
    held = set(frame["sample_id"].astype(str))
    train = set(partitions.training["sample_id"].astype(str))
    validation = set(partitions.validation["sample_id"].astype(str))
    assert held & train == set()
    assert held & validation == set()
    assert len(held | train | validation) == config.reference_data.count


def test_held_targets_follow_the_documented_expert_policy() -> None:
    frame, _ = _held(_config())
    expected = expert_policy(
        frame["error"].to_numpy(dtype=np.float64),
        frame["outdoor"].to_numpy(dtype=np.float64),
    )
    assert np.allclose(
        frame["target_command"].to_numpy(dtype=np.float64),
        expected,
        rtol=0.0,
        atol=1e-12,
    )


def test_held_partition_is_deterministic() -> None:
    config = _config()
    first, first_manifest = _held(config)
    second, second_manifest = _held(config)
    assert first_manifest["frame_sha256"] == second_manifest["frame_sha256"]
    assert first_manifest["sample_ids_sha256"] == second_manifest["sample_ids_sha256"]
    pd.testing.assert_frame_equal(first, second)


def test_held_metrics_match_a_direct_computation() -> None:
    config = _config()
    frame, _ = _held(config)
    manifest = json.loads(SELECTION_MANIFEST.read_text(encoding="utf-8"))
    genome = np.asarray(manifest["selection"]["genome"], dtype=np.float64)
    scores = held_metrics(genome, frame, template=manual_parameters(config))

    from task2.flc import MamdaniFLC
    from task2.flc_genome import decode_genome, repair_genome

    ordered = frame.sort_values("sample_id", kind="stable")
    predicted = MamdaniFLC(
        decode_genome(repair_genome(genome), template=manual_parameters(config))
    ).predict(
        ordered["error"].to_numpy(dtype=np.float64),
        ordered["outdoor"].to_numpy(dtype=np.float64),
    ).command
    target = ordered["target_command"].to_numpy(dtype=np.float64)
    expected_rmse = float(np.sqrt(np.mean(np.square(predicted - target))))
    assert scores["rmse"] == pytest.approx(expected_rmse, rel=0.0, abs=1e-12)
    assert scores["mae"] == pytest.approx(
        float(np.mean(np.abs(predicted - target))), rel=0.0, abs=1e-12
    )
    assert scores["rows"] == 240


def test_held_metrics_reject_a_non_held_frame() -> None:
    config = _config()
    partitions = load_optimisation_partitions(config)
    manifest = json.loads(SELECTION_MANIFEST.read_text(encoding="utf-8"))
    genome = np.asarray(manifest["selection"]["genome"], dtype=np.float64)
    with pytest.raises(ValueError):
        held_metrics(genome, partitions.validation, template=manual_parameters(config))


def test_finaliser_source_manifest_excludes_the_optimisation_allowlist() -> None:
    from task2.flc_optimisation import FLC_OPTIMISATION_SOURCE_PATHS

    overlap = set(FLC_FINALISATION_SOURCE_PATHS) & set(FLC_OPTIMISATION_SOURCE_PATHS)
    assert overlap == set(), (
        "the finaliser must not be hashed into the frozen optimisation identity"
    )
    manifest = finaliser_source_manifest(".")
    assert set(manifest["files"]) == set(FLC_FINALISATION_SOURCE_PATHS)
    assert len(manifest["source_sha256"]) == 64


def test_finalise_refuses_when_the_optimisation_source_changed(tmp_path) -> None:
    manifest = json.loads(SELECTION_MANIFEST.read_text(encoding="utf-8"))
    manifest["identity"]["source_sha256"] = "0" * 64
    tampered = tmp_path / "flc_selection_manifest.json"
    tampered.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="optimisation source identity"):
        finalise_flc(
            _config(),
            selection_manifest_path=tampered,
            repo_root=".",
            output_path=tmp_path / "out.json",
        )


def test_finalise_refuses_a_selection_that_already_opened_the_seal(tmp_path) -> None:
    manifest = json.loads(SELECTION_MANIFEST.read_text(encoding="utf-8"))
    manifest["held_test_status"] = "opened"
    tampered = tmp_path / "flc_selection_manifest.json"
    tampered.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="sealed_not_accessed"):
        finalise_flc(
            _config(),
            selection_manifest_path=tampered,
            repo_root=".",
            output_path=tmp_path / "out.json",
        )


def test_finalise_publishes_manual_and_optimised_held_results(tmp_path, historical_finalisation_inputs) -> None:
    original_repo, config, selection_path = historical_finalisation_inputs
    output = tmp_path / "flc_finalisation_manifest.json"
    record = finalise_flc(
        config,
        selection_manifest_path=selection_path,
        repo_root=original_repo,
        output_path=output,
    )
    assert output.is_file()
    stored = json.loads(output.read_text(encoding="utf-8"))
    assert stored == record

    assert record["held_test_status"] == "opened_once"
    assert record["upstream"]["selection_identity_sha256"] == json.loads(
        selection_path.read_text(encoding="utf-8")
    )["identity_sha256"]

    for arm in ("optimised", "manual"):
        scores = record["results"][arm]
        assert scores["rows"] == 240
        assert scores["rmse"] > 0.0
        assert np.isfinite(scores["rmse"])
    assert record["held_partition"]["count"] == 240
    assert len(record["identity"]["finaliser_source_sha256"]) == 64
    assert len(record["identity"]["optimisation_source_sha256"]) == 64


def test_finalise_is_write_once(tmp_path, historical_finalisation_inputs) -> None:
    original_repo, config, selection_path = historical_finalisation_inputs
    output = tmp_path / "flc_finalisation_manifest.json"
    finalise_flc(
        config,
        selection_manifest_path=selection_path,
        repo_root=original_repo,
        output_path=output,
    )
    output.write_text(json.dumps({"schema_version": 1, "tampered": True}), encoding="utf-8")
    with pytest.raises(ArtifactConflictError):
        finalise_flc(
            config,
            selection_manifest_path=selection_path,
            repo_root=original_repo,
            output_path=output,
        )


def test_finalise_is_reproducible(tmp_path, historical_finalisation_inputs) -> None:
    original_repo, config, selection_path = historical_finalisation_inputs
    first = finalise_flc(
        config,
        selection_manifest_path=selection_path,
        repo_root=original_repo,
        output_path=tmp_path / "a.json",
    )
    second = finalise_flc(
        config,
        selection_manifest_path=selection_path,
        repo_root=original_repo,
        output_path=tmp_path / "b.json",
    )
    assert first == second


def test_current_operational_revision_cannot_finalise_historical_selection(tmp_path, monkeypatch) -> None:
    """A real live-source mismatch must stop before labels or publication are reached."""
    import task2.flc_finalisation as finalisation
    from task2.flc_optimisation import _source_manifest

    selection = json.loads(SELECTION_MANIFEST.read_text(encoding="utf-8"))
    assert _source_manifest(".")["source_sha256"] != selection["identity"]["source_sha256"]
    output = tmp_path / "must-not-exist.json"
    original_selection = SELECTION_MANIFEST.read_bytes()

    def labels_must_remain_unopened(*args, **kwargs):
        pytest.fail("source mismatch reached held-label generation")

    monkeypatch.setattr(finalisation, "generate_held_reference_partition", labels_must_remain_unopened)
    with pytest.raises(RuntimeError, match="optimisation source identity changed"):
        finalise_flc(
            _config(),
            selection_manifest_path=SELECTION_MANIFEST,
            repo_root=".",
            output_path=output,
        )
    assert not output.exists()
    assert SELECTION_MANIFEST.read_bytes() == original_selection
