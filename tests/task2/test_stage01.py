from __future__ import annotations

from io import BytesIO
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

import task2.cli as stage_cli
from task2.artifacts import ArtifactConflictError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_PAYLOAD_PATHS = {
    "manifest.json",
    "source_manifest.json",
    "pytest.log",
    "pytest_summary.json",
    "part1/flc_architecture.png",
    "part1/manual_memberships.png",
    "part1/rule_table.csv",
    "part1/rule_activations.json",
    "part1/rule_activations.png",
    "part1/manual_control_surface.npz",
    "part1/manual_control_surface.png",
    "part1/cold_start_trace.csv",
    "part1/cold_start_trace.png",
    "part1/demo_snapshot.png",
    "part2/reference_split_manifest.json",
    "part2/genome_contract.json",
    "part2/ga_probe.json",
    "part3/cec_source_audit.json",
    "part3/cec_function_checks.json",
}
EXPECTED_ANCHORS = {
    "strong_cooling",
    "strong_heating",
    "neutral",
    "cold_weather_light_heating",
    "hot_weather_light_cooling",
}


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode("utf-8")


def _passing_pytest_evidence() -> tuple[bytes, dict[str, object]]:
    log = b"tests/task2: deterministic integration fixture\n137 passed\n"
    return log, {
        "schema_version": 1,
        "command": ["python", "-m", "pytest", "tests/task2", "-q"],
        "exit_code": 0,
        "collected": 137,
        "passed": 137,
        "failed": 0,
        "errors": 0,
        "skipped": 0,
        "log_sha256": hashlib.sha256(log).hexdigest(),
    }


def _blank_png() -> bytes:
    stream = BytesIO()
    figure = plt.figure(figsize=(1.2, 0.8), dpi=100, facecolor='white')
    try:
        figure.savefig(stream, format='png', facecolor='white')
    finally:
        plt.close(figure)
    return stream.getvalue()


def test_stage01_integration_contract_and_installed_commands_are_exposed() -> None:
    for name in (
        "create_stage01_bundle",
        "validate_stage01_payloads",
        "build_stage01",
        "verify_stage01",
    ):
        assert callable(getattr(stage_cli, name, None)), name

    parser = stage_cli.build_parser()
    command_action = next(action for action in parser._actions if action.dest == "command")
    assert {"build-stage01", "verify-stage01"} <= set(command_action.choices)


@pytest.fixture(scope="module")
def stage_bundle():
    log, summary = _passing_pytest_evidence()
    return stage_cli.create_stage01_bundle(
        repo_root=PROJECT_ROOT,
        pytest_log=log,
        pytest_summary=summary,
    )


@pytest.fixture(scope="module")
def published_stage01(tmp_path_factory: pytest.TempPathFactory):
    artifact_root = tmp_path_factory.mktemp("stage01-published") / "task2"
    log, summary = _passing_pytest_evidence()
    result = stage_cli.build_stage01(
        repo_root=PROJECT_ROOT,
        artifact_root=artifact_root,
        pytest_log=log,
        pytest_summary=summary,
    )
    return artifact_root, result, log, summary


def test_bundle_is_byte_deterministic_and_contains_the_exact_required_payload(stage_bundle) -> None:
    log, summary = _passing_pytest_evidence()
    repeated = stage_cli.create_stage01_bundle(
        repo_root=PROJECT_ROOT,
        pytest_log=log,
        pytest_summary=summary,
    )

    assert set(stage_bundle.payloads) == EXPECTED_PAYLOAD_PATHS
    assert stage_bundle.identity == repeated.identity
    assert stage_bundle.run_id == repeated.run_id
    assert stage_bundle.payloads == repeated.payloads
    assert stage_bundle.payloads["part1/manual_control_surface.npz"] == repeated.payloads[
        "part1/manual_control_surface.npz"
    ]
    assert stage_bundle.payloads["part1/demo_snapshot.png"] == repeated.payloads[
        "part1/demo_snapshot.png"
    ]
    stage_cli.validate_stage01_payloads(stage_bundle.payloads, stage_bundle.identity)


def test_payload_contains_all_behavioral_and_foundation_evidence(stage_bundle) -> None:
    payloads = stage_bundle.payloads
    activations = json.loads(payloads["part1/rule_activations.json"])
    assert set(activations["cases"]) == EXPECTED_ANCHORS
    assert all(case["active_rules"] for case in activations["cases"].values())

    with np.load(BytesIO(payloads["part1/manual_control_surface.npz"])) as surface:
        assert surface["surface_41"].shape == (41, 41)
        assert surface["surface_101"].shape == (101, 101)
        assert bool(surface["feasible_41"]) is True
        assert bool(surface["feasible_101"]) is True

    split = json.loads(payloads["part2/reference_split_manifest.json"])
    assert split["source_type"] == "synthetic_expert_policy"
    assert [split["partitions"][name]["count"] for name in ("train", "validation", "test")] == [
        720,
        240,
        240,
    ]
    genome = json.loads(payloads["part2/genome_contract.json"])
    assert genome["mamdani_gene_count"] == 30
    assert genome["zero_order_sugeno_gene_count"] == 31
    assert genome["first_order_sugeno_gene_count"] == 61
    assert genome["repair_idempotent"] is True
    ga_probe = json.loads(payloads["part2/ga_probe.json"])
    assert ga_probe["best_fitness"] < ga_probe["initial_best_fitness"]

    cec_checks = json.loads(payloads["part3/cec_function_checks.json"])
    assert set(cec_checks["checks"]) == {"f6_d2", "f6_d10", "f9_d2", "f9_d10"}
    assert all(item["optimum_error"] <= 1e-10 for item in cec_checks["checks"].values())


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("zero_tests", "collected"),
        ("failed_test", "pytest"),
        ("empty_output", "non-empty"),
        ("blank_demo", "blank"),
        ("missing_anchor", "anchor"),
        ("incomplete_cec", "CEC"),
        ("missing_file", "required"),
    ],
)
def test_stage_gate_rejects_vacuous_or_incomplete_evidence(stage_bundle, mutation: str, match: str) -> None:
    payloads = dict(stage_bundle.payloads)
    if mutation in {"zero_tests", "failed_test"}:
        summary = json.loads(payloads["pytest_summary.json"])
        if mutation == "zero_tests":
            summary.update(collected=0, passed=0)
        else:
            summary.update(exit_code=1, collected=137, passed=136, failed=1)
        payloads["pytest_summary.json"] = _json_bytes(summary)
    elif mutation == "empty_output":
        payloads["part1/manual_memberships.png"] = b""
    elif mutation == "blank_demo":
        payloads["part1/demo_snapshot.png"] = _blank_png()
    elif mutation == "missing_anchor":
        activations = json.loads(payloads["part1/rule_activations.json"])
        activations["cases"].pop("neutral")
        payloads["part1/rule_activations.json"] = _json_bytes(activations)
    elif mutation == "incomplete_cec":
        checks = json.loads(payloads["part3/cec_function_checks.json"])
        checks["checks"].pop("f9_d10")
        payloads["part3/cec_function_checks.json"] = _json_bytes(checks)
    else:
        payloads.pop("part2/ga_probe.json")

    with pytest.raises(ValueError, match=match):
        stage_cli.validate_stage01_payloads(payloads, stage_bundle.identity)


def test_publication_is_idempotent_identity_bound_and_historically_verifiable(
    published_stage01,
    tmp_path: Path,
) -> None:
    artifact_root, first, log, summary = published_stage01
    checkpoint_before = first.checkpoint_path.read_bytes()

    second = stage_cli.build_stage01(
        repo_root=PROJECT_ROOT,
        artifact_root=artifact_root,
        pytest_log=log,
        pytest_summary=summary,
    )
    left = stage_cli.verify_stage01(artifact_root=artifact_root)
    right = stage_cli.verify_stage01(artifact_root=artifact_root)

    assert first.created is True
    assert second.created is False
    assert first.run_id == second.run_id == left["run_id"] == right["run_id"]
    assert left == right
    assert first.checkpoint_path.read_bytes() == checkpoint_before
    assert left["valid"] is True
    assert left["payload_paths"] == sorted(EXPECTED_PAYLOAD_PATHS)

    unrelated_future_tree = tmp_path / "future-tree"
    unrelated_future_tree.mkdir()
    assert stage_cli.verify_stage01(
        artifact_root=artifact_root,
        repo_root=unrelated_future_tree,
        check_current_source=False,
    )["valid"] is True
    with pytest.raises((FileNotFoundError, ValueError), match="source"):
        stage_cli.verify_stage01(
            artifact_root=artifact_root,
            repo_root=unrelated_future_tree,
            check_current_source=True,
        )


def test_final_tampering_and_checkpoint_identity_disagreement_fail_closed(
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "task2"
    log, summary = _passing_pytest_evidence()
    result = stage_cli.build_stage01(
        repo_root=PROJECT_ROOT,
        artifact_root=artifact_root,
        pytest_log=log,
        pytest_summary=summary,
    )
    (result.final_path / "part2" / "ga_probe.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ArtifactConflictError, match="integrity"):
        stage_cli.verify_stage01(artifact_root=artifact_root)

    second_root = tmp_path / "task2-checkpoint"
    second = stage_cli.build_stage01(
        repo_root=PROJECT_ROOT,
        artifact_root=second_root,
        pytest_log=log,
        pytest_summary=summary,
    )
    checkpoint = json.loads(second.checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["identity"]["source_sha256"] = "0" * 64
    second.checkpoint_path.write_bytes(_json_bytes(checkpoint))
    with pytest.raises(ValueError, match="identity"):
        stage_cli.verify_stage01(artifact_root=second_root)


def test_build_and_verify_cli_are_cwd_independent_and_reuse_the_checkpoint(
    published_stage01,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    artifact_root, _, _, _ = published_stage01
    monkeypatch.chdir(tmp_path)

    assert stage_cli.main(["verify-stage01", "--artifact-root", str(artifact_root)]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["valid"] is True
    assert stage_cli.main(["build-stage01", "--artifact-root", str(artifact_root)]) == 0
    rebuilt = json.loads(capsys.readouterr().out)
    assert rebuilt["created"] is False
