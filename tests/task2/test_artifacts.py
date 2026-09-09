from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

import task2.artifacts as artifact_module
from task2.artifacts import (
    ArtifactConflictError,
    ArtifactRun,
    artifact_execution_claim,
    sha256_file,
)


def _identity(tag: str = "a") -> dict[str, str]:
    return {
        "config_sha256": tag * 64,
        "source_sha256": "b" * 64,
        "input_sha256": "c" * 64,
        "cec_support_sha256": "e" * 64,
    }


def test_same_hash_concurrent_finalizers_publish_exactly_once(tmp_path: Path) -> None:
    left = ArtifactRun.open(tmp_path, "run-001", _identity())
    right = ArtifactRun.open(tmp_path, "run-001", _identity())
    left.write_text("part2/result.txt", "complete\n")

    barrier = threading.Barrier(2)

    def finalise(run: ArtifactRun):
        barrier.wait(timeout=5)
        return run.finalize(required_paths=("part2/result.txt",))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(finalise, (left, right)))

    assert sorted(result.created for result in results) == [False, True]
    assert {result.path for result in results} == {tmp_path / "run-001"}
    assert (tmp_path / "run-001" / "part2" / "result.txt").read_text() == "complete\n"
    assert not left.staging_path.exists()


def test_same_hash_finalizers_are_serialized_across_processes(tmp_path: Path) -> None:
    root = tmp_path / "process-artifacts"
    source_root = Path(__file__).resolve().parents[2] / "src"
    child_code = """
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, sys.argv[1])
from task2.artifacts import ArtifactRun

root = Path(sys.argv[2])
identity = json.loads(sys.argv[3])
token = sys.argv[4]
run = ArtifactRun.open(root, "process-run", identity)
run.write_text("payload.txt", "same payload")
(root / f"ready-{token}").write_text("ready")
deadline = time.monotonic() + 10.0
while len(list(root.glob("ready-*"))) < 2:
    if time.monotonic() >= deadline:
        raise TimeoutError("peer process did not reach finalization barrier")
    time.sleep(0.01)
result = run.finalize(required_paths=("payload.txt",))
print(f"CREATED={int(result.created)}")
"""
    arguments = (
        str(source_root),
        str(root),
        json.dumps(_identity(), sort_keys=True),
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", child_code, *arguments, str(index)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for index in range(2)
    ]
    completed = [process.communicate(timeout=15) for process in processes]
    assert [process.returncode for process in processes] == [0, 0], completed
    assert sorted(output.strip() for output, _ in completed) == [
        "CREATED=0",
        "CREATED=1",
    ]
    assert (root / "process-run" / "payload.txt").read_text() == "same payload"
    assert not list(root.glob("*.staging"))


def test_interrupted_promotion_is_resumable_without_losing_staged_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ArtifactRun.open(tmp_path, "run-002", _identity())
    run.write_json("part3/check.json", {"complete": True})
    real_promote = run._promote
    attempts = 0

    def interrupt_once() -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("simulated interruption before atomic promotion")
        real_promote()

    monkeypatch.setattr(run, "_promote", interrupt_once)
    with pytest.raises(OSError, match="simulated interruption"):
        run.finalize(required_paths=("part3/check.json",))

    assert run.staging_path.exists()
    assert not run.final_path.exists()
    resumed = ArtifactRun.open(tmp_path, "run-002", _identity())
    assert json.loads((resumed.staging_path / "part3" / "check.json").read_text()) == {
        "complete": True
    }
    result = resumed.finalize(required_paths=("part3/check.json",))
    assert result.created is True


def test_mismatched_identity_cannot_overwrite_final_run(tmp_path: Path) -> None:
    original = ArtifactRun.open(tmp_path, "run-003", _identity("a"))
    original.write_text("payload.txt", "original")
    original.finalize(required_paths=("payload.txt",))
    original_hash = sha256_file(tmp_path / "run-003" / "payload.txt")

    conflict = ArtifactRun.open(tmp_path, "run-003", _identity("d"))
    conflict.write_text("payload.txt", "replacement")
    with pytest.raises(ArtifactConflictError, match="different identity"):
        conflict.finalize(required_paths=("payload.txt",))

    assert sha256_file(tmp_path / "run-003" / "payload.txt") == original_hash
    assert (tmp_path / "run-003" / "payload.txt").read_text() == "original"
    assert conflict.staging_path.is_dir()
    resumed = ArtifactRun.open(tmp_path, "run-003", _identity("d"))
    assert (resumed.staging_path / "payload.txt").read_text() == "replacement"
    assert resumed.discard_staging() is True
    assert not resumed.staging_path.exists()


def test_finalized_run_is_immutable_and_manifest_binds_file_hashes(tmp_path: Path) -> None:
    run = ArtifactRun.open(tmp_path, "run-004", _identity())
    run.write_bytes("nested/value.bin", b"abc")
    result = run.finalize(required_paths=("nested/value.bin",))

    state = json.loads((result.path / ".artifact-state.json").read_text())
    assert state["identity"] == _identity()
    assert state["files"]["nested/value.bin"] == {
        "sha256": sha256_file(result.path / "nested/value.bin"),
        "size": 3,
    }

    reopened = ArtifactRun.open(tmp_path, "run-004", _identity())
    with pytest.raises(ArtifactConflictError, match="finalized"):
        reopened.write_text("nested/value.bin", "changed")


@pytest.mark.parametrize("bad_path", [".", "../escape.txt", "/absolute.txt", "C:/absolute.txt"])
def test_artifact_paths_cannot_escape_run_directory(tmp_path: Path, bad_path: str) -> None:
    run = ArtifactRun.open(tmp_path, "run-005", _identity())
    with pytest.raises(ValueError, match="relative"):
        run.write_text(bad_path, "unsafe")


def test_finalize_rejects_missing_or_empty_required_artifact(tmp_path: Path) -> None:
    run = ArtifactRun.open(tmp_path, "run-006", _identity())
    run.write_bytes("empty.bin", b"")
    with pytest.raises(ValueError, match="non-empty"):
        run.finalize(required_paths=("empty.bin", "missing.bin"))


@pytest.mark.parametrize(
    "identity",
    [
        {
            "config_sha256": "a" * 64,
            "source_sha256": "b" * 64,
            "input_sha256": "c" * 64,
        },
        {**_identity(), "unexpected_sha256": "f" * 64},
        {**_identity(), "config_sha256": "A" * 64},
        {**_identity(), "config_sha256": "g" * 64},
        {**_identity(), "config_sha256": "a" * 63},
    ],
)
def test_invalid_identity_schema_fails_before_staging_creation(
    tmp_path: Path, identity: dict[str, str]
) -> None:
    root = tmp_path / "not-created"
    with pytest.raises(ValueError, match="identity"):
        ArtifactRun.open(root, "run-invalid", identity)
    assert not root.exists()


@pytest.mark.parametrize("tamper", ["modify", "delete", "add"])
def test_exact_identity_reopen_rejects_tampered_final_payload(
    tmp_path: Path, tamper: str
) -> None:
    run = ArtifactRun.open(tmp_path, f"run-tamper-{tamper}", _identity())
    run.write_text("payload.txt", "authentic")
    run.finalize(required_paths=("payload.txt",))

    payload = run.final_path / "payload.txt"
    if tamper == "modify":
        payload.write_text("tampered")
    elif tamper == "delete":
        payload.unlink()
    else:
        (run.final_path / "unrecorded.txt").write_text("extra")

    with pytest.raises(ArtifactConflictError, match="integrity"):
        ArtifactRun.open(tmp_path, run.run_id, _identity())


def test_atomic_write_retries_transient_windows_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ArtifactRun.open(tmp_path, "run-retry", _identity())
    real_replace = artifact_module.os.replace
    attempts = 0

    def transient_replace(source: str | Path, target: str | Path) -> None:
        nonlocal attempts
        if Path(target).name == "payload.txt" and attempts < 2:
            attempts += 1
            raise PermissionError(5, "transient replacement denial")
        real_replace(source, target)

    monkeypatch.setattr(artifact_module.os, "replace", transient_replace)
    run.write_text("payload.txt", "eventually written")
    assert attempts == 2
    assert (run.staging_path / "payload.txt").read_text() == "eventually written"


@pytest.mark.skipif(os.name != "nt", reason="Windows path case-folding contract")
def test_thread_lock_identity_normalizes_windows_path_case(tmp_path: Path) -> None:
    mixed = tmp_path / "Run.Lock"
    lower = Path(str(mixed).lower())
    assert artifact_module._thread_lock(mixed) is artifact_module._thread_lock(lower)


def test_finalize_rejects_process_death_temporary_file(tmp_path: Path) -> None:
    run = ArtifactRun.open(tmp_path, "run-stale-temp", _identity())
    run.write_text("payload.txt", "complete")
    stale = run.staging_path / ".payload.txt.tmp-dead-process"
    stale.write_text("partial")

    with pytest.raises(ValueError, match="temporary"):
        run.finalize(required_paths=("payload.txt",))
    assert run.staging_path.is_dir()
    assert not run.final_path.exists()


def test_atomic_json_checkpoint_publish_is_idempotent_and_conflict_safe(tmp_path: Path) -> None:
    checkpoint = tmp_path / 'checkpoints' / 'stage01.json'
    payload = {'schema_version': 1, 'run_id': 'stage01-fixed'}

    with ThreadPoolExecutor(max_workers=2) as pool:
        created = list(
            pool.map(
                lambda _index: artifact_module.publish_json_once(checkpoint, payload),
                range(2),
            )
        )

    assert sorted(created) == [False, True]
    assert json.loads(checkpoint.read_text(encoding='utf-8')) == payload
    original = checkpoint.read_bytes()

    with pytest.raises(ArtifactConflictError, match='checkpoint'):
        artifact_module.publish_json_once(
            checkpoint,
            {'schema_version': 1, 'run_id': 'different'},
        )

    assert checkpoint.read_bytes() == original


def test_execution_claim_recovers_after_owner_process_death(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    child = r"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'src'))
from task2.artifacts import artifact_execution_claim
with artifact_execution_claim(Path(sys.argv[2]), 'crash-run', timeout_seconds=2.0):
    os._exit(23)
"""
    completed = subprocess.run(
        [sys.executable, "-c", child, str(repo_root), str(tmp_path)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode == 23

    marker = tmp_path / "recovered.txt"
    with artifact_execution_claim(tmp_path, "crash-run", timeout_seconds=2.0):
        marker.write_text("recovered", encoding="utf-8")
    assert marker.read_text(encoding="utf-8") == "recovered"
