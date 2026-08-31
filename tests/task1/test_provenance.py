from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import src.task1.provenance as provenance
from src.task1.checkpoint_gate import main as checkpoint_gate_main
from src.task1.provenance import (
    SOURCE_TREE_CONTRACT,
    atomic_write_json,
    source_tree_sha256,
    verify_checkpoint_source_tree,
)


def test_atomic_json_round_trip(tmp_path) -> None:
    target = tmp_path / "manifest.json"
    atomic_write_json(target, {"seed": 7085, "sealed_year": 2024})

    assert json.loads(target.read_text(encoding="utf-8"))["seed"] == 7085
    assert not target.with_suffix(".json.part").exists()


def test_remove_frozen_json_if_equal_deletes_only_exact_created_value(
    tmp_path: Path,
) -> None:
    target = tmp_path / "checkpoint.json"
    value = {"input_sha256": "a" * 64, "exit_code": 0}
    provenance.atomic_write_frozen_json(target, value)

    assert provenance.remove_frozen_json_if_equal(target, value) is True
    assert not target.exists()


def test_remove_frozen_json_if_equal_preserves_changed_target(tmp_path: Path) -> None:
    target = tmp_path / "checkpoint.json"
    provenance.atomic_write_frozen_json(target, {"identity": "other-writer"})

    assert (
        provenance.remove_frozen_json_if_equal(target, {"identity": "ours"})
        is False
    )
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "identity": "other-writer"
    }


def test_remove_frozen_json_if_equal_preserves_semantically_equal_replacement_bytes(
    tmp_path: Path,
) -> None:
    target = tmp_path / "checkpoint.json"
    value = {"input_sha256": "a" * 64, "exit_code": 0}
    provenance.atomic_write_frozen_json(target, value)
    replacement = json.dumps(value, separators=(",", ":")).encode("utf-8") + b"\n"
    assert replacement != target.read_bytes()
    target.write_bytes(replacement)

    assert provenance.remove_frozen_json_if_equal(target, value) is False
    assert target.read_bytes() == replacement

@pytest.mark.parametrize(
    ("existing", "requested"),
    ((True, 1), (2024, 2024.0)),
)
def test_frozen_writer_rejects_json_scalar_type_aliases(
    tmp_path: Path,
    existing: object,
    requested: object,
) -> None:
    target = tmp_path / "frozen.json"
    original = json.dumps({"value": existing}, separators=(",", ":")).encode("utf-8")
    target.write_bytes(original)

    with pytest.raises(provenance.FrozenJSONConflictError):
        provenance.atomic_write_frozen_json(target, {"value": requested})

    assert target.read_bytes() == original

def test_remove_frozen_json_if_equal_retries_transient_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "checkpoint.json"
    value = {"identity": "stale"}
    provenance.atomic_write_frozen_json(target, value)
    original_unlink = provenance.Path.unlink
    unlink_calls = 0
    waits: list[float] = []

    def fail_once(path: Path, *args, **kwargs):
        nonlocal unlink_calls
        if path == target:
            unlink_calls += 1
            if unlink_calls == 1:
                raise PermissionError(5, "injected sharing violation", str(path))
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(provenance.Path, "unlink", fail_once)
    monkeypatch.setattr(provenance.time, "sleep", waits.append)

    assert provenance.remove_frozen_json_if_equal(target, value) is True
    assert unlink_calls == 2
    assert waits == [provenance._REPLACE_RETRY_DELAYS_SECONDS[0]]
    assert not target.exists()


def test_remove_frozen_json_if_equal_reports_persistent_failure_and_surviving_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "checkpoint.json"
    value = {"identity": "stale"}
    provenance.atomic_write_frozen_json(target, value)
    original_unlink = provenance.Path.unlink
    unlink_calls = 0

    def always_fail(path: Path, *args, **kwargs):
        nonlocal unlink_calls
        if path == target:
            unlink_calls += 1
            raise PermissionError(5, "injected sharing violation", str(path))
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(provenance.Path, "unlink", always_fail)
    monkeypatch.setattr(provenance.time, "sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="invalidation failed.*target survives"):
        provenance.remove_frozen_json_if_equal(target, value)

    assert unlink_calls == len(provenance._REPLACE_RETRY_DELAYS_SECONDS) + 1
    assert target.is_file()
    assert json.loads(target.read_text(encoding="utf-8")) == value


@pytest.mark.parametrize("round_index", range(40))
def test_atomic_json_two_simultaneous_writers_leave_one_complete_document(
    tmp_path, round_index: int
) -> None:
    target = tmp_path / "manifest.json"
    start = threading.Barrier(2)
    values = ({"writer": "one", "items": [1, 2, 3]}, {"writer": "two", "items": [4, 5, 6]})

    def write(value):
        start.wait()
        atomic_write_json(target, value)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(write, values))

    assert json.loads(target.read_text(encoding="utf-8")) in values
    assert not list(tmp_path.glob(".manifest.json.*.part"))


def test_atomic_json_different_targets_promote_independently(
    tmp_path: Path, monkeypatch
) -> None:
    targets = (tmp_path / "one.json", tmp_path / "two.json")
    promotion = threading.Barrier(2)
    original_replace = provenance.os.replace

    def synchronized_replace(source, target):
        promotion.wait(timeout=2.0)
        original_replace(source, target)

    monkeypatch.setattr(provenance.os, "replace", synchronized_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(
            pool.map(
                lambda item: atomic_write_json(item[0], item[1]),
                zip(targets, ({"target": 1}, {"target": 2}), strict=True),
            )
        )

    assert [json.loads(target.read_text(encoding="utf-8")) for target in targets] == [
        {"target": 1},
        {"target": 2},
    ]


def test_atomic_json_retries_transient_permission_error(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "manifest.json"
    original_replace = provenance.os.replace
    calls = 0

    def transient_failure(source, destination):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError(5, "transient Windows sharing violation")
        original_replace(source, destination)

    monkeypatch.setattr(provenance.os, "replace", transient_failure)
    atomic_write_json(target, {"complete": True})

    assert calls == 3
    assert json.loads(target.read_text(encoding="utf-8")) == {"complete": True}
    assert not list(tmp_path.glob(".manifest.json.*.part"))


def test_atomic_json_exhausted_permission_error_propagates_and_cleans_temp(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "manifest.json"
    original = b'{"stable": true}\n'
    target.write_bytes(original)
    calls = 0

    def persistent_failure(source, destination):
        nonlocal calls
        calls += 1
        raise PermissionError(5, "persistent Windows sharing violation")

    monkeypatch.setattr(provenance.os, "replace", persistent_failure)
    with pytest.raises(PermissionError, match="persistent Windows"):
        atomic_write_json(target, {"complete": False})

    assert 2 <= calls <= 10
    assert target.read_bytes() == original
    assert not list(tmp_path.glob(".manifest.json.*.part"))


def _write(root: Path, relative: str, value: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def test_source_tree_ignores_review_docs_data_caches_and_outputs(tmp_path: Path) -> None:
    _write(tmp_path, "pyproject.toml", "[project]\nname='coursework'\n")
    _write(tmp_path, "src/task1/model.py", "VALUE = 1\n")
    baseline = source_tree_sha256(tmp_path)

    ignored = (
        ".superpowers/sdd/task-review-package.md",
        "docs/superpowers/plan.md",
        "data/raw/cache.json",
        "data/processed/generated.csv",
        "artifacts/task1/metrics.json",
        "output/report.pdf",
        ".venv/Lib/site-packages/runtime.py",
        ".pytest_cache/state",
    )
    for index, relative in enumerate(ignored):
        _write(tmp_path, relative, f"generated-{index}\n")

    assert source_tree_sha256(tmp_path) == baseline


@pytest.mark.parametrize(
    "relative",
    [
        "pyproject.toml",
        "requirements.txt",
        "requirements.lock.txt",
        "configs/task1.yaml",
        "src/task1/model.py",
        "tests/task1/test_model.py",
        "tests/fixtures/source.json",
    ],
)
def test_source_tree_changes_for_each_authored_implementation_area(
    tmp_path: Path, relative: str
) -> None:
    _write(tmp_path, relative, "version-one\n")
    before = source_tree_sha256(tmp_path)

    _write(tmp_path, relative, "version-two\n")

    assert source_tree_sha256(tmp_path) != before


def test_source_tree_ignores_runtime_cache_inside_authored_directories(tmp_path: Path) -> None:
    _write(tmp_path, "src/task1/model.py", "VALUE = 1\n")
    baseline = source_tree_sha256(tmp_path)

    _write(tmp_path, "src/task1/__pycache__/model.cpython-313.pyc", "runtime-cache")
    _write(tmp_path, "tests/.pytest_cache/lastfailed", "runtime-cache")

    assert source_tree_sha256(tmp_path) == baseline


def _write_checkpoint(path: Path, root: Path) -> None:
    atomic_write_json(
        path,
        {
            "source_tree_contract": SOURCE_TREE_CONTRACT,
            "src_tree_sha256": source_tree_sha256(root),
        },
    )


def test_checkpoint_source_verifier_detects_later_authored_change(tmp_path: Path) -> None:
    _write(tmp_path, "src/task1/model.py", "version-one\n")
    checkpoint = tmp_path / "checkpoint.json"
    _write_checkpoint(checkpoint, tmp_path)

    matching = verify_checkpoint_source_tree(checkpoint, root=tmp_path)
    _write(tmp_path, "src/task1/model.py", "version-two\n")
    changed = verify_checkpoint_source_tree(checkpoint, root=tmp_path)

    assert matching["matches"] is True
    assert matching["recorded_sha256"] == matching["current_sha256"]
    assert changed["matches"] is False
    assert changed["recorded_sha256"] != changed["current_sha256"]


def test_checkpoint_source_verifier_ignores_later_review_evidence(tmp_path: Path) -> None:
    _write(tmp_path, "tests/task1/test_model.py", "def test_value(): pass\n")
    checkpoint = tmp_path / "checkpoint.json"
    _write_checkpoint(checkpoint, tmp_path)

    _write(tmp_path, ".superpowers/sdd/review.md", "later evidence\n")
    _write(tmp_path, "artifacts/task1/result.json", "later output\n")

    assert verify_checkpoint_source_tree(checkpoint, root=tmp_path)["matches"] is True


def test_checkpoint_source_verifier_cli_returns_nonzero_on_mismatch(
    tmp_path: Path, capsys
) -> None:
    _write(tmp_path, "configs/task1.yaml", "seed: 7085\n")
    checkpoint = tmp_path / "checkpoint.json"
    _write_checkpoint(checkpoint, tmp_path)
    arguments = ["--checkpoint", str(checkpoint), "--root", str(tmp_path)]

    assert checkpoint_gate_main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["matches"] is True
    _write(tmp_path, "configs/task1.yaml", "seed: 7086\n")
    assert checkpoint_gate_main(arguments) == 1
    assert json.loads(capsys.readouterr().out)["matches"] is False


def test_checkpoint_source_verifier_rejects_malformed_record(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.json"
    atomic_write_json(
        checkpoint,
        {
            "source_tree_contract": SOURCE_TREE_CONTRACT,
            "src_tree_sha256": "not-a-sha256",
        },
    )

    with pytest.raises(ValueError, match="src_tree_sha256"):
        verify_checkpoint_source_tree(checkpoint, root=tmp_path)


@pytest.mark.parametrize(
    "contract",
    [
        None,
        {
            "domain": "workspace-wide-v0",
            "root_files": ["pyproject.toml"],
            "recursive_directories": ["src"],
        },
    ],
)
def test_checkpoint_source_verifier_rejects_missing_or_wrong_contract(
    tmp_path: Path, contract: dict[str, object] | None
) -> None:
    checkpoint = tmp_path / "checkpoint.json"
    value: dict[str, object] = {"src_tree_sha256": source_tree_sha256(tmp_path)}
    if contract is not None:
        value["source_tree_contract"] = contract
    atomic_write_json(checkpoint, value)

    with pytest.raises(ValueError, match="source_tree_contract"):
        verify_checkpoint_source_tree(checkpoint, root=tmp_path)
