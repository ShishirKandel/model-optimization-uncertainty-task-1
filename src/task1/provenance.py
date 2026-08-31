"""Content-addressed provenance helpers used by Task 1 checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any


_AUTHORED_ROOT_FILES = ("pyproject.toml", "requirements.txt", "requirements.lock.txt")
_AUTHORED_DIRECTORIES = ("configs", "src", "tests")
SOURCE_TREE_CONTRACT = {
    "domain": "task1-authored-implementation-v1",
    "root_files": list(_AUTHORED_ROOT_FILES),
    "recursive_directories": list(_AUTHORED_DIRECTORIES),
}
_AUTHORED_TREE_DOMAIN = f"{SOURCE_TREE_CONTRACT['domain']}:".encode("ascii")
_IGNORED_AUTHORED_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
_IGNORED_AUTHORED_SUFFIXES = {".pyc", ".pyo"}
_PROMOTION_LOCKS_GUARD = threading.Lock()
_PROMOTION_LOCKS: dict[str, threading.Lock] = {}
_REPLACE_RETRY_DELAYS_SECONDS = (0.005, 0.01, 0.02, 0.04, 0.08)
_CROSS_PROCESS_LOCK_TIMEOUT_SECONDS = 30.0


class FrozenJSONConflictError(RuntimeError):
    """Raised when compare-and-create finds different frozen JSON content."""


def has_exact_zero_exit_codes(
    value: object, expected_keys: set[str] | frozenset[str]
) -> bool:
    """Return true only for an exact producer gate map of integer zeroes."""

    return (
        isinstance(value, dict)
        and set(value) == set(expected_keys)
        and all(type(status) is int and status == 0 for status in value.values())
    )


def file_md5(path: Path) -> str:
    """Calculate a file's MD5 digest in bounded memory."""

    digest = hashlib.md5()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_tree_sha256(root: Path) -> str:
    """Hash the explicit authored-implementation allowlist.

    The digest covers root dependency metadata plus configs, src, and tests
    recursively (including fixtures). Review documents, specifications,
    datasets/caches, artifacts, reports, and environments are intentionally
    outside this identity and must retain their own explicit hashes where they
    are inputs or outputs of a checkpoint.
    """

    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)

    files: list[Path] = []
    for name in _AUTHORED_ROOT_FILES:
        candidate = root / name
        if candidate.is_file():
            files.append(candidate)
    for name in _AUTHORED_DIRECTORIES:
        directory = root / name
        if not directory.is_dir():
            continue
        files.extend(
            path
            for path in directory.rglob("*")
            if path.is_file()
            and not any(
                part in _IGNORED_AUTHORED_PARTS
                for part in path.relative_to(root).parts
            )
            and path.suffix.lower() not in _IGNORED_AUTHORED_SUFFIXES
        )

    digest = hashlib.sha256()
    digest.update(_AUTHORED_TREE_DOMAIN)
    files.sort(key=lambda path: path.relative_to(root).as_posix())
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def verify_checkpoint_source_tree(
    checkpoint_path: Path, *, root: Path = Path(".")
) -> dict[str, object]:
    """Compare a checkpoint snapshot with the current authored tree, read-only.

    This is an explicit stage/review gate, not a permanent claim that a
    historical checkpoint must equal all future project source.
    """

    checkpoint_path = Path(checkpoint_path)
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint root must be a JSON object")
    if checkpoint.get("source_tree_contract") != SOURCE_TREE_CONTRACT:
        raise ValueError(
            "checkpoint source_tree_contract does not match the current verifier contract"
        )
    recorded = checkpoint.get("src_tree_sha256")
    if (
        not isinstance(recorded, str)
        or len(recorded) != 64
        or any(character not in "0123456789abcdef" for character in recorded)
    ):
        raise ValueError("checkpoint src_tree_sha256 must be a lowercase SHA-256")
    current = source_tree_sha256(Path(root))
    return {
        "checkpoint": checkpoint_path.as_posix(),
        "contract": SOURCE_TREE_CONTRACT,
        "current_sha256": current,
        "matches": recorded == current,
        "recorded_sha256": recorded,
        "root": Path(root).resolve().as_posix(),
    }


def _normalised_target_key(path: Path) -> str:
    """Return one process-lock identity for relative/case aliases of a target."""

    return os.path.normcase(str(Path(path).resolve(strict=False)))


def _promotion_lock(path: Path) -> threading.Lock:
    key = _normalised_target_key(path)
    with _PROMOTION_LOCKS_GUARD:
        return _PROMOTION_LOCKS.setdefault(key, threading.Lock())


def _replace_with_permission_retry(source: Path, destination: Path) -> None:
    """Promote a complete temp file, retrying bounded Windows sharing races."""

    for attempt in range(len(_REPLACE_RETRY_DELAYS_SECONDS) + 1):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == len(_REPLACE_RETRY_DELAYS_SECONDS):
                raise
            time.sleep(_REPLACE_RETRY_DELAYS_SECONDS[attempt])


def _unlink_with_permission_retry(path: Path) -> None:
    """Delete one verified target with bounded Windows sharing retries."""

    for attempt in range(len(_REPLACE_RETRY_DELAYS_SECONDS) + 1):
        try:
            path.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError as error:
            if attempt == len(_REPLACE_RETRY_DELAYS_SECONDS):
                raise RuntimeError(
                    "frozen JSON invalidation failed after bounded retries; "
                    f"target survives={path.is_file()}: {path}"
                ) from error
            time.sleep(_REPLACE_RETRY_DELAYS_SECONDS[attempt])


@contextmanager
def _cross_process_target_lock(path: Path):
    """Hold an OS-backed lock shared by fresh processes for one target."""

    lock_path = Path(path).with_name(f".{Path(path).name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        deadline = time.monotonic() + _CROSS_PROCESS_LOCK_TIMEOUT_SECONDS
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"timed out locking frozen JSON target: {path}"
                        )
                    time.sleep(0.01)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"timed out locking frozen JSON target: {path}"
                        )
                    time.sleep(0.01)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _frozen_json_text(value: Any) -> str:
    return (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def json_values_equal(left: Any, right: Any) -> bool:
    """Compare JSON values with scalar types preserved and non-finite values rejected."""

    try:
        return _frozen_json_text(left) == _frozen_json_text(right)
    except (TypeError, ValueError):
        return False


def _write_json_temporary(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _frozen_json_text(value)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".part", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException as error:
        _cleanup_temporary_or_raise(temporary, error)
        raise
    return temporary


def _cleanup_temporary_or_raise(path: Path, error: BaseException) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as cleanup_error:
        raise RuntimeError(
            f"{error}; temporary cleanup failed; "
            f"residue survives={path.exists()}: {path}"
        ) from cleanup_error


def _load_frozen_json_no_duplicates(path: Path) -> Any:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key {key!r}")
            value[key] = item
        return value

    return json.loads(Path(path).read_bytes(), object_pairs_hook=reject_duplicates)


def atomic_write_json(path: Path, value: Any) -> None:
    """Atomically replace *path* with canonical UTF-8 JSON on its filesystem."""

    path = Path(path)
    temporary: Path | None = _write_json_temporary(path, value)
    try:
        with _promotion_lock(path):
            with _cross_process_target_lock(path):
                _replace_with_permission_retry(temporary, path)
        temporary = None
    except BaseException as error:
        if temporary is not None:
            _cleanup_temporary_or_raise(temporary, error)
        raise


def atomic_write_frozen_json(path: Path, value: Any) -> str:
    """Atomically create JSON or accept only value-identical existing JSON."""

    path = Path(path)
    temporary: Path | None = _write_json_temporary(path, value)
    status: str
    try:
        with _promotion_lock(path):
            with _cross_process_target_lock(path):
                if path.is_file():
                    existing = _load_frozen_json_no_duplicates(path)
                    if not json_values_equal(existing, value):
                        raise FrozenJSONConflictError(
                            f"refusing to overwrite frozen JSON artifact: {path}"
                        )
                    status = "unchanged"
                else:
                    _replace_with_permission_retry(temporary, path)
                    temporary = None
                    status = "created"
    except BaseException as error:
        if temporary is not None:
            _cleanup_temporary_or_raise(temporary, error)
        raise
    if temporary is not None:
        _cleanup_temporary_or_raise(
            temporary,
            RuntimeError("frozen JSON temporary cleanup was required"),
        )
    return status


def remove_frozen_json_if_equal(path: Path, value: Any) -> bool:
    """Remove one frozen JSON value only when its exact bytes still match.

    This supports fail-closed invalidation after a just-created checkpoint. The
    byte comparison and deletion share the same in-process and OS-backed target
    locks as promotion, so byte-different replacement content is preserved.
    """

    path = Path(path)
    expected = _frozen_json_text(value).encode("utf-8")
    with _promotion_lock(path):
        with _cross_process_target_lock(path):
            if not path.is_file():
                return False
            try:
                existing = path.read_bytes()
            except OSError:
                return False
            if existing != expected:
                return False
            _unlink_with_permission_retry(path)
            return True