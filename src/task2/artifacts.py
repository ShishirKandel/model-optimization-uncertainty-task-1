"""Transactional, hash-bound publication of Task 2 artifact directories.

Files are written to a sibling staging directory and the complete directory is renamed
into place while holding a cross-process lock.  A completed run is immutable through
this API: exact-identity retries reuse it, while a different identity is rejected.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePath, PureWindowsPath
import re
import shutil
import tempfile
import threading
import time
from typing import Any


_IDENTITY_FILE = ".artifact-identity.json"
_STATE_FILE = ".artifact-state.json"
_LOCK_TIMEOUT_SECONDS = 30.0
_REPLACE_ATTEMPTS = 5
_IDENTITY_KEYS = frozenset(
    {
        "config_sha256",
        "source_sha256",
        "input_sha256",
        "cec_support_sha256",
    }
)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_THREAD_LOCKS: dict[str, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


class ArtifactConflictError(RuntimeError):
    """Raised when an operation would mutate or replace a completed run."""


@dataclass(frozen=True)
class FinalizeResult:
    """Outcome of finalization.

    ``created`` is true only for the process that performed the atomic promotion.
    Exact-identity concurrent or later callers receive the existing directory with
    ``created=False``.
    """

    path: Path
    created: bool


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically for hashing and metadata files."""

    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def _thread_lock(path: Path) -> threading.RLock:
    key = os.path.normcase(str(path.resolve()))
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.RLock())


class _FileLock:
    """Small cross-platform advisory lock, paired with an in-process thread lock."""

    def __init__(self, path: Path, timeout: float = _LOCK_TIMEOUT_SECONDS) -> None:
        self.path = path
        self.timeout = timeout
        self._handle: Any | None = None
        self._thread_lock = _thread_lock(path)

    def __enter__(self) -> _FileLock:
        deadline = time.monotonic() + self.timeout
        if not self._thread_lock.acquire(timeout=self.timeout):
            raise TimeoutError(f"timed out acquiring artifact lock {self.path}")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a+b")
            self._handle.seek(0, os.SEEK_END)
            if self._handle.tell() == 0:
                self._handle.write(b"\0")
                self._handle.flush()
            while True:
                try:
                    self._lock_one_byte()
                    return self
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"timed out acquiring artifact lock {self.path}"
                        )
                    time.sleep(0.01)
        except BaseException:
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            self._thread_lock.release()
            raise

    def _lock_one_byte(self) -> None:
        assert self._handle is not None
        self._handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self._handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        assert self._handle is not None
        try:
            self._handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None
            self._thread_lock.release()


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    with _FileLock(path):
        yield


def _validate_run_id(run_id: str) -> str:
    if not run_id or PurePath(run_id).name != run_id or PureWindowsPath(run_id).name != run_id:
        raise ValueError("run_id must be one non-empty path component")
    if run_id in {".", ".."}:
        raise ValueError("run_id must be one non-empty path component")
    return run_id


@contextmanager
def artifact_execution_claim(
    root: str | Path,
    run_id: str,
    *,
    timeout_seconds: float = 3600.0,
) -> Iterator[None]:
    """Hold a crash-releasing cross-process claim around one expensive run.

    The lock file is intentionally persistent; ownership is the operating-system lock,
    so abrupt process death releases the claim without a stale-owner cleanup race.
    """

    identifier = _validate_run_id(run_id)
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(float(timeout_seconds))
        or float(timeout_seconds) <= 0.0
    ):
        raise ValueError("timeout_seconds must be a positive finite number")
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    claim_path = root_path / f".{identifier}.execution.lock"
    with _FileLock(claim_path, timeout=float(timeout_seconds)):
        yield


def _validate_identity(identity: Mapping[str, str]) -> dict[str, str]:
    result = dict(identity)
    if set(result) != _IDENTITY_KEYS:
        raise ValueError(
            "artifact identity must contain exactly config, source, input, and "
            "CEC-support SHA-256 hashes"
        )
    if any(
        not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None
        for value in result.values()
    ):
        raise ValueError("artifact identity values must be lowercase 64-hex SHA-256 digests")
    return dict(sorted(result.items()))


def _replace_with_retry(source: Path, target: Path) -> None:
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt + 1 == _REPLACE_ATTEMPTS:
                raise
            time.sleep(0.01 * (2**attempt))


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.tmp-", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def publish_json_once(path: str | Path, value: Any) -> bool:
    '''Atomically publish canonical JSON once; exact retries reuse, conflicts fail.'''

    destination = Path(path)
    payload = canonical_json_bytes(value)
    lock_path = destination.parent / f'.{destination.name}.publish.lock'
    with _locked(lock_path):
        if destination.exists():
            if not destination.is_file():
                raise ArtifactConflictError('checkpoint path is not a file')
            try:
                existing = destination.read_bytes()
            except OSError as exc:
                raise ArtifactConflictError('checkpoint cannot be read') from exc
            if existing != payload:
                raise ArtifactConflictError(
                    'checkpoint is already published with different content'
                )
            return False
        _atomic_write(destination, payload)
        return True


class ArtifactRun:
    """A resumable staging area for one immutable, identity-bound run."""

    def __init__(self, root: Path, run_id: str, identity: Mapping[str, str]) -> None:
        self.root = root
        self.run_id = _validate_run_id(run_id)
        self.identity = _validate_identity(identity)
        self.identity_sha256 = canonical_json_sha256(self.identity)
        self.final_path = self.root / self.run_id
        self.staging_path = self.root / f".{self.run_id}.{self.identity_sha256}.staging"
        self._lock_path = self.root / f".{self.run_id}.finalize.lock"

    @classmethod
    def open(
        cls, root: str | Path, run_id: str, identity: Mapping[str, str]
    ) -> ArtifactRun:
        run = cls(Path(root), run_id, identity)
        run.root.mkdir(parents=True, exist_ok=True)
        with _locked(run._lock_path):
            if run.staging_path.exists():
                staged_identity = run._read_identity(run.staging_path)
                if staged_identity != run.identity:
                    raise ArtifactConflictError("staging directory has a different identity")
            elif not run._final_has_same_identity():
                run.staging_path.mkdir(parents=False, exist_ok=False)
                _atomic_write(
                    run.staging_path / _IDENTITY_FILE,
                    canonical_json_bytes(run.identity),
                )
        return run

    def _read_identity(self, directory: Path) -> dict[str, str]:
        path = directory / _IDENTITY_FILE
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactConflictError(f"invalid artifact identity metadata at {path}") from exc
        return _validate_identity(value)

    def _read_final_state(self) -> dict[str, Any]:
        state_path = self.final_path / _STATE_FILE
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactConflictError(
                f"finalized artifact state is absent or invalid at {state_path}"
            ) from exc
        if not isinstance(state, dict) or set(state) != {
            "schema_version",
            "identity",
            "identity_sha256",
            "files",
        }:
            raise ArtifactConflictError(f"artifact integrity state has an invalid schema")
        return state

    def _verify_final_integrity(self) -> dict[str, Any]:
        state = self._read_final_state()
        try:
            identity = _validate_identity(state["identity"])
        except (TypeError, ValueError) as exc:
            raise ArtifactConflictError("artifact integrity identity is invalid") from exc
        if state["schema_version"] != 1:
            raise ArtifactConflictError("artifact integrity schema version is unsupported")
        if state["identity_sha256"] != canonical_json_sha256(identity):
            raise ArtifactConflictError("artifact integrity identity hash does not match")
        if self._read_identity(self.final_path) != identity:
            raise ArtifactConflictError("artifact integrity identity files disagree")
        recorded_files = state["files"]
        if not isinstance(recorded_files, dict):
            raise ArtifactConflictError("artifact integrity file manifest is invalid")
        for relative, metadata in recorded_files.items():
            if (
                not isinstance(relative, str)
                or not isinstance(metadata, dict)
                or set(metadata) != {"sha256", "size"}
                or not isinstance(metadata["sha256"], str)
                or _SHA256_PATTERN.fullmatch(metadata["sha256"]) is None
                or not isinstance(metadata["size"], int)
                or isinstance(metadata["size"], bool)
                or metadata["size"] < 0
            ):
                raise ArtifactConflictError("artifact integrity file manifest is invalid")
        try:
            self._reject_internal_temporaries(self.final_path)
        except ValueError as exc:
            raise ArtifactConflictError("artifact integrity verification failed") from exc
        if self._file_manifest(self.final_path) != recorded_files:
            raise ArtifactConflictError("artifact integrity verification failed")
        return state

    def _final_has_same_identity(self) -> bool:
        if not self.final_path.exists():
            return False
        state = self._verify_final_integrity()
        return _validate_identity(state["identity"]) == self.identity

    def _ensure_mutable(self) -> None:
        if self.final_path.exists() and self._final_has_same_identity():
            raise ArtifactConflictError("artifact run is already finalized and immutable")
        if not self.staging_path.is_dir():
            raise ArtifactConflictError("artifact staging directory is unavailable")

    def _relative_target(self, relative_path: str | Path) -> Path:
        return self.staging_path / self._relative_parts(relative_path)

    def write_bytes(self, relative_path: str | Path, payload: bytes) -> Path:
        if not isinstance(payload, bytes):
            raise TypeError("artifact payload must be bytes")
        with _locked(self._lock_path):
            self._ensure_mutable()
            target = self._relative_target(relative_path)
            if target.exists():
                if target.is_dir():
                    raise ArtifactConflictError(f"artifact path is a directory: {relative_path}")
                if sha256_file(target) != sha256_bytes(payload):
                    raise ArtifactConflictError(
                        f"same-identity staging write differs for {relative_path}"
                    )
                return target
            _atomic_write(target, payload)
            return target

    def write_text(
        self, relative_path: str | Path, text: str, *, encoding: str = "utf-8"
    ) -> Path:
        return self.write_bytes(relative_path, text.encode(encoding))

    def write_json(self, relative_path: str | Path, value: Any) -> Path:
        return self.write_bytes(relative_path, canonical_json_bytes(value))

    def _file_manifest(self, directory: Path) -> dict[str, dict[str, int | str]]:
        manifest: dict[str, dict[str, int | str]] = {}
        for path in sorted(item for item in directory.rglob("*") if item.is_file()):
            relative = path.relative_to(directory).as_posix()
            if relative in {_IDENTITY_FILE, _STATE_FILE} or path.name.startswith(".tmp-"):
                continue
            manifest[relative] = {"sha256": sha256_file(path), "size": path.stat().st_size}
        return manifest

    def _reject_internal_temporaries(self, directory: Path) -> None:
        leftovers = sorted(
            path.relative_to(directory).as_posix()
            for path in directory.rglob("*")
            if path.is_file() and path.name.startswith(".") and ".tmp-" in path.name
        )
        if leftovers:
            raise ValueError(
                "artifact staging contains interrupted internal temporary files: "
                + ", ".join(leftovers)
            )

    def _validate_required(self, directory: Path, required_paths: Sequence[str | Path]) -> None:
        for relative_path in required_paths:
            path = directory / self._relative_parts(relative_path)
            if not path.is_file() or path.stat().st_size <= 0:
                raise ValueError(f"required artifact must exist and be non-empty: {relative_path}")

    def _relative_parts(self, relative_path: str | Path) -> Path:
        text = str(relative_path)
        generic = PurePath(text)
        windows = PureWindowsPath(text)
        if (
            not text
            or text == "."
            or generic.is_absolute()
            or windows.is_absolute()
            or windows.drive
            or windows.root
            or ".." in generic.parts
            or ".." in windows.parts
        ):
            raise ValueError("artifact path must be relative and remain inside the run")
        return Path(*windows.parts)

    def _promote(self) -> None:
        os.rename(self.staging_path, self.final_path)

    def finalize(
        self, *, required_paths: Sequence[str | Path] = ()
    ) -> FinalizeResult:
        """Validate and atomically publish this run, or reuse an exact final run."""

        with _locked(self._lock_path):
            if self.final_path.exists():
                state = self._verify_final_integrity()
                if _validate_identity(state["identity"]) != self.identity:
                    raise ArtifactConflictError(
                        f"run {self.run_id!r} is finalized with a different identity"
                    )
                self._validate_required(self.final_path, required_paths)
                return FinalizeResult(self.final_path, created=False)

            self._ensure_mutable()
            self._validate_required(self.staging_path, required_paths)
            self._reject_internal_temporaries(self.staging_path)
            state = {
                "schema_version": 1,
                "identity": self.identity,
                "identity_sha256": self.identity_sha256,
                "files": self._file_manifest(self.staging_path),
            }
            _atomic_write(
                self.staging_path / _STATE_FILE,
                canonical_json_bytes(state),
            )
            self._promote()
            return FinalizeResult(self.final_path, created=True)

    def discard_staging(self) -> bool:
        """Remove only this identity's unfinished staging directory."""

        with _locked(self._lock_path):
            if not self.staging_path.exists():
                return False
            resolved_root = self.root.resolve()
            resolved_staging = self.staging_path.resolve()
            if resolved_staging.parent != resolved_root:
                raise ArtifactConflictError("refusing to remove staging outside artifact root")
            shutil.rmtree(resolved_staging)
            return True


__all__ = [
    'artifact_execution_claim',
    'publish_json_once',
    "ArtifactConflictError",
    "ArtifactRun",
    "FinalizeResult",
    "canonical_json_bytes",
    "canonical_json_sha256",
    "sha256_bytes",
    "sha256_file",
]
