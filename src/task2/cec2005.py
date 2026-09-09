"""Checksum-locked official shifted CEC-2005 F6 and F9 functions."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import operator
from pathlib import Path
import re
from types import MappingProxyType
from typing import Literal

import numpy as np


SOURCE_URL = (
    "https://raw.githubusercontent.com/P-N-Suganthan/CEC2005/"
    "master/ASCII-files.tar.gz"
)
RETRIEVAL_DATE = "2026-08-28"
ARCHIVE_SHA256 = "07b45e026c395e18ec7f38d819225989a63b99c7d7ae0abdca3637bebc33babf"
FILE_SHA256 = MappingProxyType(
    {
        "rosenbrock_func_data.txt": (
            "8f6ddba631a4f5510a784ee150ae1e647cb49efc1ab7440ec4f55051418bad74"
        ),
        "rastrigin_func_data.txt": (
            "62c126326aab86ef096de4d0803c04e1da862a3deab6e01f0fbccceab0ebbc14"
        ),
    }
)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "cec2005"


class CECDataError(RuntimeError):
    """Official CEC support data are missing, altered, or malformed."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_shift_vector(path: str | Path, *, expected_sha256: str) -> np.ndarray:
    """Load one official 100-value shift vector after exact checksum validation."""

    support_path = Path(path)
    if _SHA256_PATTERN.fullmatch(expected_sha256) is None:
        raise ValueError("expected_sha256 must be a lowercase 64-hex digest")
    if not support_path.is_file():
        raise CECDataError(f"official CEC support file is missing: {support_path}")
    observed = _sha256_file(support_path)
    if observed != expected_sha256:
        raise CECDataError(
            f"official CEC support checksum mismatch for {support_path.name}: "
            f"expected {expected_sha256}, observed {observed}"
        )
    try:
        values = np.asarray(np.loadtxt(support_path, dtype=np.float64), dtype=np.float64)
    except (OSError, ValueError) as exc:
        raise CECDataError(f"could not parse official CEC support file {support_path}") from exc
    values = values.reshape(-1)
    if values.shape != (100,) or not np.isfinite(values).all():
        raise CECDataError(
            f"official CEC support file {support_path.name} must contain 100 finite values"
        )
    result = values.copy()
    result.setflags(write=False)
    return result


def _validate_points_and_shift(
    points: np.ndarray, shift: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(points, dtype=np.float64)
    shift_values = np.asarray(shift, dtype=np.float64)
    if shift_values.ndim != 1 or len(shift_values) < 2 or not np.isfinite(shift_values).all():
        raise ValueError("shift must be a finite one-dimensional vector")
    if values.ndim < 1 or values.shape[-1] != len(shift_values):
        raise ValueError(
            f"CEC input last dimension must equal shift dimension {len(shift_values)}"
        )
    if not np.isfinite(values).all():
        raise ValueError("CEC input values must be finite")
    return values, shift_values


def shifted_rosenbrock_f6(points: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Official shifted Rosenbrock F6 with z = x - o + 1 and bias 390."""

    values, shift_values = _validate_points_and_shift(points, shift)
    z = values - shift_values + 1.0
    terms = 100.0 * np.square(np.square(z[..., :-1]) - z[..., 1:])
    terms += np.square(z[..., :-1] - 1.0)
    return np.asarray(np.sum(terms, axis=-1) + 390.0, dtype=np.float64)


def shifted_rastrigin_f9(points: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Official shifted Rastrigin F9 with z = x - o and bias -330."""

    values, shift_values = _validate_points_and_shift(points, shift)
    z = values - shift_values
    terms = np.square(z) - 10.0 * np.cos(2.0 * np.pi * z) + 10.0
    return np.asarray(np.sum(terms, axis=-1) - 330.0, dtype=np.float64)


@dataclass(frozen=True)
class CECFunction:
    name: Literal["f6", "f9"]
    dimension: Literal[2, 10]
    bounds: tuple[float, float]
    bias: float
    support_filename: str
    support_sha256: str
    _optimum: np.ndarray = field(repr=False)

    @property
    def optimum(self) -> np.ndarray:
        result = self._optimum.copy()
        result.setflags(write=False)
        return result

    @property
    def max_evaluations(self) -> int:
        return 10_000 * self.dimension

    def evaluate(self, points: np.ndarray) -> np.ndarray:
        if self.name == "f6":
            return shifted_rosenbrock_f6(points, self._optimum)
        return shifted_rastrigin_f9(points, self._optimum)

    def __call__(self, points: np.ndarray) -> np.ndarray:
        return self.evaluate(points)


def cec_function(
    name: Literal["f6", "f9"],
    dimension: Literal[2, 10],
    *,
    data_dir: str | Path | None = None,
) -> CECFunction:
    """Construct one checksum-validated coursework CEC function."""

    if name not in {"f6", "f9"}:
        raise ValueError("CEC function name must be exactly 'f6' or 'f9'")
    try:
        dimension_value = operator.index(dimension)
    except TypeError as exc:
        raise TypeError("CEC dimension must be an integer") from exc
    if isinstance(dimension, bool) or dimension_value not in {2, 10}:
        raise ValueError("CEC dimension must be 2 or 10")
    definitions = {
        "f6": ("rosenbrock_func_data.txt", (-100.0, 100.0), 390.0),
        "f9": ("rastrigin_func_data.txt", (-5.0, 5.0), -330.0),
    }
    filename, bounds, bias = definitions[name]
    directory = _DEFAULT_DATA_DIR if data_dir is None else Path(data_dir)
    complete_shift = load_shift_vector(
        directory / filename, expected_sha256=FILE_SHA256[filename]
    )
    optimum = np.asarray(complete_shift[:dimension_value], dtype=np.float64).copy()
    optimum.setflags(write=False)
    return CECFunction(
        name=name,
        dimension=dimension_value,
        bounds=bounds,
        bias=bias,
        support_filename=filename,
        support_sha256=FILE_SHA256[filename],
        _optimum=optimum,
    )


def cec_source_audit(*, data_dir: str | Path | None = None) -> dict[str, object]:
    """Validate and describe the locally retained author-maintained archive."""

    directory = _DEFAULT_DATA_DIR if data_dir is None else Path(data_dir)
    archive = directory / "ASCII-files.tar.gz"
    if not archive.is_file():
        raise CECDataError(f"official CEC archive is missing: {archive}")
    archive_hash = _sha256_file(archive)
    if archive_hash != ARCHIVE_SHA256:
        raise CECDataError(
            f"official CEC archive checksum mismatch: expected {ARCHIVE_SHA256}, "
            f"observed {archive_hash}"
        )
    f6_values = load_shift_vector(
        directory / "rosenbrock_func_data.txt",
        expected_sha256=FILE_SHA256["rosenbrock_func_data.txt"],
    )
    f9_values = load_shift_vector(
        directory / "rastrigin_func_data.txt",
        expected_sha256=FILE_SHA256["rastrigin_func_data.txt"],
    )
    return {
        "source_url": SOURCE_URL,
        "retrieval_date": RETRIEVAL_DATE,
        "archive": {
            "original_name": "ASCII-files.tar.gz",
            "sha256": ARCHIVE_SHA256,
        },
        "files": {
            "f6": {
                "original_name": "rosenbrock_func_data.txt",
                "sha256": FILE_SHA256["rosenbrock_func_data.txt"],
                "values": len(f6_values),
                "bias": 390.0,
                "bounds": [-100.0, 100.0],
                "formula": "sum(100*(z_i^2-z_(i+1))^2+(z_i-1)^2)+390; z=x-o+1",
            },
            "f9": {
                "original_name": "rastrigin_func_data.txt",
                "sha256": FILE_SHA256["rastrigin_func_data.txt"],
                "values": len(f9_values),
                "bias": -330.0,
                "bounds": [-5.0, 5.0],
                "formula": "sum(z_i^2-10*cos(2*pi*z_i)+10)-330; z=x-o",
            },
        },
    }


CEC_SUPPORT_SHA256 = hashlib.sha256(
    json.dumps(dict(FILE_SHA256), sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()


__all__ = [
    "ARCHIVE_SHA256",
    "CECDataError",
    "CECFunction",
    "CEC_SUPPORT_SHA256",
    "FILE_SHA256",
    "RETRIEVAL_DATE",
    "SOURCE_URL",
    "cec_function",
    "cec_source_audit",
    "load_shift_vector",
    "shifted_rastrigin_f9",
    "shifted_rosenbrock_f6",
]
