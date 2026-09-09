from __future__ import annotations

import hashlib
from pathlib import Path
import shutil

import numpy as np
import pytest

from task2.cec2005 import (
    ARCHIVE_SHA256,
    CECDataError,
    FILE_SHA256,
    cec_function,
    cec_source_audit,
    load_shift_vector,
    shifted_rastrigin_f9,
    shifted_rosenbrock_f6,
)


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "cec2005"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_official_archive_and_extracted_files_have_frozen_checksums() -> None:
    assert _sha256(DATA_DIR / "ASCII-files.tar.gz") == ARCHIVE_SHA256
    for filename, expected in FILE_SHA256.items():
        assert _sha256(DATA_DIR / filename) == expected


@pytest.mark.parametrize("name,bias", [("f6", 390.0), ("f9", -330.0)])
@pytest.mark.parametrize("dimension", [2, 10])
def test_official_shifted_optimum_has_stated_bias(
    name: str, bias: float, dimension: int
) -> None:
    function = cec_function(name, dimension)
    value = function.evaluate(function.optimum[None, :])[0]
    assert value == pytest.approx(bias, abs=1e-10)
    assert function.max_evaluations == 10_000 * dimension


def test_f6_and_f9_have_distinguishing_unit_offset_values() -> None:
    f6 = cec_function("f6", 10)
    f9 = cec_function("f9", 10)
    assert f6.evaluate((f6.optimum - np.ones(10))[None, :])[0] == pytest.approx(
        399.0
    )
    assert f9.evaluate((f9.optimum + np.ones(10))[None, :])[0] == pytest.approx(
        -320.0
    )


def test_vectorized_functions_match_independent_scalar_hand_calculations() -> None:
    f6 = cec_function("f6", 2)
    f9 = cec_function("f9", 2)
    f6_points = f6.optimum + np.array([[0.0, 0.0], [1.0, -2.0], [-1.5, 0.25]])
    f9_points = f9.optimum + np.array([[0.0, 0.0], [1.0, -2.0], [-1.5, 0.25]])

    expected_f6 = []
    for point in f6_points:
        z = point - f6.optimum + 1.0
        expected_f6.append(
            100.0 * (z[0] ** 2 - z[1]) ** 2 + (z[0] - 1.0) ** 2 + 390.0
        )
    expected_f9 = []
    for point in f9_points:
        z = point - f9.optimum
        expected_f9.append(
            np.sum(z**2 - 10.0 * np.cos(2.0 * np.pi * z) + 10.0) - 330.0
        )

    np.testing.assert_allclose(f6.evaluate(f6_points), expected_f6, atol=1e-12)
    np.testing.assert_allclose(f9.evaluate(f9_points), expected_f9, atol=1e-12)
    np.testing.assert_allclose(
        shifted_rosenbrock_f6(f6_points, f6.optimum), expected_f6, atol=1e-12
    )
    np.testing.assert_allclose(
        shifted_rastrigin_f9(f9_points, f9.optimum), expected_f9, atol=1e-12
    )


@pytest.mark.parametrize("name", ["f6", "f9"])
def test_evaluation_does_not_mutate_input(name: str) -> None:
    function = cec_function(name, 10)
    points = np.vstack((function.optimum, function.optimum + 0.5))
    original = points.copy()
    values = function.evaluate(points)
    np.testing.assert_array_equal(points, original)
    assert values.shape == (2,)
    assert values.dtype == np.float64


def test_missing_support_file_and_wrong_checksum_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(CECDataError, match="missing"):
        cec_function("f6", 2, data_dir=tmp_path)

    copied = tmp_path / "rosenbrock_func_data.txt"
    shutil.copyfile(DATA_DIR / copied.name, copied)
    with pytest.raises(CECDataError, match="checksum"):
        load_shift_vector(copied, expected_sha256="0" * 64)
    copied.write_text(copied.read_text() + "\n0.0\n")
    with pytest.raises(CECDataError, match="checksum"):
        load_shift_vector(copied, expected_sha256=FILE_SHA256[copied.name])


@pytest.mark.parametrize("name", ["f5", "F6", "rosenbrock"])
def test_unknown_cec_function_is_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        cec_function(name, 2)


@pytest.mark.parametrize("dimension", [1, 3, 100])
def test_only_coursework_dimensions_are_exposed(dimension: int) -> None:
    with pytest.raises(ValueError, match="dimension"):
        cec_function("f6", dimension)


def test_wrong_input_shape_and_nonfinite_values_fail() -> None:
    function = cec_function("f9", 2)
    with pytest.raises(ValueError, match="last dimension"):
        function.evaluate(np.zeros((2, 3), dtype=np.float64))
    with pytest.raises(ValueError, match="finite"):
        function.evaluate(np.array([[np.nan, 0.0]], dtype=np.float64))


def test_source_audit_records_author_archive_original_names_and_hashes() -> None:
    audit = cec_source_audit()
    assert audit["source_url"] == (
        "https://raw.githubusercontent.com/P-N-Suganthan/CEC2005/"
        "master/ASCII-files.tar.gz"
    )
    assert audit["retrieval_date"] == "2026-08-28"
    assert audit["archive"] == {
        "original_name": "ASCII-files.tar.gz",
        "sha256": ARCHIVE_SHA256,
    }
    assert audit["files"]["f6"]["original_name"] == "rosenbrock_func_data.txt"
    assert audit["files"]["f9"]["original_name"] == "rastrigin_func_data.txt"
    assert audit["files"]["f6"]["sha256"] == FILE_SHA256["rosenbrock_func_data.txt"]
    assert audit["files"]["f9"]["sha256"] == FILE_SHA256["rastrigin_func_data.txt"]
    assert audit["files"]["f6"]["bias"] == 390.0
    assert audit["files"]["f9"]["bias"] == -330.0
    assert audit["files"]["f6"]["values"] == 100
    assert audit["files"]["f9"]["values"] == 100
