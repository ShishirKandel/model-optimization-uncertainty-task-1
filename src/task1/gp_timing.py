"""Reproducible capped synthetic timing probe for the Task 1 SVGP models."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Mapping

import gpytorch
import numpy as np
import torch

from .models.svgp import SVGPClassifier, SVGPRegressor
from .preprocess import assert_complete_joined_climate
from .provenance import atomic_write_json


_CANONICAL_PREFIX = b"TASK1_SVGP_SYNTHETIC_INPUT_V1\n"
_FIELD_ORDER = ("matrix", "regression_target", "classification_target")
_SETTINGS = {
    "batch_size": 128,
    "device": "cpu",
    "dtype": "float64",
    "epoch_cap": 3,
    "features": 12,
    "inducing_count": 128,
    "kernel": "matern32",
    "rows": 512,
    "seed": 7085,
    "training_rows": 384,
    "validation_rows": 128,
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_synthetic_inputs(
    settings: Mapping[str, object],
) -> dict[str, np.ndarray]:
    """Generate the exact outcome-free inputs recorded by the timing artifact."""

    rows = int(settings["rows"])
    features = int(settings["features"])
    seed = int(settings["seed"])
    if rows <= 0 or features < 5:
        raise ValueError("synthetic timing inputs require rows > 0 and features >= 5")
    rng = np.random.Generator(np.random.PCG64(seed))
    matrix = rng.normal(size=(rows, features)).astype(np.float64)
    score = (
        np.sin(matrix[:, 0])
        + 0.35 * matrix[:, 1]
        - 0.2 * matrix[:, 2] ** 2
        + 0.1 * matrix[:, 3] * matrix[:, 4]
    )
    regression_noise = rng.normal(size=rows).astype(np.float64)
    regression_target = score + 0.03 * regression_noise
    classification_target = (score > np.median(score)).astype(np.float64)
    return {
        "matrix": matrix,
        "score": score,
        "regression_target": regression_target,
        "classification_target": classification_target,
    }


def canonical_input_contract(
    inputs: Mapping[str, np.ndarray],
) -> dict[str, object]:
    """Describe the complete byte contract used for the bundle digest."""

    header = {
        "field_order": list(_FIELD_ORDER),
        "fields": {
            name: {"dtype": "<f8", "shape": list(inputs[name].shape)}
            for name in _FIELD_ORDER
        },
    }
    return {
        "format": "task1_svgp_synthetic_inputs_v1",
        "prefix_ascii": _CANONICAL_PREFIX.decode("ascii"),
        "header_length": "unsigned 8-byte big-endian",
        "header_json": (
            "UTF-8; sort_keys=True; separators=(',', ':'); allow_nan=False"
        ),
        "header_value": header,
        "payload": (
            "field_order arrays as C-contiguous IEEE-754 little-endian "
            "float64 bytes with no padding"
        ),
    }


def canonical_input_bytes(
    inputs: Mapping[str, np.ndarray], contract: Mapping[str, object]
) -> bytes:
    """Serialize synthetic inputs exactly as declared in *contract*."""

    header = contract["header_value"]
    if not isinstance(header, dict) or header.get("field_order") != list(_FIELD_ORDER):
        raise ValueError("canonical input header has an unexpected field order")
    header_bytes = json.dumps(
        header,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    payload = b"".join(
        np.ascontiguousarray(inputs[name], dtype="<f8").tobytes(order="C")
        for name in _FIELD_ORDER
    )
    return (
        _CANONICAL_PREFIX
        + len(header_bytes).to_bytes(8, byteorder="big", signed=False)
        + header_bytes
        + payload
    )


def _task1_source_manifest(root: Path) -> dict[str, object]:
    source_root = root / "src" / "task1"
    files = {
        path.relative_to(root).as_posix(): _sha256_file(path)
        for path in sorted(source_root.rglob("*.py"), key=lambda item: item.as_posix())
    }
    digest = _sha256_bytes(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    return {
        "digest_contract": (
            "SHA-256 of canonical compact JSON mapping each sorted "
            "src/task1/**/*.py POSIX path to its lowercase file SHA-256"
        ),
        "files": files,
        "sha256": digest,
    }


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("page_fault_count", ctypes.c_ulong),
        ("peak_working_set_size", ctypes.c_size_t),
        ("working_set_size", ctypes.c_size_t),
        ("quota_peak_paged_pool_usage", ctypes.c_size_t),
        ("quota_paged_pool_usage", ctypes.c_size_t),
        ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
        ("quota_non_paged_pool_usage", ctypes.c_size_t),
        ("pagefile_usage", ctypes.c_size_t),
        ("peak_pagefile_usage", ctypes.c_size_t),
    ]


def _working_set_bytes() -> int:
    if os.name != "nt":
        raise RuntimeError("the recorded working-set sampler requires Windows")
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ProcessMemoryCounters),
        ctypes.c_ulong,
    ]
    kernel32.K32GetProcessMemoryInfo.restype = ctypes.c_int
    process = kernel32.GetCurrentProcess()
    if not kernel32.K32GetProcessMemoryInfo(
        process, ctypes.byref(counters), counters.cb
    ):
        raise OSError(ctypes.get_last_error(), "K32GetProcessMemoryInfo failed")
    return int(counters.working_set_size)


def _history_is_finite(history: Mapping[str, object] | None) -> bool:
    if history is None or not isinstance(history.get("epochs"), list):
        return False
    return all(
        np.isfinite(float(record["elbo_loss"]))
        and np.isfinite(float(record["validation_metric"]))
        for record in history["epochs"]
    )


def build_timing_artifact(root: Path = Path(".")) -> dict[str, object]:
    """Execute the bounded probe and return its fully bound artifact value."""

    root = Path(root)
    settings = dict(_SETTINGS)
    climate_gate = assert_complete_joined_climate()
    inputs = generate_synthetic_inputs(settings)
    serialization = canonical_input_contract(inputs)
    canonical = canonical_input_bytes(inputs, serialization)
    component_payloads = {
        name: np.ascontiguousarray(inputs[name], dtype="<f8").tobytes(order="C")
        for name in ("matrix", "score", "regression_target", "classification_target")
    }
    split_contract = {
        "kind": "synthetic_ordered_holdout",
        "train_start": 0,
        "train_stop_exclusive": settings["training_rows"],
        "validation_start": settings["training_rows"],
        "validation_stop_exclusive": settings["rows"],
    }
    split_sha256 = _sha256_bytes(
        json.dumps(
            split_contract, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    )

    train_stop = int(settings["training_rows"])
    matrix = inputs["matrix"]
    regression_target = inputs["regression_target"]
    classification_target = inputs["classification_target"]
    train_x = matrix[:train_stop]
    validation_x = matrix[train_stop:]

    baseline_working_set = _working_set_bytes()
    peak_working_set = [baseline_working_set]
    stop_sampling = threading.Event()

    def sample_memory() -> None:
        while not stop_sampling.wait(0.01):
            peak_working_set[0] = max(peak_working_set[0], _working_set_bytes())

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    try:
        regression = SVGPRegressor(
            inducing_count=int(settings["inducing_count"]),
            epochs=int(settings["epoch_cap"]),
            seed=int(settings["seed"]),
            kernel=str(settings["kernel"]),
            batch_size=int(settings["batch_size"]),
        )
        regression_start = time.perf_counter()
        regression.fit(
            train_x,
            regression_target[:train_stop],
            validation_data=(validation_x, regression_target[train_stop:]),
        )
        regression_seconds = time.perf_counter() - regression_start

        classification = SVGPClassifier(
            inducing_count=int(settings["inducing_count"]),
            epochs=int(settings["epoch_cap"]),
            seed=int(settings["seed"]),
            kernel=str(settings["kernel"]),
            batch_size=int(settings["batch_size"]),
        )
        classification_start = time.perf_counter()
        classification.fit(
            train_x,
            classification_target[:train_stop],
            validation_data=(validation_x, classification_target[train_stop:]),
        )
        classification_seconds = time.perf_counter() - classification_start
        regression_prediction = regression.predict(validation_x)
        classification_probability = classification.predict_proba(validation_x)
    finally:
        stop_sampling.set()
        sampler.join(timeout=2.0)
        peak_working_set[0] = max(peak_working_set[0], _working_set_bytes())

    return {
        "schema_version": 2,
        "probe_type": "synthetic_capped",
        "generator": {
            "command": (
                ".venv\\Scripts\\python.exe -m src.task1.gp_timing "
                "--output artifacts/task1/gp_timing.json"
            ),
            "module": "src.task1.gp_timing",
        },
        "sealed_boundary": {
            "real_data_fold": False,
            "real_outcome_rows_opened": False,
            "fallback_reason": (
                "Public split functions require a preloaded DataFrame; no public "
                "sealed loader can construct a 2020 fold without opening the joined "
                "CSV that also contains sealed 2024 outcomes."
            ),
        },
        "climate_gate": climate_gate,
        "settings": settings,
        "synthetic_input_contract": {
            "bit_generator": "numpy.random.PCG64",
            "generator": "numpy.random.Generator(numpy.random.PCG64(seed))",
            "draw_order": ["matrix", "regression_noise"],
            "matrix_draw": "rng.normal(size=(rows, features)).astype(float64)",
            "score_formula": (
                "sin(matrix[:,0]) + 0.35*matrix[:,1] - 0.2*matrix[:,2]**2 "
                "+ 0.1*matrix[:,3]*matrix[:,4]"
            ),
            "regression_noise_draw": "rng.normal(size=rows).astype(float64)",
            "regression_target_formula": "score + 0.03*regression_noise",
            "classification_rule": "score > median(score)",
            "classification_dtype": "float64 with exact values 0.0 or 1.0",
            "canonical_serialization": serialization,
        },
        "canonical_input_byte_length": len(canonical),
        "synthetic_component_sha256": {
            name: _sha256_bytes(payload)
            for name, payload in component_payloads.items()
        },
        "split_contract": split_contract,
        "timing_seconds": {
            "classification_fit": classification_seconds,
            "combined_fit": regression_seconds + classification_seconds,
            "regression_fit": regression_seconds,
        },
        "memory": {
            "baseline_working_set_bytes": baseline_working_set,
            "method": (
                "Windows K32GetProcessMemoryInfo WorkingSetSize sampled every "
                "10 ms by a daemon thread"
            ),
            "peak_increment_over_baseline_bytes": (
                peak_working_set[0] - baseline_working_set
            ),
            "peak_working_set_bytes": peak_working_set[0],
        },
        "numerical_stability": {
            "classification_history_finite": _history_is_finite(
                classification.history_
            ),
            "classification_probability_finite": bool(
                np.isfinite(classification_probability).all()
            ),
            "regression_history_finite": _history_is_finite(regression.history_),
            "regression_prediction_finite": bool(
                np.isfinite(regression_prediction.location_r).all()
                and np.isfinite(regression_prediction.scale_r).all()
            ),
        },
        "task1_source_manifest": _task1_source_manifest(root),
        "hashes": {
            "climate_checkpoint_sha256": _sha256_file(
                root / "artifacts" / "checkpoints" / "task1_climate.json"
            ),
            "config_task1_yaml_sha256": _sha256_file(
                root / "configs" / "task1.yaml"
            ),
            "synthetic_input_sha256": _sha256_bytes(canonical),
            "synthetic_split_sha256": split_sha256,
        },
        "versions": {
            "gpytorch": gpytorch.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/task1/gp_timing.json"),
    )
    arguments = parser.parse_args(argv)
    artifact = build_timing_artifact()
    atomic_write_json(arguments.output, artifact)
    print(json.dumps(artifact, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
