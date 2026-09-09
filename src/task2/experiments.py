"""Auditable orchestration and statistics for the Task 2 CEC matrix."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import operator
from pathlib import Path
import platform
import re
import time
from types import MappingProxyType
from typing import Literal

import numpy as np
import scipy
from scipy.stats import wilcoxon

from task2.artifacts import (
    ArtifactConflictError,
    ArtifactRun,
    FinalizeResult,
    artifact_execution_claim,
    canonical_json_sha256,
    sha256_file,
)
from task2.cec2005 import CEC_SUPPORT_SHA256, cec_function, cec_source_audit
from task2.cec_optimisers import (
    OptimisationResult,
    cec_algorithm_parameters,
    initial_population_sha256,
    optimise_cec_ga,
    optimise_cec_pso,
)
from task2.config import canonical_config_hash
from task2.contracts import Task2Config


CEC_ALGORITHMS = ("ga", "pso")
CEC_RUN_SCHEMA_VERSION = 1
CEC_OBJECTIVE_CONSISTENCY_POLICY = (
    'optimizer_return_bound_to_final_checkpoint; '
    'no post-budget objective re-evaluation'
)
CEC_EXPERIMENT_SOURCE_PATHS = (
    "pyproject.toml",
    "requirements.txt",
    "requirements.lock.txt",
    "src/task2/artifacts.py",
    "src/task2/cec2005.py",
    "src/task2/cec_optimisers.py",
    "src/task2/config.py",
    "src/task2/contracts.py",
    "src/task2/experiments.py",
    "src/task2/cli.py",
    "src/task2/plots.py",
    "tests/task2/test_artifacts.py",
    "tests/task2/test_cec2005.py",
    "tests/task2/test_cec_optimisers.py",
    "tests/task2/test_experiments.py",
    "tests/task2/test_cec_plots.py",
)

_FUNCTIONS = ("f6", "f9")
_DIMENSIONS = (2, 10)
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_NEGATIVE_ERROR_TOLERANCE = 1e-10
_VALUE_TOLERANCE = 1e-10
_CEC_EXECUTION_ATTEMPT_PATH = "execution-attempt.json"
_CEC_EXECUTION_ATTEMPT_SCHEMA_VERSION = 1
_IDENTITY_KEYS = {
    "config_sha256",
    "source_sha256",
    "input_sha256",
    "cec_support_sha256",
}


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{label} must be an integer")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{label} must be an integer") from exc


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase 64-hex SHA-256 digest")
    return value


def _readonly(values: object, *, dtype: np.dtype | type) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


def _integer_vector(values: object, label: str) -> np.ndarray:
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional")
    return _readonly(
        [_integer(item, f"{label}[{index}]") for index, item in enumerate(raw)],
        dtype=np.int64,
    )


def _function_bias(function: str) -> float:
    return 390.0 if function == "f6" else -330.0


def _function_bounds(function: str) -> tuple[float, float]:
    return (-100.0, 100.0) if function == "f6" else (-5.0, 5.0)


@dataclass(frozen=True, slots=True)
class CECRunSpec:
    """One cell of the exact 120-run CEC matrix."""

    function: Literal["f6", "f9"]
    dimension: Literal[2, 10]
    algorithm: Literal["ga", "pso"]
    seed: int
    budget: int

    def __post_init__(self) -> None:
        if self.function not in _FUNCTIONS:
            raise ValueError("function must be exactly 'f6' or 'f9'")
        dimension = _integer(self.dimension, "dimension")
        if dimension not in _DIMENSIONS:
            raise ValueError("dimension must be exactly 2 or 10")
        if self.algorithm not in CEC_ALGORITHMS:
            raise ValueError("algorithm must be exactly 'ga' or 'pso'")
        seed = _integer(self.seed, "seed")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        budget = _integer(self.budget, "budget")
        if budget != 10_000 * dimension:
            raise ValueError("budget must be exactly 10,000 times dimension")
        object.__setattr__(self, "dimension", dimension)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "budget", budget)

    @property
    def run_id(self) -> str:
        return (
            f"{self.function}-d{self.dimension:02d}-"
            f"{self.algorithm}-s{self.seed}"
        )


def _algorithm_parameters(spec: CECRunSpec) -> dict[str, object]:
    return cec_algorithm_parameters(spec.algorithm, spec.dimension, spec.budget)


def _validated_parameters(spec: CECRunSpec, values: object) -> dict[str, object]:
    if not isinstance(values, Mapping):
        raise TypeError("parameters must be a mapping")
    parameters = dict(values)
    expected = _algorithm_parameters(spec)
    if set(parameters) != set(expected):
        raise ValueError("parameters do not have the frozen algorithm fields")
    canonical: dict[str, object] = {}
    for key, expected_value in expected.items():
        actual = parameters[key]
        if isinstance(expected_value, int):
            canonical[key] = _integer(actual, f"parameters.{key}")
        elif isinstance(expected_value, float):
            canonical[key] = _number(actual, f"parameters.{key}")
        else:
            if not isinstance(actual, str):
                raise TypeError(f"parameters.{key} must be a string")
            canonical[key] = actual
        if canonical[key] != expected_value:
            raise ValueError("parameters do not match the frozen algorithm settings")
    return canonical


@dataclass(frozen=True, slots=True, eq=False)
class CECRunRecord:
    """Strict, immutable seed-level result from one full-budget run."""

    schema_version: int
    run_id: str
    function: Literal["f6", "f9"]
    dimension: Literal[2, 10]
    algorithm: Literal["ga", "pso"]
    seed: int
    budget: int
    evaluations: int
    best_point: np.ndarray
    raw_objective: float
    bias: float
    final_error: float
    negative_error_clamped: bool
    runtime_seconds: float
    initial_population_sha256: str
    initial_seed_sequence: tuple[int, int]
    optimiser_seed_sequence: tuple[int, int]
    parameters: Mapping[str, object]
    checkpoint_evaluations: np.ndarray
    checkpoint_raw_best: np.ndarray
    checkpoint_error: np.ndarray
    config_sha256: str
    source_sha256: str
    cec_support_sha256: str

    def __post_init__(self) -> None:
        schema_version = _integer(self.schema_version, "schema_version")
        if schema_version != CEC_RUN_SCHEMA_VERSION:
            raise ValueError("unsupported CEC run schema_version")
        spec = CECRunSpec(
            self.function,
            self.dimension,
            self.algorithm,
            self.seed,
            self.budget,
        )
        if self.run_id != spec.run_id:
            raise ValueError("run_id does not match the run specification")
        evaluations = _integer(self.evaluations, "evaluations")
        if evaluations != spec.budget:
            raise ValueError("evaluations must equal the exact run budget")
        if not isinstance(self.negative_error_clamped, bool):
            raise TypeError("negative_error_clamped must be boolean")

        best_point = _readonly(self.best_point, dtype=np.float64)
        lower_bound, upper_bound = _function_bounds(spec.function)
        if np.any(best_point < lower_bound) or np.any(best_point > upper_bound):
            raise ValueError('best_point lies outside the official function bounds')
        if best_point.shape != (spec.dimension,) or not np.isfinite(best_point).all():
            raise ValueError("best_point must be one finite vector of the run dimension")
        raw_objective = _number(self.raw_objective, "raw_objective")
        bias = _number(self.bias, "bias")
        if bias != _function_bias(spec.function):
            raise ValueError("bias does not match the official function bias")
        observed_error = raw_objective - bias
        if observed_error < -_NEGATIVE_ERROR_TOLERANCE:
            raise ValueError("raw objective is below the official optimum")
        expected_error = max(0.0, observed_error)
        final_error = _number(self.final_error, "final_error")
        if final_error < 0.0 or abs(final_error - expected_error) > _VALUE_TOLERANCE:
            raise ValueError("final_error is inconsistent with raw objective and bias")
        if self.negative_error_clamped != (observed_error < 0.0):
            raise ValueError("negative-error clamp flag is inconsistent")
        runtime_seconds = _number(self.runtime_seconds, "runtime_seconds")
        if runtime_seconds < 0.0:
            raise ValueError("runtime_seconds must be non-negative")

        population_hash = _sha256(
            self.initial_population_sha256, "initial_population_sha256"
        )
        if population_hash != initial_population_sha256(cec_initial_population(spec)):
            raise ValueError("initial population hash does not match the frozen seed stream")
        initial_sequence = tuple(
            _integer(item, "initial_seed_sequence")
            for item in self.initial_seed_sequence
        )
        optimiser_sequence = tuple(
            _integer(item, "optimiser_seed_sequence")
            for item in self.optimiser_seed_sequence
        )
        expected_stream = 1 if spec.algorithm == "ga" else 2
        if initial_sequence != (spec.seed, 0):
            raise ValueError("initial_seed_sequence must be exactly (seed, 0)")
        if optimiser_sequence != (spec.seed, expected_stream):
            raise ValueError("optimiser_seed_sequence has the wrong algorithm stream")
        parameters = _validated_parameters(spec, self.parameters)

        checkpoint_evaluations = _integer_vector(
            self.checkpoint_evaluations, "checkpoint_evaluations"
        )
        checkpoint_raw_best = _readonly(
            self.checkpoint_raw_best, dtype=np.float64
        )
        checkpoint_error = _readonly(self.checkpoint_error, dtype=np.float64)
        expected_evaluations = np.arange(100, spec.budget + 1, 100, dtype=np.int64)
        if not np.array_equal(checkpoint_evaluations, expected_evaluations):
            raise ValueError("checkpoint evaluations must cover every exact 100 evaluations")
        if (
            checkpoint_raw_best.shape != checkpoint_evaluations.shape
            or checkpoint_error.shape != checkpoint_evaluations.shape
            or not np.isfinite(checkpoint_raw_best).all()
            or not np.isfinite(checkpoint_error).all()
            or np.any(np.diff(checkpoint_raw_best) > _VALUE_TOLERANCE)
        ):
            raise ValueError("checkpoint histories are malformed or non-monotone")
        raw_checkpoint_error = checkpoint_raw_best - bias
        if np.any(raw_checkpoint_error < -_NEGATIVE_ERROR_TOLERANCE):
            raise ValueError("checkpoint objective is below the official optimum")
        if not np.allclose(
            checkpoint_error,
            np.maximum(raw_checkpoint_error, 0.0),
            rtol=0.0,
            atol=_VALUE_TOLERANCE,
        ):
            raise ValueError("checkpoint errors disagree with raw objectives and bias")
        if (
            abs(float(checkpoint_raw_best[-1]) - raw_objective) > _VALUE_TOLERANCE
            or abs(float(checkpoint_error[-1]) - final_error) > _VALUE_TOLERANCE
        ):
            raise ValueError("final checkpoint does not match the final result")

        config_hash = _sha256(self.config_sha256, "config_sha256")
        source_hash = _sha256(self.source_sha256, "source_sha256")
        support_hash = _sha256(self.cec_support_sha256, "cec_support_sha256")
        if support_hash != CEC_SUPPORT_SHA256:
            raise ValueError("cec_support_sha256 does not match official support data")
        object.__setattr__(self, "schema_version", schema_version)
        object.__setattr__(self, "evaluations", evaluations)
        object.__setattr__(self, "best_point", best_point)
        object.__setattr__(self, "raw_objective", raw_objective)
        object.__setattr__(self, "bias", bias)
        object.__setattr__(self, "final_error", final_error)
        object.__setattr__(self, "runtime_seconds", runtime_seconds)
        object.__setattr__(self, "initial_population_sha256", population_hash)
        object.__setattr__(self, "initial_seed_sequence", initial_sequence)
        object.__setattr__(self, "optimiser_seed_sequence", optimiser_sequence)
        object.__setattr__(
            self, "parameters", MappingProxyType(dict(sorted(parameters.items())))
        )
        object.__setattr__(self, "checkpoint_evaluations", checkpoint_evaluations)
        object.__setattr__(self, "checkpoint_raw_best", checkpoint_raw_best)
        object.__setattr__(self, "checkpoint_error", checkpoint_error)
        object.__setattr__(self, "config_sha256", config_hash)
        object.__setattr__(self, "source_sha256", source_hash)
        object.__setattr__(self, "cec_support_sha256", support_hash)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CECRunRecord) and cec_record_payload(
            self
        ) == cec_record_payload(other)


def planned_cec_runs(config: Task2Config) -> tuple[CECRunSpec, ...]:
    """Return the frozen Cartesian matrix in deterministic execution order."""

    if not isinstance(config, Task2Config):
        raise TypeError("config must be a Task2Config")
    if config.seeds.cec != tuple(range(7085, 7100)):
        raise ValueError("CEC seeds must be exactly 7085 through 7099")
    specs = tuple(
        CECRunSpec(
            function,
            dimension,
            algorithm,
            seed,
            config.cec.evaluations_per_dimension * dimension,
        )
        for function in config.cec.functions
        for dimension in config.cec.dimensions
        for algorithm in CEC_ALGORITHMS
        for seed in config.seeds.cec
    )
    if len(specs) != 120 or len({spec.run_id for spec in specs}) != len(specs):
        raise ValueError("CEC configuration does not produce 120 unique runs")
    if sum(spec.budget for spec in specs) != 7_200_000:
        raise ValueError("CEC configuration does not total 7,200,000 evaluations")
    return specs


def cec_initial_population(spec: CECRunSpec) -> np.ndarray:
    """Generate the shared normalised start using SeedSequence([seed, 0])."""

    if not isinstance(spec, CECRunSpec):
        raise TypeError("spec must be a CECRunSpec")
    generator = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([spec.seed, 0]))
    )
    normalised = generator.random((100, spec.dimension))
    lower, upper = _function_bounds(spec.function)
    return _readonly(lower + normalised * (upper - lower), dtype=np.float64)


def _checkpoint_errors(raw_values: np.ndarray, bias: float) -> np.ndarray:
    raw_error = np.asarray(raw_values, dtype=np.float64) - bias
    if np.any(raw_error < -_NEGATIVE_ERROR_TOLERANCE):
        raise ValueError("optimiser returned an objective below the official optimum")
    return np.maximum(raw_error, 0.0)


def cec_record_from_optimisation(
    spec: CECRunSpec,
    result: OptimisationResult,
    *,
    runtime_seconds: float,
    config_sha256: str,
    source_sha256: str,
    cec_support_sha256: str,
) -> CECRunRecord:
    """Validate an optimiser result and bind it to full provenance."""

    if not isinstance(spec, CECRunSpec):
        raise TypeError("spec must be a CECRunSpec")
    if not isinstance(result, OptimisationResult):
        raise TypeError("result must be an OptimisationResult")
    if result.algorithm != spec.algorithm:
        raise ValueError("optimiser algorithm does not match the run specification")
    if result.evaluations != spec.budget:
        raise ValueError("optimiser result does not consume the exact run budget")
    expected_hash = initial_population_sha256(cec_initial_population(spec))
    if result.initial_population_sha256 != expected_hash:
        raise ValueError("optimiser result used the wrong initial population")
    expected_checkpoints = np.arange(100, spec.budget + 1, 100, dtype=np.int64)
    if not np.array_equal(result.checkpoint_evaluations, expected_checkpoints):
        raise ValueError("optimiser checkpoints do not cover each 100 evaluations")
    bias = _function_bias(spec.function)
    checkpoint_error = _checkpoint_errors(result.checkpoint_best, bias)
    raw_error = result.best_value - bias
    if raw_error < -_NEGATIVE_ERROR_TOLERANCE:
        raise ValueError("optimiser result is below the official optimum")
    final_error = max(0.0, raw_error)
    negative_clamped = raw_error < 0.0
    if negative_clamped != bool(np.any(result.checkpoint_best - bias < 0.0)):
        raise ValueError("final and checkpoint negative-error clamp states disagree")
    stream = 1 if spec.algorithm == "ga" else 2
    return CECRunRecord(
        schema_version=CEC_RUN_SCHEMA_VERSION,
        run_id=spec.run_id,
        function=spec.function,
        dimension=spec.dimension,
        algorithm=spec.algorithm,
        seed=spec.seed,
        budget=spec.budget,
        evaluations=result.evaluations,
        best_point=result.best_point,
        raw_objective=result.best_value,
        bias=bias,
        final_error=final_error,
        negative_error_clamped=negative_clamped,
        runtime_seconds=runtime_seconds,
        initial_population_sha256=result.initial_population_sha256,
        initial_seed_sequence=(spec.seed, 0),
        optimiser_seed_sequence=(spec.seed, stream),
        parameters=_algorithm_parameters(spec),
        checkpoint_evaluations=result.checkpoint_evaluations,
        checkpoint_raw_best=result.checkpoint_best,
        checkpoint_error=checkpoint_error,
        config_sha256=config_sha256,
        source_sha256=source_sha256,
        cec_support_sha256=cec_support_sha256,
    )


def execute_cec_spec(
    spec: CECRunSpec,
    *,
    config_sha256: str,
    source_sha256: str,
    cec_support_sha256: str = CEC_SUPPORT_SHA256,
    data_dir: str | Path | None = None,
) -> CECRunRecord:
    """Execute one full-budget run with independent frozen random streams."""

    if not isinstance(spec, CECRunSpec):
        raise TypeError("spec must be a CECRunSpec")
    if cec_support_sha256 != CEC_SUPPORT_SHA256:
        raise ValueError("cec_support_sha256 does not match official support data")
    function = cec_function(spec.function, spec.dimension, data_dir=data_dir)
    lower, upper = function.bounds
    bounds = np.tile(
        np.asarray([[lower, upper]], dtype=np.float64), (spec.dimension, 1)
    )
    stream = 1 if spec.algorithm == "ga" else 2
    generator = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([spec.seed, stream]))
    )
    optimiser = optimise_cec_ga if spec.algorithm == "ga" else optimise_cec_pso
    started = time.perf_counter()
    result = optimiser(
        function,
        bounds,
        budget=spec.budget,
        initial_population=cec_initial_population(spec),
        rng=generator,
    )
    return cec_record_from_optimisation(
        spec,
        result,
        runtime_seconds=time.perf_counter() - started,
        config_sha256=config_sha256,
        source_sha256=source_sha256,
        cec_support_sha256=cec_support_sha256,
    )


_RUN_PAYLOAD_KEYS = {
    "schema_version",
    "run_id",
    "function",
    "dimension",
    "algorithm",
    "seed",
    "budget",
    "evaluations",
    "best_point",
    "raw_objective",
    "bias",
    "final_error",
    "negative_error_clamped",
    "runtime_seconds",
    "initial_population_sha256",
    "initial_seed_sequence",
    "optimiser_seed_sequence",
    "parameters",
    "checkpoint_evaluations",
    "checkpoint_raw_best",
    "checkpoint_error",
    "config_sha256",
    "source_sha256",
    "cec_support_sha256",
}


def cec_record_payload(record: CECRunRecord) -> dict[str, object]:
    if not isinstance(record, CECRunRecord):
        raise TypeError("record must be a CECRunRecord")
    return {
        "schema_version": record.schema_version,
        "run_id": record.run_id,
        "function": record.function,
        "dimension": record.dimension,
        "algorithm": record.algorithm,
        "seed": record.seed,
        "budget": record.budget,
        "evaluations": record.evaluations,
        "best_point": record.best_point.tolist(),
        "raw_objective": record.raw_objective,
        "bias": record.bias,
        "final_error": record.final_error,
        "negative_error_clamped": record.negative_error_clamped,
        "runtime_seconds": record.runtime_seconds,
        "initial_population_sha256": record.initial_population_sha256,
        "initial_seed_sequence": list(record.initial_seed_sequence),
        "optimiser_seed_sequence": list(record.optimiser_seed_sequence),
        "parameters": dict(record.parameters),
        "checkpoint_evaluations": record.checkpoint_evaluations.tolist(),
        "checkpoint_raw_best": record.checkpoint_raw_best.tolist(),
        "checkpoint_error": record.checkpoint_error.tolist(),
        "config_sha256": record.config_sha256,
        "source_sha256": record.source_sha256,
        "cec_support_sha256": record.cec_support_sha256,
    }


def cec_record_from_payload(payload: Mapping[str, object]) -> CECRunRecord:
    try:
        values = dict(payload)
    except (TypeError, ValueError) as exc:
        raise TypeError("CEC run payload must be a mapping") from exc
    missing = sorted(_RUN_PAYLOAD_KEYS - set(values))
    unexpected = sorted(set(values) - _RUN_PAYLOAD_KEYS)
    if missing:
        raise ValueError("CEC run payload is missing: " + ", ".join(missing))
    if unexpected:
        raise ValueError(
            "CEC run payload contains unexpected fields: " + ", ".join(unexpected)
        )
    for label in ("run_id", "function", "algorithm"):
        if not isinstance(values[label], str):
            raise TypeError(f"{label} must be a string")
    if not isinstance(values["negative_error_clamped"], bool):
        raise TypeError("negative_error_clamped must be boolean")
    sequence_labels = (
        "best_point",
        "initial_seed_sequence",
        "optimiser_seed_sequence",
        "checkpoint_evaluations",
        "checkpoint_raw_best",
        "checkpoint_error",
    )
    for label in sequence_labels:
        if isinstance(values[label], (str, bytes)) or not isinstance(
            values[label], Sequence
        ):
            raise TypeError(f"{label} must be a sequence")
    if not isinstance(values["parameters"], Mapping):
        raise TypeError("parameters must be a mapping")
    return CECRunRecord(
        schema_version=_integer(values["schema_version"], "schema_version"),
        run_id=values["run_id"],
        function=values["function"],
        dimension=_integer(values["dimension"], "dimension"),
        algorithm=values["algorithm"],
        seed=_integer(values["seed"], "seed"),
        budget=_integer(values["budget"], "budget"),
        evaluations=_integer(values["evaluations"], "evaluations"),
        best_point=np.asarray(values["best_point"], dtype=np.float64),
        raw_objective=_number(values["raw_objective"], "raw_objective"),
        bias=_number(values["bias"], "bias"),
        final_error=_number(values["final_error"], "final_error"),
        negative_error_clamped=values["negative_error_clamped"],
        runtime_seconds=_number(values["runtime_seconds"], "runtime_seconds"),
        initial_population_sha256=values["initial_population_sha256"],
        initial_seed_sequence=tuple(values["initial_seed_sequence"]),
        optimiser_seed_sequence=tuple(values["optimiser_seed_sequence"]),
        parameters=values["parameters"],
        checkpoint_evaluations=values["checkpoint_evaluations"],
        checkpoint_raw_best=np.asarray(
            values["checkpoint_raw_best"], dtype=np.float64
        ),
        checkpoint_error=np.asarray(values["checkpoint_error"], dtype=np.float64),
        config_sha256=values["config_sha256"],
        source_sha256=values["source_sha256"],
        cec_support_sha256=values["cec_support_sha256"],
    )


def _identity_matches_record(
    identity: Mapping[str, str], record: CECRunRecord
) -> dict[str, str]:
    try:
        values = dict(identity)
    except (TypeError, ValueError) as exc:
        raise TypeError("artifact identity must be a mapping") from exc
    if set(values) != _IDENTITY_KEYS:
        raise ValueError("artifact identity has missing or unexpected fields")
    expected = {
        "config_sha256": record.config_sha256,
        "source_sha256": record.source_sha256,
        "input_sha256": record.initial_population_sha256,
        "cec_support_sha256": record.cec_support_sha256,
    }
    if values != expected:
        raise ArtifactConflictError("artifact identity disagrees with the CEC record")
    return values


def load_cec_record(directory: str | Path) -> CECRunRecord:
    path = Path(directory) / "result.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ArtifactConflictError(f"CEC result is absent or invalid at {path}") from exc
    try:
        return cec_record_from_payload(payload)
    except (TypeError, ValueError) as exc:
        raise ArtifactConflictError(f"CEC result is semantically invalid at {path}") from exc


def _same_computational_result(
    first: CECRunRecord, second: CECRunRecord
) -> bool:
    first_payload = cec_record_payload(first)
    second_payload = cec_record_payload(second)
    first_payload.pop("runtime_seconds")
    second_payload.pop("runtime_seconds")
    return first_payload == second_payload


def publish_cec_record(
    root: str | Path,
    record: CECRunRecord,
    identity: Mapping[str, str],
) -> FinalizeResult:
    """Publish one seed result atomically, reusing only exact retries."""

    if not isinstance(record, CECRunRecord):
        raise TypeError("record must be a CECRunRecord")
    identity_values = _identity_matches_record(identity, record)
    spec = CECRunSpec(
        record.function,
        record.dimension,
        record.algorithm,
        record.seed,
        record.budget,
    )
    run = ArtifactRun.open(root, record.run_id, identity_values)
    if run.final_path.exists():
        try:
            finalised = run.finalize(
                required_paths=(_CEC_EXECUTION_ATTEMPT_PATH, "result.json")
            )
        except ValueError as exc:
            raise ArtifactConflictError(
                "finalized CEC publication lacks its execution-attempt marker or result"
            ) from exc
        _assert_execution_attempt_matches(
            finalised.path,
            spec,
            identity_values,
            state="finalized",
        )
        if not _same_computational_result(load_cec_record(finalised.path), record):
            raise ArtifactConflictError(
                "finalized same-identity CEC record differs from requested record"
            )
        return finalised
    attempt_path = run.staging_path / _CEC_EXECUTION_ATTEMPT_PATH
    if not attempt_path.is_file():
        raise ArtifactConflictError(
            "CEC publication requires a validated execution-attempt marker"
        )
    _assert_execution_attempt_matches(
        run.staging_path,
        spec,
        identity_values,
        state="staged",
    )
    staged_result = run.staging_path / "result.json"
    if staged_result.exists():
        if not _same_computational_result(load_cec_record(run.staging_path), record):
            raise ArtifactConflictError(
                "staged same-identity CEC record differs from requested record"
            )
    else:
        run.write_json("result.json", cec_record_payload(record))
    try:
        return run.finalize(
            required_paths=(_CEC_EXECUTION_ATTEMPT_PATH, "result.json")
        )
    except ValueError as exc:
        raise ArtifactConflictError(
            "staged CEC publication lacks its execution-attempt marker or result"
        ) from exc


def _validated_complete_records(
    records: Sequence[CECRunRecord], config: Task2Config
) -> tuple[CECRunRecord, ...]:
    expected_specs = planned_cec_runs(config)
    expected = {spec.run_id: spec for spec in expected_specs}
    observed: dict[str, CECRunRecord] = {}
    for record in records:
        if not isinstance(record, CECRunRecord):
            raise TypeError("records must contain CECRunRecord values")
        if record.run_id in observed:
            raise ValueError(f"duplicate CEC run: {record.run_id}")
        observed[record.run_id] = record
    missing = sorted(set(expected) - set(observed))
    unexpected = sorted(set(observed) - set(expected))
    if missing:
        raise ValueError("CEC matrix is missing runs: " + ", ".join(missing))
    if unexpected:
        raise ValueError("CEC matrix contains unexpected runs: " + ", ".join(unexpected))
    config_hash = canonical_config_hash(config)
    source_hashes: set[str] = set()
    for run_id, record in observed.items():
        spec = expected[run_id]
        actual_spec = (
            record.function,
            record.dimension,
            record.algorithm,
            record.seed,
            record.budget,
        )
        planned_spec = (
            spec.function,
            spec.dimension,
            spec.algorithm,
            spec.seed,
            spec.budget,
        )
        if actual_spec != planned_spec:
            raise ValueError(f"CEC record disagrees with planned spec: {run_id}")
        if record.config_sha256 != config_hash:
            raise ValueError(f"CEC record has the wrong config hash: {run_id}")
        if record.cec_support_sha256 != CEC_SUPPORT_SHA256:
            raise ValueError(f"CEC record has the wrong support hash: {run_id}")
        source_hashes.add(record.source_sha256)
    if len(source_hashes) != 1:
        raise ValueError("CEC records do not share one source hash")
    for function in _FUNCTIONS:
        for dimension in _DIMENSIONS:
            for seed in config.seeds.cec:
                ga = observed[f"{function}-d{dimension:02d}-ga-s{seed}"]
                pso = observed[f"{function}-d{dimension:02d}-pso-s{seed}"]
                if ga.initial_population_sha256 != pso.initial_population_sha256:
                    raise ValueError("paired GA and PSO runs do not share initial population")
    if sum(record.evaluations for record in observed.values()) != 7_200_000:
        raise ValueError("CEC records do not total 7,200,000 evaluations")
    return tuple(observed[spec.run_id] for spec in expected_specs)


def _holm_adjust(p_values: Sequence[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=lambda index: (p_values[index], index))
    adjusted = [1.0] * count
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * float(p_values[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def summarise_cec_runs(
    records: Sequence[CECRunRecord], config: Task2Config
) -> dict[str, object]:
    """Create descriptive results and secondary paired Wilcoxon/Holm tests."""

    validated = _validated_complete_records(records, config)
    descriptive: list[dict[str, object]] = []
    for function in _FUNCTIONS:
        for dimension in _DIMENSIONS:
            for algorithm in CEC_ALGORITHMS:
                errors = np.asarray(
                    [
                        record.final_error
                        for record in validated
                        if record.function == function
                        and record.dimension == dimension
                        and record.algorithm == algorithm
                    ],
                    dtype=np.float64,
                )
                quartiles = np.quantile(errors, [0.25, 0.75])
                descriptive.append(
                    {
                        "function": function,
                        "dimension": dimension,
                        "algorithm": algorithm,
                        "n": len(errors),
                        "mean": float(np.mean(errors)),
                        "sample_sd": float(np.std(errors, ddof=1)),
                        "median": float(np.median(errors)),
                        "iqr": float(quartiles[1] - quartiles[0]),
                        "best": float(np.min(errors)),
                        "worst": float(np.max(errors)),
                    }
                )

    paired: list[dict[str, object]] = []
    p_values: list[float] = []
    for function in _FUNCTIONS:
        for dimension in _DIMENSIONS:
            ga_by_seed = {
                record.seed: record.final_error
                for record in validated
                if record.function == function
                and record.dimension == dimension
                and record.algorithm == "ga"
            }
            pso_by_seed = {
                record.seed: record.final_error
                for record in validated
                if record.function == function
                and record.dimension == dimension
                and record.algorithm == "pso"
            }
            seeds = tuple(config.seeds.cec)
            ga_errors = np.asarray([ga_by_seed[seed] for seed in seeds])
            pso_errors = np.asarray([pso_by_seed[seed] for seed in seeds])
            differences = ga_errors - pso_errors
            if np.all(differences == 0.0):
                statistic, p_value = 0.0, 1.0
            else:
                result = wilcoxon(
                    ga_errors,
                    pso_errors,
                    alternative="two-sided",
                    zero_method="pratt",
                    method="auto",
                )
                statistic, p_value = float(result.statistic), float(result.pvalue)
            p_values.append(p_value)
            paired.append(
                {
                    "function": function,
                    "dimension": dimension,
                    "n_pairs": len(seeds),
                    "contrast": "ga_minus_pso",
                    "median_paired_difference": float(np.median(differences)),
                    "statistic": statistic,
                    "p_raw": p_value,
                }
            )
    for row, p_holm in zip(paired, _holm_adjust(p_values), strict=True):
        row["p_holm"] = p_holm
        row["reject_at_0_05"] = p_holm < 0.05
    return {
        "schema_version": 1,
        "run_count": len(validated),
        "total_evaluations": sum(record.evaluations for record in validated),
        "descriptive": descriptive,
        "paired_wilcoxon_holm": paired,
    }


def summarise_cec_convergence(
    records: Sequence[CECRunRecord], config: Task2Config
) -> list[dict[str, object]]:
    """Summarise checkpoint error by median and interquartile band."""

    validated = _validated_complete_records(records, config)
    rows: list[dict[str, object]] = []
    for function in _FUNCTIONS:
        for dimension in _DIMENSIONS:
            for algorithm in CEC_ALGORITHMS:
                group = [
                    record
                    for record in validated
                    if record.function == function
                    and record.dimension == dimension
                    and record.algorithm == algorithm
                ]
                evaluations = group[0].checkpoint_evaluations
                if any(
                    not np.array_equal(record.checkpoint_evaluations, evaluations)
                    for record in group[1:]
                ):
                    raise ValueError("CEC convergence checkpoints are not aligned")
                matrix = np.stack([record.checkpoint_error for record in group])
                log10_matrix = np.log10(np.maximum(matrix, 1e-16))
                rows.append(
                    {
                        "function": function,
                        "dimension": dimension,
                        "algorithm": algorithm,
                        "evaluations": evaluations.tolist(),
                        "q1_log10_error": np.quantile(
                            log10_matrix, 0.25, axis=0
                        ).tolist(),
                        "median_log10_error": np.median(
                            log10_matrix, axis=0
                        ).tolist(),
                        "q3_log10_error": np.quantile(
                            log10_matrix, 0.75, axis=0
                        ).tolist(),
                    }
                )
    return rows


def cec_experiment_source_manifest(repo_root: str | Path) -> dict[str, object]:
    """Hash the complete code/test seam that determines CEC outputs."""

    root = Path(repo_root).resolve()
    files: dict[str, dict[str, object]] = {}
    for relative in CEC_EXPERIMENT_SOURCE_PATHS:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"CEC experiment source file is missing: {relative}")
        files[relative] = {
            "sha256": sha256_file(path),
            "size": path.stat().st_size,
        }
    inventory = {
        "schema_version": 1,
        "inventory": "task2-cec-experiment-source",
        "paths": list(CEC_EXPERIMENT_SOURCE_PATHS),
        "files": files,
    }
    return {**inventory, "source_sha256": canonical_json_sha256(inventory)}


def _cec_artifact_inventory(
    artifact_root: str | Path,
    *,
    repo_root: Path,
) -> dict[str, object]:
    root = Path(artifact_root).resolve()
    try:
        root_label = root.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        root_label = str(root)
    if not root.exists():
        return {
            'root': root_label,
            'root_exists': False,
            'entries': [],
        }
    if not root.is_dir():
        raise ValueError('CEC artifact root exists but is not a directory')
    entries: list[dict[str, object]] = []
    for path in sorted(root.rglob('*'), key=lambda item: item.as_posix()):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            entries.append(
                {
                    'path': relative,
                    'kind': 'symlink',
                    'target': str(path.readlink()),
                }
            )
        elif path.is_dir():
            entries.append({'path': relative, 'kind': 'directory'})
        elif path.is_file():
            entries.append(
                {
                    'path': relative,
                    'kind': 'file',
                    'size': path.stat().st_size,
                    'sha256': sha256_file(path),
                }
            )
        else:
            entries.append({'path': relative, 'kind': 'other'})
    return {
        'root': root_label,
        'root_exists': True,
        'entries': entries,
    }


def _locked_requirement_version(lock_text: str, package: str) -> str:
    match = re.search(
        rf'(?mi)^{re.escape(package)}==([^\s]+)$',
        lock_text,
    )
    if match is None:
        raise ValueError(f'requirements lock omits {package}')
    return match.group(1)


def generate_cec_probe(
    config: Task2Config,
    *,
    repo_root: str | Path,
    cec_artifact_root: str | Path,
) -> dict[str, object]:
    '''Run the frozen eight-row official 10% CEC probe with full provenance.'''

    if not isinstance(config, Task2Config):
        raise TypeError('config must be a Task2Config')
    root = Path(repo_root).resolve()
    source_manifest = cec_experiment_source_manifest(root)
    config_hash = canonical_config_hash(config)
    lock_path = root / 'requirements.lock.txt'
    lock_bytes = lock_path.read_bytes()
    lock_text = lock_bytes.decode('utf-16' if lock_bytes.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')
    lock_text = lock_text.replace('\r\n', '\n').replace('\r', '\n')
    locked_versions = {
        'numpy': _locked_requirement_version(lock_text, 'numpy'),
        'scipy': _locked_requirement_version(lock_text, 'scipy'),
    }
    runtime_versions = {
        'python': platform.python_version(),
        'numpy': np.__version__,
        'scipy': scipy.__version__,
    }
    version_mismatches = {
        package: {
            'live': runtime_versions[package],
            'locked': locked,
        }
        for package, locked in locked_versions.items()
        if runtime_versions[package] != locked
    }
    environment = {
        'python': runtime_versions['python'],
        'numpy': runtime_versions['numpy'],
        'scipy': runtime_versions['scipy'],
        'locked_versions': locked_versions,
        'requirements_lock_sha256': sha256_file(lock_path),
        'live_lock_mismatch': bool(version_mismatches),
        'version_mismatches': version_mismatches,
    }
    environment['environment_sha256'] = canonical_json_sha256(environment)

    before_inventory = _cec_artifact_inventory(
        cec_artifact_root,
        repo_root=root,
    )
    data_dir = root / 'data' / 'raw' / 'cec2005'
    rows: list[dict[str, object]] = []
    paired: list[dict[str, object]] = []
    for function_name in _FUNCTIONS:
        for dimension in _DIMENSIONS:
            full_budget = 10_000 * dimension
            probe_budget = 1_000 * dimension
            paired_hashes: dict[str, str] = {}
            for algorithm, stream, optimiser in (
                ('ga', 1, optimise_cec_ga),
                ('pso', 2, optimise_cec_pso),
            ):
                spec = CECRunSpec(
                    function_name,
                    dimension,
                    algorithm,
                    7085,
                    full_budget,
                )
                function = cec_function(
                    function_name,
                    dimension,
                    data_dir=data_dir,
                )
                lower, upper = function.bounds
                bounds = np.tile(
                    np.asarray([[lower, upper]], dtype=np.float64),
                    (dimension, 1),
                )
                initial = cec_initial_population(spec)
                call_count = 0
                all_evaluations_bounded = True

                def counted_objective(
                    points: np.ndarray,
                    *,
                    _function=function,
                    _lower=lower,
                    _upper=upper,
                ) -> np.ndarray:
                    nonlocal call_count, all_evaluations_bounded
                    call_count += len(points)
                    all_evaluations_bounded = all_evaluations_bounded and bool(
                        np.all(points >= _lower) and np.all(points <= _upper)
                    )
                    return _function(points)

                generator = np.random.Generator(
                    np.random.PCG64(
                        np.random.SeedSequence([spec.seed, stream])
                    )
                )
                settings = cec_algorithm_parameters(
                    algorithm,
                    dimension,
                    probe_budget,
                )
                settings_sha256 = canonical_json_sha256(settings)
                result = optimiser(
                    counted_objective,
                    bounds,
                    budget=probe_budget,
                    initial_population=initial.copy(),
                    rng=generator,
                )
                audit_value = float(function(result.best_point[None, :])[0])
                audit_difference = abs(audit_value - result.best_value)
                final_error = max(0.0, float(result.best_value - function.bias))
                paired_hashes[algorithm] = result.initial_population_sha256
                rows.append(
                    {
                        'function': function_name,
                        'dimension': dimension,
                        'algorithm': algorithm,
                        'seed': spec.seed,
                        'budget_fraction': 0.1,
                        'budget': probe_budget,
                        'objective_evaluations_observed': call_count,
                        'result_evaluations': result.evaluations,
                        'final_checkpoint_evaluations': int(
                            result.checkpoint_evaluations[-1]
                        ),
                        'checkpoint_count': len(result.checkpoint_evaluations),
                        'raw_objective': float(result.best_value),
                        'bias': float(function.bias),
                        'final_error': final_error,
                        'finite_error': bool(np.isfinite(final_error)),
                        'best_point': result.best_point.tolist(),
                        'best_point_bounded': bool(
                            np.all(result.best_point >= lower)
                            and np.all(result.best_point <= upper)
                        ),
                        'all_evaluations_bounded': all_evaluations_bounded,
                        'initial_population_sha256': (
                            result.initial_population_sha256
                        ),
                        'initial_best_value': float(result.initial_best_value),
                        'executed_settings': settings,
                        'executed_settings_sha256': settings_sha256,
                        'review_only_objective_evaluations': 1,
                        'review_objective_at_best_point': audit_value,
                        'review_objective_abs_difference': audit_difference,
                    }
                )
            paired.append(
                {
                    'function': function_name,
                    'dimension': dimension,
                    'ga_initial_population_sha256': paired_hashes['ga'],
                    'pso_initial_population_sha256': paired_hashes['pso'],
                    'identical': paired_hashes['ga'] == paired_hashes['pso'],
                }
            )

    after_inventory = _cec_artifact_inventory(
        cec_artifact_root,
        repo_root=root,
    )
    artifact_inventory = {
        'before': before_inventory,
        'after': after_inventory,
        'unchanged': before_inventory == after_inventory,
    }
    pso_schedule_contract = []
    for dimension in _DIMENSIONS:
        budget = 1_000 * dimension
        settings = cec_algorithm_parameters('pso', dimension, budget)
        pso_schedule_contract.append(
            {
                'dimension': dimension,
                'budget': budget,
                'convention': settings['inertia_schedule'],
                'inertia_start': settings['inertia_start'],
                'inertia_end': settings['inertia_end'],
                'update_count': settings['update_count'],
                'first': {
                    'index': 0,
                    'preupdate_evaluations': 100,
                    'fraction': 0.0,
                    'inertia': settings['inertia_start'],
                },
                'middle': {
                    'index': settings['middle_update_index'],
                    'preupdate_evaluations': (
                        settings['middle_preupdate_evaluations']
                    ),
                    'batch_size': settings['middle_batch_size'],
                    'fraction': settings['middle_consumed_update_fraction'],
                    'inertia': settings['middle_inertia'],
                },
                'final': {
                    'index': settings['final_update_index'],
                    'preupdate_evaluations': (
                        settings['final_preupdate_evaluations']
                    ),
                    'batch_size': settings['final_batch_size'],
                    'fraction': settings['final_consumed_update_fraction'],
                    'inertia': settings['final_inertia'],
                },
            }
        )
    full_matrix_pso_schedule_contract = []
    for dimension in _DIMENSIONS:
        full_budget = 10_000 * dimension
        settings = cec_algorithm_parameters('pso', dimension, full_budget)
        full_matrix_pso_schedule_contract.append(
            {
                'dimension': dimension,
                'budget': full_budget,
                'executed_settings': settings,
                'executed_settings_sha256': canonical_json_sha256(settings),
                'binding_final_preupdate_evaluations': (
                    settings['final_preupdate_evaluations']
                ),
                'binding_final_inertia': settings['final_inertia'],
            }
        )
    checks = {
        'row_count_is_eight': len(rows) == 8,
        'all_objective_counts_exact': all(
            row['objective_evaluations_observed']
            == row['budget']
            == row['result_evaluations']
            for row in rows
        ),
        'all_final_checkpoints_exact': all(
            row['final_checkpoint_evaluations'] == row['budget']
            for row in rows
        ),
        'all_errors_finite': all(row['finite_error'] for row in rows),
        'all_best_points_bounded': all(
            row['best_point_bounded'] for row in rows
        ),
        'all_evaluations_bounded': all(
            row['all_evaluations_bounded'] for row in rows
        ),
        'all_paired_initial_populations_identical': all(
            row['identical'] for row in paired
        ),
        'all_settings_digests_match': all(
            canonical_json_sha256(row['executed_settings'])
            == row['executed_settings_sha256']
            for row in rows
        ),
        'all_review_objectives_match': all(
            row['review_objective_abs_difference'] == 0.0 for row in rows
        ),
        'cec_artifact_inventory_unchanged': artifact_inventory['unchanged'],
    }
    if not all(checks.values()):
        raise RuntimeError(f'CEC probe invariant failed: {checks!r}')
    return {
        'schema_version': 2,
        'probe': (
            'official-cec2005-f6-f9-d2-d10-ga-pso-'
            'seed7085-ten-percent-v2'
        ),
        'generator': {
            'function': 'task2.experiments.generate_cec_probe',
            'cli_route': 'python -m task2.cli probe-cec',
            'source_sha256': source_manifest['source_sha256'],
        },
        'source_manifest': source_manifest,
        'source_sha256': source_manifest['source_sha256'],
        'config_sha256': config_hash,
        'cec_support_sha256': CEC_SUPPORT_SHA256,
        'cec_source_audit': cec_source_audit(data_dir=data_dir),
        'environment': environment,
        'pso_schedule_contract': pso_schedule_contract,
        'full_matrix_pso_schedule_contract': (
            full_matrix_pso_schedule_contract
        ),
        'artifact_inventory': artifact_inventory,
        'checks': checks,
        'paired_initial_populations': paired,
        'runs': rows,
    }


def _assert_record_matches_requested_spec(
    record: CECRunRecord,
    spec: CECRunSpec,
    identity: Mapping[str, str],
    *,
    state: str,
) -> None:
    '''Reject a persisted/computed record before it can cross a run boundary.'''

    if not isinstance(record, CECRunRecord):
        raise ArtifactConflictError(f'{state} CEC result is not a validated record')
    actual_spec = CECRunSpec(
        record.function,
        record.dimension,
        record.algorithm,
        record.seed,
        record.budget,
    )
    if actual_spec != spec or record.evaluations != spec.budget:
        raise ArtifactConflictError(
            f'{state} CEC record disagrees with the requested run specification'
        )
    try:
        _identity_matches_record(identity, record)
    except (TypeError, ValueError, ArtifactConflictError) as exc:
        raise ArtifactConflictError(
            f'{state} CEC record disagrees with the requested artifact identity'
        ) from exc


def _execution_attempt_payload(
    spec: CECRunSpec,
    identity: Mapping[str, str],
) -> dict[str, object]:
    identity_values = dict(sorted(identity.items()))
    if set(identity_values) != _IDENTITY_KEYS:
        raise ValueError('execution-attempt identity has invalid fields')
    for key, value in identity_values.items():
        _sha256(value, f'execution-attempt identity {key}')
    return {
        'schema_version': _CEC_EXECUTION_ATTEMPT_SCHEMA_VERSION,
        'status': 'execution_attempt_may_have_started',
        'run_id': spec.run_id,
        'function': spec.function,
        'dimension': spec.dimension,
        'algorithm': spec.algorithm,
        'seed': spec.seed,
        'budget': spec.budget,
        'identity': identity_values,
        'recovery_policy': 'fail_closed_manual_new_experiment_identity',
    }


def _assert_execution_attempt_matches(
    directory: Path,
    spec: CECRunSpec,
    identity: Mapping[str, str],
    *,
    state: str,
) -> None:
    path = directory / _CEC_EXECUTION_ATTEMPT_PATH
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ArtifactConflictError(
            f'{state} CEC execution-attempt marker is absent or invalid'
        ) from exc
    if payload != _execution_attempt_payload(spec, identity):
        raise ArtifactConflictError(
            f'{state} CEC execution-attempt marker disagrees with the requested identity'
        )


def _run_or_reuse_cec_spec(
    spec: CECRunSpec,
    *,
    root: Path,
    identity: Mapping[str, str],
    config_hash: str,
    source_hash: str,
    data_dir: str | Path | None,
) -> tuple[CECRunRecord, bool]:
    """Serialize the absent-check, expensive execution, and publication per run."""

    with artifact_execution_claim(root, spec.run_id):
        run = ArtifactRun.open(root, spec.run_id, identity)
        if run.final_path.exists():
            finalised = run.finalize(
                required_paths=(_CEC_EXECUTION_ATTEMPT_PATH, "result.json")
            )
            record = load_cec_record(finalised.path)
            _assert_record_matches_requested_spec(
                record, spec, identity, state="finalized"
            )
            _assert_execution_attempt_matches(
                finalised.path, spec, identity, state='finalized'
            )
            return record, True
        if (run.staging_path / "result.json").exists():
            staged = load_cec_record(run.staging_path)
            _assert_record_matches_requested_spec(
                staged, spec, identity, state="staged"
            )
            _assert_execution_attempt_matches(
                run.staging_path, spec, identity, state='staged'
            )
            finalised = publish_cec_record(root, staged, identity)
            return load_cec_record(finalised.path), True
        attempt_path = run.staging_path / _CEC_EXECUTION_ATTEMPT_PATH
        if attempt_path.exists():
            _assert_execution_attempt_matches(
                run.staging_path, spec, identity, state='ambiguous'
            )
            raise ArtifactConflictError(
                'CEC execution state is ambiguous after an execution attempt; '
                'publish nothing and use a new experiment identity for manual restart'
            )
        run.write_json(
            _CEC_EXECUTION_ATTEMPT_PATH,
            _execution_attempt_payload(spec, identity),
        )
        computed = execute_cec_spec(
            spec,
            config_sha256=config_hash,
            source_sha256=source_hash,
            cec_support_sha256=CEC_SUPPORT_SHA256,
            data_dir=data_dir,
        )
        _assert_record_matches_requested_spec(
            computed, spec, identity, state="computed"
        )
        finalised = publish_cec_record(root, computed, identity)
        return load_cec_record(finalised.path), False


def run_cec_matrix(
    config: Task2Config,
    *,
    artifact_root: str | Path,
    source_sha256: str,
    data_dir: str | Path | None = None,
    specs: Sequence[CECRunSpec] | None = None,
    progress: Callable[[CECRunSpec, int, int, bool], None] | None = None,
) -> tuple[CECRunRecord, ...]:
    """Execute or exactly resume a subset of the frozen full matrix."""

    all_specs = planned_cec_runs(config)
    planned_by_id = {spec.run_id: spec for spec in all_specs}
    selected = tuple(all_specs if specs is None else specs)
    if not selected:
        raise ValueError("at least one CEC run spec is required")
    if len({spec.run_id for spec in selected}) != len(selected):
        raise ValueError("requested CEC run specs contain duplicates")
    for spec in selected:
        if not isinstance(spec, CECRunSpec) or planned_by_id.get(spec.run_id) != spec:
            raise ValueError("requested CEC run spec is outside the frozen matrix")
    source_hash = _sha256(source_sha256, "source_sha256")
    config_hash = canonical_config_hash(config)
    root = Path(artifact_root)
    records: list[CECRunRecord] = []
    for index, spec in enumerate(selected, start=1):
        population_hash = initial_population_sha256(cec_initial_population(spec))
        identity = {
            "config_sha256": config_hash,
            "source_sha256": source_hash,
            "input_sha256": population_hash,
            "cec_support_sha256": CEC_SUPPORT_SHA256,
        }
        record, reused = _run_or_reuse_cec_spec(
            spec,
            root=root,
            identity=identity,
            config_hash=config_hash,
            source_hash=source_hash,
            data_dir=data_dir,
        )
        if (
            record.run_id != spec.run_id
            or record.config_sha256 != config_hash
            or record.source_sha256 != source_hash
            or record.initial_population_sha256 != population_hash
            or record.cec_support_sha256 != CEC_SUPPORT_SHA256
        ):
            raise ArtifactConflictError("saved CEC record disagrees with current identity")
        records.append(record)
        if progress is not None:
            progress(spec, index, len(selected), reused)
    return tuple(records)


__all__ = [
    "CEC_ALGORITHMS",
    "CEC_EXPERIMENT_SOURCE_PATHS",
    "CEC_OBJECTIVE_CONSISTENCY_POLICY",
    "CEC_RUN_SCHEMA_VERSION",
    "CECRunRecord",
    "CECRunSpec",
    "cec_experiment_source_manifest",
    "cec_initial_population",
    "cec_record_from_optimisation",
    "cec_record_from_payload",
    "cec_record_payload",
    "execute_cec_spec",
    "generate_cec_probe",
    "load_cec_record",
    "planned_cec_runs",
    "publish_cec_record",
    "run_cec_matrix",
    "summarise_cec_convergence",
    "summarise_cec_runs",
]
