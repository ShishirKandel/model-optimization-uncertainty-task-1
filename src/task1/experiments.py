"""Leakage-controlled Task 1 experiment orchestration.

This module keeps three boundaries explicit:

* split manifests decide which row identities may participate in each stage;
* feature loading/model fitting is separate from outcome access;
* a run becomes visible only after a complete, hash-validated directory is
  promoted from staging.

The public high-level runners are implemented below the pure planning and
publication helpers.  No module import opens a cohort or outcome file.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, BinaryIO, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .calibration import (
    fit_interval_scale,
    fit_sigmoid_calibrator,
    median_iteration_count,
    select_f1_threshold,
)
from .config import Task1Config, config_sha256, validate_config
from .metrics import classification_metrics, regression_metrics
from .preprocess import FeatureSpec, feature_spec
from .provenance import json_values_equal, source_tree_sha256


SELECTION_YEARS = (2020, 2021, 2022)
CALIBRATION_YEAR = 2023
FINAL_YEAR = 2024

_FROZEN_OUTLIER_HISTORY_COUNT = 18
_RUN_FILES = (
    "predictions.csv",
    "metrics.json",
    "training_history.csv",
    "manifest.json",
)
_SHA256_HEX = frozenset("0123456789abcdef")
_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[str, threading.Lock] = {}
_LOCK_TIMEOUT_SECONDS = 30.0


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and set(value).issubset(_SHA256_HEX)
    )


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _feature_projection_sha256(frame: pd.DataFrame) -> str:
    """Hash only the canonical feature projection consumed by Task 1."""

    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("feature projection must be a non-empty DataFrame")
    if frame.columns.duplicated().any() or "row_id" not in frame:
        raise ValueError("feature projection columns must be unique and identified")
    canonical = frame.copy(deep=True)
    canonical["row_id"] = canonical["row_id"].map(str)
    canonical = canonical.sort_values("row_id", kind="mergesort").reset_index(drop=True)
    stream = io.StringIO(newline="")
    canonical.to_csv(
        stream, index=False, lineterminator="\n", na_rep="<NA>", float_format="%.17g"
    )
    return _sha256_bytes(stream.getvalue().encode("utf-8"))


def _manifest_projection_sha256(frame: pd.DataFrame) -> str:
    canonical = _required_manifest(frame).sort_values(
        ["protocol", "case", "role", "target_year", "row_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    stream = io.StringIO(newline="")
    canonical.to_csv(
        stream,
        index=False,
        lineterminator="\n",
        na_rep="<NA>",
        float_format="%.17g",
    )
    return _sha256_bytes(stream.getvalue().encode("utf-8"))


@dataclass(frozen=True)
class ExperimentIdentity:
    """Exact inputs that make one experiment request adoptable."""

    run_kind: str
    config_sha256: str
    config_file_sha256: str
    source_tree_sha256: str
    input_sha256: str
    split_sha256: str
    upstream_sha256: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.run_kind, str) or not self.run_kind.strip():
            raise ValueError("run_kind must be canonical non-blank text")
        if self.run_kind != self.run_kind.strip():
            raise ValueError("run_kind must be canonical non-blank text")
        for name in (
            "config_sha256",
            "config_file_sha256",
            "source_tree_sha256",
            "input_sha256",
            "split_sha256",
        ):
            if not _is_sha256(getattr(self, name)):
                raise ValueError(f"{name} must be a lowercase SHA-256")
        if not isinstance(self.upstream_sha256, tuple):
            raise ValueError("upstream_sha256 must be an ordered tuple")
        names: list[str] = []
        for item in self.upstream_sha256:
            if (
                not isinstance(item, tuple)
                or len(item) != 2
                or not isinstance(item[0], str)
                or not item[0].strip()
                or item[0] != item[0].strip()
                or not _is_sha256(item[1])
            ):
                raise ValueError("upstream_sha256 entries must be name/SHA tuples")
            names.append(item[0])
        if names != sorted(names) or len(names) != len(set(names)):
            raise ValueError("upstream_sha256 names must be unique and sorted")

    def as_dict(self) -> dict[str, object]:
        return {
            "run_kind": self.run_kind,
            "config_sha256": self.config_sha256,
            "config_file_sha256": self.config_file_sha256,
            "source_tree_sha256": self.source_tree_sha256,
            "input_sha256": self.input_sha256,
            "split_sha256": self.split_sha256,
            "upstream_sha256": {
                name: digest for name, digest in self.upstream_sha256
            },
        }

    @property
    def sha256(self) -> str:
        return _sha256_bytes(_canonical_json_bytes(self.as_dict()))


@dataclass(frozen=True)
class TemporalFold:
    validation_year: int
    train_row_ids: tuple[str, ...]
    validation_row_ids: tuple[str, ...]
    train_target_years: tuple[int, ...]
    validation_target_years: tuple[int, ...]


@dataclass(frozen=True)
class GeographicCase:
    protocol: str
    case: str
    group_column: str
    training_row_ids: tuple[str, ...]
    held_row_ids: tuple[str, ...]
    training_groups: tuple[str, ...]
    held_groups: tuple[str, ...]
    excluded_features: tuple[str, ...]

    def feature_spec(
        self, group: str, *, direct_coordinate_ablation: bool = False
    ) -> FeatureSpec:
        return feature_spec(
            group,
            lobo=self.protocol == "leave_one_basin_out",
            direct_coordinate_ablation=direct_coordinate_ablation,
        )


@dataclass(frozen=True)
class PermutedTargets:
    training: pd.DataFrame
    validation: pd.DataFrame
    column_permutations: Mapping[str, tuple[int, ...]]


@dataclass(frozen=True)
class RunPayload:
    predictions: pd.DataFrame
    metrics: Mapping[str, object]
    training_history: pd.DataFrame
    manifest: dict[str, object]


@dataclass(frozen=True)
class RunResult:
    run_directory: Path
    status: str
    manifest_sha256: str
    identity_sha256: str

    @property
    def directory(self) -> Path:
        return self.run_directory


def _required_manifest(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("split manifest must be a non-empty DataFrame")
    required = {
        "protocol",
        "case",
        "row_id",
        "role",
        "target_year",
        "GLO_ID",
        "BASIN",
        "excluded_features",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"split manifest lacks columns: {missing}")
    result = frame.loc[:, sorted(required)].copy()
    if result[["protocol", "case", "row_id", "role"]].isna().any().any():
        raise ValueError("split manifest identities must be non-null")
    for column in ("protocol", "case", "row_id", "role", "GLO_ID", "BASIN"):
        text = result[column].map(str)
        if text.str.strip().eq("").any() or not text.eq(text.str.strip()).all():
            raise ValueError(f"split manifest {column} must be canonical text")
        result[column] = text
    numeric = pd.to_numeric(result["target_year"], errors="coerce")
    if (
        numeric.isna().any()
        or not np.isfinite(numeric.to_numpy(dtype=float)).all()
        or not np.equal(numeric, np.floor(numeric)).all()
    ):
        raise ValueError("split target_year values must be finite integers")
    result["target_year"] = numeric.astype(int)
    if result.duplicated(["protocol", "case", "row_id"]).any():
        raise ValueError("split manifest duplicates a row within one case")
    return result


def development_fold_plan(manifest: pd.DataFrame) -> tuple[TemporalFold, ...]:
    """Return only the three model-selection folds, never 2023/2024."""

    frame = _required_manifest(manifest)
    rolling = frame.loc[frame["protocol"].eq("rolling_origin")]
    folds: list[TemporalFold] = []
    for year in SELECTION_YEARS:
        case = rolling.loc[rolling["case"].eq(f"target_{year}")]
        train = case.loc[case["role"].eq("fit")]
        validation = case.loc[case["role"].eq("validation")]
        unexpected = case.loc[~case["role"].isin(["fit", "validation"])]
        if train.empty or validation.empty or not unexpected.empty:
            raise ValueError(f"selection fold {year} has invalid roles")
        train_years = tuple(sorted(int(value) for value in train["target_year"].unique()))
        validation_years = tuple(
            sorted(int(value) for value in validation["target_year"].unique())
        )
        if not train_years or max(train_years) >= year or validation_years != (year,):
            raise ValueError(f"selection fold {year} is not strictly chronological")
        folds.append(
            TemporalFold(
                validation_year=year,
                train_row_ids=tuple(train.sort_values("row_id")["row_id"]),
                validation_row_ids=tuple(
                    validation.sort_values("row_id")["row_id"]
                ),
                train_target_years=train_years,
                validation_target_years=validation_years,
            )
        )
    return tuple(folds)


def calibration_partition(
    manifest: pd.DataFrame,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return fit-through-2022 and exact-2023 calibration membership."""

    frame = _required_manifest(manifest)
    rolling = frame.loc[frame["protocol"].eq("rolling_origin")]
    any_calibration = rolling.loc[rolling["role"].eq("calibration")]
    if (
        any_calibration.empty
        or not any_calibration["case"].eq("target_2023").all()
        or not any_calibration["target_year"].eq(CALIBRATION_YEAR).all()
    ):
        raise ValueError("calibration membership must be exact 2023")
    case = rolling.loc[rolling["case"].eq("target_2023")]
    fit = case.loc[case["role"].eq("fit")]
    calibration = case.loc[case["role"].eq("calibration")]
    unexpected = case.loc[~case["role"].isin(["fit", "calibration"])]
    if fit.empty or calibration.empty or not unexpected.empty:
        raise ValueError("calibration membership must be exact 2023")
    if (
        fit["target_year"].ge(CALIBRATION_YEAR).any()
        or not calibration["target_year"].eq(CALIBRATION_YEAR).all()
        or case["target_year"].ge(FINAL_YEAR).any()
    ):
        raise ValueError("calibration membership must be exact 2023")
    train_ids = tuple(fit.sort_values("row_id")["row_id"])
    calibration_ids = tuple(calibration.sort_values("row_id")["row_id"])
    if set(train_ids) & set(calibration_ids):
        raise ValueError("calibration and fit row identities overlap")
    return train_ids, calibration_ids


def geographic_case_plan(
    manifest: pd.DataFrame, protocol: str, case: str
) -> GeographicCase:
    """Validate one unseen-lake or leave-one-basin-out isolation boundary."""

    if protocol not in {"unseen_lake", "leave_one_basin_out"}:
        raise ValueError("unsupported geographic protocol")
    frame = _required_manifest(manifest)
    rows = frame.loc[
        frame["protocol"].eq(protocol) & frame["case"].eq(case)
    ]
    if rows.empty:
        raise ValueError("geographic case is missing")
    development = rows.loc[rows["target_year"].lt(FINAL_YEAR)]
    training = development.loc[development["role"].isin(["fit", "calibration"])]
    held = development.loc[development["role"].eq("held_out")]
    unexpected = development.loc[
        ~development["role"].isin(["fit", "calibration", "held_out"])
    ]
    if training.empty or held.empty or not unexpected.empty:
        raise ValueError("geographic case has invalid development roles")
    group_column = "GLO_ID" if protocol == "unseen_lake" else "BASIN"
    training_groups = tuple(sorted(set(training[group_column].map(str))))
    held_groups = tuple(sorted(set(held[group_column].map(str))))
    if set(training_groups) & set(held_groups):
        raise ValueError("held geographic group entered fitting or calibration")
    excluded_values = {
        item.strip()
        for value in rows["excluded_features"].fillna("").map(str)
        for item in value.split(",")
        if item.strip()
    }
    excluded = tuple(sorted(excluded_values))
    if protocol == "leave_one_basin_out":
        if held_groups != (case,) or len(training_groups) != 2:
            raise ValueError("LOBO must have one held and exactly two training basins")
        if excluded != ("BASIN",) or not rows["excluded_features"].eq("BASIN").all():
            raise ValueError("LOBO must exclude BASIN in every assignment")
    elif excluded:
        raise ValueError("unseen-lake case has unexpected feature exclusions")
    return GeographicCase(
        protocol=protocol,
        case=case,
        group_column=group_column,
        training_row_ids=tuple(training.sort_values("row_id")["row_id"]),
        held_row_ids=tuple(held.sort_values("row_id")["row_id"]),
        training_groups=training_groups,
        held_groups=held_groups,
        excluded_features=excluded,
    )


def _candidate_priority(
    row: Mapping[str, object],
    *,
    feature_group_order: tuple[str, ...],
    primary_kernel: str,
) -> tuple[int, int, str]:
    feature = str(row.get("feature_group", ""))
    try:
        feature_rank = feature_group_order.index(feature)
    except ValueError:
        feature_rank = len(feature_group_order)
    kernel = str(row.get("kernel", ""))
    kernel_rank = 0 if kernel in {"", primary_kernel} else 1
    return feature_rank, kernel_rank, str(row["candidate_id"])


def _scores_compare(
    left: Sequence[float], right: Sequence[float], tolerance: float
) -> int:
    for left_value, right_value in zip(left, right, strict=True):
        if left_value < right_value - tolerance:
            return -1
        if left_value > right_value + tolerance:
            return 1
    return 0


def select_development_candidates(
    metrics: pd.DataFrame,
    *,
    regression_metrics: tuple[str, ...],
    classification_metrics: tuple[str, ...],
    feature_group_order: tuple[str, ...],
    primary_kernel: str,
    tie_tolerance: float,
) -> dict[str, object]:
    """Select within each model family using equal-weight 2020--2022 means.

    Rows outside the three frozen selection years are discarded before any
    metric value is converted, so a 2023/2024 value cannot influence or even be
    inspected by this function.
    """

    if not isinstance(metrics, pd.DataFrame) or metrics.empty:
        raise ValueError("development metrics must be a non-empty DataFrame")
    required = {
        "candidate_id",
        "family",
        "task",
        "feature_group",
        "kernel",
        "target_year",
    }
    missing = sorted(required - set(metrics.columns))
    if missing:
        raise ValueError(f"development metrics lack columns: {missing}")
    if (
        isinstance(tie_tolerance, bool)
        or not isinstance(tie_tolerance, (int, float))
        or not math.isfinite(float(tie_tolerance))
        or float(tie_tolerance) < 0.0
    ):
        raise ValueError("tie_tolerance must be finite and non-negative")
    years = pd.to_numeric(metrics["target_year"], errors="coerce")
    if years.isna().any() or not np.equal(years, np.floor(years)).all():
        raise ValueError("development target years must be finite integers")
    selection = metrics.loc[years.astype(int).isin(SELECTION_YEARS)].copy()
    selection["target_year"] = years.loc[selection.index].astype(int)
    if selection.empty:
        raise ValueError("development metrics contain no selection rows")

    candidate_records: list[dict[str, object]] = []
    for candidate_id, rows in selection.groupby("candidate_id", sort=True):
        identities = rows[["family", "task", "feature_group", "kernel"]].drop_duplicates()
        if len(identities) != 1:
            raise ValueError(f"candidate {candidate_id} changes identity across folds")
        observed_years = tuple(sorted(int(value) for value in rows["target_year"]))
        if observed_years != SELECTION_YEARS:
            raise ValueError(
                f"candidate {candidate_id} must have exact selection years {SELECTION_YEARS}"
            )
        identity = identities.iloc[0].to_dict()
        task = str(identity["task"])
        metric_names = (
            regression_metrics if task == "regression" else classification_metrics
        )
        if task not in {"regression", "classification"} or not metric_names:
            raise ValueError(f"candidate {candidate_id} has invalid task/metrics")
        missing_metrics = sorted(set(metric_names) - set(rows.columns))
        if missing_metrics:
            raise ValueError(f"candidate {candidate_id} lacks metrics: {missing_metrics}")
        numeric = rows.loc[:, list(metric_names)].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError(f"candidate {candidate_id} selection metrics must be finite")
        macro = {name: float(numeric[name].mean()) for name in metric_names}
        candidate_records.append(
            {
                "candidate_id": str(candidate_id),
                **{key: str(value) for key, value in identity.items()},
                "macro_metrics": macro,
                "fold_count": len(rows),
            }
        )

    selected_records: list[dict[str, object]] = []
    for (task, family), candidates in _group_records(
        candidate_records, ("task", "family")
    ):
        metric_names = (
            regression_metrics if task == "regression" else classification_metrics
        )
        best = candidates[0]
        for candidate in candidates[1:]:
            candidate_scores = [
                float(candidate["macro_metrics"][name])  # type: ignore[index]
                for name in metric_names
            ]
            best_scores = [
                float(best["macro_metrics"][name])  # type: ignore[index]
                for name in metric_names
            ]
            comparison = _scores_compare(
                candidate_scores, best_scores, float(tie_tolerance)
            )
            if comparison < 0 or (
                comparison == 0
                and _candidate_priority(
                    candidate,
                    feature_group_order=feature_group_order,
                    primary_kernel=primary_kernel,
                )
                < _candidate_priority(
                    best,
                    feature_group_order=feature_group_order,
                    primary_kernel=primary_kernel,
                )
            ):
                best = candidate
        selected_records.append(dict(best))

    return {
        "schema_version": "task1-development-selection-v1",
        "selection_years": list(SELECTION_YEARS),
        "calibration_year_excluded": CALIBRATION_YEAR,
        "final_year_excluded": FINAL_YEAR,
        "aggregation": "equal_weight_macro_across_target_years",
        "tie_tolerance": float(tie_tolerance),
        "selected": sorted(
            selected_records, key=lambda row: (str(row["task"]), str(row["family"]))
        ),
        "candidates": sorted(candidate_records, key=lambda row: str(row["candidate_id"])),
    }


def _group_records(
    records: Sequence[dict[str, object]], keys: tuple[str, ...]
) -> Iterable[tuple[tuple[str, ...], list[dict[str, object]]]]:
    grouped: dict[tuple[str, ...], list[dict[str, object]]] = {}
    for record in records:
        identity = tuple(str(record[key]) for key in keys)
        grouped.setdefault(identity, []).append(record)
    for identity in sorted(grouped):
        yield identity, sorted(grouped[identity], key=lambda row: str(row["candidate_id"]))


def permute_training_targets(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    columns: tuple[str, ...],
    seed: int,
) -> PermutedTargets:
    """Permute each training target independently; validation is untouched."""

    if not isinstance(training, pd.DataFrame) or training.empty:
        raise ValueError("training frame must be non-empty")
    if not isinstance(validation, pd.DataFrame) or validation.empty:
        raise ValueError("validation frame must be non-empty")
    if "row_id" not in training or "row_id" not in validation:
        raise ValueError("training and validation require row_id")
    train_ids = tuple(training["row_id"].map(str))
    validation_ids = tuple(validation["row_id"].map(str))
    if len(set(train_ids)) != len(train_ids) or len(set(validation_ids)) != len(validation_ids):
        raise ValueError("training and validation row_id values must be unique")
    if overlap := sorted(set(train_ids) & set(validation_ids)):
        raise ValueError(f"training and validation row_id overlap: {overlap[:5]}")
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("permutation columns must be unique and non-empty")
    missing = sorted(set(columns) - set(training.columns))
    if missing:
        raise ValueError(f"training frame lacks permutation columns: {missing}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError("permutation seed must be a non-negative integer")
    permuted = training.copy(deep=True)
    permutations: dict[str, tuple[int, ...]] = {}
    for column in columns:
        seed_bytes = hashlib.sha256(f"{int(seed)}\0{column}".encode("utf-8")).digest()
        column_seed = int.from_bytes(seed_bytes[:8], "big", signed=False)
        order = np.random.Generator(np.random.PCG64(column_seed)).permutation(
            len(permuted)
        )
        source = training[column].to_numpy(copy=True)
        permuted[column] = source[order]
        permutations[column] = tuple(int(value) for value in order)
    return PermutedTargets(
        training=permuted,
        validation=validation.copy(deep=True),
        column_permutations=permutations,
    )


def cluster_bootstrap_metric_difference(
    frame: pd.DataFrame,
    *,
    cluster_column: str,
    actual_column: str,
    prediction_a_column: str,
    prediction_b_column: str,
    metric: Callable[[np.ndarray, np.ndarray], float],
    replicates: int,
    seed: int,
    confidence: float = 0.95,
) -> dict[str, object]:
    """Recompute a possibly nonlinear metric inside each whole-cluster draw."""

    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("bootstrap frame must be non-empty")
    required = {
        "row_id",
        cluster_column,
        actual_column,
        prediction_a_column,
        prediction_b_column,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"bootstrap frame lacks columns: {missing}")
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 2:
        raise ValueError("replicates must be an integer of at least two")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    ids = frame["row_id"].map(str)
    clusters = frame[cluster_column].map(str)
    if ids.duplicated().any() or clusters.str.strip().eq("").any():
        raise ValueError("bootstrap identities must be canonical and unique")
    arrays = [
        pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        for column in (actual_column, prediction_a_column, prediction_b_column)
    ]
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("bootstrap values must be finite")
    actual, prediction_a, prediction_b = arrays
    order = np.lexsort((ids.to_numpy(dtype=object), clusters.to_numpy(dtype=object)))
    cluster_values = clusters.to_numpy(dtype=object)[order]
    actual = actual[order]
    prediction_a = prediction_a[order]
    prediction_b = prediction_b[order]
    labels = sorted(set(cluster_values.tolist()))
    if len(labels) < 2:
        raise ValueError("bootstrap requires at least two clusters")
    blocks = [np.flatnonzero(cluster_values == label) for label in labels]
    generator = np.random.Generator(np.random.PCG64(seed))
    draws = generator.integers(0, len(blocks), size=(replicates, len(blocks)))

    def difference(indices: np.ndarray) -> float:
        value_a = float(metric(actual[indices], prediction_a[indices]))
        value_b = float(metric(actual[indices], prediction_b[indices]))
        if not np.isfinite([value_a, value_b]).all():
            raise ValueError("metric returned a non-finite value")
        return value_a - value_b

    replicate_values: list[float] = []
    for draw in draws:
        sampled = np.concatenate([blocks[index] for index in draw])
        replicate_values.append(difference(sampled))
    tail = (1.0 - float(confidence)) / 2.0
    lower, upper = np.quantile(replicate_values, [tail, 1.0 - tail])
    return {
        "estimate": difference(np.arange(len(frame))),
        "replicates": replicates,
        "seed": seed,
        "confidence": float(confidence),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "n_clusters": len(labels),
        "metric_recomputed_per_replicate": True,
        "replicate_differences": replicate_values,
    }


def _normalised_path(path: Path) -> str:
    return os.path.normcase(str(Path(path).resolve(strict=False)))


def _thread_lock(path: Path) -> threading.Lock:
    key = _normalised_path(path)
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


@contextmanager
def _process_lock(
    path: Path, *, timeout_seconds: float | None = _LOCK_TIMEOUT_SECONDS
):
    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        deadline = (
            None
            if timeout_seconds is None
            else time.monotonic() + float(timeout_seconds)
        )
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out locking run target: {path}")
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
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out locking run target: {path}")
                    time.sleep(0.01)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def _final_lifecycle_lock(workspace: Path):
    """Serialize preparation and execution of the one final transition."""

    root = Path(workspace) / "artifacts" / "task1"
    final_directory = root / "final_2024"
    lock_path = root / ".final_2024.publish.lock"
    with _thread_lock(final_directory):
        with _process_lock(lock_path, timeout_seconds=None):
            yield

def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".part", dir=path.parent
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _csv_bytes(frame: pd.DataFrame, label: str) -> bytes:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{label} must be a non-empty DataFrame")
    if frame.columns.duplicated().any():
        raise ValueError(f"{label} contains duplicate columns")
    stream = io.StringIO(newline="")
    frame.to_csv(stream, index=False, lineterminator="\n", float_format="%.17g")
    return stream.getvalue().encode("utf-8")


def _prepare_run_files(
    identity: ExperimentIdentity, payload: RunPayload
) -> dict[str, bytes]:
    if not isinstance(payload, RunPayload):
        raise TypeError("run producer must return RunPayload")
    if payload.manifest.get("identity") != identity.as_dict():
        raise ValueError("payload identity does not match requested run identity")
    reserved = {
        "schema_version",
        "status",
        "identity_sha256",
        "content_sha256",
        "row_counts",
    }
    conflict = sorted(reserved & set(payload.manifest))
    if conflict:
        raise ValueError(f"payload manifest uses reserved fields: {conflict}")
    predictions = _csv_bytes(payload.predictions, "predictions")
    history = _csv_bytes(payload.training_history, "training history")
    metrics = _canonical_json_bytes(dict(payload.metrics))
    contents = {
        "predictions.csv": _sha256_bytes(predictions),
        "metrics.json": _sha256_bytes(metrics),
        "training_history.csv": _sha256_bytes(history),
    }
    manifest = {
        **payload.manifest,
        "schema_version": "task1-experiment-run-v1",
        "status": "final",
        "identity_sha256": identity.sha256,
        "content_sha256": contents,
        "row_counts": {
            "predictions": int(len(payload.predictions)),
            "training_history": int(len(payload.training_history)),
        },
    }
    manifest_bytes = _canonical_json_bytes(manifest)
    return {
        "predictions.csv": predictions,
        "metrics.json": metrics,
        "training_history.csv": history,
        "manifest.json": manifest_bytes,
    }


def _snapshot_bytes(
    identity: ExperimentIdentity, files: Mapping[str, bytes]
) -> bytes:
    return _canonical_json_bytes(
        {
            "schema_version": "task1-run-recovery-v1",
            "identity": identity.as_dict(),
            "identity_sha256": identity.sha256,
            "files": {
                name: {
                    "sha256": _sha256_bytes(payload),
                    "base64": base64.b64encode(payload).decode("ascii"),
                }
                for name, payload in sorted(files.items())
            },
        }
    )


def _load_snapshot(path: Path, identity: ExperimentIdentity) -> dict[str, bytes]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"run recovery snapshot is unreadable: {error}") from error
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != "task1-run-recovery-v1"
        or value.get("identity") != identity.as_dict()
        or value.get("identity_sha256") != identity.sha256
    ):
        raise RuntimeError("run recovery snapshot identity mismatch")
    raw_files = value.get("files")
    if not isinstance(raw_files, dict) or set(raw_files) != set(_RUN_FILES):
        raise RuntimeError("run recovery snapshot file inventory is invalid")
    files: dict[str, bytes] = {}
    for name in _RUN_FILES:
        record = raw_files[name]
        if not isinstance(record, dict) or set(record) != {"sha256", "base64"}:
            raise RuntimeError("run recovery snapshot file record is invalid")
        try:
            payload = base64.b64decode(record["base64"], validate=True)
        except (TypeError, ValueError) as error:
            raise RuntimeError("run recovery snapshot has invalid base64") from error
        if _sha256_bytes(payload) != record["sha256"]:
            raise RuntimeError("run recovery snapshot file hash mismatch")
        files[name] = payload
    return files


def _load_json_no_duplicates(path: Path) -> dict[str, object]:
    def hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        value = json.loads(Path(path).read_bytes(), object_pairs_hook=hook)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"run manifest is unreadable: {error}") from error
    if not isinstance(value, dict):
        raise RuntimeError("run manifest root must be an object")
    return value


def _validate_run_directory(path: Path, identity: ExperimentIdentity) -> str:
    path = Path(path)
    if not path.is_dir():
        raise RuntimeError(f"final run directory is missing: {path}")
    observed_names = {item.name for item in path.iterdir()}
    if observed_names != set(_RUN_FILES):
        raise RuntimeError("final run directory is incomplete or has unexpected files")
    manifest = _load_json_no_duplicates(path / "manifest.json")
    if (
        manifest.get("schema_version") != "task1-experiment-run-v1"
        or manifest.get("status") != "final"
        or manifest.get("identity") != identity.as_dict()
        or manifest.get("identity_sha256") != identity.sha256
    ):
        raise RuntimeError("final run identity mismatch")
    hashes = manifest.get("content_sha256")
    expected_names = {"predictions.csv", "metrics.json", "training_history.csv"}
    if not isinstance(hashes, dict) or set(hashes) != expected_names:
        raise RuntimeError("final run content hash inventory is invalid")
    for name in expected_names:
        if not _is_sha256(hashes[name]) or _sha256_file(path / name) != hashes[name]:
            raise RuntimeError(f"final run content hash mismatch: {name}")
    predictions = pd.read_csv(path / "predictions.csv")
    history = pd.read_csv(path / "training_history.csv")
    counts = manifest.get("row_counts")
    if counts != {
        "predictions": len(predictions),
        "training_history": len(history),
    }:
        raise RuntimeError("final run row counts do not match saved CSV files")
    return _sha256_file(path / "manifest.json")


def publish_run(
    final_directory: Path,
    identity: ExperimentIdentity,
    producer: Callable[[], RunPayload],
    *,
    failure_injector: Callable[[str], None] | None = None,
) -> RunResult:
    """Execute once, resume exact staging bytes, and atomically publish a run."""

    if not isinstance(identity, ExperimentIdentity):
        raise TypeError("identity must be ExperimentIdentity")
    final_directory = Path(final_directory)
    final_directory.parent.mkdir(parents=True, exist_ok=True)
    lock_path = final_directory.with_name(f".{final_directory.name}.publish.lock")
    with _thread_lock(final_directory):
        with _process_lock(lock_path, timeout_seconds=None):
            return _publish_run_locked(
                final_directory,
                identity,
                producer,
                failure_injector=failure_injector,
            )


def _publish_run_locked(
    final_directory: Path,
    identity: ExperimentIdentity,
    producer: Callable[[], RunPayload],
    *,
    failure_injector: Callable[[str], None] | None = None,
) -> RunResult:
    """Publish while the caller holds the target lifecycle authority."""

    if not isinstance(identity, ExperimentIdentity):
        raise TypeError("identity must be ExperimentIdentity")
    final_directory = Path(final_directory)
    final_directory.parent.mkdir(parents=True, exist_ok=True)
    staging = final_directory.with_name(f".{final_directory.name}.staging")
    snapshot = staging / ".recovery.json"
    if final_directory.exists():
        manifest_sha = _validate_run_directory(final_directory, identity)
        return RunResult(
            final_directory,
            "reused",
            manifest_sha,
            identity.sha256,
        )

    resumed = False
    files: dict[str, bytes]
    if staging.exists():
        if not staging.is_dir():
            raise RuntimeError("unrecoverable staging target is not a directory")
        if snapshot.is_file():
            files = _load_snapshot(snapshot, identity)
            resumed = True
        elif {item.name for item in staging.iterdir()} == set(_RUN_FILES):
            manifest_sha = _validate_run_directory(staging, identity)
            os.replace(staging, final_directory)
            return RunResult(
                final_directory,
                "resumed",
                manifest_sha,
                identity.sha256,
            )
        elif not any(staging.iterdir()):
            files = _prepare_run_files(identity, producer())
            _atomic_write_bytes(snapshot, _snapshot_bytes(identity, files))
        else:
            raise RuntimeError("unrecoverable staging directory is incomplete")
    else:
        staging.mkdir()
        files = _prepare_run_files(identity, producer())
        _atomic_write_bytes(snapshot, _snapshot_bytes(identity, files))

    if failure_injector is not None:
        failure_injector("snapshot")
    phase_by_name = {
        "predictions.csv": "predictions",
        "metrics.json": "metrics",
        "training_history.csv": "history",
        "manifest.json": "manifest",
    }
    for name in _RUN_FILES:
        target = staging / name
        if target.is_file():
            if target.read_bytes() != files[name]:
                raise RuntimeError(f"staged file conflicts with recovery bytes: {name}")
        else:
            _atomic_write_bytes(target, files[name])
        if failure_injector is not None:
            failure_injector(phase_by_name[name])
    snapshot.unlink()
    if failure_injector is not None:
        failure_injector("recovery_removed")
    manifest_sha = _validate_run_directory(staging, identity)
    os.replace(staging, final_directory)
    return RunResult(
        final_directory,
        "resumed" if resumed else "created",
        manifest_sha,
        identity.sha256,
    )

# High-level runners keep feature and outcome access as separate seams.
_OUTCOME_COLUMNS = frozenset(
    {"target_area", "target_uncertainty", "proportional_change", "log_ratio",
     "expansion", "clear_direction", "uncertainty_ambiguous"}
)
_DEVELOPMENT_OUTCOMES = frozenset({"log_ratio", "expansion", "clear_direction"})
_FINAL_OUTCOMES = frozenset({"log_ratio", "expansion"})


@dataclass(frozen=True)
class ModelCandidate:
    candidate_id: str
    task: str
    family: str
    feature_group: str
    kernel: str = ""
    hyperparameter_id: str = ""

    def __post_init__(self) -> None:
        for name in ("candidate_id", "family", "feature_group"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"{name} must be canonical non-blank text")
        if self.task not in {"regression", "classification"}:
            raise ValueError("candidate task must be regression or classification")
        if self.kernel != self.kernel.strip() or self.hyperparameter_id != self.hyperparameter_id.strip():
            raise ValueError("candidate identity must be canonical")
        feature_spec(self.feature_group)


@dataclass(frozen=True)
class OutcomeRequest:
    row_ids: tuple[str, ...]
    target_years: tuple[int, ...]
    columns: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.row_ids or len(self.row_ids) != len(self.target_years):
            raise ValueError("outcome request row/year identities must align and be non-empty")
        if len(set(self.row_ids)) != len(self.row_ids):
            raise ValueError("outcome request row identities must be unique")
        if any(not isinstance(value, str) or not value for value in self.row_ids):
            raise ValueError("outcome request row identities must be non-blank strings")
        if not self.columns or not set(self.columns).issubset(_DEVELOPMENT_OUTCOMES):
            raise ValueError("outcome request columns are not approved Task 1 outcomes")
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("outcome request columns must be unique")
        if any(isinstance(year, bool) or not isinstance(year, int) for year in self.target_years):
            raise ValueError("outcome request target years must be integers")
        if any(year >= FINAL_YEAR for year in self.target_years):
            raise RuntimeError(
                "ordinary outcome access is development-only and rejects 2024"
            )


@dataclass(frozen=True)
class FinalOutcomeOpenContext:
    authorization_path: Path
    calibration_dir: Path
    attempt_marker_path: Path
    identity: ExperimentIdentity
    row_ids: tuple[str, ...]
    columns: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ExperimentIdentity):
            raise TypeError("final outcome context requires a run identity")
        if self.identity.run_kind != "final_2024":
            raise ValueError("final outcome context requires final_2024 identity")
        if not self.row_ids or len(set(self.row_ids)) != len(self.row_ids):
            raise ValueError("final outcome row identities must be non-empty and unique")
        if any(not isinstance(item, str) or not item for item in self.row_ids):
            raise ValueError("final outcome row identities must be canonical strings")
        if not self.columns or not set(self.columns).issubset(_FINAL_OUTCOMES):
            raise ValueError("final outcome columns are not approved")
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("final outcome columns must be unique")


@dataclass(frozen=True)
class FinalOutcomeSnapshot:
    row_ids: tuple[str, ...]
    target_years: tuple[int, ...]
    columns: tuple[str, ...]
    values: tuple[tuple[float, ...], ...]
    canonical_bytes: bytes
    sha256: str
    source_sha256: str

    def __post_init__(self) -> None:
        if not self.row_ids or len(self.row_ids) != len(self.target_years):
            raise ValueError("final outcome snapshot row/year identities do not align")
        if set(self.target_years) != {FINAL_YEAR}:
            raise ValueError("final outcome snapshot must contain exact 2024 rows")
        if len(self.values) != len(self.row_ids):
            raise ValueError("final outcome snapshot values do not align")
        if any(len(row) != len(self.columns) for row in self.values):
            raise ValueError("final outcome snapshot columns do not align")
        numeric = np.asarray(self.values, dtype=np.float64)
        if numeric.ndim != 2 or not np.isfinite(numeric).all():
            raise ValueError("final outcome snapshot values must be finite")
        if not isinstance(self.canonical_bytes, bytes):
            raise TypeError("final outcome snapshot bytes must be immutable")
        if self.sha256 != _sha256_bytes(self.canonical_bytes):
            raise ValueError("final outcome snapshot hash is invalid")
        if not _is_sha256(self.source_sha256):
            raise ValueError("final outcome source hash is invalid")

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "row_id": row_id,
                    "target_year": self.target_years[index],
                    **{
                        name: self.values[index][column_index]
                        for column_index, name in enumerate(self.columns)
                    },
                }
                for index, row_id in enumerate(self.row_ids)
            ]
        )


class OutcomeStore:
    """Immutable development values and one durable sealed-source transition."""

    def __init__(
        self,
        development_rows: pd.DataFrame,
        *,
        final_source_opener: Callable[[], BinaryIO],
        expected_source_sha256: str,
        source_rows: pd.DataFrame,
    ) -> None:
        if not _is_sha256(expected_source_sha256):
            raise ValueError("expected sealed outcome source hash must be a SHA-256")
        if not callable(final_source_opener):
            raise TypeError("final outcome source opener must be callable")
        if not isinstance(development_rows, pd.DataFrame) or development_rows.empty:
            raise ValueError("development outcome snapshot must be non-empty")
        frame = development_rows.copy(deep=True)
        required = {"row_id", "target_year", "log_ratio", "expansion"}
        if frame.columns.duplicated().any() or not required.issubset(frame.columns):
            raise ValueError("development outcome snapshot schema is invalid")
        if frame["row_id"].isna().any() or not frame["row_id"].is_unique:
            raise ValueError("development outcome row identities must be unique")
        frame["row_id"] = frame["row_id"].map(str)
        years = pd.to_numeric(frame["target_year"], errors="coerce")
        if years.isna().any() or not np.equal(years, np.floor(years)).all():
            raise ValueError("development outcome target years must be integers")
        frame["target_year"] = years.astype(int)
        if frame["target_year"].ge(FINAL_YEAR).any():
            raise ValueError("development outcome snapshot must not materialize 2024")
        for name in ("log_ratio", "expansion"):
            values = pd.to_numeric(frame[name], errors="coerce")
            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError("development outcome snapshot contains non-finite values")
            frame[name] = values
        if "clear_direction" in frame:
            clear = pd.to_numeric(frame["clear_direction"], errors="coerce")
            if not clear.dropna().isin([0.0, 1.0]).all():
                raise ValueError("clear-direction values must be binary or missing")
            frame["clear_direction"] = clear
        self._development = frame.reset_index(drop=True)
        source = source_rows.loc[:, ["row_id", "target_year"]].copy(deep=True)
        if source["row_id"].isna().any() or not source["row_id"].is_unique:
            raise ValueError("sealed source row identities must be unique")
        source["row_id"] = source["row_id"].map(str)
        source["target_year"] = pd.to_numeric(
            source["target_year"], errors="raise"
        ).astype(int)
        self._source_row_numbers = {
            row_id: index + 1 for index, row_id in enumerate(source["row_id"])
        }
        self._source_years = dict(
            zip(source["row_id"], source["target_year"], strict=True)
        )
        self._source_rows = source.reset_index(drop=True)
        self._final_source_opener = final_source_opener
        self.expected_source_sha256 = expected_source_sha256
        self.development_sha256 = _feature_projection_sha256(
            self._development.sort_values("row_id", kind="mergesort")
        )
        self.development_requests: list[OutcomeRequest] = []
        self._lock = threading.Lock()
        self._final_open_attempted = False

    def snapshot_for_run(self) -> OutcomeStore:
        with self._lock:
            development = self._development.copy(deep=True)
            observed = _feature_projection_sha256(
                development.sort_values("row_id", kind="mergesort")
            )
            if observed != self.development_sha256:
                raise RuntimeError("development outcome identity changed")
            snapshot = OutcomeStore(
                development,
                final_source_opener=self._final_source_opener,
                expected_source_sha256=self.expected_source_sha256,
                source_rows=self._source_rows.copy(deep=True),
            )
            snapshot.development_requests = self.development_requests
            return snapshot

    def read_development(self, request: OutcomeRequest) -> pd.DataFrame:
        if not isinstance(request, OutcomeRequest):
            raise TypeError("development outcome read requires OutcomeRequest")
        self.development_requests.append(request)
        missing_columns = sorted(set(request.columns) - set(self._development))
        if missing_columns:
            raise RuntimeError(
                f"development outcome columns are unavailable: {missing_columns}"
            )
        indexed = self._development.set_index("row_id", drop=False)
        if not set(request.row_ids).issubset(indexed.index):
            raise RuntimeError("development outcome rows are missing")
        result = indexed.loc[
            list(request.row_ids), ["row_id", "target_year", *request.columns]
        ].reset_index(drop=True)
        if tuple(int(item) for item in result["target_year"]) != request.target_years:
            raise RuntimeError("development outcome year identity changed")
        return result.copy(deep=True)

    def _validate_durable_context(
        self,
        context: FinalOutcomeOpenContext,
        claim_path: Path,
        claim_nonce: bytes,
    ) -> None:
        if not isinstance(claim_nonce, bytes) or len(claim_nonce) != 32:
            raise RuntimeError("runner-owned durable claim nonce is invalid")
        required_paths = (
            context.authorization_path,
            context.calibration_dir / "manifest.json",
            context.attempt_marker_path,
            claim_path,
        )
        if any(not Path(path).is_file() for path in required_paths):
            raise RuntimeError("durable final authorization or attempt state is missing")
        authorization = _load_json_no_duplicates(context.authorization_path)
        authorization_sha256 = _sha256_file(context.authorization_path)
        calibration, calibration_sha256, calibration_identity = (
            _complete_run_manifest(context.calibration_dir, "final outcome store")
        )
        if calibration_identity.run_kind != "calibration":
            raise RuntimeError("final outcome calibration run kind changed")
        upstream = dict(context.identity.upstream_sha256)
        if upstream.get("authorization") != authorization_sha256:
            raise RuntimeError("final outcome authorization hash is not run-bound")
        if upstream.get("calibration_manifest") != calibration_sha256:
            raise RuntimeError("final outcome calibration hash is not run-bound")
        if authorization.get("schema_version") != "task1-final-one-open-authorization-v2":
            raise RuntimeError("final outcome authorization schema changed")
        if authorization.get("target_year") != FINAL_YEAR or authorization.get(
            "one_open"
        ) is not True:
            raise RuntimeError("final outcome authorization scope changed")
        if authorization.get("calibration_manifest_sha256") != calibration_sha256:
            raise RuntimeError("final outcome authorization calibration changed")
        selection_sha256 = _sha256_bytes(
            _canonical_json_bytes(calibration.get("selection"))
        )
        if authorization.get("selection_sha256") != selection_sha256:
            raise RuntimeError("final outcome authorized selection changed")
        details = calibration.get("calibration")
        if not isinstance(details, dict) or details.get("target_year") != CALIBRATION_YEAR:
            raise RuntimeError("final outcome calibration is not exact 2023")
        if authorization.get("calibration_row_ids_sha256") != details.get(
            "row_ids_sha256"
        ):
            raise RuntimeError("final outcome calibration membership changed")
        if authorization.get("final_row_ids_sha256") != _membership_sha256(
            context.row_ids
        ):
            raise RuntimeError("final outcome authorized membership changed")
        if authorization.get("sealed_outcome_source_sha256") != self.expected_source_sha256:
            raise RuntimeError("final outcome source authority changed")
        if authorization.get("development_outcome_sha256") != self.development_sha256:
            raise RuntimeError("final outcome development snapshot changed")
        if authorization.get("primary_manifest_sha256") != upstream.get(
            "primary_manifest"
        ):
            raise RuntimeError("final outcome primary manifest changed")
        for name in (
            "config_sha256", "config_file_sha256", "source_tree_sha256",
            "input_sha256", "split_sha256",
        ):
            if authorization.get(name) != getattr(context.identity, name):
                raise RuntimeError("final outcome run identity changed")
        marker = _load_json_no_duplicates(context.attempt_marker_path)
        expected_marker = {
            "schema_version": "task1-final-outcome-attempt-v2",
            "state": "outcome_open_attempted",
            "identity_sha256": context.identity.sha256,
            "authorization_sha256": authorization_sha256,
            "calibration_manifest_sha256": calibration_sha256,
            "selection_sha256": selection_sha256,
            "final_row_ids_sha256": _membership_sha256(context.row_ids),
            "sealed_outcome_source_sha256": self.expected_source_sha256,
        }
        if marker != expected_marker:
            raise RuntimeError("durable final attempt state is invalid")
        claim = _load_json_no_duplicates(claim_path)
        expected_claim = {
            "schema_version": "task1-final-outcome-claim-v1",
            "state": "outcome_open_claimed",
            "attempt_marker_sha256": _sha256_file(context.attempt_marker_path),
            "identity_sha256": context.identity.sha256,
            "authorization_sha256": authorization_sha256,
            "calibration_manifest_sha256": calibration_sha256,
            "selection_sha256": selection_sha256,
            "final_row_ids_sha256": _membership_sha256(context.row_ids),
            "sealed_outcome_source_sha256": self.expected_source_sha256,
            "claim_nonce_sha256": _sha256_bytes(claim_nonce),
        }
        if claim != expected_claim:
            raise RuntimeError("runner-owned durable final outcome claim is invalid")

    def open_final(self, context: FinalOutcomeOpenContext) -> FinalOutcomeSnapshot:
        raise RuntimeError("runner-owned durable claim is required")

    def _open_claimed_final(
        self,
        context: FinalOutcomeOpenContext,
        claim_path: Path,
        claim_nonce: bytes,
    ) -> FinalOutcomeSnapshot:
        if not isinstance(context, FinalOutcomeOpenContext):
            raise TypeError("final outcome open requires a durable context")
        self._validate_durable_context(context, claim_path, claim_nonce)
        if any(self._source_years.get(item) != FINAL_YEAR for item in context.row_ids):
            raise RuntimeError("final outcome rows are not exact 2024 source rows")
        with self._lock:
            if self._final_open_attempted:
                raise RuntimeError("final outcome source already had an open attempt")
            self._final_open_attempted = True
            with self._final_source_opener() as stream:
                source_bytes = stream.read()
            if not isinstance(source_bytes, bytes):
                raise TypeError("final outcome source opener must return binary bytes")
            source_sha256 = _sha256_bytes(source_bytes)
            if source_sha256 != self.expected_source_sha256:
                raise RuntimeError("sealed outcome source digest mismatch")
            selected_lines = {self._source_row_numbers[item] for item in context.row_ids}
            frame = pd.read_csv(
                io.BytesIO(source_bytes),
                usecols=["row_id", "target_year", *context.columns],
                dtype={"row_id": str},
                skiprows=lambda line: line != 0 and line not in selected_lines,
            )
            del source_bytes
        if frame["row_id"].duplicated().any():
            raise RuntimeError("sealed outcome source duplicates an authorized row")
        indexed = frame.set_index("row_id", drop=False)
        if set(indexed.index) != set(context.row_ids):
            raise RuntimeError("sealed outcome source lacks exact authorized rows")
        frame = indexed.loc[
            list(context.row_ids), ["row_id", "target_year", *context.columns]
        ].reset_index(drop=True)
        years = tuple(int(item) for item in frame["target_year"])
        if years != (FINAL_YEAR,) * len(context.row_ids):
            raise RuntimeError("sealed outcome source year identity changed")
        numeric = frame.loc[:, list(context.columns)].apply(pd.to_numeric, errors="coerce")
        values_array = numeric.to_numpy(dtype=np.float64)
        if not np.isfinite(values_array).all():
            raise RuntimeError("sealed outcome source contains invalid values")
        values = tuple(tuple(float(item) for item in row) for row in values_array)
        canonical_bytes = _canonical_json_bytes(
            {
                "row_ids": list(context.row_ids), "target_years": list(years),
                "columns": list(context.columns),
                "values": [list(row) for row in values],
            }
        )
        return FinalOutcomeSnapshot(
            context.row_ids, years, context.columns, values, canonical_bytes,
            _sha256_bytes(canonical_bytes), source_sha256,
        )


@dataclass(frozen=True)
class SensitivityDataset:
    """A separate immutable development cohort for prespecified sensitivity runs."""

    name: str
    manifest: pd.DataFrame
    features: pd.DataFrame
    outcomes: OutcomeStore
    input_sha256: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name
            or self.name != self.name.strip()
        ):
            raise ValueError("sensitivity dataset name must be canonical text")
        manifest = _required_manifest(self.manifest)
        if not isinstance(self.features, pd.DataFrame) or self.features.empty:
            raise ValueError("sensitivity feature table must be non-empty")
        features = self.features.copy(deep=True)
        required = {"row_id", "target_year", "GLO_ID", "BASIN"}
        missing = sorted(required - set(features))
        if missing:
            raise ValueError(
                f"sensitivity feature table lacks identity columns: {missing}"
            )
        contamination = sorted(set(features) & _OUTCOME_COLUMNS)
        if contamination:
            raise ValueError(
                f"sensitivity feature table contains outcomes: {contamination}"
            )
        if features["row_id"].isna().any() or not features["row_id"].is_unique:
            raise ValueError(
                "sensitivity feature row identities must be non-null and unique"
            )
        features["row_id"] = features["row_id"].map(str)
        years = pd.to_numeric(features["target_year"], errors="coerce")
        if years.isna().any() or not np.equal(years, np.floor(years)).all():
            raise ValueError("sensitivity feature target years must be integers")
        features["target_year"] = years.astype(int)
        expected = manifest.groupby("row_id", sort=False)["target_year"].nunique()
        if expected.gt(1).any():
            raise ValueError(
                "sensitivity split row identity changes target year across cases"
            )
        manifest_years = manifest.drop_duplicates("row_id").set_index("row_id")[
            "target_year"
        ]
        feature_years = features.set_index("row_id")["target_year"]
        if not set(manifest_years.index).issubset(feature_years.index):
            raise ValueError(
                "sensitivity features do not cover every split row identity"
            )
        if not manifest_years.astype(int).equals(
            feature_years.loc[manifest_years.index].astype(int)
        ):
            raise ValueError("sensitivity feature and split years disagree")
        if not isinstance(self.outcomes, OutcomeStore):
            raise TypeError("sensitivity dataset requires an OutcomeStore")
        if self.input_sha256 != _feature_projection_sha256(features):
            raise ValueError("sensitivity feature identity is not canonical")
        object.__setattr__(self, "manifest", manifest)
        object.__setattr__(self, "features", features.reset_index(drop=True))


@dataclass(frozen=True)
class FitRequest:
    candidate: ModelCandidate
    protocol: str
    case: str
    training_features: pd.DataFrame
    training_outcomes: pd.DataFrame
    evaluation_features: pd.DataFrame
    feature_columns: tuple[str, ...]
    config: Task1Config
    negative_control: bool = False
    frozen_iteration_count: int | None = None

    def __post_init__(self) -> None:
        validate_config(self.config)
        if not self.protocol or not self.case or not self.feature_columns:
            raise ValueError("fit request protocol/case/features must be non-empty")
        for label, frame in (
            ("training features", self.training_features),
            ("training outcomes", self.training_outcomes),
            ("evaluation features", self.evaluation_features),
        ):
            if not isinstance(frame, pd.DataFrame) or frame.empty:
                raise ValueError(f"{label} must be a non-empty DataFrame")
            if "row_id" not in frame or "target_year" not in frame:
                raise ValueError(f"{label} lacks row/year identity")
        if set(self.evaluation_features.columns) & _OUTCOME_COLUMNS:
            raise ValueError("evaluation features contain outcomes")
        if set(self.training_features.columns) & _OUTCOME_COLUMNS:
            raise ValueError("training features contain outcomes")
        if tuple(self.training_features["row_id"].astype(str)) != tuple(
            self.training_outcomes["row_id"].astype(str)
        ):
            raise ValueError("training feature/outcome row identities do not align")
        available = set(self.training_features) & set(self.evaluation_features)
        if not set(self.feature_columns).issubset(available):
            raise ValueError("fit request lacks registered predictors")


@dataclass(frozen=True)
class ModelOutput:
    row_ids: tuple[str, ...]
    predictions: tuple[float, ...]
    scales: tuple[float, ...] | None
    training_history: tuple[Mapping[str, object], ...]
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        if not self.row_ids or len(self.row_ids) != len(self.predictions):
            raise ValueError("model output row identities and predictions must align")
        values = np.asarray(self.predictions, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("model predictions must be finite one-dimensional values")
        if self.scales is not None:
            scale = np.asarray(self.scales, dtype=np.float64)
            if scale.shape != values.shape or not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("model scales must be finite, positive, and aligned")
        if not isinstance(self.training_history, tuple):
            raise ValueError("training history must be an immutable tuple")


@dataclass(frozen=True)
class ExperimentEngine:
    manifest: pd.DataFrame
    features: pd.DataFrame
    outcome_reader: Callable[[OutcomeRequest], pd.DataFrame]
    outcomes: OutcomeStore
    executor: Callable[[FitRequest], ModelOutput]
    candidates: tuple[ModelCandidate, ...]
    input_sha256: str
    split_sha256: str
    source_tree_sha256: str
    manifest_sha256: str = ""
    sensitivity_datasets: tuple[SensitivityDataset, ...] = ()
    source_flagged_lake_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        manifest = _required_manifest(self.manifest)
        if not isinstance(self.features, pd.DataFrame) or self.features.empty:
            raise ValueError("feature table must be a non-empty DataFrame")
        features = self.features.copy()
        missing = sorted({"row_id", "target_year", "GLO_ID", "BASIN"} - set(features))
        if missing:
            raise ValueError(f"feature table lacks identity columns: {missing}")
        contamination = sorted(set(features) & _OUTCOME_COLUMNS)
        if contamination:
            raise ValueError(f"feature table contains outcome columns: {contamination}")
        if features["row_id"].isna().any() or not features["row_id"].is_unique:
            raise ValueError("feature table row identities must be non-null and unique")
        features["row_id"] = features["row_id"].map(str)
        years = pd.to_numeric(features["target_year"], errors="coerce")
        if years.isna().any() or not np.equal(years, np.floor(years)).all():
            raise ValueError("feature target years must be finite integers")
        features["target_year"] = years.astype(int)
        grouped_years = manifest.groupby("row_id", sort=False)["target_year"].nunique()
        if grouped_years.gt(1).any():
            raise ValueError("split row identity changes target year across cases")
        expected = manifest.drop_duplicates("row_id").set_index("row_id")["target_year"]
        observed = features.set_index("row_id")["target_year"]
        if not set(expected.index).issubset(observed.index):
            raise ValueError("feature table does not cover every split row identity")
        if not expected.astype(int).equals(observed.loc[expected.index].astype(int)):
            raise ValueError("feature and split target-year identities disagree")
        if not callable(self.outcome_reader) or not callable(self.executor):
            raise TypeError("experiment engine reader and executor must be callable")
        if not isinstance(self.outcomes, OutcomeStore):
            raise TypeError("experiment engine requires an OutcomeStore")
        if self.outcome_reader != self.outcomes.read_development:
            raise ValueError(
                "experiment outcome reader must be the bound OutcomeStore reader"
            )
        if not isinstance(self.candidates, tuple) or not self.candidates:
            raise ValueError("experiment engine requires an immutable candidate tuple")
        if any(not isinstance(item, ModelCandidate) for item in self.candidates):
            raise TypeError("experiment candidates must be ModelCandidate values")
        ids = [item.candidate_id for item in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("experiment candidate identities must be unique")
        for name in ("input_sha256", "split_sha256", "source_tree_sha256"):
            if not _is_sha256(getattr(self, name)):
                raise ValueError(f"engine {name} must be a lowercase SHA-256")
        if self.manifest_sha256:
            if not _is_sha256(self.manifest_sha256):
                raise ValueError("engine manifest_sha256 must be a lowercase SHA-256")
        else:
            object.__setattr__(
                self, "manifest_sha256", _manifest_projection_sha256(manifest)
            )
        if not isinstance(self.sensitivity_datasets, tuple) or any(
            not isinstance(item, SensitivityDataset)
            for item in self.sensitivity_datasets
        ):
            raise TypeError(
                "engine sensitivity datasets must be an immutable dataset tuple"
            )
        names = [item.name for item in self.sensitivity_datasets]
        if len(names) != len(set(names)):
            raise ValueError("engine sensitivity dataset names must be unique")
        if not isinstance(self.source_flagged_lake_ids, tuple):
            raise TypeError("outlier lake identities must be an immutable tuple")
        if any(
            not isinstance(item, str)
            or not item
            or item != item.strip()
            for item in self.source_flagged_lake_ids
        ):
            raise ValueError("outlier lake identities must be canonical text")
        if len(self.source_flagged_lake_ids) != len(set(self.source_flagged_lake_ids)):
            raise ValueError("outlier lake identities must be unique")
        object.__setattr__(
            self,
            "source_flagged_lake_ids",
            tuple(sorted(self.source_flagged_lake_ids)),
        )
        object.__setattr__(self, "manifest", manifest)
        object.__setattr__(self, "features", features.reset_index(drop=True))
        _outlier_sensitivity_membership(self)


@dataclass(frozen=True)
class _OutlierSensitivityMembership:
    source_flagged_lake_ids: tuple[str, ...]
    excluded_lake_ids: tuple[str, ...]
    unmatched_source_flagged_lake_ids: tuple[str, ...]
    removed_row_count: int


def _outlier_sensitivity_membership(
    engine: ExperimentEngine,
) -> _OutlierSensitivityMembership:
    source_flagged = engine.source_flagged_lake_ids
    if not source_flagged:
        return _OutlierSensitivityMembership((), (), (), 0)
    all_lake = tuple(
        dataset
        for dataset in engine.sensitivity_datasets
        if dataset.name == "all_lake"
    )
    if len(all_lake) != 1:
        raise RuntimeError(
            "source-flagged outlier sensitivity requires one all-lake dataset"
        )
    all_lake_ids = set(all_lake[0].features["GLO_ID"].astype(str))
    missing_from_source = tuple(sorted(set(source_flagged) - all_lake_ids))
    if missing_from_source:
        raise RuntimeError(
            "source-flagged lake identities are absent from the all-lake source"
        )
    primary_ids = set(engine.features["GLO_ID"].astype(str))
    excluded = tuple(sorted(set(source_flagged) & primary_ids))
    if not excluded:
        raise RuntimeError(
            "outlier sensitivity has no source-flagged primary lake history"
        )
    unmatched = tuple(sorted(set(source_flagged) - set(excluded)))
    removed_row_count = int(
        engine.features["GLO_ID"].astype(str).isin(excluded).sum()
    )
    return _OutlierSensitivityMembership(
        source_flagged,
        excluded,
        unmatched,
        removed_row_count,
    )


def _outlier_sensitivity_summary(
    engine: ExperimentEngine,
) -> dict[str, object]:
    membership = _outlier_sensitivity_membership(engine)

    def digest(values: tuple[str, ...]) -> str | None:
        return _membership_sha256(values) if values else None

    return {
        "unit": "complete_lake_history",
        "source_flagged_lake_count": len(membership.source_flagged_lake_ids),
        "source_flagged_lake_ids_sha256": digest(
            membership.source_flagged_lake_ids
        ),
        "excluded_lake_count": len(membership.excluded_lake_ids),
        "excluded_lake_ids_sha256": digest(membership.excluded_lake_ids),
        "unmatched_source_flagged_count": len(
            membership.unmatched_source_flagged_lake_ids
        ),
        "unmatched_source_flagged_ids_sha256": digest(
            membership.unmatched_source_flagged_lake_ids
        ),
        "removed_row_count": membership.removed_row_count,
    }


def _engine_or_fail(engine: ExperimentEngine | None) -> ExperimentEngine:
    if not isinstance(engine, ExperimentEngine):
        raise RuntimeError("a validated ExperimentEngine is required")
    features = engine.features.copy(deep=True)
    if _feature_projection_sha256(features) != engine.input_sha256:
        raise RuntimeError("primary feature identity changed")
    manifest = _required_manifest(engine.manifest)
    if _manifest_projection_sha256(manifest) != engine.manifest_sha256:
        raise RuntimeError("primary manifest identity changed")
    outcomes = engine.outcomes.snapshot_for_run()
    return replace(
        engine,
        manifest=manifest,
        features=features,
        outcome_reader=outcomes.read_development,
        outcomes=outcomes,
    )


def _make_identity(
    kind: str,
    config: Task1Config,
    config_path: Path,
    engine: ExperimentEngine,
    *,
    upstream: tuple[tuple[str, str], ...] = (),
) -> ExperimentIdentity:
    validate_config(config)
    config_path = Path(config_path)
    if not config_path.is_file():
        raise RuntimeError(f"config file is missing: {config_path}")
    bound_upstream = dict(upstream)
    bound_upstream["development_outcomes"] = engine.outcomes.development_sha256
    bound_upstream["primary_manifest"] = engine.manifest_sha256
    if kind == "ablations":
        for dataset in engine.sensitivity_datasets:
            bound_upstream[
                f"sensitivity_features:{dataset.name}"
            ] = dataset.input_sha256
            bound_upstream[
                f"sensitivity_outcomes:{dataset.name}"
            ] = dataset.outcomes.development_sha256
            bound_upstream[
                f"sensitivity_manifest:{dataset.name}"
            ] = _manifest_projection_sha256(dataset.manifest)
        membership = _outlier_sensitivity_membership(engine)
        if membership.source_flagged_lake_ids:
            bound_upstream["outlier_source_flagged_lake_ids"] = _sha256_bytes(
                _canonical_json_bytes(list(membership.source_flagged_lake_ids))
            )
            bound_upstream["outlier_excluded_primary_lake_ids"] = _sha256_bytes(
                _canonical_json_bytes(list(membership.excluded_lake_ids))
            )
    return ExperimentIdentity(
        run_kind=kind,
        config_sha256=config_sha256(config),
        config_file_sha256=_sha256_file(config_path),
        source_tree_sha256=engine.source_tree_sha256,
        input_sha256=engine.input_sha256,
        split_sha256=engine.split_sha256,
        upstream_sha256=tuple(sorted(bound_upstream.items())),
    )


def _identity_from_mapping(value: object) -> ExperimentIdentity:
    if not isinstance(value, dict) or not isinstance(value.get("upstream_sha256"), dict):
        raise RuntimeError("run identity is missing or invalid")
    upstream = value["upstream_sha256"]
    try:
        return ExperimentIdentity(
            run_kind=value["run_kind"],
            config_sha256=value["config_sha256"],
            config_file_sha256=value["config_file_sha256"],
            source_tree_sha256=value["source_tree_sha256"],
            input_sha256=value["input_sha256"],
            split_sha256=value["split_sha256"],
            upstream_sha256=tuple(
                sorted((str(key), str(item)) for key, item in upstream.items())
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"run identity is invalid: {error}") from error


def _complete_run_manifest(
    path: Path, purpose: str
) -> tuple[dict[str, object], str, ExperimentIdentity]:
    directory = Path(path)
    try:
        manifest = _load_json_no_duplicates(directory / "manifest.json")
        identity = _identity_from_mapping(manifest.get("identity"))
        manifest_hash = _validate_run_directory(directory, identity)
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            f"{purpose} requires a complete development run: {error}"
        ) from error
    return manifest, manifest_hash, identity


def _assert_bound(
    identity: ExperimentIdentity,
    config: Task1Config,
    config_path: Path,
    engine: ExperimentEngine,
    kind: str,
) -> None:
    expected = _make_identity(
        kind, config, config_path, engine, upstream=identity.upstream_sha256
    )
    if identity != expected:
        raise RuntimeError("upstream run config/source/input/split identity mismatch")


def _membership_sha256(row_ids: Sequence[str]) -> str:
    return _sha256_bytes(_canonical_json_bytes(list(row_ids)))


def _features_for(
    engine: ExperimentEngine,
    row_ids: Sequence[str],
    candidate: ModelCandidate,
    *,
    lobo: bool = False,
    direct_coordinate_ablation: bool = False,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    spec = feature_spec(
        candidate.feature_group,
        lobo=lobo,
        direct_coordinate_ablation=(
            direct_coordinate_ablation
            or "coordinates-removed" in candidate.hyperparameter_id
        ),
    )
    missing = sorted(set(spec.columns) - set(engine.features))
    if missing:
        raise ValueError(f"feature table lacks registered predictors: {missing}")
    indexed = engine.features.set_index("row_id", drop=False)
    if not set(row_ids).issubset(indexed.index):
        raise ValueError("requested feature row identity is missing")
    metadata = tuple(
        name
        for name in ("row_id", "target_year", "GLO_ID", "BASIN")
        if name not in spec.columns
    )
    result = indexed.loc[list(row_ids), [*metadata, *spec.columns]].reset_index(drop=True)
    if tuple(result["row_id"].astype(str)) != tuple(row_ids):
        raise RuntimeError("feature row order changed")
    return result, spec.columns


def _read_outcomes(
    engine: ExperimentEngine,
    feature_rows: pd.DataFrame,
    columns: tuple[str, ...],
) -> pd.DataFrame:
    request = OutcomeRequest(
        row_ids=tuple(feature_rows["row_id"].astype(str)),
        target_years=tuple(int(value) for value in feature_rows["target_year"]),
        columns=columns,
    )
    result = engine.outcomes.read_development(request)
    if not isinstance(result, pd.DataFrame):
        raise TypeError("outcome reader must return a DataFrame")
    required = {"row_id", "target_year", *columns}
    if result.columns.duplicated().any() or set(result) != required or len(result) != len(request.row_ids):
        raise ValueError("outcome reader returned an invalid column/row contract")
    if tuple(result["row_id"].astype(str)) != request.row_ids:
        raise ValueError("outcome reader changed row identity or order")
    years = tuple(int(value) for value in pd.to_numeric(result["target_year"], errors="raise"))
    if years != request.target_years:
        raise ValueError("outcome reader changed target-year identity")
    numeric = result.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("outcome reader returned non-finite values")
    return result.copy()


def _selected_candidates(
    selection: object, engine: ExperimentEngine
) -> tuple[ModelCandidate, ...]:
    if not isinstance(selection, dict) or selection.get("selection_years") != list(SELECTION_YEARS):
        raise RuntimeError("development selection manifest is missing or mismatched")
    records = selection.get("selected")
    if not isinstance(records, list) or not records:
        raise RuntimeError("development selection contains no candidates")
    available = {item.candidate_id: item for item in engine.candidates}
    chosen: list[ModelCandidate] = []
    for record in records:
        if not isinstance(record, dict) or str(record.get("candidate_id", "")) not in available:
            raise RuntimeError("development selected candidate is unavailable")
        candidate = available[str(record["candidate_id"])]
        for name in ("task", "family", "feature_group", "kernel"):
            if str(record.get(name, "")) != str(getattr(candidate, name)):
                raise RuntimeError("development selected candidate identity mismatch")
        chosen.append(candidate)
    return tuple(chosen)


def _bind_fixed_iteration_counts(
    selection: object, metric_rows: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    if not isinstance(selection, dict) or not isinstance(
        selection.get("selected"), list
    ):
        raise RuntimeError("development selection cannot bind fixed iterations")
    fixed: dict[str, int] = {}
    for record in selection["selected"]:
        if not isinstance(record, dict) or record.get("family") != "xgboost":
            continue
        candidate_id = str(record.get("candidate_id", ""))
        by_year: dict[int, object] = {}
        for row in metric_rows:
            if str(row.get("candidate_id", "")) != candidate_id:
                continue
            year = int(row.get("target_year", -1))
            if year not in SELECTION_YEARS:
                continue
            if year in by_year:
                raise RuntimeError(
                    "XGBoost selection has duplicate fold iterations"
                )
            by_year[year] = row.get("best_iteration_plus_one")
        if tuple(sorted(by_year)) != SELECTION_YEARS:
            raise RuntimeError("XGBoost selection lacks exact fold iterations")
        fixed[candidate_id] = median_iteration_count(
            tuple(by_year[year] for year in SELECTION_YEARS)
        )
    bound = dict(selection)
    bound["fixed_iteration_counts"] = dict(sorted(fixed.items()))
    return bound


def _fixed_iteration_count(
    selection: object, candidate: ModelCandidate
) -> int | None:
    if candidate.family != "xgboost":
        return None
    if not isinstance(selection, dict):
        raise RuntimeError("XGBoost selection is missing fixed iterations")
    fixed = selection.get("fixed_iteration_counts")
    if not isinstance(fixed, dict) or candidate.candidate_id not in fixed:
        raise RuntimeError("XGBoost selection is missing fixed iterations")
    return median_iteration_count((fixed[candidate.candidate_id],))


def _score(
    candidate: ModelCandidate, actual: pd.Series, output: ModelOutput
) -> dict[str, float]:
    if candidate.task == "regression":
        return regression_metrics(actual, output.predictions)
    return classification_metrics(
        actual, output.predictions, development_threshold=0.5
    )


def _history_rows(
    candidate: ModelCandidate,
    output: ModelOutput,
    *,
    protocol: str,
    case: str,
    target_year: int,
) -> list[dict[str, object]]:
    records = list(output.training_history) or [{"status": "complete"}]
    return [
        {
            "candidate_id": candidate.candidate_id,
            "family": candidate.family,
            "task": candidate.task,
            "feature_group": candidate.feature_group,
            "kernel": candidate.kernel,
            "protocol": protocol,
            "case": case,
            "target_year": target_year,
            "record_index": index,
            **dict(record),
        }
        for index, record in enumerate(records)
    ]


def run_development(
    config: Task1Config,
    *,
    engine: ExperimentEngine | None = None,
    workspace: Path = Path("."),
    config_path: Path = Path("configs/task1.yaml"),
    failure_injector: Callable[[str], None] | None = None,
) -> RunResult:
    engine = _engine_or_fail(engine)
    identity = _make_identity("development", config, config_path, engine)
    destination = (
        Path(workspace) / "artifacts" / "task1" / "development" / identity.sha256
    )

    def produce() -> RunPayload:
        predictions: list[dict[str, object]] = []
        metrics: list[dict[str, object]] = []
        history: list[dict[str, object]] = []
        for fold in development_fold_plan(engine.manifest):
            for candidate in _selection_candidates(engine):
                train_x, feature_columns = _features_for(
                    engine, fold.train_row_ids, candidate
                )
                eval_x, _ = _features_for(
                    engine, fold.validation_row_ids, candidate
                )
                outcome = (
                    "log_ratio" if candidate.task == "regression" else "expansion"
                )
                train_y = _read_outcomes(engine, train_x, (outcome,))
                output = engine.executor(
                    FitRequest(
                        candidate,
                        "rolling_origin",
                        f"target_{fold.validation_year}",
                        train_x,
                        train_y,
                        eval_x,
                        feature_columns,
                        config,
                    )
                )
                if not isinstance(output, ModelOutput):
                    raise TypeError("model executor must return ModelOutput")
                if output.row_ids != tuple(eval_x["row_id"].astype(str)):
                    raise ValueError("model output row identities do not align")
                eval_y = _read_outcomes(engine, eval_x, (outcome,))
                scores = _score(candidate, eval_y[outcome], output)
                selection_scores = {
                    f"macro_{name}": value for name, value in scores.items()
                }
                metrics.append(
                    {
                        "candidate_id": candidate.candidate_id,
                        "family": candidate.family,
                        "task": candidate.task,
                        "feature_group": candidate.feature_group,
                        "kernel": candidate.kernel,
                        "target_year": fold.validation_year,
                        "best_iteration_plus_one": output.metadata.get(
                            "best_iteration_plus_one"
                        ),
                        **scores,
                        **selection_scores,
                    }
                )
                history.extend(
                    _history_rows(
                        candidate,
                        output,
                        protocol="rolling_origin",
                        case=f"target_{fold.validation_year}",
                        target_year=fold.validation_year,
                    )
                )
                for index, row_id in enumerate(output.row_ids):
                    predictions.append(
                        {
                            "row_id": row_id,
                            "target_year": fold.validation_year,
                            "protocol": "rolling_origin",
                            "case": f"target_{fold.validation_year}",
                            "candidate_id": candidate.candidate_id,
                            "family": candidate.family,
                            "task": candidate.task,
                            "feature_group": candidate.feature_group,
                            "kernel": candidate.kernel,
                            "prediction": output.predictions[index],
                            "scale": None if output.scales is None else output.scales[index],
                            "actual": float(eval_y.iloc[index][outcome]),
                        }
                    )
        selection = select_development_candidates(
            pd.DataFrame(metrics),
            regression_metrics=config.experiments.regression_selection_metrics,
            classification_metrics=config.experiments.classification_selection_metrics,
            feature_group_order=config.experiments.feature_group_order,
            primary_kernel=config.experiments.primary_gp_kernel,
            tie_tolerance=config.experiments.selection_tie_tolerance,
        )
        selection = _bind_fixed_iteration_counts(selection, metrics)
        return RunPayload(
            pd.DataFrame(predictions),
            {"fold_metrics": metrics},
            pd.DataFrame(history),
            {
                "identity": identity.as_dict(),
                "purpose": "development selection only; outcomes through 2022",
                "selection": selection,
                "selection_years": list(SELECTION_YEARS),
                "outcome_horizon": max(SELECTION_YEARS),
            },
        )

    return publish_run(
        destination, identity, produce, failure_injector=failure_injector
    )


def fit_development_calibration(
    run_dir: Path,
    *,
    config: Task1Config,
    engine: ExperimentEngine | None = None,
    workspace: Path = Path("."),
    config_path: Path = Path("configs/task1.yaml"),
    failure_injector: Callable[[str], None] | None = None,
) -> RunResult:
    engine = _engine_or_fail(engine)
    development, development_hash, development_identity = _complete_run_manifest(
        run_dir, "calibration"
    )
    if development_identity.run_kind != "development":
        raise RuntimeError("calibration requires a complete development run")
    _assert_bound(development_identity, config, config_path, engine, "development")
    selection = development.get("selection")
    selected = _selected_candidates(selection, engine)
    identity = _make_identity(
        "calibration",
        config,
        config_path,
        engine,
        upstream=(("development_manifest", development_hash),),
    )
    destination = (
        Path(workspace) / "artifacts" / "task1" / "calibration" / identity.sha256
    )

    def produce() -> RunPayload:
        train_ids, calibration_ids = calibration_partition(engine.manifest)
        outputs: dict[
            str, tuple[ModelCandidate, ModelOutput, pd.DataFrame]
        ] = {}
        history: list[dict[str, object]] = []
        for candidate in selected:
            train_x, feature_columns = _features_for(engine, train_ids, candidate)
            calibration_x, _ = _features_for(engine, calibration_ids, candidate)
            outcome = (
                "log_ratio" if candidate.task == "regression" else "expansion"
            )
            train_y = _read_outcomes(engine, train_x, (outcome,))
            output = engine.executor(
                FitRequest(
                    candidate,
                    "rolling_origin",
                    "target_2023",
                    train_x,
                    train_y,
                    calibration_x,
                    feature_columns,
                    config,
                    frozen_iteration_count=_fixed_iteration_count(
                        selection, candidate
                    ),
                )
            )
            if (
                not isinstance(output, ModelOutput)
                or output.row_ids != tuple(calibration_ids)
            ):
                raise ValueError("calibration model output row identities do not align")
            outputs[candidate.candidate_id] = (
                candidate,
                output,
                calibration_x,
            )
            history.extend(
                _history_rows(
                    candidate,
                    output,
                    protocol="rolling_origin",
                    case="target_2023",
                    target_year=CALIBRATION_YEAR,
                )
            )

        identity_rows = next(iter(outputs.values()))[2].loc[
            :, ["row_id", "target_year"]
        ]
        requested_columns = tuple(
            name
            for name, task in (
                ("log_ratio", "regression"),
                ("expansion", "classification"),
            )
            if any(item[0].task == task for item in outputs.values())
        )
        actuals = _read_outcomes(engine, identity_rows, requested_columns)
        model_parameters: dict[str, object] = {}
        metric_rows: list[dict[str, object]] = []
        prediction_rows: list[dict[str, object]] = []
        for candidate, output, _ in outputs.values():
            outcome = (
                "log_ratio" if candidate.task == "regression" else "expansion"
            )
            actual = actuals[outcome]
            metric_rows.append(
                {
                    "candidate_id": candidate.candidate_id,
                    **_score(candidate, actual, output),
                }
            )
            if candidate.task == "regression":
                if output.scales is None:
                    raise ValueError(
                        "selected regression output lacks uncertainty scale"
                    )
                fitted = fit_interval_scale(
                    actual,
                    output.predictions,
                    output.scales,
                    target_years=actuals["target_year"],
                    row_ids=actuals["row_id"],
                    expected_target_year=CALIBRATION_YEAR,
                )
                parameters = {
                    "task": "regression",
                    "scale_factor": fitted.scale_factor,
                    "standardised_residual_quantile": (
                        fitted.standardised_residual_quantile
                    ),
                    "nominal_normal_quantile": fitted.nominal_normal_quantile,
                    "alpha": fitted.alpha,
                }
            else:
                sigmoid = fit_sigmoid_calibrator(
                    actual,
                    output.predictions,
                    target_years=actuals["target_year"],
                    row_ids=actuals["row_id"],
                    expected_target_year=CALIBRATION_YEAR,
                )
                calibrated = sigmoid.predict(output.predictions)
                threshold = select_f1_threshold(
                    actual,
                    calibrated,
                    target_years=actuals["target_year"],
                    row_ids=actuals["row_id"],
                    expected_target_year=CALIBRATION_YEAR,
                )
                parameters = {
                    "task": "classification",
                    "coefficient": sigmoid.coefficient,
                    "intercept": sigmoid.intercept,
                    "clip_epsilon": sigmoid.clip_epsilon,
                    "threshold": threshold.threshold,
                    "threshold_f1": threshold.f1,
                }
            model_parameters[candidate.candidate_id] = parameters
            for index, row_id in enumerate(output.row_ids):
                prediction_rows.append(
                    {
                        "row_id": row_id,
                        "target_year": CALIBRATION_YEAR,
                        "candidate_id": candidate.candidate_id,
                        "task": candidate.task,
                        "prediction": output.predictions[index],
                        "scale": (
                            None
                            if output.scales is None
                            else output.scales[index]
                        ),
                        "actual": float(actual.iloc[index]),
                    }
                )
        return RunPayload(
            pd.DataFrame(prediction_rows),
            {"calibration_metrics": metric_rows},
            pd.DataFrame(history),
            {
                "identity": identity.as_dict(),
                "purpose": "frozen exact-2023 calibration after selection",
                "development_manifest_sha256": development_hash,
                "selection": development["selection"],
                "calibration": {
                    "target_year": CALIBRATION_YEAR,
                    "row_ids_sha256": _membership_sha256(calibration_ids),
                    "row_count": len(calibration_ids),
                    "models": model_parameters,
                },
            },
        )

    return publish_run(
        destination, identity, produce, failure_injector=failure_injector
    )


def _final_partition(
    manifest: pd.DataFrame,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    frame = _required_manifest(manifest)
    rows = frame.loc[
        frame["protocol"].eq("final_temporal")
        & frame["case"].eq("target_2024")
    ]
    train = rows.loc[rows["role"].eq("fit")]
    held = rows.loc[rows["role"].eq("held_out")]
    unexpected = rows.loc[~rows["role"].isin(["fit", "held_out"])]
    if train.empty or held.empty or not unexpected.empty:
        raise RuntimeError("final split membership is missing or invalid")
    if train["target_year"].ge(FINAL_YEAR).any():
        raise RuntimeError("final training membership reaches the sealed year")
    if not held["target_year"].eq(FINAL_YEAR).all():
        raise RuntimeError("final held membership must be exact 2024")
    train_ids = tuple(train.sort_values("row_id")["row_id"])
    held_ids = tuple(held.sort_values("row_id")["row_id"])
    if set(train_ids) & set(held_ids):
        raise RuntimeError("final train and held identities overlap")
    return train_ids, held_ids


def _authorization_record(
    config: Task1Config,
    config_path: Path,
    engine: ExperimentEngine,
    calibration: dict[str, object],
    calibration_hash: str,
    calibration_identity: ExperimentIdentity,
    approval_scope: str,
) -> dict[str, object]:
    if not isinstance(approval_scope, str) or not approval_scope.strip():
        raise ValueError("final authorization approval_scope must be non-blank")
    if calibration_identity.run_kind != "calibration":
        raise RuntimeError("final authorization requires a calibration run")
    _assert_bound(
        calibration_identity, config, config_path, engine, "calibration"
    )
    _selected_candidates(calibration.get("selection"), engine)
    details = calibration.get("calibration")
    if not isinstance(details, dict) or details.get("target_year") != CALIBRATION_YEAR:
        raise RuntimeError("final authorization calibration manifest is mismatched")
    _, calibration_ids = calibration_partition(engine.manifest)
    if details.get("row_ids_sha256") != _membership_sha256(calibration_ids):
        raise RuntimeError("final authorization calibration membership changed")
    _, final_ids = _final_partition(engine.manifest)
    development_hash = calibration.get("development_manifest_sha256")
    upstream = dict(calibration_identity.upstream_sha256)
    if (
        not _is_sha256(development_hash)
        or upstream.get("development_manifest") != development_hash
    ):
        raise RuntimeError("final authorization development identity is mismatched")
    semantic, file_hash = _make_identity(
        "authorization-probe", config, config_path, engine
    ).config_sha256, _sha256_file(Path(config_path))
    return {
        "schema_version": "task1-final-one-open-authorization-v2",
        "approval_scope": approval_scope.strip(),
        "target_year": FINAL_YEAR,
        "one_open": True,
        "config_sha256": semantic,
        "config_file_sha256": file_hash,
        "source_tree_sha256": engine.source_tree_sha256,
        "input_sha256": engine.input_sha256,
        "split_sha256": engine.split_sha256,
        "primary_manifest_sha256": engine.manifest_sha256,
        "development_outcome_sha256": engine.outcomes.development_sha256,
        "sealed_outcome_source_sha256": engine.outcomes.expected_source_sha256,
        "development_manifest_sha256": development_hash,
        "calibration_manifest_sha256": calibration_hash,
        "calibration_row_ids_sha256": details["row_ids_sha256"],
        "final_row_ids_sha256": _membership_sha256(final_ids),
        "selection_sha256": _sha256_bytes(
            _canonical_json_bytes(calibration["selection"])
        ),
    }


def build_final_authorization(
    config: Task1Config,
    development_dir: Path,
    calibration_dir: Path,
    engine: ExperimentEngine,
    *,
    config_path: Path = Path("configs/task1.yaml"),
    approval_scope: str,
) -> dict[str, object]:
    engine = _engine_or_fail(engine)
    development, development_hash, development_identity = _complete_run_manifest(
        development_dir, "final authorization"
    )
    calibration, calibration_hash, calibration_identity = _complete_run_manifest(
        calibration_dir, "final authorization"
    )
    if development_identity.run_kind != "development":
        raise RuntimeError("final authorization development run kind is invalid")
    _assert_bound(
        development_identity, config, config_path, engine, "development"
    )
    if (
        calibration.get("development_manifest_sha256") != development_hash
        or dict(calibration_identity.upstream_sha256).get(
            "development_manifest"
        )
        != development_hash
    ):
        raise RuntimeError("final authorization upstream development mismatch")
    return _authorization_record(
        config,
        config_path,
        engine,
        calibration,
        calibration_hash,
        calibration_identity,
        approval_scope,
    )


def _load_final_authorization(
    path: Path | None,
    config: Task1Config,
    config_path: Path,
    engine: ExperimentEngine,
    calibration: dict[str, object],
    calibration_hash: str,
    calibration_identity: ExperimentIdentity,
) -> tuple[dict[str, object], str]:
    if path is None or not Path(path).is_file():
        raise RuntimeError("explicit final one-open authorization is required")
    try:
        supplied = _load_json_no_duplicates(Path(path))
    except RuntimeError as error:
        raise RuntimeError(f"final authorization is unreadable: {error}") from error
    scope = supplied.get("approval_scope")
    expected = _authorization_record(
        config,
        config_path,
        engine,
        calibration,
        calibration_hash,
        calibration_identity,
        scope if isinstance(scope, str) else "",
    )
    if not json_values_equal(supplied, expected):
        raise RuntimeError("final authorization identity or scope mismatch")
    return supplied, _sha256_file(Path(path))


def _calibrated_probability(
    raw: Sequence[float], parameters: Mapping[str, object]
) -> np.ndarray:
    epsilon = float(parameters["clip_epsilon"])
    values = np.clip(np.asarray(raw, dtype=np.float64), epsilon, 1.0 - epsilon)
    logit = np.log(values) - np.log1p(-values)
    linear = float(parameters["coefficient"]) * logit + float(
        parameters["intercept"]
    )
    return 1.0 / (1.0 + np.exp(-linear))


def run_final_2024(
    config: Task1Config,
    calibration_dir: Path,
    *,
    engine: ExperimentEngine | None = None,
    workspace: Path = Path("."),
    config_path: Path = Path("configs/task1.yaml"),
    authorization_path: Path | None = None,
    failure_injector: Callable[[str], None] | None = None,
) -> RunResult:
    engine = _engine_or_fail(engine)
    with _final_lifecycle_lock(workspace):
        return _run_final_2024_locked(
            config,
            calibration_dir,
            engine=engine,
            workspace=workspace,
            config_path=config_path,
            authorization_path=authorization_path,
            failure_injector=failure_injector,
        )


def _run_final_2024_locked(
    config: Task1Config,
    calibration_dir: Path,
    *,
    engine: ExperimentEngine | None = None,
    workspace: Path = Path("."),
    config_path: Path = Path("configs/task1.yaml"),
    authorization_path: Path | None = None,
    failure_injector: Callable[[str], None] | None = None,
) -> RunResult:
    engine = _engine_or_fail(engine)
    if source_tree_sha256(Path(workspace)) != engine.source_tree_sha256:
        raise RuntimeError(
            "current authored source tree differs from final engine identity"
        )
    calibration, calibration_hash, calibration_identity = _complete_run_manifest(
        calibration_dir, "final evaluation"
    )
    authorization, authorization_hash = _load_final_authorization(
        authorization_path,
        config,
        config_path,
        engine,
        calibration,
        calibration_hash,
        calibration_identity,
    )
    selection = calibration.get("selection")
    selected = _selected_candidates(selection, engine)
    details = calibration.get("calibration")
    if not isinstance(details, dict) or not isinstance(details.get("models"), dict):
        raise RuntimeError("final calibration parameters are missing")
    models = details["models"]
    train_ids, final_ids = _final_partition(engine.manifest)
    identity = _make_identity(
        "final_2024",
        config,
        config_path,
        engine,
        upstream=(
            ("authorization", authorization_hash),
            ("calibration_manifest", calibration_hash),
        ),
    )
    root = Path(workspace) / "artifacts" / "task1"
    destination = root / "final_2024"
    attempt_marker = root / "final_2024_outcome_open_attempt.json"
    claim_path = root / "final_2024_outcome_open_claim.json"

    def produce() -> RunPayload:
        if attempt_marker.exists() or claim_path.exists():
            raise RuntimeError(
                "ambiguous prior outcome-open attempt; refusing a second attempt"
            )
        outputs: dict[
            str, tuple[ModelCandidate, ModelOutput, pd.DataFrame]
        ] = {}
        history: list[dict[str, object]] = []
        for candidate in selected:
            if candidate.candidate_id not in models:
                raise RuntimeError("selected candidate lacks frozen calibration")
            train_x, feature_columns = _features_for(engine, train_ids, candidate)
            final_x, _ = _features_for(engine, final_ids, candidate)
            outcome = (
                "log_ratio" if candidate.task == "regression" else "expansion"
            )
            train_y = _read_outcomes(engine, train_x, (outcome,))
            output = engine.executor(
                FitRequest(
                    candidate,
                    "final_temporal",
                    "target_2024",
                    train_x,
                    train_y,
                    final_x,
                    feature_columns,
                    config,
                    frozen_iteration_count=_fixed_iteration_count(
                        selection, candidate
                    ),
                )
            )
            if not isinstance(output, ModelOutput) or output.row_ids != tuple(final_ids):
                raise ValueError("final model output row identities do not align")
            outputs[candidate.candidate_id] = (candidate, output, final_x)
            history.extend(
                _history_rows(
                    candidate,
                    output,
                    protocol="final_temporal",
                    case="target_2024",
                    target_year=FINAL_YEAR,
                )
            )

        marker = {
            "schema_version": "task1-final-outcome-attempt-v2",
            "state": "outcome_open_attempted",
            "identity_sha256": identity.sha256,
            "authorization_sha256": authorization_hash,
            "calibration_manifest_sha256": calibration_hash,
            "selection_sha256": authorization["selection_sha256"],
            "final_row_ids_sha256": _membership_sha256(final_ids),
            "sealed_outcome_source_sha256": (
                engine.outcomes.expected_source_sha256
            ),
        }
        marker_bytes = _canonical_json_bytes(marker)
        _atomic_write_bytes(attempt_marker, marker_bytes)
        marker_hash = _sha256_bytes(marker_bytes)
        if failure_injector is not None:
            failure_injector("after_final_attempt_marker")
        claim_nonce = os.urandom(32)
        claim = {
            "schema_version": "task1-final-outcome-claim-v1",
            "state": "outcome_open_claimed",
            "attempt_marker_sha256": marker_hash,
            "identity_sha256": identity.sha256,
            "authorization_sha256": authorization_hash,
            "calibration_manifest_sha256": calibration_hash,
            "selection_sha256": authorization["selection_sha256"],
            "final_row_ids_sha256": _membership_sha256(final_ids),
            "sealed_outcome_source_sha256": (
                engine.outcomes.expected_source_sha256
            ),
            "claim_nonce_sha256": _sha256_bytes(claim_nonce),
        }
        claim_bytes = _canonical_json_bytes(claim)
        claim_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        claim_flags |= getattr(os, "O_BINARY", 0)
        try:
            claim_descriptor = os.open(claim_path, claim_flags, 0o600)
        except FileExistsError as error:
            raise RuntimeError(
                "ambiguous durable final outcome claim; refusing another open"
            ) from error
        with os.fdopen(claim_descriptor, "wb") as claim_stream:
            claim_stream.write(claim_bytes)
            claim_stream.flush()
            os.fsync(claim_stream.fileno())
        claim_hash = _sha256_bytes(claim_bytes)
        if failure_injector is not None:
            failure_injector("after_final_outcome_claim")
        requested_columns = tuple(
            name
            for name, task in (
                ("log_ratio", "regression"),
                ("expansion", "classification"),
            )
            if any(item[0].task == task for item in outputs.values())
        )
        final_context = FinalOutcomeOpenContext(
            authorization_path=Path(authorization_path),
            calibration_dir=Path(calibration_dir),
            attempt_marker_path=attempt_marker,
            identity=identity,
            row_ids=tuple(final_ids),
            columns=requested_columns,
        )
        claim_available = True

        def open_claimed_final() -> FinalOutcomeSnapshot:
            nonlocal claim_available
            if not claim_available:
                raise RuntimeError("runner-owned final outcome accessor was consumed")
            claim_available = False
            return engine.outcomes._open_claimed_final(
                final_context, claim_path, claim_nonce
            )

        final_snapshot = open_claimed_final()
        if failure_injector is not None:
            failure_injector("after_final_outcome_open")
        actuals = final_snapshot.as_frame()

        prediction_rows: list[dict[str, object]] = []
        metric_rows: list[dict[str, object]] = []
        for candidate, output, _ in outputs.values():
            parameters = models[candidate.candidate_id]
            if not isinstance(parameters, dict) or parameters.get("task") != candidate.task:
                raise RuntimeError("frozen calibration parameter identity mismatch")
            outcome = (
                "log_ratio" if candidate.task == "regression" else "expansion"
            )
            actual = actuals[outcome]
            if candidate.task == "regression":
                if output.scales is None:
                    raise ValueError("final regression output lacks uncertainty scale")
                radius = (
                    float(parameters["standardised_residual_quantile"])
                    * np.asarray(output.scales, dtype=np.float64)
                )
                lower = np.asarray(output.predictions) - radius
                upper = np.asarray(output.predictions) + radius
                scores = regression_metrics(
                    actual,
                    output.predictions,
                    lower_log_ratio=lower,
                    upper_log_ratio=upper,
                    alpha=float(parameters["alpha"]),
                )
                calibrated = np.asarray(output.predictions, dtype=np.float64)
                auxiliary = list(zip(lower, upper, strict=True))
            else:
                calibrated = _calibrated_probability(
                    output.predictions, parameters
                )
                scores = classification_metrics(
                    actual,
                    calibrated,
                    development_threshold=float(parameters["threshold"]),
                )
                auxiliary = [(None, None)] * len(calibrated)
            metric_rows.append(
                {"candidate_id": candidate.candidate_id, **scores}
            )
            for index, row_id in enumerate(output.row_ids):
                prediction_rows.append(
                    {
                        "row_id": row_id,
                        "target_year": FINAL_YEAR,
                        "candidate_id": candidate.candidate_id,
                        "task": candidate.task,
                        "raw_prediction": output.predictions[index],
                        "prediction": float(calibrated[index]),
                        "lower": auxiliary[index][0],
                        "upper": auxiliary[index][1],
                        "actual": float(actual.iloc[index]),
                    }
                )
        return RunPayload(
            pd.DataFrame(prediction_rows),
            {"final_metrics": metric_rows},
            pd.DataFrame(history),
            {
                "identity": identity.as_dict(),
                "purpose": "single sealed 2024 evaluation",
                "authorization": authorization,
                "authorization_sha256": authorization_hash,
                "attempt_marker_sha256": marker_hash,
                "outcome_claim_sha256": claim_hash,
                "calibration_manifest_sha256": calibration_hash,
                "selection": calibration["selection"],
                "final_outcome_snapshot_sha256": final_snapshot.sha256,
                "sealed_outcome_source_sha256": (
                    final_snapshot.source_sha256
                ),
            },
        )

    return _publish_run_locked(
        destination, identity, produce, failure_injector=failure_injector
    )


def run_geographic_cases(
    config: Task1Config,
    *,
    engine: ExperimentEngine | None = None,
    workspace: Path = Path("."),
    config_path: Path = Path("configs/task1.yaml"),
    failure_injector: Callable[[str], None] | None = None,
) -> RunResult:
    engine = _engine_or_fail(engine)
    identity = _make_identity("geographic", config, config_path, engine)
    destination = (
        Path(workspace) / "artifacts" / "task1" / "geographic" / identity.sha256
    )
    cases = tuple(
        (str(protocol), str(case))
        for protocol in ("unseen_lake", "leave_one_basin_out")
        for case in sorted(
            engine.manifest.loc[
                engine.manifest["protocol"].eq(protocol), "case"
            ].unique()
        )
    )
    if not cases:
        raise RuntimeError("no geographic development cases are present")

    def row_ids_for(
        allowed: Sequence[str], *, before: int | None = None, exact: int | None = None
    ) -> tuple[str, ...]:
        rows = engine.features.loc[engine.features["row_id"].isin(allowed)]
        if before is not None:
            rows = rows.loc[rows["target_year"].lt(before)]
        if exact is not None:
            rows = rows.loc[rows["target_year"].eq(exact)]
        result = tuple(sorted(rows["row_id"].astype(str)))
        if not result:
            raise RuntimeError("geographic chronological boundary is empty")
        return result

    def execute(
        candidate: ModelCandidate,
        plan: GeographicCase,
        train_ids: tuple[str, ...],
        evaluation_ids: tuple[str, ...],
        stage: str,
        frozen_iteration_count: int | None = None,
    ) -> tuple[ModelOutput, pd.DataFrame, pd.DataFrame]:
        lobo = plan.protocol == "leave_one_basin_out"
        train_x, columns = _features_for(
            engine, train_ids, candidate, lobo=lobo
        )
        evaluation_x, _ = _features_for(
            engine, evaluation_ids, candidate, lobo=lobo
        )
        outcome = "log_ratio" if candidate.task == "regression" else "expansion"
        train_y = _read_outcomes(engine, train_x, (outcome,))
        output = engine.executor(
            FitRequest(
                candidate,
                plan.protocol,
                plan.case,
                train_x,
                train_y,
                evaluation_x,
                columns,
                config,
                frozen_iteration_count=frozen_iteration_count,
            )
        )
        if not isinstance(output, ModelOutput) or output.row_ids != evaluation_ids:
            raise ValueError(
                f"geographic {stage} output row identities do not align"
            )
        evaluation_y = _read_outcomes(engine, evaluation_x, (outcome,))
        return output, evaluation_y, evaluation_x

    def produce() -> RunPayload:
        predictions: list[dict[str, object]] = []
        all_metrics: list[dict[str, object]] = []
        history: list[dict[str, object]] = []
        case_selections: dict[str, object] = {}
        case_calibrations: dict[str, object] = {}
        case_names: list[str] = []
        for protocol, case in cases:
            plan = geographic_case_plan(engine.manifest, protocol, case)
            case_name = f"{protocol}:{case}"
            case_names.append(case_name)
            selection_metrics: list[dict[str, object]] = []
            for year in SELECTION_YEARS:
                train_ids = row_ids_for(plan.training_row_ids, before=year)
                validation_ids = row_ids_for(
                    plan.training_row_ids, exact=year
                )
                for candidate in _selection_candidates(engine):
                    output, validation_y, _ = execute(
                        candidate, plan, train_ids, validation_ids, "selection"
                    )
                    outcome = (
                        "log_ratio"
                        if candidate.task == "regression"
                        else "expansion"
                    )
                    scores = _score(candidate, validation_y[outcome], output)
                    record = {
                        "candidate_id": candidate.candidate_id,
                        "family": candidate.family,
                        "task": candidate.task,
                        "feature_group": candidate.feature_group,
                        "kernel": candidate.kernel,
                        "target_year": year,
                        "best_iteration_plus_one": output.metadata.get(
                            "best_iteration_plus_one"
                        ),
                        **scores,
                        **{
                            f"macro_{name}": value
                            for name, value in scores.items()
                        },
                    }
                    selection_metrics.append(record)
                    all_metrics.append(
                        {
                            "protocol": protocol,
                            "case": case,
                            "stage": "selection",
                            **record,
                        }
                    )
                    history.extend(
                        _history_rows(
                            candidate,
                            output,
                            protocol=protocol,
                            case=case,
                            target_year=year,
                        )
                    )
            selection = select_development_candidates(
                pd.DataFrame(selection_metrics),
                regression_metrics=(
                    config.experiments.regression_selection_metrics
                ),
                classification_metrics=(
                    config.experiments.classification_selection_metrics
                ),
                feature_group_order=config.experiments.feature_group_order,
                primary_kernel=config.experiments.primary_gp_kernel,
                tie_tolerance=config.experiments.selection_tie_tolerance,
            )
            selection = _bind_fixed_iteration_counts(
                selection, selection_metrics
            )
            case_selections[case_name] = selection
            selected = _selected_candidates(selection, engine)

            calibration_models: dict[str, object] = {}
            calibration_ids = row_ids_for(
                plan.training_row_ids, exact=CALIBRATION_YEAR
            )
            calibration_train_ids = row_ids_for(
                plan.training_row_ids, before=CALIBRATION_YEAR
            )
            for candidate in selected:
                output, calibration_y, _ = execute(
                    candidate,
                    plan,
                    calibration_train_ids,
                    calibration_ids,
                    "calibration",
                    _fixed_iteration_count(selection, candidate),
                )
                outcome = (
                    "log_ratio"
                    if candidate.task == "regression"
                    else "expansion"
                )
                if candidate.task == "regression":
                    if output.scales is None:
                        raise ValueError(
                            "geographic regression calibration lacks scales"
                        )
                    fitted = fit_interval_scale(
                        calibration_y[outcome],
                        output.predictions,
                        output.scales,
                        target_years=calibration_y["target_year"],
                        row_ids=calibration_y["row_id"],
                        expected_target_year=CALIBRATION_YEAR,
                    )
                    parameters: dict[str, object] = {
                        "task": "regression",
                        "scale_factor": fitted.scale_factor,
                        "standardised_residual_quantile": (
                            fitted.standardised_residual_quantile
                        ),
                        "alpha": fitted.alpha,
                    }
                else:
                    fitted_classifier = fit_sigmoid_calibrator(
                        calibration_y[outcome],
                        output.predictions,
                        target_years=calibration_y["target_year"],
                        row_ids=calibration_y["row_id"],
                        expected_target_year=CALIBRATION_YEAR,
                    )
                    calibrated = fitted_classifier.predict(
                        output.predictions
                    )
                    threshold = select_f1_threshold(
                        calibration_y[outcome],
                        calibrated,
                        target_years=calibration_y["target_year"],
                        row_ids=calibration_y["row_id"],
                        expected_target_year=CALIBRATION_YEAR,
                    )
                    parameters = {
                        "task": "classification",
                        "coefficient": fitted_classifier.coefficient,
                        "intercept": fitted_classifier.intercept,
                        "clip_epsilon": fitted_classifier.clip_epsilon,
                        "threshold": threshold.threshold,
                    }
                calibration_models[candidate.candidate_id] = parameters
                history.extend(
                    _history_rows(
                        candidate,
                        output,
                        protocol=protocol,
                        case=case,
                        target_year=CALIBRATION_YEAR,
                    )
                )
            case_calibrations[case_name] = {
                "target_year": CALIBRATION_YEAR,
                "row_ids_sha256": _membership_sha256(calibration_ids),
                "models": calibration_models,
            }

            for candidate in selected:
                output, held_y, _ = execute(
                    candidate,
                    plan,
                    tuple(sorted(plan.training_row_ids)),
                    tuple(sorted(plan.held_row_ids)),
                    "held evaluation",
                    _fixed_iteration_count(selection, candidate),
                )
                outcome = (
                    "log_ratio"
                    if candidate.task == "regression"
                    else "expansion"
                )
                parameters = calibration_models[candidate.candidate_id]
                if candidate.task == "classification":
                    evaluated = _calibrated_probability(
                        output.predictions, parameters
                    )
                    scores = classification_metrics(
                        held_y[outcome],
                        evaluated,
                        development_threshold=float(parameters["threshold"]),
                    )
                else:
                    evaluated = np.asarray(
                        output.predictions, dtype=np.float64
                    )
                    scores = regression_metrics(held_y[outcome], evaluated)
                all_metrics.append(
                    {
                        "protocol": protocol,
                        "case": case,
                        "stage": "held_out",
                        "candidate_id": candidate.candidate_id,
                        **scores,
                    }
                )
                history.extend(
                    _history_rows(
                        candidate,
                        output,
                        protocol=protocol,
                        case=case,
                        target_year=CALIBRATION_YEAR,
                    )
                )
                for index, row_id in enumerate(output.row_ids):
                    predictions.append(
                        {
                            "row_id": row_id,
                            "target_year": int(held_y.iloc[index]["target_year"]),
                            "protocol": protocol,
                            "case": case,
                            "candidate_id": candidate.candidate_id,
                            "task": candidate.task,
                            "prediction": float(evaluated[index]),
                            "actual": float(held_y.iloc[index][outcome]),
                        }
                    )
        return RunPayload(
            pd.DataFrame(predictions),
            {"geographic_metrics": all_metrics},
            pd.DataFrame(history),
            {
                "identity": identity.as_dict(),
                "purpose": "development-only geographic isolation matrix",
                "geographic_cases": sorted(case_names),
                "selection": case_selections,
                "calibration": case_calibrations,
                "final_year_excluded": FINAL_YEAR,
            },
        )

    return publish_run(
        destination, identity, produce, failure_injector=failure_injector
    )


def _engine_for_sensitivity_dataset(
    engine: ExperimentEngine, dataset: SensitivityDataset
) -> ExperimentEngine:
    if dataset.input_sha256 != _feature_projection_sha256(dataset.features):
        raise ValueError(
            "sensitivity feature identity changed after dataset construction"
        )
    manifest_sha256 = _manifest_projection_sha256(dataset.manifest)
    outcomes = dataset.outcomes.snapshot_for_run()
    return replace(
        engine,
        manifest=dataset.manifest,
        features=dataset.features,
        outcome_reader=outcomes.read_development,
        outcomes=outcomes,
        input_sha256=dataset.input_sha256,
        manifest_sha256=manifest_sha256,
        sensitivity_datasets=(),
        source_flagged_lake_ids=(),
    )


def _engine_without_outlier_histories(
    engine: ExperimentEngine,
) -> ExperimentEngine:
    membership = _outlier_sensitivity_membership(engine)
    excluded = set(membership.excluded_lake_ids)
    if not excluded:
        raise RuntimeError("outlier sensitivity has no source-flagged lakes")
    feature_mask = ~engine.features["GLO_ID"].astype(str).isin(excluded)
    removed = engine.features.loc[~feature_mask]
    if removed.empty:
        raise RuntimeError(
            "outlier sensitivity does not remove any complete lake history"
        )
    features = engine.features.loc[feature_mask].reset_index(drop=True)
    manifest = engine.manifest.loc[
        ~engine.manifest["GLO_ID"].astype(str).isin(excluded)
    ].reset_index(drop=True)
    remaining_flagged = set(features["GLO_ID"].astype(str)) & excluded
    if remaining_flagged:
        raise RuntimeError("outlier sensitivity retained a flagged lake history")
    if len(removed) != membership.removed_row_count:
        raise RuntimeError("outlier sensitivity removed-row accounting changed")
    filtered = replace(
        engine,
        manifest=manifest,
        features=features,
        input_sha256=_feature_projection_sha256(features),
        manifest_sha256=_manifest_projection_sha256(manifest),
        sensitivity_datasets=(),
        source_flagged_lake_ids=(),
    )
    development_fold_plan(filtered.manifest)
    return filtered


def _read_clear_direction(
    engine: ExperimentEngine, feature_rows: pd.DataFrame
) -> pd.DataFrame:
    request = OutcomeRequest(
        row_ids=tuple(feature_rows["row_id"].astype(str)),
        target_years=tuple(int(value) for value in feature_rows["target_year"]),
        columns=("clear_direction",),
    )
    result = engine.outcomes.read_development(request)
    required = {"row_id", "target_year", "clear_direction"}
    if (
        not isinstance(result, pd.DataFrame)
        or result.columns.duplicated().any()
        or set(result) != required
        or len(result) != len(request.row_ids)
    ):
        raise ValueError("clear-direction reader returned an invalid contract")
    if tuple(result["row_id"].astype(str)) != request.row_ids:
        raise ValueError("clear-direction reader changed row identity or order")
    years = tuple(
        int(value)
        for value in pd.to_numeric(result["target_year"], errors="raise")
    )
    if years != request.target_years:
        raise ValueError("clear-direction reader changed target-year identity")
    values = pd.to_numeric(result["clear_direction"], errors="coerce")
    if not values.dropna().isin([0.0, 1.0]).all():
        raise ValueError("clear-direction labels must be binary or missing")
    validated = result.copy(deep=True)
    validated["clear_direction"] = values
    return validated


def _gaussian_positive_probability(output: ModelOutput) -> np.ndarray:
    if output.scales is None:
        raise RuntimeError(
            "GPR cross-method probability requires frozen Gaussian scales"
        )
    means = np.asarray(output.predictions, dtype=np.float64)
    scales = np.asarray(output.scales, dtype=np.float64)
    if (
        means.shape != scales.shape
        or means.ndim != 1
        or not np.isfinite(means).all()
        or not np.isfinite(scales).all()
        or np.any(scales <= 0)
    ):
        raise RuntimeError("GPR cross-method Gaussian output is invalid")
    return np.asarray(
        [
            0.5 * (1.0 + math.erf(mean / (scale * math.sqrt(2.0))))
            for mean, scale in zip(means, scales, strict=True)
        ],
        dtype=np.float64,
    )


def _sensitivity_candidate_record(
    candidate: ModelCandidate, variant: str, target_year: int
) -> dict[str, object]:
    return {
        "variant": variant,
        "candidate_id": candidate.candidate_id,
        "family": candidate.family,
        "task": candidate.task,
        "feature_group": candidate.feature_group,
        "kernel": candidate.kernel,
        "hyperparameter_id": candidate.hyperparameter_id,
        "target_year": target_year,
    }


def _cross_method_comparison_key(
    candidate: ModelCandidate, default_inducing_count: int
) -> tuple[str, str, int, bool]:
    if candidate.family not in {"svgp_gpr", "svgp_gpc"}:
        raise ValueError("cross-method comparison requires an SVGP candidate")
    return (
        candidate.feature_group,
        candidate.kernel,
        _candidate_inducing_count(candidate, default_inducing_count),
        "coordinates-removed" in candidate.hyperparameter_id,
    )


def _comparison_key_text(key: tuple[str, str, int, bool]) -> str:
    group, kernel, inducing_count, coordinates_removed = key
    coordinate_case = "coordinates_removed" if coordinates_removed else "coordinates"
    return f"{group}:{kernel}:inducing_{inducing_count}:{coordinate_case}"


def _cross_method_candidates(
    candidates: Sequence[ModelCandidate],
    family: str,
    default_inducing_count: int,
) -> dict[tuple[str, str, int, bool], ModelCandidate]:
    paired: dict[tuple[str, str, int, bool], ModelCandidate] = {}
    for candidate in candidates:
        if candidate.family != family:
            continue
        key = _cross_method_comparison_key(candidate, default_inducing_count)
        if key in paired:
            raise RuntimeError(
                f"cross-method comparison has ambiguous {family} key"
            )
        paired[key] = candidate
    return paired


def _run_primary_negative_control_ablations(
    config: Task1Config,
    *,
    engine: ExperimentEngine | None = None,
    workspace: Path = Path("."),
    config_path: Path = Path("configs/task1.yaml"),
    failure_injector: Callable[[str], None] | None = None,
) -> RunResult:
    engine = _engine_or_fail(engine)
    identity = _make_identity("ablations", config, config_path, engine)
    destination = (
        Path(workspace) / "artifacts" / "task1" / "ablations" / identity.sha256
    )
    variants = ("primary", "negative_control")

    def produce() -> RunPayload:
        predictions: list[dict[str, object]] = []
        metrics: list[dict[str, object]] = []
        history: list[dict[str, object]] = []
        permutation_records: list[dict[str, object]] = []
        for fold in development_fold_plan(engine.manifest):
            for candidate in engine.candidates:
                train_x, feature_columns = _features_for(
                    engine, fold.train_row_ids, candidate
                )
                validation_x, _ = _features_for(
                    engine, fold.validation_row_ids, candidate
                )
                outcome = (
                    "log_ratio"
                    if candidate.task == "regression"
                    else "expansion"
                )
                original_train_y = _read_outcomes(
                    engine, train_x, (outcome,)
                )
                for variant in variants:
                    train_y = original_train_y.copy(deep=True)
                    is_negative = variant == "negative_control"
                    if is_negative:
                        validation_identity = validation_x.loc[
                            :, ["row_id"]
                        ].copy()
                        permuted = permute_training_targets(
                            train_y,
                            validation_identity,
                            columns=(outcome,),
                            seed=config.seed,
                        )
                        order = permuted.column_permutations[outcome]
                        if order == tuple(range(len(train_y))):
                            raise RuntimeError(
                                "negative-control permutation did not change training order"
                            )
                        if not permuted.validation.equals(
                            validation_identity
                        ):
                            raise RuntimeError(
                                "negative-control permutation changed validation identity"
                            )
                        train_y = permuted.training
                        permutation_records.append(
                            {
                                "candidate_id": candidate.candidate_id,
                                "target_year": fold.validation_year,
                                "column": outcome,
                                "permutation_sha256": _membership_sha256(
                                    tuple(str(item) for item in order)
                                ),
                            }
                        )
                    output = engine.executor(
                        FitRequest(
                            candidate,
                            "ablation",
                            f"target_{fold.validation_year}",
                            train_x,
                            train_y,
                            validation_x,
                            feature_columns,
                            config,
                            negative_control=is_negative,
                        )
                    )
                    if (
                        not isinstance(output, ModelOutput)
                        or output.row_ids
                        != tuple(validation_x["row_id"].astype(str))
                    ):
                        raise ValueError(
                            "ablation model output row identities do not align"
                        )
                    validation_y = _read_outcomes(
                        engine, validation_x, (outcome,)
                    )
                    scores = _score(
                        candidate, validation_y[outcome], output
                    )
                    metrics.append(
                        {
                            "variant": variant,
                            "candidate_id": candidate.candidate_id,
                            "family": candidate.family,
                            "task": candidate.task,
                            "feature_group": candidate.feature_group,
                            "kernel": candidate.kernel,
                            "hyperparameter_id": (
                                candidate.hyperparameter_id
                            ),
                            "target_year": fold.validation_year,
                            **scores,
                        }
                    )
                    history.extend(
                        {
                            **row,
                            "variant": variant,
                        }
                        for row in _history_rows(
                            candidate,
                            output,
                            protocol="ablation",
                            case=f"target_{fold.validation_year}",
                            target_year=fold.validation_year,
                        )
                    )
                    for index, row_id in enumerate(output.row_ids):
                        predictions.append(
                            {
                                "row_id": row_id,
                                "target_year": fold.validation_year,
                                "variant": variant,
                                "candidate_id": candidate.candidate_id,
                                "task": candidate.task,
                                "prediction": output.predictions[index],
                                "actual": float(
                                    validation_y.iloc[index][outcome]
                                ),
                            }
                        )
        return RunPayload(
            pd.DataFrame(predictions),
            {
                "ablation_metrics": metrics,
                "permutation_records": permutation_records,
            },
            pd.DataFrame(history),
            {
                "identity": identity.as_dict(),
                "purpose": "prespecified development-only ablations",
                "variants": sorted(variants),
                "selection_years": list(SELECTION_YEARS),
                "calibration_year_excluded": CALIBRATION_YEAR,
                "final_year_excluded": FINAL_YEAR,
            },
        )

    return publish_run(
        destination, identity, produce, failure_injector=failure_injector
    )


def run_ablations(
    config: Task1Config,
    *,
    engine: ExperimentEngine | None = None,
    workspace: Path = Path("."),
    config_path: Path = Path("configs/task1.yaml"),
    failure_injector: Callable[[str], None] | None = None,
) -> RunResult:
    engine = _engine_or_fail(engine)
    has_classification = any(
        candidate.task == "classification" for candidate in engine.candidates
    )
    gpr_candidates = _cross_method_candidates(
        engine.candidates, "svgp_gpr", config.inducing_count
    )
    gpc_candidates = _cross_method_candidates(
        engine.candidates, "svgp_gpc", config.inducing_count
    )
    cross_method_keys = set(gpr_candidates) & set(gpc_candidates)
    cross_method = bool(cross_method_keys)
    if (
        not engine.sensitivity_datasets
        and not engine.source_flagged_lake_ids
        and not has_classification
        and not cross_method
    ):
        return _run_primary_negative_control_ablations(
            config,
            engine=engine,
            workspace=workspace,
            config_path=config_path,
            failure_injector=failure_injector,
        )

    dataset_engines = tuple(
        (dataset.name, _engine_for_sensitivity_dataset(engine, dataset))
        for dataset in engine.sensitivity_datasets
    )
    outlier_engine = (
        _engine_without_outlier_histories(engine)
        if engine.source_flagged_lake_ids
        else None
    )
    variants = {"primary", "negative_control"}
    variants.update(name for name, _ in dataset_engines)
    if outlier_engine is not None:
        variants.add("outlier_excluded_histories")
    if has_classification:
        variants.add("uncertainty_clear_direction")
    if cross_method:
        variants.update(
            {
                "cross_method_gpr_probability",
                "cross_method_gpc_probability",
            }
        )

    outlier_summary = _outlier_sensitivity_summary(engine)
    identity = _make_identity("ablations", config, config_path, engine)
    destination = (
        Path(workspace) / "artifacts" / "task1" / "ablations" / identity.sha256
    )

    def produce() -> RunPayload:
        predictions: list[dict[str, object]] = []
        metrics: list[dict[str, object]] = []
        history: list[dict[str, object]] = []
        permutation_records: list[dict[str, object]] = []
        executed_variants: set[str] = set()

        def record_fit(
            run_engine: ExperimentEngine,
            fold: TemporalFold,
            candidate: ModelCandidate,
            variant: str,
            *,
            negative_control: bool = False,
        ) -> tuple[ModelOutput, pd.DataFrame, pd.DataFrame]:
            train_x, feature_columns = _features_for(
                run_engine, fold.train_row_ids, candidate
            )
            validation_x, _ = _features_for(
                run_engine, fold.validation_row_ids, candidate
            )
            outcome = (
                "log_ratio"
                if candidate.task == "regression"
                else "expansion"
            )
            train_y = _read_outcomes(run_engine, train_x, (outcome,))
            if negative_control:
                validation_identity = validation_x.loc[:, ["row_id"]].copy()
                permuted = permute_training_targets(
                    train_y,
                    validation_identity,
                    columns=(outcome,),
                    seed=config.seed,
                )
                order = permuted.column_permutations[outcome]
                if order == tuple(range(len(train_y))):
                    raise RuntimeError(
                        "negative-control permutation did not change training order"
                    )
                if not permuted.validation.equals(validation_identity):
                    raise RuntimeError(
                        "negative-control permutation changed validation identity"
                    )
                train_y = permuted.training
                permutation_records.append(
                    {
                        "variant": variant,
                        "candidate_id": candidate.candidate_id,
                        "target_year": fold.validation_year,
                        "column": outcome,
                        "seed": config.seed,
                        "permutation_sha256": _membership_sha256(
                            tuple(str(item) for item in order)
                        ),
                    }
                )
            case = f"{variant}:target_{fold.validation_year}"
            output = run_engine.executor(
                FitRequest(
                    candidate,
                    "ablation",
                    case,
                    train_x,
                    train_y,
                    validation_x,
                    feature_columns,
                    config,
                    negative_control=negative_control,
                )
            )
            if (
                not isinstance(output, ModelOutput)
                or output.row_ids
                != tuple(validation_x["row_id"].astype(str))
            ):
                raise ValueError(
                    "ablation model output row identities do not align"
                )
            validation_y = _read_outcomes(
                run_engine, validation_x, (outcome,)
            )
            metrics.append(
                {
                    **_sensitivity_candidate_record(
                        candidate, variant, fold.validation_year
                    ),
                    **_score(candidate, validation_y[outcome], output),
                }
            )
            history.extend(
                {
                    **row,
                    "variant": variant,
                }
                for row in _history_rows(
                    candidate,
                    output,
                    protocol="ablation",
                    case=case,
                    target_year=fold.validation_year,
                )
            )
            for index, row_id in enumerate(output.row_ids):
                predictions.append(
                    {
                        "row_id": row_id,
                        "target_year": fold.validation_year,
                        "variant": variant,
                        "candidate_id": candidate.candidate_id,
                        "family": candidate.family,
                        "task": candidate.task,
                        "prediction": float(output.predictions[index]),
                        "actual": float(validation_y.iloc[index][outcome]),
                    }
                )
            executed_variants.add(variant)
            return output, validation_x, validation_y

        def record_derived_probability(
            candidate: ModelCandidate,
            fold: TemporalFold,
            variant: str,
            row_ids: Sequence[str],
            actual: Sequence[float],
            probability: Sequence[float],
            *,
            source_mean: Sequence[float] | None = None,
            source_scale: Sequence[float] | None = None,
            label_definition: str,
            comparison_key: str | None = None,
        ) -> None:
            ids = tuple(str(item) for item in row_ids)
            actual_values = np.asarray(actual, dtype=np.float64)
            probabilities = np.asarray(probability, dtype=np.float64)
            if (
                not ids
                or len(ids) != len(actual_values)
                or actual_values.shape != probabilities.shape
            ):
                raise RuntimeError(
                    f"{variant} derived prediction identities do not align"
                )
            scores = classification_metrics(
                actual_values,
                probabilities,
                development_threshold=0.5,
            )
            record = _sensitivity_candidate_record(
                candidate, variant, fold.validation_year
            )
            record.update(
                {
                    "task": "classification",
                    "source_task": candidate.task,
                    "label_definition": label_definition,
                    **scores,
                }
            )
            if comparison_key is not None:
                record["comparison_key"] = comparison_key
            metrics.append(record)
            history.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "family": candidate.family,
                    "task": candidate.task,
                    "feature_group": candidate.feature_group,
                    "kernel": candidate.kernel,
                    "protocol": "ablation",
                    "case": f"{variant}:target_{fold.validation_year}",
                    "target_year": fold.validation_year,
                    "record_index": 0,
                    "status": "derived_evaluation_without_refit",
                    "variant": variant,
                    "source_variant": "primary",
                }
            )
            means = (
                None
                if source_mean is None
                else np.asarray(source_mean, dtype=np.float64)
            )
            scales = (
                None
                if source_scale is None
                else np.asarray(source_scale, dtype=np.float64)
            )
            if means is not None and means.shape != probabilities.shape:
                raise RuntimeError("derived source means do not align")
            if scales is not None and scales.shape != probabilities.shape:
                raise RuntimeError("derived source scales do not align")
            for index, row_id in enumerate(ids):
                row: dict[str, object] = {
                    "row_id": row_id,
                    "target_year": fold.validation_year,
                    "variant": variant,
                    "candidate_id": candidate.candidate_id,
                    "family": candidate.family,
                    "task": "classification",
                    "source_task": candidate.task,
                    "prediction": float(probabilities[index]),
                    "actual": float(actual_values[index]),
                    "label_definition": label_definition,
                }
                if comparison_key is not None:
                    row["comparison_key"] = comparison_key
                if means is not None:
                    row["source_mean"] = float(means[index])
                if scales is not None:
                    row["source_scale"] = float(scales[index])
                predictions.append(row)
            executed_variants.add(variant)

        for fold in development_fold_plan(engine.manifest):
            for candidate in engine.candidates:
                primary_output, validation_x, validation_y = record_fit(
                    engine, fold, candidate, "primary"
                )
                record_fit(
                    engine,
                    fold,
                    candidate,
                    "negative_control",
                    negative_control=True,
                )
                if candidate.task == "classification":
                    clear_y = _read_clear_direction(engine, validation_x)
                    clear_mask = clear_y["clear_direction"].notna().to_numpy()
                    if clear_mask.any():
                        record_derived_probability(
                            candidate,
                            fold,
                            "uncertainty_clear_direction",
                            clear_y.loc[clear_mask, "row_id"],
                            clear_y.loc[clear_mask, "clear_direction"],
                            np.asarray(primary_output.predictions)[clear_mask],
                            label_definition="summed_mapping_error_clear_direction",
                        )
                comparison_key_value = (
                    _cross_method_comparison_key(candidate, config.inducing_count)
                    if candidate.family in {"svgp_gpr", "svgp_gpc"}
                    else None
                )
                if comparison_key_value in cross_method_keys and candidate.family in {
                    "svgp_gpr",
                    "svgp_gpc",
                }:
                    comparison_key = _comparison_key_text(comparison_key_value)
                    expansion_y = (
                        validation_y
                        if candidate.task == "classification"
                        else _read_outcomes(engine, validation_x, ("expansion",))
                    )
                    if candidate.family == "svgp_gpr":
                        probabilities = _gaussian_positive_probability(
                            primary_output
                        )
                        record_derived_probability(
                            candidate,
                            fold,
                            "cross_method_gpr_probability",
                            expansion_y["row_id"],
                            expansion_y["expansion"],
                            probabilities,
                            source_mean=primary_output.predictions,
                            source_scale=primary_output.scales,
                            label_definition="ordinary_expansion_zero_threshold",
                            comparison_key=comparison_key,
                        )
                    else:
                        record_derived_probability(
                            candidate,
                            fold,
                            "cross_method_gpc_probability",
                            expansion_y["row_id"],
                            expansion_y["expansion"],
                            primary_output.predictions,
                            label_definition="ordinary_expansion_zero_threshold",
                            comparison_key=comparison_key,
                        )

        for variant, dataset_engine in dataset_engines:
            for fold in development_fold_plan(dataset_engine.manifest):
                for candidate in dataset_engine.candidates:
                    record_fit(dataset_engine, fold, candidate, variant)

        if outlier_engine is not None:
            for fold in development_fold_plan(outlier_engine.manifest):
                for candidate in outlier_engine.candidates:
                    record_fit(
                        outlier_engine,
                        fold,
                        candidate,
                        "outlier_excluded_histories",
                    )

        if executed_variants != variants:
            missing = sorted(variants - executed_variants)
            raise RuntimeError(
                f"prespecified sensitivity variants produced no rows: {missing}"
            )
        return RunPayload(
            pd.DataFrame(predictions),
            {
                "ablation_metrics": metrics,
                "permutation_records": permutation_records,
                "outlier_sensitivity": dict(outlier_summary),
            },
            pd.DataFrame(history),
            {
                "identity": identity.as_dict(),
                "purpose": "prespecified development-only robustness matrix",
                "variants": sorted(executed_variants),
                "selection_years": list(SELECTION_YEARS),
                "calibration_year_excluded": CALIBRATION_YEAR,
                "final_year_excluded": FINAL_YEAR,
                "sensitivity_datasets": [
                    {
                        "name": dataset.name,
                        "feature_sha256": dataset.input_sha256,
                        "development_outcome_sha256": (
                            dataset.outcomes.development_sha256
                        ),
                        "precommitted_source_sha256": (
                            dataset.outcomes.expected_source_sha256
                        ),
                    }
                    for dataset in engine.sensitivity_datasets
                ],
                "outlier_sensitivity": dict(outlier_summary),
                "classification_sensitivity": (
                    "ordinary classifier evaluated descriptively on "
                    "non-missing clear_direction labels without refit"
                ),
                "cross_method_probability": (
                    "direct GPC versus normal_cdf(GPR_mean / GPR_scale)"
                ),
                "cross_method_pairs": sorted(
                    _comparison_key_text(key)
                    for key in cross_method_keys
                ),
            },
        )

    return publish_run(
        destination, identity, produce, failure_injector=failure_injector
    )


def _default_candidates(config: Task1Config) -> tuple[ModelCandidate, ...]:
    groups = config.experiments.feature_group_order
    candidates: list[ModelCandidate] = [
        ModelCandidate("persistence-history", "regression", "persistence", "history"),
        ModelCandidate("previous-change-history", "regression", "previous_change", "history"),
        ModelCandidate("prevalence-history", "classification", "prevalence", "history"),
    ]
    for group in groups:
        candidates.append(
            ModelCandidate(f"ridge-{group}", "regression", "ridge", group)
        )
        candidates.append(
            ModelCandidate(
                f"logistic-{group}", "classification", "logistic", group
            )
        )
        for item in config.xgboost.candidates:
            candidates.append(
                ModelCandidate(
                    f"xgboost-{group}-{item.id}",
                    "regression",
                    "xgboost",
                    group,
                    hyperparameter_id=item.id,
                )
            )
        candidates.extend(
            (
                ModelCandidate(
                    f"svgp-gpr-{group}-matern32-256",
                    "regression",
                    "svgp_gpr",
                    group,
                    kernel="matern32",
                    hyperparameter_id="inducing:256",
                ),
                ModelCandidate(
                    f"svgp-gpc-{group}-matern32-256",
                    "classification",
                    "svgp_gpc",
                    group,
                    kernel="matern32",
                    hyperparameter_id="inducing:256",
                ),
                ModelCandidate(
                    f"svgp-gpr-{group}-rbf-256",
                    "regression",
                    "svgp_gpr",
                    group,
                    kernel="rbf",
                    hyperparameter_id="ablation:kernel-rbf:inducing-256",
                ),
                ModelCandidate(
                    f"svgp-gpc-{group}-rbf-256",
                    "classification",
                    "svgp_gpc",
                    group,
                    kernel="rbf",
                    hyperparameter_id="ablation:kernel-rbf:inducing-256",
                ),
            )
        )
    for count in (128, 512):
        candidates.extend(
            (
                ModelCandidate(
                    f"svgp-gpr-complete-matern32-{count}",
                    "regression",
                    "svgp_gpr",
                    "complete",
                    kernel="matern32",
                    hyperparameter_id=f"ablation:inducing-{count}",
                ),
                ModelCandidate(
                    f"svgp-gpc-complete-matern32-{count}",
                    "classification",
                    "svgp_gpc",
                    "complete",
                    kernel="matern32",
                    hyperparameter_id=f"ablation:inducing-{count}",
                ),
            )
        )
    candidates.extend(
        (
            ModelCandidate(
                "svgp-gpr-complete-no-coordinates",
                "regression",
                "svgp_gpr",
                "complete",
                kernel="matern32",
                hyperparameter_id="ablation:coordinates-removed:inducing-256",
            ),
            ModelCandidate(
                "svgp-gpc-complete-no-coordinates",
                "classification",
                "svgp_gpc",
                "complete",
                kernel="matern32",
                hyperparameter_id="ablation:coordinates-removed:inducing-256",
            ),
        )
    )
    return tuple(candidates)


def _selection_candidates(engine: ExperimentEngine) -> tuple[ModelCandidate, ...]:
    selected = tuple(
        item
        for item in engine.candidates
        if not item.hyperparameter_id.startswith("ablation:")
    )
    if not selected:
        raise RuntimeError("engine contains no primary development candidates")
    return selected


def _candidate_inducing_count(candidate: ModelCandidate, default: int) -> int:
    for part in candidate.hyperparameter_id.replace(":", "-").split("-"):
        if part.isdigit() and int(part) in {128, 256, 512}:
            return int(part)
    return default


def _default_execute(request: FitRequest) -> ModelOutput:
    from .models.baselines import (
        fit_classifier_baseline,
        fit_regression_baseline,
    )
    from .models.svgp import SVGPClassifier, SVGPRegressor
    from .preprocess import build_transformer

    candidate = request.candidate
    outcome = "log_ratio" if candidate.task == "regression" else "expansion"
    train = request.training_features.copy()
    train[outcome] = request.training_outcomes[outcome].to_numpy(copy=True)
    evaluate = request.evaluation_features.copy()
    direct_ablation = "coordinates-removed" in candidate.hyperparameter_id
    spec = feature_spec(
        candidate.feature_group,
        lobo=request.protocol == "leave_one_basin_out",
        direct_coordinate_ablation=direct_ablation,
    )
    evaluation_years = tuple(
        sorted(int(value) for value in evaluate["target_year"].unique())
    )
    chronological = (
        len(evaluation_years) == 1
        and int(train["target_year"].max()) < evaluation_years[0]
    )
    baseline_protocol = (
        "final_temporal"
        if request.frozen_iteration_count is not None and chronological
        else "rolling_origin"
        if chronological
        else request.protocol
    )
    history: dict[str, object] = {"status": "complete"}
    scale: tuple[float, ...] | None = None
    if candidate.family in {
        "persistence",
        "previous_change",
        "ridge",
        "xgboost",
    }:
        name = {
            "previous_change": "previous_change",
        }.get(candidate.family, candidate.family)
        result = fit_regression_baseline(
            name,
            train,
            evaluate,
            spec=spec,
            config=request.config,
            candidate_id=(
                candidate.hyperparameter_id
                if candidate.family == "xgboost"
                else None
            ),
            protocol=baseline_protocol,
            frozen_iteration_count=(
                request.frozen_iteration_count
                if candidate.family == "xgboost"
                else None
            ),
        )
        predictions = tuple(float(value) for value in result.predictions)
        residual_scale = max(
            float(np.std(request.training_outcomes[outcome], ddof=1)),
            1.0e-6,
        )
        scale = (residual_scale,) * len(predictions)
        metadata = dict(result.metadata)
        history.update(metadata)
    elif candidate.family in {"prevalence", "logistic"}:
        result = fit_classifier_baseline(
            candidate.family,
            train,
            evaluate,
            spec=spec,
            config=request.config,
            protocol=baseline_protocol,
        )
        predictions = tuple(float(value) for value in result.probabilities)
        metadata = dict(result.metadata)
        history.update(metadata)
    else:
        transformer = build_transformer(spec)
        train_x = transformer.fit_transform(
            train.loc[:, list(spec.columns)]
        )
        evaluate_x = transformer.transform(
            evaluate.loc[:, list(spec.columns)]
        )
        count = _candidate_inducing_count(
            candidate, request.config.inducing_count
        )
        if candidate.family == "svgp_gpr":
            model = SVGPRegressor(
                inducing_count=count,
                seed=request.config.seed,
                kernel=candidate.kernel,
            ).fit(train_x, request.training_outcomes[outcome])
            posterior = model.predict(evaluate_x)
            predictions = tuple(float(value) for value in posterior.location_r)
            scale = tuple(float(value) for value in posterior.scale_r)
        elif candidate.family == "svgp_gpc":
            model = SVGPClassifier(
                inducing_count=count,
                seed=request.config.seed,
                kernel=candidate.kernel,
            ).fit(train_x, request.training_outcomes[outcome])
            predictions = tuple(float(value) for value in model.predict_proba(evaluate_x))
        else:
            raise ValueError(f"unsupported default model family: {candidate.family}")
        metadata = {
            "kernel": candidate.kernel,
            "inducing_count": count,
        }
        history.update(metadata)
        history["training"] = model.history_
    return ModelOutput(
        tuple(evaluate["row_id"].astype(str)),
        predictions,
        scale,
        (history,),
        metadata,
    )


def _guarded_csv_outcome_reader(
    path: Path, features: pd.DataFrame
) -> Callable[[OutcomeRequest], pd.DataFrame]:
    row_numbers = {
        row_id: index + 1
        for index, row_id in enumerate(features["row_id"].astype(str))
    }
    years = dict(
        zip(
            features["row_id"].astype(str),
            features["target_year"].astype(int),
            strict=True,
        )
    )

    def read(request: OutcomeRequest) -> pd.DataFrame:
        missing = sorted(set(request.row_ids) - set(row_numbers))
        if missing:
            raise RuntimeError(f"outcome rows are missing: {missing[:5]}")
        if tuple(years[item] for item in request.row_ids) != request.target_years:
            raise RuntimeError("outcome request year identity changed")
        selected_lines = {row_numbers[item] for item in request.row_ids}
        frame = pd.read_csv(
            path,
            usecols=["row_id", "target_year", *request.columns],
            dtype={"row_id": str},
            skiprows=lambda line: line != 0 and line not in selected_lines,
        )
        if frame["row_id"].duplicated().any():
            raise RuntimeError("outcome source duplicates a requested row")
        indexed = frame.set_index("row_id", drop=False)
        if set(indexed.index) != set(request.row_ids):
            raise RuntimeError("outcome source did not resolve exact requested rows")
        return indexed.loc[
            list(request.row_ids),
            ["row_id", "target_year", *request.columns],
        ].reset_index(drop=True)

    return read


def _development_outcome_snapshot(
    path: Path, features: pd.DataFrame
) -> pd.DataFrame:
    selected_lines = {
        index + 1
        for index, year in enumerate(features["target_year"].astype(int))
        if year < FINAL_YEAR
    }
    if not selected_lines:
        raise RuntimeError("development outcome snapshot is empty")
    return pd.read_csv(
        path,
        usecols=[
            "row_id", "target_year", "log_ratio", "expansion",
            "clear_direction",
        ],
        dtype={"row_id": str},
        skiprows=lambda line: line != 0 and line not in selected_lines,
    )


def _selection_manifest_from_features(features: pd.DataFrame) -> pd.DataFrame:
    required = {"row_id", "target_year", "GLO_ID", "BASIN"}
    if not isinstance(features, pd.DataFrame) or not required.issubset(features):
        raise ValueError("all-lake features lack selection identity columns")
    identity = features.loc[:, ["row_id", "target_year", "GLO_ID", "BASIN"]].copy()
    if identity["row_id"].isna().any() or not identity["row_id"].is_unique:
        raise ValueError("all-lake selection row identities must be unique")
    identity["row_id"] = identity["row_id"].map(str)
    years = pd.to_numeric(identity["target_year"], errors="coerce")
    if years.isna().any() or not np.equal(years, np.floor(years)).all():
        raise ValueError("all-lake selection target years must be integers")
    identity["target_year"] = years.astype(int)
    cases: list[pd.DataFrame] = []
    for validation_year in SELECTION_YEARS:
        selected = identity.loc[
            identity["target_year"].le(validation_year)
        ].copy()
        selected["protocol"] = "rolling_origin"
        selected["case"] = f"target_{validation_year}"
        selected["role"] = np.where(
            selected["target_year"].eq(validation_year),
            "validation",
            "fit",
        )
        selected["excluded_features"] = ""
        cases.append(selected)
    manifest = pd.concat(cases, ignore_index=True)
    manifest = manifest.loc[
        :,
        [
            "protocol",
            "case",
            "row_id",
            "role",
            "target_year",
            "GLO_ID",
            "BASIN",
            "excluded_features",
        ],
    ]
    development_fold_plan(manifest)
    return manifest


def _source_outlier_lake_ids(path: Path) -> tuple[str, ...]:
    frame = pd.read_csv(
        path,
        usecols=["GLO_ID", "base_ts_outlier"],
        dtype={"GLO_ID": str, "base_ts_outlier": "string"},
        keep_default_na=False,
    )
    if frame.empty or frame["GLO_ID"].isna().any():
        raise RuntimeError("source outlier history metadata is missing")
    lakes = frame["GLO_ID"].map(str)
    if lakes.str.strip().eq("").any() or not lakes.eq(lakes.str.strip()).all():
        raise RuntimeError("source outlier lake identities are not canonical")
    flags = frame["base_ts_outlier"]
    known_flags = flags.loc[flags.notna()]
    if not known_flags.isin(["True", "False", "1", "0", ""]).all():
        raise RuntimeError("source outlier flags must be nullable booleans")
    flagged = tuple(sorted(set(lakes.loc[flags.isin(["True", "1"])])))
    if len(flagged) != _FROZEN_OUTLIER_HISTORY_COUNT:
        raise RuntimeError(
            "source outlier sensitivity must resolve exact 18 lake histories"
        )
    return flagged


def _checkpoint_joined_sha256(root: Path, key: str) -> str:
    checkpoint_path = (
        Path(root) / "artifacts" / "checkpoints" / "task1_climate.json"
    )
    if not checkpoint_path.is_file():
        raise RuntimeError("Task 8 frozen climate checkpoint is missing")
    checkpoint = _load_json_no_duplicates(checkpoint_path)
    hashes = checkpoint.get("sha256")
    if not isinstance(hashes, dict) or not _is_sha256(hashes.get(key)):
        raise RuntimeError(
            f"Task 8 frozen climate checkpoint lacks {key} authority"
        )
    return str(hashes[key])


def build_default_engine(
    config: Task1Config,
    *,
    config_path: Path = Path("configs/task1.yaml"),
    workspace: Path = Path("."),
) -> ExperimentEngine:
    """Construct the concrete engine without materializing sealed 2024 outcomes."""

    validate_config(config)
    root = Path(workspace)
    split_path = root / "data" / "processed" / "task1_split_manifest.csv"
    joined_path = (
        root
        / "data"
        / "processed"
        / "task1_primary_cohort_climate.csv"
    )
    all_lake_path = (
        root
        / "data"
        / "processed"
        / "task1_all_transitions_climate.csv"
    )
    for label, path in (
        ("split manifest", split_path),
        ("joined cohort", joined_path),
        ("all-lake joined cohort", all_lake_path),
    ):
        if not path.is_file():
            raise RuntimeError(f"Task 8 {label} is missing: {path}")
    manifest_columns = [
        "protocol",
        "case",
        "row_id",
        "role",
        "target_year",
        "GLO_ID",
        "BASIN",
        "excluded_features",
    ]
    manifest = pd.read_csv(
        split_path, usecols=manifest_columns, dtype={"row_id": str}
    )
    complete = feature_spec("complete")
    feature_columns = [
        "row_id",
        "target_year",
        "GLO_ID",
        "BASIN",
        *[
            name
            for name in complete.columns
            if name not in {"BASIN"}
        ],
    ]
    features = pd.read_csv(
        joined_path, usecols=feature_columns, dtype={"row_id": str}
    )
    all_lake_features = pd.read_csv(
        all_lake_path, usecols=feature_columns, dtype={"row_id": str}
    )
    outcomes = OutcomeStore(
        _development_outcome_snapshot(joined_path, features),
        final_source_opener=lambda: joined_path.open("rb"),
        expected_source_sha256=_checkpoint_joined_sha256(
            root, "primary_climate_csv"
        ),
        source_rows=features,
    )
    all_lake_outcomes = OutcomeStore(
        _development_outcome_snapshot(all_lake_path, all_lake_features),
        final_source_opener=lambda: all_lake_path.open("rb"),
        expected_source_sha256=_checkpoint_joined_sha256(
            root, "all_climate_csv"
        ),
        source_rows=all_lake_features,
    )
    all_lake_dataset = SensitivityDataset(
        name="all_lake",
        manifest=_selection_manifest_from_features(all_lake_features),
        features=all_lake_features,
        outcomes=all_lake_outcomes,
        input_sha256=_feature_projection_sha256(all_lake_features),
    )
    source_flagged_lake_ids = _source_outlier_lake_ids(all_lake_path)

    return ExperimentEngine(
        manifest=manifest,
        features=features,
        outcome_reader=outcomes.read_development,
        outcomes=outcomes,
        executor=_default_execute,
        candidates=_default_candidates(config),
        input_sha256=_feature_projection_sha256(features),
        split_sha256=_sha256_file(split_path),
        source_tree_sha256=source_tree_sha256(root),
        sensitivity_datasets=(all_lake_dataset,),
        source_flagged_lake_ids=source_flagged_lake_ids,
    )
