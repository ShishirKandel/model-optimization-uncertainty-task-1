"""Reproducible synthetic expert-policy reference data and frozen splits."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import hashlib
import json
import operator
import struct
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import qmc


SOURCE_TYPE = "synthetic_expert_policy"
REFERENCE_COLUMNS = (
    "sample_id",
    "error",
    "outdoor",
    "target_command",
    "source_type",
)
REFERENCE_COUNT = 1200
_FORMULA = "clip(11.0 * error + 0.8 * (22.0 - outdoor), -100.0, 100.0)"


def _as_nonnegative_seed(seed: int) -> int:
    try:
        value = operator.index(seed)
    except TypeError as exc:
        raise TypeError("seed must be an integer") from exc
    if isinstance(seed, bool) or value < 0:
        raise ValueError("seed must be a non-negative integer")
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


class ReferenceSplit:
    """Immutable split metadata with defensive DataFrame accessors."""

    __slots__ = ("_train", "_validation", "_test", "_manifest")

    def __init__(
        self,
        train: pd.DataFrame,
        validation: pd.DataFrame,
        test: pd.DataFrame,
        manifest: Mapping[str, Any],
    ) -> None:
        self._train = train.copy(deep=True)
        self._validation = validation.copy(deep=True)
        self._test = test.copy(deep=True)
        self._manifest = _freeze(dict(manifest))

    @property
    def train(self) -> pd.DataFrame:
        return self._train.copy(deep=True)

    @property
    def validation(self) -> pd.DataFrame:
        return self._validation.copy(deep=True)

    @property
    def test(self) -> pd.DataFrame:
        return self._test.copy(deep=True)

    @property
    def manifest(self) -> MappingProxyType:
        return self._manifest

    def __iter__(self) -> Iterator[pd.DataFrame]:
        yield self.train
        yield self.validation
        yield self.test


def expert_policy(error: np.ndarray, outdoor: np.ndarray) -> np.ndarray:
    """Designed HVAC policy used only as synthetic imitation data."""

    error_values = np.asarray(error, dtype=np.float64)
    outdoor_values = np.asarray(outdoor, dtype=np.float64)
    try:
        error_values, outdoor_values = np.broadcast_arrays(error_values, outdoor_values)
    except ValueError as exc:
        raise ValueError("error and outdoor inputs must be broadcast-compatible") from exc
    if not np.isfinite(error_values).all() or not np.isfinite(outdoor_values).all():
        raise ValueError("expert-policy inputs must be finite")
    return np.asarray(
        np.clip(
            11.0 * error_values + 0.8 * (22.0 - outdoor_values),
            -100.0,
            100.0,
        ),
        dtype=np.float64,
    )


def _sample_id(error: float, outdoor: float) -> str:
    digest = hashlib.sha256(struct.pack("<dd", float(error), float(outdoor))).hexdigest()
    return f"expert-{digest[:20]}"


def _reference_values(count: int, seed: int) -> tuple[np.ndarray, tuple[str, ...]]:
    try:
        row_count = operator.index(count)
    except TypeError as exc:
        raise TypeError("count must be an integer") from exc
    if isinstance(count, bool) or row_count <= 0:
        raise ValueError("count must be positive")
    seed_value = _as_nonnegative_seed(seed)
    seed_sequence = np.random.SeedSequence([seed_value, 0])
    rng = np.random.Generator(np.random.PCG64(seed_sequence))
    sampler = qmc.LatinHypercube(d=2, scramble=True, rng=rng)
    unit = np.asarray(sampler.random(n=row_count), dtype=np.float64)
    values = np.asarray(
        qmc.scale(unit, l_bounds=[-8.0, -10.0], u_bounds=[8.0, 40.0]),
        dtype=np.float64,
    )
    sample_ids = tuple(_sample_id(error, outdoor) for error, outdoor in values)
    if len(set(sample_ids)) != row_count:
        raise RuntimeError("generated sample ID collision")
    return values, sample_ids


def generate_reference_data(count: int, seed: int) -> pd.DataFrame:
    """Generate a scrambled two-dimensional Latin hypercube with an explicit stream."""

    values, sample_ids = _reference_values(count, seed)
    errors = values[:, 0]
    outdoors = values[:, 1]
    targets = expert_policy(errors, outdoors)
    row_count = len(values)
    return pd.DataFrame(
        {
            "sample_id": pd.Series(sample_ids, dtype="string"),
            "error": pd.Series(errors, dtype="float64"),
            "outdoor": pd.Series(outdoors, dtype="float64"),
            "target_command": pd.Series(targets, dtype="float64"),
            "source_type": pd.Series([SOURCE_TYPE] * row_count, dtype="string"),
        },
        columns=REFERENCE_COLUMNS,
    )


def _validate_reference_frame(frame: pd.DataFrame, *, exact_count: bool) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("reference data must be a pandas DataFrame")
    if tuple(frame.columns) != REFERENCE_COLUMNS:
        raise ValueError(
            "reference data columns must exactly match "
            + ", ".join(REFERENCE_COLUMNS)
        )
    if exact_count and len(frame) != REFERENCE_COUNT:
        raise ValueError("frozen reference split requires exactly 1200 rows")
    if frame["sample_id"].isna().any() or not frame["sample_id"].is_unique:
        raise ValueError("reference sample_id values must be non-null and unique")
    if set(frame["source_type"].astype(str)) != {SOURCE_TYPE}:
        raise ValueError(f"reference source_type must be {SOURCE_TYPE!r}")
    numeric = frame[["error", "outdoor", "target_command"]].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("reference numeric values must be finite")
    if not frame["error"].between(-8.0, 8.0, inclusive="both").all():
        raise ValueError("reference error values exceed [-8, 8]")
    if not frame["outdoor"].between(-10.0, 40.0, inclusive="both").all():
        raise ValueError("reference outdoor values exceed [-10, 40]")
    if not frame["target_command"].between(-100.0, 100.0, inclusive="both").all():
        raise ValueError("reference target values exceed [-100, 100]")
    expected = expert_policy(numeric[:, 0], numeric[:, 1])
    if not np.allclose(numeric[:, 2], expected, rtol=0.0, atol=1e-12):
        raise ValueError("reference target values do not match the documented expert policy")


def reference_frame_sha256(frame: pd.DataFrame) -> str:
    """Hash semantic frame content independently of row and index ordering."""

    _validate_reference_frame(frame, exact_count=False)
    return _reference_frame_sha256_unchecked(frame)


def _sample_ids_sha256(sample_ids: np.ndarray) -> str:
    payload = ("\n".join(str(value) for value in sample_ids.tolist()) + "\n").encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _reference_inputs_sha256(values: np.ndarray, sample_ids: np.ndarray) -> str:
    rows = [
        [
            str(sample_id),
            float(error).hex(),
            float(outdoor).hex(),
            SOURCE_TYPE,
        ]
        for sample_id, (error, outdoor) in zip(sample_ids, values, strict=True)
    ]
    payload = json.dumps(
        {
            "schema_version": 1,
            "columns": ("sample_id", "error", "outdoor", "source_type"),
            "rows": rows,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _optimisation_reference_plan(
    count: int,
    lhs_seed: int,
    split_seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    values, sample_ids = _reference_values(count, lhs_seed)
    if len(values) != REFERENCE_COUNT:
        raise ValueError("frozen optimisation split requires exactly 1200 rows")
    split_seed_value = _as_nonnegative_seed(split_seed)
    order = np.argsort(np.asarray(sample_ids, dtype=object), kind="stable")
    ordered_values = np.asarray(values[order], dtype=np.float64)
    ordered_ids = np.asarray(sample_ids, dtype=object)[order]
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([split_seed_value, 1]))
    )
    permutation = rng.permutation(REFERENCE_COUNT)
    positions = {
        "train": permutation[:720],
        "validation": permutation[720:960],
    }
    identity_base = {
        "schema_version": 1,
        "source_type": SOURCE_TYPE,
        "reference_count": REFERENCE_COUNT,
        "lhs_seed_sequence": [_as_nonnegative_seed(lhs_seed), 0],
        "split_seed_sequence": [split_seed_value, 1],
        "reference_inputs_sha256": _reference_inputs_sha256(
            ordered_values,
            ordered_ids,
        ),
        "expert_policy": {
            "formula": _FORMULA,
            "target_bounds": [-100.0, 100.0],
        },
        "partitions": {
            name: {
                "count": len(indices),
                "sample_ids_sha256": _sample_ids_sha256(ordered_ids[indices]),
            }
            for name, indices in positions.items()
        },
    }
    digest = hashlib.sha256(
        json.dumps(identity_base, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    identity = {
        **identity_base,
        "dataset_sha256": digest,
        "reference_identity_sha256": digest,
    }
    return ordered_values, ordered_ids, identity, positions


def optimisation_reference_identity(
    count: int,
    lhs_seed: int,
    split_seed: int,
) -> dict[str, Any]:
    """Recompute the optimisation input identity without constructing any targets."""

    _, _, identity, _ = _optimisation_reference_plan(count, lhs_seed, split_seed)
    return identity


def _reference_frame_sha256_unchecked(frame: pd.DataFrame) -> str:
    ordered = frame.loc[:, REFERENCE_COLUMNS].sort_values("sample_id", kind="stable")
    rows = [
        [
            str(row.sample_id),
            float(row.error).hex(),
            float(row.outdoor).hex(),
            float(row.target_command).hex(),
            str(row.source_type),
        ]
        for row in ordered.itertuples(index=False)
    ]
    payload = json.dumps(
        {"schema_version": 1, "columns": REFERENCE_COLUMNS, "rows": rows},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def generate_optimisation_reference_split(
    count: int,
    lhs_seed: int,
    split_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, Mapping[str, Any]]:
    """Build only labelled train and validation frames, leaving held targets sealed."""

    values, sample_ids, identity, positions = _optimisation_reference_plan(
        count,
        lhs_seed,
        split_seed,
    )
    selected_positions = np.concatenate(
        (positions["train"], positions["validation"])
    )
    selected_values = values[selected_positions]
    selected_targets = expert_policy(selected_values[:, 0], selected_values[:, 1])
    frames: dict[str, pd.DataFrame] = {}
    metadata: dict[str, dict[str, int | str]] = {}
    offset = 0
    for name in ("train", "validation"):
        row_count = len(positions[name])
        end = offset + row_count
        frame = pd.DataFrame(
            {
                "sample_id": pd.Series(
                    sample_ids[selected_positions[offset:end]],
                    dtype="string",
                ),
                "error": pd.Series(selected_values[offset:end, 0], dtype="float64"),
                "outdoor": pd.Series(selected_values[offset:end, 1], dtype="float64"),
                "target_command": pd.Series(
                    selected_targets[offset:end],
                    dtype="float64",
                ),
                "source_type": pd.Series([SOURCE_TYPE] * row_count, dtype="string"),
            },
            columns=REFERENCE_COLUMNS,
        )
        metadata[name] = {
            "count": row_count,
            "sample_ids_sha256": _sample_ids_sha256(
                sample_ids[selected_positions[offset:end]]
            ),
            "frame_sha256": _reference_frame_sha256_unchecked(frame),
        }
        frame["split"] = pd.Series([name] * row_count, dtype="string")
        frames[name] = frame
        offset = end
    split_base = {
        "dataset_sha256": identity["dataset_sha256"],
        "seed_sequence": identity["split_seed_sequence"],
        "partitions": metadata,
    }
    split_sha256 = hashlib.sha256(
        json.dumps(split_base, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema_version": 2,
        "source_type": SOURCE_TYPE,
        "dataset_sha256": identity["dataset_sha256"],
        "reference_identity": identity,
        "seed_sequence": identity["split_seed_sequence"],
        "split_sha256": split_sha256,
        "partitions": metadata,
    }
    return frames["train"], frames["validation"], _freeze(manifest)


def _ids_sha256(frame: pd.DataFrame) -> str:
    payload = ("\n".join(frame["sample_id"].astype(str)) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def split_reference_data(frame: pd.DataFrame, seed: int) -> ReferenceSplit:
    """Freeze the 720/240/240 partitions with the independent split stream."""

    _validate_reference_frame(frame, exact_count=True)
    seed_value = _as_nonnegative_seed(seed)
    ordered = (
        frame.loc[:, REFERENCE_COLUMNS]
        .sort_values("sample_id", kind="stable")
        .reset_index(drop=True)
    )
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([seed_value, 1]))
    )
    permutation = rng.permutation(REFERENCE_COUNT)
    definitions = {
        "train": permutation[:720],
        "validation": permutation[720:960],
        "test": permutation[960:],
    }
    partitions: dict[str, pd.DataFrame] = {}
    metadata: dict[str, dict[str, int | str]] = {}
    for name, positions in definitions.items():
        subset = ordered.iloc[positions].reset_index(drop=True).copy(deep=True)
        metadata[name] = {
            "count": len(subset),
            "sample_ids_sha256": _ids_sha256(subset),
            "frame_sha256": reference_frame_sha256(subset),
        }
        subset["split"] = pd.Series([name] * len(subset), dtype="string")
        partitions[name] = subset
    dataset_sha256 = reference_frame_sha256(ordered)
    split_payload = {
        "dataset_sha256": dataset_sha256,
        "seed_sequence": [seed_value, 1],
        "partitions": metadata,
    }
    split_sha256 = hashlib.sha256(
        json.dumps(split_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema_version": 1,
        "source_type": SOURCE_TYPE,
        "dataset_sha256": dataset_sha256,
        "seed_sequence": [seed_value, 1],
        "split_sha256": split_sha256,
        "partitions": metadata,
    }
    return ReferenceSplit(
        partitions["train"],
        partitions["validation"],
        partitions["test"],
        manifest,
    )


def reference_data_audit(frame: pd.DataFrame) -> dict[str, Any]:
    _validate_reference_frame(frame, exact_count=False)
    return {
        "row_count": len(frame),
        "source_type": SOURCE_TYPE,
        "formula": _FORMULA,
        "error_bounds": [-8.0, 8.0],
        "outdoor_bounds": [-10.0, 40.0],
        "target_bounds": [-100.0, 100.0],
        "dataset_sha256": reference_frame_sha256(frame),
    }


__all__ = [
    "REFERENCE_COUNT",
    "ReferenceSplit",
    "SOURCE_TYPE",
    "expert_policy",
    "generate_reference_data",
    "generate_optimisation_reference_split",
    "optimisation_reference_identity",
    "reference_data_audit",
    "reference_frame_sha256",
    "split_reference_data",
]
