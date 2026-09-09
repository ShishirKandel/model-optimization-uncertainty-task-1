"""One-time held-test finalisation for the selected fuzzy logic controller.

The optimisation stage deliberately never materialises held targets: it computes the
held row positions but only evaluates the expert policy on the train and validation
positions, so no held label existed anywhere while the controller was being selected.
This module is what finally computes them, and it is kept OUT of
``FLC_OPTIMISATION_SOURCE_PATHS`` on purpose. That allowlist is the frozen identity of
the code that produced the selection; adding the finaliser to it would change the
recorded optimisation identity and invalidate the published selection manifest. The
finaliser therefore records its own separate source identity alongside it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from task2.artifacts import canonical_json_sha256, publish_json_once, sha256_file
from task2.config import Task2Config, canonical_config_hash, manual_parameters
from task2.flc import MamdaniFLC
from task2.flc_genome import GENOME_LENGTH, decode_genome, encode_parameters, repair_genome
from task2.flc_optimisation import (
    FLC_OPTIMISATION_SOURCE_PATHS,
    _source_manifest,
    high_resolution_feasibility,
)
from task2.reference_data import (
    REFERENCE_COLUMNS,
    REFERENCE_COUNT,
    SOURCE_TYPE,
    _as_nonnegative_seed,
    _optimisation_reference_plan,
    _reference_frame_sha256_unchecked,
    _sample_ids_sha256,
    expert_policy,
)

HELD_ROWS = 240
HELD_SPLIT_NAME = "test"

#: Files hashed into the finaliser identity. This tuple must stay disjoint from
#: ``FLC_OPTIMISATION_SOURCE_PATHS`` so that finalising cannot perturb the frozen
#: identity of the optimisation run it consumes.
FLC_FINALISATION_SOURCE_PATHS = (
    "src/task2/cli.py",
    "src/task2/flc_finalisation.py",
)


def _held_positions(split_seed: int) -> np.ndarray:
    """Return the held positions, reproducing the optimisation permutation exactly."""

    split_seed_value = _as_nonnegative_seed(split_seed)
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([split_seed_value, 1]))
    )
    permutation = rng.permutation(REFERENCE_COUNT)
    return permutation[960:]


def generate_held_reference_partition(
    count: int,
    lhs_seed: int,
    split_seed: int,
) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    """Materialise the sealed held partition, computing its targets for the first time."""

    values, sample_ids, _identity, positions = _optimisation_reference_plan(
        count, lhs_seed, split_seed
    )
    held_positions = _held_positions(split_seed)
    if len(held_positions) != HELD_ROWS:
        raise RuntimeError("held partition must contain exactly 240 rows")
    used = np.concatenate((positions["train"], positions["validation"]))
    if np.intersect1d(held_positions, used).size:
        raise RuntimeError("held positions overlap the optimisation partitions")

    held_values = values[held_positions]
    held_ids = sample_ids[held_positions]
    targets = expert_policy(held_values[:, 0], held_values[:, 1])
    frame = pd.DataFrame(
        {
            "sample_id": pd.Series(held_ids, dtype="string"),
            "error": pd.Series(held_values[:, 0], dtype="float64"),
            "outdoor": pd.Series(held_values[:, 1], dtype="float64"),
            "target_command": pd.Series(targets, dtype="float64"),
            "source_type": pd.Series([SOURCE_TYPE] * HELD_ROWS, dtype="string"),
        },
        columns=REFERENCE_COLUMNS,
    )
    manifest = {
        "count": HELD_ROWS,
        "split": HELD_SPLIT_NAME,
        "sample_ids_sha256": _sample_ids_sha256(held_ids),
        "frame_sha256": _reference_frame_sha256_unchecked(frame),
    }
    frame["split"] = pd.Series([HELD_SPLIT_NAME] * HELD_ROWS, dtype="string")
    return frame, manifest


def _held_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("held data must be a pandas DataFrame")
    required = (
        "sample_id",
        "error",
        "outdoor",
        "target_command",
        "source_type",
        "split",
    )
    if tuple(frame.columns) != required:
        raise ValueError("held data columns must exactly match the frozen split schema")
    if len(frame) != HELD_ROWS:
        raise ValueError("held metric requires exactly 240 rows")
    sample_ids = frame["sample_id"]
    if sample_ids.isna().any() or not sample_ids.is_unique:
        raise ValueError("held sample_id values must be non-null and unique")
    if frame["split"].isna().any() or set(frame["split"].astype(str)) != {
        HELD_SPLIT_NAME
    }:
        raise ValueError("held metric accepts only held test split rows")
    if frame["source_type"].isna().any() or set(frame["source_type"].astype(str)) != {
        SOURCE_TYPE
    }:
        raise ValueError(f"held source_type must be {SOURCE_TYPE!r}")
    ordered = frame.sort_values("sample_id", kind="stable")
    numeric = ordered[["error", "outdoor", "target_command"]].to_numpy(
        dtype=np.float64, copy=True
    )
    if not np.isfinite(numeric).all():
        raise ValueError("held inputs and targets must be finite")
    expected = expert_policy(numeric[:, 0], numeric[:, 1])
    if not np.allclose(numeric[:, 2], expected, rtol=0.0, atol=1e-12):
        raise ValueError("held targets do not match the documented expert policy")
    return numeric[:, 0], numeric[:, 1], numeric[:, 2]


def _repaired(genome: np.ndarray) -> np.ndarray:
    values = np.asarray(genome, dtype=np.float64)
    if values.shape != (GENOME_LENGTH,):
        raise ValueError("held genome must contain exactly 30 genes")
    if not np.isfinite(values).all():
        raise ValueError("held genome must contain only finite values")
    if not np.array_equal(values, repair_genome(values)):
        raise ValueError("held evaluation accepts only genomes already projected by repair")
    return values.copy()


def held_metrics(
    genome: np.ndarray,
    held_frame: pd.DataFrame,
    *,
    template,
) -> dict[str, float | int]:
    """Score one repaired genome on the held partition with no penalties applied."""

    values = _repaired(genome)
    error, outdoor, target = _held_arrays(held_frame)
    predicted = (
        MamdaniFLC(decode_genome(values, template=template))
        .predict(error, outdoor)
        .command
    )
    residual = predicted - target
    return {
        "rows": int(len(target)),
        "rmse": float(np.sqrt(np.mean(np.square(residual), dtype=np.float64))),
        "mae": float(np.mean(np.abs(residual), dtype=np.float64)),
        "max_absolute_error": float(np.max(np.abs(residual))),
        "mean_signed_error": float(np.mean(residual, dtype=np.float64)),
    }


def finaliser_source_manifest(repo_root: str | Path) -> dict[str, Any]:
    """Hash the finaliser's own sources, kept separate from the optimisation identity."""

    overlap = set(FLC_FINALISATION_SOURCE_PATHS) & set(FLC_OPTIMISATION_SOURCE_PATHS)
    if overlap:
        raise RuntimeError(
            f"finaliser sources must not be part of the optimisation identity: {sorted(overlap)}"
        )
    root = Path(repo_root).resolve()
    files: dict[str, dict[str, int | str]] = {}
    for relative in FLC_FINALISATION_SOURCE_PATHS:
        path = root / Path(relative)
        if not path.is_file():
            raise FileNotFoundError(f"finaliser source file is missing: {relative}")
        files[relative] = {"sha256": sha256_file(path), "size": path.stat().st_size}
    inventory = {
        "schema_version": 1,
        "inventory": "task2-flc-finalisation-source",
        "paths": list(FLC_FINALISATION_SOURCE_PATHS),
        "files": files,
    }
    return {**inventory, "source_sha256": canonical_json_sha256(inventory)}


def finalise_flc(
    config: Task2Config,
    *,
    selection_manifest_path: str | Path,
    repo_root: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Open the sealed held partition once and score the selected and manual controllers."""

    if not isinstance(config, Task2Config):
        raise TypeError("config must be a Task2Config instance")
    selection_path = Path(selection_manifest_path)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))

    status = selection.get("held_test_status")
    if status != "sealed_not_accessed":
        raise RuntimeError(
            "finalisation requires a selection whose held_test_status is "
            f"sealed_not_accessed, found {status!r}"
        )

    recorded_source = str(selection["identity"]["source_sha256"])
    live_source = str(_source_manifest(repo_root)["source_sha256"])
    if recorded_source != live_source:
        raise RuntimeError(
            "optimisation source identity changed since selection: "
            f"recorded {recorded_source}, live {live_source}"
        )

    recorded_config = str(selection["identity"]["config_sha256"])
    live_config = canonical_config_hash(config)
    if recorded_config != live_config:
        raise RuntimeError(
            "configuration changed since selection: "
            f"recorded {recorded_config}, live {live_config}"
        )

    template = manual_parameters(config)
    genome = np.asarray(selection["selection"]["genome"], dtype=np.float64)
    manual_genome = repair_genome(encode_parameters(template))

    held_frame, held_manifest = generate_held_reference_partition(
        config.reference_data.count,
        config.seeds.lhs_stream[0],
        config.seeds.split_stream[0],
    )
    if held_manifest["count"] != config.reference_data.test_count:
        raise RuntimeError("held partition size does not match the frozen configuration")

    optimised_scores = held_metrics(genome, held_frame, template=template)
    manual_scores = held_metrics(manual_genome, held_frame, template=template)
    feasibility = high_resolution_feasibility(
        genome, template=template, diagnostics=config.diagnostics
    )

    record: dict[str, Any] = {
        "schema_version": 1,
        "stage": "task2-flc-held-finalisation",
        "held_test_status": "opened_once",
        "upstream": {
            "selection_manifest_sha256": sha256_file(selection_path),
            "selection_identity_sha256": str(selection["identity_sha256"]),
            "selected_seed": int(selection["selection"]["seed"]),
            "selected_generation": int(selection["selection"]["generation"]),
            "validation_rmse": float(selection["selection"]["validation_rmse"]),
        },
        "identity": {
            "optimisation_source_sha256": live_source,
            "finaliser_source_sha256": str(
                finaliser_source_manifest(repo_root)["source_sha256"]
            ),
            "config_sha256": live_config,
        },
        "held_partition": dict(held_manifest),
        "results": {
            "optimised": optimised_scores,
            "manual": manual_scores,
        },
        "improvement": {
            "rmse_absolute": float(manual_scores["rmse"] - optimised_scores["rmse"]),
            "rmse_relative": float(
                (manual_scores["rmse"] - optimised_scores["rmse"]) / manual_scores["rmse"]
            ),
        },
        "safety": {
            "grid_points": feasibility.grid_points,
            "minimum_error_slope": feasibility.minimum_error_slope,
            "maximum_outdoor_slope": feasibility.maximum_outdoor_slope,
            "feasible": feasibility.feasible,
        },
    }
    record["identity_sha256"] = canonical_json_sha256(record)
    publish_json_once(output_path, record)
    return record


__all__ = [
    "FLC_FINALISATION_SOURCE_PATHS",
    "HELD_ROWS",
    "finalise_flc",
    "finaliser_source_manifest",
    "generate_held_reference_partition",
    "held_metrics",
]
