"""Extensible command registry for Task 1 operations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from .climate import ClimateSource, DAILY_VARIABLES, EXPECTED_UNITS, build_grid_manifest, fetch_climate_table, join_climate
from .cohort import atomic_write_csv, build_transitions, cohort_audit
from .config import config_sha256, load_config
from .provenance import (
    SOURCE_TREE_CONTRACT,
    FrozenJSONConflictError,
    atomic_write_json,
    atomic_write_frozen_json,
    file_md5,
    json_values_equal,
    remove_frozen_json_if_equal,
    source_tree_sha256,
)
from .source import load_glo_attributes, validate_glo_source
from .splits import (
    FrozenSplitError,
    build_split_manifest,
    unseen_lake_audit,
    write_split_manifest,
)

Command = Callable[[argparse.Namespace], int]
COMMANDS: dict[str, Command] = {}


def command(name: str) -> Callable[[Command], Command]:
    """Register a command handler, keeping the command surface extensible."""

    def register(handler: Command) -> Command:
        if name in COMMANDS:
            raise ValueError(f"command already registered: {name}")
        COMMANDS[name] = handler
        return handler

    return register


@command("source-audit")
def source_audit(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    source_md5 = file_md5(config.source_path)
    if source_md5 != config.source_expected_md5:
        raise RuntimeError(f"source MD5 mismatch: expected {config.source_expected_md5}, got {source_md5}")
    audit = validate_glo_source(load_glo_attributes(config.source_path, table=config.source_table))
    print(json.dumps({"source_md5": source_md5, **audit}, sort_keys=True))
    return 0


@command("build-cohort")
def build_cohort(args: argparse.Namespace) -> int:
    """Construct all-lake and primary baseline-area transition cohorts."""

    config = load_config(Path(args.config))
    source_md5 = file_md5(config.source_path)
    if source_md5 != config.source_expected_md5:
        raise RuntimeError("source MD5 mismatch")
    annual = load_glo_attributes(config.source_path, table=config.source_table)
    validate_glo_source(annual)
    nepal = annual.loc[annual["COUNTRY"].eq("Nepal")].copy()
    all_transitions = build_transitions(nepal, min_area=0.0)
    primary_cohort = build_transitions(nepal, min_area=config.primary_minimum_area)
    all_path = Path("data/processed/task1_all_transitions.csv")
    primary_path = Path("data/processed/task1_primary_cohort.csv")
    atomic_write_csv(all_transitions, all_path)
    atomic_write_csv(primary_cohort, primary_path)
    audit = {"source_md5": source_md5, "all_transitions": cohort_audit(all_transitions), "primary_cohort": cohort_audit(primary_cohort), "outputs": {"all_transitions_csv": all_path.as_posix(), "primary_cohort_csv": primary_path.as_posix()}}
    atomic_write_json(Path("artifacts/task1/cohort_audit.json"), audit)
    print(json.dumps(audit, sort_keys=True))
    return 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_BASELINE_INPUT_PATHS = {
    "cohort_checkpoint": Path("artifacts/checkpoints/task1_cohort.json"),
    "climate_checkpoint": Path("artifacts/checkpoints/task1_climate.json"),
    "split_checkpoint": Path("artifacts/checkpoints/task1_splits.json"),
    "cohort_audit": Path("artifacts/task1/cohort_audit.json"),
    "climate_fetch_audit": Path("artifacts/task1/climate_fetch_audit.json"),
    "climate_join_audit": Path("artifacts/task1/climate_audit.json"),
    "split_audit": Path("artifacts/task1/split_audit.json"),
    "all_cohort": Path("data/processed/task1_all_transitions.csv"),
    "primary_cohort": Path("data/processed/task1_primary_cohort.csv"),
    "climate": Path("data/processed/task1_climate.csv"),
    "all_joined_climate": Path(
        "data/processed/task1_all_transitions_climate.csv"
    ),
    "primary_joined_climate": Path(
        "data/processed/task1_primary_cohort_climate.csv"
    ),
    "split_manifest": Path("data/processed/task1_split_manifest.csv"),
}


def _capture_baseline_input_hashes(config_path: Path) -> dict[str, str]:
    paths = {"config_file": Path(config_path), **_BASELINE_INPUT_PATHS}
    return {name: _sha256(path) for name, path in paths.items()}


def _assert_baseline_inputs_unchanged(
    expected: dict[str, str], observed: dict[str, str], phase: str
) -> None:
    changed = sorted(
        name
        for name in set(expected) | set(observed)
        if expected.get(name) != observed.get(name)
    )
    if changed:
        raise RuntimeError(
            f"Task 5 upstream inputs changed during {phase}: {changed}"
        )


def _write_frozen_json(path: Path, value: dict[str, object]) -> str:
    """Create a frozen JSON sidecar, allowing only a value-identical rerun."""

    try:
        return atomic_write_frozen_json(path, value)
    except FrozenJSONConflictError as error:
        raise FrozenSplitError(str(error)) from error


def _climate_options(config: object) -> dict[str, object]:
    return {"endpoint": config.climate_endpoint, "timezone": config.climate_timezone, "cell_selection": config.climate_cell_selection, "elevation": config.climate_elevation}


def _climate_sources(config: object) -> tuple[ClimateSource, ClimateSource]:
    return (
        ClimateSource("temperature", config.climate_temperature_model, config.climate_temperature_daily_variables, config.climate_temperature_cache_directory, config.climate_temperature_resolution),
        ClimateSource("hydro", config.climate_hydro_model, config.climate_hydro_daily_variables, config.climate_hydro_cache_directory, config.climate_hydro_resolution),
    )

@command("fetch-climate")
def fetch_climate(args: argparse.Namespace) -> int:
    """Fetch and validate ERA5-Land cells for the complete all-lake transition grid."""

    config = load_config(Path(args.config))
    all_path = Path("data/processed/task1_all_transitions.csv")
    transitions = pd.read_csv(all_path)
    full_manifest = build_grid_manifest(transitions)
    climate, request_hashes = fetch_climate_table(
        transitions,
        start_date=config.climate_start_date,
        end_date=config.climate_end_date,
        cache_dir=Path("."),
        batch_size=config.climate_batch_size,
        limit_cells=args.limit_cells,
        request_options=_climate_options(config),
        sources=_climate_sources(config),
    )
    climate_path = Path("data/processed/task1_climate.csv")
    atomic_write_csv(climate, climate_path)
    fetched_cells = build_grid_manifest(transitions).iloc[: args.limit_cells] if args.limit_cells is not None else full_manifest
    audit = {
        "config_sha256": config_sha256(config),
        "endpoint": config.climate_endpoint,
        "sources": {
            "temperature": {"model": config.climate_temperature_model, "daily_variables": list(config.climate_temperature_daily_variables), "cache_directory": config.climate_temperature_cache_directory, "resolution_note": "ERA5-Land temperature source"},
            "hydro": {"model": config.climate_hydro_model, "daily_variables": list(config.climate_hydro_daily_variables), "cache_directory": config.climate_hydro_cache_directory, "resolution_note": "ERA5 hydro source; coarser than ERA5-Land"},
        },
        "units": EXPECTED_UNITS,
        "predictor_window": {"start_date": config.climate_start_date, "end_date": config.climate_end_date, "rule": "base year t uses 1 Dec t-1 through 30 Nov t"},
        "full_manifest_cell_count": int(len(full_manifest)),
        "fetched_cell_count": int(len(fetched_cells)),
        "annual_climate_row_count": int(len(climate)),
        "request_hashes": request_hashes,
        "output": climate_path.as_posix(),
        "output_sha256": _sha256(climate_path),
    }
    atomic_write_json(Path("artifacts/task1/climate_fetch_audit.json"), audit)
    print(json.dumps(audit, sort_keys=True))
    return 0


@command("join-climate")
def join_climate_command(args: argparse.Namespace) -> int:
    """Join validated climate features onto both all and primary cohorts atomically."""

    config = load_config(Path(args.config))
    all_transitions = pd.read_csv("data/processed/task1_all_transitions.csv")
    primary_cohort = pd.read_csv("data/processed/task1_primary_cohort.csv")
    climate_path = Path("data/processed/task1_climate.csv")
    climate = pd.read_csv(climate_path)
    all_joined = join_climate(all_transitions, climate)
    primary_joined = join_climate(primary_cohort, climate)
    all_output = Path("data/processed/task1_all_transitions_climate.csv")
    primary_output = Path("data/processed/task1_primary_cohort_climate.csv")
    atomic_write_csv(all_joined, all_output)
    atomic_write_csv(primary_joined, primary_output)
    multiplicity = all_joined.groupby(["grid_lat", "grid_lon"], sort=True).size()
    fetch_audit_path = Path("artifacts/task1/climate_fetch_audit.json")
    fetch_audit = json.loads(fetch_audit_path.read_text(encoding="utf-8")) if fetch_audit_path.is_file() else {}
    audit = {
        "config_sha256": config_sha256(config),
        "source_citation": "Composite: ERA5-Land temperature and ERA5 precipitation/snowfall, accessed through the Open-Meteo Historical Weather API archive endpoint; ERA5 hydro is coarser resolution.",
        "units": EXPECTED_UNITS,
        "grid_cell_counts": {"all_cohort": int(len(build_grid_manifest(all_transitions))), "primary_cohort": int(len(build_grid_manifest(primary_cohort)))},
        "shared_cell_multiplicity": {"max_transitions_per_cell": int(multiplicity.max()), "cells_with_multiple_transitions": int(multiplicity.gt(1).sum())},
        "request_hashes": fetch_audit.get("request_hashes", []),
        "row_counts": {"all_input": int(len(all_transitions)), "all_joined": int(len(all_joined)), "primary_input": int(len(primary_cohort)), "primary_joined": int(len(primary_joined)), "climate_cell_year_rows": int(len(climate))},
        "outputs": {"all_climate_csv": all_output.as_posix(), "primary_climate_csv": primary_output.as_posix()},
    }
    audit_path = Path("artifacts/task1/climate_audit.json")
    atomic_write_json(audit_path, audit)
    checkpoint = {
        "commands": {"fetch_climate": [".venv\\Scripts\\python.exe", "-m", "src.task1.cli", "fetch-climate", "--config", str(args.config)], "join_climate": [".venv\\Scripts\\python.exe", "-m", "src.task1.cli", "join-climate", "--config", str(args.config)]},
        "commits": "N/A",
        "config_sha256": config_sha256(config),
        "exit_codes": {"fetch_climate": 0, "join_climate": 0},
        "observed_row_counts": audit["row_counts"],
        "sha256": {
            "all_climate_csv": _sha256(all_output),
            "audit_json": _sha256(audit_path),
            "climate_csv": _sha256(climate_path),
            "fetch_audit_json": _sha256(fetch_audit_path),
            "primary_climate_csv": _sha256(primary_output),
            "all_transitions_csv": _sha256(
                Path("data/processed/task1_all_transitions.csv")
            ),
            "primary_cohort_csv": _sha256(
                Path("data/processed/task1_primary_cohort.csv")
            ),
        },
        "src_tree_sha256": source_tree_sha256(Path(".")),
    }
    atomic_write_json(Path("artifacts/checkpoints/task1_climate.json"), checkpoint)
    print(json.dumps(audit, sort_keys=True))
    return 0


@command("freeze-splits")
def freeze_splits(args: argparse.Namespace) -> int:
    """Freeze temporal and geographic row assignments without reading outcomes."""

    config_path = Path(args.config)
    config = load_config(config_path)
    cohort_path = Path("data/processed/task1_primary_cohort.csv")
    columns = ["row_id", "GLO_ID", "base_year", "target_year", "BASIN", "base_area"]
    cohort = pd.read_csv(cohort_path, usecols=columns)
    input_hashes = {
        "cohort_sha256": _sha256(cohort_path),
        "config_file_sha256": _sha256(config_path),
        "config_semantic_sha256": config_sha256(config),
    }
    audit_path = Path("artifacts/task1/split_audit.json")
    if audit_path.is_file():
        prior_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if prior_audit.get("input_hashes") != input_hashes:
            raise FrozenSplitError("refusing split regeneration because frozen input hashes changed")

    manifest = build_split_manifest(
        cohort,
        selection_years=config.selection_validation_years,
        calibration_year=config.frozen_calibration_year,
        final_year=config.target_year,
        unseen_fraction=0.20,
        seed=config.seed,
        input_hashes=input_hashes,
    )
    manifest_path = Path("data/processed/task1_split_manifest.csv")
    write_split_manifest(manifest, manifest_path)
    manifest_sha256 = _sha256(manifest_path)

    protocol_role_counts: dict[str, dict[str, int]] = {}
    for (protocol, role), count in manifest.groupby(["protocol", "role"], sort=True).size().items():
        protocol_role_counts.setdefault(str(protocol), {})[str(role)] = int(count)
    protocol_case_counts = {
        str(protocol): int(count)
        for protocol, count in manifest.groupby("protocol", sort=True)["case"].nunique().items()
    }
    audit: dict[str, object] = {
        "input_hashes": input_hashes,
        "settings": {
            "selection_validation_years": list(config.selection_validation_years),
            "frozen_calibration_year": config.frozen_calibration_year,
            "final_target_year": config.target_year,
            "unseen_lake_fraction": 0.20,
            "seed": config.seed,
            "leave_one_basin_out_cases": ["Gandaki", "Karnali", "Koshi"],
        },
        "construction_contract": {
            "columns_read_from_cohort": columns,
            "outcomes_or_model_performance_read": False,
            "unseen_stratification_record": "earliest development-only base-year record per lake",
            "unseen_strata": "BASIN crossed with global development-only base-area quartile",
            "lobo_excluded_features": ["BASIN"],
        },
        "cohort_row_count": int(len(cohort)),
        "cohort_unique_row_id_count": int(cohort["row_id"].nunique()),
        "manifest_row_count": int(len(manifest)),
        "manifest_unique_referenced_row_id_count": int(manifest["row_id"].nunique()),
        "protocol_role_counts": protocol_role_counts,
        "protocol_case_counts": protocol_case_counts,
        "unseen_lake": unseen_lake_audit(cohort, 0.20, config.seed),
        "output": manifest_path.as_posix(),
        "manifest_sha256": manifest_sha256,
    }
    _write_frozen_json(audit_path, audit)
    checkpoint = {
        "schema_version": 1,
        "kind": "task1-split-artifact-identity",
        "config_sha256": input_hashes["config_semantic_sha256"],
        "input_hashes": input_hashes,
        "observed_row_counts": {
            "cohort_rows": audit["cohort_row_count"],
            "cohort_unique_rows": audit["cohort_unique_row_id_count"],
            "manifest_rows": audit["manifest_row_count"],
            "unique_referenced_rows": audit[
                "manifest_unique_referenced_row_id_count"
            ],
        },
        "sha256": {
            "audit_json": _sha256(audit_path),
            "manifest_csv": manifest_sha256,
        },
        "source_tree_contract": SOURCE_TREE_CONTRACT,
        "src_tree_sha256": source_tree_sha256(Path(".")),
    }
    _write_frozen_json(Path("artifacts/checkpoints/task1_splits.json"), checkpoint)
    print(json.dumps(audit, sort_keys=True))
    return 0


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _load_verified_split_manifest(
    manifest_path: Path = Path("data/processed/task1_split_manifest.csv"),
    checkpoint_path: Path = Path("artifacts/checkpoints/task1_splits.json"),
    audit_path: Path = Path("artifacts/task1/split_audit.json"),
) -> pd.DataFrame:
    """Load the manifest only after its frozen artifact identity is proven."""

    manifest_path = Path(manifest_path)
    checkpoint_path = Path(checkpoint_path)
    audit_path = Path(audit_path)
    if not checkpoint_path.is_file():
        raise RuntimeError(f"split checkpoint is missing: {checkpoint_path}")
    try:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"split checkpoint is unreadable: {error}") from error
    if not isinstance(checkpoint, dict):
        raise RuntimeError("split checkpoint root must be an object")
    expected_checkpoint_keys = {
        "config_sha256",
        "input_hashes",
        "kind",
        "observed_row_counts",
        "schema_version",
        "sha256",
        "source_tree_contract",
        "src_tree_sha256",
    }
    if set(checkpoint) != expected_checkpoint_keys:
        raise RuntimeError("split checkpoint schema is invalid")
    if (
        type(checkpoint.get("schema_version")) is not int
        or checkpoint.get("schema_version") != 1
        or checkpoint.get("kind") != "task1-split-artifact-identity"
    ):
        raise RuntimeError("split checkpoint schema identity is invalid")
    if checkpoint.get("source_tree_contract") != SOURCE_TREE_CONTRACT:
        raise RuntimeError("split checkpoint source-tree contract is invalid")
    if not _is_sha256(checkpoint.get("config_sha256")) or not _is_sha256(
        checkpoint.get("src_tree_sha256")
    ):
        raise RuntimeError("split checkpoint identity hashes are invalid")
    input_hashes = checkpoint.get("input_hashes", {})
    expected_input_keys = {
        "cohort_sha256",
        "config_file_sha256",
        "config_semantic_sha256",
    }
    if (
        not isinstance(input_hashes, dict)
        or set(input_hashes) != expected_input_keys
        or not all(_is_sha256(value) for value in input_hashes.values())
        or input_hashes.get("config_semantic_sha256")
        != checkpoint.get("config_sha256")
    ):
        raise RuntimeError("split checkpoint input identity is invalid")
    output_hashes = checkpoint.get("sha256", {})
    if (
        not isinstance(output_hashes, dict)
        or set(output_hashes) != {"audit_json", "manifest_csv"}
        or not all(_is_sha256(value) for value in output_hashes.values())
    ):
        raise RuntimeError("split checkpoint output hashes are invalid")
    recorded_manifest = output_hashes["manifest_csv"]
    recorded_audit = output_hashes["audit_json"]
    if not manifest_path.is_file():
        raise RuntimeError(f"split manifest is missing: {manifest_path}")
    current_manifest = _sha256(manifest_path)
    if current_manifest != recorded_manifest:
        raise RuntimeError(
            "split manifest SHA-256 mismatch: "
            f"expected {recorded_manifest}, observed {current_manifest}"
        )
    if not audit_path.is_file():
        raise RuntimeError(f"split audit is missing: {audit_path}")
    current_audit = _sha256(audit_path)
    if current_audit != recorded_audit:
        raise RuntimeError(
            "split audit SHA-256 mismatch: "
            f"expected {recorded_audit}, observed {current_audit}"
        )
    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"split audit is unreadable: {error}") from error
    if (
        not isinstance(audit, dict)
        or audit.get("input_hashes") != input_hashes
        or audit.get("manifest_sha256") != recorded_manifest
    ):
        raise RuntimeError("split audit identity differs from checkpoint")
    manifest = pd.read_csv(
        manifest_path,
        usecols=["protocol", "case", "row_id", "role", "target_year"],
    )
    counts = checkpoint.get("observed_row_counts", {})
    expected_count_keys = {
        "cohort_rows",
        "cohort_unique_rows",
        "manifest_rows",
        "unique_referenced_rows",
    }
    if (
        not isinstance(counts, dict)
        or set(counts) != expected_count_keys
        or not all(type(value) is int and value >= 0 for value in counts.values())
        or counts.get("cohort_rows") != audit.get("cohort_row_count")
        or counts.get("cohort_unique_rows")
        != audit.get("cohort_unique_row_id_count")
        or counts.get("manifest_rows") != len(manifest)
        or counts.get("unique_referenced_rows") != manifest["row_id"].nunique()
    ):
        raise RuntimeError("split artifact counts differ from checkpoint")
    return manifest


def _load_baseline_smoke_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read only rows assigned to the 2020 smoke fold.

    Outcome cells are extracted only for fit rows. Validation and every later
    row have no outcome value accessed by this loader.
    """

    from .preprocess import feature_spec

    manifest = _load_verified_split_manifest()
    assignments = manifest.loc[
        manifest["protocol"].eq("rolling_origin")
        & manifest["case"].eq("target_2020")
        & manifest["role"].isin(["fit", "validation"])
    ].copy()
    if assignments.empty or assignments["row_id"].duplicated().any():
        raise RuntimeError("2020 smoke assignments are missing or duplicated")
    role_by_id = dict(zip(assignments["row_id"], assignments["role"], strict=True))
    spec = feature_spec("history")
    feature_columns = list(spec.columns)
    required = [
        "row_id",
        "target_year",
        *feature_columns,
        "log_ratio",
        "expansion",
    ]
    source_path = Path("data/processed/task1_primary_cohort_climate.csv")
    records: list[dict[str, object]] = []
    with source_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration as error:
            raise RuntimeError("joined primary climate table is empty") from error
        missing = sorted(set(required) - set(header))
        if missing:
            raise RuntimeError(f"joined primary climate table lacks columns: {missing}")
        indexes = {column: header.index(column) for column in required}
        for row in reader:
            row_id = row[indexes["row_id"]]
            role = role_by_id.get(row_id)
            if role is None:
                continue
            record: dict[str, object] = {
                "row_id": row_id,
                "target_year": row[indexes["target_year"]],
            }
            for column in feature_columns:
                record[column] = row[indexes[column]]
            if role == "fit":
                record["log_ratio"] = row[indexes["log_ratio"]]
                record["expansion"] = row[indexes["expansion"]]
            else:
                record["log_ratio"] = float("nan")
                record["expansion"] = float("nan")
            record["role"] = role
            records.append(record)
    selected = pd.DataFrame.from_records(records)
    if set(selected["row_id"]) != set(assignments["row_id"]):
        raise RuntimeError("2020 smoke row IDs do not resolve exactly to joined cohort")
    numeric = ["target_year", *feature_columns, "log_ratio", "expansion"]
    for column in numeric:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")
    train = selected.loc[selected["role"].eq("fit")].drop(columns="role")
    validation = selected.loc[selected["role"].eq("validation")].drop(columns="role")
    if (
        train.empty
        or validation.empty
        or not train["target_year"].lt(2020).all()
        or not validation["target_year"].eq(2020).all()
    ):
        raise RuntimeError("2020 smoke chronology is invalid")
    return train.reset_index(drop=True), validation.reset_index(drop=True)


@command("baseline-smoke")
def baseline_smoke(args: argparse.Namespace) -> int:
    """Write prediction-only 2020 smoke evidence after the complete climate gate."""

    from .models.baselines import (
        fit_classifier_baseline,
        fit_regression_baseline,
    )
    from .preprocess import assert_complete_joined_climate, feature_spec

    config_path = Path(args.config)
    config_file_sha256 = _sha256(config_path)
    config = load_config(config_path)
    if _sha256(config_path) != config_file_sha256:
        raise RuntimeError("Task 5 config changed during config loading")
    climate_gate = assert_complete_joined_climate()
    captured_inputs = _capture_baseline_input_hashes(config_path)
    if captured_inputs["config_file"] != config_file_sha256:
        raise RuntimeError("Task 5 config changed during climate verification")
    climate_gate = assert_complete_joined_climate()
    _assert_baseline_inputs_unchanged(
        captured_inputs,
        _capture_baseline_input_hashes(config_path),
        "climate verification",
    )
    train, validation = _load_baseline_smoke_rows()
    _assert_baseline_inputs_unchanged(
        captured_inputs,
        _capture_baseline_input_hashes(config_path),
        "input validation",
    )
    spec = feature_spec("history")
    regression = {
        name: fit_regression_baseline(
            name,
            train,
            validation,
            spec=spec,
            config=config,
            candidate_id=(
                config.xgboost.candidates[0].id if name == "xgboost" else None
            ),
        )
        for name in ("persistence", "previous_change", "ridge", "xgboost")
    }
    classification = {
        name: fit_classifier_baseline(
            name, train, validation, spec=spec, config=config
        )
        for name in ("prevalence", "logistic")
    }
    artifact = {
        "climate_gate": climate_gate,
        "feature_group": "history",
        "fit_target_years": sorted(int(value) for value in train["target_year"].unique()),
        "validation_target_year": 2020,
        "row_ids": list(regression["persistence"].row_ids),
        "regression_predictions": {
            name: result.predictions.tolist() for name, result in regression.items()
        },
        "classification_probabilities": {
            name: result.probabilities.tolist()
            for name, result in classification.items()
        },
        "xgboost_metadata": dict(regression["xgboost"].metadata),
        "outcomes_or_metrics_written": False,
    }
    _assert_baseline_inputs_unchanged(
        captured_inputs,
        _capture_baseline_input_hashes(config_path),
        "model fitting",
    )
    output_path = Path("artifacts/task1/task5_baseline_smoke.json")
    _write_frozen_json(output_path, artifact)
    _assert_baseline_inputs_unchanged(
        captured_inputs,
        _capture_baseline_input_hashes(config_path),
        "artifact promotion",
    )
    checkpoint = {
        "commands": {
            "baseline_smoke": [
                ".venv\\Scripts\\python.exe",
                "-m",
                "src.task1.cli",
                "baseline-smoke",
                "--config",
                str(args.config),
            ]
        },
        "commits": "N/A",
        "config_sha256": config_sha256(config),
        "exit_codes": {"baseline_smoke": 0},
        "input_sha256": captured_inputs,
        "output_sha256": _sha256(output_path),
        "src_tree_sha256": source_tree_sha256(Path(".")),
    }
    _assert_baseline_inputs_unchanged(
        captured_inputs,
        _capture_baseline_input_hashes(config_path),
        "checkpoint promotion",
    )
    checkpoint_path = Path("artifacts/checkpoints/task1_baselines.json")
    checkpoint_status = _write_frozen_json(checkpoint_path, checkpoint)
    try:
        _assert_baseline_inputs_unchanged(
            captured_inputs,
            _capture_baseline_input_hashes(config_path),
            "checkpoint publication",
        )
    except RuntimeError as error:
        if checkpoint_status == "created" and not remove_frozen_json_if_equal(
            checkpoint_path, checkpoint
        ):
            raise RuntimeError(
                f"{error}; unable to invalidate the just-created checkpoint; "
                f"target survives={checkpoint_path.is_file()}"
            ) from error
        raise
    print(json.dumps(artifact, sort_keys=True))
    return 0


def _task8_result(result: object) -> int:
    print(
        json.dumps(
            {
                "run_directory": result.run_directory.as_posix(),
                "status": result.status,
                "manifest_sha256": result.manifest_sha256,
                "identity_sha256": result.identity_sha256,
            },
            sort_keys=True,
        )
    )
    return 0


def _task8_engine(
    args: argparse.Namespace, config: object, config_path: Path
) -> object:
    explicit = getattr(args, "engine", None)
    if explicit is not None:
        return explicit
    from .experiments import build_default_engine

    return build_default_engine(
        config,
        config_path=config_path,
        workspace=Path(args.workspace),
    )


def _task8_development_run(args: argparse.Namespace) -> Path:
    explicit = getattr(args, "run_dir", None)
    if explicit is not None:
        return Path(explicit)
    root = Path(args.workspace) / "artifacts" / "task1" / "development"
    candidates = tuple(
        sorted(
            path.parent
            for path in root.glob("*/manifest.json")
            if path.parent.is_dir() and _is_sha256(path.parent.name)
        )
    )
    if len(candidates) != 1:
        raise RuntimeError(
            "calibrate requires exactly one complete development run; "
            "pass --run-dir when discovery is ambiguous"
        )
    return candidates[0]


@command("run-development")
def run_development_command(args: argparse.Namespace) -> int:
    from .experiments import run_development

    config_path = Path(args.config)
    config = load_config(config_path)
    return _task8_result(
        run_development(
            config,
            engine=_task8_engine(args, config, config_path),
            workspace=Path(args.workspace),
            config_path=config_path,
        )
    )


@command("calibrate")
def calibrate_command(args: argparse.Namespace) -> int:
    from .experiments import fit_development_calibration

    config_path = Path(args.config)
    config = load_config(config_path)
    run_dir = _task8_development_run(args)
    return _task8_result(
        fit_development_calibration(
            run_dir,
            config=config,
            engine=_task8_engine(args, config, config_path),
            workspace=Path(args.workspace),
            config_path=config_path,
        )
    )


@command("run-final")
def run_final_command(args: argparse.Namespace) -> int:
    from .experiments import _final_lifecycle_lock, _run_final_2024_locked

    config_path = Path(args.config)
    workspace = Path(args.workspace)
    with _final_lifecycle_lock(workspace):
        config = load_config(config_path)
        result = _run_final_2024_locked(
            config,
            Path(args.calibration_dir),
            engine=_task8_engine(args, config, config_path),
            workspace=workspace,
            config_path=config_path,
            authorization_path=Path(args.authorization),
        )
        return _task8_result(result)


def _refuse_incompatible_final_state(workspace: Path) -> None:
    root = Path(workspace) / "artifacts" / "task1"
    incompatible = (
        root / "final_2024_outcome_open_attempt.json",
        root / "final_2024_outcome_open_claim.json",
        root / ".final_2024.staging",
        root / "final_2024",
    )
    present = [path for path in incompatible if path.exists()]
    if present:
        raise RuntimeError(
            "incompatible final state exists: "
            + ", ".join(path.as_posix() for path in present)
        )
    target = root / "final_2024_authorization.json"
    residues = sorted(root.glob(f".{target.name}.*.part"))
    if residues:
        raise RuntimeError(
            "owned final authorization temporary residue requires operator review: "
            + ", ".join(path.as_posix() for path in residues)
        )


@command("prepare-final")
def prepare_final_command(args: argparse.Namespace) -> int:
    from .experiments import (
        _final_lifecycle_lock,
        _load_json_no_duplicates,
        build_default_engine,
        build_final_authorization,
    )

    workspace = Path(args.workspace)
    target = workspace / "artifacts" / "task1" / "final_2024_authorization.json"
    config_path = Path(args.config)
    with _final_lifecycle_lock(workspace):
        _refuse_incompatible_final_state(workspace)
        if target.exists():
            try:
                _load_json_no_duplicates(target)
            except (RuntimeError, ValueError) as error:
                raise RuntimeError(
                    f"existing final authorization is unreadable: {error}"
                ) from error
        config = load_config(config_path)
        engine = build_default_engine(
            config, config_path=config_path, workspace=workspace
        )
        authorization = build_final_authorization(
            config,
            Path(args.development_dir),
            Path(args.calibration_dir),
            engine,
            config_path=config_path,
            approval_scope=args.approval_scope,
        )
        expected_source = authorization.get("source_tree_sha256")
        if source_tree_sha256(workspace) != expected_source:
            raise RuntimeError(
                "final authorization source identity changed before publication"
            )

        status: str | None = None
        try:
            status = atomic_write_frozen_json(target, authorization)
            try:
                stored = _load_json_no_duplicates(target)
            except (RuntimeError, ValueError) as error:
                raise RuntimeError(
                    f"stored final authorization is unreadable: {error}"
                ) from error
            if not json_values_equal(stored, authorization):
                raise RuntimeError(
                    "stored final authorization differs from the constructed value"
                )
            authorization_sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
            if source_tree_sha256(workspace) != expected_source:
                raise RuntimeError(
                    "final authorization source identity changed after publication"
                )
        except BaseException as error:
            if status == "created":
                try:
                    removed = remove_frozen_json_if_equal(target, authorization)
                except BaseException as cleanup_error:
                    raise RuntimeError(
                        f"{error}; invalidation failed and target survives={target.is_file()}: "
                        f"{cleanup_error}"
                    ) from cleanup_error
                if not removed:
                    raise RuntimeError(
                        f"{error}; unable to invalidate the just-created authorization; "
                        f"target survives={target.is_file()}"
                    ) from error
            raise

        print(
            json.dumps(
                {
                    "authorization_path": (
                        "artifacts/task1/final_2024_authorization.json"
                    ),
                    "authorization_sha256": authorization_sha256,
                    "status": status,
                },
                sort_keys=True,
            )
        )
        return 0


@command("run-geographic")
def run_geographic_command(args: argparse.Namespace) -> int:
    from .experiments import run_geographic_cases

    config_path = Path(args.config)
    config = load_config(config_path)
    return _task8_result(
        run_geographic_cases(
            config,
            engine=_task8_engine(args, config, config_path),
            workspace=Path(args.workspace),
            config_path=config_path,
        )
    )


@command("run-ablations")
def run_ablations_command(args: argparse.Namespace) -> int:
    from .experiments import run_ablations

    config_path = Path(args.config)
    config = load_config(config_path)
    return _task8_result(
        run_ablations(
            config,
            engine=_task8_engine(args, config, config_path),
            workspace=Path(args.workspace),
            config_path=config_path,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Task 1 glacial-lake coursework commands")
    subcommands = parser.add_subparsers(dest="command", required=True)
    command_help = (
        ("source-audit", "verify and audit the raw GLO GeoPackage"),
        ("build-cohort", "build leakage-safe annual transition cohorts"),
        ("fetch-climate", "fetch validated cached ERA5-Land climate"),
        ("join-climate", "join ERA5-Land climate onto both cohorts"),
        ("freeze-splits", "freeze temporal and geographic split manifests"),
        ("baseline-smoke", "write gated 2020 baseline prediction smoke evidence"),
        ("run-development", "run frozen 2020-2022 development selection"),
        ("calibrate", "fit exact-2023 development calibration"),
        ("prepare-final", "prepare one fixed sealed-2024 authorization"),
        ("run-final", "run one authorised sealed 2024 evaluation"),
        ("run-geographic", "run development-only geographic cases"),
        ("run-ablations", "run development-only ablations"),
    )
    for name, help_text in command_help:
        child = subcommands.add_parser(name, help=help_text)
        child.add_argument(
            "--config",
            default="configs/task1.yaml",
            help="path to Task 1 YAML config",
        )
        if name == "fetch-climate":
            child.add_argument(
                "--limit-cells",
                type=int,
                default=None,
                help="fetch only the first sorted grid cells for a probe",
            )
        if name in {
            "run-development",
            "calibrate",
            "prepare-final",
            "run-final",
            "run-geographic",
            "run-ablations",
        }:
            child.add_argument(
                "--workspace",
                default=".",
                help="workspace containing Task 1 run artifacts",
            )
        if name == "calibrate":
            child.add_argument("--run-dir")
        if name == "prepare-final":
            child.add_argument("--development-dir", required=True)
            child.add_argument("--calibration-dir", required=True)
            child.add_argument("--approval-scope", required=True)
        if name == "run-final":
            child.add_argument("--calibration-dir", required=True)
            child.add_argument("--authorization", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
