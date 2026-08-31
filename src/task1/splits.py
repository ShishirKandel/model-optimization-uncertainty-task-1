"""Deterministic, leakage-controlled split manifests for Task 1.

Only identifiers, years, basin labels, and base-time areas are needed here.  In
particular, split construction never reads a 2024 outcome or model prediction.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


FINAL_TARGET_YEAR = 2024
CALIBRATION_TARGET_YEAR = 2023
LOBO_BASINS = ("Gandaki", "Karnali", "Koshi")

_COHORT_COLUMNS = ("row_id", "GLO_ID", "base_year", "target_year", "BASIN", "base_area")
_REQUIRED_MANIFEST_COLUMNS = (
    "protocol",
    "case",
    "row_id",
    "role",
    "excluded_features",
)
_MANIFEST_COLUMNS = (
    *_REQUIRED_MANIFEST_COLUMNS,
    "partition",
    "purpose",
    "GLO_ID",
    "base_year",
    "target_year",
    "BASIN",
    "size_quartile",
)


class FrozenSplitError(RuntimeError):
    """Raised when code attempts to mutate an already-frozen split artifact."""


def _validate_cohort(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(_COHORT_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"split cohort missing columns: {missing}")
    cohort = frame.loc[:, _COHORT_COLUMNS].copy()
    if cohort["row_id"].isna().any() or not cohort["row_id"].is_unique:
        raise ValueError("cohort row_id values must be non-null and unique")
    if cohort[["GLO_ID", "BASIN"]].isna().any().any():
        raise ValueError("split identifiers and basin labels must be non-null")
    for column in ("base_year", "target_year", "base_area"):
        values = pd.to_numeric(cohort[column], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"split cohort {column} values must be finite")
        cohort[column] = values
    if cohort["base_area"].le(0).any():
        raise ValueError("split cohort base_area values must be positive")
    if not cohort["target_year"].sub(cohort["base_year"]).eq(1).all():
        raise ValueError("split cohort rows must describe consecutive target years")
    cohort["base_year"] = cohort["base_year"].astype(int)
    cohort["target_year"] = cohort["target_year"].astype(int)
    return cohort


def _manifest_rows(
    rows: pd.DataFrame,
    *,
    protocol: str,
    case: str,
    role: str,
    partition: str,
    purpose: str,
    excluded_features: str = "",
    size_quartile: pd.Series | str = "",
) -> pd.DataFrame:
    result = rows.loc[:, ["row_id", "GLO_ID", "base_year", "target_year", "BASIN"]].copy()
    result.insert(0, "protocol", protocol)
    result.insert(1, "case", case)
    result.insert(3, "role", role)
    result.insert(4, "excluded_features", excluded_features)
    result.insert(5, "partition", partition)
    result.insert(6, "purpose", purpose)
    if isinstance(size_quartile, pd.Series):
        result["size_quartile"] = size_quartile.reindex(rows.index).fillna("").to_numpy()
    else:
        result["size_quartile"] = size_quartile
    return result.loc[:, _MANIFEST_COLUMNS]


def _sort_manifest(frame: pd.DataFrame) -> pd.DataFrame:
    required_missing = sorted(set(_REQUIRED_MANIFEST_COLUMNS) - set(frame.columns))
    if required_missing:
        raise ValueError(f"split manifest missing columns: {required_missing}")
    leading = [column for column in _MANIFEST_COLUMNS if column in frame.columns]
    trailing = sorted(set(frame.columns) - set(leading))
    ordered = frame.loc[:, [*leading, *trailing]].copy()
    sort_columns = [
        column
        for column in ("protocol", "case", "role", "partition", "target_year", "row_id")
        if column in ordered.columns
    ]
    return ordered.sort_values(sort_columns, kind="stable").reset_index(drop=True)


def rolling_origin_split(
    frame: pd.DataFrame, validation_year: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one strict rolling-origin fit/validation pair."""

    cohort = _validate_cohort(frame)
    validation_year = int(validation_year)
    if validation_year >= FINAL_TARGET_YEAR:
        raise ValueError("rolling-origin validation must not open the sealed 2024 target")
    fit = cohort.loc[cohort["target_year"].lt(validation_year)].copy()
    validation = cohort.loc[cohort["target_year"].eq(validation_year)].copy()
    if fit.empty or validation.empty:
        raise ValueError(f"rolling-origin year {validation_year} requires non-empty fit and validation rows")
    if int(fit["target_year"].max()) >= validation_year:
        raise AssertionError("rolling-origin chronology was not strict")
    return fit, validation


def rolling_origin_splits(frame: pd.DataFrame, years: Sequence[int]) -> pd.DataFrame:
    """Build long-form selection folds and the separate 2023 calibration fold."""

    cohort = _validate_cohort(frame)
    requested = tuple(sorted({int(year) for year in years}))
    if not requested:
        raise ValueError("rolling-origin years must not be empty")
    pieces: list[pd.DataFrame] = []
    for year in requested:
        fit, validation = rolling_origin_split(cohort, year)
        is_calibration = year == CALIBRATION_TARGET_YEAR
        purpose = "calibration" if is_calibration else "model_selection"
        validation_role = "calibration" if is_calibration else "validation"
        pieces.extend(
            [
                _manifest_rows(
                    fit,
                    protocol="rolling_origin",
                    case=f"target_{year}",
                    role="fit",
                    partition="training",
                    purpose=purpose,
                ),
                _manifest_rows(
                    validation,
                    protocol="rolling_origin",
                    case=f"target_{year}",
                    role=validation_role,
                    partition=validation_role,
                    purpose=purpose,
                ),
            ]
        )
    manifest = _sort_manifest(pd.concat(pieces, ignore_index=True))
    if manifest["target_year"].ge(FINAL_TARGET_YEAR).any():
        raise AssertionError("rolling-origin manifest exposed the sealed final year")
    return manifest


def final_temporal_split(frame: pd.DataFrame) -> pd.DataFrame:
    """Assign all targets through 2023 to fit and only target 2024 to final test."""

    cohort = _validate_cohort(frame)
    if cohort["target_year"].gt(FINAL_TARGET_YEAR).any():
        raise ValueError("cohort contains targets after the configured final year")
    fit = cohort.loc[cohort["target_year"].lt(FINAL_TARGET_YEAR)]
    final = cohort.loc[cohort["target_year"].eq(FINAL_TARGET_YEAR)]
    if fit.empty or final.empty or int(fit["target_year"].max()) != CALIBRATION_TARGET_YEAR:
        raise ValueError("final temporal split requires development through 2023 and a 2024 target")
    return _sort_manifest(
        pd.concat(
            [
                _manifest_rows(
                    fit,
                    protocol="final_temporal",
                    case="target_2024",
                    role="fit",
                    partition="training",
                    purpose="sealed_final",
                ),
                _manifest_rows(
                    final,
                    protocol="final_temporal",
                    case="target_2024",
                    role="final_test",
                    partition="evaluation",
                    purpose="sealed_final",
                ),
            ],
            ignore_index=True,
        )
    )


def _development_lake_records(frame: pd.DataFrame) -> tuple[pd.DataFrame, tuple[float, ...]]:
    cohort = _validate_cohort(frame)
    development = cohort.loc[cohort["target_year"].lt(FINAL_TARGET_YEAR)].copy()
    if development.empty:
        raise ValueError("unseen-lake split requires development rows before 2024")
    earliest = (
        development.sort_values(["GLO_ID", "base_year", "row_id"], kind="stable")
        .drop_duplicates("GLO_ID", keep="first")
        .sort_values("GLO_ID", kind="stable")
        .reset_index(drop=True)
    )
    areas = earliest["base_area"].to_numpy(dtype=float)
    edges = tuple(float(value) for value in np.quantile(areas, [0.0, 0.25, 0.5, 0.75, 1.0]))
    internal_edges = np.asarray(edges[1:-1], dtype=float)
    earliest["size_quartile"] = np.searchsorted(internal_edges, areas, side="left") + 1
    earliest["stratum"] = (
        earliest["BASIN"].astype(str) + "|Q" + earliest["size_quartile"].astype(str)
    )
    return earliest, edges


def _seeded_score(seed: int, stratum: str, lake_id: object) -> bytes:
    identity = f"{int(seed)}\0{stratum}\0{lake_id}".encode("utf-8")
    return hashlib.sha256(identity).digest()


def _held_quotas(records: pd.DataFrame, fraction: float) -> dict[str, int]:
    counts = records["stratum"].value_counts().sort_index()
    target = int(np.floor(len(records) * fraction + 0.5))
    target = min(max(target, 1), len(records) - 1)
    capacities = {stratum: max(int(count) - 1, 0) for stratum, count in counts.items()}
    target = min(target, sum(capacities.values()))
    ideals = counts.astype(float) * fraction
    quotas = {
        stratum: min(int(np.floor(ideals.loc[stratum])), capacities[stratum])
        for stratum in counts.index
    }
    remaining = target - sum(quotas.values())
    order = sorted(
        counts.index,
        key=lambda stratum: (-(float(ideals.loc[stratum]) - np.floor(ideals.loc[stratum])), stratum),
    )
    while remaining > 0:
        progressed = False
        for stratum in order:
            if quotas[stratum] < capacities[stratum]:
                quotas[stratum] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    return quotas


def _unseen_lake_details(
    frame: pd.DataFrame, fraction: float, seed: int
) -> tuple[tuple[object, ...], tuple[object, ...], pd.DataFrame, tuple[float, ...]]:
    if not 0.0 < float(fraction) < 1.0:
        raise ValueError("unseen-lake fraction must be strictly between zero and one")
    records, edges = _development_lake_records(frame)
    if len(records) < 2:
        raise ValueError("unseen-lake split requires at least two development lakes")
    quotas = _held_quotas(records, float(fraction))
    held: list[object] = []
    for stratum, group in records.groupby("stratum", sort=True):
        ranked = sorted(
            group["GLO_ID"].tolist(),
            key=lambda lake_id: (_seeded_score(seed, str(stratum), lake_id), str(lake_id)),
        )
        held.extend(ranked[: quotas[str(stratum)]])
    held_set = set(held)
    all_ids = records["GLO_ID"].tolist()
    train = tuple(sorted((lake_id for lake_id in all_ids if lake_id not in held_set), key=str))
    held_ids = tuple(sorted(held_set, key=str))
    if not train or not held_ids or set(train) & set(held_ids):
        raise AssertionError("unseen-lake allocation did not create disjoint non-empty groups")
    return train, held_ids, records, edges


def make_unseen_lake_split(
    development: pd.DataFrame, fraction: float, seed: int
) -> tuple[tuple[object, ...], tuple[object, ...]]:
    """Return deterministic train/held lake IDs from development-only strata.

    The caller may safely pass the complete cohort: target 2024 is removed before
    selecting each lake's earliest base-area record or computing quartiles.
    """

    train, held, _, _ = _unseen_lake_details(development, fraction, seed)
    return train, held


def _unseen_lake_manifest(frame: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    cohort = _validate_cohort(frame)
    train_ids, held_ids, records, _ = _unseen_lake_details(cohort, fraction, seed)
    train_set, held_set = set(train_ids), set(held_ids)
    quartile_by_id = records.set_index("GLO_ID")["size_quartile"].to_dict()
    pieces: list[pd.DataFrame] = []
    case = f"seed_{int(seed)}"
    development = cohort.loc[cohort["target_year"].lt(FINAL_TARGET_YEAR)]
    held_development = development.loc[development["GLO_ID"].isin(held_set)]
    training_development = development.loc[development["GLO_ID"].isin(train_set)]
    fit = training_development.loc[
        training_development["target_year"].lt(CALIBRATION_TARGET_YEAR)
    ]
    calibration = training_development.loc[
        training_development["target_year"].eq(CALIBRATION_TARGET_YEAR)
    ]
    for rows, role, partition, purpose in (
        (fit, "fit", "training", "geographic_transfer"),
        (calibration, "calibration", "training", "geographic_transfer"),
        (held_development, "held_out", "held_out", "geographic_transfer"),
    ):
        quartiles = rows["GLO_ID"].map(quartile_by_id).astype("Int64").astype(str)
        pieces.append(
            _manifest_rows(
                rows,
                protocol="unseen_lake",
                case=case,
                role=role,
                partition=partition,
                purpose=purpose,
                size_quartile=quartiles,
            )
        )
    final = cohort.loc[cohort["target_year"].eq(FINAL_TARGET_YEAR)].copy()
    final_partition = pd.Series("naturally_unseen", index=final.index, dtype="object")
    final_partition.loc[final["GLO_ID"].isin(train_set)] = "training"
    final_partition.loc[final["GLO_ID"].isin(held_set)] = "held_out"
    for partition, rows in final.groupby(final_partition, sort=True):
        quartiles = rows["GLO_ID"].map(quartile_by_id).fillna("").astype(str)
        pieces.append(
            _manifest_rows(
                rows,
                protocol="unseen_lake",
                case=case,
                role="final_test",
                partition=str(partition),
                purpose="sealed_final_geographic_transfer",
                size_quartile=quartiles,
            )
        )
    manifest = _sort_manifest(pd.concat(pieces, ignore_index=True))
    leakage = manifest.loc[
        manifest["GLO_ID"].isin(held_set) & manifest["role"].isin(["fit", "calibration"])
    ]
    if not leakage.empty:
        raise AssertionError("held lake entered an unseen-lake fit/calibration role")
    return manifest


def leave_one_basin_out(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the three fixed Nepal leave-one-basin-out partitions."""

    cohort = _validate_cohort(frame)
    observed = set(cohort["BASIN"].astype(str))
    if observed != set(LOBO_BASINS):
        raise ValueError(f"LOBO requires exactly {list(LOBO_BASINS)}, observed {sorted(observed)}")
    if cohort["target_year"].gt(FINAL_TARGET_YEAR).any():
        raise ValueError("LOBO cohort contains targets after the configured final year")
    pieces: list[pd.DataFrame] = []
    for basin in LOBO_BASINS:
        held = cohort["BASIN"].eq(basin)
        final = cohort["target_year"].eq(FINAL_TARGET_YEAR)
        calibration = cohort["target_year"].eq(CALIBRATION_TARGET_YEAR)
        assignments = (
            (cohort.loc[~held & ~final & ~calibration], "fit", "training", "geographic_transfer"),
            (cohort.loc[~held & calibration], "calibration", "training", "geographic_transfer"),
            (cohort.loc[held & ~final], "held_out", "held_out", "geographic_transfer"),
            (cohort.loc[final & ~held], "final_test", "training", "sealed_final_geographic_transfer"),
            (cohort.loc[final & held], "final_test", "held_out", "sealed_final_geographic_transfer"),
        )
        for rows, role, partition, purpose in assignments:
            pieces.append(
                _manifest_rows(
                    rows,
                    protocol="leave_one_basin_out",
                    case=basin,
                    role=role,
                    partition=partition,
                    purpose=purpose,
                    excluded_features="BASIN",
                )
            )
    return _sort_manifest(pd.concat(pieces, ignore_index=True))


def build_split_manifest(
    frame: pd.DataFrame,
    *,
    selection_years: Sequence[int],
    calibration_year: int,
    final_year: int,
    unseen_fraction: float,
    seed: int,
    input_hashes: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Compose every frozen temporal and geographic protocol in one manifest."""

    cohort = _validate_cohort(frame)
    selected = tuple(int(year) for year in selection_years)
    if selected != (2020, 2021, 2022):
        raise ValueError("selection years must remain exactly 2020, 2021, and 2022")
    if int(calibration_year) != CALIBRATION_TARGET_YEAR or int(final_year) != FINAL_TARGET_YEAR:
        raise ValueError("calibration/final years must remain fixed at 2023/2024")
    manifest = _sort_manifest(
        pd.concat(
            [
                rolling_origin_splits(cohort, [*selected, calibration_year]),
                final_temporal_split(cohort),
                _unseen_lake_manifest(cohort, unseen_fraction, seed),
                leave_one_basin_out(cohort),
            ],
            ignore_index=True,
        )
    )
    if input_hashes:
        for name in sorted(input_hashes):
            value = str(input_hashes[name])
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
                raise ValueError(f"input hash {name} must be a lowercase SHA-256")
            manifest[name] = value
    cohort_ids = set(cohort["row_id"])
    if not set(manifest["row_id"]).issubset(cohort_ids):
        raise AssertionError("split manifest contains a row ID absent from the cohort")
    if manifest.duplicated(["protocol", "case", "row_id"]).any():
        raise AssertionError("a row has multiple roles within one split case")
    illegal_final = manifest.loc[
        manifest["target_year"].eq(FINAL_TARGET_YEAR)
        & ~manifest["role"].eq("final_test")
    ]
    if not illegal_final.empty:
        raise AssertionError("a final-year row entered a non-final role")
    return _sort_manifest(manifest)


def _manifest_bytes(frame: pd.DataFrame) -> bytes:
    canonical = _sort_manifest(frame)
    stream = io.StringIO(newline="")
    canonical.to_csv(stream, index=False, lineterminator="\n")
    return stream.getvalue().encode("utf-8")


def write_split_manifest(
    frame: pd.DataFrame, path: Path
) -> Literal["created", "unchanged"]:
    """Atomically create an immutable manifest, allowing exact reruns only."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = _manifest_bytes(frame)
    if destination.is_file():
        if destination.read_bytes() == payload:
            return "unchanged"
        raise FrozenSplitError(f"refusing to overwrite frozen split manifest: {destination}")

    lock = destination.with_suffix(destination.suffix + ".lock")
    descriptor: int | None = None
    temporary: Path | None = None
    owns_lock = False
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        owns_lock = True
        os.close(descriptor)
        descriptor = None
        if destination.is_file():
            if destination.read_bytes() == payload:
                return "unchanged"
            raise FrozenSplitError(f"refusing to overwrite frozen split manifest: {destination}")
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
        )
        temporary = Path(temporary_name)
        with os.fdopen(file_descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if destination.exists():
            raise FrozenSplitError(f"refusing to overwrite frozen split manifest: {destination}")
        os.replace(temporary, destination)
        temporary = None
        return "created"
    except FileExistsError as error:
        raise FrozenSplitError(f"split manifest freeze is already in progress: {destination}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if owns_lock:
            lock.unlink(missing_ok=True)


def unseen_lake_audit(frame: pd.DataFrame, fraction: float, seed: int) -> dict[str, object]:
    """Return development-only unseen-lake strata metadata for the split audit."""

    train, held, records, edges = _unseen_lake_details(frame, fraction, seed)
    strata = (
        records.assign(group=records["GLO_ID"].isin(set(held)).map({True: "held", False: "train"}))
        .groupby(["stratum", "group"], sort=True)
        .size()
        .unstack(fill_value=0)
    )
    stratum_counts = {
        str(index): {str(column): int(value) for column, value in row.items()}
        for index, row in strata.iterrows()
    }
    held_payload = "\n".join(str(value) for value in held).encode("utf-8")
    return {
        "development_lake_count": int(len(records)),
        "training_lake_count": int(len(train)),
        "held_lake_count": int(len(held)),
        "requested_fraction": float(fraction),
        "observed_fraction": float(len(held) / len(records)),
        "seed": int(seed),
        "quartile_edges_km2": list(edges),
        "stratum_counts": stratum_counts,
        "held_lake_ids_sha256": hashlib.sha256(held_payload).hexdigest(),
    }
