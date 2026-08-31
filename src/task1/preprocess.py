"""Leakage-safe, fold-local feature registries and preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .provenance import has_exact_zero_exit_codes


MISSING_CATEGORY = "__MISSING__"
UNKNOWN_CATEGORY = "__UNKNOWN__"

HISTORY_NUMERIC = (
    "log_area",
    "log_perimeter",
    "compactness",
    "previous_log_change",
    "missing_previous_change",
    "past_three_year_log_area_slope",
    "missing_past_three_year_log_area_slope",
    "relative_area_uncertainty",
)
PHYSICAL_NUMERIC = (
    "ELEVATION_MEAN",
    "elevation_lower_spread_m",
    "LATITUDE",
    "LONGITUDE",
)
CLIMATE_NUMERIC = (
    "climate_temp_mean",
    "climate_temp_std",
    "climate_precip_sum",
    "climate_snowfall_sum",
)
PHYSICAL_CATEGORICAL = ("CONNECTIVITY", "BASIN")

FORBIDDEN_COLUMNS = frozenset(
    {
        "row_id",
        "GLO_ID",
        "base_year",
        "target_year",
        "base_area",
        "base_uncertainty",
        "target_area",
        "target_uncertainty",
        "size_group",
        "base_ts_outlier",
        "proportional_change",
        "log_ratio",
        "expansion",
        "clear_direction",
        "uncertainty_ambiguous",
        "grid_lat",
        "grid_lon",
    }
)
_FORBIDDEN_LOWER = frozenset(column.lower() for column in FORBIDDEN_COLUMNS)
_SOURCE_DIAGNOSTIC_PARTS = (
    "response_lat",
    "response_lon",
    "grid_offset",
    "source_lat",
    "source_lon",
    "climate_source",
    "climate_model",
    "source_model",
    "composite",
)


def _is_forbidden(column: object) -> bool:
    name = str(column)
    lowered = name.lower()
    if lowered in _FORBIDDEN_LOWER:
        return True
    if any(part in lowered for part in _SOURCE_DIAGNOSTIC_PARTS):
        return True
    if "source" in lowered or "model" in lowered:
        return True
    if "future" in lowered or "forecast" in lowered:
        return True
    if lowered.startswith(("temperature_", "hydro_")) and lowered.endswith(
        ("_lat", "_lon", "_latitude", "_longitude")
    ):
        return True
    return False


def _registered_columns(
    group: str, *, lobo: bool, direct_coordinate_ablation: bool
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if group == "history":
        numeric = HISTORY_NUMERIC
        categorical: tuple[str, ...] = ()
    elif group == "history_physical":
        numeric = HISTORY_NUMERIC + PHYSICAL_NUMERIC
        categorical = PHYSICAL_CATEGORICAL
    elif group == "complete":
        numeric = HISTORY_NUMERIC + PHYSICAL_NUMERIC + CLIMATE_NUMERIC
        categorical = PHYSICAL_CATEGORICAL
    else:
        raise ValueError(f"unknown feature group: {group}")
    if direct_coordinate_ablation:
        numeric = tuple(
            column for column in numeric if column not in {"LATITUDE", "LONGITUDE"}
        )
    if lobo:
        categorical = tuple(column for column in categorical if column != "BASIN")
    return numeric, categorical


@dataclass(frozen=True)
class FeatureSpec:
    """Ordered numeric/categorical predictors with optional registry identity."""

    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    feature_group: str | None = None
    lobo: bool = False
    direct_coordinate_ablation: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.numeric, tuple) or not isinstance(
            self.categorical, tuple
        ):
            raise ValueError("feature columns must be tuples")
        if not self.numeric and not self.categorical:
            raise ValueError("FeatureSpec requires at least one predictor")
        if len(set(self.numeric)) != len(self.numeric) or len(
            set(self.categorical)
        ) != len(self.categorical):
            raise ValueError("FeatureSpec contains duplicate predictors")
        overlap = set(self.numeric) & set(self.categorical)
        if overlap:
            raise ValueError(
                f"predictors cannot be both numeric and categorical: {sorted(overlap)}"
            )
        forbidden = [
            column
            for column in (*self.numeric, *self.categorical)
            if _is_forbidden(column)
        ]
        if forbidden:
            raise ValueError(f"forbidden predictor injection: {sorted(forbidden)}")
        if self.feature_group is None:
            if self.lobo or self.direct_coordinate_ablation:
                raise ValueError("feature modifiers require a registered feature group")
            return
        expected = _registered_columns(
            self.feature_group,
            lobo=self.lobo,
            direct_coordinate_ablation=self.direct_coordinate_ablation,
        )
        if (self.numeric, self.categorical) != expected:
            raise ValueError(
                f"registered feature tuple does not match {self.feature_group}"
            )

    @property
    def columns(self) -> tuple[str, ...]:
        return self.numeric + self.categorical


def feature_spec(
    group: str, *, lobo: bool = False, direct_coordinate_ablation: bool = False
) -> FeatureSpec:
    """Return an exact registered feature tuple for one approved variant."""

    numeric, categorical = _registered_columns(
        group,
        lobo=lobo,
        direct_coordinate_ablation=direct_coordinate_ablation,
    )
    return FeatureSpec(
        numeric=numeric,
        categorical=categorical,
        feature_group=group,
        lobo=lobo,
        direct_coordinate_ablation=direct_coordinate_ablation,
    )


def _as_frame(
    value: Any, *, fitted_columns: tuple[str, ...] | None = None
) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.copy()
    array = np.asarray(value, dtype=object)
    if array.ndim != 2:
        raise ValueError("categorical transformer requires two-dimensional input")
    columns = (
        list(fitted_columns)
        if fitted_columns is not None
        else [f"x{index}" for index in range(array.shape[1])]
    )
    return pd.DataFrame(array, columns=columns)


class _SentinelOneHotEncoder(BaseEstimator, TransformerMixin):
    """Dense one-hot encoding with explicit missing and unseen categories."""

    def fit(self, X: Any, y: object = None) -> "_SentinelOneHotEncoder":
        del y
        frame = _as_frame(X)
        self.feature_names_in_ = np.asarray(
            [str(column) for column in frame.columns], dtype=object
        )
        self.n_features_in_ = len(self.feature_names_in_)
        observed: list[frozenset[str]] = []
        categories: list[np.ndarray] = []
        for column in frame.columns:
            non_missing = frame[column].loc[frame[column].notna()].map(str)
            collisions = sorted(
                set(non_missing) & {MISSING_CATEGORY, UNKNOWN_CATEGORY}
            )
            if collisions:
                raise ValueError(
                    f"reserved categorical token collision in {column}: {collisions}"
                )
            values = frozenset(non_missing)
            observed.append(values)
            categories.append(
                np.asarray(
                    sorted((*values, MISSING_CATEGORY, UNKNOWN_CATEGORY)),
                    dtype=object,
                )
            )
        self.observed_categories_ = tuple(observed)
        self.categories_ = tuple(categories)
        self.encoder_ = OneHotEncoder(
            categories=[list(values) for values in self.categories_],
            drop=None,
            handle_unknown="error",
            sparse_output=False,
            dtype=np.float64,
        )
        self.encoder_.fit(self._mapped(frame))
        return self

    def _mapped(self, frame: pd.DataFrame) -> pd.DataFrame:
        mapped = pd.DataFrame(index=frame.index)
        for index, column in enumerate(frame.columns):
            observed = self.observed_categories_[index]
            values = frame[column]
            collisions = sorted(
                set(values.loc[values.notna()].map(str))
                & {MISSING_CATEGORY, UNKNOWN_CATEGORY}
            )
            if collisions:
                raise ValueError(
                    f"reserved categorical token collision in {column}: {collisions}"
                )
            mapped[column] = [
                MISSING_CATEGORY
                if pd.isna(value)
                else str(value)
                if str(value) in observed
                else UNKNOWN_CATEGORY
                for value in values
            ]
        return mapped

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "encoder_")
        frame = _as_frame(X, fitted_columns=tuple(self.feature_names_in_))
        if tuple(str(column) for column in frame.columns) != tuple(
            self.feature_names_in_
        ):
            raise ValueError("categorical columns differ from fitted order")
        return np.asarray(self.encoder_.transform(self._mapped(frame)))

    def get_feature_names_out(
        self, input_features: Any = None
    ) -> np.ndarray:
        check_is_fitted(self, "encoder_")
        if input_features is None:
            names = tuple(self.feature_names_in_)
        else:
            names = tuple(str(value) for value in input_features)
        if len(names) != len(self.categories_):
            raise ValueError("categorical feature-name count changed")
        return np.asarray(
            [
                f"{name}_{category}"
                for name, categories in zip(names, self.categories_, strict=True)
                for category in categories
            ],
            dtype=object,
        )


def _column_transformer(spec: FeatureSpec) -> ColumnTransformer:
    transformers: list[tuple[str, object, list[str]]] = []
    if spec.numeric:
        numeric = Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric, list(spec.numeric)))
    if spec.categorical:
        transformers.append(
            ("categorical", _SentinelOneHotEncoder(), list(spec.categorical))
        )
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


class StrictFeatureTransformer(BaseEstimator, TransformerMixin):
    """Column transformer that refuses leakage-bearing frame injections."""

    def __init__(self, spec: FeatureSpec):
        self.spec = spec

    def _validate_frame(self, X: Any) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise ValueError("feature preprocessing requires a pandas DataFrame")
        if X.columns.duplicated().any():
            raise ValueError("feature input contains duplicate columns")
        missing = sorted(set(self.spec.columns) - set(X.columns))
        if missing:
            raise ValueError(f"feature input lacks selected columns: {missing}")
        forbidden = sorted(
            str(column) for column in X.columns if _is_forbidden(column)
        )
        if forbidden:
            raise ValueError(f"forbidden input columns: {forbidden}")
        return X

    def fit(self, X: Any, y: object = None) -> "StrictFeatureTransformer":
        frame = self._validate_frame(X)
        self.transformer_ = _column_transformer(self.spec)
        self.transformer_.fit(frame, y)
        return self

    def fit_transform(self, X: Any, y: object = None, **fit_params: Any) -> np.ndarray:
        frame = self._validate_frame(X)
        self.transformer_ = _column_transformer(self.spec)
        return np.asarray(
            self.transformer_.fit_transform(frame, y, **fit_params),
            dtype=np.float64,
        )

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "transformer_")
        return np.asarray(
            self.transformer_.transform(self._validate_frame(X)),
            dtype=np.float64,
        )

    @property
    def named_transformers_(self) -> Any:
        check_is_fitted(self, "transformer_")
        return self.transformer_.named_transformers_

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        del input_features
        check_is_fitted(self, "transformer_")
        return self.transformer_.get_feature_names_out()


def build_transformer(spec: FeatureSpec) -> StrictFeatureTransformer:
    """Build a fresh transformer; callers must fit it on permitted rows only."""

    if not isinstance(spec, FeatureSpec):
        raise TypeError("build_transformer requires FeatureSpec")
    return StrictFeatureTransformer(spec)


def _audit_mapping(path: Path, label: str, failures: list[str]) -> dict[str, Any]:
    if not path.is_file():
        failures.append(f"{label} is missing: {path.as_posix()}")
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        failures.append(f"{label} is unreadable: {error}")
        return {}
    if not isinstance(value, dict):
        failures.append(f"{label} root is not a JSON object")
        return {}
    return value


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha_mapping(
    checkpoint: dict[str, Any],
    *,
    expected_keys: set[str],
    label: str,
    failures: list[str],
) -> dict[str, str]:
    value = checkpoint.get("sha256", {})
    if not isinstance(value, dict):
        failures.append(f"{label}.sha256 is not an object")
        return {}
    if set(value) != expected_keys:
        failures.append(
            f"{label}.sha256 keys: expected {sorted(expected_keys)}, "
            f"observed {sorted(value)}"
        )
    for key, digest in value.items():
        if not _is_sha256(digest):
            failures.append(f"{label}.sha256.{key} is not a lowercase SHA-256")
    return value


def _check_file_hash(
    path: Path,
    recorded: object,
    label: str,
    failures: list[str],
) -> None:
    if not path.is_file():
        failures.append(f"{label} is missing: {path.as_posix()}")
        return
    if not _is_sha256(recorded):
        failures.append(f"{label} checkpoint hash is not a lowercase SHA-256")
        return
    current = _file_sha256(path)
    if current != recorded:
        failures.append(
            f"{label} SHA-256 mismatch: expected {recorded}, observed {current}"
        )


def _request_hash_mapping(
    value: object, label: str, failures: list[str]
) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, dict) or set(value) != {"temperature", "hydro"}:
        failures.append(
            f"{label} request_hashes must contain exactly temperature and hydro"
        )
        return {}
    normalized: dict[str, tuple[str, ...]] = {}
    for source in ("temperature", "hydro"):
        hashes = value[source]
        if (
            not isinstance(hashes, list)
            or not hashes
            or not all(_is_sha256(digest) for digest in hashes)
        ):
            failures.append(
                f"{label} request_hashes.{source} must be a non-empty SHA-256 list"
            )
            continue
        normalized[source] = tuple(hashes)
    return normalized


def _observed_count(
    mapping: dict[str, Any],
    key: str,
    expected: int,
    label: str,
    failures: list[str],
) -> None:
    observed = mapping.get(key)
    if observed != expected:
        failures.append(f"{label}.{key}: expected {expected}, observed {observed}")


def assert_complete_joined_climate(
    *,
    fetch_audit_path: Path = Path("artifacts/task1/climate_fetch_audit.json"),
    join_audit_path: Path = Path("artifacts/task1/climate_audit.json"),
    cohort_checkpoint_path: Path = Path(
        "artifacts/checkpoints/task1_cohort.json"
    ),
    climate_checkpoint_path: Path = Path(
        "artifacts/checkpoints/task1_climate.json"
    ),
    climate_path: Path = Path("data/processed/task1_climate.csv"),
    all_cohort_path: Path = Path(
        "data/processed/task1_all_transitions.csv"
    ),
    primary_path: Path = Path("data/processed/task1_primary_cohort.csv"),
    all_joined_path: Path = Path(
        "data/processed/task1_all_transitions_climate.csv"
    ),
    joined_path: Path = Path(
        "data/processed/task1_primary_cohort_climate.csv"
    ),
) -> dict[str, int | bool]:
    """Prove complete real climate inputs without reading any model outcome."""

    fetch_audit_path = Path(fetch_audit_path)
    join_audit_path = Path(join_audit_path)
    cohort_checkpoint_path = Path(cohort_checkpoint_path)
    climate_checkpoint_path = Path(climate_checkpoint_path)
    climate_path = Path(climate_path)
    all_cohort_path = Path(all_cohort_path)
    primary_path = Path(primary_path)
    all_joined_path = Path(all_joined_path)
    joined_path = Path(joined_path)
    failures: list[str] = []
    fetch_audit = _audit_mapping(
        fetch_audit_path, "climate fetch audit", failures
    )
    join_audit = _audit_mapping(join_audit_path, "climate join audit", failures)
    cohort_checkpoint = _audit_mapping(
        cohort_checkpoint_path, "cohort checkpoint", failures
    )
    climate_checkpoint = _audit_mapping(
        climate_checkpoint_path, "climate checkpoint", failures
    )

    cohort_hashes = _sha_mapping(
        cohort_checkpoint,
        expected_keys={
            "all_transitions_csv",
            "audit_json",
            "primary_cohort_csv",
        },
        label="cohort checkpoint",
        failures=failures,
    )
    if cohort_checkpoint:
        if not _is_sha256(cohort_checkpoint.get("config_sha256")):
            failures.append("cohort checkpoint.config_sha256 is invalid")
        if not _is_sha256(cohort_checkpoint.get("src_tree_sha256")):
            failures.append("cohort checkpoint.src_tree_sha256 is invalid")
        if cohort_checkpoint.get("source_md5") != (
            "3646ea7aa3c9c61b0cd84a2c7e586692"
        ):
            failures.append("cohort checkpoint.source_md5 is invalid")
        if not has_exact_zero_exit_codes(
            cohort_checkpoint.get("exit_codes"), {"build_cohort", "tests"}
        ):
            failures.append(
                "cohort checkpoint exit codes are not the exact all-zero integer map"
            )
        if cohort_checkpoint.get("observed_row_counts") != {
            "all_transitions": 8651,
            "primary_cohort": 3282,
        }:
            failures.append("cohort checkpoint row counts are not exact")
    _check_file_hash(
        all_cohort_path,
        cohort_hashes.get("all_transitions_csv"),
        "all-transition cohort",
        failures,
    )
    _check_file_hash(
        primary_path,
        cohort_hashes.get("primary_cohort_csv"),
        "primary cohort",
        failures,
    )

    fetch_config_sha256 = fetch_audit.get("config_sha256")
    if not _is_sha256(fetch_config_sha256):
        failures.append("climate fetch audit.config_sha256 is invalid")
    fetch_request_hashes = _request_hash_mapping(
        fetch_audit.get("request_hashes"), "climate fetch audit", failures
    )
    if fetch_audit.get("output") != climate_path.as_posix():
        failures.append("climate fetch audit output path is not exact")
    _check_file_hash(
        climate_path,
        fetch_audit.get("output_sha256"),
        "climate fetch output",
        failures,
    )

    join_config_sha256 = join_audit.get("config_sha256")
    if not _is_sha256(join_config_sha256):
        failures.append("climate join audit.config_sha256 is invalid")
    elif (
        _is_sha256(fetch_config_sha256)
        and fetch_config_sha256 != join_config_sha256
    ):
        failures.append(
            "climate fetch audit config does not match the climate join audit config"
        )
    join_request_hashes = _request_hash_mapping(
        join_audit.get("request_hashes"), "climate join audit", failures
    )
    if (
        fetch_request_hashes
        and join_request_hashes
        and fetch_request_hashes != join_request_hashes
    ):
        failures.append(
            "climate join request hashes do not match the climate fetch audit"
        )
    if join_audit.get("outputs") != {
        "all_climate_csv": all_joined_path.as_posix(),
        "primary_climate_csv": joined_path.as_posix(),
    }:
        failures.append("climate join audit output paths are not exact")

    climate_hashes = _sha_mapping(
        climate_checkpoint,
        expected_keys={
            "all_climate_csv",
            "all_transitions_csv",
            "audit_json",
            "climate_csv",
            "fetch_audit_json",
            "primary_climate_csv",
            "primary_cohort_csv",
        },
        label="climate checkpoint",
        failures=failures,
    )
    if climate_checkpoint:
        checkpoint_config = climate_checkpoint.get("config_sha256")
        if not _is_sha256(checkpoint_config):
            failures.append("climate checkpoint.config_sha256 is invalid")
        elif checkpoint_config != join_config_sha256:
            failures.append(
                "climate checkpoint config does not match the join audit producer"
            )
        if not _is_sha256(climate_checkpoint.get("src_tree_sha256")):
            failures.append("climate checkpoint.src_tree_sha256 is invalid")
        if not has_exact_zero_exit_codes(
            climate_checkpoint.get("exit_codes"),
            {"fetch_climate", "join_climate"},
        ):
            failures.append(
                "climate checkpoint exit codes are not the exact all-zero integer map"
            )
    for path, key, label in (
        (all_joined_path, "all_climate_csv", "all joined climate"),
        (join_audit_path, "audit_json", "climate join audit"),
        (climate_path, "climate_csv", "climate table"),
        (fetch_audit_path, "fetch_audit_json", "climate fetch audit"),
        (joined_path, "primary_climate_csv", "primary joined climate"),
        (all_cohort_path, "all_transitions_csv", "all-transition cohort"),
        (primary_path, "primary_cohort_csv", "primary cohort"),
    ):
        _check_file_hash(path, climate_hashes.get(key), label, failures)
    for key in ("all_transitions_csv", "primary_cohort_csv"):
        if (
            key in cohort_hashes
            and key in climate_hashes
            and cohort_hashes[key] != climate_hashes[key]
        ):
            failures.append(
                f"climate checkpoint upstream {key} differs from cohort checkpoint"
            )
    _observed_count(
        fetch_audit,
        "full_manifest_cell_count",
        304,
        "climate fetch audit",
        failures,
    )
    _observed_count(
        fetch_audit,
        "fetched_cell_count",
        304,
        "climate fetch audit",
        failures,
    )
    _observed_count(
        fetch_audit,
        "annual_climate_row_count",
        2128,
        "climate fetch audit",
        failures,
    )
    grid_counts = join_audit.get("grid_cell_counts", {})
    if not isinstance(grid_counts, dict):
        failures.append("climate join audit.grid_cell_counts is not an object")
        grid_counts = {}
    _observed_count(
        grid_counts, "all_cohort", 304, "climate join audit.grid_cell_counts", failures
    )
    row_counts = join_audit.get("row_counts", {})
    if not isinstance(row_counts, dict):
        failures.append("climate join audit.row_counts is not an object")
        row_counts = {}
    expected_row_counts = {
        "all_input": 8651,
        "all_joined": 8651,
        "primary_input": 3282,
        "primary_joined": 3282,
        "climate_cell_year_rows": 2128,
    }
    for key, expected in (
        ("all_input", 8651),
        ("all_joined", 8651),
        ("primary_input", 3282),
        ("primary_joined", 3282),
        ("climate_cell_year_rows", 2128),
    ):
        _observed_count(
            row_counts, key, expected, "climate join audit.row_counts", failures
        )
    if climate_checkpoint.get("observed_row_counts") != expected_row_counts:
        failures.append(
            "climate checkpoint row counts do not match the exact join audit contract"
        )

    climate_features = list(CLIMATE_NUMERIC)
    climate_columns = [
        "grid_lat",
        "grid_lon",
        "base_year",
        "temperature_response_lat",
        "temperature_response_lon",
        "hydro_response_lat",
        "hydro_response_lon",
        *climate_features,
    ]
    climate: pd.DataFrame | None = None
    if not climate_path.is_file():
        failures.append(f"climate table is missing: {climate_path.as_posix()}")
    else:
        try:
            climate = pd.read_csv(climate_path, usecols=climate_columns)
        except (OSError, ValueError) as error:
            failures.append(f"climate table contract failed: {error}")
    requested_cells = era5_land_cells = era5_cells = -1
    if climate is not None:
        requested_cells = int(
            len(climate[["grid_lat", "grid_lon"]].drop_duplicates())
        )
        era5_land_cells = int(
            len(
                climate[
                    ["temperature_response_lat", "temperature_response_lon"]
                ].drop_duplicates()
            )
        )
        era5_cells = int(
            len(
                climate[
                    ["hydro_response_lat", "hydro_response_lon"]
                ].drop_duplicates()
            )
        )
        for label, observed, expected in (
            ("requested cells", requested_cells, 304),
            ("ERA5-Land cells", era5_land_cells, 304),
            ("ERA5 cells", era5_cells, 89),
            ("climate cell-years", len(climate), 2128),
        ):
            if observed != expected:
                failures.append(
                    f"{label}: expected {expected}, observed {observed}"
                )
        coordinate_columns = [
            "grid_lat",
            "grid_lon",
            "temperature_response_lat",
            "temperature_response_lon",
            "hydro_response_lat",
            "hydro_response_lon",
        ]
        coordinates = climate[coordinate_columns].to_numpy(dtype=float)
        if not np.isfinite(coordinates).all():
            failures.append("climate table has a non-finite climate coordinate")
        if climate.duplicated(["grid_lat", "grid_lon", "base_year"]).any():
            failures.append("climate table has duplicate cell-years")
        expected_years = tuple(range(2017, 2024))
        grouped_years = climate.groupby(
            ["grid_lat", "grid_lon"], sort=False, dropna=False
        )["base_year"].agg(
            lambda values: tuple(sorted(int(value) for value in values))
        )
        if len(grouped_years) != 304 or any(
            years != expected_years for years in grouped_years
        ):
            failures.append(
                "climate table lacks the exact 2017-2023 cell-year product"
            )
        climate_values = climate[climate_features].to_numpy(dtype=float)
        if not np.isfinite(climate_values).all():
            failures.append("climate table has missing climate feature values")

    all_cohort: pd.DataFrame | None = None
    all_joined: pd.DataFrame | None = None
    primary: pd.DataFrame | None = None
    joined: pd.DataFrame | None = None
    if all_cohort_path.is_file():
        try:
            all_cohort = pd.read_csv(all_cohort_path, usecols=["row_id"])
        except (OSError, ValueError) as error:
            failures.append(f"all-transition cohort row-ID contract failed: {error}")
    if all_joined_path.is_file():
        try:
            all_joined = pd.read_csv(
                all_joined_path, usecols=["row_id", *climate_features]
            )
        except (OSError, ValueError) as error:
            failures.append(f"all joined climate contract failed: {error}")
    if not primary_path.is_file():
        failures.append(
            f"primary cohort is missing: {primary_path.as_posix()}"
        )
    else:
        try:
            primary = pd.read_csv(primary_path, usecols=["row_id"])
        except (OSError, ValueError) as error:
            failures.append(f"primary cohort row-ID contract failed: {error}")
    if not joined_path.is_file():
        failures.append(
            f"joined primary climate table is missing: {joined_path.as_posix()}"
        )
    else:
        try:
            joined = pd.read_csv(
                joined_path, usecols=["row_id", *climate_features]
            )
        except (OSError, ValueError) as error:
            failures.append(f"joined primary climate contract failed: {error}")

    row_id_identity = False
    missing_climate_values = -1
    if all_cohort is not None and all_joined is not None:
        if len(all_cohort) != 8651 or len(all_joined) != 8651:
            failures.append(
                "all joined row count: expected 8651, "
                f"observed cohort={len(all_cohort)}, joined={len(all_joined)}"
            )
        all_identity = (
            all_cohort["row_id"].is_unique
            and all_joined["row_id"].is_unique
            and tuple(all_cohort["row_id"].map(str))
            == tuple(all_joined["row_id"].map(str))
        )
        if not all_identity:
            failures.append("all joined row-ID identity changed")
        all_values = all_joined[climate_features].to_numpy(dtype=float)
        if not np.isfinite(all_values).all():
            failures.append("all joined climate has missing feature values")
    if primary is not None and joined is not None:
        if len(primary) != 3282 or len(joined) != 3282:
            failures.append(
                "joined primary row count: expected 3282, "
                f"observed primary={len(primary)}, joined={len(joined)}"
            )
        row_id_identity = (
            primary["row_id"].is_unique
            and joined["row_id"].is_unique
            and tuple(primary["row_id"].map(str))
            == tuple(joined["row_id"].map(str))
        )
        if not row_id_identity:
            failures.append("joined primary row-ID identity changed")
        joined_values = joined[climate_features].to_numpy(dtype=float)
        missing_climate_values = int((~np.isfinite(joined_values)).sum())
        if missing_climate_values:
            failures.append(
                "joined primary has missing climate feature values: "
                f"{missing_climate_values}"
            )

    if failures:
        raise RuntimeError("full joined-climate gate failed: " + "; ".join(failures))
    return {
        "requested_cells": requested_cells,
        "era5_land_cells": era5_land_cells,
        "era5_cells": era5_cells,
        "climate_cell_year_rows": 2128,
        "joined_primary_rows": 3282,
        "row_id_identity": row_id_identity,
        "missing_climate_values": missing_climate_values,
    }
