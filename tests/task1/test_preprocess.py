from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.task1.preprocess import (
    CLIMATE_NUMERIC,
    HISTORY_NUMERIC,
    PHYSICAL_NUMERIC,
    FeatureSpec,
    assert_complete_joined_climate,
    build_transformer,
    feature_spec,
)


EXPECTED_HISTORY = (
    "log_area",
    "log_perimeter",
    "compactness",
    "previous_log_change",
    "missing_previous_change",
    "past_three_year_log_area_slope",
    "missing_past_three_year_log_area_slope",
    "relative_area_uncertainty",
)
EXPECTED_PHYSICAL = (
    "ELEVATION_MEAN",
    "elevation_lower_spread_m",
    "LATITUDE",
    "LONGITUDE",
)
EXPECTED_CLIMATE = (
    "climate_temp_mean",
    "climate_temp_std",
    "climate_precip_sum",
    "climate_snowfall_sum",
)


def test_registered_feature_specs_are_exact_and_cannot_drop_a_feature() -> None:
    history = feature_spec("history")
    physical = feature_spec("history_physical")
    complete = feature_spec("complete")

    assert HISTORY_NUMERIC == EXPECTED_HISTORY
    assert PHYSICAL_NUMERIC == EXPECTED_PHYSICAL
    assert CLIMATE_NUMERIC == EXPECTED_CLIMATE
    assert history.numeric == EXPECTED_HISTORY
    assert history.categorical == ()
    assert physical.numeric == EXPECTED_HISTORY + EXPECTED_PHYSICAL
    assert physical.categorical == ("CONNECTIVITY", "BASIN")
    assert complete.numeric == EXPECTED_HISTORY + EXPECTED_PHYSICAL + EXPECTED_CLIMATE
    assert complete.categorical == ("CONNECTIVITY", "BASIN")

    with pytest.raises(ValueError, match="registered feature tuple"):
        replace(complete, numeric=complete.numeric[:-1])


@pytest.mark.parametrize(
    "column",
    [
        "row_id",
        "GLO_ID",
        "target_year",
        "target_area",
        "log_ratio",
        "expansion",
        "grid_lat",
        "temperature_response_lat",
        "hydro_grid_offset_lon",
        "temperature_climate_model",
        "climate_source_composite",
        "future_area",
        "area_future",
        "temperature_model",
        "data_source",
        "post_forecast_area",
    ],
)
def test_forbidden_identifier_target_and_source_diagnostic_injection_fails(
    column: str,
) -> None:
    with pytest.raises(ValueError, match="forbidden predictor"):
        FeatureSpec(numeric=(column,), categorical=())


def test_validation_values_do_not_change_train_median_or_scale() -> None:
    train = pd.DataFrame({"x": [1.0, np.nan, 3.0], "basin": ["Koshi"] * 3})
    valid = pd.DataFrame({"x": [1_000_000.0], "basin": ["NeverSeen"]})
    transformer = build_transformer(
        FeatureSpec(numeric=("x",), categorical=("basin",))
    )

    transformer.fit(train)
    numeric = transformer.named_transformers_["numeric"]
    before = (
        numeric.named_steps["imputer"].statistics_.copy(),
        numeric.named_steps["scaler"].mean_.copy(),
        numeric.named_steps["scaler"].scale_.copy(),
    )
    transformed = transformer.transform(valid)
    after = (
        numeric.named_steps["imputer"].statistics_.copy(),
        numeric.named_steps["scaler"].mean_.copy(),
        numeric.named_steps["scaler"].scale_.copy(),
    )

    assert before[0][0] == 2.0
    assert before[1][0] == 2.0
    assert all(
        np.array_equal(left, right)
        for left, right in zip(before, after, strict=True)
    )
    assert transformed.shape[0] == 1


def test_forbidden_columns_in_input_frame_fail_instead_of_being_dropped() -> None:
    transformer = build_transformer(FeatureSpec(numeric=("x",), categorical=()))
    injected = pd.DataFrame(
        {
            "x": [1.0, 2.0],
            "target_area": [3.0, 4.0],
            "temperature_response_lat": [27.5, 27.6],
        }
    )

    with pytest.raises(ValueError, match="forbidden input columns"):
        transformer.fit(injected)


def test_all_missing_numeric_training_column_survives_as_zero() -> None:
    train = pd.DataFrame({"all_missing": [np.nan, np.nan, np.nan]})
    transformer = build_transformer(
        FeatureSpec(numeric=("all_missing",), categorical=())
    )

    transformed = transformer.fit_transform(train)

    assert isinstance(transformed, np.ndarray)
    assert transformed.shape == (3, 1)
    assert np.array_equal(transformed, np.zeros((3, 1)))
    assert transformer.get_feature_names_out().tolist() == ["numeric__all_missing"]


def test_missing_and_unknown_categories_have_distinct_explicit_columns() -> None:
    train = pd.DataFrame({"basin": ["Koshi", "Gandaki"]})
    valid = pd.DataFrame({"basin": [None, "NeverSeen"]})
    transformer = build_transformer(
        FeatureSpec(numeric=(), categorical=("basin",))
    )

    transformer.fit(train)
    transformed = transformer.transform(valid)
    names = transformer.get_feature_names_out().tolist()
    missing_index = names.index("categorical__basin___MISSING__")
    unknown_index = names.index("categorical__basin___UNKNOWN__")

    assert missing_index != unknown_index
    assert transformed[0, missing_index] == 1.0
    assert transformed[0, unknown_index] == 0.0
    assert transformed[1, missing_index] == 0.0
    assert transformed[1, unknown_index] == 1.0
    assert transformed.sum(axis=1).tolist() == [1.0, 1.0]


@pytest.mark.parametrize("reserved", ["__MISSING__", "__UNKNOWN__"])
def test_reserved_category_collision_fails(reserved: str) -> None:
    transformer = build_transformer(
        FeatureSpec(numeric=(), categorical=("basin",))
    )

    with pytest.raises(ValueError, match="reserved categorical token"):
        transformer.fit(pd.DataFrame({"basin": ["Koshi", reserved]}))


@pytest.mark.parametrize("reserved", ["__MISSING__", "__UNKNOWN__"])
def test_reserved_category_collision_also_fails_during_transform(
    reserved: str,
) -> None:
    transformer = build_transformer(
        FeatureSpec(numeric=(), categorical=("basin",))
    ).fit(pd.DataFrame({"basin": ["Koshi", "Gandaki"]}))

    with pytest.raises(ValueError, match="reserved categorical token"):
        transformer.transform(pd.DataFrame({"basin": [reserved]}))


def test_categorical_order_is_deterministic_under_train_row_shuffle() -> None:
    first = pd.DataFrame({"basin": ["Koshi", "Gandaki", None]})
    second = first.iloc[[2, 0, 1]].reset_index(drop=True)
    spec = FeatureSpec(numeric=(), categorical=("basin",))
    left = build_transformer(spec).fit(first)
    right = build_transformer(spec).fit(second)

    assert (
        left.get_feature_names_out().tolist()
        == right.get_feature_names_out().tolist()
    )


def test_lobo_and_direct_coordinate_ablation_remove_only_the_declared_fields() -> None:
    ordinary = feature_spec("complete")
    lobo = feature_spec("complete", lobo=True)
    direct_ablation = feature_spec("complete", direct_coordinate_ablation=True)

    assert "BASIN" in ordinary.categorical
    assert "BASIN" not in lobo.categorical
    assert set(ordinary.numeric) - set(direct_ablation.numeric) == {
        "LATITUDE",
        "LONGITUDE",
    }
    assert set(CLIMATE_NUMERIC).issubset(direct_ablation.numeric)
    assert direct_ablation.categorical == ordinary.categorical

    combined = feature_spec(
        "complete", lobo=True, direct_coordinate_ablation=True
    )
    assert "BASIN" not in combined.categorical
    assert "LATITUDE" not in combined.numeric
    assert "LONGITUDE" not in combined.numeric
    assert set(CLIMATE_NUMERIC).issubset(combined.numeric)


def test_duplicate_overlapping_and_empty_feature_specs_fail() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        FeatureSpec(numeric=("x", "x"), categorical=())
    with pytest.raises(ValueError, match="both numeric and categorical"):
        FeatureSpec(numeric=("x",), categorical=("x",))
    with pytest.raises(ValueError, match="at least one predictor"):
        FeatureSpec(numeric=(), categorical=())


def test_unknown_registered_feature_group_fails() -> None:
    with pytest.raises(ValueError, match="unknown feature group"):
        feature_spec("invented")


def _complete_climate_gate_fixture(tmp_path: Path) -> dict[str, Path]:
    paths = {
        "fetch_audit_path": tmp_path / "climate_fetch_audit.json",
        "join_audit_path": tmp_path / "climate_audit.json",
        "cohort_checkpoint_path": tmp_path / "task1_cohort.json",
        "climate_checkpoint_path": tmp_path / "task1_climate_checkpoint.json",
        "climate_path": tmp_path / "task1_climate.csv",
        "all_cohort_path": tmp_path / "task1_all_transitions.csv",
        "primary_path": tmp_path / "task1_primary_cohort.csv",
        "all_joined_path": tmp_path / "task1_all_transitions_climate.csv",
        "joined_path": tmp_path / "task1_primary_cohort_climate.csv",
    }
    cell_index = np.repeat(np.arange(304), 7)
    climate = pd.DataFrame(
        {
            "grid_lat": cell_index.astype(float),
            "grid_lon": cell_index.astype(float) + 0.25,
            "base_year": np.tile(np.arange(2017, 2024), 304),
            "temperature_response_lat": cell_index.astype(float),
            "temperature_response_lon": cell_index.astype(float) + 0.25,
            "hydro_response_lat": (cell_index % 89).astype(float),
            "hydro_response_lon": (cell_index % 89).astype(float) + 0.25,
            "climate_temp_mean": np.ones(2128),
            "climate_temp_std": np.ones(2128),
            "climate_precip_sum": np.ones(2128),
            "climate_snowfall_sum": np.ones(2128),
        }
    )
    row_ids = [f"row-{index}" for index in range(3282)]
    all_row_ids = row_ids + [f"all-row-{index}" for index in range(3282, 8651)]
    all_cohort = pd.DataFrame({"row_id": all_row_ids})
    primary = pd.DataFrame({"row_id": row_ids})
    all_joined = pd.DataFrame(
        {
            "row_id": all_row_ids,
            "climate_temp_mean": np.ones(8651),
            "climate_temp_std": np.ones(8651),
            "climate_precip_sum": np.ones(8651),
            "climate_snowfall_sum": np.ones(8651),
        }
    )
    joined = pd.DataFrame(
        {
            "row_id": row_ids,
            "climate_temp_mean": np.ones(3282),
            "climate_temp_std": np.ones(3282),
            "climate_precip_sum": np.ones(3282),
            "climate_snowfall_sum": np.ones(3282),
        }
    )
    climate.to_csv(paths["climate_path"], index=False)
    all_cohort.to_csv(paths["all_cohort_path"], index=False)
    primary.to_csv(paths["primary_path"], index=False)
    all_joined.to_csv(paths["all_joined_path"], index=False)
    joined.to_csv(paths["joined_path"], index=False)
    sha256 = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    join_config_sha256 = "b" * 64
    request_hashes = {
        "temperature": ["1" * 64],
        "hydro": ["2" * 64],
    }
    paths["fetch_audit_path"].write_text(
        json.dumps(
            {
                "config_sha256": join_config_sha256,
                "full_manifest_cell_count": 304,
                "fetched_cell_count": 304,
                "annual_climate_row_count": 2128,
                "request_hashes": request_hashes,
                "output": paths["climate_path"].as_posix(),
                "output_sha256": sha256(paths["climate_path"]),
            }
        ),
        encoding="utf-8",
    )
    paths["join_audit_path"].write_text(
        json.dumps(
            {
                "config_sha256": join_config_sha256,
                "request_hashes": request_hashes,
                "grid_cell_counts": {"all_cohort": 304},
                "row_counts": {
                    "all_input": 8651,
                    "all_joined": 8651,
                    "primary_input": 3282,
                    "primary_joined": 3282,
                    "climate_cell_year_rows": 2128,
                },
                "outputs": {
                    "all_climate_csv": paths["all_joined_path"].as_posix(),
                    "primary_climate_csv": paths["joined_path"].as_posix(),
                },
            }
        ),
        encoding="utf-8",
    )
    paths["cohort_checkpoint_path"].write_text(
        json.dumps(
            {
                "config_sha256": "c" * 64,
                "exit_codes": {"build_cohort": 0, "tests": 0},
                "observed_row_counts": {
                    "all_transitions": 8651,
                    "primary_cohort": 3282,
                },
                "sha256": {
                    "all_transitions_csv": sha256(paths["all_cohort_path"]),
                    "primary_cohort_csv": sha256(paths["primary_path"]),
                    "audit_json": "d" * 64,
                },
                "source_md5": "3646ea7aa3c9c61b0cd84a2c7e586692",
                "src_tree_sha256": "e" * 64,
            }
        ),
        encoding="utf-8",
    )
    join_audit = json.loads(paths["join_audit_path"].read_text(encoding="utf-8"))
    paths["climate_checkpoint_path"].write_text(
        json.dumps(
            {
                "config_sha256": join_config_sha256,
                "exit_codes": {"fetch_climate": 0, "join_climate": 0},
                "observed_row_counts": join_audit["row_counts"],
                "sha256": {
                    "all_climate_csv": sha256(paths["all_joined_path"]),
                    "audit_json": sha256(paths["join_audit_path"]),
                    "climate_csv": sha256(paths["climate_path"]),
                    "fetch_audit_json": sha256(paths["fetch_audit_path"]),
                    "primary_climate_csv": sha256(paths["joined_path"]),
                    "all_transitions_csv": sha256(paths["all_cohort_path"]),
                    "primary_cohort_csv": sha256(paths["primary_path"]),
                },
                "src_tree_sha256": "f" * 64,
            }
        ),
        encoding="utf-8",
    )
    return paths


def _fourteen_row_climate_gate_fixture(tmp_path: Path) -> dict[str, Path]:
    paths = _complete_climate_gate_fixture(tmp_path)
    climate = pd.read_csv(paths["climate_path"]).iloc[:14].copy()
    climate.to_csv(paths["climate_path"], index=False)
    sha256 = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()

    fetch_audit = json.loads(paths["fetch_audit_path"].read_text(encoding="utf-8"))
    fetch_audit.update(
        {
            "full_manifest_cell_count": 2,
            "fetched_cell_count": 2,
            "annual_climate_row_count": 14,
            "output_sha256": sha256(paths["climate_path"]),
        }
    )
    paths["fetch_audit_path"].write_text(
        json.dumps(fetch_audit), encoding="utf-8"
    )

    join_audit = json.loads(paths["join_audit_path"].read_text(encoding="utf-8"))
    join_audit["grid_cell_counts"]["all_cohort"] = 2
    join_audit["row_counts"]["climate_cell_year_rows"] = 14
    paths["join_audit_path"].write_text(json.dumps(join_audit), encoding="utf-8")

    checkpoint = json.loads(
        paths["climate_checkpoint_path"].read_text(encoding="utf-8")
    )
    checkpoint["observed_row_counts"] = join_audit["row_counts"]
    checkpoint["sha256"]["audit_json"] = sha256(paths["join_audit_path"])
    checkpoint["sha256"]["climate_csv"] = sha256(paths["climate_path"])
    checkpoint["sha256"]["fetch_audit_json"] = sha256(paths["fetch_audit_path"])
    paths["climate_checkpoint_path"].write_text(
        json.dumps(checkpoint), encoding="utf-8"
    )
    return paths


def test_complete_climate_gate_has_a_non_vacuous_synthetic_success(
    tmp_path: Path,
) -> None:
    paths = _complete_climate_gate_fixture(tmp_path)

    evidence = assert_complete_joined_climate(**paths)

    assert evidence == {
        "requested_cells": 304,
        "era5_land_cells": 304,
        "era5_cells": 89,
        "climate_cell_year_rows": 2128,
        "joined_primary_rows": 3282,
        "row_id_identity": True,
        "missing_climate_values": 0,
    }


def test_complete_climate_gate_rejects_changed_row_identity(tmp_path: Path) -> None:
    paths = _complete_climate_gate_fixture(tmp_path)
    joined = pd.read_csv(paths["joined_path"])
    joined.loc[len(joined) - 1, "row_id"] = "changed-row-id"
    joined.to_csv(paths["joined_path"], index=False)

    with pytest.raises(RuntimeError, match="row-ID identity"):
        assert_complete_joined_climate(**paths)


def test_complete_climate_gate_rejects_missing_climate_value(tmp_path: Path) -> None:
    paths = _complete_climate_gate_fixture(tmp_path)
    joined = pd.read_csv(paths["joined_path"])
    joined.loc[0, "climate_temp_mean"] = np.nan
    joined.to_csv(paths["joined_path"], index=False)

    with pytest.raises(RuntimeError, match="missing climate feature"):
        assert_complete_joined_climate(**paths)


def test_complete_climate_gate_rejects_uneven_cell_year_product(
    tmp_path: Path,
) -> None:
    paths = _complete_climate_gate_fixture(tmp_path)
    climate = pd.read_csv(paths["climate_path"])
    first_cell = climate.loc[0, ["grid_lat", "grid_lon"]]
    second_cell = climate.loc[7, ["grid_lat", "grid_lon"]]
    assert not first_cell.equals(second_cell)
    climate.loc[0, ["grid_lat", "grid_lon"]] = second_cell.to_numpy()
    climate.loc[0, "base_year"] = 2024
    climate.to_csv(paths["climate_path"], index=False)

    with pytest.raises(RuntimeError, match="exact 2017-2023 cell-year product"):
        assert_complete_joined_climate(**paths)


def test_complete_climate_gate_rejects_non_finite_grid_or_source_coordinate(
    tmp_path: Path,
) -> None:
    paths = _complete_climate_gate_fixture(tmp_path)
    climate = pd.read_csv(paths["climate_path"])
    climate.loc[0, "temperature_response_lat"] = np.nan
    climate.to_csv(paths["climate_path"], index=False)

    with pytest.raises(RuntimeError, match="non-finite climate coordinate"):
        assert_complete_joined_climate(**paths)


def test_complete_climate_gate_rejects_finite_joined_value_tampering(
    tmp_path: Path,
) -> None:
    paths = _complete_climate_gate_fixture(tmp_path)
    joined = pd.read_csv(paths["joined_path"])
    joined.loc[0, "climate_temp_mean"] = 9.25
    joined.to_csv(paths["joined_path"], index=False)

    with pytest.raises(RuntimeError, match="primary joined climate SHA-256"):
        assert_complete_joined_climate(**paths)


def test_complete_climate_gate_rejects_fetch_join_config_mismatch(
    tmp_path: Path,
) -> None:
    paths = _complete_climate_gate_fixture(tmp_path)
    fetch_audit = json.loads(paths["fetch_audit_path"].read_text(encoding="utf-8"))
    fetch_audit["config_sha256"] = "9" * 64
    paths["fetch_audit_path"].write_text(json.dumps(fetch_audit), encoding="utf-8")
    checkpoint = json.loads(
        paths["climate_checkpoint_path"].read_text(encoding="utf-8")
    )
    checkpoint["sha256"]["fetch_audit_json"] = hashlib.sha256(
        paths["fetch_audit_path"].read_bytes()
    ).hexdigest()
    paths["climate_checkpoint_path"].write_text(
        json.dumps(checkpoint), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="fetch audit config.*join audit"):
        assert_complete_joined_climate(**paths)


def test_complete_climate_gate_rejects_fetch_join_request_hash_mismatch(
    tmp_path: Path,
) -> None:
    paths = _complete_climate_gate_fixture(tmp_path)
    join_audit = json.loads(paths["join_audit_path"].read_text(encoding="utf-8"))
    join_audit["request_hashes"]["hydro"] = ["8" * 64]
    paths["join_audit_path"].write_text(json.dumps(join_audit), encoding="utf-8")
    checkpoint = json.loads(
        paths["climate_checkpoint_path"].read_text(encoding="utf-8")
    )
    checkpoint["sha256"]["audit_json"] = hashlib.sha256(
        paths["join_audit_path"].read_bytes()
    ).hexdigest()
    paths["climate_checkpoint_path"].write_text(
        json.dumps(checkpoint), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="request hashes.*fetch audit"):
        assert_complete_joined_climate(**paths)


def test_complete_climate_gate_requires_both_producer_checkpoints(
    tmp_path: Path,
) -> None:
    paths = _complete_climate_gate_fixture(tmp_path)
    paths["climate_checkpoint_path"].unlink()

    with pytest.raises(RuntimeError, match="climate checkpoint is missing"):
        assert_complete_joined_climate(**paths)


@pytest.mark.parametrize(
    "exit_codes",
    [
        {"build_cohort": 0, "tests": 1},
        {"build_cohort": 0},
        {"build_cohort": 0, "tests": 0, "unexpected": 0},
        {"build_cohort": 0, "tests": False},
    ],
)
def test_complete_climate_gate_requires_exact_all_zero_cohort_exit_map(
    tmp_path: Path, exit_codes: dict[str, object]
) -> None:
    paths = _complete_climate_gate_fixture(tmp_path)
    checkpoint = json.loads(
        paths["cohort_checkpoint_path"].read_text(encoding="utf-8")
    )
    checkpoint["exit_codes"] = exit_codes
    paths["cohort_checkpoint_path"].write_text(
        json.dumps(checkpoint), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="cohort checkpoint exit codes"):
        assert_complete_joined_climate(**paths)


@pytest.mark.parametrize(
    "exit_codes",
    [
        {"fetch_climate": 0, "join_climate": 1},
        {"fetch_climate": 0},
        {"fetch_climate": 0, "join_climate": 0, "unexpected": 0},
        {"fetch_climate": False, "join_climate": 0},
    ],
)
def test_complete_climate_gate_requires_exact_all_zero_climate_exit_map(
    tmp_path: Path, exit_codes: dict[str, object]
) -> None:
    paths = _complete_climate_gate_fixture(tmp_path)
    checkpoint = json.loads(
        paths["climate_checkpoint_path"].read_text(encoding="utf-8")
    )
    checkpoint["exit_codes"] = exit_codes
    paths["climate_checkpoint_path"].write_text(
        json.dumps(checkpoint), encoding="utf-8"
    )

    with pytest.raises(RuntimeError, match="climate checkpoint exit codes"):
        assert_complete_joined_climate(**paths)


def test_explicit_fourteen_row_climate_probe_is_refused(tmp_path: Path) -> None:
    paths = _fourteen_row_climate_gate_fixture(tmp_path)

    with pytest.raises(
        RuntimeError,
        match="fetched_cell_count: expected 304, observed 2",
    ):
        assert_complete_joined_climate(**paths)


def test_current_real_climate_product_is_accepted() -> None:
    assert assert_complete_joined_climate() == {
        "requested_cells": 304,
        "era5_land_cells": 304,
        "era5_cells": 89,
        "climate_cell_year_rows": 2128,
        "joined_primary_rows": 3282,
        "row_id_identity": True,
        "missing_climate_values": 0,
    }
