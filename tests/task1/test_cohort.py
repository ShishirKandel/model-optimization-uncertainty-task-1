from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.task1.cohort import add_history_features, build_transitions, cohort_audit
from src.task1.source import load_glo_attributes


def tiny_annual(
    years: list[int],
    areas: list[float],
    *,
    lake_id: int = 1,
    uncertainties: list[float] | None = None,
) -> pd.DataFrame:
    """Build a hand-checkable complete annual lake fixture."""

    count = len(years)
    return pd.DataFrame(
        {
            "GLO_ID": [lake_id] * count,
            "COUNTRY": ["Nepal"] * count,
            "BASIN": ["Koshi"] * count,
            "AREA_YEAR": years,
            "AREA": areas,
            "PERIMETER": [4.0] * count,
            "CONNECTIVITY": [1] * count,
            "ELEVATION_MEAN": [5000.0] * count,
            "ELEVATION_MIN": [4900.0] * count,
            "ELEVATION_MEDIAN": [4950.0] * count,
            "START_DATE": ["2017-01-01"] * count,
            "END_DATE": ["2017-12-31"] * count,
            "LONGITUDE": [86.0] * count,
            "LATITUDE": [28.0] * count,
            "TS_OUTLIER": [0] * count,
            "AREA_UNCERTAINTY": uncertainties if uncertainties is not None else [0.01] * count,
        }
    )


def test_only_consecutive_years_form_transitions() -> None:
    annual = tiny_annual(years=[2017, 2018, 2020], areas=[1.0, 1.1, 2.0])

    result = build_transitions(annual, min_area=0.0)

    assert result[["base_year", "target_year"]].values.tolist() == [[2017, 2018]]


def test_threshold_uses_baseline_area_and_retains_smaller_target() -> None:
    annual = tiny_annual(years=[2017, 2018, 2019], areas=[0.030, 0.010, 0.040])

    result = build_transitions(annual, min_area=0.028)

    assert result[["base_year", "target_year", "base_area", "target_area"]].values.tolist() == [
        [2017, 2018, 0.030, 0.010]
    ]


def test_history_slope_uses_exact_t_minus_two_to_t_window() -> None:
    annual = tiny_annual(
        years=[2015, 2016, 2017, 2018, 2020],
        areas=[1_000_000.0, 1.0, 2.0, 4.0, 1_000_000.0],
    )

    result = add_history_features(annual)
    base_2018 = result.loc[result["AREA_YEAR"].eq(2018)].iloc[0]

    assert base_2018["past_three_year_log_area_slope"] == pytest.approx(math.log(2.0))
    assert base_2018["missing_past_three_year_log_area_slope"] == 0


def test_history_slope_allows_two_points_but_not_observations_before_window() -> None:
    annual = tiny_annual(years=[2015, 2016, 2018], areas=[1_000_000.0, 1.0, 4.0])

    result = add_history_features(annual)
    base_2018 = result.loc[result["AREA_YEAR"].eq(2018)].iloc[0]

    assert base_2018["past_three_year_log_area_slope"] == pytest.approx(math.log(2.0))
    assert base_2018["missing_past_three_year_log_area_slope"] == 0


def test_expansion_remains_ordinary_while_clear_direction_uses_summed_error_bound() -> None:
    annual = pd.concat(
        [
            tiny_annual([2017, 2018], [1.0, 1.05], lake_id=1, uncertainties=[0.04, 0.04]),
            tiny_annual([2017, 2018], [1.0, 0.95], lake_id=2, uncertainties=[0.04, 0.04]),
            tiny_annual([2017, 2018], [1.0, 1.10], lake_id=3, uncertainties=[0.04, 0.04]),
        ],
        ignore_index=True,
    )

    result = build_transitions(annual, min_area=0.0).sort_values("GLO_ID")

    assert result["expansion"].tolist() == [1, 0, 1]
    assert result["clear_direction"].iloc[:2].isna().all()
    assert result["clear_direction"].iloc[2] == 1.0
    assert result["uncertainty_ambiguous"].tolist() == [1, 1, 0]


def test_cohort_audit_reports_real_transition_discriminator_counts() -> None:
    annual = load_glo_attributes(Path("data/raw/S2_20172024_NTB_GLOID_v1.02.gpkg"))
    nepal = annual.loc[annual["COUNTRY"].eq("Nepal")]

    all_audit = cohort_audit(build_transitions(nepal, min_area=0.0))
    primary_audit = cohort_audit(build_transitions(nepal, min_area=0.028))

    assert all_audit["transition_count"] == 8651
    assert all_audit["lake_count"] == 1702
    assert all_audit["target_year_counts"] == {
        2018: 1300,
        2019: 1235,
        2020: 1323,
        2021: 1246,
        2022: 1083,
        2023: 1103,
        2024: 1361,
    }
    assert primary_audit["transition_count"] == 3282
    assert primary_audit["lake_count"] == 566
    assert primary_audit["development_transition_count"] == 2804
    assert primary_audit["final_year_transition_count"] == 478
    assert primary_audit["clear_direction_count"] == 160
    assert primary_audit["development_clear_direction_count"] == 146
    assert primary_audit["target_year_counts"] == {
        2018: 482,
        2019: 466,
        2020: 481,
        2021: 480,
        2022: 447,
        2023: 448,
        2024: 478,
    }


def test_cohort_checkpoint_records_fresh_audit_and_csv_hashes() -> None:
    checkpoint = Path("artifacts/checkpoints/task1_cohort.json")

    assert checkpoint.is_file()
    saved = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["commits"] == "N/A"
    assert saved["exit_codes"] == {"build_cohort": 0, "tests": 0}
    assert saved["observed_row_counts"] == {"all_transitions": 8651, "primary_cohort": 3282}
    assert set(saved["sha256"]) == {
        "all_transitions_csv",
        "audit_json",
        "primary_cohort_csv",
    }
