from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.task1.cohort import build_transitions, model_feature_columns
from src.task1.source import load_glo_attributes


def tiny_annual(years: list[int], areas: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "GLO_ID": [1] * len(years),
            "COUNTRY": ["Nepal"] * len(years),
            "BASIN": ["Koshi"] * len(years),
            "AREA_YEAR": years,
            "AREA": areas,
            "PERIMETER": [4.0] * len(years),
            "CONNECTIVITY": [1] * len(years),
            "ELEVATION_MEAN": [5000.0] * len(years),
            "ELEVATION_MIN": [4900.0] * len(years),
            "ELEVATION_MEDIAN": [4950.0] * len(years),
            "START_DATE": ["2017-01-01"] * len(years),
            "END_DATE": ["2017-12-31"] * len(years),
            "LONGITUDE": [86.0] * len(years),
            "LATITUDE": [28.0] * len(years),
            "TS_OUTLIER": [0] * len(years),
            "AREA_UNCERTAINTY": [0.01] * len(years),
        }
    )


def test_target_and_full_series_fields_are_not_model_features() -> None:
    annual = load_glo_attributes(Path("data/raw/S2_20172024_NTB_GLOID_v1.02.gpkg"))
    nepal = annual.loc[annual["COUNTRY"].eq("Nepal")]

    result = build_transitions(nepal, min_area=0.028)

    forbidden = {
        "TS_OUTLIER",
        "GLO_ID",
        "target_area",
        "target_uncertainty",
        "proportional_change",
        "log_ratio",
        "expansion",
        "clear_direction",
        "uncertainty_ambiguous",
    }
    assert forbidden.isdisjoint(set(model_feature_columns(result)))


def test_basin_is_a_base_time_predictor_for_non_lobo_models() -> None:
    transition = build_transitions(tiny_annual([2017, 2018], [1.0, 1.1]), min_area=0.0)

    assert "BASIN" in model_feature_columns(transition)


def test_mutating_target_area_changes_only_targets_not_declared_model_features() -> None:
    annual = tiny_annual(years=[2017, 2018], areas=[1.0, 1.1])
    mutated = annual.copy()
    mutated.loc[mutated["AREA_YEAR"].eq(2018), "AREA"] = 2.0

    original_transition = build_transitions(annual, min_area=0.0)
    mutated_transition = build_transitions(mutated, min_area=0.0)

    features = list(model_feature_columns(original_transition))
    pd.testing.assert_frame_equal(original_transition[features], mutated_transition[features])
    assert original_transition.loc[0, "target_area"] == 1.1
    assert mutated_transition.loc[0, "target_area"] == 2.0
    assert original_transition.loc[0, "log_ratio"] != mutated_transition.loc[0, "log_ratio"]
