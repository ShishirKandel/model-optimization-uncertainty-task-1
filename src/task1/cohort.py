"""Leakage-safe annual-history features and consecutive lake transitions."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


_MODEL_FEATURE_COLUMNS = (
    "log_area",
    "log_perimeter",
    "compactness",
    "previous_log_change",
    "missing_previous_change",
    "past_three_year_log_area_slope",
    "missing_past_three_year_log_area_slope",
    "relative_area_uncertainty",
    "ELEVATION_MEAN",
    "elevation_lower_spread_m",
    "CONNECTIVITY",
    "LATITUDE",
    "LONGITUDE",
    # Basin is known at the base-time cutoff; later LOBO FeatureSpecs must exclude it.
    "BASIN",
)


def add_past_three_year_slope(annual: pd.DataFrame) -> pd.DataFrame:
    """Add a log-area slope from observations in exactly ``t-2`` through ``t``."""

    result = annual.copy()
    slopes = pd.Series(np.nan, index=result.index, dtype=float)
    for _, lake in result.groupby("GLO_ID", sort=False):
        years = lake["AREA_YEAR"].to_numpy(dtype=float)
        log_areas = lake["log_area"].to_numpy(dtype=float)
        indexes = lake.index.to_numpy()
        for position, year in enumerate(years):
            start = np.searchsorted(years, year - 2, side="left")
            window_years = years[start : position + 1]
            if len(window_years) >= 2:
                slopes.loc[indexes[position]] = np.polyfit(
                    window_years, log_areas[start : position + 1], deg=1
                )[0]
    result["past_three_year_log_area_slope"] = slopes
    result["missing_past_three_year_log_area_slope"] = slopes.isna().astype(int)
    return result


def add_history_features(annual: pd.DataFrame) -> pd.DataFrame:
    """Return annual records with features available at each base-year cutoff."""

    ordered = annual.sort_values(["GLO_ID", "AREA_YEAR"], kind="stable").copy()
    if ordered[["AREA", "PERIMETER"]].le(0).any().any():
        raise ValueError("history features require positive area and perimeter")
    ordered["log_area"] = np.log(ordered["AREA"])
    ordered["log_perimeter"] = np.log(ordered["PERIMETER"])
    previous_year = ordered.groupby("GLO_ID", sort=False)["AREA_YEAR"].shift()
    previous_log = ordered.groupby("GLO_ID", sort=False)["log_area"].shift()
    consecutive = ordered["AREA_YEAR"].sub(previous_year).eq(1)
    ordered["previous_log_change"] = ordered["log_area"].sub(previous_log).where(consecutive)
    ordered["missing_previous_change"] = ordered["previous_log_change"].isna().astype(int)
    ordered["compactness"] = 4.0 * np.pi * ordered["AREA"] / ordered["PERIMETER"].pow(2)
    ordered["relative_area_uncertainty"] = ordered["AREA_UNCERTAINTY"] / ordered["AREA"]
    ordered["elevation_lower_spread_m"] = ordered["ELEVATION_MEAN"] - ordered["ELEVATION_MIN"]
    return add_past_three_year_slope(ordered)


def transition_targets(base: pd.DataFrame, nxt: pd.DataFrame) -> pd.DataFrame:
    """Calculate next-year outcomes without allowing them into base features."""

    delta = nxt["AREA"].to_numpy() - base["AREA"].to_numpy()
    uncertainty_bound = base["AREA_UNCERTAINTY"].to_numpy() + nxt["AREA_UNCERTAINTY"].to_numpy()
    clear_direction = np.where(
        delta > uncertainty_bound, 1.0, np.where(delta < -uncertainty_bound, 0.0, np.nan)
    )
    return pd.DataFrame(
        {
            "proportional_change": delta / base["AREA"].to_numpy(),
            "log_ratio": np.log(nxt["AREA"].to_numpy() / base["AREA"].to_numpy()),
            "expansion": (delta > 0).astype(int),
            "clear_direction": clear_direction,
            "uncertainty_ambiguous": (np.abs(delta) <= uncertainty_bound).astype(int),
        }
    )


def _size_group(area: pd.Series, minimum_area: float) -> pd.Series:
    return pd.Series(
        np.where(area.ge(minimum_area), "primary_or_larger", "below_primary_threshold"),
        index=area.index,
        dtype="object",
    )


def build_transitions(annual: pd.DataFrame, min_area: float) -> pd.DataFrame:
    """Build valid ``(t, t+1)`` pairs, filtering solely on base-year area."""

    features = add_history_features(annual)
    base = features.copy()
    base["target_year"] = base["AREA_YEAR"] + 1
    target = annual.loc[:, ["GLO_ID", "AREA_YEAR", "AREA", "AREA_UNCERTAINTY"]].rename(
        columns={
            "AREA_YEAR": "target_year",
            "AREA": "target_area",
            "AREA_UNCERTAINTY": "target_uncertainty",
        }
    )
    pairs = base.merge(target, how="inner", on=["GLO_ID", "target_year"], validate="one_to_one")
    pairs = pairs.loc[
        pairs["AREA"].gt(0) & pairs["target_area"].gt(0) & pairs["AREA"].ge(min_area)
    ].copy()
    pairs = pairs.sort_values(["GLO_ID", "AREA_YEAR"], kind="stable").reset_index(drop=True)
    base_for_target = pairs.loc[:, ["AREA", "AREA_UNCERTAINTY"]]
    next_for_target = pairs.loc[:, ["target_area", "target_uncertainty"]].rename(
        columns={"target_area": "AREA", "target_uncertainty": "AREA_UNCERTAINTY"}
    )
    targets = transition_targets(base_for_target, next_for_target)
    transitions = pd.DataFrame(
        {
            "row_id": [
                f"{lake_id}:{int(year)}:{int(target_year)}"
                for lake_id, year, target_year in zip(
                    pairs["GLO_ID"], pairs["AREA_YEAR"], pairs["target_year"], strict=True
                )
            ],
            "GLO_ID": pairs["GLO_ID"].to_numpy(),
            "base_year": pairs["AREA_YEAR"].to_numpy(),
            "target_year": pairs["target_year"].to_numpy(),
            "BASIN": pairs["BASIN"].to_numpy(),
            "CONNECTIVITY": pairs["CONNECTIVITY"].to_numpy(),
            "base_area": pairs["AREA"].to_numpy(),
            "base_uncertainty": pairs["AREA_UNCERTAINTY"].to_numpy(),
            "target_area": pairs["target_area"].to_numpy(),
            "target_uncertainty": pairs["target_uncertainty"].to_numpy(),
            "size_group": _size_group(pairs["AREA"], 0.028).to_numpy(),
            "base_ts_outlier": pairs["TS_OUTLIER"].to_numpy(),
        }
    )
    for column in _MODEL_FEATURE_COLUMNS:
        transitions[column] = pairs[column].to_numpy()
    return pd.concat([transitions, targets], axis=1)


def _value_counts(frame: pd.DataFrame, column: str) -> dict[object, int]:
    counts = frame[column].value_counts(dropna=False).sort_index()
    return {key.item() if isinstance(key, np.generic) else key: int(value) for key, value in counts.items()}


def cohort_audit(transitions: pd.DataFrame) -> dict[str, object]:
    """Summarise cohort volume, attrition strata, and uncertainty sensitivity."""

    development = transitions.loc[transitions["target_year"].lt(2024)]
    clear = transitions.loc[transitions["clear_direction"].notna()]
    return {
        "transition_count": int(len(transitions)),
        "lake_count": int(transitions["GLO_ID"].nunique()),
        "target_year_counts": _value_counts(transitions, "target_year"),
        "basin_counts": _value_counts(transitions, "BASIN"),
        "connectivity_counts": _value_counts(transitions, "CONNECTIVITY"),
        "size_group_counts": _value_counts(transitions, "size_group"),
        "development_transition_count": int(len(development)),
        "final_year_transition_count": int(transitions["target_year"].eq(2024).sum()),
        "clear_direction_count": int(len(clear)),
        "development_clear_direction_count": int(clear["target_year"].lt(2024).sum()),
    }


def model_feature_columns(transitions: pd.DataFrame) -> tuple[str, ...]:
    """Return the fixed predictor contract after checking every feature exists."""

    missing = set(_MODEL_FEATURE_COLUMNS) - set(transitions.columns)
    if missing:
        raise ValueError(f"transition frame lacks model features: {sorted(missing)}")
    return _MODEL_FEATURE_COLUMNS


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Atomically replace a deterministic CSV on the destination filesystem."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
        )
        temporary = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            frame.to_csv(stream, index=False, lineterminator="\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
