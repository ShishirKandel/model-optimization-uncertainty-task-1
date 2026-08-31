"""Attribute-only access and invariants for the supplied GLO GeoPackage."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


TABLE_NAME = "s2_20172024_ntb_gloid_v1.02"
REQUIRED_COLUMNS = (
    "GLO_ID",
    "COUNTRY",
    "BASIN",
    "AREA_YEAR",
    "AREA",
    "PERIMETER",
    "CONNECTIVITY",
    "ELEVATION_MEAN",
    "ELEVATION_MIN",
    "ELEVATION_MEDIAN",
    "START_DATE",
    "END_DATE",
    "LONGITUDE",
    "LATITUDE",
    "TS_OUTLIER",
    "AREA_UNCERTAINTY",
)


class DataInvariantError(ValueError):
    """Raised when a source table cannot meet Task 1's schema contract."""


def load_glo_attributes(path: Path, table: str = TABLE_NAME) -> pd.DataFrame:
    """Read the analysis attributes, deliberately excluding GeoPackage geometry."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    fields = ", ".join(f'"{column}"' for column in REQUIRED_COLUMNS)
    quoted_table = table.replace('"', '""')
    query = f'SELECT {fields} FROM "{quoted_table}"'
    with sqlite3.connect(source) as connection:
        return pd.read_sql_query(query, connection)


def validate_glo_source(frame: pd.DataFrame) -> dict[str, int]:
    """Return auditable data-contract counts after enforcing the schema."""

    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise DataInvariantError(f"missing source columns: {missing}")

    nepal = frame.loc[frame["COUNTRY"].eq("Nepal"), list(REQUIRED_COLUMNS)]
    return {
        "total_rows": int(len(frame)),
        "nepal_rows": int(len(nepal)),
        "nepal_lakes": int(nepal["GLO_ID"].nunique()),
        "duplicate_lake_years": int(nepal.duplicated(["GLO_ID", "AREA_YEAR"]).sum()),
        "missing_required_nepal_values": int(nepal.isna().sum().sum()),
        "non_positive_nepal_areas": int(nepal["AREA"].le(0).fillna(False).sum()),
    }
