"""Resumable, validated composite Open-Meteo climate retrieval and safe joins."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Callable, Iterable
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .source import DataInvariantError

ARCHIVE_ENDPOINT = "https://archive-api.open-meteo.com/v1/archive"
TEMPERATURE_VARIABLES = ("temperature_2m_mean",)
HYDRO_VARIABLES = ("precipitation_sum", "snowfall_sum")
DAILY_VARIABLES = TEMPERATURE_VARIABLES + HYDRO_VARIABLES
EXPECTED_UNITS = {"temperature_2m_mean": "\u00b0C", "precipitation_sum": "mm", "snowfall_sum": "cm"}
Transport = Callable[[str, dict[str, str]], tuple[int, bytes]]
Sleeper = Callable[[float], None]


@dataclass(frozen=True)
class ClimateSource:
    name: str
    model: str
    daily_variables: tuple[str, ...]
    cache_directory: str
    resolution: float


DEFAULT_SOURCES = (
    ClimateSource("temperature", "era5_land", TEMPERATURE_VARIABLES, "era5_land", 0.1),
    ClimateSource("hydro", "era5", HYDRO_VARIABLES, "era5", 0.25),
)


@dataclass(frozen=True)
class ClimateRequest:
    coordinates: tuple[tuple[float, float], ...]
    start_date: str
    end_date: str
    endpoint: str = ARCHIVE_ENDPOINT
    model: str = "era5_land"
    daily_variables: tuple[str, ...] = DAILY_VARIABLES
    timezone: str = "GMT"
    cell_selection: str = "nearest"
    elevation: str = "nan"

    @classmethod
    def for_coordinates(cls, coordinates: Iterable[tuple[float, float]], *, start_date: str, end_date: str, **kwargs: object) -> "ClimateRequest":
        normalized = tuple(sorted({(float(lat), float(lon)) for lat, lon in coordinates}))
        if not normalized:
            raise ValueError("a climate request needs at least one coordinate")
        if len(normalized) > 25:
            raise ValueError("a climate request may contain at most 25 coordinates")
        return cls(coordinates=normalized, start_date=start_date, end_date=end_date, **kwargs)

    @property
    def params(self) -> dict[str, str]:
        latitudes, longitudes = zip(*self.coordinates, strict=True)
        return {"latitude": ",".join(_format_coordinate(value) for value in latitudes), "longitude": ",".join(_format_coordinate(value) for value in longitudes), "start_date": self.start_date, "end_date": self.end_date, "daily": ",".join(self.daily_variables), "models": self.model, "timezone": self.timezone, "cell_selection": self.cell_selection, "elevation": ",".join([self.elevation] * len(self.coordinates))}

    @property
    def sha256(self) -> str:
        canonical = json.dumps({"coordinates": self.coordinates, "params": self.params, "endpoint": self.endpoint}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _format_coordinate(value: float) -> str:
    rendered = f"{value:.2f}"
    return f"{value:.1f}" if rendered.endswith("00") else rendered.rstrip("0")


def nearest_grid_cell(lat: float, lon: float) -> tuple[float, float]:
    if not math.isfinite(lat) or not math.isfinite(lon):
        raise DataInvariantError("climate coordinates must be finite")
    return (math.floor(lat * 10 + 0.5) / 10, math.floor(lon * 10 + 0.5) / 10)


def build_grid_manifest(transitions: pd.DataFrame) -> pd.DataFrame:
    missing = sorted({"LATITUDE", "LONGITUDE"} - set(transitions.columns))
    if missing:
        raise DataInvariantError(f"transition frame lacks climate coordinates: {missing}")
    cells = [nearest_grid_cell(float(lat), float(lon)) for lat, lon in zip(transitions["LATITUDE"], transitions["LONGITUDE"], strict=True)]
    return pd.DataFrame(sorted(set(cells)), columns=["grid_lat", "grid_lon"])



def _round_to_resolution(value: float, resolution: float) -> float:
    if not math.isfinite(value) or not math.isfinite(resolution) or resolution <= 0:
        raise DataInvariantError("source grid coordinates and resolution must be finite and positive")
    decimals = 1 if math.isclose(resolution, 0.1) else 2 if math.isclose(resolution, 0.25) else max(0, int(round(-math.log10(resolution))))
    return round(math.floor(value / resolution + 0.5) * resolution, decimals)


def build_source_grid_mapping(manifest: pd.DataFrame, *, resolution: float, source_name: str) -> pd.DataFrame:
    required = {"grid_lat", "grid_lon"}
    if missing := sorted(required - set(manifest.columns)):
        raise DataInvariantError(f"grid manifest lacks columns: {missing}")
    if manifest.duplicated(["grid_lat", "grid_lon"]).any():
        raise DataInvariantError("duplicate requested climate grid key")
    result = manifest.loc[:, ["grid_lat", "grid_lon"]].copy()
    result["source_lat"] = [_round_to_resolution(float(value), resolution) for value in result["grid_lat"]]
    result["source_lon"] = [_round_to_resolution(float(value), resolution) for value in result["grid_lon"]]
    result["climate_source"] = source_name
    return result.sort_values(["grid_lat", "grid_lon"], kind="stable").reset_index(drop=True)


def expand_source_annual(annual: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    source_keys = ["source_lat", "source_lon"]
    if {"grid_lat", "grid_lon", *source_keys} - set(mapping.columns) or {"grid_lat", "grid_lon", "base_year"} - set(annual.columns):
        raise DataInvariantError("missing source climate mapping")
    if mapping.duplicated(["grid_lat", "grid_lon"]).any() or annual.duplicated(["grid_lat", "grid_lon", "base_year"]).any():
        raise DataInvariantError("duplicate source climate mapping")
    source = annual.rename(columns={"grid_lat": "source_lat", "grid_lon": "source_lon"})
    if mapping.merge(source[source_keys].drop_duplicates(), on=source_keys, how="left", indicator=True)["_merge"].ne("both").any(): raise DataInvariantError("missing source climate mapping")
    expanded = source.merge(mapping, on=source_keys, how="left", validate="many_to_many").sort_values(["grid_lat", "grid_lon", "base_year"], kind="stable").reset_index(drop=True)
    features = [name for name in ("climate_temp_mean", "climate_temp_std", "climate_precip_sum", "climate_snowfall_sum") if name in expanded.columns]
    if not features or expanded[features].isna().any().any() or expanded["base_year"].isna().any():
        raise DataInvariantError("missing source climate mapping")
    return expanded
def _expected_dates(start_date: str, end_date: str) -> list[str]:
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start > end:
        raise DataInvariantError("climate request start date must not follow its end date")
    return pd.date_range(start, end, freq="D").strftime("%Y-%m-%d").tolist()


def _responses(payload: object) -> list[dict[str, object]]:
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list) and all(isinstance(item, dict) for item in payload):
        return payload
    raise DataInvariantError("climate response must be an object or list of objects")


def parse_climate_response(payload: object, *, expected_coordinates: Iterable[tuple[float, float]], start_date: str | None = None, end_date: str | None = None, daily_variables: tuple[str, ...] = DAILY_VARIABLES, source_name: str = "combined", model: str = "unknown") -> pd.DataFrame:
    """Map response sequence to requested grid keys, retaining provider-grid diagnostics."""
    expected = tuple((float(lat), float(lon)) for lat, lon in expected_coordinates)
    responses = _responses(payload)
    if len(responses) != len(expected):
        raise DataInvariantError("climate response coordinate count does not match request")
    expected_dates = _expected_dates(start_date, end_date) if start_date and end_date else None
    rows: list[pd.DataFrame] = []
    matched: list[tuple[dict[str, object], tuple[float, float]]] = []
    used: set[int] = set()
    for response in responses:
        try:
            response_lat, response_lon = float(response["latitude"]), float(response["longitude"])
        except (KeyError, TypeError, ValueError) as error:
            raise DataInvariantError("climate response lacks required location fields") from error
        candidates = [index for index, (lat, lon) in enumerate(expected) if index not in used and math.isclose(response_lat, lat, abs_tol=1e-3) and math.isclose(response_lon, lon, abs_tol=1e-3)]
        if len(candidates) != 1:
            raise DataInvariantError("unmatched or duplicate climate response coordinate")
        used.add(candidates[0]); matched.append((response, expected[candidates[0]]))
    for response, (grid_lat, grid_lon) in matched:
        try:
            response_lat, response_lon = float(response["latitude"]), float(response["longitude"])
            timezone, units, daily = response["timezone"], response["daily_units"], response["daily"]
        except (KeyError, TypeError, ValueError) as error:
            raise DataInvariantError("climate response lacks required location or daily fields") from error
        if not math.isfinite(response_lat) or not math.isfinite(response_lon):
            raise DataInvariantError("climate response coordinates must be finite")
        if timezone != "GMT":
            raise DataInvariantError("climate response timezone must be GMT")
        if not isinstance(units, dict) or any(units.get(name) != EXPECTED_UNITS[name] for name in daily_variables):
            raise DataInvariantError("unexpected climate daily units")
        if not isinstance(daily, dict):
            raise DataInvariantError("climate response daily data must be an object")
        values: dict[str, object] = {"date": daily.get("time")}
        values.update({name: daily.get(name) for name in daily_variables})
        if any(not isinstance(series, list) for series in values.values()):
            raise DataInvariantError("climate response daily series must be lists")
        dates = values["date"]
        if len(set(dates)) != len(dates):
            raise DataInvariantError("duplicate daily dates")
        if expected_dates is not None and dates != expected_dates:
            raise DataInvariantError("incomplete daily date coverage")
        if len({len(series) for series in values.values()}) != 1:
            raise DataInvariantError("climate response daily series lengths differ")
        parsed_dates = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
        if parsed_dates.isna().any():
            raise DataInvariantError("invalid climate daily date")
        numeric = {name: np.asarray(values[name], dtype=float) for name in daily_variables}
        if any(not np.isfinite(series).all() for series in numeric.values()):
            raise DataInvariantError("climate daily values must be finite")
        rows.append(pd.DataFrame({"grid_lat": grid_lat, "grid_lon": grid_lon, "response_lat": response_lat, "response_lon": response_lon, "grid_offset_lat": response_lat - grid_lat, "grid_offset_lon": response_lon - grid_lon, "climate_source": source_name, "climate_model": model, "date": parsed_dates, **numeric}))
    return pd.concat(rows, ignore_index=True)


def aggregate_climate_daily(daily: pd.DataFrame) -> pd.DataFrame:
    required = {"grid_lat", "grid_lon", "date"}
    variables = tuple(name for name in DAILY_VARIABLES if name in daily.columns)
    if missing := sorted(required - set(daily.columns)):
        raise DataInvariantError(f"daily climate frame lacks columns: {missing}")
    if not variables:
        raise DataInvariantError("daily climate frame lacks requested source variables")
    frame = daily.copy(); frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any() or frame.duplicated(["grid_lat", "grid_lon", "date"]).any():
        raise DataInvariantError("daily climate dates must be valid and unique per grid cell")
    if not np.isfinite(frame[list(variables)].to_numpy(dtype=float)).all():
        raise DataInvariantError("daily climate values must be finite")
    frame["base_year"] = frame["date"].dt.year + frame["date"].dt.month.eq(12).astype(int)
    records: list[dict[str, object]] = []
    for (grid_lat, grid_lon, base_year), window in frame.groupby(["grid_lat", "grid_lon", "base_year"], sort=True):
        expected = pd.date_range(f"{base_year - 1}-12-01", f"{base_year}-11-30", freq="D")
        if list(window.sort_values("date")["date"]) != list(expected):
            raise DataInvariantError("incomplete daily date coverage")
        record: dict[str, object] = {"grid_lat": float(grid_lat), "grid_lon": float(grid_lon), "base_year": int(base_year)}
        source = str(window["climate_source"].iloc[0]) if "climate_source" in window else "combined"
        if source != "combined":
            for field in ("response_lat", "response_lon", "grid_offset_lat", "grid_offset_lon", "climate_model"):
                if field in window:
                    record[f"{source}_{field}"] = window[field].iloc[0]
        if "temperature_2m_mean" in variables:
            values = window["temperature_2m_mean"].to_numpy(dtype=float); record["climate_temp_mean"] = float(values.mean()); record["climate_temp_std"] = float(values.std(ddof=1))
        if "precipitation_sum" in variables:
            record["climate_precip_sum"] = float(window["precipitation_sum"].sum())
        if "snowfall_sum" in variables:
            record["climate_snowfall_sum"] = float(window["snowfall_sum"].sum())
        records.append(record)
    return pd.DataFrame(records)


def combine_climate_sources(temperature: pd.DataFrame, hydro: pd.DataFrame) -> pd.DataFrame:
    keys = ["grid_lat", "grid_lon", "base_year"]
    required_temperature = set(keys + ["climate_temp_mean", "climate_temp_std"])
    required_hydro = set(keys + ["climate_precip_sum", "climate_snowfall_sum"])
    if required_temperature - set(temperature.columns) or required_hydro - set(hydro.columns):
        raise DataInvariantError("missing climate source component")
    if temperature.duplicated(keys).any() or hydro.duplicated(keys).any():
        raise DataInvariantError("duplicate climate cell-year")
    merged = temperature.merge(hydro, on=keys, how="inner", validate="one_to_one", suffixes=("", "_hydro"))
    if len(merged) != len(temperature) or len(merged) != len(hydro):
        raise DataInvariantError("missing climate source component")
    merged["climate_source_composite"] = "era5_land temperature + era5 hydro"
    return merged


def _default_transport(endpoint: str, params: dict[str, str]) -> tuple[int, bytes]:
    try:
        with urlopen(f"{endpoint}?{urlencode(params)}", timeout=120) as response:
            return int(response.status), response.read()
    except HTTPError as error:
        return int(error.code), error.read()


def _validated_payload(raw: bytes, request: ClimateRequest, source: ClimateSource) -> pd.DataFrame:
    try: payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error: raise DataInvariantError("climate response is not valid UTF-8 JSON") from error
    return parse_climate_response(payload, expected_coordinates=request.coordinates, start_date=request.start_date, end_date=request.end_date, daily_variables=source.daily_variables, source_name=source.name, model=source.model)


def fetch_batch(request: ClimateRequest, cache_dir: Path, *, transport: Transport = _default_transport, sleeper: Sleeper = time.sleep, max_attempts: int = 7, source: ClimateSource | None = None) -> Path:
    if max_attempts < 1: raise ValueError("max_attempts must be positive")
    source = source or ClimateSource("combined", request.model, request.daily_variables, "", 0.1)
    cache = Path(cache_dir); cache.mkdir(parents=True, exist_ok=True); destination = cache / f"{request.sha256}.json"
    if destination.exists(): _validated_payload(destination.read_bytes(), request, source); return destination
    temporary: Path | None = None
    try:
        for attempt in range(max_attempts):
            status, raw = transport(request.endpoint, request.params)
            if status == 200:
                _validated_payload(raw, request, source)
                descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".part", dir=cache); temporary = Path(temporary_name)
                with os.fdopen(descriptor, "wb") as stream: stream.write(raw); stream.flush(); os.fsync(stream.fileno())
                os.replace(temporary, destination); return destination
            if status != 429 and not 500 <= status <= 599: raise RuntimeError(f"climate archive HTTP {status}")
            if attempt == max_attempts - 1: raise RuntimeError(f"climate archive HTTP {status} after {max_attempts} attempts")
            sleeper(float(2**attempt))
    except BaseException:
        if temporary is not None: temporary.unlink(missing_ok=True)
        raise
    raise AssertionError("unreachable")


def fetch_climate_table(transitions: pd.DataFrame, *, start_date: str, end_date: str, cache_dir: Path, batch_size: int = 25, limit_cells: int | None = None, transport: Transport = _default_transport, sleeper: Sleeper = time.sleep, request_options: dict[str, object] | None = None, sources: tuple[ClimateSource, ...] = DEFAULT_SOURCES) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    if not 1 <= batch_size <= 25: raise ValueError("climate batch_size must be between 1 and 25")
    manifest = build_grid_manifest(transitions); manifest = manifest.iloc[:limit_cells].copy() if limit_cells is not None else manifest
    options = request_options or {}
    source_tables: dict[str, pd.DataFrame] = {}; request_hashes: dict[str, list[str]] = {}
    for source in sources:
        mapping = build_source_grid_mapping(manifest, resolution=source.resolution, source_name=source.name)
        cells = list(mapping[["source_lat", "source_lon"]].drop_duplicates().sort_values(["source_lat", "source_lon"]).itertuples(index=False, name=None))
        daily_frames: list[pd.DataFrame] = []; hashes: list[str] = []
        for index in range(0, len(cells), batch_size):
            request = ClimateRequest.for_coordinates(cells[index:index + batch_size], start_date=start_date, end_date=end_date, model=source.model, daily_variables=source.daily_variables, **options)
            path = fetch_batch(request, Path(cache_dir) / source.cache_directory, transport=transport, sleeper=sleeper, source=source)
            hashes.append(path.stem); daily_frames.append(_validated_payload(path.read_bytes(), request, source))
        if not daily_frames: raise DataInvariantError("grid manifest contains no climate cells")
        source_tables[source.name] = expand_source_annual(aggregate_climate_daily(pd.concat(daily_frames, ignore_index=True)), mapping); request_hashes[source.name] = hashes
    return combine_climate_sources(source_tables["temperature"], source_tables["hydro"]), request_hashes


def join_climate(transitions: pd.DataFrame, climate: pd.DataFrame) -> pd.DataFrame:
    transition_required = {"base_year", "target_year", "LATITUDE", "LONGITUDE"}; climate_required = {"grid_lat", "grid_lon", "base_year", "climate_temp_mean", "climate_temp_std", "climate_precip_sum", "climate_snowfall_sum"}
    if missing := sorted(transition_required - set(transitions.columns)): raise DataInvariantError(f"transition frame lacks climate join columns: {missing}")
    if missing := sorted(climate_required - set(climate.columns)): raise DataInvariantError(f"climate frame lacks climate feature columns: {missing}")
    if "target_year" in climate.columns: raise DataInvariantError("target-year climate is forbidden")
    if transitions["base_year"].ge(transitions["target_year"]).any(): raise DataInvariantError("climate join requires base year before target year")
    if climate.duplicated(["grid_lat", "grid_lon", "base_year"]).any(): raise DataInvariantError("duplicate climate cell-year")
    result = transitions.copy(); result[["grid_lat", "grid_lon"]] = pd.DataFrame([nearest_grid_cell(float(lat), float(lon)) for lat, lon in zip(result["LATITUDE"], result["LONGITUDE"], strict=True)], index=result.index)
    before = len(result); result = result.merge(climate, on=["grid_lat", "grid_lon", "base_year"], how="left", validate="many_to_one", sort=False)
    if len(result) != before: raise DataInvariantError("climate join changed transition row count")
    if result[["climate_temp_mean", "climate_temp_std", "climate_precip_sum", "climate_snowfall_sum"]].isna().any().any(): raise DataInvariantError("climate join has missing climate values")
    return result