from __future__ import annotations

import json
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pandas as pd
import pytest

from src.task1 import cli, climate as climate_module
from src.task1.climate import ClimateRequest, _default_transport, aggregate_climate_daily, build_grid_manifest, fetch_batch, join_climate, nearest_grid_cell, parse_climate_response
from src.task1.source import DataInvariantError

@pytest.fixture
def transitions() -> pd.DataFrame:
    return pd.DataFrame({"row_id": ["lake-a:2017:2018", "lake-b:2017:2018", "lake-c:2018:2019"], "base_year": [2017, 2017, 2018], "target_year": [2018, 2018, 2019], "LATITUDE": [27.654, 27.651, 28.01], "LONGITUDE": [86.712, 86.711, 87.01]})


@pytest.fixture
def climate() -> pd.DataFrame:
    return pd.DataFrame({"grid_lat": [27.7, 28.0], "grid_lon": [86.7, 87.0], "base_year": [2017, 2018], "climate_temp_mean": [-2.0, -1.0], "climate_temp_std": [1.0, 2.0], "climate_precip_sum": [6.0, 15.0], "climate_snowfall_sum": [1.5, 2.0]})


def _fixture_payload() -> list[dict[str, object]]:
    dates = pd.date_range("2016-12-01", "2017-11-30", freq="D").strftime("%Y-%m-%d").tolist()

    def response(
        latitude: float,
        longitude: float,
        temperature: float,
        precipitation: float,
        snowfall: float,
    ) -> dict[str, object]:
        count = len(dates)
        return {
            "latitude": latitude,
            "longitude": longitude,
            "timezone": "GMT",
            "daily_units": {
                "time": "iso8601",
                "temperature_2m_mean": "\u00b0C",
                "precipitation_sum": "mm",
                "snowfall_sum": "cm",
            },
            "daily": {
                "time": dates.copy(),
                "temperature_2m_mean": [temperature] * count,
                "precipitation_sum": [precipitation] * count,
                "snowfall_sum": [snowfall] * count,
            },
        }

    return [
        response(27.7, 86.7, -2.0, 1.0, 0.5),
        response(28.0, 87.0, 0.0, 4.0, 1.5),
    ]


def test_grid_rounding_is_stable() -> None:
    assert nearest_grid_cell(27.654, 86.712) == (27.7, 86.7)


def test_manifest_has_one_sorted_coordinate_per_rounded_cell(transitions: pd.DataFrame) -> None:
    assert build_grid_manifest(transitions).to_dict("records") == [{"grid_lat": 27.7, "grid_lon": 86.7}, {"grid_lat": 28.0, "grid_lon": 87.0}]


def test_parse_and_aggregate_fixture_preserves_cell_mapping_and_sample_std() -> None:
    daily = parse_climate_response(_fixture_payload(), expected_coordinates=[(27.7, 86.7), (28.0, 87.0)])
    climate = aggregate_climate_daily(daily)
    assert climate.to_dict("records") == [
        {"grid_lat": 27.7, "grid_lon": 86.7, "base_year": 2017, "climate_temp_mean": -2.0, "climate_temp_std": 0.0, "climate_precip_sum": 365.0, "climate_snowfall_sum": 182.5},
        {"grid_lat": 28.0, "grid_lon": 87.0, "base_year": 2017, "climate_temp_mean": 0.0, "climate_temp_std": 0.0, "climate_precip_sum": 1460.0, "climate_snowfall_sum": 547.5},
    ]


def test_parse_rejects_missing_or_duplicate_daily_dates() -> None:
    missing = _fixture_payload()
    missing[0]["daily"]["time"] = ["2016-12-01", "2017-11-30"]
    with pytest.raises(DataInvariantError, match="incomplete daily date coverage"):
        parse_climate_response(missing, expected_coordinates=[(27.7, 86.7), (28.0, 87.0)], start_date="2016-12-01", end_date="2017-11-30")
    duplicate = _fixture_payload()
    duplicate[0]["daily"]["time"] = ["2016-12-01", "2016-12-01", "2017-11-30"]
    with pytest.raises(DataInvariantError, match="duplicate daily dates"):
        parse_climate_response(duplicate, expected_coordinates=[(27.7, 86.7), (28.0, 87.0)], start_date="2016-12-01", end_date="2017-11-30")


def test_join_is_many_to_one_and_preserves_rows(transitions: pd.DataFrame, climate: pd.DataFrame) -> None:
    joined = join_climate(transitions, climate)
    assert len(joined) == len(transitions)
    assert joined[["climate_temp_mean", "climate_precip_sum"]].notna().all().all()


def test_duplicate_cell_year_is_rejected(transitions: pd.DataFrame, climate: pd.DataFrame) -> None:
    with pytest.raises(DataInvariantError, match="duplicate climate cell-year"):
        join_climate(transitions, pd.concat([climate, climate.iloc[[0]]], ignore_index=True))


def test_join_rejects_target_year_climate(transitions: pd.DataFrame, climate: pd.DataFrame) -> None:
    climate = climate.copy()
    climate["target_year"] = climate["base_year"] + 1
    with pytest.raises(DataInvariantError, match="target-year climate"):
        join_climate(transitions, climate)


def test_interrupted_download_leaves_no_promoted_cache(tmp_path: Path) -> None:
    request = ClimateRequest.for_coordinates([(27.7, 86.7)], start_date="2016-12-01", end_date="2017-11-30")
    with pytest.raises(OSError, match="connection interrupted"):
        fetch_batch(request, tmp_path, transport=lambda *_: (_ for _ in ()).throw(OSError("connection interrupted")), sleeper=lambda _: None)
    assert not list(tmp_path.glob("*.json"))
    assert not list(tmp_path.glob("*.part"))


def test_exact_hash_reuses_valid_cache_and_changed_request_gets_new_file(tmp_path: Path) -> None:
    request = ClimateRequest.for_coordinates([(27.7, 86.7)], start_date="2016-12-01", end_date="2017-11-30")
    calls: list[dict[str, str]] = []
    def transport(_: str, params: dict[str, str]) -> tuple[int, bytes]:
        calls.append(params)
        return 200, json.dumps([_fixture_payload()[0]]).encode("utf-8")
    first = fetch_batch(request, tmp_path, transport=transport, sleeper=lambda _: None)
    second = fetch_batch(request, tmp_path, transport=transport, sleeper=lambda _: None)
    changed = fetch_batch(ClimateRequest.for_coordinates([(27.7, 86.7)], start_date="2016-12-01", end_date="2017-11-30", model="era5_land_alternative"), tmp_path, transport=transport, sleeper=lambda _: None)
    assert first == second
    assert first != changed
    assert len(calls) == 2
    assert len(list(tmp_path.glob("*.json"))) == 2


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retries_rate_limit_and_server_errors(tmp_path: Path, status: int) -> None:
    request = ClimateRequest.for_coordinates([(27.7, 86.7)], start_date="2016-12-01", end_date="2017-11-30")
    attempts, waits = 0, []
    def transport(_: str, __: dict[str, str]) -> tuple[int, bytes]:
        nonlocal attempts
        attempts += 1
        return (status, b"retry") if attempts == 1 else (200, json.dumps([_fixture_payload()[0]]).encode("utf-8"))
    fetch_batch(request, tmp_path, transport=transport, sleeper=waits.append)
    assert attempts == 2
    assert waits == [1.0]


def test_other_client_errors_are_not_retried(tmp_path: Path) -> None:
    request = ClimateRequest.for_coordinates([(27.7, 86.7)], start_date="2016-12-01", end_date="2017-11-30")
    attempts = 0
    def transport(_: str, __: dict[str, str]) -> tuple[int, bytes]:
        nonlocal attempts
        attempts += 1
        return 400, b"bad request"
    with pytest.raises(RuntimeError, match="HTTP 400"):
        fetch_batch(request, tmp_path, transport=transport, sleeper=lambda _: None)
    assert attempts == 1

def test_multi_coordinate_request_repeats_elevation_value() -> None:
    request = ClimateRequest.for_coordinates([(27.7, 86.7), (28.0, 87.0)], start_date="2016-12-01", end_date="2017-11-30")
    assert request.params["elevation"] == "nan,nan"


def test_default_transport_converts_http_error_to_status_and_body(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_http_error(*_: object, **__: object) -> object:
        raise HTTPError("https://example.invalid", 503, "unavailable", hdrs=None, fp=BytesIO(b"try later"))

    monkeypatch.setattr(climate_module, "urlopen", raise_http_error)
    assert _default_transport("https://example.invalid", {"x": "1"}) == (503, b"try later")

def test_parse_maps_provider_grid_coordinates_by_request_sequence() -> None:
    payload = _fixture_payload()
    payload[0]["latitude"] = 27.700006
    payload[0]["longitude"] = 86.700006

    daily = parse_climate_response(
        payload,
        expected_coordinates=[(27.7, 86.7), (28.0, 87.0)],
        daily_variables=("temperature_2m_mean",),
        source_name="temperature",
        model="era5_land",
    )

    first = daily.iloc[0]
    assert (first["grid_lat"], first["grid_lon"]) == (27.7, 86.7)
    assert (first["response_lat"], first["response_lon"]) == (27.700006, 86.700006)
    assert first["climate_source"] == "temperature"
    assert first["climate_model"] == "era5_land"
    assert first["grid_offset_lat"] == pytest.approx(0.000006)
    assert first["grid_offset_lon"] == pytest.approx(0.000006)


def test_composite_climate_rejects_missing_hydro_component() -> None:
    temperature = pd.DataFrame(
        {"grid_lat": [27.7], "grid_lon": [86.7], "base_year": [2017], "climate_temp_mean": [-2.0], "climate_temp_std": [1.0]}
    )
    with pytest.raises(DataInvariantError, match="missing climate source component"):
        climate_module.combine_climate_sources(temperature, pd.DataFrame())

def test_fetch_climate_entrypoint_uses_composite_config_contract(monkeypatch: pytest.MonkeyPatch, transitions: pd.DataFrame) -> None:
    from src.task1.config import load_config

    captured: dict[str, object] = {}
    climate_table = pd.DataFrame({"grid_lat": [27.7], "grid_lon": [86.7], "base_year": [2017], "climate_temp_mean": [-2.0], "climate_temp_std": [1.0], "climate_precip_sum": [3.0], "climate_snowfall_sum": [4.0]})
    monkeypatch.setattr(cli, "load_config", lambda _: load_config(Path("configs/task1.yaml")))
    monkeypatch.setattr(cli.pd, "read_csv", lambda _: transitions)
    monkeypatch.setattr(cli, "fetch_climate_table", lambda *_, **__: (climate_table, {"temperature": ["temp-hash"], "hydro": ["hydro-hash"]}))
    monkeypatch.setattr(cli, "atomic_write_csv", lambda *_: None)
    monkeypatch.setattr(cli, "_sha256", lambda _: "digest")
    monkeypatch.setattr(cli, "atomic_write_json", lambda _, value: captured.update(value))

    assert cli.fetch_climate(type("Args", (), {"config": "configs/task1.yaml", "limit_cells": 2})()) == 0
    assert captured["sources"]["temperature"]["model"] == "era5_land"
    assert captured["sources"]["hydro"]["model"] == "era5"


def test_join_climate_checkpoint_hashes_fetch_audit_and_upstream_cohorts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    transitions: pd.DataFrame,
    climate: pd.DataFrame,
) -> None:
    from src.task1.config import load_config

    config = load_config(Path("configs/task1.yaml"))
    monkeypatch.chdir(tmp_path)
    fetch_audit_path = tmp_path / "artifacts" / "task1" / "climate_fetch_audit.json"
    fetch_audit_path.parent.mkdir(parents=True)
    fetch_audit_path.write_text(
        json.dumps({"request_hashes": {"temperature": [], "hydro": []}}),
        encoding="utf-8",
    )
    tables = {
        "data/processed/task1_all_transitions.csv": transitions,
        "data/processed/task1_primary_cohort.csv": transitions.iloc[:2].copy(),
        "data/processed/task1_climate.csv": climate,
    }
    written: dict[str, dict[str, object]] = {}

    def read_csv(path: object) -> pd.DataFrame:
        return tables[Path(path).as_posix()].copy()

    def digest(path: object) -> str:
        return hashlib.sha256(Path(path).as_posix().encode("utf-8")).hexdigest()

    monkeypatch.setattr(cli, "load_config", lambda _: config)
    monkeypatch.setattr(cli.pd, "read_csv", read_csv)
    monkeypatch.setattr(cli, "atomic_write_csv", lambda *_: None)
    monkeypatch.setattr(
        cli,
        "atomic_write_json",
        lambda path, value: written.__setitem__(Path(path).name, value),
    )
    monkeypatch.setattr(cli, "_sha256", digest)
    monkeypatch.setattr(cli, "source_tree_sha256", lambda _: "f" * 64)

    assert (
        cli.join_climate_command(
            type("Args", (), {"config": "configs/task1.yaml"})()
        )
        == 0
    )
    checkpoint = written["task1_climate.json"]
    assert checkpoint["sha256"] == {
        "all_climate_csv": digest("data/processed/task1_all_transitions_climate.csv"),
        "audit_json": digest("artifacts/task1/climate_audit.json"),
        "climate_csv": digest("data/processed/task1_climate.csv"),
        "fetch_audit_json": digest("artifacts/task1/climate_fetch_audit.json"),
        "primary_climate_csv": digest("data/processed/task1_primary_cohort_climate.csv"),
        "all_transitions_csv": digest("data/processed/task1_all_transitions.csv"),
        "primary_cohort_csv": digest("data/processed/task1_primary_cohort.csv"),
    }

def test_default_retry_horizon_survives_minute_scale_rate_limit(tmp_path: Path) -> None:
    request = ClimateRequest.for_coordinates([(27.7, 86.7)], start_date="2016-12-01", end_date="2017-11-30")
    attempts = 0
    waits: list[float] = []

    def transport(_: str, __: dict[str, str]) -> tuple[int, bytes]:
        nonlocal attempts
        attempts += 1
        if attempts <= 6:
            return 429, b"rate limited"
        return 200, json.dumps([_fixture_payload()[0]]).encode("utf-8")

    fetch_batch(request, tmp_path, transport=transport, sleeper=waits.append)
    assert attempts == 7
    assert waits == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]

def test_source_grid_mapping_deduplicates_two_requested_cells_to_one_hydro_cell() -> None:
    requested = pd.DataFrame({"grid_lat": [27.7, 27.8], "grid_lon": [86.7, 86.7]})
    mapping = climate_module.build_source_grid_mapping(requested, resolution=0.25, source_name="hydro")

    assert mapping[["grid_lat", "grid_lon", "source_lat", "source_lon"]].to_dict("records") == [
        {"grid_lat": 27.7, "grid_lon": 86.7, "source_lat": 27.75, "source_lon": 86.75},
        {"grid_lat": 27.8, "grid_lon": 86.7, "source_lat": 27.75, "source_lon": 86.75},
    ]
    assert mapping[["source_lat", "source_lon"]].drop_duplicates().shape[0] == 1


def test_expand_source_annual_rejects_missing_source_mapping() -> None:
    mapping = pd.DataFrame({"grid_lat": [27.7, 27.8], "grid_lon": [86.7, 86.7], "source_lat": [27.75, 27.75], "source_lon": [86.75, 86.75]})
    annual = pd.DataFrame({"grid_lat": [27.75], "grid_lon": [86.75], "base_year": [2017], "climate_precip_sum": [3.0], "climate_snowfall_sum": [4.0]})
    expanded = climate_module.expand_source_annual(annual, mapping)
    assert len(expanded) == 2
    with pytest.raises(DataInvariantError, match="missing source climate mapping"):
        climate_module.expand_source_annual(annual.iloc[0:0], mapping)


def test_source_request_identity_includes_source_grid_coordinates() -> None:
    first = ClimateRequest.for_coordinates([(27.75, 86.75)], start_date="2016-12-01", end_date="2017-11-30", model="era5", daily_variables=("precipitation_sum",))
    second = ClimateRequest.for_coordinates([(27.75, 87.0)], start_date="2016-12-01", end_date="2017-11-30", model="era5", daily_variables=("precipitation_sum",))
    assert first.sha256 != second.sha256

def test_expand_source_annual_expands_shared_source_over_each_base_year() -> None:
    mapping = pd.DataFrame({"grid_lat": [27.7, 27.8], "grid_lon": [86.7, 86.7], "source_lat": [27.75, 27.75], "source_lon": [86.75, 86.75]})
    annual = pd.DataFrame({"grid_lat": [27.75, 27.75], "grid_lon": [86.75, 86.75], "base_year": [2017, 2018], "climate_precip_sum": [3.0, 4.0], "climate_snowfall_sum": [5.0, 6.0]})
    expanded = climate_module.expand_source_annual(annual, mapping)
    assert len(expanded) == 4
    assert expanded[["grid_lat", "base_year"]].to_dict("records") == [{"grid_lat": 27.7, "base_year": 2017}, {"grid_lat": 27.7, "base_year": 2018}, {"grid_lat": 27.8, "base_year": 2017}, {"grid_lat": 27.8, "base_year": 2018}]

def test_quarter_degree_source_coordinates_are_not_rounded_to_tenths() -> None:
    request = ClimateRequest.for_coordinates([(27.75, 86.75)], start_date="2016-12-01", end_date="2017-11-30")
    assert request.params["latitude"] == "27.75"
    assert request.params["longitude"] == "86.75"


def test_parse_remaps_reversed_response_order_and_rejects_duplicate_cells() -> None:
    payload = _fixture_payload()[::-1]
    daily = parse_climate_response(payload, expected_coordinates=[(27.7, 86.7), (28.0, 87.0)])
    assert daily.groupby("grid_lat")["temperature_2m_mean"].first().to_dict() == {27.7: -2.0, 28.0: 0.0}
    duplicate = _fixture_payload(); duplicate[1]["latitude"] = 27.7; duplicate[1]["longitude"] = 86.7
    with pytest.raises(DataInvariantError, match="duplicate|unmatched"):
        parse_climate_response(duplicate, expected_coordinates=[(27.7, 86.7), (28.0, 87.0)])

def test_coordinate_serialization_preserves_legacy_tenths_and_integer_forms() -> None:
    request = ClimateRequest.for_coordinates([(27.75, 88.0), (27.5, 86.7)], start_date="2016-12-01", end_date="2017-11-30")
    assert request.params["latitude"] == "27.5,27.75"
    assert request.params["longitude"] == "86.7,88.0"

def test_source_grid_numeric_keys_are_canonical_and_preserve_legacy_hash() -> None:
    manifest = pd.DataFrame({"grid_lat": [27.5, 27.5], "grid_lon": [88.0, 88.10000000000001]})
    mapping = climate_module.build_source_grid_mapping(manifest, resolution=0.1, source_name="temperature")
    cells = list(mapping[["source_lat", "source_lon"]].itertuples(index=False, name=None))
    assert cells == [(27.5, 88.0), (27.5, 88.1)]
    request = ClimateRequest.for_coordinates(cells, start_date="2016-12-01", end_date="2023-11-30", model="era5_land", daily_variables=("temperature_2m_mean",))
    assert request.sha256 == "af65383265302f7cea14046ed0498fd28443a45ae5fcc9d1f278d4bd1a09133f"
