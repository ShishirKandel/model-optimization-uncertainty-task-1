from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from src.task1 import cli
from src.task1.splits import (
    FrozenSplitError,
    build_split_manifest,
    final_temporal_split,
    leave_one_basin_out,
    make_unseen_lake_split,
    rolling_origin_split,
    rolling_origin_splits,
    write_split_manifest,
)


BASINS = ("Gandaki", "Karnali", "Koshi")


def _cohort(*, lakes_per_basin: int = 12) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for basin_index, basin in enumerate(BASINS):
        for lake_index in range(lakes_per_basin):
            lake_id = f"{basin[:2]}-{lake_index:02d}"
            earliest_area = 0.03 + basin_index * 0.01 + lake_index * 0.007
            for target_year in range(2018, 2025):
                base_year = target_year - 1
                rows.append(
                    {
                        "row_id": f"{lake_id}:{base_year}:{target_year}",
                        "GLO_ID": lake_id,
                        "base_year": base_year,
                        "target_year": target_year,
                        "BASIN": basin,
                        "base_area": earliest_area + 0.001 * (base_year - 2017),
                    }
                )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("validation_year", [2020, 2021, 2022, 2023])
def test_rolling_fold_has_strict_chronology(validation_year: int) -> None:
    train, valid = rolling_origin_split(_cohort(), validation_year)

    assert train["target_year"].max() < validation_year
    assert valid["target_year"].eq(validation_year).all()


def test_rolling_manifest_separates_selection_from_frozen_calibration() -> None:
    manifest = rolling_origin_splits(_cohort(), [2020, 2021, 2022, 2023])

    for year in (2020, 2021, 2022):
        case = manifest.loc[manifest["case"].eq(f"target_{year}")]
        assert set(case["role"]) == {"fit", "validation"}
        assert case.loc[case["role"].eq("validation"), "target_year"].eq(year).all()
    calibration = manifest.loc[manifest["case"].eq("target_2023")]
    assert set(calibration["role"]) == {"fit", "calibration"}
    assert calibration.loc[calibration["role"].eq("calibration"), "target_year"].eq(2023).all()
    assert not manifest["target_year"].eq(2024).any()


def test_final_temporal_split_fits_through_2023_and_assigns_only_2024_to_test() -> None:
    manifest = final_temporal_split(_cohort())

    assert manifest.loc[manifest["role"].eq("fit"), "target_year"].max() == 2023
    final_rows = manifest.loc[manifest["role"].eq("final_test")]
    assert final_rows["target_year"].eq(2024).all()
    assert len(final_rows) == _cohort()["GLO_ID"].nunique()


def test_unseen_lake_ids_are_deterministic_disjoint_and_approximately_twenty_percent() -> None:
    development = _cohort().loc[lambda x: x["target_year"].lt(2024)]

    train_ids, held_ids = make_unseen_lake_split(development, 0.20, 7085)
    repeat_train, repeat_held = make_unseen_lake_split(
        development.sample(frac=1.0, random_state=99), 0.20, 7085
    )

    assert set(train_ids).isdisjoint(held_ids)
    assert set(train_ids) | set(held_ids) == set(development["GLO_ID"])
    assert train_ids == repeat_train
    assert held_ids == repeat_held
    assert len(held_ids) / development["GLO_ID"].nunique() == pytest.approx(0.20, abs=0.04)


def test_2024_rows_cannot_change_unseen_lake_quartiles_or_membership() -> None:
    cohort = _cohort()
    changed = cohort.copy()
    final_mask = changed["target_year"].eq(2024)
    changed.loc[final_mask, "base_area"] = 1_000_000.0
    changed.loc[final_mask, "BASIN"] = "forbidden-final-year-basin"

    assert make_unseen_lake_split(cohort, 0.20, 7085) == make_unseen_lake_split(
        changed, 0.20, 7085
    )


def test_held_lakes_never_appear_in_fit_or_calibration_roles() -> None:
    cohort = _cohort()
    development = cohort.loc[cohort["target_year"].lt(2024)]
    _, held_ids = make_unseen_lake_split(development, 0.20, 7085)
    manifest = build_split_manifest(
        cohort,
        selection_years=(2020, 2021, 2022),
        calibration_year=2023,
        final_year=2024,
        unseen_fraction=0.20,
        seed=7085,
    )
    unseen = manifest.loc[manifest["protocol"].eq("unseen_lake")]

    leaking = unseen.loc[
        unseen["role"].isin(["fit", "calibration"]) & unseen["GLO_ID"].isin(held_ids)
    ]
    assert leaking.empty


def test_leave_one_basin_out_has_exact_cases_and_excludes_basin_everywhere() -> None:
    manifest = leave_one_basin_out(_cohort())

    assert set(manifest["case"]) == set(BASINS)
    assert manifest["excluded_features"].eq("BASIN").all()
    for basin in BASINS:
        case = manifest.loc[manifest["case"].eq(basin)]
        assert case.loc[case["partition"].eq("held_out"), "BASIN"].eq(basin).all()
        assert case.loc[case["partition"].eq("training"), "BASIN"].ne(basin).all()


def test_every_manifest_row_id_resolves_once_to_the_cohort() -> None:
    cohort = _cohort()
    manifest = build_split_manifest(
        cohort,
        selection_years=(2020, 2021, 2022),
        calibration_year=2023,
        final_year=2024,
        unseen_fraction=0.20,
        seed=7085,
    )

    assert cohort["row_id"].is_unique
    resolved = manifest.merge(
        cohort[["row_id"]], on="row_id", how="left", validate="many_to_one", indicator=True
    )
    assert resolved["_merge"].eq("both").all()


def test_frozen_writer_is_idempotent_and_refuses_changed_identity(tmp_path: Path) -> None:
    path = tmp_path / "split_manifest.csv"
    manifest = pd.DataFrame(
        {
            "protocol": ["final_temporal"],
            "case": ["target_2024"],
            "row_id": ["lake:2023:2024"],
            "role": ["final_test"],
            "excluded_features": [""],
            "config_file_sha256": ["a" * 64],
        }
    )

    assert write_split_manifest(manifest, path) == "created"
    first_bytes = path.read_bytes()
    first_mtime = path.stat().st_mtime_ns
    assert write_split_manifest(manifest.copy(), path) == "unchanged"
    assert path.read_bytes() == first_bytes
    assert path.stat().st_mtime_ns == first_mtime

    changed = manifest.assign(config_file_sha256="b" * 64)
    with pytest.raises(FrozenSplitError, match="refusing to overwrite"):
        write_split_manifest(changed, path)
    assert path.read_bytes() == first_bytes
    assert not list(tmp_path.glob("*.part"))
    assert not path.with_suffix(path.suffix + ".lock").exists()


def test_competing_writer_never_removes_a_lock_it_does_not_own(tmp_path: Path) -> None:
    path = tmp_path / "split_manifest.csv"
    lock = path.with_suffix(path.suffix + ".lock")
    lock.write_text("first writer", encoding="utf-8")
    manifest = pd.DataFrame(
        {
            "protocol": ["final_temporal"],
            "case": ["target_2024"],
            "row_id": ["lake:2023:2024"],
            "role": ["final_test"],
            "excluded_features": [""],
        }
    )

    with pytest.raises(FrozenSplitError, match="already in progress"):
        write_split_manifest(manifest, path)

    assert lock.read_text(encoding="utf-8") == "first writer"
    assert not path.exists()


def test_freeze_splits_runs_without_workspace_document_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository_root = Path.cwd()
    for filename in ("pyproject.toml", "requirements.txt", "requirements.lock.txt"):
        shutil.copy2(repository_root / filename, tmp_path / filename)
    for directory in ("configs", "src", "tests"):
        shutil.copytree(
            repository_root / directory,
            tmp_path / directory,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    config_path = tmp_path / "configs" / "task1.yaml"
    cohort_path = tmp_path / "data" / "processed" / "task1_primary_cohort.csv"
    cohort_path.parent.mkdir(parents=True)
    _cohort().to_csv(cohort_path, index=False)
    monkeypatch.chdir(tmp_path)

    assert not Path("docs").exists()
    assert cli.freeze_splits(type("Args", (), {"config": str(config_path)})()) == 0

    audit_path = Path("artifacts/task1/split_audit.json")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert set(audit["input_hashes"]) == {
        "cohort_sha256",
        "config_file_sha256",
        "config_semantic_sha256",
    }
    manifest_path = Path("data/processed/task1_split_manifest.csv")
    checkpoint_path = Path("artifacts/checkpoints/task1_splits.json")
    assert checkpoint_path.is_file()
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    assert set(checkpoint) == {
        "config_sha256",
        "input_hashes",
        "kind",
        "observed_row_counts",
        "schema_version",
        "sha256",
        "source_tree_contract",
        "src_tree_sha256",
    }
    assert checkpoint["schema_version"] == 1
    assert checkpoint["kind"] == "task1-split-artifact-identity"
    assert checkpoint["input_hashes"] == audit["input_hashes"]
    assert checkpoint["sha256"] == {
        "audit_json": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        "manifest_csv": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    assert "exit_codes" not in checkpoint
    frozen_bytes = {
        path: path.read_bytes()
        for path in (manifest_path, audit_path, checkpoint_path)
    }

    assert cli.freeze_splits(type("Args", (), {"config": str(config_path)})()) == 0
    assert all(path.read_bytes() == content for path, content in frozen_bytes.items())
    assert len(cli._load_verified_split_manifest()) > 0


def test_duplicate_or_unknown_row_ids_are_rejected() -> None:
    duplicate = pd.concat([_cohort(), _cohort().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="row_id.*unique"):
        build_split_manifest(
            duplicate,
            selection_years=(2020, 2021, 2022),
            calibration_year=2023,
            final_year=2024,
            unseen_fraction=0.20,
            seed=7085,
        )


def test_real_frozen_manifest_audit_and_checkpoint_are_consistent() -> None:
    cohort_path = Path("data/processed/task1_primary_cohort.csv")
    manifest_path = Path("data/processed/task1_split_manifest.csv")
    audit_path = Path("artifacts/task1/split_audit.json")
    checkpoint_path = Path("artifacts/checkpoints/task1_splits.json")

    assert manifest_path.is_file()
    assert audit_path.is_file()
    assert checkpoint_path.is_file()
    cohort = pd.read_csv(cohort_path, usecols=["row_id"])
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    assert cohort["row_id"].is_unique
    assert set(manifest["row_id"]) == set(cohort["row_id"])
    assert manifest.loc[manifest["target_year"].eq(2024), "role"].eq("final_test").all()
    assert manifest_sha256 == audit["manifest_sha256"]
    assert checkpoint["sha256"]["manifest_csv"] == manifest_sha256
    assert checkpoint["sha256"]["audit_json"] == hashlib.sha256(
        audit_path.read_bytes()
    ).hexdigest()
    assert set(checkpoint) == {
        "config_sha256",
        "input_hashes",
        "kind",
        "observed_row_counts",
        "schema_version",
        "sha256",
        "source_tree_contract",
        "src_tree_sha256",
    }
    assert checkpoint["schema_version"] == 1
    assert checkpoint["kind"] == "task1-split-artifact-identity"
    assert set(checkpoint["sha256"]) == {"audit_json", "manifest_csv"}
    sha256_pattern = re.compile(r"[0-9a-f]{64}")
    assert sha256_pattern.fullmatch(checkpoint["src_tree_sha256"])
    assert all(
        sha256_pattern.fullmatch(value) for value in checkpoint["sha256"].values()
    )
    assert checkpoint["source_tree_contract"] == {
        "domain": "task1-authored-implementation-v1",
        "root_files": ["pyproject.toml", "requirements.txt", "requirements.lock.txt"],
        "recursive_directories": ["configs", "src", "tests"],
    }
    assert "exit_codes" not in checkpoint
