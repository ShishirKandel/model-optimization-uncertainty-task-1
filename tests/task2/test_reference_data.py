from __future__ import annotations

import hashlib
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
from scipy.stats import qmc

from task2.reference_data import (
    SOURCE_TYPE,
    expert_policy,
    generate_reference_data,
    reference_data_audit,
    reference_frame_sha256,
    split_reference_data,
)


def test_expert_policy_matches_documented_equation_and_clips() -> None:
    error = np.array([0.0, 2.0, -20.0, 20.0], dtype=np.float64)
    outdoor = np.array([22.0, 32.0, 40.0, -10.0], dtype=np.float64)
    expected = np.clip(11.0 * error + 0.8 * (22.0 - outdoor), -100.0, 100.0)
    result = expert_policy(error, outdoor)
    np.testing.assert_allclose(result, expected, rtol=0.0, atol=0.0)
    assert result.dtype == np.float64


def test_generate_exact_1200_labelled_latin_hypercube_rows() -> None:
    frame = generate_reference_data(1200, seed=7085)

    assert frame.columns.tolist() == [
        "sample_id",
        "error",
        "outdoor",
        "target_command",
        "source_type",
    ]
    assert len(frame) == 1200
    assert frame["sample_id"].is_unique
    assert set(frame["source_type"]) == {SOURCE_TYPE}
    assert frame[["error", "outdoor", "target_command"]].dtypes.tolist() == [
        np.dtype("float64"),
        np.dtype("float64"),
        np.dtype("float64"),
    ]
    assert frame["error"].between(-8.0, 8.0, inclusive="both").all()
    assert frame["outdoor"].between(-10.0, 40.0, inclusive="both").all()
    assert frame["target_command"].between(-100.0, 100.0, inclusive="both").all()
    np.testing.assert_allclose(
        frame["target_command"],
        expert_policy(frame["error"].to_numpy(), frame["outdoor"].to_numpy()),
        rtol=0.0,
        atol=0.0,
    )

    error_strata = np.floor((frame["error"].to_numpy() + 8.0) / 16.0 * 1200).astype(int)
    outdoor_strata = np.floor(
        (frame["outdoor"].to_numpy() + 10.0) / 50.0 * 1200
    ).astype(int)
    assert sorted(error_strata.tolist()) == list(range(1200))
    assert sorted(outdoor_strata.tolist()) == list(range(1200))

    expected_rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([7085, 0]))
    )
    expected_unit = qmc.LatinHypercube(d=2, scramble=True, rng=expected_rng).random(
        n=1200
    )
    expected_points = qmc.scale(
        expected_unit, l_bounds=[-8.0, -10.0], u_bounds=[8.0, 40.0]
    )
    np.testing.assert_array_equal(
        frame[["error", "outdoor"]].to_numpy(), expected_points
    )


def test_generation_and_split_use_independent_explicit_pcg64_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_global_rng(*args, **kwargs):
        raise AssertionError("legacy global NumPy RNG was used")

    monkeypatch.setattr(np.random, "seed", forbidden_global_rng)
    monkeypatch.setattr(np.random, "random", forbidden_global_rng)
    monkeypatch.setattr(np.random, "permutation", forbidden_global_rng, raising=False)

    frame = generate_reference_data(1200, seed=7085)
    split = split_reference_data(frame, seed=7085)
    ordered_ids = np.asarray(sorted(frame["sample_id"]), dtype=object)
    expected_rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([7085, 1]))
    )
    expected = ordered_ids[expected_rng.permutation(1200)]
    assert split.train["sample_id"].tolist() == expected[:720].tolist()
    assert split.validation["sample_id"].tolist() == expected[720:960].tolist()
    assert split.test["sample_id"].tolist() == expected[960:].tolist()


def test_reference_split_is_exact_disjoint_reproducible_and_seed_sensitive() -> None:
    frame = generate_reference_data(1200, seed=7085)
    first = split_reference_data(frame, seed=7085)
    repeat = split_reference_data(frame.copy(deep=True), seed=7085)
    changed = split_reference_data(frame, seed=7086)

    train, validation, test = first
    assert (len(train), len(validation), len(test)) == (720, 240, 240)
    train_ids = set(train["sample_id"])
    validation_ids = set(validation["sample_id"])
    test_ids = set(test["sample_id"])
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert train_ids | validation_ids | test_ids == set(frame["sample_id"])
    pd.testing.assert_frame_equal(first.train, repeat.train)
    assert first.manifest == repeat.manifest
    assert first.train["sample_id"].tolist() != changed.train["sample_id"].tolist()
    assert first.manifest["split_sha256"] != changed.manifest["split_sha256"]


def test_split_manifest_binds_dataset_and_each_exact_partition() -> None:
    frame = generate_reference_data(1200, seed=7085)
    split = split_reference_data(frame, seed=7085)

    assert isinstance(split.manifest, MappingProxyType)
    assert split.manifest["dataset_sha256"] == reference_frame_sha256(frame)
    assert split.manifest["source_type"] == SOURCE_TYPE
    assert split.manifest["seed_sequence"] == (7085, 1)
    for name, expected_count in (("train", 720), ("validation", 240), ("test", 240)):
        subset = getattr(split, name)
        metadata = split.manifest["partitions"][name]
        assert metadata["count"] == expected_count
        assert metadata["frame_sha256"] == reference_frame_sha256(
            subset.drop(columns="split")
        )
        ids_payload = "\n".join(subset["sample_id"]) + "\n"
        assert metadata["sample_ids_sha256"] == hashlib.sha256(
            ids_payload.encode("utf-8")
        ).hexdigest()


def test_reference_split_returns_defensive_copies() -> None:
    frame = generate_reference_data(1200, seed=7085)
    split = split_reference_data(frame, seed=7085)
    external = split.train
    external.loc[:, "target_command"] = 999.0
    assert (split.train["target_command"] <= 100.0).all()
    with pytest.raises(TypeError):
        split.manifest["partitions"]["train"]["count"] = 0
    assert split.manifest["partitions"]["train"]["count"] == 720


def test_reference_audit_discloses_synthetic_source_formula_streams_and_hash() -> None:
    frame = generate_reference_data(1200, seed=7085)
    audit = reference_data_audit(frame)
    assert audit == {
        "row_count": 1200,
        "source_type": SOURCE_TYPE,
        "formula": "clip(11.0 * error + 0.8 * (22.0 - outdoor), -100.0, 100.0)",
        "error_bounds": [-8.0, 8.0],
        "outdoor_bounds": [-10.0, 40.0],
        "target_bounds": [-100.0, 100.0],
        "dataset_sha256": reference_frame_sha256(frame),
    }


@pytest.mark.parametrize("count", [0, -1, 1199])
def test_invalid_reference_cardinality_is_rejected(count: int) -> None:
    if count == 1199:
        frame = generate_reference_data(count, seed=7085)
        with pytest.raises(ValueError, match="1200"):
            split_reference_data(frame, seed=7085)
    else:
        with pytest.raises(ValueError, match="positive"):
            generate_reference_data(count, seed=7085)


def test_split_rejects_duplicate_ids_or_unlabelled_source() -> None:
    frame = generate_reference_data(1200, seed=7085)
    duplicated = frame.copy(deep=True)
    duplicated.loc[1, "sample_id"] = duplicated.loc[0, "sample_id"]
    with pytest.raises(ValueError, match="unique"):
        split_reference_data(duplicated, seed=7085)

    unlabelled = frame.copy(deep=True)
    unlabelled.loc[0, "source_type"] = "lecturer_data"
    with pytest.raises(ValueError, match="source_type"):
        split_reference_data(unlabelled, seed=7085)

    tampered = frame.copy(deep=True)
    tampered.loc[0, "target_command"] += 1.0
    with pytest.raises(ValueError, match="expert policy"):
        split_reference_data(tampered, seed=7085)


@pytest.mark.parametrize("schema_change", ["missing", "unexpected"])
def test_split_rejects_nonexact_reference_schema(schema_change: str) -> None:
    frame = generate_reference_data(1200, seed=7085)
    if schema_change == "missing":
        changed = frame.drop(columns="target_command")
    else:
        changed = frame.assign(unexpected=1)
    with pytest.raises(ValueError, match="columns"):
        split_reference_data(changed, seed=7085)
