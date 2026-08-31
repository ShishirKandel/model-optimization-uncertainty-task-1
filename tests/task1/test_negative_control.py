from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.task1.experiments import permute_training_targets


def test_permutation_changes_training_labels_but_not_rows_or_validation() -> None:
    train = pd.DataFrame(
        {
            "row_id": ["t1", "t2", "t3", "t4"],
            "log_ratio": [0.1, 0.2, 0.3, 0.4],
            "expansion": [0, 0, 1, 1],
        }
    )
    validation = pd.DataFrame(
        {
            "row_id": ["v1", "v2"],
            "log_ratio": [9.0, 8.0],
            "expansion": [1, 0],
        }
    )
    validation_before = validation.copy(deep=True)

    permuted = permute_training_targets(
        train,
        validation,
        columns=("log_ratio", "expansion"),
        seed=7085,
    )

    assert tuple(permuted.training["row_id"]) == tuple(train["row_id"])
    assert not np.array_equal(
        permuted.training["log_ratio"].to_numpy(), train["log_ratio"].to_numpy()
    )
    assert sorted(permuted.training["log_ratio"]) == sorted(train["log_ratio"])
    assert sorted(permuted.training["expansion"]) == sorted(train["expansion"])
    pd.testing.assert_frame_equal(permuted.validation, validation_before)
    pd.testing.assert_frame_equal(validation, validation_before)


def test_permutation_rejects_train_validation_identity_overlap() -> None:
    train = pd.DataFrame({"row_id": ["same", "t2"], "y": [0, 1]})
    validation = pd.DataFrame({"row_id": ["same"], "y": [1]})
    with pytest.raises(ValueError, match="overlap"):
        permute_training_targets(
            train, validation, columns=("y",), seed=7085
        )


def test_permutation_is_seeded_per_column_not_one_shared_row_relabel() -> None:
    train = pd.DataFrame(
        {
            "row_id": [f"r{index}" for index in range(8)],
            "regression": np.arange(8, dtype=float),
            "classification": np.array([0, 1] * 4),
        }
    )
    validation = pd.DataFrame(
        {"row_id": ["v"], "regression": [0.0], "classification": [0]}
    )
    first = permute_training_targets(
        train,
        validation,
        columns=("regression", "classification"),
        seed=7085,
    )
    second = permute_training_targets(
        train,
        validation,
        columns=("regression", "classification"),
        seed=7085,
    )
    pd.testing.assert_frame_equal(first.training, second.training)
    assert first.column_permutations["regression"] != first.column_permutations["classification"]
