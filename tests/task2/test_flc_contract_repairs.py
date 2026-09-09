from __future__ import annotations

from copy import deepcopy
import hashlib
import struct
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import qmc

from task2.artifacts import ArtifactConflictError, canonical_json_sha256
from task2.config import load_task2_config
from task2.genetic import GAConfig
import task2.flc_optimisation as optimisation
import task2.reference_data as reference_data


REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def completed_selection(tmp_path_factory: pytest.TempPathFactory):
    config = load_task2_config()
    artifact_root = tmp_path_factory.mktemp("flc-current-identity") / "task2"
    result = optimisation.run_flc_optimisation(
        config=config,
        repo_root=REPO_ROOT,
        artifact_root=artifact_root,
        seeds=(7085,),
        ga_config=GAConfig(
            population_size=6,
            generations=0,
            elite_count=2,
            tournament_size=3,
            mutation_probability=1.0 / 30.0,
        ),
    )
    assert result.created is True
    return config, artifact_root


def _sample_id(error: float, outdoor: float) -> str:
    digest = hashlib.sha256(struct.pack("<dd", float(error), float(outdoor))).hexdigest()
    return f"expert-{digest[:20]}"


def _train_validation_ids() -> set[str]:
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([7085, 0])))
    unit = qmc.LatinHypercube(d=2, scramble=True, rng=rng).random(n=1200)
    points = qmc.scale(unit, l_bounds=[-8.0, -10.0], u_bounds=[8.0, 40.0])
    ordered = np.asarray(
        sorted(_sample_id(error, outdoor) for error, outdoor in points),
        dtype=object,
    )
    split_rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([7085, 1]))
    )
    return set(ordered[split_rng.permutation(1200)[:960]].tolist())


def test_optimisation_labels_only_train_and_validation_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting the target-construction boundary must expose held-row labelling."""

    allowed_ids = _train_validation_ids()
    labelled_ids: list[str] = []
    real_policy = reference_data.expert_policy

    def held_sentinel(error: np.ndarray, outdoor: np.ndarray) -> np.ndarray:
        errors, outdoors = np.broadcast_arrays(
            np.asarray(error, dtype=np.float64),
            np.asarray(outdoor, dtype=np.float64),
        )
        observed = [
            _sample_id(error_value, outdoor_value)
            for error_value, outdoor_value in zip(
                errors.reshape(-1), outdoors.reshape(-1), strict=True
            )
        ]
        forbidden = set(observed) - allowed_ids
        assert not forbidden, "optimisation attempted to construct held target rows"
        labelled_ids.extend(observed)
        return real_policy(errors, outdoors)

    monkeypatch.setattr(reference_data, "expert_policy", held_sentinel)
    partitions = optimisation.load_optimisation_partitions(load_task2_config())

    assert len(partitions.training) == 720
    assert len(partitions.validation) == 240
    assert len(labelled_ids) == 960
    assert set(labelled_ids) == allowed_ids


def _with_hash(payload: dict[str, object], hash_field: str) -> dict[str, object]:
    result = deepcopy(payload)
    result.pop(hash_field, None)
    result[hash_field] = canonical_json_sha256(result)
    return result


def _install_drift(
    monkeypatch: pytest.MonkeyPatch,
    dependency: str,
) -> None:
    if dependency == "config":
        monkeypatch.setattr(
            optimisation,
            "canonical_config_hash",
            lambda config: "0" * 64,
        )
        return

    if dependency == "source":
        original = optimisation._source_manifest

        def drifted_source(repo_root):
            result = deepcopy(original(repo_root))
            result["source_sha256"] = "0" * 64
            return result

        monkeypatch.setattr(optimisation, "_source_manifest", drifted_source)
        return

    if dependency == "reference":
        original = getattr(optimisation, "_current_reference_manifest", None)

        def drifted_reference(config):
            result = deepcopy(original(config) if original is not None else {})
            result["dataset_sha256"] = "0" * 64
            result["reference_identity_sha256"] = "0" * 64
            return result

        monkeypatch.setattr(
            optimisation,
            "_current_reference_manifest",
            drifted_reference,
            raising=False,
        )
        return

    if dependency == "support":
        original = getattr(optimisation, "_current_support_manifest", None)

        def drifted_support(repo_root):
            result = deepcopy(original(repo_root) if original is not None else {})
            result["cec_support_sha256"] = "0" * 64
            return _with_hash(result, "support_manifest_sha256")

        monkeypatch.setattr(
            optimisation,
            "_current_support_manifest",
            drifted_support,
            raising=False,
        )
        return

    original = getattr(optimisation, "_execution_environment", None)

    def drifted_environment(repo_root):
        result = deepcopy(original(repo_root) if original is not None else {})
        if dependency == "runtime":
            result["python"] = "0.0.0"
        elif dependency == "cli":
            result["route"]["cli"]["sha256"] = "0" * 64
        else:
            result["requirements_lock_sha256"] = "0" * 64
        return _with_hash(result, "environment_sha256")

    monkeypatch.setattr(
        optimisation,
        "_execution_environment",
        drifted_environment,
        raising=False,
    )


@pytest.mark.parametrize(
    "dependency",
    ["config", "source", "reference", "support", "cli", "runtime", "lock"],
)
def test_reuse_and_verifier_reject_each_current_identity_drift(
    completed_selection,
    monkeypatch: pytest.MonkeyPatch,
    dependency: str,
) -> None:
    """Removing any current observation must not let a stored manifest authorize reuse."""

    config, artifact_root = completed_selection
    _install_drift(monkeypatch, dependency)

    with pytest.raises(ArtifactConflictError, match="current.*identity|identity.*current"):
        optimisation.verify_flc_selection(artifact_root=artifact_root)
    with pytest.raises(ArtifactConflictError, match="current.*identity|identity.*current"):
        optimisation.run_flc_optimisation(
            config=config,
            repo_root=REPO_ROOT,
            artifact_root=artifact_root,
            seeds=(7085,),
            ga_config=GAConfig(
                population_size=6,
                generations=0,
                elite_count=2,
                tournament_size=3,
                mutation_probability=1.0 / 30.0,
            ),
        )


def test_valid_reuse_recomputes_identity_but_calls_no_loader_or_optimiser(
    completed_selection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting the reuse fast path must trip fail-on-call compute guards."""

    config, artifact_root = completed_selection
    observations = {
        "config": 0,
        "source": 0,
        "reference": 0,
        "support": 0,
        "environment": 0,
    }
    dependencies = {
        "config": "canonical_config_hash",
        "source": "_source_manifest",
        "reference": "_current_reference_manifest",
        "support": "_current_support_manifest",
        "environment": "_execution_environment",
    }
    for label, name in dependencies.items():
        original = getattr(optimisation, name, None)

        def observed(*args, _label=label, _original=original, **kwargs):
            observations[_label] += 1
            if _original is None:
                return {}
            return _original(*args, **kwargs)

        monkeypatch.setattr(optimisation, name, observed, raising=False)

    compute_calls = {"loader": 0, "optimiser": 0}

    def forbidden_loader(*args, **kwargs):
        compute_calls["loader"] += 1
        raise AssertionError("same-identity reuse called the partition loader")

    def forbidden_optimiser(*args, **kwargs):
        compute_calls["optimiser"] += 1
        raise AssertionError("same-identity reuse called the seed optimiser")

    def inventory() -> dict[str, tuple[bytes, int]]:
        return {
            path.relative_to(artifact_root).as_posix(): (
                path.read_bytes(),
                path.stat().st_mtime_ns,
            )
            for path in artifact_root.rglob("*")
            if path.is_file()
        }

    monkeypatch.setattr(optimisation, "load_optimisation_partitions", forbidden_loader)
    monkeypatch.setattr(optimisation, "optimise_flc_seed", forbidden_optimiser)
    before = inventory()

    result = optimisation.run_flc_optimisation(
        config=config,
        repo_root=REPO_ROOT,
        artifact_root=artifact_root,
        seeds=(7085,),
        ga_config=GAConfig(
            population_size=6,
            generations=0,
            elite_count=2,
            tournament_size=3,
            mutation_probability=1.0 / 30.0,
        ),
    )

    assert result.created is False
    assert compute_calls == {"loader": 0, "optimiser": 0}
    assert inventory() == before
    assert all(count >= 1 for count in observations.values())
