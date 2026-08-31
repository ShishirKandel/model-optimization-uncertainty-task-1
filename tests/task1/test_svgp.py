"""Behaviour tests for sparse variational Gaussian-process wrappers."""

from __future__ import annotations

import hashlib
import json
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

warnings.filterwarnings(
    "ignore", message="`torch.jit.script` is deprecated", category=DeprecationWarning
)

from src.task1.models.svgp import (
    RegressionPosterior,
    SVGPClassifier,
    SVGPRegressor,
    select_inducing_points,
)


def test_svgp_regression_learns_smooth_signal() -> None:
    """Catch deletion of optimisation or observation-posterior prediction."""

    x = np.linspace(-2.0, 2.0, 80, dtype=np.float64)[:, None]
    y = np.sin(x[:, 0])
    model = SVGPRegressor(inducing_count=16, epochs=80, seed=7085)

    model.fit(x[:60], y[:60])
    prediction = model.predict(x[60:])

    assert np.mean(np.abs(prediction.location_r - y[60:])) < 0.35
    assert np.all(prediction.scale_r > 0.0)


def test_svgp_classification_learns_deterministic_boundary() -> None:
    """Catch deletion of Bernoulli-likelihood optimisation."""

    x = np.linspace(-3.0, 3.0, 96, dtype=np.float64)[:, None]
    y = (x[:, 0] > 0.0).astype(np.float64)
    evaluate = np.arange(len(x)) % 3 == 0
    model = SVGPClassifier(inducing_count=16, epochs=60, seed=7085)

    model.fit(x[~evaluate], y[~evaluate])
    probability = model.predict_proba(x[evaluate])

    assert np.mean((probability >= 0.5) == y[evaluate]) > 0.9
    assert np.mean((probability - y[evaluate]) ** 2) < 0.12
    assert np.all((probability > 0.0) & (probability < 1.0))


@pytest.mark.parametrize(
    ("kernel", "expected_type"),
    (("matern-3/2", "MaternKernel"), ("rbf", "RBFKernel")),
)
def test_kernel_factory_builds_required_ard_kernels(
    kernel: str, expected_type: str
) -> None:
    """Catch a missing kernel family or deletion of per-feature lengthscales."""

    x = np.column_stack(
        (np.linspace(-1.0, 1.0, 12), np.linspace(10.0, 20.0, 12))
    )
    model = SVGPRegressor(
        kernel=kernel, inducing_count=4, epochs=1, seed=7085
    ).fit(x, np.sin(x[:, 0]))

    base_kernel = model.model_.covar_module.base_kernel
    assert type(base_kernel).__name__ == expected_type
    assert base_kernel.ard_num_dims == 2
    assert tuple(base_kernel.lengthscale.shape) == (1, 2)


@pytest.mark.parametrize("count", (8, 20, 25))
def test_inducing_points_are_selected_only_from_training_rows(count: int) -> None:
    """Catch held-out synthesis and count-overflow sampling."""

    train = np.arange(40, dtype=np.float64).reshape(20, 2)

    points = select_inducing_points(train, count=count, seed=7085)

    assert len(points) == min(count, len(train))
    assert all(any(np.array_equal(point, row) for row in train) for point in points)


def test_predictions_use_observation_likelihood_posteriors() -> None:
    """Catch returning latent variance or a direct latent-to-probability shortcut."""

    x = np.linspace(-1.5, 1.5, 24, dtype=np.float64)[:, None]
    tensor = torch.as_tensor(x[::4], dtype=torch.float64)
    regressor = SVGPRegressor(
        inducing_count=6, epochs=4, seed=7085
    ).fit(x, np.sin(x[:, 0]))
    classifier = SVGPClassifier(
        inducing_count=6, epochs=4, seed=7085
    ).fit(x, (x[:, 0] > 0.0).astype(np.float64))

    regression = regressor.predict(x[::4])
    probability = classifier.predict_proba(x[::4])
    with torch.no_grad():
        latent_regression = regressor.model_(tensor)
        expected_regression = regressor.likelihood_(latent_regression)
        expected_probability = classifier.likelihood_(classifier.model_(tensor)).probs

    assert np.allclose(
        regression.scale_r,
        expected_regression.variance.sqrt().numpy(),
        rtol=1e-10,
        atol=1e-10,
    )
    assert np.all(
        regression.scale_r**2 > latent_regression.variance.numpy() + 1e-8
    )
    assert np.allclose(
        probability, expected_probability.numpy(), rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize(
    "operation",
    (
        lambda: SVGPRegressor(epochs=1).fit(np.array([1.0, 2.0]), np.array([1.0, 2.0])),
        lambda: SVGPRegressor(epochs=1).fit(np.empty((0, 1)), np.empty(0)),
        lambda: SVGPRegressor(epochs=1).fit(np.array([[np.nan]]), np.array([0.0])),
        lambda: SVGPRegressor(epochs=1).fit(np.ones((2, 1)), np.array([0.0])),
        lambda: SVGPRegressor(epochs=1).fit(
            np.ones((2, 1)), np.array([0.0, np.inf])
        ),
        lambda: SVGPClassifier(epochs=1).fit(
            np.array([[0.0], [1.0]]), np.array([0.0, 2.0])
        ),
        lambda: SVGPClassifier(epochs=1).fit(
            np.array([[0.0], [1.0]]), np.array(["0", "1"], dtype=object)
        ),
        lambda: select_inducing_points(np.ones((2, 1)), count=0, seed=7085),
    ),
)
def test_invalid_training_inputs_are_rejected_before_training(operation) -> None:
    """Catch silent reshaping, coercion, truncation, or non-finite training."""

    with pytest.raises(ValueError):
        operation()


@pytest.mark.parametrize(
    "operation",
    (
        lambda: SVGPRegressor(epochs=1).predict(np.ones((2, 1))),
        lambda: SVGPClassifier(epochs=1).predict_proba(np.ones((2, 1))),
    ),
)
def test_prediction_before_fit_fails_clearly(operation) -> None:
    """Catch an opaque attribute/type failure from an unfitted wrapper."""

    with pytest.raises(RuntimeError, match="fitted"):
        operation()


def test_training_history_is_serialisable_and_records_early_stopping() -> None:
    """Catch non-serialisable tensors or an early-stop status with no decision."""

    x = np.linspace(-1.0, 1.0, 20, dtype=np.float64)[:, None]
    model = SVGPRegressor(
        inducing_count=5,
        epochs=20,
        seed=7085,
        early_stopping_patience=2,
        early_stopping_min_delta=1.0,
    ).fit(x, x[:, 0] ** 2)

    encoded = json.dumps(model.history_, sort_keys=True, allow_nan=False)
    history = json.loads(encoded)

    assert history["completed_epochs"] == 3
    assert history["best_epoch"] == 1
    assert history["early_stopped"] is True
    assert history["status"] == "early_stopped"
    assert len(history["epochs"]) == history["completed_epochs"]
    assert all(record["epoch"] == index for index, record in enumerate(history["epochs"], 1))
    assert all(isinstance(record["validation_metric"], float) for record in history["epochs"])
    assert history["epochs"][-1]["early_stop"] is True


def test_repeated_fits_reset_state_and_seed_isolation_is_reproducible() -> None:
    """Catch warm-state reuse, missing reseeding, or a process-global seed cache."""

    x = np.linspace(-2.0, 2.0, 30, dtype=np.float64)[:, None]
    y = np.cos(x[:, 0])
    model = SVGPRegressor(inducing_count=7, epochs=6, seed=7085).fit(x, y)
    first_model = model.model_
    assert first_model is not None
    first_prediction = model.predict(x[::3]).location_r.copy()
    first_history = json.dumps(model.history_, sort_keys=True, allow_nan=False)

    model.fit(x, y)
    second_model = model.model_
    assert second_model is not None
    second_prediction = model.predict(x[::3]).location_r.copy()
    second_history = json.dumps(model.history_, sort_keys=True, allow_nan=False)

    changed = SVGPRegressor(inducing_count=7, epochs=6, seed=7086).fit(x, y)
    changed_inducing = changed.model_.variational_strategy.inducing_points.detach().numpy()
    original_inducing = model.model_.variational_strategy.inducing_points.detach().numpy()
    model.fit(x, y)
    after_changed_prediction = model.predict(x[::3]).location_r.copy()

    assert second_model is not first_model
    assert model.model_ is not first_model
    assert model.model_ is not second_model
    assert np.allclose(first_prediction, second_prediction, rtol=0.0, atol=1e-12)
    assert first_history == second_history
    assert not np.array_equal(original_inducing, changed_inducing)
    assert np.allclose(
        first_prediction, after_changed_prediction, rtol=0.0, atol=1e-12
    )


def test_regression_transform_reports_median_and_endpoint_interval() -> None:
    """Catch reporting a lognormal mean or transforming an interval width."""

    posterior = RegressionPosterior(
        location_r=np.array([0.0, np.log(2.0)]),
        scale_r=np.array([0.2, 0.4]),
    )

    lower, upper = posterior.proportional_interval(standard_deviations=1.0)

    assert np.allclose(posterior.median_proportional_change, np.array([0.0, 1.0]))
    assert np.allclose(lower, np.expm1(np.array([-0.2, np.log(2.0) - 0.4])))
    assert np.allclose(upper, np.expm1(np.array([0.2, np.log(2.0) + 0.4])))


def test_history_metric_uses_supplied_validation_rows() -> None:
    """Catch reporting an in-sample metric as held-out validation."""

    x = np.linspace(-1.0, 1.0, 20, dtype=np.float64)[:, None]
    validation_x = np.array([[-0.75], [0.0], [0.75]], dtype=np.float64)
    validation_y = np.array([3.0, 3.0, 3.0], dtype=np.float64)
    model = SVGPRegressor(inducing_count=5, epochs=1, seed=7085).fit(
        x,
        np.sin(x[:, 0]),
        validation_data=(validation_x, validation_y),
    )

    expected_mae = float(
        np.mean(np.abs(model.predict(validation_x).location_r - validation_y))
    )

    assert model.history_["epochs"][0]["validation_metric"] == pytest.approx(
        expected_mae, abs=1e-12
    )


def test_classifier_has_the_same_validation_and_early_stop_contract() -> None:
    """Catch classifier drift from the shared serialisable training contract."""

    x = np.linspace(-1.0, 1.0, 20, dtype=np.float64)[:, None]
    model = SVGPClassifier(
        inducing_count=5,
        epochs=20,
        seed=7085,
        early_stopping_patience=2,
        early_stopping_min_delta=1.0,
    ).fit(
        x,
        (x[:, 0] > 0.0).astype(np.float64),
        validation_data=(
            np.array([[-0.5], [0.5]], dtype=np.float64),
            np.array([0.0, 1.0], dtype=np.float64),
        ),
    )

    history = json.loads(json.dumps(model.history_, allow_nan=False))

    assert history["completed_epochs"] == 3
    assert history["best_epoch"] == 1
    assert history["early_stopped"] is True
    assert history["epochs"][-1]["early_stop"] is True


def test_models_package_exports_svgp_public_api() -> None:
    """Catch a wrapper implementation that consumers cannot import publicly."""

    import src.task1.models as models

    assert models.SVGPRegressor is SVGPRegressor
    assert models.SVGPClassifier is SVGPClassifier
    assert models.select_inducing_points is select_inducing_points


def test_failed_refit_cannot_leave_a_stale_fitted_model() -> None:
    """Catch prediction from the previous fit after a later fit fails."""

    x = np.linspace(-1.0, 1.0, 12, dtype=np.float64)[:, None]
    model = SVGPRegressor(inducing_count=4, epochs=1, seed=7085).fit(
        x, x[:, 0]
    )

    with pytest.raises(ValueError):
        model.fit(np.array([[np.nan]], dtype=np.float64), np.array([0.0]))

    with pytest.raises(RuntimeError, match="fitted"):
        model.predict(x[:2])


def test_fit_does_not_leak_numpy_or_torch_rng_state() -> None:
    """Catch deterministic fitting that perturbs the caller's global RNG streams."""

    np.random.seed(1234)
    torch.manual_seed(1234)
    numpy_before = np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()
    x = np.linspace(-1.0, 1.0, 12, dtype=np.float64)[:, None]

    SVGPRegressor(inducing_count=4, epochs=1, seed=7085).fit(x, x[:, 0])

    numpy_after = np.random.get_state()
    torch_after = torch.random.get_rng_state()
    assert numpy_before[0] == numpy_after[0]
    assert np.array_equal(numpy_before[1], numpy_after[1])
    assert numpy_before[2:] == numpy_after[2:]
    assert torch.equal(torch_before, torch_after)

def test_fit_does_not_rewind_unrelated_concurrent_rng_draws(monkeypatch) -> None:
    """Catch whole-fit RNG restoration erasing another caller's draws."""

    import src.task1.models.svgp as svgp

    original_numeric_matrix = svgp._numeric_matrix
    fit_entered = threading.Event()
    allow_fit_to_continue = threading.Event()

    def blocking_numeric_matrix(values: object, label: str) -> np.ndarray:
        if label == "X" and not fit_entered.is_set():
            fit_entered.set()
            if not allow_fit_to_continue.wait(timeout=10.0):
                raise RuntimeError("test did not release the fitting thread")
        return original_numeric_matrix(values, label)

    monkeypatch.setattr(svgp, "_numeric_matrix", blocking_numeric_matrix)
    x = np.linspace(-1.0, 1.0, 12, dtype=np.float64)[:, None]
    fitted = SVGPRegressor(inducing_count=4, epochs=1, seed=7085)
    failures: list[BaseException] = []

    def fit_in_thread() -> None:
        try:
            fitted.fit(x, x[:, 0])
        except BaseException as error:  # pragma: no cover - surfaced below
            failures.append(error)

    numpy_reference = np.random.RandomState(4321).random_sample(2)
    torch_generator = torch.Generator().manual_seed(4321)
    torch_reference = torch.rand(2, generator=torch_generator)
    np.random.seed(4321)
    torch.manual_seed(4321)
    worker = threading.Thread(target=fit_in_thread, daemon=True)
    worker.start()
    assert fit_entered.wait(timeout=10.0)
    first_numpy = np.random.random()
    first_torch = torch.rand(())
    allow_fit_to_continue.set()
    worker.join(timeout=20.0)

    assert not worker.is_alive()
    assert failures == []
    second_numpy = np.random.random()
    second_torch = torch.rand(())
    assert np.array_equal(np.array([first_numpy, second_numpy]), numpy_reference)
    assert torch.equal(torch.stack((first_torch, second_torch)), torch_reference)
    assert first_numpy != second_numpy
    assert not torch.equal(first_torch, second_torch)

    repeated = SVGPRegressor(inducing_count=4, epochs=1, seed=7085).fit(
        x, x[:, 0]
    )
    assert np.allclose(
        fitted.predict(x[::3]).location_r,
        repeated.predict(x[::3]).location_r,
        rtol=0.0,
        atol=1e-12,
    )


def test_timing_inputs_are_independently_reconstructible() -> None:
    """Catch an input hash whose formula or byte serialization is underspecified."""

    artifact_path = Path("artifacts/task1/gp_timing.json")

    def reject_duplicate_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        value: dict[str, object] = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON key: {key}")
            value[key] = item
        return value

    artifact = json.loads(
        artifact_path.read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicate_pairs,
    )
    settings = artifact["settings"]
    contract = artifact["synthetic_input_contract"]
    assert contract["score_formula"] == (
        "sin(matrix[:,0]) + 0.35*matrix[:,1] - 0.2*matrix[:,2]**2 "
        "+ 0.1*matrix[:,3]*matrix[:,4]"
    )
    assert contract["draw_order"] == ["matrix", "regression_noise"]
    assert contract["classification_rule"] == "score > median(score)"

    rng = np.random.Generator(np.random.PCG64(settings["seed"]))
    matrix = rng.normal(
        size=(settings["rows"], settings["features"])
    ).astype(np.float64)
    score = (
        np.sin(matrix[:, 0])
        + 0.35 * matrix[:, 1]
        - 0.2 * matrix[:, 2] ** 2
        + 0.1 * matrix[:, 3] * matrix[:, 4]
    )
    regression_noise = rng.normal(size=settings["rows"]).astype(np.float64)
    regression_target = score + 0.03 * regression_noise
    classification_target = (score > np.median(score)).astype(np.float64)
    arrays = {
        "matrix": matrix,
        "regression_target": regression_target,
        "classification_target": classification_target,
    }

    serialization = contract["canonical_serialization"]
    assert serialization["format"] == "task1_svgp_synthetic_inputs_v1"
    assert serialization["prefix_ascii"] == "TASK1_SVGP_SYNTHETIC_INPUT_V1\n"
    assert serialization["header_length"] == "unsigned 8-byte big-endian"
    assert serialization["header_json"] == (
        "UTF-8; sort_keys=True; separators=(',', ':'); allow_nan=False"
    )
    assert serialization["payload"] == (
        "field_order arrays as C-contiguous IEEE-754 little-endian float64 "
        "bytes with no padding"
    )
    header = serialization["header_value"]
    field_order = header["field_order"]
    assert field_order == [
        "matrix",
        "regression_target",
        "classification_target",
    ]
    for name in field_order:
        assert header["fields"][name] == {
            "dtype": "<f8",
            "shape": list(arrays[name].shape),
        }
    header_bytes = json.dumps(
        header,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    payloads = {
        name: np.ascontiguousarray(arrays[name], dtype="<f8").tobytes(order="C")
        for name in field_order
    }
    canonical = (
        serialization["prefix_ascii"].encode("ascii")
        + len(header_bytes).to_bytes(8, byteorder="big", signed=False)
        + header_bytes
        + b"".join(payloads[name] for name in field_order)
    )

    component_hashes = artifact["synthetic_component_sha256"]
    assert component_hashes["matrix"] == hashlib.sha256(payloads["matrix"]).hexdigest()
    assert component_hashes["score"] == hashlib.sha256(
        np.ascontiguousarray(score, dtype="<f8").tobytes(order="C")
    ).hexdigest()
    assert component_hashes["regression_target"] == hashlib.sha256(
        payloads["regression_target"]
    ).hexdigest()
    assert component_hashes["classification_target"] == hashlib.sha256(
        payloads["classification_target"]
    ).hexdigest()
    assert len(canonical) == artifact["canonical_input_byte_length"]
    assert hashlib.sha256(canonical).hexdigest() == artifact["hashes"][
        "synthetic_input_sha256"
    ]
