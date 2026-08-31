"""Sparse variational Gaussian-process models for Task 1.

The wrappers deliberately accept already transformed numeric matrices. Fold-local
feature selection and preprocessing remain the caller's responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass

import gpytorch
import numpy as np
import torch
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
from gpytorch.means import ConstantMean
from gpytorch.models import ApproximateGP
from gpytorch.variational import (
    CholeskyVariationalDistribution,
    VariationalStrategy,
)
from torch import Tensor


@dataclass(frozen=True)
class RegressionPosterior:
    """Observation-posterior location and scale on the log-ratio scale."""

    location_r: np.ndarray
    scale_r: np.ndarray

    @property
    def median_proportional_change(self) -> np.ndarray:
        """Return the transformed median, not the lognormal mean."""

        return np.expm1(self.location_r)

    def proportional_interval(
        self, standard_deviations: float = 1.96
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transform the two interval endpoints separately."""

        lower = np.expm1(self.location_r - standard_deviations * self.scale_r)
        upper = np.expm1(self.location_r + standard_deviations * self.scale_r)
        return lower, upper

class _LocallySeededCholeskyVariationalDistribution(
    CholeskyVariationalDistribution
):
    """Initialise variational parameters from an isolated Torch generator."""

    def __init__(self, num_inducing_points: int, seed: int) -> None:
        super().__init__(num_inducing_points)
        self._initialization_seed = seed

    def initialize_variational_distribution(
        self, prior_dist: MultivariateNormal
    ) -> None:
        generator = torch.Generator(device=prior_dist.mean.device).manual_seed(
            self._initialization_seed
        )
        noise = torch.randn(
            prior_dist.mean.shape,
            dtype=prior_dist.mean.dtype,
            device=prior_dist.mean.device,
            generator=generator,
        )
        with torch.no_grad():
            self.variational_mean.copy_(
                prior_dist.mean + self.mean_init_std * noise
            )
            self.chol_variational_covar.copy_(
                prior_dist.lazy_covariance_matrix.cholesky().to_dense()
            )


class _VariationalGP(ApproximateGP):
    def __init__(self, inducing_points: Tensor, kernel: str, seed: int) -> None:
        distribution = _LocallySeededCholeskyVariationalDistribution(
            inducing_points.size(0), seed
        )
        strategy = VariationalStrategy(
            self,
            inducing_points,
            distribution,
            learn_inducing_locations=False,
        )
        super().__init__(strategy)
        dimensions = inducing_points.size(1)
        if kernel == "matern32":
            base_kernel = MaternKernel(nu=1.5, ard_num_dims=dimensions)
        elif kernel == "rbf":
            base_kernel = RBFKernel(ard_num_dims=dimensions)
        else:  # guarded by the public wrapper
            raise ValueError(f"unsupported kernel: {kernel}")
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(base_kernel)

    def forward(self, values: Tensor) -> MultivariateNormal:
        return MultivariateNormal(
            self.mean_module(values), self.covar_module(values)
        )


def _seeded_modules(
    inducing: Tensor, kernel: str, seed: int, *, classification: bool
) -> tuple[_VariationalGP, gpytorch.likelihoods.Likelihood]:
    """Build modules whose stochastic initialization uses only local state."""

    model = _VariationalGP(inducing, kernel, seed).double()
    likelihood = (
        gpytorch.likelihoods.BernoulliLikelihood().double()
        if classification
        else gpytorch.likelihoods.GaussianLikelihood().double()
    )
    return model, likelihood


def _numeric_matrix(values: object, label: str) -> np.ndarray:
    try:
        matrix = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric") from error
    if matrix.ndim != 2:
        raise ValueError(f"{label} must be a two-dimensional matrix")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{label} must be non-empty")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{label} must contain only finite values")
    return np.array(matrix, dtype=np.float64, copy=True)


def _numeric_target(values: object, rows: int, label: str) -> np.ndarray:
    try:
        target = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric") from error
    if target.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional")
    if target.size == 0:
        raise ValueError(f"{label} must be non-empty")
    if len(target) != rows:
        raise ValueError(f"{label} length must match X rows")
    if not np.isfinite(target).all():
        raise ValueError(f"{label} must contain only finite values")
    return np.array(target, dtype=np.float64, copy=True)


def _kernel_name(value: str) -> str:
    normalized = value.lower().replace("-", "").replace("/", "")
    if normalized in {"matern32", "matern1.5"}:
        return "matern32"
    if normalized == "rbf":
        return "rbf"
    raise ValueError("kernel must be 'matern32' or 'rbf'")


def select_inducing_points(X: object, count: int, seed: int) -> np.ndarray:
    """Select unique initial inducing points solely from the supplied rows."""

    matrix = _numeric_matrix(X, "X")
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        raise ValueError("count must be a positive integer")
    if count <= 0:
        raise ValueError("count must be a positive integer")
    if count >= len(matrix):
        return matrix.copy()
    indices = np.random.default_rng(seed).choice(len(matrix), count, replace=False)
    return matrix[indices].copy()


class SVGPRegressor:
    """CPU sparse variational GP regression with deterministic re-fitting."""

    def __init__(
        self,
        *,
        inducing_count: int = 128,
        epochs: int = 100,
        seed: int = 7085,
        kernel: str = "matern32",
        learning_rate: float = 0.05,
        batch_size: int = 256,
        early_stopping_patience: int | None = None,
        early_stopping_min_delta: float = 0.0,
    ) -> None:
        self.inducing_count = inducing_count
        self.epochs = epochs
        self.seed = seed
        self.kernel = _kernel_name(kernel)
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self.model_: _VariationalGP | None = None
        self.likelihood_: gpytorch.likelihoods.GaussianLikelihood | None = None
        self.history_: dict[str, object] | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        X: object,
        y: object,
        *,
        validation_data: tuple[object, object] | None = None,
    ) -> "SVGPRegressor":
        self.model_ = None
        self.likelihood_ = None
        self.history_ = None
        self.n_features_in_ = None
        matrix = _numeric_matrix(X, "X")
        target = _numeric_target(y, len(matrix), "y")
        if validation_data is None:
            validation_matrix = matrix
            validation_target = target
        else:
            if not isinstance(validation_data, tuple) or len(validation_data) != 2:
                raise ValueError("validation_data must be an (X, y) tuple")
            validation_matrix = _numeric_matrix(validation_data[0], "validation X")
            if validation_matrix.shape[1] != matrix.shape[1]:
                raise ValueError("validation X feature count must match training X")
            validation_target = _numeric_target(
                validation_data[1], len(validation_matrix), "validation y"
            )
        if self.epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if (
            self.early_stopping_patience is not None
            and (
                isinstance(self.early_stopping_patience, bool)
                or not isinstance(self.early_stopping_patience, int)
                or self.early_stopping_patience <= 0
            )
        ):
            raise ValueError("early_stopping_patience must be a positive integer")
        if (
            not np.isfinite(self.early_stopping_min_delta)
            or self.early_stopping_min_delta < 0.0
        ):
            raise ValueError("early_stopping_min_delta must be finite and non-negative")

        inputs = torch.as_tensor(matrix, dtype=torch.float64)
        targets = torch.as_tensor(target, dtype=torch.float64)
        validation_inputs = torch.as_tensor(validation_matrix, dtype=torch.float64)
        validation_targets = torch.as_tensor(validation_target, dtype=torch.float64)
        inducing = torch.as_tensor(
            select_inducing_points(matrix, self.inducing_count, self.seed),
            dtype=torch.float64,
        )
        model, likelihood = _seeded_modules(
            inducing, self.kernel, self.seed, classification=False
        )
        model.train()
        likelihood.train()
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(likelihood.parameters()),
            lr=self.learning_rate,
        )
        objective = gpytorch.mlls.VariationalELBO(
            likelihood, model, num_data=len(inputs)
        )
        generator = torch.Generator().manual_seed(self.seed)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(inputs, targets),
            batch_size=min(self.batch_size, len(inputs)),
            shuffle=True,
            generator=generator,
        )
        records: list[dict[str, object]] = []
        best_metric = float("inf")
        best_epoch = 0
        stale_epochs = 0
        early_stopped = False
        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            for batch_x, batch_y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = -objective(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(batch_x)
            model.eval()
            likelihood.eval()
            with torch.no_grad():
                validation = likelihood(model(validation_inputs)).mean
                metric = float(
                    torch.mean(torch.abs(validation - validation_targets))
                )
            is_best = metric < best_metric - self.early_stopping_min_delta
            if is_best:
                best_metric = metric
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1
            stop_now = (
                self.early_stopping_patience is not None
                and stale_epochs >= self.early_stopping_patience
            )
            records.append(
                {
                    "epoch": epoch,
                    "elbo_loss": total_loss / len(inputs),
                    "validation_metric": metric,
                    "is_best": is_best,
                    "early_stop": stop_now,
                }
            )
            if stop_now:
                early_stopped = True
                break
            model.train()
            likelihood.train()
        model.eval()
        likelihood.eval()
        self.model_ = model
        self.likelihood_ = likelihood
        self.n_features_in_ = matrix.shape[1]
        self.history_ = {
            "epochs": records,
            "completed_epochs": len(records),
            "best_epoch": best_epoch,
            "early_stopped": early_stopped,
            "status": "early_stopped" if early_stopped else "max_epochs",
        }
        return self

    def predict(self, X: object) -> RegressionPosterior:
        if self.model_ is None or self.likelihood_ is None:
            raise RuntimeError("SVGPRegressor must be fitted before prediction")
        matrix = _numeric_matrix(X, "X")
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError("X feature count does not match fitted data")
        values = torch.as_tensor(matrix, dtype=torch.float64)
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            posterior = self.likelihood_(self.model_(values))
        location = posterior.mean.detach().cpu().numpy().astype(np.float64)
        scale = posterior.variance.sqrt().detach().cpu().numpy().astype(np.float64)
        return RegressionPosterior(location_r=location, scale_r=scale)


class SVGPClassifier:
    """CPU sparse variational GP binary classifier."""

    def __init__(
        self,
        *,
        inducing_count: int = 128,
        epochs: int = 100,
        seed: int = 7085,
        kernel: str = "matern32",
        learning_rate: float = 0.05,
        batch_size: int = 256,
        early_stopping_patience: int | None = None,
        early_stopping_min_delta: float = 0.0,
    ) -> None:
        self.inducing_count = inducing_count
        self.epochs = epochs
        self.seed = seed
        self.kernel = _kernel_name(kernel)
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self.model_: _VariationalGP | None = None
        self.likelihood_: gpytorch.likelihoods.BernoulliLikelihood | None = None
        self.history_: dict[str, object] | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        X: object,
        y: object,
        *,
        validation_data: tuple[object, object] | None = None,
    ) -> "SVGPClassifier":
        self.model_ = None
        self.likelihood_ = None
        self.history_ = None
        self.n_features_in_ = None
        matrix = _numeric_matrix(X, "X")
        raw_target = np.asarray(y)
        if raw_target.dtype.kind not in "biuf":
            raise ValueError("classification y labels must be numeric 0 or 1")
        target = _numeric_target(y, len(matrix), "y")
        labels = set(np.unique(target))
        if not labels.issubset({0.0, 1.0}):
            raise ValueError("classification y must contain only binary labels {0, 1}")
        if labels != {0.0, 1.0}:
            raise ValueError("classification y must contain both binary classes")
        if validation_data is None:
            validation_matrix = matrix
            validation_target = target
        else:
            if not isinstance(validation_data, tuple) or len(validation_data) != 2:
                raise ValueError("validation_data must be an (X, y) tuple")
            validation_matrix = _numeric_matrix(validation_data[0], "validation X")
            if validation_matrix.shape[1] != matrix.shape[1]:
                raise ValueError("validation X feature count must match training X")
            raw_validation_target = np.asarray(validation_data[1])
            if raw_validation_target.dtype.kind not in "biuf":
                raise ValueError("classification validation labels must be numeric")
            validation_target = _numeric_target(
                validation_data[1], len(validation_matrix), "validation y"
            )
            if not set(np.unique(validation_target)).issubset({0.0, 1.0}):
                raise ValueError("classification validation y must contain only {0, 1}")
        if self.epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if (
            self.early_stopping_patience is not None
            and (
                isinstance(self.early_stopping_patience, bool)
                or not isinstance(self.early_stopping_patience, int)
                or self.early_stopping_patience <= 0
            )
        ):
            raise ValueError("early_stopping_patience must be a positive integer")
        if (
            not np.isfinite(self.early_stopping_min_delta)
            or self.early_stopping_min_delta < 0.0
        ):
            raise ValueError("early_stopping_min_delta must be finite and non-negative")

        inputs = torch.as_tensor(matrix, dtype=torch.float64)
        targets = torch.as_tensor(target, dtype=torch.float64)
        validation_inputs = torch.as_tensor(validation_matrix, dtype=torch.float64)
        validation_targets = torch.as_tensor(validation_target, dtype=torch.float64)
        inducing = torch.as_tensor(
            select_inducing_points(matrix, self.inducing_count, self.seed),
            dtype=torch.float64,
        )
        model, likelihood = _seeded_modules(
            inducing, self.kernel, self.seed, classification=True
        )
        model.train()
        likelihood.train()
        optimizer = torch.optim.Adam(
            list(model.parameters()) + list(likelihood.parameters()),
            lr=self.learning_rate,
        )
        objective = gpytorch.mlls.VariationalELBO(
            likelihood, model, num_data=len(inputs)
        )
        generator = torch.Generator().manual_seed(self.seed)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(inputs, targets),
            batch_size=min(self.batch_size, len(inputs)),
            shuffle=True,
            generator=generator,
        )
        records: list[dict[str, object]] = []
        best_metric = float("inf")
        best_epoch = 0
        stale_epochs = 0
        early_stopped = False
        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            for batch_x, batch_y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = -objective(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(batch_x)
            model.eval()
            likelihood.eval()
            with torch.no_grad():
                probability = likelihood(model(validation_inputs)).probs
                metric = float(
                    torch.mean((probability - validation_targets) ** 2)
                )
            is_best = metric < best_metric - self.early_stopping_min_delta
            if is_best:
                best_metric = metric
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1
            stop_now = (
                self.early_stopping_patience is not None
                and stale_epochs >= self.early_stopping_patience
            )
            records.append(
                {
                    "epoch": epoch,
                    "elbo_loss": total_loss / len(inputs),
                    "validation_metric": metric,
                    "is_best": is_best,
                    "early_stop": stop_now,
                }
            )
            if stop_now:
                early_stopped = True
                break
            model.train()
            likelihood.train()
        model.eval()
        likelihood.eval()
        self.model_ = model
        self.likelihood_ = likelihood
        self.n_features_in_ = matrix.shape[1]
        self.history_ = {
            "epochs": records,
            "completed_epochs": len(records),
            "best_epoch": best_epoch,
            "early_stopped": early_stopped,
            "status": "early_stopped" if early_stopped else "max_epochs",
        }
        return self

    def predict_proba(self, X: object) -> np.ndarray:
        if self.model_ is None or self.likelihood_ is None:
            raise RuntimeError("SVGPClassifier must be fitted before prediction")
        matrix = _numeric_matrix(X, "X")
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError("X feature count does not match fitted data")
        values = torch.as_tensor(matrix, dtype=torch.float64)
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            probability = self.likelihood_(self.model_(values)).probs
        return probability.detach().cpu().numpy().astype(np.float64)
