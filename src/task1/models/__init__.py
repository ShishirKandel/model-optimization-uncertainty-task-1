"""Task 1 model families."""

from .baselines import (
    ClassificationPrediction,
    RegressionPrediction,
    fit_classifier_baseline,
    fit_regression_baseline,
)
from .svgp import (
    RegressionPosterior,
    SVGPClassifier,
    SVGPRegressor,
    select_inducing_points,
)

__all__ = [
    "ClassificationPrediction",
    "RegressionPrediction",
    "RegressionPosterior",
    "SVGPClassifier",
    "SVGPRegressor",
    "fit_classifier_baseline",
    "fit_regression_baseline",
    "select_inducing_points",
]
