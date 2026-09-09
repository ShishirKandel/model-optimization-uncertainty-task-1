from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

from task2.plots import plot_cec_convergence


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for function in ("f6", "f9"):
        for dimension in (2, 10):
            for algorithm in ("ga", "pso"):
                offset = 0.0 if algorithm == "ga" else 0.2
                median = np.asarray([3.0, 2.0, 1.0]) + offset
                rows.append(
                    {
                        "function": function,
                        "dimension": dimension,
                        "algorithm": algorithm,
                        "evaluations": [100, 200, 300],
                        "q1_log10_error": (median - 0.5).tolist(),
                        "median_log10_error": median.tolist(),
                        "q3_log10_error": (median + 0.25).tolist(),
                    }
                )
    return rows


def test_cec_convergence_plot_has_all_four_panels_and_both_algorithms() -> None:
    figure = plot_cec_convergence(_rows())
    try:
        assert len(figure.axes) == 4
        for axis in figure.axes:
            assert {line.get_label() for line in axis.lines} == {"GA", "PSO"}
            assert len(axis.collections) == 2
            assert "log" in axis.get_ylabel().lower()
            ga_line = next(line for line in axis.lines if line.get_label() == 'GA')
            np.testing.assert_array_equal(ga_line.get_xdata(), [100, 200, 300])
            np.testing.assert_allclose(ga_line.get_ydata(), [3.0, 2.0, 1.0])
            ga_band = axis.collections[0].get_paths()[0].vertices
            np.testing.assert_allclose(
                ga_band,
                [
                    [100.0, 3.25],
                    [100.0, 2.5],
                    [200.0, 1.5],
                    [300.0, 0.5],
                    [300.0, 1.25],
                    [300.0, 1.25],
                    [200.0, 2.25],
                    [100.0, 3.25],
                    [100.0, 3.25],
                ],
            )
    finally:
        plt.close(figure)


def test_cec_convergence_plot_rejects_missing_duplicate_and_invalid_bands() -> None:
    with pytest.raises(ValueError, match="eight"):
        plot_cec_convergence(_rows()[:-1])

    duplicate = _rows()
    duplicate[-1] = dict(duplicate[0])
    with pytest.raises(ValueError, match="duplicate"):
        plot_cec_convergence(duplicate)

    invalid = _rows()
    invalid[0] = {
        **invalid[0],
        "q1_log10_error": [3.1, 2.1, 1.1],
    }
    with pytest.raises(ValueError, match="bands"):
        plot_cec_convergence(invalid)
