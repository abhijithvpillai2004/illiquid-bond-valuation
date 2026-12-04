"""Tests for split conformal prediction intervals."""

import numpy as np

from src.conformal import (
    ALPHAS,
    compute_calibration_residuals,
    compute_conformal_quantile,
    predict_intervals,
)
from src.model import load_or_generate_bonds, split_dataset, train_and_evaluate


def test_conformal_intervals_ordering_finiteness_and_lengths(tmp_path) -> None:
    """Intervals must satisfy lower <= y_hat <= upper, finite q, and matching input lengths."""
    data_path = tmp_path / "bonds.csv"
    metrics_path = tmp_path / "baseline_metrics.json"

    model, _ = train_and_evaluate(data_path=data_path, metrics_path=metrics_path, seed=42)
    df = load_or_generate_bonds(data_path=data_path, seed=42)
    splits = split_dataset(df, seed=42)

    y_cal_pred = model.predict(splits.X_cal)
    residuals = compute_calibration_residuals(splits.y_cal, y_cal_pred)

    y_test_pred = model.predict(splits.X_test)
    y_illiquid_pred = model.predict(splits.X_illiquid)

    for alpha in ALPHAS:
        q, _ = compute_conformal_quantile(residuals, alpha)
        assert np.isfinite(q)

        for y_hat in (y_test_pred, y_illiquid_pred):
            lower, upper = predict_intervals(y_hat, q)
            assert len(lower) == len(y_hat)
            assert len(upper) == len(y_hat)
            assert np.all(lower <= y_hat)
            assert np.all(y_hat <= upper)


def test_higher_confidence_gives_wider_intervals(tmp_path) -> None:
    """Decreasing alpha (higher confidence) must produce non-decreasing, wider intervals."""
    data_path = tmp_path / "bonds.csv"
    metrics_path = tmp_path / "baseline_metrics.json"

    model, _ = train_and_evaluate(data_path=data_path, metrics_path=metrics_path, seed=42)
    df = load_or_generate_bonds(data_path=data_path, seed=42)
    splits = split_dataset(df, seed=42)

    residuals = compute_calibration_residuals(splits.y_cal, model.predict(splits.X_cal))
    quantiles = [compute_conformal_quantile(residuals, alpha)[0] for alpha in ALPHAS]
    widths = [2.0 * q for q in quantiles]

    # ALPHAS = (0.5, 0.2, 0.1, 0.05) -> confidence increases -> widths must increase
    assert all(w_low <= w_high for w_low, w_high in zip(widths, widths[1:]))
    assert widths[-1] > widths[0]
