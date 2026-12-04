"""Split conformal prediction intervals for illiquid bond valuation."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.model import load_or_generate_bonds, split_dataset, train_and_evaluate

ALPHAS: tuple[float, ...] = (0.5, 0.2, 0.1, 0.05)


def compute_calibration_residuals(
    y_cal_true: pd.Series | np.ndarray,
    y_cal_pred: np.ndarray,
) -> np.ndarray:
    """Compute absolute residuals |y_cal - y_hat_cal| on the calibration set."""
    y_true_arr = np.asarray(y_cal_true, dtype=float)
    y_pred_arr = np.asarray(y_cal_pred, dtype=float)
    if len(y_true_arr) == 0:
        raise ValueError("Calibration set cannot be empty.")
    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError("y_cal_true and y_cal_pred must have the same length.")
    return np.abs(y_true_arr - y_pred_arr)


def compute_conformal_quantile(residuals: np.ndarray, alpha: float) -> tuple[float, float]:
    """Compute the finite-sample split conformal quantile via explicit order statistic.

    Computes k = ceil((n + 1) * (1 - alpha)) and returns the k-th smallest residual
    (index k - 1). If k > n, falls back to returning math.inf (infinite interval)
    with level k / n so finite-sample coverage still holds conservatively.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    res_arr = np.asarray(residuals, dtype=float)
    n = len(res_arr)
    if n == 0:
        raise ValueError("residuals cannot be empty.")

    k = math.ceil((n + 1) * (1.0 - alpha))
    level = k / n
    if k > n:
        return math.inf, level

    sorted_residuals = np.sort(res_arr)
    q = float(sorted_residuals[k - 1])
    return q, level


def predict_intervals(
    y_hat: np.ndarray,
    q: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct symmetric prediction intervals [y_hat - q, y_hat + q]."""
    preds = np.asarray(y_hat, dtype=float)
    return preds - q, preds + q


def run_conformal_calibration(
    data_path: str | Path = "data/bonds.csv",
    baseline_metrics_path: str | Path = "results/baseline_metrics.json",
    output_path: str | Path = "results/conformal_quantiles.json",
    alphas: tuple[float, ...] = ALPHAS,
    seed: int = 42,
) -> dict[str, object]:
    """Fit baseline model, calibrate split conformal quantiles on calibration set only, and save results."""
    model, _ = train_and_evaluate(
        data_path=data_path,
        metrics_path=baseline_metrics_path,
        seed=seed,
    )
    df = load_or_generate_bonds(data_path=data_path, seed=seed)
    splits = split_dataset(df, seed=seed)

    y_cal_pred = model.predict(splits.X_cal)
    residuals = compute_calibration_residuals(splits.y_cal, y_cal_pred)

    y_test_pred = model.predict(splits.X_test)
    y_illiquid_pred = model.predict(splits.X_illiquid)

    quantiles_summary: dict[str, dict[str, float]] = {}
    for alpha in alphas:
        q, level = compute_conformal_quantile(residuals, alpha)
        test_lower, test_upper = predict_intervals(y_test_pred, q)
        illiquid_lower, illiquid_upper = predict_intervals(y_illiquid_pred, q)

        quantiles_summary[str(alpha)] = {
            "coverage_target": round(1.0 - alpha, 4),
            "quantile_level": level,
            "q": q,
            "interval_width": float(2.0 * q),
            "test_mean_width": float(np.mean(test_upper - test_lower)),
            "illiquid_mean_width": float(np.mean(illiquid_upper - illiquid_lower)),
        }

    result: dict[str, object] = {
        "seed": seed,
        "calibration_size": len(splits.X_cal),
        "test_size": len(splits.X_test),
        "illiquid_size": len(splits.X_illiquid),
        "quantile_method": "order_statistic: sorted_residuals[ceil((n+1)*(1-alpha)) - 1] (inf if k > n)",
        "quantiles": quantiles_summary,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    summary = run_conformal_calibration()
    print(json.dumps(summary, indent=2))
