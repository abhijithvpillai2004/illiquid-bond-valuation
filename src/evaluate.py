"""Empirical coverage evaluation for split conformal bond price intervals."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.conformal import (
    ALPHAS,
    compute_calibration_residuals,
    compute_conformal_quantile,
    predict_intervals,
)
from src.model import load_or_generate_bonds, split_dataset, train_and_evaluate

RATING_ORDER: list[str] = ["AAA", "AA", "A", "BBB", "BB"]
MATURITY_BUCKETS: list[str] = ["1-3", "4-7", "8-10"]


def assign_maturity_bucket(maturities: pd.Series) -> pd.Series:
    """Bucket integer maturities into '1-3', '4-7', and '8-10' year bands."""
    return pd.cut(
        maturities,
        bins=[0, 3, 7, 10],
        labels=MATURITY_BUCKETS,
        right=True,
    ).astype(str)


def compute_coverage_stats(
    y_true: pd.Series | np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, float | int]:
    """Compute covered count, total count, empirical coverage, and mean width against true_price."""
    y_arr = np.asarray(y_true, dtype=float)
    low_arr = np.asarray(lower, dtype=float)
    high_arr = np.asarray(upper, dtype=float)

    if len(y_arr) == 0:
        raise ValueError("Evaluation set cannot be empty.")

    in_interval = (low_arr <= y_arr) & (y_arr <= high_arr)
    covered = int(np.sum(in_interval))
    total = int(len(y_arr))
    return {
        "covered": covered,
        "total": total,
        "coverage": float(covered / total),
        "mean_width": float(np.mean(high_arr - low_arr)),
    }


def compute_group_coverage(
    groups: pd.Series,
    group_order: list[str],
    y_true: pd.Series | np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Compute empirical coverage and bond count per subgroup."""
    y_arr = np.asarray(y_true, dtype=float)
    low_arr = np.asarray(lower, dtype=float)
    high_arr = np.asarray(upper, dtype=float)
    group_arr = groups.to_numpy()

    breakdown: dict[str, dict[str, float | int]] = {}
    for label in group_order:
        mask = group_arr == label
        count = int(np.sum(mask))
        if count == 0:
            breakdown[label] = {"count": 0, "covered": 0, "coverage": 0.0}
            continue
        covered = int(np.sum((low_arr[mask] <= y_arr[mask]) & (y_arr[mask] <= high_arr[mask])))
        breakdown[label] = {
            "count": count,
            "covered": covered,
            "coverage": float(covered / count),
        }
    return breakdown


def evaluate_conformal_coverage(
    data_path: str | Path = "data/bonds.csv",
    baseline_metrics_path: str | Path = "results/baseline_metrics.json",
    output_path: str | Path = "results/coverage.json",
    alphas: tuple[float, ...] = ALPHAS,
    seed: int = 42,
) -> dict[str, object]:
    """Measure empirical coverage of split conformal intervals without modifying model or quantiles."""
    model, _ = train_and_evaluate(
        data_path=data_path,
        metrics_path=baseline_metrics_path,
        seed=seed,
    )
    df = load_or_generate_bonds(data_path=data_path, seed=seed)
    splits = split_dataset(df, seed=seed)

    residuals = compute_calibration_residuals(splits.y_cal, model.predict(splits.X_cal))
    y_test_pred = model.predict(splits.X_test)
    y_illiquid_pred = model.predict(splits.X_illiquid)

    coverage_by_alpha: dict[str, dict[str, object]] = {}
    breakdown_90: dict[str, dict[str, object]] = {}

    for alpha in alphas:
        q, _ = compute_conformal_quantile(residuals, alpha)
        test_lower, test_upper = predict_intervals(y_test_pred, q)
        illiquid_lower, illiquid_upper = predict_intervals(y_illiquid_pred, q)

        test_stats = compute_coverage_stats(splits.y_test, test_lower, test_upper)
        illiquid_stats = compute_coverage_stats(splits.y_illiquid, illiquid_lower, illiquid_upper)

        coverage_by_alpha[str(alpha)] = {
            "target_coverage": round(1.0 - alpha, 4),
            "q": q,
            "test": test_stats,
            "illiquid_holdout": illiquid_stats,
        }

        if np.isclose(alpha, 0.1):
            breakdown_90 = {
                "test": {
                    "by_rating": compute_group_coverage(
                        splits.X_test["rating"],
                        RATING_ORDER,
                        splits.y_test,
                        test_lower,
                        test_upper,
                    ),
                    "by_maturity_bucket": compute_group_coverage(
                        assign_maturity_bucket(splits.X_test["maturity"]),
                        MATURITY_BUCKETS,
                        splits.y_test,
                        test_lower,
                        test_upper,
                    ),
                },
                "illiquid_holdout": {
                    "by_rating": compute_group_coverage(
                        splits.X_illiquid["rating"],
                        RATING_ORDER,
                        splits.y_illiquid,
                        illiquid_lower,
                        illiquid_upper,
                    ),
                    "by_maturity_bucket": compute_group_coverage(
                        assign_maturity_bucket(splits.X_illiquid["maturity"]),
                        MATURITY_BUCKETS,
                        splits.y_illiquid,
                        illiquid_lower,
                        illiquid_upper,
                    ),
                },
            }

    results: dict[str, object] = {
        "seed": seed,
        "scoring_target": "true_price",
        "coverage_by_alpha": coverage_by_alpha,
        "breakdown_90pct": breakdown_90,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    report = evaluate_conformal_coverage()
    stats_90 = report["coverage_by_alpha"]["0.1"]["test"]
    print(
        f"Test set 90% conformal level (alpha=0.1): "
        f"covered={stats_90['covered']}, total={stats_90['total']}, "
        f"coverage={stats_90['coverage']:.6f} ({stats_90['coverage'] * 100:.2f}%)"
    )
    print(json.dumps(report, indent=2))
