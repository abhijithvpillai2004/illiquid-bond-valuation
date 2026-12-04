"""Market-stress evaluation for base-calibrated and recalibrated conformal intervals."""

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.conformal import (
    compute_calibration_residuals,
    compute_conformal_quantile,
    predict_intervals,
)
from src.evaluate import compute_coverage_stats
from src.generator import generate_bond_dataset
from src.model import build_baseline_pipeline, split_dataset
from src.mondrian import compute_rating_quantiles, predict_mondrian_intervals

STRESS_ALPHAS: tuple[float, ...] = (0.1, 0.05)

STRESS_SCENARIOS: tuple[tuple[str, float, float], ...] = (
    ("spread_1.00_shift_0.000", 1.0, 0.0),
    ("spread_1.25_shift_0.000", 1.25, 0.0),
    ("spread_1.50_shift_0.000", 1.5, 0.0),
    ("spread_2.00_shift_0.000", 2.0, 0.0),
    ("spread_1.00_shift_-0.005", 1.0, -0.005),
    ("spread_1.00_shift_+0.005", 1.0, 0.005),
    ("spread_1.00_shift_+0.010", 1.0, 0.01),
)


def _generate_in_memory(
    n_samples: int,
    seed: int,
    spread_multiplier: float = 1.0,
    curve_shift: float = 0.0,
) -> pd.DataFrame:
    """Generate a synthetic bond dataset in a temporary directory without touching data/bonds.csv."""
    with tempfile.TemporaryDirectory() as tmpdir:
        return generate_bond_dataset(
            n_samples=n_samples,
            seed=seed,
            output_path=Path(tmpdir) / "bonds.csv",
            spread_multiplier=spread_multiplier,
            curve_shift=curve_shift,
        )


def _score_intervals(
    y_true: pd.Series,
    y_pred: np.ndarray,
    test_ratings: pd.Series,
    cal_ratings: pd.Series,
    cal_residuals: np.ndarray,
    alphas: tuple[float, ...],
) -> dict[str, dict[str, dict[str, float]]]:
    """Calibrate global and Mondrian quantiles from cal_residuals and score on y_true."""
    scored: dict[str, dict[str, dict[str, float]]] = {}
    for alpha in alphas:
        global_q, _ = compute_conformal_quantile(cal_residuals, alpha)
        g_low, g_high = predict_intervals(y_pred, global_q)
        g_stats = compute_coverage_stats(y_true, g_low, g_high)

        _, rating_q_info = compute_rating_quantiles(cal_ratings, cal_residuals, alpha)
        m_low, m_high = predict_mondrian_intervals(
            y_pred, test_ratings, rating_q_info, global_q
        )
        m_stats = compute_coverage_stats(y_true, m_low, m_high)

        scored[str(alpha)] = {
            "global": {
                "coverage": float(g_stats["coverage"]),
                "mean_width": float(g_stats["mean_width"]),
            },
            "mondrian": {
                "coverage": float(m_stats["coverage"]),
                "mean_width": float(m_stats["mean_width"]),
            },
        }
    return scored


def evaluate_seed_stress(
    seed: int,
    n_samples: int = 2000,
    alphas: tuple[float, ...] = STRESS_ALPHAS,
    scenarios: tuple[tuple[str, float, float], ...] = STRESS_SCENARIOS,
) -> dict[str, object]:
    """Train on base market for one seed and evaluate base vs. recalibrated intervals under stress."""
    base_df = _generate_in_memory(n_samples=n_samples, seed=seed)
    base_splits = split_dataset(base_df, seed=seed)

    model = build_baseline_pipeline(seed=seed)
    model.fit(base_splits.X_train, base_splits.y_train)
    base_cal_residuals = compute_calibration_residuals(
        base_splits.y_cal, model.predict(base_splits.X_cal)
    )

    scenario_results: dict[str, object] = {}
    for name, spread_mult, curve_shift in scenarios:
        if spread_mult == 1.0 and curve_shift == 0.0:
            stressed_splits = base_splits
        else:
            stressed_df = _generate_in_memory(
                n_samples=n_samples,
                seed=seed,
                spread_multiplier=spread_mult,
                curve_shift=curve_shift,
            )
            stressed_splits = split_dataset(stressed_df, seed=seed)

        test_pred = model.predict(stressed_splits.X_test)
        test_mae = float(mean_absolute_error(stressed_splits.y_test, test_pred))

        base_cal_scores = _score_intervals(
            stressed_splits.y_test,
            test_pred,
            stressed_splits.X_test["rating"],
            base_splits.X_cal["rating"],
            base_cal_residuals,
            alphas,
        )

        stressed_cal_residuals = compute_calibration_residuals(
            stressed_splits.y_cal, model.predict(stressed_splits.X_cal)
        )
        recal_scores = _score_intervals(
            stressed_splits.y_test,
            test_pred,
            stressed_splits.X_test["rating"],
            stressed_splits.X_cal["rating"],
            stressed_cal_residuals,
            alphas,
        )

        scenario_results[name] = {
            "spread_multiplier": spread_mult,
            "curve_shift": curve_shift,
            "test_mae": test_mae,
            "base_calibrated": base_cal_scores,
            "recalibrated": recal_scores,
        }

    return {"seed": seed, "scenarios": scenario_results}


def _aggregate_scenario(
    per_seed: list[dict[str, object]],
    name: str,
    spread_mult: float,
    curve_shift: float,
    alphas: tuple[float, ...],
) -> dict[str, object]:
    """Aggregate MAE, base-calibrated, and recalibrated coverage/width across seeds."""
    maes = np.array([e["scenarios"][name]["test_mae"] for e in per_seed], dtype=float)
    by_alpha: dict[str, object] = {}

    for alpha in alphas:
        a_key = str(alpha)
        alpha_entry: dict[str, object] = {}
        for method in ("global", "mondrian"):
            base_covs = [
                e["scenarios"][name]["base_calibrated"][a_key][method]["coverage"]
                for e in per_seed
            ]
            base_widths = [
                e["scenarios"][name]["base_calibrated"][a_key][method]["mean_width"]
                for e in per_seed
            ]
            recal_covs = [
                e["scenarios"][name]["recalibrated"][a_key][method]["coverage"]
                for e in per_seed
            ]
            recal_widths = [
                e["scenarios"][name]["recalibrated"][a_key][method]["mean_width"]
                for e in per_seed
            ]
            alpha_entry[method] = {
                "base_calibrated": {
                    "mean_coverage": float(np.mean(base_covs)),
                    "min_coverage": float(np.min(base_covs)),
                    "mean_width": float(np.mean(base_widths)),
                },
                "recalibrated": {
                    "mean_coverage": float(np.mean(recal_covs)),
                    "min_coverage": float(np.min(recal_covs)),
                    "mean_width": float(np.mean(recal_widths)),
                },
            }
        by_alpha[a_key] = alpha_entry

    return {
        "spread_multiplier": spread_mult,
        "curve_shift": curve_shift,
        "mean_mae": float(np.mean(maes)),
        "by_alpha": by_alpha,
    }


def run_stress_study(
    n_seeds: int = 20,
    n_samples: int = 2000,
    alphas: tuple[float, ...] = STRESS_ALPHAS,
    scenarios: tuple[tuple[str, float, float], ...] = STRESS_SCENARIOS,
    output_path: str | Path = "results/stress.json",
) -> dict[str, object]:
    """Run market-stress evaluation across seeds 0..n_seeds-1 and save to JSON."""
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")

    start = time.perf_counter()
    per_seed = [
        evaluate_seed_stress(
            seed=seed, n_samples=n_samples, alphas=alphas, scenarios=scenarios
        )
        for seed in range(n_seeds)
    ]

    summary = {
        name: _aggregate_scenario(per_seed, name, spread_mult, curve_shift, alphas)
        for name, spread_mult, curve_shift in scenarios
    }
    runtime_seconds = float(time.perf_counter() - start)

    result: dict[str, object] = {
        "n_seeds": n_seeds,
        "n_samples_per_seed": n_samples,
        "runtime_seconds": round(runtime_seconds, 4),
        "summary": summary,
        "per_seed": per_seed,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def format_stress_table(report: dict[str, object]) -> str:
    """Format one compact comparison table across scenarios, alphas, and methods."""
    header = (
        f"{'Scenario':<25} | {'MAE':>6} | {'Alpha':>5} | {'Method':<8} | "
        f"{'Base Cov (Min)':>14} | {'Base W':>6} | "
        f"{'Recal Cov (Min)':>15} | {'Recal W':>7}"
    )
    lines = [header, "-" * len(header)]
    for name, sdata in report["summary"].items():
        mae = sdata["mean_mae"]
        for a_key, methods in sdata["by_alpha"].items():
            for method in ("global", "mondrian"):
                b = methods[method]["base_calibrated"]
                r = methods[method]["recalibrated"]
                lines.append(
                    f"{name:<25} | {mae:>6.3f} | {a_key:>5} | {method:<8} | "
                    f"{b['mean_coverage']:.4f} ({b['min_coverage']:.3f}) | {b['mean_width']:>6.2f} | "
                    f"{r['mean_coverage']:.4f} ({r['min_coverage']:.3f})  | {r['mean_width']:>7.2f}"
                )
    return "\n".join(lines)


if __name__ == "__main__":
    study = run_stress_study()
    print(format_stress_table(study))
    print(f"\nTotal runtime: {study['runtime_seconds']:.2f}s (n_seeds={study['n_seeds']})")
