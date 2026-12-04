"""Rating-conditional (Mondrian) split conformal prediction vs. global split conformal."""

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.conformal import (
    ALPHAS,
    compute_calibration_residuals,
    compute_conformal_quantile,
    predict_intervals,
)
from src.evaluate import RATING_ORDER, compute_coverage_stats
from src.generator import generate_bond_dataset
from src.model import build_baseline_pipeline, split_dataset


def compute_rating_quantiles(
    cal_ratings: pd.Series,
    residuals: np.ndarray,
    alpha: float,
    ratings: list[str] = RATING_ORDER,
) -> tuple[float, dict[str, dict[str, float | int | bool]]]:
    """Compute global and per-rating conformal quantiles, falling back to global if n_r is too small."""
    global_q, global_level = compute_conformal_quantile(residuals, alpha)
    rating_arr = cal_ratings.to_numpy()

    per_rating: dict[str, dict[str, float | int | bool]] = {}
    for rating in ratings:
        mask = rating_arr == rating
        n_r = int(np.sum(mask))
        if n_r == 0:
            per_rating[rating] = {
                "n_cal": 0,
                "level": global_level,
                "q": global_q,
                "fallback": True,
            }
            continue

        raw_level = math.ceil((n_r + 1) * (1.0 - alpha)) / n_r
        if raw_level > 1.0:
            per_rating[rating] = {
                "n_cal": n_r,
                "level": raw_level,
                "q": global_q,
                "fallback": True,
            }
        else:
            q_r = float(np.quantile(residuals[mask], raw_level, method="higher"))
            per_rating[rating] = {
                "n_cal": n_r,
                "level": raw_level,
                "q": q_r,
                "fallback": False,
            }

    return global_q, per_rating


def predict_mondrian_intervals(
    y_hat: np.ndarray,
    ratings: pd.Series,
    rating_quantiles: dict[str, dict[str, float | int | bool]],
    global_q: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct rating-conditional intervals [y_hat - q_r, y_hat + q_r]."""
    preds = np.asarray(y_hat, dtype=float)
    q_vec = np.array(
        [rating_quantiles[r]["q"] if r in rating_quantiles else global_q for r in ratings],
        dtype=float,
    )
    return preds - q_vec, preds + q_vec


def _score_method_on_split(
    y_true: pd.Series,
    ratings: pd.Series,
    lower: np.ndarray,
    upper: np.ndarray,
) -> dict[str, object]:
    """Score overall and per-rating coverage and mean interval width for one split."""
    overall = compute_coverage_stats(y_true, lower, upper)
    y_arr = y_true.to_numpy(dtype=float)
    rating_arr = ratings.to_numpy()

    by_rating: dict[str, dict[str, float | int]] = {}
    for rating in RATING_ORDER:
        mask = rating_arr == rating
        count = int(np.sum(mask))
        if count == 0:
            by_rating[rating] = {"count": 0, "coverage": np.nan, "mean_width": np.nan}
            continue
        in_iv = (lower[mask] <= y_arr[mask]) & (y_arr[mask] <= upper[mask])
        by_rating[rating] = {
            "count": count,
            "coverage": float(np.mean(in_iv)),
            "mean_width": float(np.mean(upper[mask] - lower[mask])),
        }

    return {"overall": overall, "by_rating": by_rating}


def evaluate_seed_mondrian(
    seed: int,
    n_samples: int = 2000,
    alphas: tuple[float, ...] = ALPHAS,
) -> dict[str, object]:
    """Evaluate global and Mondrian split conformal prediction for a single seed."""
    with tempfile.TemporaryDirectory() as tmpdir:
        df = generate_bond_dataset(
            n_samples=n_samples,
            seed=seed,
            output_path=Path(tmpdir) / "bonds.csv",
        )

    splits = split_dataset(df, seed=seed)
    model = build_baseline_pipeline(seed=seed)
    model.fit(splits.X_train, splits.y_train)

    residuals = compute_calibration_residuals(splits.y_cal, model.predict(splits.X_cal))
    y_test_pred = model.predict(splits.X_test)
    y_illiquid_pred = model.predict(splits.X_illiquid)

    levels: dict[str, object] = {}
    for alpha in alphas:
        global_q, rating_q_info = compute_rating_quantiles(
            splits.X_cal["rating"], residuals, alpha
        )

        g_test_low, g_test_high = predict_intervals(y_test_pred, global_q)
        g_ill_low, g_ill_high = predict_intervals(y_illiquid_pred, global_q)

        m_test_low, m_test_high = predict_mondrian_intervals(
            y_test_pred, splits.X_test["rating"], rating_q_info, global_q
        )
        m_ill_low, m_ill_high = predict_mondrian_intervals(
            y_illiquid_pred, splits.X_illiquid["rating"], rating_q_info, global_q
        )

        levels[str(alpha)] = {
            "global_q": global_q,
            "rating_quantiles": rating_q_info,
            "global": {
                "test": _score_method_on_split(
                    splits.y_test, splits.X_test["rating"], g_test_low, g_test_high
                ),
                "illiquid_holdout": _score_method_on_split(
                    splits.y_illiquid, splits.X_illiquid["rating"], g_ill_low, g_ill_high
                ),
            },
            "mondrian": {
                "test": _score_method_on_split(
                    splits.y_test, splits.X_test["rating"], m_test_low, m_test_high
                ),
                "illiquid_holdout": _score_method_on_split(
                    splits.y_illiquid, splits.X_illiquid["rating"], m_ill_low, m_ill_high
                ),
            },
        }

    return {"seed": seed, "levels": levels}


def _agg_stats(coverages: list[float], widths: list[float]) -> dict[str, float]:
    """Compute mean, sample std, min of coverage and mean interval width."""
    cov_arr = np.array([c for c in coverages if not np.isnan(c)], dtype=float)
    width_arr = np.array([w for w in widths if not np.isnan(w)], dtype=float)
    if len(cov_arr) == 0:
        return {
            "mean_coverage": 0.0,
            "std_coverage": 0.0,
            "min_coverage": 0.0,
            "mean_width": 0.0,
        }
    std_cov = float(np.std(cov_arr, ddof=1)) if len(cov_arr) > 1 else 0.0
    return {
        "mean_coverage": float(np.mean(cov_arr)),
        "std_coverage": std_cov,
        "min_coverage": float(np.min(cov_arr)),
        "mean_width": float(np.mean(width_arr)),
    }


def summarize_mondrian_study(
    per_seed: list[dict[str, object]],
    alphas: tuple[float, ...] = ALPHAS,
) -> dict[str, object]:
    """Aggregate overall and per-rating statistics across seeds for global vs. Mondrian."""
    summary: dict[str, object] = {}
    for alpha in alphas:
        key = str(alpha)
        fallback_counts = {
            r: sum(
                1
                for entry in per_seed
                if entry["levels"][key]["rating_quantiles"][r]["fallback"]
            )
            for r in RATING_ORDER
        }

        level_summary: dict[str, object] = {
            "target_coverage": round(1.0 - alpha, 4),
            "fallback_counts": fallback_counts,
        }

        for method in ("global", "mondrian"):
            method_summary: dict[str, object] = {}
            for split_name in ("test", "illiquid_holdout"):
                overall_covs = [
                    entry["levels"][key][method][split_name]["overall"]["coverage"]
                    for entry in per_seed
                ]
                overall_widths = [
                    entry["levels"][key][method][split_name]["overall"]["mean_width"]
                    for entry in per_seed
                ]
                by_rating_summary = {}
                for rating in RATING_ORDER:
                    r_covs = [
                        entry["levels"][key][method][split_name]["by_rating"][rating]["coverage"]
                        for entry in per_seed
                    ]
                    r_widths = [
                        entry["levels"][key][method][split_name]["by_rating"][rating]["mean_width"]
                        for entry in per_seed
                    ]
                    by_rating_summary[rating] = _agg_stats(r_covs, r_widths)

                method_summary[split_name] = {
                    "overall": _agg_stats(overall_covs, overall_widths),
                    "by_rating": by_rating_summary,
                }
            level_summary[method] = method_summary

        summary[key] = level_summary
    return summary


def run_mondrian_comparison(
    n_seeds: int = 20,
    n_samples: int = 2000,
    alphas: tuple[float, ...] = ALPHAS,
    output_path: str | Path = "results/mondrian.json",
) -> dict[str, object]:
    """Run global vs. Mondrian split conformal comparison across seeds 0..n_seeds-1."""
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")

    per_seed = [
        evaluate_seed_mondrian(seed=seed, n_samples=n_samples, alphas=alphas)
        for seed in range(n_seeds)
    ]
    summary = summarize_mondrian_study(per_seed, alphas=alphas)

    result: dict[str, object] = {
        "n_seeds": n_seeds,
        "n_samples_per_seed": n_samples,
        "summary": summary,
        "per_seed": per_seed,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def format_comparison_tables(report: dict[str, object]) -> str:
    """Format short overall and 90%-rating comparison tables for global vs. Mondrian."""
    lines: list[str] = []
    overall_hdr = (
        f"{'Alpha':>5} | {'Split':<16} | {'Method':<8} | "
        f"{'Mean Cov':>8} | {'Std':>6} | {'Min':>6} | {'Mean Width':>10}"
    )
    lines.append("Overall Comparison (seeds 0..19)")
    lines.append(overall_hdr)
    lines.append("-" * len(overall_hdr))

    for alpha_str, lvl in report["summary"].items():
        for split_name in ("test", "illiquid_holdout"):
            for method in ("global", "mondrian"):
                s = lvl[method][split_name]["overall"]
                lines.append(
                    f"{alpha_str:>5} | {split_name:<16} | {method:<8} | "
                    f"{s['mean_coverage']:>8.4f} | {s['std_coverage']:>6.4f} | "
                    f"{s['min_coverage']:>6.4f} | {s['mean_width']:>10.4f}"
                )

    lvl_90 = report["summary"].get("0.1")
    if lvl_90 is not None:
        lines.append("")
        lines.append(f"Per-Rating 90% Level (alpha=0.1) | Fallbacks: {lvl_90['fallback_counts']}")
        r_hdr = (
            f"{'Split':<16} | {'Rating':<6} | "
            f"{'Glob Cov (Min)':>14} | {'Glob W':>7} | "
            f"{'Mond Cov (Min)':>14} | {'Mond W':>7}"
        )
        lines.append(r_hdr)
        lines.append("-" * len(r_hdr))
        for split_name in ("test", "illiquid_holdout"):
            for rating in RATING_ORDER:
                g = lvl_90["global"][split_name]["by_rating"][rating]
                m = lvl_90["mondrian"][split_name]["by_rating"][rating]
                lines.append(
                    f"{split_name:<16} | {rating:<6} | "
                    f"{g['mean_coverage']:.4f} ({g['min_coverage']:.3f}) | {g['mean_width']:>7.3f} | "
                    f"{m['mean_coverage']:.4f} ({m['min_coverage']:.3f}) | {m['mean_width']:>7.3f}"
                )

    return "\n".join(lines)


if __name__ == "__main__":
    study = run_mondrian_comparison()
    print(format_comparison_tables(study))
