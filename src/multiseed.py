"""Multi-seed stability evaluation for split conformal bond price intervals."""

import json
import tempfile
import time
from pathlib import Path

import numpy as np

from src.conformal import (
    ALPHAS,
    compute_calibration_residuals,
    compute_conformal_quantile,
    predict_intervals,
)
from src.evaluate import compute_coverage_stats
from src.generator import generate_bond_dataset
from src.model import build_baseline_pipeline, split_dataset


def evaluate_single_seed(
    seed: int,
    n_samples: int = 2000,
    alphas: tuple[float, ...] = ALPHAS,
) -> dict[str, object]:
    """Generate a fresh dataset for one seed, fit the baseline model, and score conformal coverage."""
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

    levels: dict[str, dict[str, object]] = {}
    for alpha in alphas:
        q, _ = compute_conformal_quantile(residuals, alpha)
        test_lower, test_upper = predict_intervals(y_test_pred, q)
        illiquid_lower, illiquid_upper = predict_intervals(y_illiquid_pred, q)

        levels[str(alpha)] = {
            "q": q,
            "test": compute_coverage_stats(splits.y_test, test_lower, test_upper),
            "illiquid_holdout": compute_coverage_stats(
                splits.y_illiquid, illiquid_lower, illiquid_upper
            ),
        }

    return {"seed": seed, "levels": levels}


def summarize_across_seeds(
    per_seed: list[dict[str, object]],
    alphas: tuple[float, ...] = ALPHAS,
) -> dict[str, dict[str, object]]:
    """Aggregate mean, std, min, max coverage and mean width across seeds per level and split."""
    summary: dict[str, dict[str, object]] = {}
    for alpha in alphas:
        key = str(alpha)
        level_summary: dict[str, object] = {"target_coverage": round(1.0 - alpha, 4)}

        for split_name in ("test", "illiquid_holdout"):
            covs = np.array(
                [entry["levels"][key][split_name]["coverage"] for entry in per_seed],
                dtype=float,
            )
            widths = np.array(
                [entry["levels"][key][split_name]["mean_width"] for entry in per_seed],
                dtype=float,
            )
            std_cov = float(np.std(covs, ddof=1)) if len(covs) > 1 else 0.0
            level_summary[split_name] = {
                "mean_coverage": float(np.mean(covs)),
                "std_coverage": std_cov,
                "min_coverage": float(np.min(covs)),
                "max_coverage": float(np.max(covs)),
                "mean_width": float(np.mean(widths)),
            }

        summary[key] = level_summary
    return summary


def run_multiseed_study(
    n_seeds: int = 20,
    n_samples: int = 2000,
    alphas: tuple[float, ...] = ALPHAS,
    output_path: str | Path = "results/multiseed.json",
) -> dict[str, object]:
    """Run conformal evaluation across seeds 0..n_seeds-1 without touching data/bonds.csv."""
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")

    start = time.perf_counter()
    per_seed = [
        evaluate_single_seed(seed=seed, n_samples=n_samples, alphas=alphas)
        for seed in range(n_seeds)
    ]
    summary = summarize_across_seeds(per_seed, alphas=alphas)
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


def format_summary_table(report: dict[str, object]) -> str:
    """Format a compact text table of multi-seed coverage stability and width."""
    header = (
        f"{'Alpha':>5} | {'Target':>6} | {'Split':<16} | "
        f"{'Mean Cov':>8} | {'Std':>7} | {'Min':>7} | {'Max':>7} | {'Mean Width':>10}"
    )
    lines = [header, "-" * len(header)]
    for alpha_str, level_data in report["summary"].items():
        target = f"{level_data['target_coverage'] * 100:.0f}%"
        for split_name in ("test", "illiquid_holdout"):
            s = level_data[split_name]
            lines.append(
                f"{alpha_str:>5} | {target:>6} | {split_name:<16} | "
                f"{s['mean_coverage']:>8.4f} | {s['std_coverage']:>7.4f} | "
                f"{s['min_coverage']:>7.4f} | {s['max_coverage']:>7.4f} | "
                f"{s['mean_width']:>10.4f}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    study = run_multiseed_study()
    print(format_summary_table(study))
    print(f"\nTotal runtime: {study['runtime_seconds']:.2f}s (n_seeds={study['n_seeds']})")
