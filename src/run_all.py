"""Single entry point running the full illiquid bond valuation & conformal pipeline."""

import tempfile
import time
from pathlib import Path

from src.baselines import MODEL_NAMES, run_baseline_comparison
from src.conformal import ALPHAS, run_conformal_calibration
from src.evaluate import RATING_ORDER, evaluate_conformal_coverage
from src.generator import generate_bond_dataset
from src.market_aware import run_market_aware_study
from src.model import train_and_evaluate
from src.mondrian import run_mondrian_comparison
from src.multiseed import run_multiseed_study
from src.stress import run_stress_study


def _format_baseline_table(baselines_report: dict[str, object]) -> list[str]:
    """Format multi-seed baseline MAE comparison table."""
    lines = ["=== Baseline MAE Comparison (20 seeds, true_price) ==="]
    hdr = f"{'Model':<20} | {'Mean MAE':>8} | {'Std MAE':>8}"
    lines.extend([hdr, "-" * len(hdr)])
    for name in MODEL_NAMES:
        stats = baselines_report["summary"][name]
        lines.append(
            f"{name:<20} | {stats['mean_mae']:>8.4f} | {stats['std_mae']:>8.4f}"
        )
    return lines


def _format_global_coverage_table(coverage_report: dict[str, object]) -> list[str]:
    """Format seed-42 global split conformal coverage table across all alphas."""
    lines = ["", "=== Seed 42 Global Conformal Coverage ==="]
    hdr = (
        f"{'Alpha':>5} | {'Target':>6} | {'Width':>7} | "
        f"{'Test Cov (n/N)':>16} | {'Illiquid Cov (n/N)':>20}"
    )
    lines.extend([hdr, "-" * len(hdr)])
    for alpha in ALPHAS:
        entry = coverage_report["coverage_by_alpha"][str(alpha)]
        t = entry["test"]
        ill = entry["illiquid_holdout"]
        t_str = f"{t['coverage']:.4f} ({t['covered']}/{t['total']})"
        ill_str = f"{ill['coverage']:.4f} ({ill['covered']}/{ill['total']})"
        lines.append(
            f"{str(alpha):>5} | {entry['target_coverage'] * 100:>5.0f}% | "
            f"{t['mean_width']:>7.4f} | {t_str:>16} | {ill_str:>20}"
        )
    return lines


def _format_mondrian_90_table(mondrian_report: dict[str, object]) -> list[str]:
    """Format 20-seed Mondrian vs. global per-rating comparison table at 90% (alpha=0.1)."""
    lvl = mondrian_report["summary"]["0.1"]
    lines = ["", "=== Mondrian vs. Global Per-Rating at 90% (20 seeds, alpha=0.1) ==="]
    hdr = (
        f"{'Split':<16} | {'Rating':<6} | "
        f"{'Glob Cov (Min)':>14} | {'Glob W':>7} | "
        f"{'Mond Cov (Min)':>14} | {'Mond W':>7}"
    )
    lines.extend([hdr, "-" * len(hdr)])
    for split_name in ("test", "illiquid_holdout"):
        for rating in RATING_ORDER:
            g = lvl["global"][split_name]["by_rating"][rating]
            m = lvl["mondrian"][split_name]["by_rating"][rating]
            lines.append(
                f"{split_name:<16} | {rating:<6} | "
                f"{g['mean_coverage']:.4f} ({g['min_coverage']:.3f}) | {g['mean_width']:>7.3f} | "
                f"{m['mean_coverage']:.4f} ({m['min_coverage']:.3f}) | {m['mean_width']:>7.3f}"
            )
    return lines


def run_all(seed: int = 42, n_seeds: int = 20) -> dict[str, object]:
    """Execute the complete pipeline in order, saving JSON artifacts to results/."""
    start = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmpdir:
        base_csv = Path(tmpdir) / "bonds.csv"
        generate_bond_dataset(n_samples=2000, seed=seed, output_path=base_csv)
        _, baseline_metrics = train_and_evaluate(
            data_path=base_csv,
            metrics_path="results/baseline_metrics.json",
            seed=seed,
        )
        conformal_report = run_conformal_calibration(
            data_path=base_csv,
            baseline_metrics_path="results/baseline_metrics.json",
            output_path="results/conformal_quantiles.json",
            seed=seed,
        )
        coverage_report = evaluate_conformal_coverage(
            data_path=base_csv,
            baseline_metrics_path="results/baseline_metrics.json",
            output_path="results/coverage.json",
            seed=seed,
        )

    mondrian_report = run_mondrian_comparison(
        n_seeds=n_seeds, output_path="results/mondrian.json"
    )
    baselines_report = run_baseline_comparison(
        n_seeds=n_seeds, output_path="results/baselines.json"
    )
    multiseed_report = run_multiseed_study(
        n_seeds=n_seeds, output_path="results/multiseed.json"
    )
    stress_report = run_stress_study(
        n_seeds=n_seeds, output_path="results/stress.json"
    )
    market_aware_report = run_market_aware_study(
        n_seeds=n_seeds, output_path="results/market_aware.json"
    )

    total_runtime = float(time.perf_counter() - start)
    return {
        "seed": seed,
        "n_seeds": n_seeds,
        "runtime_seconds": round(total_runtime, 2),
        "baseline_metrics": baseline_metrics,
        "conformal": conformal_report,
        "coverage": coverage_report,
        "mondrian": mondrian_report,
        "baselines": baselines_report,
        "multiseed": multiseed_report,
        "stress": stress_report,
        "market_aware": market_aware_report,
    }


def format_summary(results: dict[str, object]) -> str:
    """Format the single combined stdout summary across pipeline runs."""
    lines: list[str] = []
    lines.extend(_format_baseline_table(results["baselines"]))
    lines.extend(_format_global_coverage_table(results["coverage"]))
    lines.extend(_format_mondrian_90_table(results["mondrian"]))
    lines.append("")
    lines.append(
        f"Saved all outputs to results/ | Total runtime: {results['runtime_seconds']:.2f}s"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    all_results = run_all()
    print(format_summary(all_results))
