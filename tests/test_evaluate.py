"""Tests for empirical conformal coverage evaluation."""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.conformal import ALPHAS
from src.evaluate import evaluate_conformal_coverage
from src.generator import generate_bond_dataset


def test_coverage_bounds_monotonicity_and_group_totals(tmp_path) -> None:
    """Coverage lies in [0, 1], is non-decreasing in confidence, and subgroup counts sum to total."""
    report = evaluate_conformal_coverage(
        data_path=tmp_path / "bonds.csv",
        baseline_metrics_path=tmp_path / "baseline.json",
        output_path=tmp_path / "coverage.json",
        seed=42,
    )

    by_alpha = report["coverage_by_alpha"]
    for split_name in ("test", "illiquid_holdout"):
        coverages = [by_alpha[str(a)][split_name]["coverage"] for a in ALPHAS]
        assert all(0.0 <= cov <= 1.0 for cov in coverages)
        assert all(c_low <= c_high for c_low, c_high in zip(coverages, coverages[1:]))

        total_bonds = by_alpha["0.1"][split_name]["total"]
        breakdown = report["breakdown_90pct"][split_name]
        rating_sum = sum(group["count"] for group in breakdown["by_rating"].values())
        maturity_sum = sum(group["count"] for group in breakdown["by_maturity_bucket"].values())
        assert rating_sum == total_bonds
        assert maturity_sum == total_bonds


def test_coverage_uses_true_price_not_observed_price(tmp_path) -> None:
    """Corrupting observed_price outside the training split must not alter coverage or quantiles."""
    clean_csv = tmp_path / "clean_bonds.csv"
    corrupted_csv = tmp_path / "corrupted_bonds.csv"

    df = generate_bond_dataset(n_samples=600, seed=42, output_path=clean_csv)

    # Identify the exact training indices used by split_dataset so training stays identical,
    # while corrupting observed_price on calibration, test, and illiquid rows.
    cutoff = df["issue_size"].quantile(0.15)
    liquid_idx = df.index[df["issue_size"] > cutoff]
    train_idx, _ = train_test_split(liquid_idx, test_size=0.40, random_state=42)

    df_corrupted = df.copy()
    non_train_mask = ~df_corrupted.index.isin(train_idx)
    df_corrupted.loc[non_train_mask, "observed_price"] = -9999.0
    df_corrupted.to_csv(corrupted_csv, index=False)

    clean_report = evaluate_conformal_coverage(
        data_path=clean_csv,
        baseline_metrics_path=tmp_path / "b1.json",
        output_path=tmp_path / "c1.json",
        seed=42,
    )
    corrupted_report = evaluate_conformal_coverage(
        data_path=corrupted_csv,
        baseline_metrics_path=tmp_path / "b2.json",
        output_path=tmp_path / "c2.json",
        seed=42,
    )

    assert clean_report == corrupted_report
